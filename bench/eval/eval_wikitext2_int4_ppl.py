import os
import sys
import csv
import math
import time
import argparse
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward

# dynamic repo root resolution
p = os.path.abspath(os.path.dirname(__file__))
while p != "/" and not os.path.exists(os.path.join(p, ".git")):
    p = os.path.dirname(p)
repo_root = p if p != "/" else os.getcwd()
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)


def make_rand_hadamard_128(device, seed=42):
    h = torch.tensor([[1.0, 1.0], [1.0, -1.0]], device=device, dtype=torch.float32)
    for _ in range(6):
        h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]], device=device, dtype=torch.float32))
    h = h / math.sqrt(128.0)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    signs = (torch.randint(0, 2, (128,), generator=gen, dtype=torch.int32) * 2 - 1).to(device=device, dtype=torch.float32)
    return signs[:, None] * h


def quant_sym_int4(x, scale):
    return torch.round(x / scale).clamp(-8, 7) * scale


def quant_tok_sym_int4(x):
    s = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
    return quant_sym_int4(x, s)


def quant_tok_asym_int4(x):
    xmin = x.amin(dim=-1, keepdim=True)
    xmax = x.amax(dim=-1, keepdim=True)
    s = (xmax - xmin).clamp(min=1e-8) / 15.0
    u4 = torch.round((x - xmin) / s).clamp(0, 15)
    return xmin + u4 * s


def quant_grp_asym_int4(x, group_size=32):
    b, h, seq, d = x.shape
    xg = x.view(b, h, seq, d // group_size, group_size)
    xmin = xg.amin(dim=-1, keepdim=True)
    xmax = xg.amax(dim=-1, keepdim=True)
    s = (xmax - xmin).clamp(min=1e-8) / 15.0
    u4 = torch.round((xg - xmin) / s).clamp(0, 15)
    return (xmin + u4 * s).view(b, h, seq, d)


STATE = {
    "mode": "fp16",
    "h_mat": None,
    "calib_k_raw": {},
    "calib_k_rot": {},
}


def int4_attn_interface(module, query, key, value, attention_mask, **kw):
    mode = STATE["mode"]
    if mode == "fp16":
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kw)

    lidx = module.layer_idx
    h_mat = STATE["h_mat"]
    g = query.shape[1] // key.shape[1]

    if mode == "calibrate":
        kf = key.float()
        k_rot = torch.matmul(kf, h_mat)
        cur_raw = kf.abs().amax(dim=2, keepdim=True).clamp(min=1e-8) / 7.0
        cur_rot = k_rot.abs().amax(dim=2, keepdim=True).clamp(min=1e-8) / 7.0
        if lidx not in STATE["calib_k_raw"]:
            STATE["calib_k_raw"][lidx] = cur_raw
            STATE["calib_k_rot"][lidx] = cur_rot
        else:
            STATE["calib_k_raw"][lidx] = torch.maximum(STATE["calib_k_raw"][lidx], cur_raw)
            STATE["calib_k_rot"][lidx] = torch.maximum(STATE["calib_k_rot"][lidx], cur_rot)
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kw)

    if mode == "no_had_kstat_vsym":
        k_q = quant_sym_int4(key.float(), STATE["calib_k_raw"][lidx]).to(key.dtype)
        v_q = quant_tok_sym_int4(value.float()).to(value.dtype)
        return sdpa_attention_forward(module, query, k_q, v_q, attention_mask, **kw)

    if mode == "no_had_kstat_vasym":
        k_q = quant_sym_int4(key.float(), STATE["calib_k_raw"][lidx]).to(key.dtype)
        v_q = quant_tok_asym_int4(value.float()).to(value.dtype)
        return sdpa_attention_forward(module, query, k_q, v_q, attention_mask, **kw)

    if mode == "had_kstat_vsym":
        q_rot = torch.matmul(query.float(), h_mat).to(query.dtype)
        k_q = quant_sym_int4(torch.matmul(key.float(), h_mat), STATE["calib_k_rot"][lidx]).to(key.dtype)
        v_q = quant_tok_sym_int4(value.float()).to(value.dtype)
        return sdpa_attention_forward(module, q_rot, k_q, v_q, attention_mask, **kw)

    if mode == "had_kstat_vasym":
        q_rot = torch.matmul(query.float(), h_mat).to(query.dtype)
        k_q = quant_sym_int4(torch.matmul(key.float(), h_mat), STATE["calib_k_rot"][lidx]).to(key.dtype)
        v_q = quant_tok_asym_int4(value.float()).to(value.dtype)
        return sdpa_attention_forward(module, q_rot, k_q, v_q, attention_mask, **kw)

    if mode == "had_q8_kstat_vasym":
        # exact int4 dp4a kernel math: q in int8, static per-channel k in int4, asym per-token v in int4
        s_k = STATE["calib_k_rot"][lidx]
        q_rot = torch.matmul(query.float(), h_mat)
        k_rot = torch.matmul(key.float(), h_mat)

        q_tilde = q_rot * s_k.repeat_interleave(g, dim=1)
        s_q = q_tilde.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
        q_int8 = torch.round(q_tilde / s_q).clamp(-128, 127)
        k_int4 = torch.round(k_rot / s_k).clamp(-8, 7)

        q_eff = (q_int8 * (s_q * 7.0)).to(query.dtype)
        k_eff = (k_int4 / 7.0).to(key.dtype)
        v_q = quant_tok_asym_int4(value.float()).to(value.dtype)
        return sdpa_attention_forward(module, q_eff, k_eff, v_q, attention_mask, **kw)

    if mode == "had_q8_ktok_vasym":
        # per-token asym int4 k + per-token asym int4 v after hadamard
        q_rot = torch.matmul(query.float(), h_mat)
        s_q = q_rot.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
        q_eff = (torch.round(q_rot / s_q).clamp(-128, 127) * s_q).to(query.dtype)
        k_q = quant_tok_asym_int4(torch.matmul(key.float(), h_mat)).to(key.dtype)
        v_q = quant_tok_asym_int4(value.float()).to(value.dtype)
        return sdpa_attention_forward(module, q_eff, k_q, v_q, attention_mask, **kw)

    if mode == "no_had_kgrp32_vasym":
        # kivi-style group-wise asym int4 without hadamard
        k_q = quant_grp_asym_int4(key.float(), group_size=32).to(key.dtype)
        v_q = quant_tok_asym_int4(value.float()).to(value.dtype)
        return sdpa_attention_forward(module, query, k_q, v_q, attention_mask, **kw)

    raise ValueError(f"unknown mode: {mode}")


@torch.no_grad()
def eval_window_nlls(model, ids, ctx=2048, max_wins=64):
    nwin = min(len(ids) // ctx, max_wins)
    win_nlls = []
    for w in range(nwin):
        x = ids[w * ctx : (w + 1) * ctx].unsqueeze(0).cuda()
        h = model.model(input_ids=x, use_cache=False).last_hidden_state
        nll = 0.0
        for s in range(0, ctx - 1, 512):
            e = min(s + 512, ctx - 1)
            lg = model.lm_head(h[:, s:e]).float()
            nll += torch.nn.functional.cross_entropy(lg[0], x[0, s + 1 : e + 1], reduction="sum").item()
        win_nlls.append(nll / (ctx - 1))
    return torch.tensor(win_nlls, dtype=torch.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--max_windows", type=int, default=64)
    ap.add_argument("--calib_windows", type=int, default=4)
    args = ap.parse_args()

    AttentionInterface.register("int4_eval", int4_attn_interface)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, attn_implementation="int4_eval", device_map="cuda"
    ).eval()

    val_txt = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")["text"])
    test_txt = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    val_ids = tok(val_txt, return_tensors="pt").input_ids[0]
    test_ids = tok(test_txt, return_tensors="pt").input_ids[0]

    STATE["h_mat"] = make_rand_hadamard_128("cuda", seed=42)
    STATE["mode"] = "calibrate"
    _ = eval_window_nlls(model, val_ids, ctx=args.ctx, max_wins=args.calib_windows)

    modes = [
        ("fp16",                  "fp16 baseline"),
        ("no_had_kstat_vsym",     "no-had static k + sym tok v"),
        ("no_had_kstat_vasym",    "no-had static k + asym tok v"),
        ("had_kstat_vsym",        "rand-had static k + sym tok v"),
        ("had_kstat_vasym",       "rand-had static k + asym tok v"),
        ("had_q8_kstat_vasym",    "rand-had q8 + static k4 + asym v4 (dp4a)"),
        ("had_q8_ktok_vasym",     "rand-had q8 + asym tok k4 + asym v4"),
        ("no_had_kgrp32_vasym",   "no-had grp32 asym k4 + asym tok v4"),
    ]

    nll_map = {}
    for m, desc in modes:
        STATE["mode"] = m
        t0 = time.time()
        nll_map[m] = eval_window_nlls(model, test_ids, ctx=args.ctx, max_wins=args.max_windows)
        ppl = math.exp(nll_map[m].mean().item())
        print(f"  {desc:<42} | ppl: {ppl:8.4f} | {time.time()-t0:.1f}s", flush=True)

    base_nll = nll_map["fp16"]
    base_ppl = math.exp(base_nll.mean().item())
    csv_rows = []
    print("\npaired delta vs fp16:")
    for m, desc in modes:
        ppl = math.exp(nll_map[m].mean().item())
        if m == "fp16":
            csv_rows.append([m, desc, args.ctx, len(base_nll), f"{ppl:.4f}", "+0.0000", "0.0000"])
            continue
        dnll = nll_map[m] - base_nll
        se_dnll = dnll.std(unbiased=True).item() / math.sqrt(len(dnll))
        dppl = ppl - base_ppl
        se_ppl = base_ppl * se_dnll
        print(f"  {m:<24} | ppl: {ppl:8.4f} | delta: {dppl:+.4f} +/- {se_ppl:.4f} (se)")
        csv_rows.append([m, desc, args.ctx, len(dnll), f"{ppl:.4f}", f"{dppl:+.4f}", f"{se_ppl:.4f}"])

    csv_path = os.path.join(repo_root, "results", "csv", "wikitext2_int4_ppl.csv")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode", "description", "ctx", "windows", "ppl", "delta_vs_fp16", "se_ppl"])
        w.writerows(csv_rows)
    print(f"\nsaved {csv_path}")


if __name__ == "__main__":
    main()