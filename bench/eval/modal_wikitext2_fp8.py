import os
import modal

app = modal.App("wikitext2-fp8-ppl")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .pip_install("torch", "transformers", "datasets", "accelerate", "huggingface_hub", "sentencepiece")
)


@app.function(image=image, gpu="H100", timeout=1800)
def run_fp8_ppl(hf_token: str = ""):
    import csv, io, math, time
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    def cast_e4m3(x):
        return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()

    def cast_e5m2(x):
        return x.clamp(-57344.0, 57344.0).to(torch.float8_e5m2).float()

    STATE = {"mode": "fp16", "calib_k": {}}

    def fp8_attn_iface(module, query, key, value, attention_mask, **kw):
        m = STATE["mode"]
        if m == "fp16":
            return sdpa_attention_forward(module, query, key, value, attention_mask, **kw)

        lidx = module.layer_idx
        if m == "calibrate":
            cur = key.float().abs().amax(dim=2, keepdim=True).clamp(min=1e-8) / 448.0
            STATE["calib_k"][lidx] = cur if lidx not in STATE["calib_k"] else torch.maximum(STATE["calib_k"][lidx], cur)
            return sdpa_attention_forward(module, query, key, value, attention_mask, **kw)

        if m == "fp8_e4m3_raw":
            kq = cast_e4m3(key.float()).to(key.dtype)
            vq = cast_e4m3(value.float()).to(value.dtype)
            return sdpa_attention_forward(module, query, kq, vq, attention_mask, **kw)

        if m == "fp8_e5m2_raw":
            kq = cast_e5m2(key.float()).to(key.dtype)
            vq = cast_e5m2(value.float()).to(value.dtype)
            return sdpa_attention_forward(module, query, kq, vq, attention_mask, **kw)

        if m == "fp8_e4m3_kstat_vtok":
            sk = STATE["calib_k"][lidx]
            sv = value.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 448.0
            kq = (cast_e4m3(key.float() / sk) * sk).to(key.dtype)
            vq = (cast_e4m3(value.float() / sv) * sv).to(value.dtype)
            return sdpa_attention_forward(module, query, kq, vq, attention_mask, **kw)

        if m == "fp8_e4m3_qkv_scaled":
            sk = STATE["calib_k"][lidx]
            g = query.shape[1] // key.shape[1]
            qt = query.float() * sk.repeat_interleave(g, dim=1)
            sq = qt.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 448.0
            sv = value.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 448.0
            q_eff = (cast_e4m3(qt / sq) * (sq * 448.0)).to(query.dtype)
            k_eff = (cast_e4m3(key.float() / sk) / 448.0).to(key.dtype)
            vq = (cast_e4m3(value.float() / sv) * sv).to(value.dtype)
            return sdpa_attention_forward(module, q_eff, k_eff, vq, attention_mask, **kw)

        raise ValueError(m)

    model_id = "meta-llama/Llama-3.2-3B-Instruct"
    AttentionInterface.register("fp8_eval", fp8_attn_iface)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float16, attn_implementation="fp8_eval", device_map="cuda"
    ).eval()

    val_txt = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")["text"])
    test_txt = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    val_ids = tok(val_txt, return_tensors="pt").input_ids[0]
    test_ids = tok(test_txt, return_tensors="pt").input_ids[0]

    @torch.no_grad()
    def eval_windows(ids, max_wins):
        nwin = min(len(ids) // 2048, max_wins)
        nlls = []
        for w in range(nwin):
            x = ids[w * 2048 : (w + 1) * 2048].unsqueeze(0).cuda()
            h = model.model(input_ids=x, use_cache=False).last_hidden_state
            nll = 0.0
            for s0 in range(0, 2047, 512):
                e0 = min(s0 + 512, 2047)
                lg = model.lm_head(h[:, s0:e0]).float()
                nll += torch.nn.functional.cross_entropy(lg[0], x[0, s0 + 1 : e0 + 1], reduction="sum").item()
            nlls.append(nll / 2047.0)
        return torch.tensor(nlls, dtype=torch.float64)

    STATE["mode"] = "calibrate"
    _ = eval_windows(val_ids, 4)

    modes = [
        ("fp16",                  "fp16 baseline"),
        ("fp8_e4m3_raw",          "fp8 e4m3 unscaled (raw kv)"),
        ("fp8_e5m2_raw",          "fp8 e5m2 unscaled (raw kv)"),
        ("fp8_e4m3_kstat_vtok",   "fp8 e4m3 static k + tok v"),
        ("fp8_e4m3_qkv_scaled",   "fp8 e4m3 q+k_stat+v_tok (tc math)"),
    ]

    nll_map = {}
    for m, desc in modes:
        STATE["mode"] = m
        t0 = time.time()
        nll_map[m] = eval_windows(test_ids, 64)
        ppl = math.exp(nll_map[m].mean().item())
        print(f"  {desc:<36} | ppl: {ppl:8.4f} | {time.time()-t0:.1f}s", flush=True)

    base_nll = nll_map["fp16"]
    base_ppl = math.exp(base_nll.mean().item())
    rows = []
    print("\npaired delta vs fp16:")
    for m, desc in modes:
        ppl = math.exp(nll_map[m].mean().item())
        if m == "fp16":
            rows.append([m, desc, 2048, len(base_nll), f"{ppl:.4f}", "+0.0000", "0.0000"])
            continue
        dnll = nll_map[m] - base_nll
        se_dnll = dnll.std(unbiased=True).item() / math.sqrt(len(dnll))
        dppl = ppl - base_ppl
        se_ppl = base_ppl * se_dnll
        print(f"  {m:<24} | ppl: {ppl:8.4f} | delta: {dppl:+.4f} +/- {se_ppl:.4f} (se)")
        rows.append([m, desc, 2048, len(dnll), f"{ppl:.4f}", f"{dppl:+.4f}", f"{se_ppl:.4f}"])

    out = io.StringIO()
    cw = csv.writer(out)
    cw.writerow(["mode", "description", "ctx", "windows", "ppl", "delta_vs_fp16", "se_ppl"])
    cw.writerows(rows)
    return out.getvalue()


@app.local_entrypoint()
def main():
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        tf = os.path.expanduser("~/.cache/huggingface/token")
        if os.path.exists(tf):
            tok = open(tf).read().strip()
    if not tok:
        raise RuntimeError("set HF_TOKEN=hf_... before running")
    csv_data = run_fp8_ppl.remote(hf_token=tok)
    os.makedirs("results/csv", exist_ok=True)
    out = "results/csv/wikitext2_fp8_ppl.csv"
    with open(out, "w") as f:
        f.write(csv_data)
    print(f"saved {out}")