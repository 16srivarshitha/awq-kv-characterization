import os
import modal

app = modal.App("real-kv-half2-check")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .pip_install("torch", "triton", "ninja", "transformers", "datasets", "accelerate", "huggingface_hub", "sentencepiece")
    .add_local_dir("src", remote_path="/root/repo/src", ignore=["**/__pycache__"])
)


DIAG_CU = r'''
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>

// diagnostic kernel that counts exact cm > m taken branches and max |acc|
__global__ void dp4a_diag_stats_kernel(
    const int8_t* __restrict__ q_int8,
    const float* __restrict__ q_scale,
    const int8_t* __restrict__ k_int8,
    const int8_t* __restrict__ v_int8,
    const __half* __restrict__ s_v_tok,
    unsigned long long* __restrict__ total_checks,
    unsigned long long* __restrict__ taken_branches,
    float* __restrict__ max_abs_acc,
    int seq_len, int num_splits, int split_tokens
) {
    int pid = blockIdx.x;
    int split_idx = pid % num_splits;
    int rem = pid / num_splits;
    int h_kv = rem % 8;
    int b = rem / 8;

    int lane = threadIdx.x;
    int tok_lane = lane >> 3;
    int d_lane = lane & 7;

    int tok_start = split_idx * split_tokens;
    int tok_end = min(tok_start + split_tokens, seq_len);

    const uint4* q_base = reinterpret_cast<const uint4*>(q_int8 + ((int64_t)(b * 8 + h_kv) * 3) * 128);
    uint4 q0 = q_base[0 * 8 + d_lane], q1 = q_base[1 * 8 + d_lane], q2 = q_base[2 * 8 + d_lane];
    const float* qs_base = q_scale + (int64_t)(b * 8 + h_kv) * 3;
    float qs0 = qs_base[0], qs1 = qs_base[1], qs2 = qs_base[2];

    float m0 = -1e20f, m1 = -1e20f, m2 = -1e20f;
    float acc0[16] = {0.0f}, acc1[16] = {0.0f}, acc2[16] = {0.0f};
    float local_max_acc = 0.0f;
    unsigned long long loc_checks = 0, loc_taken = 0;

    const int kv_stride_tok = 8 * 128;
    const int8_t* k_batch = k_int8 + (int64_t)b * seq_len * kv_stride_tok + h_kv * 128 + d_lane * 16;
    const int8_t* v_batch = v_int8 + (int64_t)b * seq_len * kv_stride_tok + h_kv * 128 + d_lane * 16;
    const __half* sv_batch = s_v_tok + (int64_t)b * seq_len * 8 + h_kv;

    for (int t_base = tok_start; t_base < tok_end; t_base += 4) {
        int t = t_base + tok_lane;
        bool valid = (t < tok_end);
        uint4 kv = valid ? *reinterpret_cast<const uint4*>(k_batch + (int64_t)t * kv_stride_tok) : make_uint4(0, 0, 0, 0);

        int d0 = __dp4a((int)kv.x, (int)q0.x, 0); d0 = __dp4a((int)kv.y, (int)q0.y, d0);
        d0 = __dp4a((int)kv.z, (int)q0.z, d0); d0 = __dp4a((int)kv.w, (int)q0.w, d0);
        int d1 = __dp4a((int)kv.x, (int)q1.x, 0); d1 = __dp4a((int)kv.y, (int)q1.y, d1);
        d1 = __dp4a((int)kv.z, (int)q1.z, d1); d1 = __dp4a((int)kv.w, (int)q1.w, d1);
        int d2 = __dp4a((int)kv.x, (int)q2.x, 0); d2 = __dp4a((int)kv.y, (int)q2.y, d2);
        d2 = __dp4a((int)kv.z, (int)q2.z, d2); d2 = __dp4a((int)kv.w, (int)q2.w, d2);

        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            d0 += __shfl_xor_sync(0xffffffff, d0, off);
            d1 += __shfl_xor_sync(0xffffffff, d1, off);
            d2 += __shfl_xor_sync(0xffffffff, d2, off);
        }

        float s0 = valid ? ((float)d0 * qs0) : -1e20f;
        float s1 = valid ? ((float)d1 * qs1) : -1e20f;
        float s2 = valid ? ((float)d2 * qs2) : -1e20f;

        float cm0 = fmaxf(s0, __shfl_xor_sync(0xffffffff, s0, 8)); cm0 = fmaxf(cm0, __shfl_xor_sync(0xffffffff, cm0, 16));
        float cm1 = fmaxf(s1, __shfl_xor_sync(0xffffffff, s1, 8)); cm1 = fmaxf(cm1, __shfl_xor_sync(0xffffffff, cm1, 16));
        float cm2 = fmaxf(s2, __shfl_xor_sync(0xffffffff, s2, 8)); cm2 = fmaxf(cm2, __shfl_xor_sync(0xffffffff, cm2, 16));

        loc_checks += 3;
        float alpha0 = 1.0f, alpha1 = 1.0f, alpha2 = 1.0f;
        if (cm0 > m0) { loc_taken++; alpha0 = __expf(m0 - cm0); m0 = cm0; }
        if (cm1 > m1) { loc_taken++; alpha1 = __expf(m1 - cm1); m1 = cm1; }
        if (cm2 > m2) { loc_taken++; alpha2 = __expf(m2 - cm2); m2 = cm2; }

        float p0 = valid ? __expf(s0 - m0) : 0.0f;
        float p1 = valid ? __expf(s1 - m1) : 0.0f;
        float p2 = valid ? __expf(s2 - m2) : 0.0f;

        uint4 vv = valid ? *reinterpret_cast<const uint4*>(v_batch + (int64_t)t * kv_stride_tok) : make_uint4(0, 0, 0, 0);
        float sv = valid ? __half2float(sv_batch[(int64_t)t * 8]) : 0.0f;
        float w0 = p0 * sv, w1 = p1 * sv, w2 = p2 * sv;
        uint32_t vw[4] = {vv.x, vv.y, vv.z, vv.w};

        #pragma unroll
        for (int word = 0; word < 4; ++word) {
            uint32_t ww = vw[word];
            float v0 = (float)((int8_t)(ww & 0xFF));
            float v1 = (float)((int8_t)((ww >> 8) & 0xFF));
            float v2 = (float)((int8_t)((ww >> 16) & 0xFF));
            float v3 = (float)((int8_t)((ww >> 24) & 0xFF));
            int base = word * 4;
            acc0[base+0] = acc0[base+0]*alpha0 + w0*v0; acc0[base+1] = acc0[base+1]*alpha0 + w0*v1;
            acc0[base+2] = acc0[base+2]*alpha0 + w0*v2; acc0[base+3] = acc0[base+3]*alpha0 + w0*v3;
            acc1[base+0] = acc1[base+0]*alpha1 + w1*v0; acc1[base+1] = acc1[base+1]*alpha1 + w1*v1;
            acc1[base+2] = acc1[base+2]*alpha1 + w1*v2; acc1[base+3] = acc1[base+3]*alpha1 + w1*v3;
            acc2[base+0] = acc2[base+0]*alpha2 + w2*v0; acc2[base+1] = acc2[base+1]*alpha2 + w2*v1;
            acc2[base+2] = acc2[base+2]*alpha2 + w2*v2; acc2[base+3] = acc2[base+3]*alpha2 + w2*v3;
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            local_max_acc = fmaxf(local_max_acc, fabsf(acc0[i]));
            local_max_acc = fmaxf(local_max_acc, fabsf(acc1[i]));
            local_max_acc = fmaxf(local_max_acc, fabsf(acc2[i]));
        }
    }

    if (lane == 0) {
        atomicAdd(total_checks, loc_checks);
        atomicAdd(taken_branches, loc_taken);
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        local_max_acc = fmaxf(local_max_acc, __shfl_xor_sync(0xffffffff, local_max_acc, off));
    }
    if (lane == 0) {
        atomicMax(reinterpret_cast<int*>(max_abs_acc), __float_as_int(local_max_acc));
    }
}
extern "C" void launch_diag_stats_raw(
    const int8_t* qi8, const float* qsc, const int8_t* ki8, const int8_t* vi8, const void* sv,
    unsigned long long* total_checks, unsigned long long* taken_branches, float* max_abs_acc,
    int b, int seq_len, int num_splits, cudaStream_t stream
) {
    int split_tokens = (seq_len + num_splits - 1) / num_splits;
    dp4a_diag_stats_kernel<<<b * 8 * num_splits, 32, 0, stream>>>(
        qi8, qsc, ki8, vi8, reinterpret_cast<const __half*>(sv),
        total_checks, taken_branches, max_abs_acc, seq_len, num_splits, split_tokens
    );
}
'''

DIAG_CPP = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>

extern "C" void launch_diag_stats_raw(
    const int8_t* qi8, const float* qsc, const int8_t* ki8, const int8_t* vi8, const void* sv,
    unsigned long long* total_checks, unsigned long long* taken_branches, float* max_abs_acc,
    int b, int seq_len, int num_splits, cudaStream_t stream
);

void run_diag_stats(
    torch::Tensor qi8, torch::Tensor qsc, torch::Tensor ki8, torch::Tensor vi8, torch::Tensor sv,
    torch::Tensor total_checks, torch::Tensor taken_branches, torch::Tensor max_abs_acc, int num_splits
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    launch_diag_stats_raw(
        qi8.data_ptr<int8_t>(), qsc.data_ptr<float>(),
        ki8.data_ptr<int8_t>(), vi8.data_ptr<int8_t>(), sv.data_ptr(),
        reinterpret_cast<unsigned long long*>(total_checks.data_ptr<int64_t>()),
        reinterpret_cast<unsigned long long*>(taken_branches.data_ptr<int64_t>()),
        max_abs_acc.data_ptr<float>(), qi8.size(0), ki8.size(1), num_splits, stream
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_diag_stats", &run_diag_stats, "count taken branches and max abs acc");
}
'''


@app.function(image=image, gpu="H100", timeout=1800)
def run_real_kv_check(hf_token: str = ""):
    import sys, math, time, subprocess
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from torch.utils.cpp_extension import load

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    os.environ["CUDA_HOME"] = "/usr/local/cuda"
    sys.path.insert(0, "/root/repo")
    from src.simt_attn import _simt_split_kv_stage2_kernel

    major, minor = torch.cuda.get_device_capability(0)
    nvcc_codes = subprocess.run(["nvcc", "--list-gpu-code"], stdout=subprocess.PIPE, text=True).stdout
    arch_flag = f"-arch=sm_{major}{minor}" if f"sm_{major}{minor}" in nvcc_codes else "-arch=sm_90"

    ext_base = load(
        name=f"dp4a_rkvbase_sm{major}{minor}",
        sources=["/root/repo/src/cuda/dp4a_pipelined.cu", "/root/repo/src/cuda/dp4a_pipe_bind.cpp"],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag], verbose=False,
    )
    ext_opt2 = load(
        name=f"dp4a_rkvopt2_sm{major}{minor}",
        sources=["/root/repo/src/cuda/dp4a_opt2.cu", "/root/repo/src/cuda/dp4a_opt2_bind.cpp"],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag], verbose=False,
    )
    with open("/tmp/diag_stats.cu", "w") as f: f.write(DIAG_CU)
    with open("/tmp/diag_stats_bind.cpp", "w") as f: f.write(DIAG_CPP)
    ext_diag = load(
        name=f"dp4a_diag_sm{major}{minor}",
        sources=["/tmp/diag_stats.cu", "/tmp/diag_stats_bind.cpp"],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag], verbose=False,
    )

    # first: baseline branch-skip count on synthetic randn (b=1, s=8192)
    def count_branches(qi8, qsc, ki8, vi8, sv, sp):
        tot = torch.zeros(1, dtype=torch.int64, device="cuda")
        tkn = torch.zeros(1, dtype=torch.int64, device="cuda")
        macc = torch.zeros(1, dtype=torch.float32, device="cuda")
        ext_diag.run_diag_stats(qi8, qsc, ki8, vi8, sv, tot, tkn, macc, sp)
        torch.cuda.synchronize()
        t_val, k_val = tot.item(), tkn.item()
        skip_pct = 100.0 * (1.0 - k_val / max(t_val, 1))
        return skip_pct, macc.item()

    torch.manual_seed(42)
    for sp in [8, 32]:
        qi8_r = torch.randint(-128, 127, (1, 8, 3, 128), device="cuda", dtype=torch.int8)
        qsc_r = torch.ones((1, 8, 3), device="cuda", dtype=torch.float32) * 0.01
        ki8_r = torch.randint(-128, 127, (1, 8192, 8, 128), device="cuda", dtype=torch.int8)
        vi8_r = torch.randint(-128, 127, (1, 8192, 8, 128), device="cuda", dtype=torch.int8)
        sv_r = torch.ones((1, 8192, 8), device="cuda", dtype=torch.float16) * 0.03
        skp, macc = count_branches(qi8_r, qsc_r, ki8_r, vi8_r, sv_r, sp)
        print(f"synthetic randn (s=8192, sp={sp:<2}): measured skip_rate={skp:.2f}% | max_|acc|={macc:.2f}")

    # second: real llama-3.2-3b-instruct kv check at s=8192 and s=32768
    model_id = "meta-llama/Llama-3.2-3B-Instruct"
    captured = {}

    STATE = {"mode": "fp16", "calib_k": {}}
    def rot_half(x):
        h = x.shape[-1] // 2
        return torch.cat((-x[..., h:], x[..., :h]), dim=-1)

    def attn_iface(module, query, key, value, attention_mask, **kw):
        m = STATE["mode"]
        if m == "fp16":
            return sdpa_attention_forward(module, query, key, value, attention_mask, **kw)
        if m == "calibrate":
            cur = key.float().abs().amax(dim=2, keepdim=True).clamp(min=1e-8) / 127.0
            lidx = module.layer_idx
            STATE["calib_k"][lidx] = cur if lidx not in STATE["calib_k"] else torch.maximum(STATE["calib_k"][lidx], cur)
            return sdpa_attention_forward(module, query, key, value, attention_mask, **kw)
        if m == "int8_fp16acc":
            # simulate half2 online-softmax accumulation with chunk=64 (matches sp=32 on s=2048)
            lidx = module.layer_idx
            sk = STATE["calib_k"][lidx]
            g = query.shape[1] // key.shape[1]
            qt = query.float() * sk.repeat_interleave(g, dim=1)
            sq = qt.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
            q_eff = (torch.round(qt / sq).clamp(-128, 127) * (sq * 127.0)).to(torch.float32)
            k_eff = (torch.round(key.float() / sk).clamp(-128, 127) / 127.0).to(torch.float32)
            sv = value.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
            v_i8 = torch.round(value.float() / sv).clamp(-128, 127)

            # causal chunked online softmax with fp16 acc over chunks of 64
            B, HQ, S_len, D = q_eff.shape
            ke = k_eff.repeat_interleave(g, dim=1)
            ve = v_i8.repeat_interleave(g, dim=1)
            sve = sv.repeat_interleave(g, dim=1)
            out = torch.empty_like(query, dtype=torch.float32)
            sm = 1.0 / math.sqrt(D)
            m_acc = torch.full((B, HQ, S_len, 1), -1e20, device=query.device, dtype=torch.float32)
            l_acc = torch.zeros((B, HQ, S_len, 1), device=query.device, dtype=torch.float32)
            acc_h16 = torch.zeros((B, HQ, S_len, D), device=query.device, dtype=torch.float16)
            pos_q = torch.arange(S_len, device=query.device)[:, None]
            for c0 in range(0, S_len, 64):
                c1 = min(c0 + 64, S_len)
                scores = torch.matmul(q_eff, ke[:, :, c0:c1, :].transpose(-1, -2)) * sm
                pos_k = torch.arange(c0, c1, device=query.device)[None, :]
                scores = scores.masked_fill(pos_k > pos_q, float("-inf"))
                cm = scores.amax(dim=-1, keepdim=True)
                nm = torch.maximum(m_acc, cm)
                alpha = torch.exp(m_acc - nm)
                # avoid exp(-inf - -inf) = nan on strictly masked chunks
                nm_safe = torch.where(torch.isfinite(nm), nm, torch.zeros_like(nm))
                p = torch.where(pos_k <= pos_q, torch.exp(scores - nm_safe), torch.zeros_like(scores))
                l_acc = l_acc * torch.where(torch.isfinite(m_acc), alpha, torch.zeros_like(alpha)) + p.sum(dim=-1, keepdim=True)
                m_acc = nm
                w_h16 = (p * sve[:, :, c0:c1, :].transpose(-1, -2)).to(torch.float16)
                acc_h16 = (acc_h16 * alpha.to(torch.float16)) + torch.matmul(w_h16, ve[:, :, c0:c1, :].to(torch.float16))
            out = (acc_h16.float() / l_acc).to(query.dtype)
            return out.transpose(1, 2).contiguous(), None
        raise ValueError(m)

    AttentionInterface.register("rkv_check", attn_iface)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, attn_implementation="rkv_check", device_map="cuda").eval()

    val_txt = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")["text"])
    test_txt = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    val_ids = tok(val_txt, return_tensors="pt").input_ids[0]
    test_ids = tok(test_txt, return_tensors="pt").input_ids[0]

    # calibrate sk on 4 validation windows
    with torch.no_grad():
        STATE["mode"] = "calibrate"
        for w in range(4):
            x = val_ids[w * 2048 : (w + 1) * 2048].unsqueeze(0).cuda()
            model.model(input_ids=x, use_cache=False)

    # hook layers [0, 7, 14, 21, 27] to extract real post-rope q, k, v at s=8192 and s=32768
    target_layers = [0, 7, 14, 21, 27]
    handles = []
    def make_cap_hook():
        def hk(module, args, kwargs, output):
            if module.layer_idx not in target_layers:
                return
            hs = kwargs.get("hidden_states", args[0] if args else None)
            pe = kwargs.get("position_embeddings")
            cos, sin = pe
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
            S_len = hs.shape[1]
            q = module.q_proj(hs).view(1, S_len, 24, 128).transpose(1, 2)
            k = module.k_proj(hs).view(1, S_len, 8, 128).transpose(1, 2)
            v = module.v_proj(hs).view(1, S_len, 8, 128).transpose(1, 2)
            q = q * cos + rot_half(q) * sin
            k = k * cos + rot_half(k) * sin
            # store only final query token and full [1, S_len, 8, 128] k, v
            captured[module.layer_idx] = (
                q[:, :, -1:, :].squeeze(2).contiguous(),
                k.transpose(1, 2).contiguous(),
                v.transpose(1, 2).contiguous(),
            )
        return hk

    STATE["mode"] = "fp16"
    for lyr in model.model.layers:
        handles.append(lyr.self_attn.register_forward_hook(make_cap_hook(), with_kwargs=True))

    print("\nreal llama-3.2-3b-instruct kv checks (layers 0,7,14,21,27):")
    sm_scale = 1.0 / math.sqrt(128.0)
    for S_test in [8192, 32768]:
        captured.clear()
        # repeat test_ids if needed? test_ids is ~280k tokens, plenty for 32768
        x = test_ids[:S_test].unsqueeze(0).cuda()
        with torch.no_grad():
            model.model(input_ids=x, use_cache=False)

        for sp in [8, 32]:
            rel_base_list, rel_h2_list, skip_list, max_acc_list = [], [], [], []
            n_nonfinite = 0
            for lidx in target_layers:
                q1, kf, vf = captured[lidx]
                sk = STATE["calib_k"][lidx].view(8, 128).float().contiguous()
                ki8 = torch.clamp(torch.round(kf.float() / sk.view(1, 1, 8, 128)), -128, 127).to(torch.int8).contiguous()
                sv = (vf.float().abs().amax(dim=-1) / 127.0).clamp(min=1e-8).half().contiguous()
                vi8 = torch.clamp(torch.round(vf.float() / sv.unsqueeze(-1)), -128, 127).to(torch.int8).contiguous()

                qt = q1.view(1, 8, 3, 128).float() * sk.view(1, 8, 1, 128)
                qsc = (qt.abs().amax(dim=-1).clamp(min=1e-8) / 127.0).float()
                qi8 = torch.clamp(torch.round(qt / qsc.unsqueeze(-1)), -128, 127).to(torch.int8).contiguous()
                qsc_sm = (qsc * sm_scale).contiguous()

                # fp16 reference decode output
                qe = q1.view(1, 24, 1, 128).float()
                ke = kf.repeat_interleave(3, dim=2).transpose(1, 2).float()
                ve = vf.repeat_interleave(3, dim=2).transpose(1, 2).float()
                ref = torch.matmul(torch.softmax(torch.matmul(qe, ke.transpose(-1, -2)) * sm_scale, dim=-1), ve).squeeze(2)

                mo = torch.empty((1, 8, sp, 3, 128), device="cuda", dtype=torch.float32)
                ml = torch.empty((1, 8, sp, 3), device="cuda", dtype=torch.float32)
                ms = torch.empty((1, 8, sp, 3), device="cuda", dtype=torch.float32)
                out_b = torch.empty((1, 24, 128), device="cuda", dtype=torch.float16)
                out_h = torch.empty((1, 24, 128), device="cuda", dtype=torch.float16)

                ext_base.launch_dp4a_pipe_stage1(1, qi8, qsc_sm, ki8, vi8, sv, mo, ml, ms, sp)
                _simt_split_kv_stage2_kernel[(24,)](
                    mo, ml, ms, out_b,
                    mo.stride(0), mo.stride(1), mo.stride(2), mo.stride(3), mo.stride(4),
                    ml.stride(0), ml.stride(1), ml.stride(2), ml.stride(3),
                    out_b.stride(0), out_b.stride(1), out_b.stride(2), NUM_SPLITS=sp, BLOCK_D=128, num_warps=2,
                )
                ext_opt2.launch_dp4a_opt2_stage1(1, qi8, qsc_sm, ki8, vi8, sv, mo, ml, ms, sp)
                _simt_split_kv_stage2_kernel[(24,)](
                    mo, ml, ms, out_h,
                    mo.stride(0), mo.stride(1), mo.stride(2), mo.stride(3), mo.stride(4),
                    ml.stride(0), ml.stride(1), ml.stride(2), ml.stride(3),
                    out_h.stride(0), out_h.stride(1), out_h.stride(2), NUM_SPLITS=sp, BLOCK_D=128, num_warps=2,
                )
                skp, macc = count_branches(qi8, qsc_sm, ki8, vi8, sv, sp)
                if not torch.isfinite(out_h).all():
                    n_nonfinite += 1
                rel_base_list.append(((out_b.float() - ref).norm() / ref.norm()).item())
                rel_h2_list.append(((out_h.float() - ref).norm() / ref.norm()).item())
                skip_list.append(skp)
                max_acc_list.append(macc)

            print(
                f"  s={S_test:<5} sp={sp:<2} | rel_l2 base={sum(rel_base_list)/len(rel_base_list):.3e} "
                f"half2={sum(rel_h2_list)/len(rel_h2_list):.3e} (max={max(rel_h2_list):.3e}) | "
                f"skip_rate={sum(skip_list)/len(skip_list):.2f}% (min={min(skip_list):.2f}%) | "
                f"max_|acc|={max(max_acc_list):.1f} | nonfinite_layers={n_nonfinite}"
            )

    for h in handles:
        h.remove()
    captured.clear()
    torch.cuda.empty_cache()

    # third: 64-window wikitext-2 ppl for half2 accumulator simulation (ctx=2048)
    print("\nwikitext-2 64-window ppl check (fp16 vs int8_fp16acc):")
    for m in ["fp16", "int8_fp16acc"]:
        STATE["mode"] = m
        t0 = time.time()
        nll, n = 0.0, 0
        with torch.no_grad():
            for w in range(64):
                x = test_ids[w * 2048 : (w + 1) * 2048].unsqueeze(0).cuda()
                h = model.model(input_ids=x, use_cache=False).last_hidden_state
                for s0 in range(0, 2047, 512):
                    e0 = min(s0 + 512, 2047)
                    lg = model.lm_head(h[:, s0:e0]).float()
                    nll += torch.nn.functional.cross_entropy(lg[0], x[0, s0 + 1 : e0 + 1], reduction="sum").item()
                n += 2047
        print(f"  {m:<14} | ppl: {math.exp(nll / n):.4f} | {time.time() - t0:.1f}s")


@app.local_entrypoint()
def main():
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        tf = os.path.expanduser("~/.cache/huggingface/token")
        if os.path.exists(tf):
            tok = open(tf).read().strip()
    if not tok:
        raise RuntimeError("set HF_TOKEN=hf_... before running")
    run_real_kv_check.remote(hf_token=tok)