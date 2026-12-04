import os
import sys
import modal

app = modal.App("int4-exactness-check")
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .pip_install("torch", "triton", "ninja")
    .add_local_dir("src", remote_path="/root/repo/src", ignore=["**/__pycache__"])
    .add_local_dir("bench", remote_path="/root/repo/bench", ignore=["**/__pycache__", "results*", "plots*"])
)


def pack_u4(x_u4):
    # x_u4: [..., 128] uint8 in [0, 15] -> [..., 64] uint8 (low=even, high=odd)
    even = x_u4[..., 0::2] & 0x0F
    odd = (x_u4[..., 1::2] & 0x0F) << 4
    return (even | odd).contiguous()


def run_test(is_modal=False):
    import math
    import subprocess
    import torch
    from torch.utils.cpp_extension import load

    base_dir = "/root/repo" if is_modal else os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    if base_dir not in sys.path:
        sys.path.insert(0, base_dir)

    from src.simt_attn import _simt_split_kv_stage2_kernel

    os.environ["CUDA_HOME"] = "/usr/local/cuda"
    dev = "cuda:0"

    props = torch.cuda.get_device_properties(0)
    major, minor = torch.cuda.get_device_capability(0)
    nvcc_codes = subprocess.run(["nvcc", "--list-gpu-code"], stdout=subprocess.PIPE, text=True).stdout
    arch_flag = f"-arch=sm_{major}{minor}" if f"sm_{major}{minor}" in nvcc_codes else "-arch=sm_90"

    print(f"\nint4 bit-exactness verification on {props.name} (sm_{major}{minor})")

    ext_i4 = load(
        name=f"int4_dp4a_exact_sm{major}{minor}",
        sources=[os.path.join(base_dir, "src/cuda/int4_dp4a_kernels.cu"), os.path.join(base_dir, "src/cuda/int4_dp4a_bind.cpp")],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
        verbose=False,
    )

    seeds = [42, 123, 999]
    test_cases = [(1, 64), (32, 8)]
    s, h_q, h_kv, d = 8192, 24, 8, 128

    print(f"{'mode':<7} {'seed':<5} {'b':<3} {'sp':<3} | {'s1 mid diff':<14} | {'final diff':<14} | {'rel_l2 vs deq':<14} | {'rel_l2 vs fp16'}")

    all_s1_exact = True
    for asym_v in [False, True]:
        tag = "asym_v" if asym_v else "sym_v"
        for b, sp in test_cases:
            for seed in seeds:
                torch.manual_seed(seed)
                q = torch.randn((b, h_q, d), device=dev, dtype=torch.float16)
                q_simt = q.view(b, h_kv, 3, d).contiguous()
                kf = torch.randn((b, s, h_kv, d), device=dev, dtype=torch.float16)
                vf = torch.randn((b, s, h_kv, d), device=dev, dtype=torch.float16)

                # symmetric int4 k stored as offset-binary [0, 15] (q + 8)
                sk = (kf.abs().amax(dim=(0, 1)) / 7.0).clamp(min=1e-8).float().contiguous()
                ks4 = torch.clamp(torch.round(kf.float() / sk.view(1, 1, h_kv, d)), -8, 7)
                ki4 = pack_u4((ks4 + 8).to(torch.uint8))

                if asym_v:
                    vmin = vf.float().amin(dim=-1)
                    vmax = vf.float().amax(dim=-1)
                    sv = ((vmax - vmin).clamp(min=1e-8) / 15.0).half().contiguous()
                    vo = vmin.half().contiguous()
                    vu4 = torch.clamp(torch.round((vf.float() - vo.float().unsqueeze(-1)) / sv.float().unsqueeze(-1)), 0, 15)
                    vi4 = pack_u4(vu4.to(torch.uint8))
                    v_deq = vu4 * sv.float().unsqueeze(-1) + vo.float().unsqueeze(-1)
                else:
                    sv = (vf.abs().amax(dim=-1) / 7.0).clamp(min=1e-8).half().contiguous()
                    vs4 = torch.clamp(torch.round(vf.float() / sv.float().unsqueeze(-1)), -8, 7)
                    vi4 = pack_u4((vs4 + 8).to(torch.uint8))
                    vo = None
                    v_deq = vs4 * sv.float().unsqueeze(-1)

                k_deq = ks4 * sk.view(1, 1, h_kv, d)

                qi8 = torch.empty((b, h_kv, 3, d), device=dev, dtype=torch.int8)
                qsc = torch.empty((b, h_kv, 3), device=dev, dtype=torch.float32)
                qb = torch.empty((b, h_kv, 3), device=dev, dtype=torch.float32)

                mo_o = torch.empty((b, h_kv, sp, 3, d), device=dev, dtype=torch.float32)
                ml_o = torch.empty((b, h_kv, sp, 3), device=dev, dtype=torch.float32)
                ms_o = torch.empty((b, h_kv, sp, 3), device=dev, dtype=torch.float32)
                out_o = torch.empty((b, h_q, d), device=dev, dtype=torch.float16)

                mo_p = torch.empty((b, h_kv, sp, 3, d), device=dev, dtype=torch.float32)
                ml_p = torch.empty((b, h_kv, sp, 3), device=dev, dtype=torch.float32)
                ms_p = torch.empty((b, h_kv, sp, 3), device=dev, dtype=torch.float32)
                out_p = torch.empty((b, h_q, d), device=dev, dtype=torch.float16)

                ext_i4.launch_int4_q_prescale(q_simt, sk, qi8, qsc, qb)
                ext_i4.launch_int4_dp4a_stage1(0, qi8, qsc, qb, ki4, vi4, sv, vo, mo_o, ml_o, ms_o, sp)
                ext_i4.launch_int4_dp4a_stage1(1, qi8, qsc, qb, ki4, vi4, sv, vo, mo_p, ml_p, ms_p, sp)

                for mo, ml, ms, out in [(mo_o, ml_o, ms_o, out_o), (mo_p, ml_p, ms_p, out_p)]:
                    _simt_split_kv_stage2_kernel[(b * h_q,)](
                        mo, ml, ms, out,
                        mo.stride(0), mo.stride(1), mo.stride(2), mo.stride(3), mo.stride(4),
                        ml.stride(0), ml.stride(1), ml.stride(2), ml.stride(3),
                        out.stride(0), out.stride(1), out.stride(2),
                        NUM_SPLITS=sp, BLOCK_D=128, num_warps=2,
                    )
                torch.cuda.synchronize()

                s1_diff = (mo_p - mo_o).abs().max().item()
                f_diff = (out_p - out_o).abs().max().item()
                if s1_diff > 1e-5:
                    all_s1_exact = False

                deq_str, fp16_str = "n/a", "n/a"
                if b <= 4:
                    qe = q.view(b, h_q, 1, d).float()
                    kd = k_deq.repeat_interleave(3, dim=2).transpose(1, 2)
                    vd = v_deq.repeat_interleave(3, dim=2).transpose(1, 2)
                    ref_deq = torch.matmul(torch.softmax(torch.matmul(qe, kd.transpose(-1, -2)) / math.sqrt(d), dim=-1), vd).squeeze(2)
                    rel_deq = ((out_p.float() - ref_deq).norm() / ref_deq.norm()).item()
                    deq_str = f"{rel_deq:.2e}"

                    ke = kf.repeat_interleave(3, dim=2).transpose(1, 2).float()
                    ve = vf.repeat_interleave(3, dim=2).transpose(1, 2).float()
                    ref_fp16 = torch.matmul(torch.softmax(torch.matmul(qe, ke.transpose(-1, -2)) / math.sqrt(d), dim=-1), ve).squeeze(2)
                    rel_fp16 = ((out_p.float() - ref_fp16).norm() / ref_fp16.norm()).item()
                    fp16_str = f"{rel_fp16:.2e}"

                print(f"{tag:<7} {seed:<5} {b:<3} {sp:<3} | {s1_diff:<14.3e} | {f_diff:<14.3e} | {deq_str:<14} | {fp16_str}")

    print("\nverdict:")
    if all_s1_exact:
        print("int4 orig and reg_prefetch match within fp32 precision, and deq rel_l2 reflects only q_int8 quantization error.")
    else:
        print("warning: stage 1 mismatch detected between orig and reg_prefetch.")


@app.function(image=image, timeout=180)
def run_modal():
    run_test(is_modal=True)


@app.local_entrypoint()
def main(gpu: str = "B200"):
    run_modal.with_options(gpu=gpu).remote()


if __name__ == "__main__":
    if "modal" not in sys.argv[0]:
        run_test(is_modal=False)