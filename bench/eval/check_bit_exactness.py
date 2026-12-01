import os
import sys
import modal

app = modal.App("bit-exactness-check")
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .pip_install("torch", "triton", "ninja")
    .add_local_dir("src", remote_path="/root/repo/src", ignore=["**/__pycache__"])
    .add_local_dir("bench", remote_path="/root/repo/bench", ignore=["**/__pycache__", "results*", "plots*"])
)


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

    print(f"\nbit-exactness verification on {props.name} (sm_{major}{minor})")
    print("testing stage 1 partial accumulators and final reduced outputs\n")

    ext_orig = load(
        name=f"dp4a_orig_exact_sm{major}{minor}",
        sources=[os.path.join(base_dir, "src/cuda/dp4a_kernels.cu"), os.path.join(base_dir, "src/cuda/dp4a_bind.cpp")],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
        verbose=False,
    )
    ext_pipe = load(
        name=f"dp4a_pipe_exact_sm{major}{minor}",
        sources=[os.path.join(base_dir, "src/cuda/dp4a_pipelined.cu"), os.path.join(base_dir, "src/cuda/dp4a_pipe_bind.cpp")],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
        verbose=False,
    )

    seeds = [42, 123, 999, 2026]
    test_cases = [(1, 64), (32, 8)]
    s, h_q, h_kv, d = 8192, 24, 8, 128

    print(f"{'seed':<6} | {'b':<2} | {'sp':<3} | {'stage1 mid_out diff':<22} | {'final out diff':<17} | {'stage 1 bit-exact?':<20} | {'rel_l2 vs fp16'}")

    all_stage1_exact = True
    for b, sp in test_cases:
        for seed in seeds:
            torch.manual_seed(seed)
            q = torch.randn((b, h_q, d), device=dev, dtype=torch.float16)
            q_simt = q.view(b, h_kv, 3, d).contiguous()
            kf = torch.randn((b, s, h_kv, d), device=dev, dtype=torch.float16)
            vf = torch.randn((b, s, h_kv, d), device=dev, dtype=torch.float16)

            sk = (kf.abs().amax(dim=(0, 1)) / 127.0).float().contiguous()
            ki8 = torch.clamp(torch.round(kf / sk.view(1, 1, h_kv, d)), -128, 127).to(torch.int8).contiguous()
            sv = (vf.abs().amax(dim=-1) / 127.0).clamp(min=1e-8).half().contiguous()
            vi8 = torch.clamp(torch.round(vf / sv.unsqueeze(-1)), -128, 127).to(torch.int8).contiguous()

            qi8 = torch.empty((b, h_kv, 3, d), device=dev, dtype=torch.int8)
            qsc = torch.empty((b, h_kv, 3), device=dev, dtype=torch.float32)

            mo_orig = torch.empty((b, h_kv, sp, 3, d), device=dev, dtype=torch.float32)
            ml_orig = torch.empty((b, h_kv, sp, 3), device=dev, dtype=torch.float32)
            ms_orig = torch.empty((b, h_kv, sp, 3), device=dev, dtype=torch.float32)
            out_orig = torch.empty((b, h_q, d), device=dev, dtype=torch.float16)

            mo_reg = torch.empty((b, h_kv, sp, 3, d), device=dev, dtype=torch.float32)
            ml_reg = torch.empty((b, h_kv, sp, 3), device=dev, dtype=torch.float32)
            ms_reg = torch.empty((b, h_kv, sp, 3), device=dev, dtype=torch.float32)
            out_reg = torch.empty((b, h_q, d), device=dev, dtype=torch.float16)

            # 1. run orig_dp4a (computes qi8, qsc and runs stage 1 + stage 2 in c++)
            ext_orig.launch_dp4a_gqa_attn(q_simt, sk, ki8, vi8, sv, qi8, qsc, mo_orig, ml_orig, ms_orig, out_orig, sp)

            # 2. run reg_prefetch stage 1 using identical qi8 and qsc
            ext_pipe.launch_dp4a_pipe_stage1(1, qi8, qsc, ki8, vi8, sv, mo_reg, ml_reg, ms_reg, sp)

            # 3. run identical stage 2 for both to eliminate compiler division differences
            _simt_split_kv_stage2_kernel[(b * h_q,)](
                mo_orig, ml_orig, ms_orig, out_orig,
                mo_orig.stride(0), mo_orig.stride(1), mo_orig.stride(2), mo_orig.stride(3), mo_orig.stride(4),
                ml_orig.stride(0), ml_orig.stride(1), ml_orig.stride(2), ml_orig.stride(3),
                out_orig.stride(0), out_orig.stride(1), out_orig.stride(2),
                NUM_SPLITS=sp, BLOCK_D=128, num_warps=2,
            )
            _simt_split_kv_stage2_kernel[(b * h_q,)](
                mo_reg, ml_reg, ms_reg, out_reg,
                mo_reg.stride(0), mo_reg.stride(1), mo_reg.stride(2), mo_reg.stride(3), mo_reg.stride(4),
                ml_reg.stride(0), ml_reg.stride(1), ml_reg.stride(2), ml_reg.stride(3),
                out_reg.stride(0), out_reg.stride(1), out_reg.stride(2),
                NUM_SPLITS=sp, BLOCK_D=128, num_warps=2,
            )
            torch.cuda.synchronize()

            # measure stage 1 raw difference directly
            s1_diff = (mo_reg - mo_orig).abs().max().item()
            final_diff = (out_reg - out_orig).abs().max().item()
            is_s1_exact = (s1_diff == 0.0)
            if not is_s1_exact:
                all_stage1_exact = False

            rel_l2_str = "n/a"
            if b <= 4:
                qe = q.view(b, h_q, 1, d)
                ke = kf.repeat_interleave(3, dim=2).transpose(1, 2)
                ve = vf.repeat_interleave(3, dim=2).transpose(1, 2)
                ref_fp16 = torch.matmul(torch.softmax(torch.matmul(qe, ke.transpose(-1, -2)) / math.sqrt(d), dim=-1), ve).squeeze(2)
                rel_l2 = ((out_orig - ref_fp16).norm() / ref_fp16.norm()).item()
                rel_l2_str = f"{rel_l2:.2e}"

            exact_tag = "YES (0.000000e+00)" if is_s1_exact else "NO (mismatch)"
            print(f"{seed:<6} | {b:<2} | {sp:<3} | {s1_diff:<22.6e} | {final_diff:<17.6e} | {exact_tag:<20} | {rel_l2_str}")

    print("\nverdict:")
    if all_stage1_exact:
        print("stage 1 accumulators are 100% bit-exact across all seeds and batch sizes (diff = 0.0).")
        print("reordering loads into prefetch registers caused zero mathematical drift.\n")
    else:
        print("warning: non-zero diff in stage 1. inspect boundary condition.\n")


@app.function(image=image, timeout=180)
def run_modal():
    run_test(is_modal=True)


@app.local_entrypoint()
def main(gpu: str = "B200"):
    run_modal.with_options(gpu=gpu).remote()


if __name__ == "__main__":
    if "modal" not in sys.argv[0]:
        run_test(is_modal=False)
