import os
import modal

app = modal.App("pref2-sass-check")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .run_commands("apt-get update -qq && apt-get install -y -qq --no-install-recommends cuda-nsight-compute-12-8 || true")
    .pip_install("torch", "triton", "ninja")
    .add_local_dir("src", remote_path="/root/repo/src", ignore=["**/__pycache__"])
)


@app.function(image=image, gpu="B200", timeout=300)
def check_pref2():
    import re, sys, shutil, subprocess
    import torch
    from torch.utils.cpp_extension import load

    os.environ["CUDA_HOME"] = "/usr/local/cuda"
    sys.path.insert(0, "/root/repo")
    from src.simt_attn import _simt_split_kv_stage2_kernel

    major, minor = torch.cuda.get_device_capability(0)
    nvcc_codes = subprocess.run(["nvcc", "--list-gpu-code"], stdout=subprocess.PIPE, text=True).stdout
    arch_flag = f"-arch=sm_{major}{minor}" if f"sm_{major}{minor}" in nvcc_codes else "-arch=sm_90"

    ext = load(
        name=f"dp4a_p2sass_sm{major}{minor}",
        sources=["/root/repo/src/cuda/dp4a_opt2.cu", "/root/repo/src/cuda/dp4a_opt2_bind.cpp"],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
        verbose=False,
    )

    sass = subprocess.run(["cuobjdump", "-sass", ext.__file__], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
    m = re.search(r"(Function\s*:\s*.*dp4a_opt2_half2_pref2_stage1_kernel.*?)(?=Function\s*:|\Z)", sass, re.S)
    fn_sass = m.group(1) if m else ""

    stl_cnt = len(re.findall(r"\bSTL\b", fn_sass))
    ldl_cnt = len(re.findall(r"\bLDL\b", fn_sass))
    ldg_cnt = len(re.findall(r"\bLDG\b", fn_sass))
    idp_cnt = len(re.findall(r"\bIDP\.4A\b", fn_sass))
    print(f"pref2 sass summary: LDG={ldg_cnt}, IDP.4A={idp_cnt}, STL(spill_store)={stl_cnt}, LDL(spill_load)={ldl_cnt}")

    # print loop region around LDG and IDP.4A
    lines = fn_sass.splitlines()
    hit_idx = [i for i, ln in enumerate(lines) if "IDP.4A" in ln or "LDG.E" in ln]
    if hit_idx:
        lo = max(0, min(hit_idx) - 6)
        hi = min(len(lines), max(hit_idx) + 12)
        print("\nsass around LDG and IDP.4A:")
        for ln in lines[lo:hi]:
            if any(k in ln for k in ("LDG", "IDP", "BRA", "STL", "LDL", "I2F", "HFMA2", "HMUL2", "SHFL", "MUFU", "BSSY", "Function")):
                print(ln)

    # check sp=64 timing on b200
    b, s, h_q, h_kv, d, sp = 32, 8192, 24, 8, 128, 64
    qi8 = torch.randint(-128, 127, (b, h_kv, 3, d), device="cuda", dtype=torch.int8)
    qsc = torch.ones((b, h_kv, 3), device="cuda", dtype=torch.float32) * 0.01
    ki8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
    vi8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
    sv = torch.ones((b, s, h_kv), device="cuda", dtype=torch.float16) * 0.03
    mo = torch.empty((b, h_kv, sp, 3, d), device="cuda", dtype=torch.float32)
    ml = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
    ms = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
    fo = torch.empty((b, h_q, d), device="cuda", dtype=torch.float16)

    def bench(fn):
        st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(15): fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g): fn()
        torch.cuda.current_stream().wait_stream(st)
        for _ in range(10): g.replay()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        lats = []
        for _ in range(50):
            e0.record(); g.replay(); e1.record()
            torch.cuda.synchronize()
            lats.append(e0.elapsed_time(e1) * 1000.0)
        del g
        t = torch.tensor(lats)
        return t.median().item(), torch.quantile(t, 0.10).item(), torch.quantile(t, 0.90).item()

    for mode, name in [(1, "half2_pref1"), (3, "half2_pref2")]:
        m12, p10, p90 = bench(lambda m=mode: (
            ext.launch_dp4a_opt2_stage1(m, qi8, qsc, ki8, vi8, sv, mo, ml, ms, sp),
            _simt_split_kv_stage2_kernel[(b * h_q,)](
                mo, ml, ms, fo, mo.stride(0), mo.stride(1), mo.stride(2), mo.stride(3), mo.stride(4),
                ml.stride(0), ml.stride(1), ml.stride(2), ml.stride(3), fo.stride(0), fo.stride(1), fo.stride(2),
                NUM_SPLITS=sp, BLOCK_D=128, num_warps=2,
            ),
        ))
        ms1, _, _ = bench(lambda m=mode: ext.launch_dp4a_opt2_stage1(m, qi8, qsc, ki8, vi8, sv, mo, ml, ms, sp))
        print(f"\nb=32 sp=64 {name:<12}: s1+s2={m12:.2f} us [{p10:.2f}, {p90:.2f}] | s1={ms1:.2f} us")


@app.local_entrypoint()
def main():
    check_pref2.remote()