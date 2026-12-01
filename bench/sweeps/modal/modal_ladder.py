import os
import modal

app = modal.App("dp4a-stage1-ladder")
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .pip_install("torch", "ninja")
    .add_local_dir("src/cuda", remote_path="/root/repo/src/cuda")
)


@app.function(image=image, timeout=300)
def run_ladder():
    import subprocess, math, csv, io, torch
    from torch.utils.cpp_extension import load

    os.environ["CUDA_HOME"] = "/usr/local/cuda"
    props = torch.cuda.get_device_properties(0)
    major, minor = torch.cuda.get_device_capability(0)
    l2_mb = getattr(props, "L2_cache_size", 0) / (1024 * 1024)
    nvcc_codes = subprocess.run(["nvcc", "--list-gpu-code"], stdout=subprocess.PIPE, text=True).stdout
    arch_flag = f"-arch=sm_{major}{minor}" if f"sm_{major}{minor}" in nvcc_codes else "-arch=sm_90"

    ext_ladder = load(
        name=f"ladder_sm{major}{minor}",
        sources=["/root/repo/src/cuda/ladder_kernels.cu", "/root/repo/src/cuda/ladder_bind.cpp"],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
        verbose=False,
    )
    ext_full = load(
        name=f"dp4a_full_sm{major}{minor}",
        sources=["/root/repo/src/cuda/dp4a_kernels.cu", "/root/repo/src/cuda/dp4a_bind.cpp"],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
        verbose=False,
    )

    def measure_unrolled(fn, n_bufs, iters=60):
        st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(3): fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g): fn()
        torch.cuda.current_stream().wait_stream(st)
        for _ in range(15): g.replay()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters): g.replay()
        e1.record()
        torch.cuda.synchronize()
        us = (e0.elapsed_time(e1) / (iters * float(n_bufs))) * 1000.0
        del g
        return us

    rows = []
    for b, sp in [(1, 64), (32, 8)]:
        s, h_q, h_kv, d = 8192, 24, 8, 128
        one_i8_mb = 2 * b * s * h_kv * d / (1024 * 1024)
        n_bufs = 1 if one_i8_mb > max(l2_mb, 64.0) * 2.0 else min(12, max(4, math.ceil((max(l2_mb, 64.0) * 2.2) / one_i8_mb)))

        q = torch.randn((b, h_kv, 3, d), device="cuda", dtype=torch.float16)
        sk = torch.ones((h_kv, d), device="cuda", dtype=torch.float32) * 0.03
        qi8 = torch.randint(-128, 127, (b, h_kv, 3, d), device="cuda", dtype=torch.int8)
        qsc = torch.ones((b, h_kv, 3), device="cuda", dtype=torch.float32) * 0.01

        ki8_l = [torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8) for _ in range(n_bufs)]
        vi8_l = [torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8) for _ in range(n_bufs)]
        sv_l = [torch.ones((b, s, h_kv), device="cuda", dtype=torch.float16) * 0.03 for _ in range(n_bufs)]
        mo = torch.empty((b, h_kv, sp, 3, d), device="cuda", dtype=torch.float32)
        ml = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
        ms = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
        fo = torch.empty((b, h_q, d), device="cuda", dtype=torch.float16)

        print(f"\n5-rung ladder on {props.name} (b={b}, sp={sp}, n_bufs={n_bufs}):")
        rungs = [(1, "r1_load_only"), (2, "r2_load_unpack_v"), (3, "r3_dp4a_qk"), (4, "r4_online_softmax")]
        for r_id, r_name in rungs:
            lat = measure_unrolled(lambda rid=r_id: [ext_ladder.run_ladder_rung(
                rid, qi8, qsc, ki8_l[i], vi8_l[i], sv_l[i], mo, ml, ms, sp) for i in range(n_bufs)], n_bufs, 80 if b == 1 else 30)
            print(f"  {r_name:<20} : {lat:7.2f} us")
            rows.append([props.name, f"sm_{major}{minor}", b, sp, r_name, round(lat, 2)])

        lat_full = measure_unrolled(lambda: [ext_full.launch_dp4a_gqa_attn(
            q, sk, ki8_l[i], vi8_l[i], sv_l[i], qi8, qsc, mo, ml, ms, fo, sp) for i in range(n_bufs)], n_bufs, 80 if b == 1 else 30)
        print(f"  {'r5_full_dp4a_attn':<20} : {lat_full:7.2f} us")
        rows.append([props.name, f"sm_{major}{minor}", b, sp, "r5_full_dp4a_attn", round(lat_full, 2)])
        del ki8_l, vi8_l, sv_l
        torch.cuda.empty_cache()

    out = io.StringIO()
    csv.writer(out).writerows([["gpu", "sm_arch", "batch", "splits", "rung", "us"]] + rows)
    return {"tag": f"sm{major}{minor}", "csv": out.getvalue()}


@app.local_entrypoint()
def main(gpu: str = "B200"):
    res = run_ladder.with_options(gpu=gpu).remote()
    os.makedirs("results/cross_arch", exist_ok=True)
    p = f"results/cross_arch/ladder_{gpu.lower()}_{res['tag']}.csv"
    with open(p, "w") as f:
        f.write(res["csv"])
    print(f"saved {p}")
