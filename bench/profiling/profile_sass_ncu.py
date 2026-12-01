import os, sys, modal

app = modal.App("dp4a-sass-ncu-table")
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .pip_install("torch", "ninja", "numpy")
    .add_local_dir("src", remote_path="/root/repo/src", ignore=["**/__pycache__"])
)

WORKER_CODE = """
import os, subprocess, sys, torch
from torch.utils.cpp_extension import load

os.environ["CUDA_HOME"] = "/usr/local/cuda"
dev = "cuda:0"
major, minor = torch.cuda.get_device_capability(0)
nvcc_codes = subprocess.run(["nvcc", "--list-gpu-code"], stdout=subprocess.PIPE, text=True).stdout
target_sm = f"sm_{major}{minor}"
arch_flag = f"-arch={target_sm}" if target_sm in nvcc_codes else "-arch=sm_90"

ext = load(
    name=f"dp4a_prof_sm{major}{minor}",
    sources=["/root/repo/src/cuda/dp4a_kernels.cu", "/root/repo/src/cuda/dp4a_bind.cpp"],
    extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
    verbose=False,
)

variant = int(sys.argv[1])
b, s, sp = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
h_q, h_kv, d = 24, 8, 128

torch.manual_seed(42)
q = torch.randn((b, h_q, d), device=dev, dtype=torch.float16)
k_fp16 = torch.randn((b, s, h_kv, d), device=dev, dtype=torch.float16)
v_fp16 = torch.randn((b, s, h_kv, d), device=dev, dtype=torch.float16)
s_k = (k_fp16.abs().amax(dim=(0, 1)) / 127.0).float().contiguous()
k_int8 = torch.clamp(torch.round(k_fp16 / s_k.view(1, 1, h_kv, d)), -128, 127).to(torch.int8).contiguous()
s_v_tok = (v_fp16.abs().amax(dim=-1) / 127.0).clamp(min=1e-8).half().contiguous()
v_int8 = torch.clamp(torch.round(v_fp16 / s_v_tok.unsqueeze(-1)), -128, 127).to(torch.int8).contiguous()
q_simt = q.view(b, h_kv, 3, d).contiguous()
mo_s = torch.empty((b, h_kv, sp, 3, d), device=dev, dtype=torch.float32)
ml_s = torch.empty((b, h_kv, sp, 3), device=dev, dtype=torch.float32)
ms_s = torch.empty((b, h_kv, sp, 3), device=dev, dtype=torch.float32)
fo = torch.empty((b, h_q, d), device=dev, dtype=torch.float16)
qi8_b = torch.empty((b, h_kv, 3, d), device=dev, dtype=torch.int8)
qsc_b = torch.empty((b, h_kv, 3), device=dev, dtype=torch.float32)

for _ in range(3):
    ext.launch_dp4a_variant(variant, q_simt, s_k, k_int8, v_int8, s_v_tok, qi8_b, qsc_b, mo_s, ml_s, ms_s, fo, sp)
torch.cuda.synchronize()

torch.cuda.cudart().cudaProfilerStart()
ext.launch_dp4a_variant(variant, q_simt, s_k, k_int8, v_int8, s_v_tok, qi8_b, qsc_b, mo_s, ml_s, ms_s, fo, sp)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
"""

@app.function(image=image, timeout=600)
def run_sass_and_ncu():
    import csv, io, re, subprocess, torch

    with open("/tmp/ncu_worker.py", "w") as f:
        f.write(WORKER_CODE)

    kernels = {
        "orig": "dp4a_split_kv_stage1_kernel",
        "reg_prefetch": "dp4a_split_kv_stage1_reg_prefetch_kernel",
        "cp_async": "dp4a_split_kv_stage1_cp_async_kernel",
    }

    # 1. Static SASS & resource extraction (registers, LDG, LDGSTS, BAR.SYNC) for sm_90 & sm_100
    sass_stats = {}
    nvcc_codes = subprocess.run(["nvcc", "--list-gpu-code"], stdout=subprocess.PIPE, text=True).stdout
    for arch in ["sm_90", "sm_100"]:
        if arch.replace("sm_", "") not in nvcc_codes:
            continue
        cubin = f"/tmp/dp4a_{arch}.cubin"
        res_comp = subprocess.run(
            ["nvcc", "-O3", "--use_fast_math", f"-arch={arch}", "--ptxas-options=-v", "-cubin", "/root/repo/src/cuda/dp4a_kernels.cu", "-o", cubin],
            capture_output=True, text=True, check=True,
        )
        ptxas_log = res_comp.stderr
        sass = subprocess.check_output(["cuobjdump", "--dump-sass", cubin], text=True)
        blocks = re.split(r"\n\s*Function\s*:\s*", sass)
        for vname, sym in kernels.items():
            fn_sass = next((blk for blk in blocks if sym in blk.splitlines()[0]), "")
            ldg = len(re.findall(r"\bLDG(?:\.[A-Z0-9]+)*\b", fn_sass))
            ldgsts = len(re.findall(r"\bLDGSTS(?:\.[A-Z0-9]+)*\b", fn_sass))
            barsync = len(re.findall(r"\bBAR\.SYNC\b", fn_sass))
            reg_m = re.search(rf"Function properties for .*?{sym}.*?\n.*?Used (\d+) registers", ptxas_log, re.S)
            regs_static = int(reg_m.group(1)) if reg_m else -1
            sass_stats[(arch, vname)] = (regs_static, ldg, ldgsts, barsync)

    # 2. Runtime ncu profiling on current hardware
    major, minor = torch.cuda.get_device_capability(0)
    active_arch = f"sm_{major}{minor}"

    # Pre-compile extension once before ncu runs
    subprocess.run(["python3", "/tmp/ncu_worker.py", "0", "1", "8192", "64"], check=True)

    # Query valid stall metric names for this exact chip
    q_proc = subprocess.run(["ncu", "--query-metrics"], capture_output=True, text=True)
    avail = q_proc.stdout

    def pick_metric(candidates):
        for c in candidates:
            if c.split(".")[0] in avail:
                return c
        return candidates[0]

    m_short = pick_metric([
        "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.pct",
        "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio",
        "smsp__warps_issue_stalled_short_scoreboard_per_issue_active.pct",
    ])
    m_wait = pick_metric([
        "smsp__average_warps_issue_stalled_wait_per_issue_active.pct",
        "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio",
        "smsp__warps_issue_stalled_wait_per_issue_active.pct",
    ])
    m_barrier = pick_metric([
        "smsp__average_warps_issue_stalled_barrier_per_issue_active.pct",
        "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
        "smsp__warps_issue_stalled_barrier_per_issue_active.pct",
    ])

    metrics = [
        "launch__registers_per_thread",
        "launch__occupancy_limit_registers",
        "sm__warps_active.avg.pct_of_peak_sustained_active",
        m_short,
        m_wait,
        m_barrier,
    ]

    ncu_rows = []
    ncu_error_msg = ""
    for (b, s, sp) in [(1, 8192, 64), (32, 8192, 2)]:
        for vid, (vname, sym) in enumerate(kernels.items()):
            regs_st, ldg, ldgsts, barsync = sass_stats.get((active_arch, vname), (-1, "-", "-", "-"))
            cmd = [
                "ncu", "--csv", "--clock-control", "none",
                "--target-processes", "all", "--profile-from-start", "off",
                "--kernel-name", f"regex:{sym}",
                "--metrics", ",".join(metrics),
                "python3", "/tmp/ncu_worker.py", str(vid), str(b), str(s), str(sp),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                ncu_error_msg = f"ncu exit {proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()}"
                ncu_rows.append([
                    active_arch, b, s, sp, vname,
                    regs_st, ldg, ldgsts, barsync,
                    "blocked_by_container", "blocked_by_container",
                    "blocked_by_container", "blocked_by_container", "blocked_by_container",
                ])
                continue

            lines = [ln for ln in proc.stdout.splitlines() if ln and not ln.startswith("==")]
            parsed = {}
            for row in csv.DictReader(lines):
                mname = row.get("Metric Name", "")
                mval = row.get("Metric Value", "")
                if mname:
                    parsed[mname] = mval

            ncu_rows.append([
                active_arch, b, s, sp, vname,
                parsed.get("launch__registers_per_thread", regs_st),
                ldg, ldgsts, barsync,
                parsed.get("sm__warps_active.avg.pct_of_peak_sustained_active", ""),
                parsed.get("launch__occupancy_limit_registers", ""),
                parsed.get(m_short, ""),
                parsed.get(m_wait, ""),
                parsed.get(m_barrier, ""),
            ])

    sass_buf = io.StringIO()
    sw = csv.writer(sass_buf)
    sw.writerow(["arch", "variant", "regs_per_thread", "LDG_count", "LDGSTS_count", "BAR_SYNC_count"])
    for (arch, vname), (regs_st, ldg, ldgsts, barsync) in sorted(sass_stats.items()):
        sw.writerow([arch, vname, regs_st, ldg, ldgsts, barsync])

    ncu_buf = io.StringIO()
    nw = csv.writer(ncu_buf)
    nw.writerow([
        "arch", "batch", "seq_len", "splits", "variant",
        "regs_per_thread", "LDG", "LDGSTS", "BAR_SYNC",
        "achieved_occupancy_pct", "occupancy_limit_registers",
        "stall_short_scoreboard", "stall_wait", "stall_barrier",
    ])
    nw.writerows(ncu_rows)
    return sass_buf.getvalue(), ncu_buf.getvalue(), ncu_error_msg

@app.local_entrypoint()
def main(gpu: str = "H100"):
    sass_csv, ncu_csv, err = run_sass_and_ncu.with_options(gpu=gpu).remote()
    os.makedirs("results/cross_arch", exist_ok=True)
    gpu_tag = gpu.strip().lower().replace(":", "_")
    with open("results/cross_arch/sass_instruction_counts.csv", "w", newline="") as f:
        f.write(sass_csv)
    ncu_path = f"results/cross_arch/ncu_dp4a_variants_{gpu_tag}.csv"
    with open(ncu_path, "w", newline="") as f:
        f.write(ncu_csv)
    print("Saved sass_instruction_counts.csv and", ncu_path)
    if err:
        print("\n[NCU DIAGNOSTIC]:", err)
    print("\n--- SASS COUNTS ---\n" + sass_csv)
    print("--- NCU TABLE ---\n" + ncu_csv)