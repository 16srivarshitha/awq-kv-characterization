import os
import modal

app = modal.App("wikitext2-int4-ppl")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .pip_install("torch", "transformers", "datasets", "accelerate", "huggingface_hub", "sentencepiece")
    .add_local_dir("bench", remote_path="/root/repo/bench", ignore=["**/__pycache__", "results*", "plots*"])
)


@app.function(image=image, gpu="H100", timeout=1800)
def run_ppl(hf_token: str = ""):
    import subprocess, sys
    os.chdir("/root/repo")
    env = os.environ.copy()
    if hf_token:
        env["HF_TOKEN"] = hf_token
    res = subprocess.run(
        [sys.executable, "bench/eval/eval_wikitext2_int4_ppl.py"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    print(res.stdout)
    csv_path = "/root/repo/results/csv/wikitext2_int4_ppl.csv"
    return open(csv_path).read() if os.path.exists(csv_path) else ""


@app.local_entrypoint()
def main():
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        tok_file = os.path.expanduser("~/.cache/huggingface/token")
        if os.path.exists(tok_file):
            tok = open(tok_file).read().strip()
    if not tok:
        raise RuntimeError("set HF_TOKEN=hf_... before running so meta-llama/Llama-3.2-3B-Instruct can download")
    csv_data = run_ppl.remote(hf_token=tok)
    if csv_data:
        os.makedirs("results/csv", exist_ok=True)
        out = "results/csv/wikitext2_int4_ppl.csv"
        with open(out, "w") as f:
            f.write(csv_data)
        print(f"saved {out}")