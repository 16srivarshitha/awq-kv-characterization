import math, os, sys, torch
from torch.utils.cpp_extension import load

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, repo_root)

major, minor = torch.cuda.get_device_capability(0)
ext = load(
    name=f"dp4a_paged_sm{major}{minor}",
    sources=[os.path.join(repo_root, "src/cuda/dp4a_paged.cu"), os.path.join(repo_root, "src/cuda/dp4a_paged_bind.cpp")],
    extra_cuda_cflags=["-O3", "--use_fast_math", f"-arch=sm_{major}{minor}"],
    verbose=False,
)

dev = "cuda:0"
torch.manual_seed(0)
b, h_q, h_kv, d, block_size = 4, 24, 8, 128, 16
seq_lens = torch.tensor([8192, 4097, 133, 19], device=dev, dtype=torch.int32)
max_s = int(seq_lens.max().item())
max_blocks = (max_s + block_size - 1) // block_size
num_blocks = b * max_blocks + 32

# vLLM NHD kv_cache shape: (num_blocks, 2, block_size, h_kv, d)
kv_cache = torch.empty((num_blocks, 2, block_size, h_kv, d), device=dev, dtype=torch.int8)
k_cache, v_cache = kv_cache[:, 0], kv_cache[:, 1]
sv_cache = torch.empty((num_blocks, block_size, h_kv), device=dev, dtype=torch.float16)

# Shuffled physical block allocation (non-contiguous!)
perm = torch.randperm(num_blocks, device=dev, dtype=torch.int32)
block_tables = perm[: b * max_blocks].view(b, max_blocks).contiguous()

k_ref_list, v_ref_list = [], []
q = torch.randn((b, h_q, d), device=dev, dtype=torch.float16)
s_k = (torch.rand((h_kv, d), device=dev, dtype=torch.float32) * 0.04 + 0.01).contiguous()

# Scatter tokens using paged_quantize_kv_write (including slot=-1 padding test)
for bi in range(b):
    sl = int(seq_lens[bi].item())
    kb = torch.randn((sl, h_kv, d), device=dev, dtype=torch.float16)
    vb = torch.randn((sl, h_kv, d), device=dev, dtype=torch.float16)
    k_ref_list.append(kb)
    v_ref_list.append(vb)
    slots = torch.cat([
        torch.tensor([int(block_tables[bi, t // block_size]) * block_size + (t % block_size) for t in range(sl)], device=dev, dtype=torch.int64),
        torch.tensor([-1, -1], device=dev, dtype=torch.int64),
    ])
    kb_pad = torch.cat([kb, torch.zeros((2, h_kv, d), device=dev, dtype=torch.float16)], dim=0)
    vb_pad = torch.cat([vb, torch.zeros((2, h_kv, d), device=dev, dtype=torch.float16)], dim=0)
    ext.paged_quantize_kv_write(kb_pad, vb_pad, s_k, slots, k_cache, v_cache, sv_cache)

sp = 16
qi8 = torch.empty((b, h_kv, 3, d), device=dev, dtype=torch.int8)
qsc = torch.empty((b, h_kv, 3), device=dev, dtype=torch.float32)
mo = torch.empty((b, h_kv, sp, 3, d), device=dev, dtype=torch.float32)
ml = torch.empty((b, h_kv, sp, 3), device=dev, dtype=torch.float32)
ms = torch.empty((b, h_kv, sp, 3), device=dev, dtype=torch.float32)
out = torch.empty((b, h_q, d), device=dev, dtype=torch.float16)

ext.paged_dp4a_attn(q, s_k, k_cache, v_cache, sv_cache, block_tables, seq_lens, qi8, qsc, mo, ml, ms, out, sp, 1.0 / math.sqrt(d))
torch.cuda.synchronize()

for bi in range(b):
    sl = int(seq_lens[bi].item())
    qe = q[bi].view(h_q, 1, d)
    ke = k_ref_list[bi].repeat_interleave(3, dim=1).transpose(0, 1)
    ve = v_ref_list[bi].repeat_interleave(3, dim=1).transpose(0, 1)
    ref = torch.matmul(torch.softmax(torch.matmul(qe, ke.transpose(-1, -2)) / math.sqrt(d), dim=-1), ve).squeeze(1)
    rel_l2 = ((out[bi] - ref).norm() / ref.norm()).item()
    print(f"seq {bi} (len={sl:4d}, shuffled blocks): rel_l2 vs FP16 = {rel_l2:.2e}")