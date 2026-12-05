import logging
import os
import re
import torch
from torch.utils.cpp_extension import load

from vllm.v1.attention.backend import AttentionLayer, AttentionType
from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionImpl,
    TritonAttentionMetadata,
)
from vllm.v1.attention.ops.triton_unified_attention import unified_attention
from vllm.v1.kv_cache_interface import KVQuantMode

logger = logging.getLogger(__name__)

CUDA_EXT = None
_SHARED_WORKSPACES: dict[torch.device, dict[str, torch.Tensor]] = {}
_SK_CACHE: dict[str, dict] | None = None
_WARNED_DEFAULT_SK = False


def get_paged_ext():
    global CUDA_EXT
    if CUDA_EXT is None:
        major, minor = torch.cuda.get_device_capability(0)
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        cuda_src = os.path.join(repo_root, "src", "cuda", "dp4a_paged.cu")
        bind_src = os.path.join(repo_root, "src", "cuda", "dp4a_paged_bind.cpp")

        CUDA_EXT = load(
            name=f"dp4a_paged_ext_sm{major}{minor}_v2",
            sources=[cuda_src, bind_src],
            extra_cuda_cflags=["-O3", "--use_fast_math", f"-arch=sm_{major}{minor}"],
            verbose=False,
        )
    return CUDA_EXT


def _get_shared_workspaces(
    device: torch.device, b: int, splits: int, num_kv_heads: int, head_size: int
) -> dict[str, torch.Tensor]:
    # All attention layers execute sequentially on the same stream.
    # Allocate up to max(512, b) once so CUDA graph capture never frees
    # an earlier smaller workspace buffer.
    ws = _SHARED_WORKSPACES.get(device)
    req_b = max(512, b)
    req_splits = max(32, splits)
    if (
        ws is None
        or ws["mid_out"].shape[0] < req_b
        or ws["mid_out"].shape[2] < req_splits
    ):
        ws = {
            "mid_out": torch.empty(
                (req_b, num_kv_heads, req_splits, 3, head_size),
                device=device,
                dtype=torch.float32,
            ),
            "mid_lse": torch.empty(
                (req_b, num_kv_heads, req_splits, 3),
                device=device,
                dtype=torch.float32,
            ),
            "mid_sum": torch.empty(
                (req_b, num_kv_heads, req_splits, 3),
                device=device,
                dtype=torch.float32,
            ),
            "qi8": torch.empty(
                (req_b, num_kv_heads, 3, head_size),
                device=device,
                dtype=torch.int8,
            ),
            "qsc": torch.empty(
                (req_b, num_kv_heads, 3),
                device=device,
                dtype=torch.float32,
            ),
        }
        _SHARED_WORKSPACES[device] = ws
    return ws


def _load_calibrated_sk(layer: torch.nn.Module, num_kv_heads: int, head_size: int, device: torch.device) -> torch.Tensor:
    global _SK_CACHE, _WARNED_DEFAULT_SK
    sk_path = os.environ.get("DP4A_SK_PATH", "").strip()
    if sk_path:
        if _SK_CACHE is None:
            _SK_CACHE = torch.load(sk_path, map_location="cpu", weights_only=True)
        layer_name = getattr(layer, "layer_name", "")
        if isinstance(_SK_CACHE, dict):
            if layer_name in _SK_CACHE:
                return _SK_CACHE[layer_name].to(device=device, dtype=torch.float32).contiguous()
            m = re.search(r"layers\.(\d+)", layer_name)
            if m is not None:
                idx = int(m.group(1))
                for key in (idx, str(idx)):
                    if key in _SK_CACHE:
                        return _SK_CACHE[key].to(device=device, dtype=torch.float32).contiguous()
        elif isinstance(_SK_CACHE, torch.Tensor):
            m = re.search(r"layers\.(\d+)", layer_name)
            if m is not None:
                idx = int(m.group(1))
                if idx < _SK_CACHE.shape[0]:
                    return _SK_CACHE[idx].to(device=device, dtype=torch.float32).contiguous()

    if not _WARNED_DEFAULT_SK:
        logger.warning(
            "DP4A_SK_PATH not set or layer not found; falling back to default s_k=0.1. "
            "Set DP4A_SK_PATH to calibrated [num_kv_heads, head_size] per-channel scales for full accuracy."
        )
        _WARNED_DEFAULT_SK = True
    return torch.full((num_kv_heads, head_size), 0.1, device=device, dtype=torch.float32)


class DP4APagedAttentionImpl(TritonAttentionImpl):
    """
    Drop-in vLLM Attention Implementation using unified INT8 KV cache storage:
    - Storage: carves [K_int8(16,8,128) | V_int8(16,8,128) | sv_f32(16,8)] inside each
      vLLM kv_cache block (zero extra KV VRAM, works with both --kv-cache-dtype auto
      and --kv-cache-dtype int8_per_token_head).
    - Write (do_kv_cache_update): quantize-on-write via slot_mapping (static s_k, dynamic sv).
    - Decode (max_query_len == 1): 1-warp __dp4a reg-prefetch CUDA kernel.
    - Prefill / Mixed batches (max_query_len > 1): pre-scales Q by s_k and dispatches to
      vLLM unified_attention(KVQuantMode.INT8_PER_TOKEN_HEAD) over the exact same INT8 cache.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._dp4a_shape_ok = (
            self.num_heads == 24
            and self.num_kv_heads == 8
            and self.head_size == 128
            and self.num_queries_per_kv == 3
            and self.attn_type == AttentionType.DECODER
        )
        self.paged_ext = get_paged_ext() if self._dp4a_shape_ok else None
        self._s_k: torch.Tensor | None = None
        self._s_k_q: torch.Tensor | None = None
        self._k_cache_i8: torch.Tensor | None = None
        self._v_cache_i8: torch.Tensor | None = None
        self._sv_cache_f32: torch.Tensor | None = None
        self._k_scale_ones: torch.Tensor | None = None
        self._cached_kv_ptr: int = 0

    def _is_dp4a_active(self, kv_cache: torch.Tensor, dtype: torch.dtype) -> bool:
        return (
            self._dp4a_shape_ok
            and kv_cache.shape[2] == 16
            and dtype in (torch.float16, torch.bfloat16)
        )

    def _ensure_sk(self, layer: torch.nn.Module, device: torch.device, q_dtype: torch.dtype) -> None:
        if self._s_k is None:
            self._s_k = _load_calibrated_sk(layer, self.num_kv_heads, self.head_size, device)
        if self._s_k_q is None or self._s_k_q.dtype != q_dtype:
            # Repeat per-KV-head channel scale across G=3 query heads -> [1, 24, 128]
            self._s_k_q = (
                self._s_k.unsqueeze(1)
                .expand(self.num_kv_heads, self.num_queries_per_kv, self.head_size)
                .reshape(1, self.num_heads, self.head_size)
                .to(dtype=q_dtype)
                .contiguous()
            )

    def _ensure_int8_cache_views(self, kv_cache: torch.Tensor) -> None:
        ptr = kv_cache.data_ptr()
        if self._k_cache_i8 is not None and ptr == self._cached_kv_ptr:
            return

        num_blocks, nkv, block_size, _ = kv_cache.shape
        elem_sz = kv_cache.element_size()
        base_byte_off = kv_cache.storage_offset() * elem_sz
        block_bytes = kv_cache.stride(0) * elem_sz

        k_bytes = block_size * nkv * self.head_size        # 16 * 8 * 128 = 16384
        sv_bytes = block_size * nkv * 4                    # 16 * 8 * 4   = 512
        req_bytes = 2 * k_bytes + sv_bytes                 # 33280
        assert block_bytes >= req_bytes, (
            f"kv_cache block size {block_bytes}B < required {req_bytes}B"
        )
        assert base_byte_off % 16 == 0 and block_bytes % 16 == 0, (
            f"kv_cache must be 16-byte aligned per block (base={base_byte_off}, stride={block_bytes})"
        )

        raw = kv_cache.untyped_storage()
        base_i8 = torch.tensor([], dtype=torch.int8, device=kv_cache.device).set_(raw)
        base_f32 = torch.tensor([], dtype=torch.float32, device=kv_cache.device).set_(raw)

        self._k_cache_i8 = torch.as_strided(
            base_i8,
            size=(num_blocks, block_size, nkv, self.head_size),
            stride=(block_bytes, nkv * self.head_size, self.head_size, 1),
            storage_offset=base_byte_off,
        )
        self._v_cache_i8 = torch.as_strided(
            base_i8,
            size=(num_blocks, block_size, nkv, self.head_size),
            stride=(block_bytes, nkv * self.head_size, self.head_size, 1),
            storage_offset=base_byte_off + k_bytes,
        )
        self._sv_cache_f32 = torch.as_strided(
            base_f32,
            size=(num_blocks, block_size, nkv),
            stride=(block_bytes // 4, nkv, 1),
            storage_offset=(base_byte_off + 2 * k_bytes) // 4,
        )
        self._k_scale_ones = torch.ones(
            (1, 1, 1), dtype=torch.float32, device=kv_cache.device
        ).expand(num_blocks, block_size, nkv)
        self._cached_kv_ptr = ptr

    def do_kv_cache_update(
        self,
        layer: AttentionLayer,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ):
        if self.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            return
        if not self._is_dp4a_active(kv_cache, key.dtype):
            return super().do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)

        self._ensure_int8_cache_views(kv_cache)
        self._ensure_sk(layer, key.device, key.dtype)
        self.paged_ext.quantize_and_write_paged_kv(
            key,
            value,
            self._s_k,
            slot_mapping,
            self._k_cache_i8,
            self._v_cache_i8,
            self._sv_cache_f32,
        )

    def fused_rope_kvcache_supported(self):
        return False

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TritonAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if output_block_scale is not None:
            raise NotImplementedError("fused block_scale output quantization is not supported")
        if attn_metadata is None:
            return output.fill_(0)

        assert attn_metadata.use_cascade is False

        if self.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER) or not self._is_dp4a_active(
            kv_cache, query.dtype
        ):
            return super().forward(
                layer, query, key, value, kv_cache, attn_metadata, output, output_scale, output_block_scale
            )

        self._ensure_int8_cache_views(kv_cache)
        self._ensure_sk(layer, query.device, query.dtype)

        max_q = attn_metadata.max_query_len
        b = attn_metadata.seq_lens.shape[0]

        # Pure decode fast path (G=3, D=128, H_kv=8, page_size=16, standard decoder)
        can_use_dp4a_decode = (
            max_q == 1
            and self.alibi_slopes is None
            and self.sinks is None
            and self.logits_soft_cap == 0
            and self.sliding_window == (-1, -1)
            and output_scale is None
            and attn_metadata.mm_prefix_range_tensor is None
            and attn_metadata.rswa_prefix_lens is None
        )
        if can_use_dp4a_decode:
            num_sms = torch.cuda.get_device_properties(query.device).multi_processor_count
            if num_sms >= 100:
                splits = 32 if b <= 2 else (16 if b <= 8 else 8)
            else:
                splits = 16 if b <= 8 else 4
            ws = _get_shared_workspaces(query.device, b, splits, self.num_kv_heads, self.head_size)

            q_in = query[:b].view(b, self.num_heads, self.head_size)
            out_view = output[:b].view(b, self.num_heads, self.head_size)

            self.paged_ext.launch_dp4a_paged_decode(
                q_in,
                self._s_k,
                self._k_cache_i8,
                self._v_cache_i8,
                self._sv_cache_f32,
                attn_metadata.block_table,
                attn_metadata.seq_lens,
                ws["qi8"][:b],
                ws["qsc"][:b],
                ws["mid_out"][:b, :, :splits],
                ws["mid_lse"][:b, :, :splits],
                ws["mid_sum"][:b, :, :splits],
                out_view,
                splits,
                self.scale,
            )
            return output

        # Prefill / mixed prefill+decode / special features:
        # Run vLLM unified_attention directly on the same INT8 cache with Q pre-scaled by s_k.
        num_actual_tokens = attn_metadata.num_actual_tokens
        q_scaled = (query[:num_actual_tokens] * self._s_k_q).to(query.dtype)

        unified_attention(
            q=q_scaled,
            k=self._k_cache_i8,
            v=self._v_cache_i8,
            out=output[:num_actual_tokens],
            cu_seqlens_q=attn_metadata.query_start_loc,
            max_seqlen_q=max_q,
            seqused_k=attn_metadata.seq_lens,
            max_seqlen_k=attn_metadata.max_seq_len,
            softmax_scale=self.scale,
            causal=attn_metadata.causal,
            alibi_slopes=self.alibi_slopes,
            use_alibi_sqrt=self.use_alibi_sqrt,
            window_size=self.sliding_window,
            block_table=attn_metadata.block_table,
            softcap=self.logits_soft_cap,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            seq_threshold_3D=attn_metadata.seq_threshold_3D,
            num_par_softmax_segments=attn_metadata.num_par_softmax_segments,
            softmax_segm_output=attn_metadata.softmax_segm_output,
            softmax_segm_max=attn_metadata.softmax_segm_max,
            softmax_segm_expsum=attn_metadata.softmax_segm_expsum,
            sinks=self.sinks,
            output_scale=output_scale,
            mm_prefix_range=attn_metadata.mm_prefix_range_tensor,
            rswa_prefix_lens=attn_metadata.rswa_prefix_lens,
            rswa_window=attn_metadata.rswa_window,
            kv_quant_mode=KVQuantMode.INT8_PER_TOKEN_HEAD,
            k_scale_cache=self._k_scale_ones,
            v_scale_cache=self._sv_cache_f32,
            chunk_lookback=self.chunk_lookback,
            use_td=False,
            mm_prefix_clamp_sliding_window=getattr(
                layer, "mm_prefix_clamp_sliding_window", False
            ),
        )
        return output


@register_backend(AttentionBackendEnum.TRITON_ATTN)
class DP4APagedAttentionBackend(TritonAttentionBackend):
    """Overrides vLLM's TRITON_ATTN backend with our unpadded DP4A INT8 KV engine."""

    @staticmethod
    def get_name() -> str:
        return "TRITON_ATTN"

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int]:
        return [16]

    @classmethod
    def supports_block_size(cls, block_size: int | None) -> bool:
        if block_size is None:
            return True
        return block_size == 16

    @staticmethod
    def get_impl_cls() -> type[DP4APagedAttentionImpl]:
        return DP4APagedAttentionImpl