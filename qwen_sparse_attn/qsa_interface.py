# Adapted from deepseek-ai/FlashMLA(https://github.com/deepseek-ai/FlashMLA)
# Source port for the Mars X201 / HTHPCC stack: the dispatch target is the
# Triton reference dataflow (qsa_kernels.qsa_fwd_paged) instead of the
# vendor's native qsa_fwd_paged extension. API contract unchanged.
from typing import Optional
import torch

from qwen_sparse_attn.qsa_kernels import qsa_fwd_paged


def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    out: Optional[torch.Tensor] = None,
    compress_ratio: Optional[int] = None,
    selection_count_hint: Optional[int] = None,
) -> torch.Tensor:
    """
    Sparse paged GQA attention over paged BF16 K/V caches.

    This is a single, non-batched launch returning the attention output. It
    reads K/V from a paged cache addressed through a per-request block table,
    matching the dataflow of the Triton
    ``qsa_sparse_paged_attention`` reference kernel.

    Args:
        q: [s_q, h_q, d], bfloat16. One row per query token.
        k_cache: [num_cache_blocks, page_block_size, h_kv, d], bfloat16.
        v_cache: same shape/layout as k_cache.
        logical_indices: [s_q, topk + 1], int32. PACKED selection buffer: the
            first `topk` columns are logical token indices for the row, and the
            trailing column holds the row's valid-entry count (never a token
            index). Invalid selections should be -1 or out of range.
        block_table: [num_requests, page_table_width], int32. Maps a logical
            page (logical_token // page_block_size) to a physical cache block.
        token_to_req: [s_q], int32. Maps each query row to its request id.
        use_prefill_config: scheduling hint kept for upstream call parity.
        out: optional pre-allocated output [s_q, h_q, d], bfloat16, contiguous
            on the last dim. If provided, the result is written into this buffer.
        compress_ratio: optional QSA group compression ratio.
        selection_count_hint: optional host-side length hint used only to avoid
            idle split programs; never truncates attention coverage.

    Returns:
        out: [s_q, h_q, d], bfloat16.
    """
    assert q.ndim == 3, "q must be [s_q, h_q, d]"
    assert k_cache.ndim == 4 and v_cache.shape == k_cache.shape, \
        "k_cache must be [pages, page_size, h_kv, d] and v_cache must match"
    assert logical_indices.ndim == 2 and logical_indices.shape[0] == q.shape[0], \
        "logical_indices must have one row per query"
    assert logical_indices.shape[1] >= 2, \
        "packed logical_indices need selection columns plus the count column"
    assert block_table.ndim == 2, "block_table must be [num_requests, page_table_width]"
    assert token_to_req.shape == (q.shape[0],), "token_to_req must have one entry per query row"
    assert q.shape[2] == k_cache.shape[3], "q and kv head_dim mismatch"
    assert q.shape[1] % k_cache.shape[2] == 0, "h_q must be divisible by h_kv"
    assert q.dtype == k_cache.dtype == v_cache.dtype == torch.bfloat16, \
        "only support bf16 q/k/v for now"
    assert logical_indices.dtype == block_table.dtype == token_to_req.dtype == torch.int32, \
        "logical_indices/block_table/token_to_req must be int32"

    assert q.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
    assert logical_indices.stride(1) == block_table.stride(1) == 1
    assert token_to_req.stride(0) == 1

    return qsa_fwd_paged(
        q, k_cache, v_cache, logical_indices, block_table, token_to_req,
        use_prefill_config, out, compress_ratio, selection_count_hint,
    )