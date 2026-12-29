# SPDX-License-Identifier: MIT

# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Dense and sparse paged MQA logits on gfx936/gfx938."""

from typing import Optional

import torch

from . import op


def page_mqa_logits_sparse_mask(
    q: torch.Tensor,
    fused_kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    max_model_len: int,
    *,
    clean_logits: bool = True,
    num_warps: int = 4,
    persistent_ctas: int = 0,
):
    """Return FP32 sparse values and a packed INT16 mask for independent rows.

    Only values with a set mask bit within the row's context are initialized.
    Each mask element covers 16 tokens; this is not a dense logits output.
    """
    return op.page_mqa_logits_sparse_mask(
        q, fused_kv_cache, weights, context_lens, block_table, max_model_len,
        clean_logits, num_warps, persistent_ctas,
    )


def page_mqa_logits_sparse_mask_grouped(
    q: torch.Tensor,
    fused_kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    max_model_len: int,
    *,
    clean_logits: bool = True,
    num_warps: int = 4,
    persistent_ctas: int = 0,
    group_size: int = 5,
):
    """Sparse MQA with independent rows (1) or groups of 3/4/5/6 rows.

    Rows in a group must have identical block-table contents. Q scales must
    be folded into weights. The sparse output contract matches the ungrouped API.
    """
    return op.page_mqa_logits_sparse_mask_grouped(
        q, fused_kv_cache, weights, context_lens, block_table, max_model_len,
        clean_logits, num_warps, persistent_ctas, group_size,
    )


def page_mqa_logits_sparse_mask_grouped_int8(
    q: torch.Tensor,
    packed_kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    max_model_len: int,
    *,
    clean_logits: bool = True,
    num_warps: int = 4,
    persistent_ctas: int = 0,
    group_size: int = 5,
):
    """Grouped sparse MQA with packed INT8 KV bytes and FP32 scales in uint8 storage."""
    return op.page_mqa_logits_sparse_mask_grouped_int8(
        q, packed_kv_cache, weights, context_lens, block_table, max_model_len,
        clean_logits, num_warps, persistent_ctas, group_size,
    )


def get_paged_sparse_mqa_logits_metadata(
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    indices: torch.Tensor,
    page_kv: int,
    sparse_kv_block_indices: torch.Tensor,
    qk_dtype: torch.dtype,
    sparse_block_kv: int,
) -> torch.Tensor:
    """Build opaque metadata for the selected blocks of each query.

    Valid candidate indices must be unique and strictly increasing per row.
    Request IDs follow the upstream interface; scheduling is chosen internally.
    Capture this producer with the scorer when mappings change during replay.
    """
    return op.get_paged_sparse_mqa_logits_metadata(
        context_lens, block_table, indices, page_kv,
        sparse_kv_block_indices, qk_dtype, sparse_block_kv,
    )


def fp8_fp4_paged_sparse_mqa_logits(
    q: tuple[torch.Tensor, Optional[torch.Tensor]],
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    metadata: torch.Tensor,
    num_max_sparse_blocks: int,
    sparse_block_kv: int,
) -> torch.Tensor:
    """Score whole candidate blocks with HCU metadata and FP32 weights/logits.

    Unused candidate slots are unspecified. A selected block is written in full.
    """
    return op.fp8_fp4_paged_sparse_mqa_logits(
        q, kv_cache, weights, metadata, num_max_sparse_blocks, sparse_block_kv,
    )


def get_paged_mqa_logits_metadata(
    context_lens: torch.Tensor,
    block_kv: int,
    num_sms: Optional[int] = None,
    indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Plan int32 [B,next_n] lengths or an MXFP4 request stream with indices.

    num_sms is accepted for compatibility. The device determines the CTA budget.
    Capture this producer with the scorer when lengths or request indices change
    between graph replays.
    """
    return op.get_paged_mqa_logits_metadata(context_lens, block_kv, num_sms, indices)


def fp8_fp4_paged_mqa_logits(
    q: tuple[torch.Tensor, Optional[torch.Tensor]],
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    schedule_meta: Optional[torch.Tensor],
    max_context_len: int,
    indices: Optional[torch.Tensor] = None,
    *,
    is_prefill: bool = False,
) -> torch.Tensor:
    """Score paged Q/K with FP32 weights/logits and one length per query.

    For MXFP4, supply packed Q scales. Adjacent equal indices group MXFP4
    queries for KV reuse. For ordinary FP8,
    INT8, BF16 and FP16, supply Q scales as None and use fixed next_n.
    Passing schedule_meta=None prepares scheduling as needed. is_prefill selects the
    existing prefix kernels on HCU.
    Only positions within the causal prefix of each query are defined.
    """
    return op.fp8_fp4_paged_mqa_logits(
        q, kv_cache, weights, context_lens, block_table, schedule_meta, max_context_len,
        indices, is_prefill=is_prefill,
    )


PAGED_MQA_LOGITS_FP4_ABI = int(getattr(op, "PAGED_MQA_LOGITS_FP4_ABI", 0))
PAGED_MQA_LOGITS_FP4_PAIR_MIN_REQUESTS = int(
    getattr(op, "PAGED_MQA_LOGITS_FP4_PAIR_MIN_REQUESTS", 8)
)
PAGED_MQA_LOGITS_FP4_MAX_SCHEDULE_ROWS = int(
    getattr(op, "PAGED_MQA_LOGITS_FP4_MAX_SCHEDULE_ROWS", 16384)
)


def get_paged_mqa_logits_fp4_metadata(
    context_lens: torch.Tensor,
    block_kv: int,
    num_sms: int,
    rows_per_request: int = 1,
) -> torch.Tensor:
    """Split-KV schedule planner for Scheme 2 (4-CTA/CU row-reuse/req6, 64/72-CU gfx938)."""
    return op.get_paged_mqa_logits_fp4_metadata(context_lens, block_kv, num_sms, rows_per_request)


def paged_mqa_logits_fp4(
    q: torch.Tensor,
    q_sf: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    schedule_meta: Optional[torch.Tensor],
    max_context_len: int,
    table_block_size: int = 64,
    out: Optional[torch.Tensor] = None,
    rows_per_request: int = 1,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """FP4 paged MQA logits combining Scheme 1 (bf8) and Scheme 2 (row_reuse/req6).

    out_dtype defaults to out.dtype if provided, otherwise torch.float32.
    Only torch.float32 and torch.bfloat16 are supported. An explicit dtype
    must match out. BF16 rounds the final FP32 score once during writeback
    and uses Scheme 2 in auto mode. Forcing bf8 with BF16 raises an error.

    Controlled by DG_FP4_PAGED_MQA_KERNEL=auto|row_reuse|bf8.
    - Scheme 1 (bf8): DeepGEMM native E5M2 MMAC (dense decode rpr=1, tb=64).
    - Scheme 2 (row_reuse/req6): migrated from lightop 8e7a8eb1 (verify/draft/sparse).
    """
    return op.paged_mqa_logits_fp4(
        q, q_sf, kv_cache, weights, context_lens, block_table,
        schedule_meta, max_context_len, table_block_size, out, rows_per_request, out_dtype,
    )
