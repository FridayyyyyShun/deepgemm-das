# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Non-paged MQA logits."""
from typing import Optional, Tuple, Union

import torch
from torch import Tensor

from . import op

__all__ = ["mqa_logits"]

_ORDINARY_QK_DTYPES = (torch.bfloat16, torch.int8, torch.float8_e4m3fn)
_ORDINARY_HEAD_DIMS = (32, 64, 128)
_FP4_HEAD_DIMS = (64, 128)


def _unpack_input(
    arg: Union[Tensor, Tuple[Tensor, Optional[Tensor]]],
    name: str,
) -> Tuple[Tensor, Optional[Tensor]]:
    if isinstance(arg, Tensor):
        return arg, None
    if not isinstance(arg, tuple) or len(arg) != 2:
        raise TypeError(f"{name} must be a Tensor or a (data, scale) tuple")
    data, scale = arg
    if not isinstance(data, Tensor):
        raise TypeError(f"{name} data must be a Tensor")
    if scale is not None and not isinstance(scale, Tensor):
        raise TypeError(f"{name} scale must be a Tensor or None")
    return data, scale


def mqa_logits(
    q: Union[Tensor, Tuple[Tensor, Optional[Tensor]]],
    kv: Union[Tensor, Tuple[Tensor, Optional[Tensor]]],
    weights: Tensor,
    cu_seq_len_k_start: Tensor,
    cu_seq_len_k_end: Tensor,
    max_seqlen_k: int,
    schedule_meta: None = None,
) -> Tensor:
    """Compute non-paged MQA logits on the current stream.

    Pass q and kv as (data, scale) tuples, or pass a bare Tensor directly when
    that side does not require a scale (equivalent to (data, None)).

        mqa_logits(q=(q_fp, q_sf), kv=(kv_fp, kv_sf), weights=weights,
                   cu_seq_len_k_start=ks, cu_seq_len_k_end=ke,
                   max_seqlen_k=W, schedule_meta=None)
        mqa_logits(q=q_bf16, kv=k_bf16, weights=weights,
                   cu_seq_len_k_start=ks, cu_seq_len_k_end=ke,
                   max_seqlen_k=W)

    Supported formats:
    - BF16: q=(bf16 [M,H,D], None), kv=(bf16 [N,D], None), weights=fp32 -> fp32 [M,W]
    - INT8: q=(int8 [M,H,D], None), kv=(int8 [N,D], fp32 [N]), weights=fp32 -> fp32 [M,W]
    - FP8 (SM90): q=(fp8 [M,H,D], None), kv=(fp8 [N,D], Optional[fp32 [N]]), weights=fp32 -> fp32 [M,W] (gfx938)
    - BF16/FP4: q=(bf16 [M,H,D], None), kv=(int8 [N,D/2], int32 [N] UE8M0), weights=fp32 -> fp32 [M,W]
    - MXFP8 (SM100): q=(fp8 [M,H,D], int32 [M,H] UE8M0), kv=(fp8 [N,D], int32 [N] UE8M0),
      weights=bf16 (or fp32) -> bf16 [M,W] stride align(W,512) (or fp32 [M,W] stride align(W,256))
    - MXFP4 (SM100): q=(int8 [M,H,D/2], int32 [M,H] UE8M0), kv=(int8 [N,D/2], int32 [N] UE8M0),
      D in {64, 128}, weights=bf16 (or fp32) -> bf16 [M,W] stride align(W,512) (or fp32 [M,W])

    BF16, INT8 and FP8 accept power-of-two H up to 128. MX formats accept
    any H in [1, 128]. BF16/FP4 accepts positive H within buffer offset limits
    and requires contiguous FP32 weights and exactly M entries in ks and ke.
    Other formats allow row padding in weights and at least M entries in ks and ke.

    ReLU maps a NaN dot to zero for BF16, BF16/FP4 and ordinary FP8.
    INT8 dots are integer-valued. MXFP8 and MXFP4 preserve NaN through
    ReLU. Weights and ordinary INT8/FP8 KV scales are applied after ReLU
    and propagate NaN in all affected scores.

    INT8 requires a KV scale. Ordinary FP8 defaults to unit scale.
    Both use contiguous FP32 vectors of length at least N when supplied.
    Both MX scales are packed int32 UE8M0.
    Output column j in row i corresponds to KV token start[i] + j, where
    start[i] is ks[i] clamped to [0, N]. W must cover every window.
    Only the valid prefix of each row is defined.
    Calls are asynchronous on the current stream and support graph capture.
    schedule_meta only accepts None.
    """
    if schedule_meta is not None:
        raise NotImplementedError("schedule_meta is unsupported by the non-paged MQA backend")
    q_fp, q_sf = _unpack_input(q, "q")
    kv_fp, kv_sf = _unpack_input(kv, "kv")
    if isinstance(max_seqlen_k, bool) or not isinstance(max_seqlen_k, int):
        raise TypeError("max_seqlen_k must be an int, excluding bool")
    if not 1 <= max_seqlen_k <= 2**31 - 1:
        raise ValueError("max_seqlen_k must be in [1, INT32_MAX]")
    if q_fp.ndim != 3:
        raise ValueError("q data must be 3D [M,H,D] or packed [M,H,D/2]")
    if kv_fp.ndim != 2:
        raise ValueError("kv data must be 2D [N,D] or packed [N,D/2]")

    seq_len, num_heads, stored_head_dim = q_fp.shape
    seq_len_kv = kv_fp.shape[0]
    q_dtype, kv_dtype = q_fp.dtype, kv_fp.dtype
    q_sf_dtype = q_sf.dtype if q_sf is not None else None
    kv_sf_dtype = kv_sf.dtype if kv_sf is not None else None

    # INT8 and FP8 payloads can also represent MX data. A packed scale on
    # either side identifies MX, so report an incomplete pair at the API.
    is_mx_sf = (
        q_dtype == kv_dtype
        and q_dtype in (torch.float8_e4m3fn, torch.int8)
        and torch.int32 in (q_sf_dtype, kv_sf_dtype)
    )
    head_dim = stored_head_dim
    if is_mx_sf:
        if q_sf_dtype != torch.int32:
            raise ValueError("MX requires q_scale as packed UE8M0 int32 [M,H]")
        if kv_sf_dtype != torch.int32:
            raise ValueError("MX requires kv_scale as packed UE8M0 int32 [N]")
        if q_dtype == torch.int8:
            head_dim *= 2  # Two E2M1 values per byte.
            if head_dim not in _FP4_HEAD_DIMS:
                raise NotImplementedError("MXFP4 supports head_dim 64 and 128 only")
        elif head_dim not in _ORDINARY_HEAD_DIMS:
            raise NotImplementedError("MXFP8 head_dim must be in (32, 64, 128)")
        if kv_fp.shape[1] != stored_head_dim:
            raise ValueError(f"MX K must have shape [N,{stored_head_dim}] for D={head_dim}")
        if weights.dtype not in (torch.bfloat16, torch.float32):
            raise NotImplementedError("MXFP8/MXFP4 weights must be bfloat16 or float32")
    elif q_sf is not None:
        raise ValueError("non-MX formats do not accept q_scale; fold INT8/FP8 Q scales into weights")
    elif q_dtype == torch.bfloat16 and kv_dtype == torch.int8:
        if kv_sf_dtype != torch.int32:
            raise ValueError("BF16/FP4 requires kv_scale as packed UE8M0 int32 [N]")
        if head_dim not in _FP4_HEAD_DIMS:
            raise NotImplementedError("packed FP4 supports head_dim 64 and 128 only")
        if kv_fp.shape[1] != head_dim // 2:
            raise ValueError(f"packed FP4 K must have shape [N,{head_dim // 2}] for D={head_dim}")
    else:
        if q_dtype != kv_dtype or q_dtype not in _ORDINARY_QK_DTYPES:
            raise NotImplementedError("unsupported Q/K tuple format")
        if q_dtype == torch.bfloat16 and kv_sf is not None:
            raise ValueError("BF16 does not accept kv_scale")
        if q_dtype == torch.int8 and kv_sf is None:
            raise ValueError("INT8 requires kv_scale as per-token FP32 [N]")
        if kv_sf is not None and kv_sf_dtype != torch.float32:
            raise ValueError("ordinary kv_scale must be per-token FP32")
        if head_dim not in _ORDINARY_HEAD_DIMS:
            raise NotImplementedError("head_dim must be in (32, 64, 128)")

    if q_sf is not None:
        if q_sf.shape != (seq_len, num_heads) or not q_sf.is_contiguous():
            raise ValueError("MX q_scale must be contiguous int32 [M,H]")
        if q_sf.device != q_fp.device:
            raise ValueError("q_scale must be on the same device as q")
    if kv_sf is not None:
        if kv_sf_dtype == torch.int32:
            if kv_sf.shape != (seq_len_kv,) or not kv_sf.is_contiguous():
                raise ValueError("packed kv_scale must be contiguous int32 [N]")
        elif kv_sf.ndim != 1 or kv_sf.numel() < seq_len_kv or not kv_sf.is_contiguous():
            raise ValueError("kv_scale must be a contiguous vector with at least N elements")
        if kv_sf.device != kv_fp.device:
            raise ValueError("kv_scale must be on the same device as kv")

    return op.mqa_logits(
        q_fp, kv_fp, weights, cu_seq_len_k_start, cu_seq_len_k_end,
        seq_len, seq_len_kv, num_heads, head_dim, kv_sf, max_seqlen_k, q_sf,
    )
