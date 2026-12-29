# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Official DeepGEMM MQA cases adapted to the Hygon backend.

Upstream: https://github.com/deepseek-ai/DeepGEMM/blob/main/tests/test_attention.py
The prefill matrix, causal/CP windows, two references, calc_diff thresholds and
20 bitwise consistency checks follow upstream's test_mqa_logits (2026-11-30).
Supported formats
  - SM90-style single-sided formats (FP32 weights and FP32 output):
    BF16, INT8, FP8 E4M3FN (gfx938, D in {32, 64, 128}), and BF16-Q/packed-FP4-K (D in {64, 128}).
  - SM100-style dual-sided MX formats (BF16 or FP32 weights and matching output,
    packed UE8M0 int32 q_sf/kv_sf): MXFP8 (D in {32, 64, 128}) and MXFP4 (D in {64, 128}).
NVIDIA pre-scheduled ``schedule_meta`` is not yet supported (must be ``None``).

Additional backend tests cover window and storage offsets, tails, nonfinite
values, MX scale roundoff, cancellation, repair capacity and graph replay.

Run:
    python -m pytest -q op_test/test_mqa_logits.py
    python op_test/test_mqa_logits.py --no-benchmark
    python op_test/test_mqa_logits.py --csv test_mqa_logits.csv
Set MQA_TEST_REPORT to a JSONL path to record per-case numerical errors.
"""

import argparse
from contextlib import contextmanager
import csv
from functools import partial
import itertools
import json
import os
from pathlib import Path
import statistics
import sys

import pytest
import torch


FORMATS = ("bf16", "int8", "fp8", "bf16_fp4", "mxfp8", "mxfp4")
HEAD_DIMS = (32, 64, 128)
FMT_HEAD_DIMS = [
    (fmt, d) for fmt in FORMATS for d in ((64, 128) if fmt in ("bf16_fp4", "mxfp4") else HEAD_DIMS)
]
MX_HEAD_DIMS = [(fmt, d) for fmt, d in FMT_HEAD_DIMS if fmt in ("mxfp8", "mxfp4")]
OFFICIAL_CASES = [
    (fmt, d, m, n, h, disable_cp)
    for fmt, d in FMT_HEAD_DIMS
    for m, n in itertools.product((2048, 8192), (8192, 65536))
    for h in ((8, 12, 16, 20, 32, 64) if fmt in ("mxfp8", "mxfp4") else (32, 64))
    for disable_cp in (False, True)
]
OFFSET_CASES = ((1, 65, 32, 1), (17, 257, 8, 3), (33, 513, 64, 17), (65, 4097, 16, 127))
BENCHMARK_SHAPES = ((2048, 8192, 32), (2048, 8192, 64), (2048, 65536, 64), (8192, 65536, 64))
BENCHMARK_WINDOWS = ("causal", "cp")


@pytest.fixture(autouse=True)
def supported_device(request):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires HIP PyTorch and a GPU")
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
    if arch not in ("gfx936", "gfx938"):
        pytest.skip("requires gfx936/gfx938")
    params = getattr(getattr(request.node, "callspec", None), "params", {})
    if params.get("fmt") == "fp8" and arch != "gfx938":
        pytest.skip("FP8 MQA is implemented only on gfx938")


@contextmanager
def reference_precision():
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def generate_ks_ke_tests(m, n, disable_cp):
    """The upstream causal and two-chunk context-parallel window generators."""
    ks = torch.zeros(m, dtype=torch.int32, device="cuda")
    if disable_cp:
        return ks, torch.arange(m, dtype=torch.int32, device="cuda") + (n - m)
    assert n % m == 0 and m % 2 == 0
    chunk_size, cp_size = m // 2, n // m
    cp_id = cp_size // 3
    offsets = torch.arange(chunk_size, dtype=torch.int32, device="cuda")
    ke = torch.empty_like(ks)
    ke[:chunk_size] = cp_id * chunk_size + offsets
    ke[chunk_size:] = (cp_size * 2 - 1 - cp_id) * chunk_size + offsets
    return ks, ke


def ref_mqa_logits(q, kv, weights, ks, ke):
    """Upstream FP32 windowed einsum/ReLU/head reduction, with bounded scratch."""
    m, h, _ = q.shape
    n = kv.shape[0]
    q, kv = q.float(), kv.float()
    w = weights.transpose(0, 1).contiguous()
    chunk = max(1, (256 * 1024**2) // max(1, m * h * 4))
    logits = torch.empty((m, n), dtype=torch.float32, device=q.device)
    with reference_precision():
        for n0 in range(0, n, chunk):
            n1 = min(n0 + chunk, n)
            scores = torch.einsum("mhd,nd->hmn", q, kv[n0:n1])
            values = torch.einsum("hmn,hm->mn", scores.relu(), w)
            cols = torch.arange(n0, n1, device=q.device)
            valid = (cols[None, :] >= ks[:, None]) & (cols[None, :] < ke[:, None])
            logits[:, n0:n1] = values.masked_fill(~valid, -torch.inf)
    return logits


def quantize_fp4(k):
    """Upstream E2M1 nearest-even quantization, per-32 power-of-two UE8M0 SF."""
    n, d = k.shape
    assert d in (64, 128), f"unsupported FP4 head_dim {d}"
    num_groups = d // 32
    blocks = k.float().view(n, num_groups, 32)
    sf = torch.exp2(torch.ceil(torch.log2(blocks.abs().amax(-1).clamp_min(1e-4) / 6.0)))
    scaled = blocks / sf[..., None]
    code = torch.zeros_like(scaled, dtype=torch.uint8)
    for boundary, round_up in zip((.25, .75, 1.25, 1.75, 2.5, 3.5, 5.),
                                  (False, True, False, True, False, True, False)):
        code += (scaled.abs() >= boundary if round_up else scaled.abs() > boundary).to(torch.uint8)
    code |= (((scaled < 0) & (code != 0)).to(torch.uint8) << 3)
    code = code.view(n, d)
    packed = (code[:, 0::2] | (code[:, 1::2] << 4)).contiguous().view(torch.int8)
    scale_bytes = (torch.log2(sf).to(torch.int32) + 127).to(torch.uint8)
    if num_groups < 4:
        pad = torch.full((n, 4 - num_groups), 127, dtype=torch.uint8, device=k.device)
        scale_bytes = torch.cat((scale_bytes, pad), dim=-1)
    packed_sf = scale_bytes.contiguous().view(torch.int32).flatten()
    table = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.,
                          -0., -.5, -1., -1.5, -2., -3., -4., -6.], device=k.device)
    simulated = (table[code.long()].view_as(blocks) * sf[..., None]).view_as(k).bfloat16()
    return packed, packed_sf, simulated


def quantize_mxfp8(x):
    """Upstream SM100 MXFP8 E4M3FN quantization, per-32 power-of-two UE8M0 SF."""
    n, d = x.shape
    assert d in (32, 64, 128), f"unsupported MXFP8 head_dim {d}"
    num_groups = d // 32
    blocks = x.float().view(n, num_groups, 32)
    sf = torch.exp2(torch.ceil(torch.log2(blocks.abs().amax(-1).clamp_min(1e-4) / 448.0)))
    q = (blocks / sf[..., None]).to(torch.float8_e4m3fn).view(n, d).contiguous()
    scale_bytes = (torch.log2(sf).to(torch.int32) + 127).to(torch.uint8)
    if num_groups < 4:
        pad = torch.full((n, 4 - num_groups), 127, dtype=torch.uint8, device=x.device)
        scale_bytes = torch.cat((scale_bytes, pad), dim=-1)
    packed_sf = scale_bytes.contiguous().view(torch.int32).flatten()
    simulated = (q.float().view_as(blocks) * sf[..., None]).view_as(x).bfloat16()
    return q, packed_sf, simulated


def make_inputs(m, n, h, fmt, d=128):
    torch.manual_seed(20261130 + m + n + h + (0 if d == 128 else d))
    q = torch.randn(m, h, d, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(n, d, device="cuda", dtype=torch.bfloat16)
    w_dtype = torch.bfloat16 if fmt in ("mxfp8", "mxfp4") else torch.float32
    weights = torch.randn(m, h, device="cuda", dtype=w_dtype)
    if fmt == "bf16":
        return (q, kv, weights, None), (q, kv, weights), (q, kv, weights)
    if fmt == "bf16_fp4":
        packed, kv_sf, simulated_kv = quantize_fp4(kv)
        return (q, packed, weights, kv_sf), (q, kv, weights), (q, simulated_kv, weights)
    if fmt in ("mxfp8", "mxfp4"):
        qfn = quantize_fp4 if fmt == "mxfp4" else quantize_mxfp8
        q_fp, q_sf, sim_q = qfn(q.view(m * h, d))
        q_fp = q_fp.view(m, h, d // 2 if fmt == "mxfp4" else d)
        q_sf = q_sf.view(m, h)
        sim_q = sim_q.view(m, h, d)
        kv_fp, kv_sf, sim_kv = qfn(kv)
        w_ref = weights.float()
        return (q_fp, kv_fp, weights, (q_sf, kv_sf)), (q, kv, w_ref), (sim_q, sim_kv, w_ref)
    if fmt == "fp8":
        # Upstream's FP8 Q has no scale; KV uses one FP32 scale per key token.
        q_fp = q.to(torch.float8_e4m3fn)
        kv_sf = kv.float().abs().amax(-1).clamp_min(1e-4) / 448.0
        kv_fp = (kv.float() / kv_sf[:, None]).to(torch.float8_e4m3fn)
        simulated_kv = (kv_fp.float() * kv_sf[:, None]).bfloat16()
        return (q_fp, kv_fp, weights, kv_sf), (q, kv, weights), (q_fp.bfloat16(), simulated_kv, weights)
    # INT8 extends the same official matrix. Q scales are folded into weights.
    q_sf = q.float().abs().amax(-1).clamp_min(1e-4) / 127.0
    kv_sf = kv.float().abs().amax(-1).clamp_min(1e-4) / 127.0
    q_fp = (q.float() / q_sf[..., None]).round().clamp(-128, 127).to(torch.int8)
    kv_fp = (kv.float() / kv_sf[:, None]).round().clamp(-128, 127).to(torch.int8)
    simulated_q = q_fp.float() * q_sf[..., None]
    simulated_kv = kv_fp.float() * kv_sf[:, None]
    return (q_fp, kv_fp, weights * q_sf, kv_sf), (q, kv, weights), (simulated_q, simulated_kv, weights)


def call_mqa(inputs, ks, ke, width):
    from deepgemm import mqa_logits
    q_fp, kv_fp, weights, sf = inputs
    if isinstance(sf, tuple):
        q_sf, kv_sf = sf
    else:
        q_sf, kv_sf = None, sf
    return mqa_logits(q=(q_fp, q_sf), kv=(kv_fp, kv_sf), weights=weights,
                      cu_seq_len_k_start=ks, cu_seq_len_k_end=ke,
                      max_seqlen_k=width, schedule_meta=None)


def numerical_errors(actual, expected, ks, ke):
    """Official 1-2<x,y>/(||x||^2+||y||^2), reduced in FP64 by row chunks.

    Compare output column j with reference column ks[row] + j.
    Mask undefined padding before arithmetic. Chunking limits scratch space.
    """
    width = actual.shape[1]
    columns = torch.arange(width, device=actual.device)
    numerator = torch.zeros((), dtype=torch.float64, device=actual.device)
    denominator = torch.zeros_like(numerator)
    error_sq = torch.zeros_like(numerator)
    reference_sq = torch.zeros_like(numerator)
    maximum = torch.zeros_like(numerator)
    reference_maximum = torch.zeros_like(numerator)
    count = torch.zeros((), dtype=torch.int64, device=actual.device)
    finite = torch.ones((), dtype=torch.bool, device=actual.device)
    zero_starts = not bool(ks.any())
    for begin in range(0, actual.shape[0], 32):
        rows = slice(begin, begin + 32)
        valid = columns[None, :] < (ke[rows] - ks[rows])[:, None]
        if zero_starts:
            reference = expected[rows, :width]
        else:
            index = columns[None, :] + ks[rows, None]
            reference = expected[rows].gather(1, index.long().clamp(0, expected.shape[1] - 1))
        x = actual[rows].masked_fill(~valid, 0).double()
        y = reference.masked_fill(~valid, 0).double()
        finite &= torch.isfinite(x).all() & torch.isfinite(y).all()
        numerator += 2 * (x * y).sum()
        denominator += (x.square() + y.square()).sum()
        error_sq += (x - y).square().sum()
        reference_sq += y.square().sum()
        maximum = torch.maximum(maximum, (x - y).abs().max())
        reference_maximum = torch.maximum(reference_maximum, y.abs().max())
        count += valid.sum()
    assert finite.item(), "nonfinite score in a finite reference case"
    denom, error, ref_sq, total = denominator.item(), error_sq.item(), reference_sq.item(), count.item()
    return dict(diff=0.0 if denom == 0 else max(0.0, 1 - numerator.item() / denom),
                max_abs=maximum.item(), reference_max_abs=reference_maximum.item(),
                relative_l2=(error / max(ref_sq, 1e-300)) ** .5,
                rmse=(error / max(total, 1)) ** .5, valid_elements=total)


def report_case(kind, fmt, shape, **values):
    report = dict(kind=kind, fmt=fmt, shape=list(shape), **values)
    target = os.environ.get("MQA_TEST_REPORT")
    if target:
        with Path(target).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(report, sort_keys=True) + "\n")


def assert_consistent(inputs, ks, ke, width, actual):
    columns = torch.arange(actual.shape[1], device=actual.device)[None, :]
    valid = columns < (ke - ks)[:, None]
    baseline = actual.masked_fill(~valid, 0).contiguous().view(torch.uint8)
    for _ in range(20):
        repeated = call_mqa(inputs, ks, ke, width).masked_fill(~valid, 0)
        assert torch.equal(repeated.contiguous().view(torch.uint8), baseline), "bitwise self-consistency failed"


@pytest.mark.parametrize("fmt,d,m,n,h,disable_cp", OFFICIAL_CASES)
def test_official_mqa_logits(fmt, d, m, n, h, disable_cp):
    inputs, original, simulated = make_inputs(m, n, h, fmt, d=d)
    # SM100 uses a 16-byte row pitch. Poison the padding for H=12 and 20
    # so a reduction over the physical stride instead of H fails visibly.
    q, k, weights, sf = inputs
    alignment = 16 // weights.element_size()
    if h % alignment:
        pitch = (h + alignment - 1) // alignment * alignment
        padded = weights.new_full((m, pitch), float("nan"))[:, :h]
        padded.copy_(weights)
        inputs = q, k, padded, sf
    ks, ke = generate_ks_ke_tests(m, n, disable_cp)
    width = int((ke - ks).max().item())
    actual = call_mqa(inputs, ks, ke, width)
    expected_dtype = torch.bfloat16 if fmt in ("mxfp8", "mxfp4") else torch.float32
    stride_align = 512 if expected_dtype == torch.bfloat16 else 256
    assert actual.shape == (m, width)
    assert actual.dtype == expected_dtype
    assert actual.stride() == (((width + stride_align - 1) // stride_align) * stride_align, 1)
    reference = ref_mqa_logits(*original, ks, ke)
    errors = numerical_errors(actual, reference, ks, ke)
    del reference
    reference = ref_mqa_logits(*simulated, ks, ke)
    simulated_errors = numerical_errors(actual, reference, ks, ke)
    del reference
    report_case("official", fmt, (m, n, h, d), cp=not disable_cp,
                original=errors, simulated=simulated_errors, consistency_repeats=20)
    # Upstream tolerances for FP8/MXFP8/MXFP4; BF16/INT8 use the FP8 thresholds.
    diff_tol, simulated_tol = (.02, 3e-5) if fmt in ("bf16_fp4", "mxfp8", "mxfp4") else (1e-3, 5e-6)
    assert errors["diff"] < diff_tol, errors
    assert simulated_errors["diff"] < simulated_tol, simulated_errors
    assert_consistent(inputs, ks, ke, width, actual)


def offset_copy(value, byte_offset):
    assert byte_offset % value.element_size() == 0
    offset = byte_offset // value.element_size()
    storage = torch.empty(value.numel() + offset, device=value.device, dtype=value.dtype)
    view = storage[offset:].view_as(value)
    view.copy_(value)
    return view


@pytest.mark.parametrize("fmt", FORMATS)
def test_empty_windows(fmt):
    """Check layout only. No output element is defined when all windows are empty."""
    for m, n in ((0, 17), (5, 0), (5, 17)):
        inputs, _, _ = make_inputs(m, n, 8, fmt, d=64)
        ks = torch.full((m,), n, dtype=torch.int32, device="cuda")
        actual = call_mqa(inputs, ks, ks, 1)
        assert actual.shape == (m, 1)
        assert actual.dtype == inputs[2].dtype
        assert actual.stride() == (1024 // actual.element_size(), 1)


@pytest.mark.parametrize("fmt,d", FMT_HEAD_DIMS)
@pytest.mark.parametrize("m,n,h,start", OFFSET_CASES)
def test_window_and_storage_offsets(fmt, d, m, n, h, start):
    inputs, _, simulated = make_inputs(m, n, h, fmt, d=d)
    q, k, weights, sf = inputs
    alignment = 16 if fmt == "bf16" else 4
    q, k = offset_copy(q, alignment), offset_copy(k, alignment)
    if fmt == "bf16_fp4":
        weights = offset_copy(weights, 4)
    else:
        padded = torch.empty((m, h + 7), device="cuda", dtype=weights.dtype)
        padded[:, 1:h + 1].copy_(weights)
        weights = padded[:, 1:h + 1]
    if isinstance(sf, tuple):
        sf = (offset_copy(sf[0], 4), offset_copy(sf[1], 4))
    else:
        sf = None if sf is None else offset_copy(sf, 4)
    rows = torch.arange(m, dtype=torch.int32, device="cuda")
    ks = (start + rows % 7).clamp(max=n)
    ke = (n - rows % 11).maximum(ks)
    if m > 1:
        ke[1] = ks[1]
    ks, ke = offset_copy(ks, 4), offset_copy(ke, 8)
    width = int((ke - ks).max().item())
    actual = call_mqa((q, k, weights, sf), ks, ke, width)
    expected = ref_mqa_logits(*simulated, ks, ke)
    errors = numerical_errors(actual, expected, ks, ke)
    report_case("offset", fmt, (m, n, h, d), start=start,
                q_byte_offset=q.storage_offset() * q.element_size(),
                k_byte_offset=k.storage_offset() * k.element_size(), simulated=errors)
    assert errors["diff"] < (3e-5 if fmt in ("bf16_fp4", "mxfp8", "mxfp4") else 5e-6), errors


@pytest.mark.parametrize("fmt,d", FMT_HEAD_DIMS)
def test_graph_replay_reads_updated_windows(fmt, d):
    inputs, _, simulated = make_inputs(17, 513, 8, fmt, d=d)
    ks = torch.zeros(17, dtype=torch.int32, device="cuda")
    ke = torch.full_like(ks, 257)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            call_mqa(inputs, ks, ke, 257)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = call_mqa(inputs, ks, ke, 257)
    for shift in (1, 3, 127):
        ks.fill_(shift)
        ke.copy_(ks + torch.arange(17, dtype=torch.int32, device="cuda") * 7)
        graph.replay()
        expected = ref_mqa_logits(*simulated, ks, ke)
        errors = numerical_errors(actual, expected, ks, ke)
        report_case("graph_offset", fmt, (17, 513, 8, d), start=shift, simulated=errors)
        assert errors["diff"] < (3e-5 if fmt in ("bf16_fp4", "mxfp8", "mxfp4") else 5e-6), errors


def _unit_inputs(fmt, d, m, n):
    """Eight heads with unit data, weights and all scales for exact checks."""
    inputs, _, _ = make_inputs(m, n, 8, fmt, d=d)
    q, k, weights, sf = inputs
    mx = fmt in ("mxfp8", "mxfp4")
    q.fill_(0x22 if fmt == "mxfp4" else 1)
    k.fill_(0x22 if fmt in ("mxfp4", "bf16_fp4") else 1)
    weights.fill_(1)
    if mx:
        q_sf, kv_sf = sf
        q_sf.fill_(0x7f7f7f7f)
        kv_sf.fill_(0x7f7f7f7f)
    elif sf is not None:
        sf.fill_(0x7f7f7f7f if fmt == "bf16_fp4" else 1)
    return inputs


@pytest.mark.parametrize("fmt,d", FMT_HEAD_DIMS)
@pytest.mark.parametrize("negative_nan", (False, True))
def test_nonfinite_semantics(fmt, d, negative_nan):
    """An ordinary NaN dot drops one head. MX dots and post-ReLU NaNs propagate."""
    inputs = _unit_inputs(fmt, d, 2, 65)
    q, _, weights, sf = inputs
    nan = -float("nan") if negative_nan else float("nan")
    if fmt == "int8":
        weights[0, 0] = nan  # INT8 has no NaN encoding.
    elif fmt == "mxfp4":
        sf[0][0, 0] = 0x7f7f7fff
    elif fmt in ("fp8", "mxfp8"):
        q.view(torch.uint8)[0, 0, 0] = 0xff if negative_nan else 0x7f
    else:
        q[0, 0, 0] = nan

    ks = torch.tensor([1, 3], dtype=torch.int32, device="cuda")
    ke = torch.tensor([64, 65], dtype=torch.int32, device="cuda")
    actual = call_mqa(inputs, ks, ke, 64)
    expected = nan if fmt in ("int8", "mxfp8", "mxfp4") else 7 * d
    torch.testing.assert_close(actual[0, :63], weights.new_full((63,), expected),
                               equal_nan=True, rtol=0, atol=0)
    torch.testing.assert_close(actual[1, :62], weights.new_full((62,), 8 * d), rtol=0, atol=0)
    report_case("nonfinite", fmt, (2, 65, 8, d), negative_nan=negative_nan)


@pytest.mark.parametrize("fmt", ("bf16", "bf16_fp4"))
def test_invalid_dot_before_relu(fmt):
    """Inf * 0 and Inf - Inf inside the dot contribute zero for that head only."""
    inputs = _unit_inputs(fmt, 64, 3, 3)
    q, k, weights, _ = inputs
    k[0, 0] = 0x20 if fmt == "bf16_fp4" else 0
    q[:, 0, 0] = torch.inf
    q[1, 0, 1] = -torch.inf
    q[2, 0, 0] = -torch.inf
    ks = torch.zeros(3, dtype=torch.int32, device="cuda")
    actual = call_mqa(inputs, ks, ks + 3, 3)
    expected = weights.new_tensor([[7 * 63, torch.inf, torch.inf],
                                   [7 * 63, 7 * 64, 7 * 64],
                                   [7 * 63, 7 * 64, 7 * 64]])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("fmt", FORMATS)
def test_nonfinite_after_relu(fmt):
    """Do not zero a NaN produced by weights, reduction or the final KV scale."""
    inputs = _unit_inputs(fmt, 64, 4, 4)
    q, _, weights, sf = inputs
    if fmt in ("int8", "fp8"):
        sf[1] = torch.nan
        sf[2] = -torch.inf
    q[0, 0].zero_()
    weights[0, 0] = torch.inf
    weights[1, 0] = torch.nan
    weights[2, 0] = torch.inf
    weights[2, 1] = -torch.inf
    ks = torch.zeros(4, dtype=torch.int32, device="cuda")
    actual = call_mqa(inputs, ks, ks + 4, 4)
    expected = weights.new_full((4, 4), torch.nan)
    expected[3].fill_(8 * 64)
    if fmt in ("int8", "fp8"):
        expected[3, 1] = torch.nan
        expected[3, 2] = -torch.inf
    torch.testing.assert_close(actual, expected, equal_nan=True, rtol=0, atol=0)


@pytest.mark.parametrize("clean_logits", (False, True))
def test_tuple_rejects_clean_logits(clean_logits):
    """The tuple API has no cleanup flag, matching the upstream signature."""
    from deepgemm import mqa_logits
    inputs, _, _ = make_inputs(1, 65, 8, "bf16")
    q, k, weights, _ = inputs
    ks = torch.zeros(1, device="cuda", dtype=torch.int32)
    ke = torch.full_like(ks, 65)
    with pytest.raises(TypeError, match="unexpected keyword argument 'clean_logits'"):
        mqa_logits(q=(q, None), kv=(k, None), weights=weights,
                   cu_seq_len_k_start=ks, cu_seq_len_k_end=ke,
                   max_seqlen_k=65, clean_logits=clean_logits)


def test_bare_tensor_inputs_match_tuple_api():
    """Sides without a scale may be passed as bare Tensors, matching (tensor, None)."""
    from deepgemm import mqa_logits
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
    ks = torch.zeros(2, device="cuda", dtype=torch.int32)
    ke = torch.full_like(ks, 65)

    # BF16: both q and kv omit scales
    (q, k, w, _), _, _ = make_inputs(2, 65, 8, "bf16", d=64)
    ref = mqa_logits((q, None), (k, None), w, ks, ke, 65)
    for q_arg, k_arg in ((q, k), (q, (k, None)), ((q, None), k)):
        torch.testing.assert_close(mqa_logits(q_arg, k_arg, w, ks, ke, 65), ref, rtol=0, atol=0)

    with pytest.raises(ValueError, match="BF16 does not accept kv_scale"):
        mqa_logits(q, (k, torch.ones(65, device=k.device)), w, ks, ke, 65)

    # INT8: q omits scale, kv requires per-token FP32 scale
    (q, k, w, sf), _, _ = make_inputs(2, 65, 8, "int8", d=64)
    ref = mqa_logits((q, None), (k, sf), w, ks, ke, 65)
    torch.testing.assert_close(mqa_logits(q, (k, sf), w, ks, ke, 65), ref, rtol=0, atol=0)
    with pytest.raises(ValueError, match="INT8 requires kv_scale"):
        mqa_logits(q, k, w, ks, ke, 65)
    with pytest.raises(ValueError, match="INT8 requires kv_scale"):
        mqa_logits((q, None), (k, None), w, ks, ke, 65)

    # BF16/FP4: q omits scale, kv requires packed UE8M0 scale
    (q, k, w, sf), _, _ = make_inputs(2, 65, 8, "bf16_fp4", d=64)
    ref = mqa_logits((q, None), (k, sf), w, ks, ke, 65)
    torch.testing.assert_close(mqa_logits(q, (k, sf), w, ks, ke, 65), ref, rtol=0, atol=0)
    with pytest.raises(ValueError, match="requires kv_scale"):
        mqa_logits(q, k, w, ks, ke, 65)

    # Ordinary FP8 (gfx938): q omits scale, kv scale is optional
    if arch == "gfx938":
        (q, k, w, sf), _, _ = make_inputs(2, 65, 8, "fp8", d=64)
        ref_unit = mqa_logits((q, None), (k, None), w, ks, ke, 65)
        torch.testing.assert_close(mqa_logits(q, k, w, ks, ke, 65), ref_unit, rtol=0, atol=0)
        ref_scaled = mqa_logits((q, None), (k, sf), w, ks, ke, 65)
        torch.testing.assert_close(mqa_logits(q, (k, sf), w, ks, ke, 65), ref_scaled, rtol=0, atol=0)

    # MXFP8/MXFP4: passing a bare Tensor on either side while the other has int32 scale is rejected
    for fmt in ("mxfp8", "mxfp4"):
        (q, k, w, (q_sf, kv_sf)), _, _ = make_inputs(2, 65, 8, fmt, d=64)
        with pytest.raises(ValueError, match="requires q_scale"):
            mqa_logits(q, (k, kv_sf), w, ks, ke, 65)
        with pytest.raises(ValueError, match="requires kv_scale"):
            mqa_logits((q, q_sf), k, w, ks, ke, 65)


def test_rejects_invalid_q_kv_input_types():
    """q and kv must each be a Tensor or a 2-tuple (data, scale)."""
    from deepgemm import mqa_logits
    (q, k, w, _), _, _ = make_inputs(1, 65, 8, "bf16")
    ks = torch.zeros(1, device="cuda", dtype=torch.int32)
    ke = torch.full_like(ks, 65)
    for bad in (None, (q,), (q, None, None), [q, None]):
        with pytest.raises(TypeError, match="Tensor or a .* tuple"):
            mqa_logits(bad, k, w, ks, ke, 65)
        with pytest.raises(TypeError, match="Tensor or a .* tuple"):
            mqa_logits(q, bad, w, ks, ke, 65)


def test_packed_scale_layout_errors():
    """Reject malformed scale tensors at the Python API before native dispatch."""
    from deepgemm import mqa_logits

    (q, k, w, (q_sf, kv_sf)), ks, ke = _unit_mx("mxfp4", 64, m=2, n=8)
    with pytest.raises(ValueError, match="q_scale must be contiguous"):
        mqa_logits((q, q_sf.flatten()), (k, kv_sf), w, ks, ke, 8)
    with pytest.raises(ValueError, match="kv_scale must be contiguous"):
        mqa_logits((q, q_sf), (k, kv_sf[:7]), w, ks, ke, 8)
    with pytest.raises(ValueError, match="q_scale must be on the same device"):
        mqa_logits((q, q_sf.cpu()), (k, kv_sf), w, ks, ke, 8)

    (q, k, w, sf), _, _ = make_inputs(2, 8, 8, "bf16_fp4", d=64)
    with pytest.raises(ValueError, match="kv_scale must be contiguous"):
        mqa_logits(q, (k, sf[:, None]), w, ks, ke, 8)
    with pytest.raises(ValueError, match="kv_scale must be on the same device"):
        mqa_logits(q, (k, sf.cpu()), w, ks, ke, 8)


def test_rejects_unsupported_schedule_meta():
    from deepgemm import mqa_logits

    (q, k, weights, _), _, _ = make_inputs(1, 65, 8, "bf16")
    ks = torch.zeros(1, device="cuda", dtype=torch.int32)
    ke = torch.full_like(ks, 65)
    with pytest.raises(NotImplementedError, match="schedule_meta"):
        mqa_logits((q, None), (k, None), weights, ks, ke, 65, schedule_meta=ks)


@pytest.mark.parametrize("fmt", ("int8", "fp8"))
def test_ordinary_kv_scale_requires_vector(fmt):
    """Only contiguous FP32 vectors with at least N elements are valid KV scales."""
    from deepgemm import mqa_logits

    (q, k, weights, _), _, _ = make_inputs(2, 4, 1, fmt, d=64)
    ks = torch.zeros(2, dtype=torch.int32, device="cuda")
    scales = torch.arange(1, 9, dtype=torch.float32, device="cuda")
    for invalid in (scales.view(4, 2), scales[:3], scales[::2]):
        with pytest.raises(ValueError, match="kv_scale must be a contiguous vector"):
            mqa_logits((q, None), (k, invalid), weights, ks, ks + 4, 4)
    with pytest.raises(ValueError, match="kv_scale must be per-token FP32"):
        mqa_logits(q, (k, scales.half()), weights, ks, ks + 4, 4)
    with pytest.raises(ValueError, match="do not accept q_scale"):
        mqa_logits((q, scales[:1]), (k, scales), weights, ks, ks + 4, 4)
    # Preserve the existing support for a padded one-dimensional buffer.
    a = mqa_logits((q, None), (k, scales), weights, ks, ks + 4, 4)
    b = mqa_logits((q, None), (k, scales[:4]), weights, ks, ks + 4, 4)
    torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("d", (64, 128))
def test_bf16_fp4_nan_scale(d):
    """An active UE8M0 NaN affects positive, negative and zero E2M1 data alike."""
    from deepgemm import mqa_logits

    q = torch.ones((2, 1, d), dtype=torch.bfloat16, device="cuda")
    k = torch.full((5, d // 2), 0x22, dtype=torch.int8, device="cuda")
    k[2].fill_(-86)  # 0xaa packs two -1 values
    k[3].zero_()
    scales = torch.full((5,), 0x7f7f7f7f, dtype=torch.int32, device="cuda")
    scales[1:4] = 0x7f7f7fff
    if d == 64:
        scales[4] = -0x8081  # 0xffff7f7f, high two scale bytes are padding
    weights = torch.ones((2, 1), dtype=torch.float32, device="cuda")
    ks = torch.ones(2, dtype=torch.int32, device="cuda")
    out = mqa_logits((q, None), (k, scales), weights, ks, ks + 4, 4)
    assert (out[:, :3] == 0).all()
    assert (out[:, 3] == d).all()


@pytest.mark.parametrize("d", (64, 128))
def test_bf16_fp4_input_layout(d):
    """The packed-K kernel supports odd head counts and requires dense weights."""
    m, n, h = 5, 257, 3
    inputs, _, simulated = make_inputs(m, n, h, "bf16_fp4", d)
    q, k, weights, sf = inputs
    ks = torch.zeros(m, dtype=torch.int32, device="cuda")
    ke = torch.full_like(ks, n)
    actual = call_mqa(inputs, ks, ke, n)
    expected = ref_mqa_logits(*simulated, ks, ke)
    errors = numerical_errors(actual, expected, ks, ke)
    assert errors["diff"] < 3e-5, errors

    padded = torch.nn.functional.pad(weights, (0, 1))[:, :h]
    with pytest.raises(RuntimeError, match="weights must be contiguous"):
        call_mqa((q, k, padded, sf), ks, ke, n)
    with pytest.raises(RuntimeError, match="ks/ke must be contiguous"):
        call_mqa(inputs, torch.nn.functional.pad(ks, (0, 1)), ke, n)


@pytest.mark.parametrize("d", HEAD_DIMS)
def test_fp8_unit_scale_head_dims(d):
    """Verify FP8 unit-scale (kv_sf=None) and alignment tails across D=32/64/128."""
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
    if arch != "gfx938":
        pytest.skip("FP8 MQA is implemented only on gfx938")
    for m, n, h in ((64, 256, 32), (64, 258, 16), (17, 256, 8), (17, 257, 64)):
        (q_fp, kv_fp, weights, _), _, _ = make_inputs(m, n, h, "fp8", d=d)
        ks = torch.zeros(m, dtype=torch.int32, device="cuda")
        ke = torch.full((m,), n, dtype=torch.int32, device="cuda")
        actual = call_mqa((q_fp, kv_fp, weights, None), ks, ke, n)
        expected = ref_mqa_logits(q_fp.bfloat16(), kv_fp.bfloat16(), weights, ks, ke)
        errors = numerical_errors(actual, expected, ks, ke)
        assert errors["diff"] < 5e-6, (d, m, n, h, errors)


@pytest.mark.parametrize("d,neg_col,small_col", [(64, 8, 32), (128, 40, 96)])
def test_fp8_group_order_under_cancellation(d, neg_col, small_col):
    """The first two nonzero products must cancel before adding 2**-9."""
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
    if arch != "gfx938":
        pytest.skip("FP8 MQA is implemented only on gfx938")

    m, n, h = 128, 8192, 8
    q = torch.zeros((m, h, d), dtype=torch.float32, device="cuda")
    k = torch.zeros((n, d), dtype=torch.float32, device="cuda")
    # Reordering 8-byte slices across 32-channel groups would add 2**-9
    # to 2**16 before the negative term, rounding away the entire result.
    q[:, 0, 0] = q[:, 0, neg_col] = 256
    k[:, 0] = 256
    k[:, neg_col] = -256
    q[:, 0, small_col] = 1
    k[:, small_col] = 1 / 512
    weights = torch.zeros((m, h), dtype=torch.float32, device="cuda")
    weights[:, 0] = 1
    ks = torch.zeros(m, dtype=torch.int32, device="cuda")
    ke = torch.full_like(ks, n)
    inputs = (q.to(torch.float8_e4m3fn), k.to(torch.float8_e4m3fn), weights, None)
    out = call_mqa(inputs, ks, ke, n)
    assert (out == 1 / 512).all(), (d, out[0, 0].item())


def test_rejects_unsupported_head_dims():
    """Verify official head_dim constraints: D in {32,64,128}, FP4 D in {64,128}."""
    from deepgemm import mqa_logits
    ks = torch.zeros(2, device="cuda", dtype=torch.int32)
    ke = torch.full((2,), 65, device="cuda", dtype=torch.int32)
    w = torch.ones((2, 8), device="cuda", dtype=torch.float32)

    q32 = torch.randn(2, 8, 32, device="cuda", dtype=torch.bfloat16)
    k32_fp4 = torch.zeros(65, 16, device="cuda", dtype=torch.int8)
    sf_fp4 = torch.full((65,), 0x7f7f7f7f, device="cuda", dtype=torch.int32)
    with pytest.raises(NotImplementedError, match="64 and 128"):
        mqa_logits(q=(q32, None), kv=(k32_fp4, sf_fp4), weights=w,
                   cu_seq_len_k_start=ks, cu_seq_len_k_end=ke, max_seqlen_k=65)

    q64 = torch.randn(2, 8, 64, device="cuda", dtype=torch.bfloat16)
    k_wrong = torch.zeros(65, 64, device="cuda", dtype=torch.int8)
    with pytest.raises(ValueError, match="32"):
        mqa_logits(q=(q64, None), kv=(k_wrong, sf_fp4), weights=w,
                   cu_seq_len_k_start=ks, cu_seq_len_k_end=ke, max_seqlen_k=65)

    for bad_d in (48, 96):
        q_bad = torch.randn(2, 8, bad_d, device="cuda", dtype=torch.bfloat16)
        k_bad = torch.randn(65, bad_d, device="cuda", dtype=torch.bfloat16)
        with pytest.raises(NotImplementedError, match="head_dim"):
            mqa_logits(q=(q_bad, None), kv=(k_bad, None), weights=w,
                       cu_seq_len_k_start=ks, cu_seq_len_k_end=ke, max_seqlen_k=65)


@pytest.mark.parametrize("fmt,d", MX_HEAD_DIMS)
def test_sm100_mx_heads_and_weights(fmt, d):
    """Check irregular head counts, padded BF16 weights and FP32 weights."""
    from deepgemm import mqa_logits
    for h in (1, 3, 8, 12, 16, 20, 32, 64):
        m, n = 67, 517
        inputs, _, simulated = make_inputs(m, n, h, fmt, d=d)
        q_fp, kv_fp, w_bf16, (q_sf, kv_sf) = inputs
        # TMA-style 16B-padded BF16 weights
        pad_cols = ((h * 2 + 15) // 16) * 8
        w_store = torch.empty((m, pad_cols), device="cuda", dtype=torch.bfloat16)
        w_store[:, :h].copy_(w_bf16)
        w_padded = w_store[:, :h]
        ks = torch.zeros(m, dtype=torch.int32, device="cuda")
        ke = torch.full((m,), n, dtype=torch.int32, device="cuda")
        actual = mqa_logits(q=(q_fp, q_sf), kv=(kv_fp, kv_sf), weights=w_padded,
                            cu_seq_len_k_start=ks, cu_seq_len_k_end=ke, max_seqlen_k=n)
        assert actual.dtype == torch.bfloat16 and actual.stride(0) % 512 == 0
        expected = ref_mqa_logits(*simulated, ks, ke)
        err = numerical_errors(actual, expected, ks, ke)
        assert err["diff"] < 3e-5, (fmt, d, h, err)
        # FP32 weights should produce FP32 output.
        if h in (12, 32):
            actual_f32 = mqa_logits(q=(q_fp, q_sf), kv=(kv_fp, kv_sf), weights=w_bf16.float(),
                                    cu_seq_len_k_start=ks, cu_seq_len_k_end=ke, max_seqlen_k=n)
            assert actual_f32.dtype == torch.float32 and actual_f32.stride(0) % 256 == 0
            err32 = numerical_errors(actual_f32, expected, ks, ke)
            assert err32["diff"] < 5e-6, (fmt, d, h, err32)


@pytest.mark.parametrize("fmt,d", MX_HEAD_DIMS)
def test_sm100_mx_extreme_scales_cold_fallback(fmt, d):
    """Verify cold fallback for extreme UE8M0 scales (0, 254, 255) including canceling 2^127 * 2^-127."""
    from deepgemm import mqa_logits
    m, n, h = 35, 515, 4
    inputs, _, _ = make_inputs(m, n, h, fmt, d=d)
    q_fp, kv_fp, w_bf16, (q_sf, kv_sf) = inputs
    if fmt == "mxfp4":
        q_fp.fill_(0x22)  # 1.0
        kv_fp.fill_(0x22)  # 1.0
    else:
        q_fp.fill_(1)
        kv_fp.fill_(1)
    w_bf16.fill_(1)
    q_sf.fill_(0x7f7f7f7f)
    kv_sf.fill_(0x7f7f7f7f)
    # Row 0: q_sf = 2^127 (byte 254); Col 5: kv_sf = 2^-127 (byte 0) -> product cancels to 1.0 per element!
    q_sf[0, 0] = 0x7f7f7ffe
    kv_sf[5] = 0x7f7f7f00
    # Row 33: UE8M0 NaN (byte 255)
    q_sf[33, 1] = 0x7f7f7fff
    ks = torch.zeros(m, dtype=torch.int32, device="cuda")
    ke = torch.full((m,), n, dtype=torch.int32, device="cuda")
    actual = mqa_logits(q=(q_fp, q_sf), kv=(kv_fp, kv_sf), weights=w_bf16,
                        cu_seq_len_k_start=ks, cu_seq_len_k_end=ke, max_seqlen_k=n)
    # Row 0, col 5: head 0 has group 0 = 32 * 1.0 * 2^(254+0-254) = 32, other groups = (d-32)*1.0 -> head 0 = d;
    # heads 1..3 have group 0 = 32 * 2^-127 (~0), other groups = (d-32) -> total = d + 3*(d-32)
    expected_r0_c5 = float(d + 3 * (d - 32))
    assert actual[0, 5].float().item() == expected_r0_c5, (fmt, d, actual[0, 5].item(), expected_r0_c5)
    assert torch.isnan(actual[33, :n]).all(), (fmt, d, "expected all NaN on row 33")


def _pack_ue8m0(b0, b1=127, b2=127, b3=127):
    u = (b0 & 0xFF) | ((b1 & 0xFF) << 8) | ((b2 & 0xFF) << 16) | ((b3 & 0xFF) << 24)
    return u - 0x100000000 if u >= 0x80000000 else u


def _unit_mx(fmt, d, m=128, n=8192, dtype=torch.float32):
    """One head, unit payloads/scales and a full-width window by default."""
    packed = fmt == "mxfp4"
    cols = d // 2 if packed else d
    payload = torch.int8 if packed else torch.float8_e4m3fn
    q = torch.empty((m, 1, cols), device="cuda", dtype=payload).fill_(0x22 if packed else 1)
    k = torch.empty((n, cols), device="cuda", dtype=payload).fill_(0x22 if packed else 1)
    weights = torch.ones((m, 1), device="cuda", dtype=dtype)
    q_sf = torch.full((m, 1), 0x7f7f7f7f, device="cuda", dtype=torch.int32)
    kv_sf = torch.full((n,), 0x7f7f7f7f, device="cuda", dtype=torch.int32)
    ks = torch.zeros(m, device="cuda", dtype=torch.int32)
    return (q, k, weights, (q_sf, kv_sf)), ks, torch.full_like(ks, n)


@pytest.mark.parametrize("fmt,d", MX_HEAD_DIMS)
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32))
def test_mx_nan_row_and_key(fmt, d, dtype):
    """Keep exceptional rows/keys isolated, including shifted bytes and the store tail."""
    m, n = 131, 8197
    inputs, ks, ke = _unit_mx(fmt, d, m, n, dtype)
    q, k, w, (q_sf, kv_sf) = inputs
    if fmt == "mxfp8":
        q.view(torch.uint8)[1, 0, 0] = 0x7f
        k.view(torch.uint8)[-1, 31] = 0xff
        if d >= 64:
            # Shift group 0 down by one bit when aligning the two scales.
            q_sf[1, 0] = kv_sf[-1] = _pack_ue8m0(127, 128)
    else:
        q_sf[1, 0] = kv_sf[-1] = _pack_ue8m0(255)
    w[1, 0] = 0  # A zero weight must not hide a NaN MX dot.
    actual = call_mqa(inputs, ks, ke, n)
    expected = w.new_full((m, n), d)
    expected[1, :] = torch.nan
    expected[:, -1] = torch.nan
    torch.testing.assert_close(actual, expected, equal_nan=True, rtol=0, atol=0)


@pytest.mark.parametrize("fmt", ["mxfp4", "mxfp8"])
def test_mx_requires_both_scales(fmt):
    (q, k, w, (q_sf, kv_sf)), ks, ke = _unit_mx(fmt, 64, m=2, n=8)
    for missing in (None, q_sf.float()):
        with pytest.raises(ValueError, match="requires q_scale"):
            call_mqa((q, k, w, (missing, kv_sf)), ks, ke, 8)
    for missing in (None, kv_sf.float()):
        with pytest.raises(ValueError, match="requires kv_scale"):
            call_mqa((q, k, w, (q_sf, missing)), ks, ke, 8)


@pytest.mark.parametrize("fmt,d", MX_HEAD_DIMS)
@pytest.mark.parametrize("m,n", [(3, 65), (128, 8192)])
def test_mx_masked_scale_preserves_finite_scores(fmt, d, m, n):
    """Changing an unused K may force fallback, but must not overflow or flush a valid score."""
    inputs, ks, ke = _unit_mx(fmt, d, m, n)
    _, _, weights, (q_sf, kv_sf) = inputs
    ke.fill_(8)
    for exponent, weight_power in ((190, -60), (36, 80), (130, 0)):
        packed = _pack_ue8m0(*([exponent] * (d // 32)))
        q_sf.fill_(packed)
        kv_sf.fill_(packed)
        weights.fill_(2.0 ** weight_power)
        expected = d * 2.0 ** (2 * (exponent - 127) + weight_power)
        before = call_mqa(inputs, ks, ke, 8)
        kv_sf[-1] = _pack_ue8m0(1)
        after = call_mqa(inputs, ks, ke, 8)
        assert (before == expected).all(), (exponent, before[0, 0].item(), expected)
        assert torch.equal(before, after), (exponent, after[0, 0].item(), expected)


@pytest.mark.parametrize("fmt,limit", [("mxfp4", 173), ("mxfp8", 167)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_mx_finite_cancellation_with_masked_key(fmt, limit, dtype):
    """A zero key outside [0, 8) must not change the residual in A + 1 - A."""
    inputs, ks, ke = _unit_mx(fmt, 128, m=3, n=65, dtype=dtype)
    q, k, _, (q_sf, kv_sf) = inputs
    ke.fill_(8)
    fp4 = fmt == "mxfp4"
    group_bytes = 16 if fp4 else 32
    # Q selects one value from each of the first three groups. E2M1 stores
    # the first value in the low nibble. K uses +max, +1, -max and zero.
    qb, kb = q.view(torch.uint8), k.view(torch.uint8)
    qb.zero_()
    qb[..., :3 * group_bytes:group_bytes] = 0x02 if fp4 else 0x38
    kb[:, :group_bytes] = 0x77 if fp4 else 0x7e
    kb[:, 2 * group_bytes:3 * group_bytes] = 0xff if fp4 else 0xfe
    kb[:, 3 * group_bytes:] = 0
    kb[-1].zero_()
    q_sf.fill_(_pack_ue8m0(117, 127, 117))
    # A = (6 or 448) * 2**(exponent - 127 - 10). Both A and A+1 fit in FP64.
    for exponent in (limit - 12, limit):
        kv_sf.fill_(_pack_ue8m0(exponent, 127, exponent))
        kv_sf[-1] = _pack_ue8m0(limit, 127, limit)
        before = call_mqa(inputs, ks, ke, 8)
        kv_sf[-1] = _pack_ue8m0(limit + 1, 127, limit)
        after = call_mqa(inputs, ks, ke, 8)
        assert torch.equal(before, after), (fmt, exponent, before[0, 0], after[0, 0])
        assert (before == 1).all(), (fmt, exponent, before[0, 0])


@pytest.mark.parametrize("fmt", ["mxfp4", "mxfp8"])
def test_mx_unrelated_key_does_not_change_rounding(fmt):
    """An exceptional scale must only select ordered accumulation for affected scores."""
    inputs, _, _ = make_inputs(3, 65, 8, fmt, d=128)
    q, k, weights, (q_sf, kv_sf) = inputs
    inputs = (q, k, weights.float(), (q_sf, kv_sf))
    ks = torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda")
    ke = ks + 8
    before = call_mqa(inputs, ks, ke, 8)
    # Column 8 is masked in row 0 and visible in rows 1 and 2.
    kv_sf[8] = _pack_ue8m0(1)
    after = call_mqa(inputs, ks, ke, 8)
    unchanged = ks[:, None] + torch.arange(8, device="cuda") != 8
    assert torch.equal(before[unchanged], after[unchanged])


@pytest.mark.parametrize("fmt,d", [("mxfp4", 64), ("mxfp4", 128), ("mxfp8", 64), ("mxfp8", 128)])
@pytest.mark.parametrize("side", ["q", "k"])
def test_mx_signed_zero_group_and_nonzero_tail(fmt, d, side):
    inputs, ks, ke = _unit_mx(fmt, d)
    q, k, _, (q_sf, kv_sf) = inputs
    vector, scales = (q[0, 0], q_sf[0]) if side == "q" else (k[0], kv_sf[:1])
    group = vector[:16 if fmt == "mxfp4" else 32]
    group.view(torch.uint8).fill_(0x88 if fmt == "mxfp4" else 0x80)  # negative zeros
    group[:group.numel() // 2].zero_()
    scales.fill_(_pack_ue8m0(127 - 14))
    for tail in (False, True):
        if tail:
            # Only the second lane sees this element. Its scale must stay intact.
            group[-1] = 0x02 if fmt == "mxfp4" else 1
        out = call_mqa(inputs, ks, ke, k.size(0))
        affected = out[0] if side == "q" else out[:, 0]
        assert (affected == d - 32 + (2.0 ** -14 if tail else 0)).all()
        assert out[1, 1].item() == d


@pytest.mark.parametrize("d", [64, 128])
def test_mxfp8_sparse_k_large_spread(d):
    """Inexact shifts at and beyond the byte realignment limit must preserve the dot."""
    inputs, ks, ke = _unit_mx("mxfp8", d)
    q, k, _, (_, kv_sf) = inputs
    q[:, :, 32:].zero_()
    k[0, :32].fill_(0.875)
    for spread in (8, 9, 15, 16):
        kv_sf[0] = _pack_ue8m0(127 - spread)
        out = call_mqa(inputs, ks, ke, k.size(0))
        assert (out[:, 0] == 28.0 * 2.0 ** -spread).all()
        assert (out[:, 1:] == 32).all()


def _dequant_mx_to_fp32(data, packed_sf, fmt, d):
    num_groups = d // 32
    sf_bytes = packed_sf.view(torch.uint8).view(*packed_sf.shape, 4)[..., :num_groups]
    sf = torch.where(
        sf_bytes == 255,
        torch.full_like(sf_bytes, float("nan"), dtype=torch.float32),
        torch.exp2(sf_bytes.to(torch.float32) - 127.0),
    )
    if fmt == "mxfp4":
        u8 = data.view(torch.uint8)
        nibbles = torch.stack((u8 & 0x0F, (u8 >> 4) & 0x0F), dim=-1).reshape(*data.shape[:-1], num_groups, 32)
        table = torch.tensor(
            [0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.],
            device=data.device,
            dtype=torch.float32,
        )
        return (table[nibbles.long()] * sf[..., None]).reshape(*data.shape[:-1], d)
    return (data.float().view(*data.shape[:-1], num_groups, 32) * sf[..., None]).reshape(*data.shape[:-1], d)


@pytest.mark.parametrize("fmt,d", MX_HEAD_DIMS)
def test_sm100_mx_fastpath_odd_shapes_and_heads(fmt, d):
    """Verify gfx938 FP8 and gfx936 MX fast paths on odd M/N, tail H, offsets, and BF16/FP32 IO."""
    from deepgemm import mqa_logits

    # Both grids exceed the 64-block threshold, even with 64x256 tiles.
    cases = [
        (131, 8197, 1),
        (131, 8197, 3),
        (131, 8197, 6),
        (131, 8197, 12),
        (131, 8197, 20),
        (259, 10243, 20),
    ]
    for m, n, h in cases:
        inputs, _, simulated = make_inputs(m, n, h, fmt, d=d)
        q_fp, kv_fp, w_bf16, (q_sf, kv_sf) = inputs
        # Non-zero storage offsets + 16B TMA-padded BF16 weights + non-zero ks / empty row
        q_off = offset_copy(q_fp, 4)
        k_off = offset_copy(kv_fp, 4)
        q_sf_off = offset_copy(q_sf, 4)
        k_sf_off = offset_copy(kv_sf, 4)
        pad_cols = ((h * 2 + 15) // 16) * 8 + 8
        w_store = torch.empty((m, pad_cols), device="cuda", dtype=torch.bfloat16)
        w_store[:, 1:h + 1].copy_(w_bf16)
        w_padded = w_store[:, 1:h + 1]
        rows = torch.arange(m, dtype=torch.int32, device="cuda")
        ks = (1 + (rows % 7)).clamp(max=n)
        ke = (n - (rows % 11)).maximum(ks)
        ke[1] = ks[1]
        ks, ke = offset_copy(ks, 4), offset_copy(ke, 8)
        width = int((ke - ks).max().item())

        actual = mqa_logits(
            q=(q_off, q_sf_off),
            kv=(k_off, k_sf_off),
            weights=w_padded,
            cu_seq_len_k_start=ks,
            cu_seq_len_k_end=ke,
            max_seqlen_k=width,
        )
        assert actual.dtype == torch.bfloat16 and actual.stride(0) % 512 == 0
        expected = ref_mqa_logits(*simulated, ks, ke)
        err = numerical_errors(actual, expected, ks, ke)
        assert err["diff"] < 3e-5, (fmt, d, m, n, h, err)

        if h == 20:
            actual_f32 = mqa_logits(
                q=(q_off, q_sf_off),
                kv=(k_off, k_sf_off),
                weights=w_bf16.float(),
                cu_seq_len_k_start=ks,
                cu_seq_len_k_end=ke,
                max_seqlen_k=width,
            )
            assert actual_f32.dtype == torch.float32 and actual_f32.stride(0) % 256 == 0
            err32 = numerical_errors(actual_f32, expected, ks, ke)
            assert err32["diff"] < 5e-6, (fmt, d, m, n, h, "fp32", err32)


@pytest.mark.parametrize("fmt,d", MX_HEAD_DIMS)
def test_sm100_mx_fastpath_fallbacks_and_graph_toggle(fmt, d):
    """Verify spread/tiny-exp/NaN guards and HIP Graph dynamic fast<->cold fallback toggling at fast-path grid size."""
    from deepgemm import mqa_logits

    m, n, h = 131, 8197, 8
    ks = torch.zeros(m, dtype=torch.int32, device="cuda")
    ke = torch.full((m,), n, dtype=torch.int32, device="cuda")

    # 1) Spread boundary checks (exact fast path vs cold fallback across gfx936/gfx938 thresholds).
    if d >= 64:
        spreads = (3, 4, 11, 12) if fmt == "mxfp4" else (8, 9)
        for spread in spreads:
            inputs, _, _ = make_inputs(m, n, h, fmt, d=d)
            q_fp, kv_fp, w_bf16, (q_sf, kv_sf) = inputs
            s_hi = spread // 2
            s_lo = spread - s_hi
            q_pat = _pack_ue8m0(127 + s_hi, 127 - s_lo, 127, 127)
            k_pat = _pack_ue8m0(127 - s_hi, 127 + s_lo, 127, 127)
            q_sf.fill_(q_pat)
            kv_sf.fill_(k_pat)
            actual = mqa_logits(
                q=(q_fp, q_sf), kv=(kv_fp, kv_sf), weights=w_bf16,
                cu_seq_len_k_start=ks, cu_seq_len_k_end=ke, max_seqlen_k=n,
            )
            sim_q = _dequant_mx_to_fp32(q_fp, q_sf, fmt, d)
            sim_k = _dequant_mx_to_fp32(kv_fp, kv_sf, fmt, d)
            expected = ref_mqa_logits(sim_q, sim_k, w_bf16.float(), ks, ke)
            err = numerical_errors(actual, expected, ks, ke)
            assert err["diff"] < 3e-5, (fmt, d, "spread", spread, err)

    # 2) MXFP8 unnormalized tiny-exponent group guard (spread=5 <= 8, but raw FP8 0x08=2^-6 would underflow on shift).
    if fmt == "mxfp8" and d >= 64:
        inputs, _, _ = make_inputs(m, n, h, fmt, d=d)
        q_fp, kv_fp, w_bf16, (q_sf, kv_sf) = inputs
        q_fp.fill_(1)
        kv_fp.fill_(0)
        q_sf.fill_(0x7F7F7F7F)
        kv_sf.fill_(0x7F7F7F7F)
        w_bf16.zero_()
        w_bf16[7, 2] = 1.0
        # Q row 7 head 2: group 0 = 1.0 * 2^0, group 1 = 0.015625 (0x08 = 2^-6) * 2^-5 = 2^-11 (spread=5 <= 8).
        q_fp[7, 2, 32:64].view(torch.uint8).fill_(0x08)
        q_sf[7, 2] = _pack_ue8m0(127, 122, 127, 127)
        # K col 5: group 0 = 0.0 (e=135), group 1 = 1.0 * 2^11 (e=138, spread=3 <= 8 -> K does not trigger spread guard).
        kv_fp[5, 32:64].fill_(1)
        kv_sf[5] = _pack_ue8m0(135, 138, 135, 135)
        actual = mqa_logits(
            q=(q_fp, q_sf), kv=(kv_fp, kv_sf), weights=w_bf16,
            cu_seq_len_k_start=ks, cu_seq_len_k_end=ke, max_seqlen_k=n,
        )
        # Exact dot product: 32 * 2^-11 * 2^11 = 32.0 (would be 0.0 if tiny-group guard missed).
        assert actual[7, 5].float().item() == 32.0, (fmt, d, actual[7, 5].item())

    # 3) A non-finite weight alone forces fallback and must produce BF16 NaN.
    inputs, _, _ = make_inputs(m, n, h, fmt, d=d)
    q_fp, kv_fp, w_bf16, (q_sf, kv_sf) = inputs
    if fmt == "mxfp4":
        q_fp.fill_(0x22)
        kv_fp.fill_(0x22)
    else:
        q_fp.fill_(1)
        kv_fp.fill_(1)
    q_sf.fill_(0x7F7F7F7F)
    kv_sf.fill_(0x7F7F7F7F)
    w_bf16.fill_(1)
    w_bf16[3, 1] = -float("nan")
    actual = mqa_logits(
        q=(q_fp, q_sf), kv=(kv_fp, kv_sf), weights=w_bf16,
        cu_seq_len_k_start=ks, cu_seq_len_k_end=ke, max_seqlen_k=n,
    )
    assert torch.isnan(actual[3, :n]).all(), (fmt, d, "expected all NaN on -nan weight row 3")
    assert (actual[19, :n] == h * d).all()
    assert actual[0, 0].float().item() == float(h * d), (fmt, d, actual[0, 0].item())

    # 4) HIP Graph capture + dynamic fast -> cold -> fast replay toggle on the same captured graph.
    inputs, _, simulated = make_inputs(m, n, h, fmt, d=d)
    q_fp, kv_fp, w_bf16, (q_sf, kv_sf) = inputs
    if fmt == "mxfp4":
        q_fp.fill_(0x22)
        kv_fp.fill_(0x22)
    else:
        q_fp.fill_(1)
        kv_fp.fill_(1)
    w_bf16.fill_(1)
    q_sf.fill_(0x7F7F7F7F)
    kv_sf.fill_(0x7F7F7F7F)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            mqa_logits(q=(q_fp, q_sf), kv=(kv_fp, kv_sf), weights=w_bf16,
                       cu_seq_len_k_start=ks, cu_seq_len_k_end=ke, max_seqlen_k=n)
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = mqa_logits(q=(q_fp, q_sf), kv=(kv_fp, kv_sf), weights=w_bf16,
                         cu_seq_len_k_start=ks, cu_seq_len_k_end=ke, max_seqlen_k=n)
    try:
        # Replay 1: normal scales (fast path)
        graph.replay()
        torch.cuda.synchronize()
        assert out[0, 5].float().item() == float(h * d)
        assert out[65, 5].float().item() == float(h * d)

        # Replay 2: toggle to extreme canceling scales + UE8M0 NaN (triggers cold fallback)
        q_sf[0, 0] = 0x7F7F7FFE
        kv_sf[5] = 0x7F7F7F00
        q_sf[65, 1] = 0x7F7F7FFF
        graph.replay()
        torch.cuda.synchronize()
        expected_r0_c5 = float(d + (h - 1) * (d - 32))
        assert out[0, 5].float().item() == expected_r0_c5, (fmt, d, out[0, 5].item(), expected_r0_c5)
        assert torch.isnan(out[65, :n]).all(), (fmt, d, "graph cold toggle expected NaN on row 65")

        # Replay 3: toggle back to normal scales (must clear fallback_flag and return to fast path)
        q_sf.fill_(0x7F7F7F7F)
        kv_sf.fill_(0x7F7F7F7F)
        graph.replay()
        torch.cuda.synchronize()
        assert out[0, 5].float().item() == float(h * d)
        assert out[65, 5].float().item() == float(h * d)
    finally:
        graph.reset()


def _quantize_mx_groups_exact(x):
    grouped = x.float().unflatten(-1, (-1, 32))
    exponent = (grouped.abs().amax(-1).clamp_min(1e-4) / 448).log2().ceil()
    scale = torch.exp2(exponent)
    data = (grouped / scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
    torch.testing.assert_close(data.float() * scale.unsqueeze(-1), grouped, rtol=0, atol=0)
    sf = torch.nn.functional.pad(exponent + 127, (0, 4 - exponent.size(-1)), value=127)
    packed = sf.to(torch.uint8).contiguous().view(torch.int32).squeeze(-1)
    return data.flatten(-2).contiguous(), packed


@pytest.mark.parametrize("d", (64, 128))
def test_mxfp8_mixed_magnitude_sparse_and_dense(d):
    """Verify same-group large+small MXFP8 values on both sparse repair and dense fallback paths."""
    from deepgemm import mqa_logits
    m, n, h = 128, 8192, 8
    ks = torch.zeros(m, dtype=torch.int32, device="cuda")
    ke = torch.full((m,), n, dtype=torch.int32, device="cuda")
    weights = torch.ones((m, h), dtype=torch.bfloat16, device="cuda")

    # 1) Dense Q-side and K-side mixed-magnitude cases (triggers overflow fallback on gfx938).
    for shift, tiny, expected in [(1, 2.0**-9, 4.0), (1, 9 * 2.0**-9, 36.0), (5, 2.0**-6, 32.0)]:
        a = torch.zeros(d, dtype=torch.bfloat16, device="cuda")
        b = torch.zeros_like(a)
        a[::32] = 256
        a[0] = 256 * (2**shift)
        a[33] = tiny
        b[1::32] = 256
        for side in ("q", "k"):
            q_row, k_row = (a, b) if side == "q" else (b, a)
            q_tup = _quantize_mx_groups_exact(q_row.expand(m, h, d).contiguous())
            k_tup = _quantize_mx_groups_exact(k_row.expand(n, d).contiguous())
            out = mqa_logits(
                q=q_tup, kv=k_tup, weights=weights,
                cu_seq_len_k_start=ks, cu_seq_len_k_end=ke, max_seqlen_k=n,
            )
            assert (out == expected).all(), (d, side, shift, tiny, out[0, 0].item(), expected)

    # 2) Sparse single Q-head, single K-col (plus adjacent K col), and colliding Q+K on the same tile.
    q_base = torch.zeros((m, h, d), dtype=torch.bfloat16, device="cuda")
    k_base = torch.zeros((n, d), dtype=torch.bfloat16, device="cuda")
    q_base[:, :, 1::32] = 1.0
    k_base[:, 1::32] = 1.0
    # Inject a single lossy Q-head vector at (m=19, h=3) and a single lossy K-col at col=300.
    q_base[19, 3, :].zero_()
    q_base[19, 3, 0] = 512.0
    q_base[19, 3, 32] = 256.0
    q_base[19, 3, 33] = 9.0 / 512.0
    k_base[10, :].zero_()
    k_base[10, 1] = 256.0
    k_base[10, 33] = 256.0
    # Lossy K-col at col=300 (second N-tile) colliding with both normal rows and lossy row 19
    # while col=301 stays clean (verifies adjacent packed/scalar BF16 stores never race).
    k_base[300, :].zero_()
    k_base[300, 0] = 512.0
    k_base[300, 32] = 256.0
    k_base[300, 33] = 9.0 / 512.0
    q_base[7, 1, :].zero_()
    q_base[7, 1, 1] = 256.0
    q_base[7, 1, 33] = 256.0
    if d == 128:
        # Populate groups 2 & 3 on disjoint channels so dot stays 0 and scale spread stays 1
        # (ensuring this exercises the sparse repair path instead of global spread fallback).
        q_base[19, 3, 64::32] = 256.0
        q_base[7, 1, 64::32] = 256.0
        k_base[10, 66::32] = 256.0
        k_base[300, 66::32] = 256.0
    # Isolate the repaired heads on rows 19 and 7 so BF16 rounding cannot mask 4.0 vs 4.5.
    weights_sparse = weights.clone()
    weights_sparse[19].zero_()
    weights_sparse[19, 3] = 1.0
    weights_sparse[7].zero_()
    weights_sparse[7, 1] = 1.0
    q_tup = _quantize_mx_groups_exact(q_base)
    k_tup = _quantize_mx_groups_exact(k_base)
    out = mqa_logits(
        q=q_tup, kv=k_tup, weights=weights_sparse,
        cu_seq_len_k_start=ks, cu_seq_len_k_end=ke, max_seqlen_k=n,
    )
    sim_q = _dequant_mx_to_fp32(q_tup[0], q_tup[1], "mxfp8", d)
    sim_k = _dequant_mx_to_fp32(k_tup[0], k_tup[1], "mxfp8", d)
    expected = ref_mqa_logits(sim_q, sim_k, weights_sparse.float(), ks, ke).bfloat16()
    assert out[19, 10].item() == 4.5 and out[7, 300].item() == 4.5
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("d", (64, 128))
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32))
@pytest.mark.parametrize("m,n,cases", [
    # (number of marked rows, mark a second head in the first row)
    (128, 8192, ((0, False), (1, False), (128, False), (128, True))),
    (1088, 1024, ((1024, False), (1025, False))),
])
def test_mxfp8_q_repair_cancellation_and_boundary(d, dtype, m, n, cases):
    """Preserve head order on both sides of the 1024-row repair limit."""
    from deepgemm import mqa_logits

    # Both grids have at least 64 blocks. Heads 0, 1 and 2 contribute
    # +2**26, -2**26 and +1. Deferring head 0 until the end loses the 1.
    h = 8
    q = torch.zeros((m, h, d), device="cuda")
    k = torch.zeros((n, d), device="cuda")
    q[:, :, 1::32] = 256
    k[:, 2::32] = 256
    q[:, :2, 0] = 256
    q[:, :2, 1] = 128
    q[:, 0, 32] = 256
    q[:, 2, 35] = 1
    k[:, 0] = 256
    k[:, 35] = 1
    k_fp8 = k.to(torch.float8_e4m3fn)
    qs = torch.full((m, h), _pack_ue8m0(127), device="cuda", dtype=torch.int32)
    qs[:, :2] = _pack_ue8m0(128)
    sk = torch.full((n,), _pack_ue8m0(127), device="cuda", dtype=torch.int32)
    weights = torch.zeros((m, h), device="cuda", dtype=dtype)
    weights[:, 0] = 512
    weights[:, 1] = -512
    weights[:, 2] = 1
    ks = torch.zeros(m, device="cuda", dtype=torch.int32)
    ke = torch.full_like(ks, n)

    for rows, extra in cases:
        # K is zero on channel 33, so this toggles repair without changing any dot product.
        q[:, :2, 33] = 8 / 512
        q[:rows, 0, 33] = 9 / 512
        if extra:
            q[0, 1, 33] = 9 / 512
        q_fp8 = q.to(torch.float8_e4m3fn)
        assert torch.equal(q_fp8.float(), q)
        out = mqa_logits(
            q=(q_fp8, qs), kv=(k_fp8, sk), weights=weights,
            cu_seq_len_k_start=ks, cu_seq_len_k_end=ke, max_seqlen_k=n,
        )
        assert (out == 1).all(), (d, dtype, rows, extra, out[0, 0].item())


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32))
def test_mxfp8_k_repair_cancellation_and_boundary(dtype):
    """Preserve group order on both sides of the 1024-column repair limit."""
    from deepgemm import mqa_logits

    m, n, h, d = 128, 8192, 8, 128
    q = torch.zeros((m, h, d), dtype=torch.bfloat16, device="cuda")
    k = torch.zeros((n, d), dtype=torch.bfloat16, device="cuda")
    # Disjoint maxima keep the group exponents within the fast path's range.
    q[:, :, 4::32] = 256
    k[:, 5::32] = 256
    # The four groups of head 0 contribute +2**26, 0, -2**26 and +1.
    # Adding the last two groups first loses the unit contribution in FP32.
    q[:, 0, 0::64] = 8192
    k[:, 0] = 8192
    k[:, 64] = -8192
    q[:, 0, 96] = 1
    k[:, 96] = 1
    weights = torch.zeros((m, h), dtype=dtype, device="cuda")
    weights[:, 0] = 1
    ks = torch.zeros(m, dtype=torch.int32, device="cuda")
    ke = torch.full_like(ks, n)
    q_tup = _quantize_mx_groups_exact(q)

    for cols in (0, 1, 1024, 1025, n):
        # Q is zero on channel 34. Changing K here only triggers realignment loss.
        k[:, 34] = 0
        k[:cols, 34] = 9 / 512
        k_tup = _quantize_mx_groups_exact(k)
        out = mqa_logits(
            q=q_tup, kv=k_tup, weights=weights,
            cu_seq_len_k_start=ks, cu_seq_len_k_end=ke, max_seqlen_k=n,
        )
        assert (out == 1).all(), (dtype, cols, out[0, 0].item())


@pytest.mark.parametrize("fmt,d", [("mxfp8", 32), ("mxfp8", 64), ("mxfp8", 128),
                                   ("mxfp4", 64), ("mxfp4", 128)])
@pytest.mark.parametrize("n", (8192, 8193, 8194, 8195))
def test_mx_k_scale_tail_alignment(fmt, d, n):
    """Verify partial tail KV scale loads when N is not a multiple of 4."""
    from deepgemm import mqa_logits
    m, h = 128, 8
    fp4 = (fmt == "mxfp4")
    dtype = torch.int8 if fp4 else torch.float8_e4m3fn
    stored = d // 2 if fp4 else d
    q = torch.full((m, h, stored), 0x22 if fp4 else 1, dtype=dtype, device="cuda")
    k = torch.full((n, stored), 0x22 if fp4 else 1, dtype=dtype, device="cuda")
    sq = torch.full((m, h), 0x7F7F7F7F, dtype=torch.int32, device="cuda")
    exponents = torch.arange(n, dtype=torch.int32, device="cuda") % 4
    scale_bytes = torch.full((n, 4), 127, dtype=torch.uint8, device="cuda")
    scale_bytes[:, :d // 32] = (127 + exponents[:, None]).to(torch.uint8)
    sk = scale_bytes.view(torch.int32).flatten()
    w = torch.ones((m, h), dtype=torch.bfloat16, device="cuda")
    ke = torch.full((m,), n, dtype=torch.int32, device="cuda")
    ks = ke - 7
    out = mqa_logits(
        q=(q, sq), kv=(k, sk), weights=w,
        cu_seq_len_k_start=ks, cu_seq_len_k_end=ke, max_seqlen_k=7,
    )
    expected = (h * d * torch.exp2(exponents[-7:].float())).bfloat16().expand(m, 7)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("d", (32, 64, 128))
@pytest.mark.parametrize("neighbor_value", (0.0, 2.0**60))
def test_bf16_clipped_start_with_large_neighbor(d, neighbor_value):
    """Negative ks must clamp to 0 even when a neighbor row contains large finite BF16 values."""
    from deepgemm import mqa_logits
    q = torch.zeros((2, 1, d), dtype=torch.bfloat16, device="cuda")
    q[:, 0, 1] = 1
    q[0, 0, 0] = neighbor_value
    k = torch.zeros((4, d), dtype=torch.bfloat16, device="cuda")
    k[:, 1] = torch.arange(1, 5, device="cuda")
    weights = torch.ones((2, 1), dtype=torch.float32, device="cuda")
    ke = torch.full((2,), 4, dtype=torch.int32, device="cuda")
    ks = torch.tensor([0, -1], dtype=torch.int32, device="cuda")
    out = mqa_logits(
        q=(q, None), kv=(k, None), weights=weights,
        cu_seq_len_k_start=ks, cu_seq_len_k_end=ke, max_seqlen_k=4,
    )
    reference = torch.arange(1, 5, dtype=torch.float32, device="cuda")
    torch.testing.assert_close(out[1], reference, rtol=0, atol=0)


def _positive_int(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def _benchmark_call(call, expected_output, ks, ke, timing, warmup, rounds, iterations):
    for _ in range(warmup):
        result = call()
    torch.cuda.synchronize()
    start_event, end_event = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start_event.record()
    result = call()
    end_event.record()
    end_event.synchronize()
    probe_us = start_event.elapsed_time(end_event) * 1000.0
    nodes = 1 if (probe_us >= 200.0 or expected_output.numel() >= 4 * 1024 * 1024) else 10

    graph = None
    if timing in ("graph", "both"):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                result = call()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(nodes):
                result = call()
        graph.replay()
        torch.cuda.synchronize()
        columns = torch.arange(expected_output.shape[1], device=expected_output.device)[None, :]
        valid = columns < (ke - ks)[:, None]
        torch.testing.assert_close(result[valid], expected_output[valid], atol=1e-4, rtol=1e-4)

    samples = {kind: [] for kind in ("eager", "graph") if timing in (kind, "both")}
    try:
        for sample in range(rounds):
            order = tuple(samples) if sample % 2 == 0 else tuple(reversed(samples))
            for kind in order:
                start_event.record()
                if kind == "eager":
                    for _ in range(iterations):
                        result = call()
                    count = iterations
                else:
                    for _ in range(iterations):
                        graph.replay()
                    count = iterations * nodes
                end_event.record()
                end_event.synchronize()
                us = start_event.elapsed_time(end_event) * 1000.0 / count
                assert us > 0, "nonpositive event timing"
                samples[kind].append(us)
    finally:
        if graph is not None:
            graph.reset()
    values = dict(graph_nodes=nodes)
    for kind, times in samples.items():
        name = "eager_event" if kind == "eager" else "graph"
        values[name + "_us"] = statistics.median(times)
        values[name + "_samples_us"] = times
    return values


def _run_cli_matrix(options, parser):
    shapes = options.shape or BENCHMARK_SHAPES
    windows = BENCHMARK_WINDOWS if options.window == "all" else (options.window,)
    for m, n, h in shapes:
        if m > 2**31 - 1 or n > 2**31 - 1 or h not in (1, 2, 4, 8, 16, 32, 64, 128):
            parser.error("M/N must fit int32; H must be a power of two in [1,128]")
        if "causal" in windows and n < m:
            parser.error("causal window requires N >= M")
        if "cp" in windows and (n % m != 0 or m % 2 != 0):
            parser.error("cp window requires N % M == 0 and even M")
    if not torch.version.hip or not torch.cuda.is_available():
        parser.error("a HIP PyTorch build and gfx936/gfx938 device are required")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    arch = props.gcnArchName.split(":")[0]
    if arch not in ("gfx936", "gfx938"):
        parser.error("unsupported architecture: " + arch)
    if options.dtype == "fp8" and arch != "gfx938":
        parser.error("FP8 MQA requires gfx938")

    dtypes = FORMATS if options.dtype == "all" else (options.dtype,)
    if arch == "gfx936" and "fp8" in dtypes:
        print("SKIP fp8: requires gfx938", flush=True)
        dtypes = tuple(fmt for fmt in dtypes if fmt != "fp8")

    from deepgemm import op
    environment = dict(arch=arch, device=props.name, torch_version=torch.__version__,
                       hip_version=torch.version.hip, native_module=getattr(op, "__file__", "unknown"))
    print("MQA environment: " + json.dumps(environment), flush=True)

    rows = []
    torch.set_num_threads(1)
    with torch.no_grad():
        for fmt, shape, window in itertools.product(dtypes, shapes, windows):
            m, n, h = shape
            inputs, _, simulated = make_inputs(m, n, h, fmt)
            ks, ke = generate_ks_ke_tests(m, n, disable_cp=(window == "causal"))
            width = max(1, int((ke - ks).max().item()))
            call = partial(call_mqa, inputs, ks, ke, width)
            actual = call()
            context = f"{fmt} M={m} N={n} H={h} window={window}"
            try:
                reference = ref_mqa_logits(*simulated, ks, ke)
                metrics = numerical_errors(actual, reference, ks, ke)
                del reference
                simulated_tol = 3e-5 if fmt in ("bf16_fp4", "mxfp8", "mxfp4") else 5e-6
                assert metrics["diff"] < simulated_tol, metrics
                times = {} if options.no_benchmark else _benchmark_call(
                    call, actual, ks, ke, options.timing,
                    options.warmup, options.rounds, options.iterations,
                )
            except Exception as error:
                raise RuntimeError("MQA case failed: " + context) from error
            valid_values = metrics["valid_elements"]
            norm_err = metrics["max_abs"] / max(metrics["reference_max_abs"], 1e-12)
            row = dict(
                environment,
                dtype=fmt,
                M=m,
                N=n,
                H=h,
                D=128,
                window=window,
                max_seqlen_k=actual.shape[1],
                stride_logits=actual.stride(0),
                warmup=options.warmup,
                rounds=options.rounds,
                iterations=options.iterations,
                valid_values=valid_values,
                max_abs_error=metrics["max_abs"],
                normalized_max_error=norm_err,
                relative_l2=metrics["relative_l2"],
                rmse=metrics["rmse"],
                diff=metrics["diff"],
                **times,
            )
            for metric in ("eager_event", "graph"):
                if metric + "_us" in times:
                    row[metric + "_useful_tflops"] = 2 * 128 * h * valid_values / times[metric + "_us"] / 1e6
            rows.append(row)
            print(
                f"PASS {context} valid={valid_values} max_abs={metrics['max_abs']:.3e} "
                f"normalized={norm_err:.3e} diff={metrics['diff']:.3e}",
                flush=True,
            )
            for metric in ("eager_event", "graph"):
                if metric + "_us" in times:
                    samples_rounded = [round(value, 4) for value in times[metric + "_samples_us"]]
                    print(
                        f"  {metric}={times[metric + '_us']:.3f} us, "
                        f"useful={row[metric + '_useful_tflops']:.3f} TFLOPS, "
                        f"samples(us)={samples_rounded}",
                        flush=True,
                    )
            del call, actual
            del inputs, simulated, ks, ke
            torch.cuda.empty_cache()

    if options.csv:
        if options.csv.parent != Path("."):
            options.csv.parent.mkdir(parents=True, exist_ok=True)
        with options.csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            for row in rows:
                writer.writerow({
                    key: json.dumps(value) if isinstance(value, list) else value
                    for key, value in row.items()
                })
        print("CSV: " + str(options.csv.resolve()), flush=True)
    suffix = " (correctness only)" if options.no_benchmark else ""
    print(f"MQA matrix passed: {len(rows)} cases{suffix}", flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dtype", choices=("all", *FORMATS), default=None)
    parser.add_argument("--shape", nargs=3, action="append", type=_positive_int,
                        metavar=("M", "N", "H"), help="repeatable; overrides benchmark shapes; D=128")
    parser.add_argument("--window", choices=("all", *BENCHMARK_WINDOWS), default=None)
    parser.add_argument("--timing", choices=("eager", "graph", "both"), default=None)
    parser.add_argument("--warmup", type=_positive_int, default=None)
    parser.add_argument("--rounds", type=_positive_int, default=None)
    parser.add_argument("--iterations", type=_positive_int, default=None)
    parser.add_argument("--no-benchmark", action="store_true",
                        help="run correctness suite (pytest by default, or matrix without timing if --csv/matrix flags are given)")
    parser.add_argument("--csv", type=Path, default=None,
                        help="run correctness/timing matrix and export per-case metrics to CSV")
    options, remaining = parser.parse_known_args(sys.argv[1:] if argv is None else argv)

    matrix_requested = any(
        value is not None for value in (
            options.csv, options.dtype, options.shape,
            options.window, options.timing, options.warmup, options.rounds, options.iterations,
        )
    )
    if not matrix_requested:
        return pytest.main([__file__, *remaining])
    if remaining:
        parser.error("unrecognized arguments: " + " ".join(remaining))

    if options.dtype is None:
        options.dtype = "all"
    if options.window is None:
        options.window = "causal"
    if options.timing is None:
        options.timing = "both"
    if options.warmup is None:
        options.warmup = 10
    if options.rounds is None:
        options.rounds = 5
    if options.iterations is None:
        options.iterations = 20
    return _run_cli_matrix(options, parser)


if __name__ == "__main__":
    raise SystemExit(main())
