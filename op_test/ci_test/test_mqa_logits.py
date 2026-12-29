# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Standalone CI checks for non-paged MQA logits.

The prefill matrix follows DeepGEMM's test_mqa_logits (2026-11-30):
https://github.com/deepseek-ai/DeepGEMM/blob/main/tests/test_attention.py

Use D=128 for the large causal/CP cases and timing. Smaller regressions cover
all supported head dimensions, nonzero starts, empty windows, NaNs and graphs.
Compare only the valid prefix of each output row, starting at KV index ks[i].

Run:
    python -m pytest -q op_test/ci_test/test_mqa_logits.py
    python op_test/ci_test/test_mqa_logits.py --acc
    python op_test/ci_test/test_mqa_logits.py --per
Performance results are exported beside this script as test_mqa_logits.csv.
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

import pytest
import torch


MX_FORMATS = ("mxfp8", "mxfp4")
FORMATS = ("bf16", "int8", "fp8", "bf16_fp4", *MX_FORMATS)
FMT_HEAD_DIMS = [
    (fmt, d) for fmt in FORMATS
    for d in ((64, 128) if fmt in ("bf16_fp4", "mxfp4") else (32, 64, 128))
]
OFFICIAL_CASES = list(itertools.product((2048, 8192), (8192, 65536), (32, 64), (False, True)))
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
    w_dtype = torch.bfloat16 if fmt in MX_FORMATS else torch.float32
    weights = torch.randn(m, h, device="cuda", dtype=w_dtype)
    if fmt == "bf16":
        return (q, kv, weights, None), (q, kv, weights), (q, kv, weights)
    if fmt == "bf16_fp4":
        packed, kv_sf, simulated_kv = quantize_fp4(kv)
        return (q, packed, weights, kv_sf), (q, kv, weights), (q, simulated_kv, weights)
    if fmt in MX_FORMATS:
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
    report = dict(kind=kind, fmt=fmt, layout="compact", shape=list(shape), **values)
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


def diff_tolerances(fmt):
    return (.02, 3e-5) if fmt == "bf16_fp4" or fmt in MX_FORMATS else (1e-3, 5e-6)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("m,n,h,disable_cp", OFFICIAL_CASES)
def test_official_mqa_logits(fmt, m, n, h, disable_cp):
    inputs, original, simulated = make_inputs(m, n, h, fmt)
    ks, ke = generate_ks_ke_tests(m, n, disable_cp)
    width = int((ke - ks).max().item())
    actual = call_mqa(inputs, ks, ke, width)
    expected_dtype = torch.bfloat16 if fmt in MX_FORMATS else torch.float32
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
    report_case("official", fmt, (m, n, h, 128), cp=not disable_cp,
                original=errors, simulated=simulated_errors, consistency_repeats=20)
    diff_tol, simulated_tol = diff_tolerances(fmt)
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
    assert errors["diff"] < diff_tolerances(fmt)[1], errors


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
        assert errors["diff"] < diff_tolerances(fmt)[1], errors


def _unit_inputs(fmt, d, m, n):
    """Eight heads with unit data, weights and all scales for exact checks."""
    inputs, _, _ = make_inputs(m, n, 8, fmt, d=d)
    q, k, weights, sf = inputs
    mx = fmt in MX_FORMATS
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


@pytest.mark.parametrize("name", ("kv_scale", "clean_logit", "clean_logits", "D_out"))
def test_rejects_removed_keywords(name):
    from deepgemm import mqa_logits
    q, k, weights, _ = _unit_inputs("bf16", 64, 1, 4)
    ks = torch.zeros(1, device="cuda", dtype=torch.int32)
    with pytest.raises(TypeError, match=f"unexpected keyword argument '{name}'"):
        mqa_logits(q, k, weights, ks, ks + 4, max_seqlen_k=4, **{name: None})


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
        if m > 2**31 - 1 or n > 2**31 - 1 or h > 128:
            parser.error("M/N must fit int32 and H must be in [1,128]")
        if options.dtype not in MX_FORMATS and (h & (h - 1)):
            parser.error("select mxfp8 or mxfp4 for a non-power-of-two head count")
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
                _, simulated_tol = diff_tolerances(fmt)
                assert metrics["diff"] < simulated_tol, metrics
                times = _benchmark_call(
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
                output="compact",
                M=m,
                N=n,
                H=h,
                D=128,
                window=window,
                clean_logit=False,  # Retain the CI CSV field for unfilled output.
                output_width=actual.shape[1],
                output_stride=actual.stride(0),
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
            print(
                f"PASS {context} valid={valid_values} max_abs={metrics['max_abs']:.3e} "
                f"normalized={norm_err:.3e} diff={metrics['diff']:.3e}",
                flush=True,
            )
            # CI consumes a separate row for each timing method.
            for metric in ("eager_event", "graph"):
                if metric + "_us" in times:
                    row[metric + "_useful_tflops"] = 2 * 128 * h * valid_values / times[metric + "_us"] / 1e6
            for timing in ("eager_event", "graph"):
                if timing + "_us" not in times:
                    continue
                us = times[timing + "_us"]
                tflops = row[timing + "_useful_tflops"]
                rows.append(dict(row, timing=timing, **{"latency(us)": us, "TFlops": tflops}))
                print(f"  {timing}={us:.3f} us, useful={tflops:.3f} TFLOPS", flush=True)
            del call, actual, inputs, simulated, ks, ke
            torch.cuda.empty_cache()

    path = Path(__file__).resolve().with_suffix(".csv")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value) if isinstance(value, list) else value
                for key, value in row.items()
            })
    print(f"saved {path} ({len(rows)} timing rows)", flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--acc", action="store_true", help="accuracy tests; fail immediately on mismatch")
    group.add_argument("--per", action="store_true", help="performance tests; export CSV beside this script")
    parser.add_argument("--dtype", choices=("all", *FORMATS), default="all")
    parser.add_argument("--output", choices=("compact",), default="compact")
    parser.add_argument("--shape", nargs=3, action="append", type=_positive_int)
    parser.add_argument("--window", choices=("all", *BENCHMARK_WINDOWS), default="causal")
    parser.add_argument("--timing", choices=("eager", "graph", "both"), default="both")
    parser.add_argument("--warmup", type=_positive_int, default=10)
    parser.add_argument("--rounds", type=_positive_int, default=5)
    parser.add_argument("--iterations", type=_positive_int, default=20)
    options = parser.parse_args(argv)
    if options.acc:
        return pytest.main([__file__, "-x", "-v"])
    return _run_cli_matrix(options, parser)


if __name__ == "__main__":
    raise SystemExit(main())
