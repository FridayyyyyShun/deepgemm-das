# SPDX-License-Identifier: Apache-2.0
"""Bitwise output checks for Scheme 2 of paged_mqa_logits_fp4."""

import pytest
import torch

import deepgemm as dg


MODE = "DG_FP4_PAGED_MQA_KERNEL"
# requests, rows per request, heads, table block size, output width, scheduled
CASES = {
    "req6": (4, 6, 32, 64, 4353, True),
    "row_reuse": (8, 5, 32, 64, 4353, True),
    "persistent": (5, 1, 32, 8, 1027, True),
    "grid": (3, 1, 64, 64, 301, False),
}


def make_case(requests, rpr, heads, tb, width, scheduled, wide_scales=False):
    rows = requests * rpr
    blocks = (width + tb - 1) // tb
    pages = (requests * blocks * tb + 63) // 64
    gen = torch.Generator(device="cuda").manual_seed(42)

    def random_bytes(*shape, scales=False):
        low, high = (116, 133) if wide_scales else (122, 128)
        if not scales:
            low, high = 0, 256
        return torch.randint(low, high, shape, device="cuda", dtype=torch.uint8, generator=gen)

    q = random_bytes(rows, 1, heads, 64)
    q_sf = random_bytes(rows, 1, heads, 4, scales=True).view(torch.int32).squeeze(-1)
    # Each physical page contains all payloads followed by all scale bytes.
    kv = torch.cat([random_bytes(pages, 4096), random_bytes(pages, 256, scales=True)], dim=1)
    weights = torch.randn(rows, heads, generator=gen, device="cuda", dtype=torch.float32)
    ids = torch.randperm(requests * blocks, generator=gen, device="cuda", dtype=torch.int32)
    table = ids.view(requests, blocks).repeat_interleave(rpr, dim=0)
    lens = width - torch.arange(rows, device="cuda", dtype=torch.int32) % 17
    meta = None
    if scheduled:
        cus = torch.cuda.get_device_properties(q.device).multi_processor_count
        meta = dg.get_paged_mqa_logits_fp4_metadata(lens, 64, cus, rpr)
    return dict(q=q, q_sf=q_sf, kv_cache=kv.view(pages, 64, 1, 68), weights=weights,
                context_lens=lens, block_table=table, schedule_meta=meta,
                max_context_len=width, table_block_size=tb, rows_per_request=rpr)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("wide_scales", [False, True])
def test_output_bits(monkeypatch, case, wide_scales):
    monkeypatch.setenv(MODE, "row_reuse")
    args = make_case(*CASES[case], wide_scales=wide_scales)
    logits = dg.paged_mqa_logits_fp4
    fp32 = logits(**args)
    rows, width = args["q"].size(0), args["max_context_len"]
    valid = torch.arange(width, device="cuda") < args["context_lens"][:, None]
    assert fp32.dtype == torch.float32 and fp32.shape == (rows, width)
    assert torch.isfinite(fp32[valid]).all()
    explicit = logits(**args, out_dtype=torch.float32)
    assert torch.equal(explicit[valid].view(torch.int32), fp32[valid].view(torch.int32))

    expected = fp32[valid].bfloat16().view(torch.int16)
    bf16 = logits(**args, out_dtype=torch.bfloat16)
    assert bf16.dtype == torch.bfloat16 and bf16.shape == fp32.shape
    assert torch.equal(bf16[valid].view(torch.int16), expected)

    # Infer dtype from out and preserve all padding, including the extra columns.
    out = torch.full((rows, width + 7), torch.nan, dtype=torch.bfloat16, device="cuda")
    result = logits(**args, out=out)
    assert result.data_ptr() == out.data_ptr()
    assert torch.equal(out[:, :width][valid].view(torch.int16), expected)
    assert torch.isnan(out[:, :width][~valid]).all() and torch.isnan(out[:, width:]).all()


def test_dtype_dispatch(monkeypatch):
    # Dense decode is eligible for Scheme 1 on gfx938 in FP32 auto mode.
    args = make_case(4, 1, 32, 64, 4353, True)
    valid = torch.arange(4353, device="cuda") < args["context_lens"][:, None]
    logits = dg.paged_mqa_logits_fp4
    monkeypatch.setenv(MODE, "row_reuse")
    expected = logits(**args)[valid].bfloat16()
    monkeypatch.setenv(MODE, "auto")
    actual = logits(**args, out_dtype=torch.bfloat16)
    assert torch.equal(actual[valid].view(torch.int16), expected.view(torch.int16))
    with pytest.raises(RuntimeError, match="out_dtype must be"):
        logits(**args, out_dtype=torch.float16)
    with pytest.raises(RuntimeError, match="must match"):
        logits(**args, out=actual, out_dtype=torch.float32)
    with pytest.raises(RuntimeError, match="must match"):
        logits(**args, out=actual.float(), out_dtype=torch.bfloat16)
    monkeypatch.setenv(MODE, "bf8")
    with pytest.raises(RuntimeError, match="only supports FP32"):
        logits(**args, out_dtype=torch.bfloat16)
