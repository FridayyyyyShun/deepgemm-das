# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Single-GPU parity, CUDA Graph, and perf verification for DeepGEMM FP4 paged MQA logits vs LightOp."""

from __future__ import annotations

import os
import sys
import torch

import deepgemm as dg
import lightop.op as lo_op

NUM_CUS = 64
PAGE_SLOTS = 64
PAYLOAD_BYTES = 64
SCALE_BYTES = 4
ROW_BYTES = PAYLOAD_BYTES + SCALE_BYTES  # 68


def bench_us(fn, warmup: int = 10, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def assemble_pool(num_pages: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    payload = torch.randint(0, 256, (num_pages, PAGE_SLOTS * PAYLOAD_BYTES), generator=g, device="cuda", dtype=torch.uint8)
    # Well-behaved UE8M0 scale exponents around 2^-5 .. 2^0 (122..127) to avoid NaN/Inf
    scales = torch.randint(122, 128, (num_pages, PAGE_SLOTS * SCALE_BYTES), generator=g, device="cuda", dtype=torch.uint8)
    flat = torch.cat([payload, scales], dim=1).contiguous()
    return flat.view(num_pages, PAGE_SLOTS, 1, ROW_BYTES)


def make_case(rows: int, num_heads: int, table_block_size: int, rpr: int, ctx_len: int, seed: int = 42):
    g = torch.Generator(device="cuda").manual_seed(seed)
    num_seqs = max(1, rows // rpr)
    blocks_per_seq = (ctx_len + table_block_size - 1) // table_block_size
    if table_block_size == 64:
        num_pages = num_seqs * blocks_per_seq
        bt_seqs = torch.arange(num_pages, device="cuda", dtype=torch.int32).reshape(num_seqs, blocks_per_seq)
    else:
        total_blocks = num_seqs * blocks_per_seq
        num_pages = (total_blocks * table_block_size + PAGE_SLOTS - 1) // PAGE_SLOTS
        bt_seqs = torch.arange(total_blocks, device="cuda", dtype=torch.int32).reshape(num_seqs, blocks_per_seq)
    # Ensure pages are unique/bounded and shuffled deterministically
    q_fp4 = torch.randint(0, 256, (rows, 1, num_heads, PAYLOAD_BYTES), generator=g, device="cuda", dtype=torch.uint8)
    sf_bytes = torch.randint(122, 128, (rows, 1, num_heads, SCALE_BYTES), generator=g, device="cuda", dtype=torch.uint8)
    q_sf = sf_bytes.view(torch.int32).squeeze(-1).contiguous()
    weights = torch.randn((rows, num_heads), generator=g, device="cuda", dtype=torch.float32) * 0.1
    kv_cache = assemble_pool(num_pages, seed=seed + 1)
    seq_lens_base = torch.full((num_seqs,), ctx_len, device="cuda", dtype=torch.int32)
    if rpr > 1:
        context_lens = seq_lens_base.repeat_interleave(rpr)[:rows].contiguous()
        block_table = bt_seqs.repeat_interleave(rpr, dim=0)[:rows].contiguous()
    else:
        context_lens = seq_lens_base
        block_table = bt_seqs
    return q_fp4, q_sf, kv_cache, weights, context_lens, block_table, ctx_len, table_block_size, rpr


def run_lightop(q_fp4, q_sf, kv_cache, weights, context_lens, block_table, max_ctx, tb, rpr):
    sched = lo_op.get_paged_mqa_logits_fp4_metadata(context_lens, 64, NUM_CUS, rpr)
    return lo_op.paged_mqa_logits_fp4(
        q_fp4, q_sf, kv_cache, weights, context_lens, block_table, sched, max_ctx, tb, None, rpr
    )


def run_deepgemm(q_fp4, q_sf, kv_cache, weights, context_lens, block_table, max_ctx, tb, rpr, mode: str):
    os.environ["DG_FP4_PAGED_MQA_KERNEL"] = mode
    sched = dg.get_paged_mqa_logits_fp4_metadata(context_lens, 64, NUM_CUS, rpr)
    return dg.paged_mqa_logits_fp4(
        q_fp4, q_sf, kv_cache, weights, context_lens, block_table, sched, max_ctx, tb, None, rpr
    )


def masked_valid_diff(a: torch.Tensor, b: torch.Tensor, context_lens: torch.Tensor) -> tuple[float, bool]:
    # clean_logits=False: only positions < context_lens[row] are defined
    max_diff = 0.0
    all_finite = True
    for row in range(a.shape[0]):
        n = int(context_lens[row].item())
        va = a[row, :n]
        vb = b[row, :n]
        if not (torch.isfinite(va).all().item() and torch.isfinite(vb).all().item()):
            all_finite = False
        d = float((va - vb).abs().max().item()) if n > 0 else 0.0
        if d > max_diff:
            max_diff = d
    return max_diff, all_finite


def main():
    cases = [
        ("dense_dec_b32_c2", 32, 32, 64, 1, 55798),
        ("dense_dec_b32_c1", 32, 32, 64, 1, 111596),
        ("dense_ver_b32_r6_c2", 192, 32, 64, 6, 55798),
        ("dense_ver_b32_r6_c1", 192, 32, 64, 6, 111596),
        ("dense_drf_b32_r5_c2", 160, 32, 64, 5, 55798),
        ("sparse_b32_b8", 32, 32, 8, 1, 4096),
        ("sparse_b192_b8", 192, 32, 8, 1, 4096),
    ]
    print(f"{'case':22s} {'mode':10s} {'lo_us':>8s} {'dg_us':>8s} {'ratio':>7s} {'max_diff':>10s} {'finite':>6s}")
    failed = False
    for name, rows, h, tb, rpr, ctx in cases:
        args = make_case(rows, h, tb, rpr, ctx)
        q_fp4, q_sf, kv_cache, weights, context_lens, block_table, max_ctx, tb, rpr = args
        out_lo = run_lightop(*args)
        lo_us = bench_us(lambda: run_lightop(*args))
        modes = ("row_reuse", "bf8", "auto") if (tb == 64 and rpr == 1) else ("row_reuse", "auto")
        for mode in modes:
            try:
                out_dg = run_deepgemm(*args, mode)
            except Exception as exc:
                print(f"{name:22s} {mode:10s} {lo_us:8.1f} {'ERR':>8s} {'-':>7s} {'-':>10s} {'NO':>6s}  {exc}")
                failed = True
                continue
            diff, fin = masked_valid_diff(out_dg, out_lo, context_lens)
            dg_us = bench_us(lambda: run_deepgemm(*args, mode))
            ratio = dg_us / lo_us if lo_us > 0 else 0.0
            print(f"{name:22s} {mode:10s} {lo_us:8.1f} {dg_us:8.1f} {ratio:7.3f} {diff:10.3e} {str(fin):>6s}")
            if not fin:
                failed = True
            if mode == "row_reuse" and diff != 0.0:
                print(f"  FAIL: row_reuse expected bit-exact, got max_diff={diff}")
                failed = True
            if mode == "bf8" and diff > 3e-4:
                print(f"  FAIL: bf8 expected <= 3e-4, got max_diff={diff}")
                failed = True
            if mode == "auto" and ratio > 1.03:
                print(f"  FAIL: auto regressed >3% ({ratio:.3f}x)")
                failed = True

    print("\n=== CUDA Graph capture/replay (auto) ===")
    os.environ["DG_FP4_PAGED_MQA_KERNEL"] = "auto"
    for name, rows, h, tb, rpr, ctx in [
        ("dense_dec_b32_c2", 32, 32, 64, 1, 55798),
        ("dense_ver_b32_r6_c2", 192, 32, 64, 6, 55798),
        ("dense_drf_b32_r5_c2", 160, 32, 64, 5, 55798),
    ]:
        args = make_case(rows, h, tb, rpr, ctx)
        q_fp4, q_sf, kv_cache, weights, context_lens, block_table, max_ctx, tb, rpr = args
        out_eager = run_deepgemm(*args, "auto").clone()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            sched_g = dg.get_paged_mqa_logits_fp4_metadata(context_lens, 64, NUM_CUS, rpr)
            out_g = dg.paged_mqa_logits_fp4(
                q_fp4, q_sf, kv_cache, weights, context_lens, block_table, sched_g, max_ctx, tb, None, rpr
            )
        g.replay()
        torch.cuda.synchronize()
        diff, fin = masked_valid_diff(out_g, out_eager, context_lens)
        ok = fin and diff == 0.0
        print(f"  {name:22s}: graph_replay_exact={ok} (max_diff={diff:.3e}, finite={fin})")
        if not ok:
            failed = True

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
