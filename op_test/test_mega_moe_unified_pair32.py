# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Replay unified and phased MegaMoE graphs with the same packed FP8 tensors.

For example, with a V4.1 EP8 wheel installed, run from outside the source tree

    DG_TOKEN_COUNTS=0,1,16,31,32,128,256,512 DG_MEGA_DISABLE_RING=1 \
        python3 test_mega_moe_unified_pair32.py 6

Use --unified-only for large prefill cases. DG_HOT_MULT=2 skews the routes.
The unified oracle uses the original W6 layout. Phased decode has its own
arithmetic, so its oracle uses ordinary pair32. With a capacity up to 256
the test also alternates graphs on two live buffers using automatic dispatch.
With --no-fast-math, a different rounded value must be reproduced at the
same coordinate by replaying the W6 kernel alone on the same inputs.
"""

import argparse
import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _pack(topk, experts):
    from deepgemm.group_gemm_weight_pack import pack_fp8_weight_pair32
    from deepgemm.m_group_gemm import pack_int8_weight_w6_ll as pack_w6
    from deepgemm.mega.mega_moe import (
        _C, _decode_payload, interleave_gate_up_scales, interleave_gate_up_weights,
        transform_weights_for_mega_moe,
    )

    hidden, intermediate = (4096, 1536) if topk == 8 else (5120, 2304)
    device = torch.cuda.current_device()
    raw = []
    for n, k in ((2 * intermediate, hidden), (hidden, intermediate)):
        w = torch.empty((experts, n, k), device=device, dtype=torch.float8_e4m3fn)
        for expert in w:
            values = torch.randn((n, k), device=device, dtype=torch.bfloat16)
            expert.copy_(values.mul_(32).clamp_(-448, 448))
        # Exercise contiguous scale views whose base is only float-aligned.
        sf = torch.rand(experts * n + 1, device=device)[1:].view(experts, n)
        sf.mul_(0.0005).add_(0.0002)
        raw.append((w, sf))

    (l1, s1), (l2, s2) = raw
    w6 = ((pack_w6(interleave_gate_up_weights(l1, granularity=16)).unsqueeze(-1),
           interleave_gate_up_scales(s1, granularity=16)), (pack_w6(l2.clone()), s2))
    plain = tuple((pack_fp8_weight_pair32(w), sf) for w, sf in raw)
    packed = transform_weights_for_mega_moe(*raw)
    for (source, _), (w, sf), (p, scale) in zip(raw, packed, plain):
        assert sf.data_ptr() == scale.data_ptr()
        if topk == 8:
            assert torch.equal(w.view(torch.uint8), p.view(torch.uint8))
        else:
            assert w.shape[3:] == (4, 2, 16, 16)
            direct = _C._pack_v41_pair32(source, False)
            assert torch.equal(direct.view(torch.uint8), p.view(torch.uint8))
            # The single-pass pack must produce exactly the bytes consumed
            # by phased decode, including channels that receive no tokens.
            expected = _C._pack_interleaved_decode(p, False)
            assert torch.equal(w.view(torch.uint8), expected.view(torch.uint8))
            alias = _decode_payload(w.detach().view_as(p))
            assert alias.data_ptr() == w.data_ptr() and alias.shape == w.shape
    return hidden, intermediate, w6, plain, packed


def _check_invalid_layouts(mega, out, buf, w6, plain, packed):
    # Each rank submits the same malformed layouts before capturing any graph.
    # A bad tag must fail at launch, before entering peer synchronization.
    def reject(first, second, message):
        try:
            mega.fp8_mega_moe(out, first, second, buf)
        except RuntimeError as exc:
            assert message in str(exc), exc
        else:
            raise AssertionError(f"accepted invalid weights {first[0].shape}, {second[0].shape}")

    l2, sf = plain[1]
    reject(plain[0], w6[1], "must agree on pair32 packing")
    reject(plain[0], (l2.transpose(-1, -2), sf), "pair32 layout")
    for bad_scale in (sf.flatten()[:-1], sf.t(), sf.bfloat16()):
        reject(plain[0], (l2, bad_scale), "FP32 scale")
    if packed[1][0].shape != l2.shape:
        reject(plain[0], packed[1], "pair32 layout")
        reject(packed[0], plain[1], "pair32 layout")
        # Grouped carriers can occupy as many bytes as raw pair32. Their
        # shape tags must be checked even when the payload is full size.
        for tail in ((8, 1, 16, 16), (1, 8, 16, 16), (8, 2, 8, 16)):
            first, second = ((w.view(*w.shape[:3], *tail), scale) for w, scale in plain)
            reject(first, second, "raw FP8 pair32")

    # A compact payload can have the very same backing storage. Its
    # shorter K16 vectors must never reach a raw unified B reader.
    def compact_view(pair):
        weight, scale = pair
        view = weight.flatten()[:weight.numel() // 4 * 3].view(*weight.shape[:-1], 12)
        return view, scale

    reject(compact_view(plain[0]), compact_view(plain[1]), "raw FP8 pair32")


def _compare(reference, candidates, step, control=None):
    rank = dist.get_rank()
    expected = reference.view(torch.int16)
    pending = []
    for i, y in enumerate(candidates, 1):
        bits = y.view(torch.int16)
        if torch.equal(bits, expected):
            continue
        where = (bits != expected).nonzero(as_tuple=True)
        assert control is not None, (rank, i, step, len(where[0]))
        # With fast math disabled, W6 itself can round differently as
        # rows arrive in different orders. Bound the rounding error first,
        # including FP32 cancellation near zero. Tolerance alone never passes.
        torch.testing.assert_close(y[where], reference[where], rtol=torch.finfo(y.dtype).eps,
                                   atol=torch.finfo(torch.float32).eps)
        values = bits[where]
        pending.append((where, values, torch.ones_like(values, dtype=torch.bool)))
    if control is None:
        return

    graph, w6 = control
    remaining = torch.empty((), dtype=torch.int32, device=reference.device)
    # All peers must join every replay, even ranks with no local differences.
    for attempt in range(0, 65, 8):
        remaining.zero_()
        for _, _, missing in pending:
            remaining.add_(missing.sum(dtype=remaining.dtype))
        dist.all_reduce(remaining)
        if not remaining.item():
            if rank == 0 and attempt:
                print(f"[W6 replay] step={step} all differences reproduced within {attempt} runs", flush=True)
            return
        assert attempt < 64, (step, "values not reproduced by W6", remaining.item())
        for _ in range(8):
            w6.fill_(float("nan"))
            graph.replay()
            for where, values, missing in pending:
                missing.logical_and_(values != w6.view(torch.int16)[where])


def _worker(rank, topk, counts, capacity, experts, unified_only, fast_math):
    from test_mega_moe_decode_interleaved import _boundary_routes, _routes
    import deepgemm.mega as mega

    torch.cuda.set_device(rank)
    torch.manual_seed(int(os.environ.get("DG_SEED", "20261208")) + rank)
    dist.init_process_group("nccl", rank=rank, world_size=len(counts))
    hidden, intermediate, w6, plain, packed = _pack(topk, experts)
    x = torch.randn((counts[rank], hidden), device=rank, dtype=torch.bfloat16)
    ids, scores = _routes(rank, counts, topk, experts)
    initial = ids.clone()

    def allocate(cap):
        return mega.get_symm_buffer_for_mega_moe(
            dist.group.WORLD, experts * len(counts), cap, topk, hidden, intermediate)

    # The loader packs once. Creating a second buffer changes the global
    # capacity hint and must not change the first buffer's launch policy.
    buffers = {}
    captures = []
    if not unified_only and capacity <= 256:
        os.environ.pop("MEGAMOE_W8A8_DECODE_OPT_ENABLE", None)
        os.environ["MEGAMOE_W8A8_DECODE_OPT_THRESHOLD"] = "256"
        buffers[True] = allocate(capacity)
        buffers[False] = allocate(4096)
    for decode in ([False] if unified_only else [False, True]):
        if buffers:
            buf = buffers[decode]
        else:
            os.environ["MEGAMOE_W8A8_DECODE_OPT_ENABLE"] = str(int(decode))
            buf = allocate(capacity)
        assert buf.decode == decode
        layouts = [plain] if decode else [w6, plain]
        layouts.append(packed)
        if topk != 8:
            layouts.append(plain if rank % 2 else packed)
        outputs = [torch.empty_like(x) for _ in layouts]
        if not decode:
            _check_invalid_layouts(mega, outputs[0], buf, w6, plain, packed)

        def run(count=counts[rank], weights=layouts, results=outputs):
            for (l1, l2), y in zip(weights, results):
                mega.mega_moe_preprocess(x[:count], ids[:count], scores[:count], buf, count)
                mega.fp8_mega_moe(y[:count], l1, l2, buf, activation_clamp=10.0, fast_math=fast_math)

        ids.copy_(initial)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run()
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
        control = None
        if not fast_math and not decode:
            control = (torch.cuda.CUDAGraph(), torch.empty_like(x))
            with torch.cuda.graph(control[0], stream=stream):
                run(weights=[w6], results=[control[1]])

        def check(step, empty=False):
            for y in outputs:
                y.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            assert torch.isfinite(outputs[0]).all()
            if empty:
                assert not outputs[0].count_nonzero()
            _compare(outputs[0], outputs[1:], step, None if empty else control)

        check("all")
        original = outputs[0].clone()
        ids[:, 1:] = -1
        check("masked")
        ids.fill_(-1)
        check("empty", empty=True)
        ids.copy_(initial)
        check("refilled")
        if not decode and any(counts):
            # Zero senders still join peer synchronization. Replay an
            # all-zero graph on the live buffers, then use the first graph
            # again to expose stale arrival masks or expert counters.
            zero_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(zero_graph, stream=stream):
                run(0)
            for y in outputs:
                y.fill_(1)
            for _ in range(3):
                zero_graph.replay()
            torch.cuda.synchronize()
            assert all((y == 1).all() for y in outputs)
            check("after zero tokens")
            _compare(original, [outputs[0]], "restored W6", control)
            del zero_graph
        for rows, case in _boundary_routes(rank, counts, topk, experts, ids):
            if len(rows) > experts:
                continue
            ids.copy_(case)
            check(rows)
        dist.barrier()
        if buffers:
            captures.append((graph, outputs, original, control))
        else:
            del graph, control
            buf.destroy()
    if buffers:
        ids.copy_(initial)
        for graph, outputs, expected, control in captures * 2:
            for y in outputs:
                y.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            _compare(expected, outputs, "alternating buffers", control)
        dist.barrier()
        del graph, control
        captures.clear()
        for buf in buffers.values():
            buf.destroy()
    dist.destroy_process_group()
    print(f"[unified-pair32] rank={rank} tokens={counts[rank]} PASS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topk", type=int, choices=(3, 6, 8))
    parser.add_argument("--experts-per-rank", type=int)
    parser.add_argument("--unified-only", action="store_true")
    parser.add_argument("--no-fast-math", action="store_true")
    args = parser.parse_args()
    experts = args.experts_per_rank
    if experts is None:
        experts = {3: 20, 6: 52, 8: 44}[args.topk]
    counts = tuple(map(int, os.getenv("DG_TOKEN_COUNTS", "0,1,16,31,32,128,256,512").split(",")))
    capacity = int(os.getenv("DG_MAX_TOKENS", str(max(1, max(counts)))))
    assert len(counts) in (4, 8) and min(counts) >= 0 and capacity >= max(1, max(counts))
    assert args.topk <= experts <= 256
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    os.environ["MEGAMOE_W8A8_DECODE_OPT_ENABLE"] = "0"
    os.environ["MEGAMOE_W8A8_WEIGHT_INTERLEAVE"] = "1"
    os.environ["MEGAMOE_W8A8_DECODE_GROUPED"] = "0"
    os.environ["MEGAMOE_W8A8_DECODE_COMPACT_CARRIER"] = "0"
    mp.spawn(_worker, args=(args.topk, counts, capacity, experts, args.unified_only,
                            not args.no_fast_math), nprocs=len(counts), join=True)
