# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Check V4.1 EP8 host dispatch and replay using one shared SymmBuffer.

Run from a writable log directory with an installed wheel. Run once with
MEGAMOE_W8A8_WEIGHT_INTERLEAVE=0 and once with it set to 1.
"""

import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


ENABLE = "MEGAMOE_W8A8_DECODE_OPT_ENABLE"
THRESHOLD = "MEGAMOE_W8A8_DECODE_OPT_THRESHOLD"


def _worker(rank):
    import deepgemm.mega as mega
    from test_mega_moe_decode_interleaved import _routes

    torch.cuda.set_device(rank)
    torch.manual_seed(20261223 + rank)
    dist.init_process_group("nccl", rank=rank, world_size=8)
    hidden, ih, experts, topk = 5120, 2304, 52, 6
    buf = mega.get_symm_buffer_for_mega_moe(dist.group.WORLD, 8 * experts, 4096, topk, hidden, ih)
    assert buf.decode

    def weight(n, k):
        # A narrow alphabet is also eligible for lossless decode-only packing.
        w = torch.randint(-8, 9, (experts, n, k), device=rank, dtype=torch.int8)
        return w.to(torch.float8_e4m3fn), torch.full((experts, n), 0.005, device=rank)

    weights = mega.transform_weights_for_mega_moe(weight(2 * ih, hidden), weight(hidden, ih))
    interleave = int(os.environ["MEGAMOE_W8A8_WEIGHT_INTERLEAVE"])
    tail = (4, 2, 16, 16) if interleave else (2, 4, 16, 16)
    assert all(w.shape[3:] == tail for w, _ in weights)
    x = torch.randn((257, hidden), dtype=torch.bfloat16, device=rank)
    ids, scores = _routes(rank, [257] * 8, topk, experts)
    stream = torch.cuda.Stream()
    cfg = Path(f"megamoe_cfg_rank{rank}.log")
    graphs = []
    recorded = []
    buf.set_capture_route_hook(lambda buffer, phased: recorded.append((buffer, phased)))
    last_phased = False

    def before_submit(phased):
        nonlocal last_phased
        if last_phased and not phased:
            buf.clean_unified_buffer()
        last_phased = phased

    def run(rows, mode, capture, phased):
        if mode is None:
            os.environ.pop(ENABLE, None)
        else:
            os.environ[ENABLE] = str(mode)
        y = torch.full_like(x[:rows], float("nan"))

        def launch():
            mega.mega_moe_preprocess(x[:rows], ids[:rows], scores[:rows], buf, rows)
            mega.fp8_mega_moe(y, *weights, buf)

        graph = None
        recorded.clear()
        if capture:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                launch()
            before_submit(phased)
            graph.replay()
        else:
            before_submit(phased)
            launch()
        torch.cuda.synchronize()
        assert recorded == ([(buf, phased)] if capture and mode is None else [])
        line = cfg.read_text().splitlines()[-1]
        assert f"tokens={rows} max=4096 " in line and "pair32=1 ring=0" in line, line
        assert f"decode_auto={int(mode is None)} capture={int(capture) if mode is None else -1}" in line, line
        assert f"decode_interleaved={interleave} " in line and "decode_grouped=0 " in line, line
        assert (" -> DECODE " if phased else " -> HT ") in line, line
        assert f"decode_weight_bits={8 if phased else 0} " in line, line
        if phased and "sms=64 " in line and "DG_MEGA_DECODE_BM" not in os.environ:
            if rows == 32:
                assert "DECODE BM16 BN256" in line and "decode_fixed32=1" in line, line
            if rows == 192:
                assert "DECODE BM64 BN128" in line and "decode_bm64_push=0" in line, line
        assert torch.isfinite(y).all() and y.count_nonzero(), line
        return graph, y

    # Each family's forced eager output is its own oracle. Their activation
    # and return quantization differ, so compare like with like.
    for rows in (32, 192, 256, 257):
        _, unified = run(rows, 0, False, False)
        _, phased = run(rows, 1, False, True)
        _, eager = run(rows, None, False, False)
        assert torch.equal(eager, unified)
        graph, y = run(rows, None, True, rows <= 256)
        graphs.append((graph, y, phased if rows <= 256 else unified, rows <= 256))
        if rows in (32, 192):
            # Replay against the original grid with the same weights and routes.
            os.environ["DG_MEGA_DECODE_BM"] = "16" if rows == 32 else "48"
            _, reference = run(rows, 1, False, True)
            del os.environ["DG_MEGA_DECODE_BM"]
            assert torch.equal(y, reference)
        if rows in (32, 257):
            force = int(rows > 256)
            graph, y = run(rows, force, True, force)
            graphs.append((graph, y, phased if force else unified, bool(force)))

    # One sender above the configured cutoff must keep all peers on unified.
    os.environ[THRESHOLD] = "31"
    rows = 32 if rank == 0 else 16
    _, unified = run(rows, 0, False, False)
    graph, y = run(rows, None, True, False)
    graphs.append((graph, y, unified, False))
    os.environ[ENABLE] = "0"
    recorded.clear()
    for graph, y, reference, phased in graphs * 2:
        assert torch.equal(y, reference)
        y.fill_(float("nan"))
        before_submit(phased)
        graph.replay()
        assert torch.equal(y, reference)
    assert not recorded
    dist.barrier()
    buf.destroy()
    dist.destroy_process_group()
    print(f"[auto-phased] rank={rank} interleave={interleave} PASS", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    os.environ.setdefault("MEGAMOE_W8A8_WEIGHT_INTERLEAVE", "0")
    os.environ["DG_MEGA_CFG_LOG"] = "1"
    os.environ.pop("DG_MEGA_DECODE_BM", None)
    os.environ.pop("DG_MEGA_DECODE_VARIANT", None)
    os.environ.pop(ENABLE, None)
    os.environ.pop(THRESHOLD, None)
    mp.spawn(_worker, nprocs=8, join=True)
