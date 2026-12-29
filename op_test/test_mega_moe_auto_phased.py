# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Check V4.1 EP8 host dispatch and replay using one shared SymmBuffer.

Run from a writable log directory with an installed wheel. Run once with
MEGAMOE_W8A8_WEIGHT_INTERLEAVE=0 and once with it set to 1.
"""

from contextlib import contextmanager
import os
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


ENABLE = "MEGAMOE_W8A8_DECODE_OPT_ENABLE"
THRESHOLD = "MEGAMOE_W8A8_DECODE_OPT_THRESHOLD"


@contextmanager
def _capture_config():
    """Read the C++ launcher diagnostic and forward it to the test log."""
    lines = []
    with tempfile.TemporaryFile(dir=".") as capture:
        stderr = os.dup(2)
        try:
            os.dup2(capture.fileno(), 2)
            yield lines
        finally:
            os.dup2(stderr, 2)
            os.close(stderr)
            capture.seek(0)
            data = capture.read()
            os.write(2, data)
            lines.extend(s for s in data.decode(errors="replace").splitlines() if "[cfg] rank=" in s)


def _worker(rank, experts):
    import deepgemm.mega as mega
    from test_mega_moe_decode_interleaved import _routes

    torch.cuda.set_device(rank)
    torch.manual_seed(20261223 + rank)
    dist.init_process_group("nccl", rank=rank, world_size=8)
    hidden, ih, topk = 5120, 2304, 6
    def allocate(capacity):
        return mega.get_symm_buffer_for_mega_moe(
            dist.group.WORLD, 8 * experts, capacity, topk, hidden, ih)

    buf = allocate(4096)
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
    graphs = []
    references = {}

    def launch(rows, y, explicit=None):
        if rows:
            mega.mega_moe_preprocess(x[:rows], ids[:rows], scores[:rows], buf, rows)
        if explicit is None:
            mega.fp8_mega_moe(y, *weights, buf)
        else:
            mega.fp8_mega_moe(y, *weights, buf, use_decode_phased=explicit)

    def run(rows, mode, capture, phased, explicit=None):
        if mode is None:
            os.environ.pop(ENABLE, None)
        else:
            os.environ[ENABLE] = str(mode)
        y = torch.full_like(x[:rows], float("nan"))
        graph = None
        with _capture_config() as lines:
            if capture:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    launch(rows, y, explicit)
                graph.replay()
            else:
                launch(rows, y, explicit)
        torch.cuda.synchronize()
        line, = lines
        assert f"tokens={rows} max={buf.num_max_tokens_per_rank} " in line, line
        assert "pair32=1 ring=0" in line, line
        assert f"decode_auto={int(mode is None and not explicit)} use_decode_phased={int(bool(explicit))}" in line, line
        assert f"decode_interleaved={interleave} " in line and "decode_grouped=0 " in line, line
        assert (" -> DECODE " in line) == phased, line
        assert f"decode_weight_bits={8 if phased else 0} " in line, line
        if phased and "sms=64 " in line and experts == 52 and buf.num_max_tokens_per_rank == 4096:
            if rows == 32:
                assert "DECODE BM16 BN256" in line and "decode_fixed32=1" in line, line
            if rows == 192:
                assert "DECODE BM64 BN128" in line and "decode_bm64_push=0" in line, line
        assert torch.isfinite(y).all() and (not rows or y.count_nonzero()), line
        return graph, y

    # Each family's forced eager output is its own oracle. Their activation
    # and return quantization differ, so compare like with like.
    for rows in (32, 192, 256, 257):
        _, unified = run(rows, 0, False, False)
        _, phased = run(rows, 1, False, True)
        references[rows, False] = unified
        references[rows, True] = phased
        _, eager = run(rows, None, False, False)
        assert torch.equal(eager, unified)
        # A small captured batch in a large workspace must stay unified.
        graph, y = run(rows, None, True, False)
        graphs.append((graph, y, unified))
        os.environ[THRESHOLD] = "0"
        os.environ["DG_MEGA_DECODE_BM"] = "invalid"
        for capture in (False, True):
            graph, y = run(rows, 0, capture, True, explicit=True)
            assert torch.equal(y, phased)
            if capture:
                graphs.append((graph, y, phased))
        del os.environ["DG_MEGA_DECODE_BM"], os.environ[THRESHOLD]
        if rows in (32, 257):
            graph, y = run(rows, 1, True, True, explicit=False)
            graphs.append((graph, y, phased))

    # Alternate protocols without an observer, vote or extra cleanup. Empty
    # decode ranks must participate, including before a unified launch.
    os.environ.pop(ENABLE, None)
    references[0, True] = x[:0]
    sequence = [(32, True), (32, False), (257, True), (192, False),
                (192, True), (0, True), (257, False)]
    outputs = [torch.empty_like(references[key]) for key in sequence]
    mixed = torch.cuda.CUDAGraph()
    with torch.cuda.graph(mixed, stream=stream):
        for (rows, explicit), out in zip(sequence, outputs):
            launch(rows, out, explicit)
    for _ in range(3):
        for out in outputs:
            out.fill_(float("nan"))
        mixed.replay()
        for key, out in zip(sequence, outputs):
            assert torch.equal(out, references[key])

    # Capacity is common even when rows differ between senders.
    rows = 32 if rank == 0 else 16
    for threshold, phased in ((4095, False), (4096, True)):
        os.environ[THRESHOLD] = str(threshold)
        _, reference = run(rows, int(phased), False, phased)
        graph, y = run(rows, None, True, phased, explicit=False)
        graphs.append((graph, y, reference))
    del os.environ[THRESHOLD]
    os.environ[ENABLE] = "0"
    for graph, y, reference in graphs * 2:
        assert torch.equal(y, reference)
        y.fill_(float("nan"))
        graph.replay()
        assert torch.equal(y, reference)
    dist.barrier()
    buf.destroy()

    # A buffer constructed with global decode off can still be overridden.
    # Exercise the packet-dispatch capacity and the inclusive default cutoff.
    os.environ.pop(ENABLE)
    buf = allocate(256)
    _, reference = run(32, 1, False, True)
    for capture in (False, True):
        _, y = run(32, None, capture, True)
        assert torch.equal(y, reference)
    dist.barrier()
    buf.destroy()
    os.environ[ENABLE] = "0"
    buf = allocate(256)
    assert not buf.decode
    for capture in (False, True):
        _, unified = run(32, 0, capture, False)
        _, y = run(32, 0, capture, True, explicit=True)
        assert torch.equal(y, reference)
        _, again = run(32, 0, capture, False, explicit=False)
        assert torch.equal(unified, again)
    dist.barrier()
    buf.destroy()
    dist.destroy_process_group()
    print(f"[auto-phased] rank={rank} experts={8 * experts} interleave={interleave} PASS", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    os.environ.setdefault("MEGAMOE_W8A8_WEIGHT_INTERLEAVE", "0")
    os.environ.pop("DG_MEGA_CFG_LOG", None)
    os.environ["DG_MEGA_CFG_VERBOSE"] = "1"
    os.environ.pop("DG_MEGA_DECODE_BM", None)
    os.environ.pop("DG_MEGA_DECODE_VARIANT", None)
    os.environ.pop(ENABLE, None)
    os.environ.pop(THRESHOLD, None)
    mp.spawn(_worker, args=(int(os.getenv("DG_TEST_EXPERTS_PER_RANK", "52")),), nprocs=8, join=True)
