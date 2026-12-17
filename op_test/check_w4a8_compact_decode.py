"""Bitwise A/B test of the W4A8 decode launch paths on 72-CU HCU workers.

Run in a dedicated process group. See doc/compact-decode.md for examples.
"""

import argparse
import os

import torch
import torch.distributed as dist

import deepgemm.mega as dg


@torch.no_grad()
def check(draft, iterations):
    rank = dist.get_rank()
    ep = dist.get_world_size()
    assert ep in (8, 32) and (not draft or ep == 8)
    assert (
        torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
        == 72
    )
    topk, tokens, width = (3, 160, 24) if draft else (6, 192, 56 if ep == 8 else 15)
    h, inter, capacity = 5120, 2304, 512
    torch.manual_seed(463 + rank)
    os.environ.update(
        MEGAMOE_W4A8_DECODE_OPT_ENABLE="1",
        DG_W4A8_MLS="0",
        W4A8_HANG_FIX="0",
        DG_MEGA_DECODE_EP32_OPT="0",
        DG_MEGA_DECODE_PEER_STORE="0",
    )
    for name in ("DG_MEGA_DECODE_BM", "DG_MEGA_DECODE_DRAFT_BM"):
        os.environ.pop(name, None)
    buf = dg.get_symm_buffer_for_mega_moe(
        dist.group.WORLD, width * ep, capacity, topk, h, inter, mode="w4a8"
    )
    assert buf.decode

    def packed(n, k):
        return (
            torch.randint(
                -128, 128, (width, n, k // 2), device="cuda", dtype=torch.int8
            ),
            (torch.rand(width, n, device="cuda") + 0.5) * 0.003,
        )

    w1 = packed(2 * inter, h)
    w2 = packed(h, inter)
    x = torch.randn(tokens, h, device="cuda", dtype=torch.bfloat16)
    y = torch.empty_like(x)
    weights = torch.randn(tokens, topk, device="cuda").softmax(-1)

    def launch(enabled):
        os.environ[
            "DG_MEGA_DECODE_DRAFT_OPT72" if draft else "DG_MEGA_DECODE_OPT72"
        ] = str(int(enabled))
        dg.fp8_mega_moe(
            y, w1, w2, buf, mode="w4a8", activation_clamp=10.0, fast_math=True
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph = None
        for pattern in (
            "random",
            "one_rank",
            "hot",
            "mask",
            "padding",
            "empty_rank",
            "empty",
            "random_again",
        ):
            n = tokens
            ids = (
                torch.rand(tokens, width * ep, device="cuda")
                .topk(topk)
                .indices.contiguous()
            )
            if pattern == "one_rank":
                ids.copy_(torch.arange(topk, device="cuda"))
            elif pattern == "hot":
                ids[:, 0] = 0
                ids[:, 1:] = (
                    1
                    + torch.rand(tokens, width * ep - 1, device="cuda")
                    .topk(topk - 1)
                    .indices
                )
            elif pattern == "mask":
                ids[::3, ::2] = -1
            elif pattern == "padding":
                n -= rank + 1
            elif pattern == "empty_rank" and rank % 3 == 0:
                n = 0
            elif pattern == "empty":
                n = 0
            length = torch.tensor([n], device="cuda", dtype=torch.int32)
            dg.mega_moe_preprocess(
                x,
                ids,
                weights,
                buf,
                tokens,
                mode="w4a8",
                num_token_non_padded=length,
                routed_scaling_factor=1.5,
            )
            stream.synchronize()
            dist.barrier()
            y.fill_(float("nan"))
            launch(False)
            ref = y.clone()
            y.fill_(float("nan"))
            launch(True)
            bad = (~torch.isfinite(ref)).sum()
            bad += (y.view(torch.int16) != ref.view(torch.int16)).sum()
            if graph is None:
                stream.synchronize()
                dist.barrier()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    launch(True)
            for _ in range(iterations):
                y.fill_(float("nan"))
                graph.replay()
                bad += (y.view(torch.int16) != ref.view(torch.int16)).sum()
            dist.all_reduce(bad)
            assert bad.item() == 0, (pattern, bad.item())
            if not rank:
                print(
                    f"PASS {pattern} EP{ep} K{topk} incl. {iterations} graph replays",
                    flush=True,
                )
    torch.cuda.synchronize()
    dist.barrier()
    buf.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", action="store_true")
    parser.add_argument("--iterations", type=int, default=16)
    args = parser.parse_args()
    assert args.iterations > 0
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        check(args.draft, args.iterations)
    finally:
        dist.destroy_process_group()
