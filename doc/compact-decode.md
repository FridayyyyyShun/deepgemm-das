# Opt-in compact W4A8 decode on 72-CU HCU

This switch only affects the phased W4A8 decode entry point. Set these before
graph capture, consistently on every worker. Unset both switches to roll back
and recapture graphs.

```sh
export MEGAMOE_W4A8_DECODE_OPT_ENABLE=1
export DG_MEGA_DECODE_OPT72=1
export DG_MEGA_DECODE_DRAFT_OPT72=1
unset DG_MEGA_DECODE_BM DG_MEGA_DECODE_DRAFT_BM
```

| Switch | Ranks | Slots per rank | K | Rows per rank |
| --- | ---: | ---: | ---: | ---: |
| DG_MEGA_DECODE_OPT72 | 8 | 56 | 6 | 192 |
| DG_MEGA_DECODE_OPT72 | 32 | 15 | 6 | 192 |
| DG_MEGA_DECODE_DRAFT_OPT72 | 8 | 24 | 3 | 160 |

H=5120 and intermediate=2304. The compact path groups four input rows
per wave and keeps only rows with a hit on this destination. It preserves
the source token and Top-K slot. The GEMMs prefetch two K segments and
specialize the last tile for 16/32/48 active rows. No extra workspace or
new collective is required. Automatic tile size is 48. An explicit BM
of 32 or 48 takes precedence, BM16 uses the regular path. Peer-store
and descriptors exceeding the 24-bit limit use the regular path.
DG_MEGA_DECODE_EP32_OPT is a separate explicit override for EP32 Top-6
BM48 on supported CU counts. Leave it unset for a baseline.

The algorithm consumes the peer pointers supplied by the existing
symmetric buffer. A single fabric domain can span multiple launcher nodes.
Configure the real transport on all workers. Do not infer link bandwidth
from the launcher node count. Validate on the target fabric, including
barriers and tail latency, before enabling in production.

## Regression test

Run against the installed wheel from outside the source directory. The
test uses random packed weights and checks finite, bitwise-identical BF16
outputs against the original phased kernel in the same build with the
compact switch off. It covers masked IDs, empty and uneven ranks, skew,
and graph replay with changing routes. It does not measure model accuracy.

```sh
torchrun --standalone --nproc-per-node=8 /path/to/op_test/check_w4a8_compact_decode.py
torchrun --standalone --nproc-per-node=8 /path/to/op_test/check_w4a8_compact_decode.py --draft
```

For EP32 use one 32-rank process group with the appropriate torchrun
rendezvous and DG_MEGA_PEER_MEMORY=fabric on a fabric-capable machine.
