#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

# Launch once per 16-GPU node using the same reachable node-0 address and run ID.
# MASTER_ADDR=node0 DG_MEGA_NODE_RANK=0 bash op_test/run_w4a8_mls_ep32.sh run01
# MASTER_ADDR=node0 DG_MEGA_NODE_RANK=1 bash op_test/run_w4a8_mls_ep32.sh run01
set -euo pipefail
cd "$(dirname "$0")/.."
: "${MASTER_ADDR:?Set MASTER_ADDR to the address of node 0}"
case "${DG_MEGA_NODE_RANK:-}" in
    0|1) ;;
    *) echo "Set DG_MEGA_NODE_RANK to 0 or 1" >&2; exit 2 ;;
esac
run_id=${1:?Pass a common run ID to both nodes}
[[ "$run_id" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
out="${LOG_DIR:-$PWD/../ep32-results}/$run_id"
mkdir -p "$out"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DG_MEGA_NNODES=2 DG_MEGA_PEER_MEMORY=rpc
# Leave dispatch and combine selection to the caller or the native auto defaults.
export DG_W4A8_MLS="${DG_W4A8_MLS:-1}"
export W4A8_SYMM_CAPACITY=256 DG_DEEPEP_LL_CAP=128 DG_TEST_PRINT_EXPERT_LOAD=1
export DEEP_EP_NORMAL_MNVL=1 ROCSHMEM_IPC_MNVL=1 ROCSHMEM_IPC_MNVL_NPES=32
export DEEPEP_ENABLE_LL_LAYERED_OPT=0 ROCSHMEM_HEAP_SIZE=7000000000 ROCSHMEM_GDR_DISABLE_XDP=1
export CHECK_RST=1 W4A8_FAIL_FAST=1 BENCH_WARMUP=5 BENCH_ITERS=20 BENCH_ITER_BARRIER=1
export BENCH_REF_CUDAGRAPH_LL=1 BENCH_FUSED_CUDAGRAPH=1
python_bin="${PYTHON:-python3}"
run_cases() {
    local name=$1 shape=$2 active=$3 tokens=$4 port=$5
    export DG_TEST_SHAPE="$shape" W4A8_ACTIVE_RANKS="$active" W4A8_PORT_BASE="$port"
    export W4A8_CSV_DIR="$out/$name"
    mkdir -p "$W4A8_CSV_DIR"
    local log="$W4A8_CSV_DIR/node$DG_MEGA_NODE_RANK.log"
    echo "$(date -Is) node=$DG_MEGA_NODE_RANK $name shape=$shape tokens=$tokens log=$log"
    if timeout -k 30s 1200s "$python_bin" -u op_test/test_mega_moe_w4a8_ep.py 32 specific "$tokens" >"$log" 2>&1; then
        grep -E '\[RESULT|cases .*OK' "$log"
    else
        local rc=$?
        echo "$name failed on node $DG_MEGA_NODE_RANK (exit $rc)" >&2
        tail -35 "$log" >&2
        return "$rc"
    fi
}
run_cases draft 5120,2304,3,160 32 5,10,20,40,80 29532
run_cases verify 5120,2304,6,416 32 6,12,24,48,96 29542
run_cases draft_bs16 5120,2304,3,160 16 5 29552
run_cases verify_bs16 5120,2304,6,416 16 6 29553
