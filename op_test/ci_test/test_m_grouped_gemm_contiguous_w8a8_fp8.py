"""W8A8 grouped GEMM accuracy and performance tests."""
import argparse
import csv
from pathlib import Path

import torch
import pytest
from deepgemm import m_grouped_fp8_gemm_nt_contiguous, marlin_fp8_contiguous_weight

CASES = [
    # name     experts size_n size_k total_m
    ("contiguous_", 16, 2048, 3584, 128),
    ("contiguous_", 16, 2048, 3584, 512),
    ("contiguous_", 16, 2048, 3584, 1024),
    ("contiguous_", 16, 2048, 3584, 2048),
    ("contiguous_", 16, 2048, 3584, 4096),
    ("contiguous_", 16, 2048, 3584, 131072),
    ("contiguous_", 16, 2048, 3584, 262144),
    ("contiguous_", 16, 3072, 3584, 128),
    ("contiguous_", 16, 3072, 3584, 512),
    ("contiguous_", 16, 3072, 3584, 1024),
    ("contiguous_", 16, 3072, 3584, 2048),
    ("contiguous_", 16, 3072, 3584, 4096),
    ("contiguous_", 16, 3072, 3584, 131072),
    ("contiguous_", 16, 3072, 3584, 262144),
    ("contiguous_", 16, 4096, 6144, 128),
    ("contiguous_", 16, 4096, 6144, 512),
    ("contiguous_", 16, 4096, 6144, 1024),
    ("contiguous_", 16, 4096, 6144, 2048),
    ("contiguous_", 16, 4096, 6144, 4096),
    ("contiguous_", 16, 4096, 6144, 131072),
    ("contiguous_", 16, 4096, 6144, 262144),
    ("contiguous_", 16, 6144, 2048, 128),
    ("contiguous_", 16, 6144, 2048, 512),
    ("contiguous_", 16, 6144, 2048, 1024),
    ("contiguous_", 16, 6144, 2048, 2048),
    ("contiguous_", 16, 6144, 2048, 4096),
    ("contiguous_", 16, 6144, 2048, 131072),
    ("contiguous_", 16, 6144, 2048, 262144),


    
]

correctness_check = True


# W8A8 accuracy-only address-boundary regressions. Constant weights permit an
# analytic reference, avoiding a multi-GiB reference GEMM. Checks share buffers.
LARGE_BUFFER_CASES = [
    {
        "name": "a_4gib",
        "experts": 144, "capacity": 4864, "valid_rows": 4779,
        "size_n": 1536, "size_k": 6144,
        "sample_rows": (0, 1376, 1408, 1440, 2000, 4778),
        "checks": (
            ("below_4GiB", 0, 143),
            ("rebased_slice", 136, 144),
            ("above_4GiB", 0, 144),
        ),
    },
    {
        "name": "b_4gib",
        "experts": 512, "capacity": 256, "valid_rows": 86,
        "size_n": 1536, "size_k": 6144,
        "sample_rows": None,  # Check every valid row.
        "checks": (
            ("below_2GiB", 0, 227),
            ("rebased_slice_2GiB", 224, 240),
            ("rebased_slice_4GiB", 448, 464),
            ("above_2GiB", 0, 256),
            ("above_4GiB", 0, 512),
        ),
    },
]



MODES = (1000,)


def _bench(fn, repeat=9, iters=30):
    values = []
    for _ in range(20):
        fn()
    torch.cuda.synchronize()

    for _ in range(repeat):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        values.append(start.elapsed_time(end) * 1000.0 / iters)

    values.sort()
    return values[0], values[len(values) // 2]


def _bytes_per_case(experts: int, size_n: int, size_k: int, total_m: int) -> int:
    # a: fp8 = 1 byte, weight: fp8 = 1 byte, output: bf16 = 2 bytes
    return total_m * size_k + experts * size_n * size_k + total_m * size_n * 2


def _tflops(size_n: int, size_k: int, total_m: int, latency_us: float) -> float:
    flops = 2 * total_m * size_n * size_k
    return flops / (latency_us * 1e-6) / 1e12


def _align(x: int, y: int) -> int:
    return ((x + y - 1) // y) * y


def _reference_matmul(a, weight, a_scale, w_scale, m_indices, experts, out_dtype):
    size_m, size_n = a.shape[0], weight.shape[1]
    ref = torch.zeros((size_m, size_n), device=a.device, dtype=out_dtype)
    for expert in range(experts):
        rows = m_indices == expert
        if not bool(rows.any().item()):
            continue
        acc = a[rows].float() @ weight[expert].float().t()
        acc = acc * a_scale[rows].float().unsqueeze(1) * w_scale[expert].float().unsqueeze(0)
        ref[rows] = acc.to(out_dtype)
    return ref


def run_case(name, experts, size_n, size_k, total_m, seed, mode=1000, accuracy=True):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    out_dtype = torch.bfloat16

    base_m = total_m // experts
    remainder_m = total_m % experts
    actual_ms = [base_m + (1 if expert < remainder_m else 0) for expert in range(experts)]
    aligned_ms = [_align(actual_m, 256) for actual_m in actual_ms]
    size_m = sum(aligned_ms)

    a = torch.randint(-4, 5, (size_m, size_k), device="cuda").to(torch.float8_e4m3fn)
    a_scale = torch.rand((size_m,), device="cuda", dtype=torch.float32).mul_(0.02).add_(0.001)
    weight = torch.randint(-4, 5, (experts, size_n, size_k), device="cuda").to(torch.float8_e4m3fn)
    w_scale = torch.rand((experts, size_n), device="cuda", dtype=torch.float32).mul_(0.02).add_(0.001)

    m_indices = torch.empty((size_m,), device="cuda", dtype=torch.int32)
    start = 0
    for expert, (actual_m, aligned_m) in enumerate(zip(actual_ms, aligned_ms)):
        actual_end = start + actual_m
        end = start + aligned_m
        m_indices[start:actual_end] = expert
        m_indices[actual_end:end] = -1
        start = end

    output = torch.empty((size_m, size_n), device="cuda", dtype=out_dtype)

    ref = None
    if accuracy:
        ref = _reference_matmul(a, weight, a_scale, w_scale, m_indices, experts, out_dtype)

    packed_weight = marlin_fp8_contiguous_weight(weight)

    m_grouped_fp8_gemm_nt_contiguous(
        (a, a_scale),
        (packed_weight, w_scale),
        output,
        m_indices,
        config={"MODE": mode},
    )
    torch.cuda.synchronize()

    max_err = 0.0
    if accuracy:
        valid = (m_indices >= 0).unsqueeze(1).expand_as(output)
        ref_valid = ref.masked_select(valid)
        out_valid = output.masked_select(valid)
        max_err = (ref_valid.float() - out_valid.float()).abs().max().item()
        assert torch.allclose(out_valid, ref_valid, rtol=1e-2, atol=1e-2), (
            f"{name} MODE={mode} E={experts} N={size_n} K={size_k} "
            f"total_m={total_m}: max_err={max_err}"
        )

    if accuracy:
        print(f"PASS {name} MODE={mode} max_err={max_err:.6f}")
        return

    _, median_us = _bench(
        lambda: m_grouped_fp8_gemm_nt_contiguous(
            (a, a_scale),
            (packed_weight, w_scale),
            output,
            m_indices,
            config={"MODE": mode},
        )
    )
    bytes_moved = _bytes_per_case(experts, size_n, size_k, total_m)
    tflops = _tflops(size_n, size_k, total_m, median_us)
    bandwidth = bytes_moved / (median_us * 1e-6) / 1e9


    print("------------------------------------------------------")
    print("test cases: e: {} n: {} k: {} total_m: {}".format(experts, size_n, size_k, total_m))
    print("latency: {:.2f} us, {:.2f} TFlops".format(median_us, tflops))
    print("bandwidth: {:.2f} GB/s".format(bandwidth))
    print("------------------------------------------------------")
    return {
        "case": name,
        "mode": mode,
        "E": experts,
        "N": size_n,
        "K": size_k,
        "total_m": total_m,
        "aligned_m": size_m,
        "per_expert_m_avg": total_m / experts,
        "latency(us)": f"{median_us:.2f}",
        "TFlops": f"{tflops:.2f}",
    }


def main():
    parser = argparse.ArgumentParser(description="W8A8 grouped GEMM accuracy/performance test")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--acc", action="store_true", help="assert accuracy, including large-buffer regressions")
    group.add_argument("--per", action="store_true", help="benchmark and write a CSV alongside this script")
    args = parser.parse_args()
    rows = []
    for mode in MODES:
        for idx, case in enumerate(CASES):
            row = run_case(*case, seed=20260811 + idx, mode=mode, accuracy=args.acc)
            if args.per:
                rows.append(row)
    if args.acc:
        for mode in MODES:
            for case in LARGE_BUFFER_CASES:
                try:
                    test_large_buffers(case, mode)
                except pytest.skip.Exception as exc:
                    print(f"SKIP {case['name']} MODE={mode}: {exc}")
    if args.per:
        out_path = Path(__file__).resolve().with_suffix(".csv")
        with out_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"saved {out_path}")


@pytest.mark.parametrize("case", CASES, ids=lambda case: "_".join(map(str, case)))
@pytest.mark.parametrize("mode", MODES)
def test_m_grouped_gemm(case, mode):
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    run_case(*case, seed=20260811, mode=mode)


@pytest.mark.parametrize("case", LARGE_BUFFER_CASES, ids=lambda case: case["name"])
@pytest.mark.parametrize("mode", MODES)
def test_large_buffers(case, mode):
    """Large-address regression via the public contiguous API."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    dtype = torch.float8_e4m3fn
    name = case["name"]
    experts, capacity, valid_rows = case["experts"], case["capacity"], case["valid_rows"]
    n, k = case["size_n"], case["size_k"]
    required = experts * (capacity * k + n * k + capacity * n * 2)
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    if free < required + (2 << 30):
        pytest.skip(f"needs {required / (1 << 30) + 2:.1f} GiB free GPU memory")
    a = torch.ones((experts, capacity, k), device="cuda", dtype=dtype)
    packed_b = torch.empty((experts, k // 64, n // 32, 2, 4, 16, 16),
                           device="cuda", dtype=dtype)
    values = (torch.arange(experts, device="cuda") % 7 + 1).float()
    packed_b.view(experts, -1).copy_(values[:, None])
    sa = torch.ones((experts, capacity), device="cuda")
    sb = torch.ones((experts, n), device="cuda")
    ids = torch.arange(experts, device="cuda", dtype=torch.int32)[:, None].expand(experts, capacity).clone()
    ids[:, valid_rows:] = -1

    def check(start, stop, label):
        local_ids = torch.where(ids[start:stop] >= 0, ids[start:stop] - start, -1)
        output = torch.full((stop - start, capacity, n), float("nan"),
                            device="cuda", dtype=torch.bfloat16)
        m_grouped_fp8_gemm_nt_contiguous(
            (a[start:stop].flatten(0, 1), sa[start:stop].flatten()),
            (packed_b[start:stop], sb[start:stop]), output.flatten(0, 1),
            local_ids.flatten(), config={"MODE": mode})
        sample_rows = case["sample_rows"]
        actual = (output[:, list(sample_rows), :] if sample_rows is not None
                  else output[:, :valid_rows, :])
        expected = (values[start:stop] * k).bfloat16()[:, None, None]
        max_err = (actual.float() - expected.float()).abs().max().item()
        assert torch.all(actual == expected).item(), (
            f"{name}_{label} MODE={mode} E={stop-start} N={n} K={k} "
            f"capacity={capacity} valid_rows={valid_rows}: max_err={max_err}"
        )
        print(f"PASS {name}_{label} MODE={mode} max_err={max_err:.6f}")

    for label, start, stop in case["checks"]:
        check(start, stop, label)


if __name__ == "__main__":
    main()
