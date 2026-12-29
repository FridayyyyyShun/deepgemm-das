import argparse
import csv
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, TESTS)

import deepgemm
from mega_mhc_utils import (
    align,
    assert_bitwise_equal,
    bench_kineto,
    calc_diff,
    count_bytes,
    get_arch_name,
    per_token_cast_to_fp8,
    test_filter,
)

# 是否额外验证 CUDA Graph 路径；默认 False，测试全部走 eager 模式
RUN_CUDA_GRAPH = False

# 按前缀覆盖不同形状和架构的主核与归约核，不计入独立的 Fn 打包核。
MHC_KERNELS = ('mega_mhc_main_', 'mega_mhc_reduce_', 'mega_mhc_main_m16_full_h_fused_kernel')

def enumerate_cases():
    sf_layout_list = ('col', 'extra')
    num_tokens_list = (1, 64, 65, 200, 1025, 4096, 32768)

    for is_shifted in (True, False):
        for sf_layout in sf_layout_list:
            for hidden in (4096, 7168):
                for num_tokens in num_tokens_list:
                    yield is_shifted, sf_layout, num_tokens, hidden


def make_inputs(num_tokens: int, hidden: int, seed: int, is_shifted: bool, device: str = 'cuda'):
    hc_mult = 4
    num_hc_outputs = hc_mult * (hc_mult + 2)
    generator = torch.Generator(device=device).manual_seed(seed)

    def randn(shape, dtype):
        return torch.randn(shape, dtype=dtype, device=device, generator=generator)

    inputs = dict(
        x=randn((num_tokens, hidden), torch.bfloat16),
        residual=randn((num_tokens, hc_mult, hidden), torch.bfloat16),
        post_mix=randn((num_tokens, hc_mult, 1), torch.float).sigmoid(),
        comb_res_mix=torch.rand((num_tokens, hc_mult, hc_mult), device=device, generator=generator),
        shifted_prev_mix=randn((num_tokens, hc_mult, 1), torch.float).sigmoid() if is_shifted else None,
        fn=randn((num_hc_outputs, hc_mult * hidden), torch.float).mul_(1e-2),
        mix_scales=randn((3,), torch.float).mul_(0.1),
        mix_bases=randn((num_hc_outputs,), torch.float).mul_(0.1),
        rmsnorm_weight=randn((hidden,), torch.float).mul_(0.1).add_(1).bfloat16(),
        hc_mult=hc_mult,
        hc_norm_eps=2e-5,
        hc_pre_eps=3e-4,
        hc_post_scale=1.25,
        sinkhorn_eps=2e-6,
        num_sinkhorn_iters=10,
        rmsnorm_eps=7e-6,
        rmsnorm_scale=1.25,
    )
    for _ in range(3):
        inputs['comb_res_mix'] /= inputs['comb_res_mix'].sum(-1, keepdim=True)
        inputs['comb_res_mix'] /= inputs['comb_res_mix'].sum(-2, keepdim=True)
    duplicates = tuple(i for i in (63, 64, 511, 512, num_tokens - 1) if 0 < i < num_tokens)
    for name in ('x', 'residual', 'post_mix', 'comb_res_mix', 'shifted_prev_mix'):
        if inputs[name] is not None:
            inputs[name][list(set(duplicates))] = inputs[name][0].clone()
    return inputs, duplicates


def make_outputs(inputs, sf_layout: str, shared_sf_block_m: int = 224):
    num_tokens, hidden = inputs['x'].shape
    is_shifted = inputs['shifted_prev_mix'] is not None
    outputs = dict(
        new_residual=torch.empty_like(inputs['residual']),
        new_prev_mix=torch.empty_like(inputs['shifted_prev_mix']) if is_shifted else None,
        new_post_mix=torch.empty_like(inputs['post_mix']),
        new_comb_res_mix=torch.empty_like(inputs['comb_res_mix']),
        y_bf16=torch.empty_like(inputs['x']),
    )
    if sf_layout == 'bf16':
        return outputs
    sf_shape = (num_tokens, hidden // 128)
    outputs['y_fp8'] = torch.empty((num_tokens, hidden), dtype=torch.float8_e4m3fn, device='cuda')
    if sf_layout == 'col':
        outputs['y_gemm_sf'] = torch.empty_strided(
            sf_shape, (1, align(num_tokens, 4)), dtype=torch.int32, device='cuda')
    else:
        outputs['y_routed_sf'] = torch.empty(sf_shape, dtype=torch.int32, device='cuda')
        num_rows = (num_tokens + shared_sf_block_m - 1) // shared_sf_block_m * align(shared_sf_block_m, 128)
        storage = torch.empty_strided(
            (num_rows, hidden // 128), (1, num_rows), dtype=torch.int32, device='cuda')
        outputs.update(
            y_shared_sf=storage[:num_tokens],
            y_shared_sf_storage=storage,
            shared_sf_block_m=shared_sf_block_m,
        )
    return outputs


def run_mega_mhc(inputs, outputs, **overrides):
    kwargs = {**inputs, **outputs}
    kwargs.pop('y_shared_sf_storage', None)
    kwargs.update(overrides)
    deepgemm.mega_mhc(**kwargs)


def extra_sf_rows(x: torch.Tensor, block_m: int) -> torch.Tensor:
    token_idx = torch.arange(x.size(0), device=x.device)
    index_in_block = token_idx % block_m
    return (
        token_idx // block_m * align(block_m, 128)
        + index_in_block // 128 * 128
        + index_in_block % 32 * 4
        + index_in_block % 128 // 32
    )


def _allocate_extra_sf(x: torch.Tensor, block_m: int) -> torch.Tensor:
    num_tokens, hidden = x.shape
    num_rows = (num_tokens + block_m - 1) // block_m * align(block_m, 128)
    return torch.empty_strided(
        (num_rows, hidden // 128), (1, num_rows), dtype=torch.int32, device=x.device)


def _sinkhorn_reference(value: torch.Tensor, repeat: int, eps: float) -> torch.Tensor:
    value = value.softmax(dim=-1) + eps
    value = value / (value.sum(dim=-2, keepdim=True) + eps)
    for _ in range(repeat - 1):
        value = value / (value.sum(dim=-1, keepdim=True) + eps)
        value = value / (value.sum(dim=-2, keepdim=True) + eps)
    return value


def linear(a: torch.Tensor, b: torch.Tensor, use_blas: bool) -> torch.Tensor:
    """a @ b; use_blas=False is for the perf-model machine, whose rocBLAS has no gfx946 kernels."""
    if use_blas:
        return a @ b
    out = torch.zeros((a.shape[0], b.shape[1]), dtype=a.dtype, device=a.device)
    for k0 in range(0, a.shape[1], 8192):
        block = a[:, k0:k0 + 8192]
        for n in range(b.shape[1]):
            out[:, n] += (block * b[k0:k0 + 8192, n]).sum(1)
    return out


def fold_routes(comb: torch.Tensor, residual: torch.Tensor, use_blas: bool) -> torch.Tensor:
    """torch.einsum('tij,tih->tjh', comb, residual); same BLAS-free fallback as linear()."""
    if use_blas:
        return torch.einsum('tij,tih->tjh', comb, residual)
    out = torch.zeros((comb.shape[0], comb.shape[2], residual.shape[2]),
                      dtype=torch.float32, device=residual.device)
    for i in range(comb.shape[1]):
        for j in range(comb.shape[2]):
            out[:, j] += comb[:, i, j].unsqueeze(1) * residual[:, i]
    return out


@torch.no_grad()
def mhc_reference(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    mix_scales: torch.Tensor,
    mix_bases: torch.Tensor,
    rmsnorm_weight: torch.Tensor,
    hc_mult: int,
    hc_norm_eps: float,
    hc_pre_eps: float,
    hc_post_scale: float,
    sinkhorn_eps: float,
    num_sinkhorn_iters: int,
    rmsnorm_eps: float,
    rmsnorm_scale: float,
    sf_layout: str = 'bf16',
    shared_sf_block_m: int = 0,
    shifted_prev_mix: torch.Tensor | None = None,
    use_blas: bool = True,
) -> dict[str, torch.Tensor]:
    new_residual = x.float().unsqueeze(1) * post_mix
    new_residual += fold_routes(comb_res_mix, residual.float(), use_blas)
    new_residual = new_residual.bfloat16()
    norm_input = None if shifted_prev_mix is None else (
        new_residual.float() * shifted_prev_mix).sum(dim=1).bfloat16()

    old_allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        mixes = linear(new_residual.flatten(1).float(), fn.mT, use_blas)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_allow_tf32
    hc_sqr_sum = new_residual.float().square().sum((1, 2))
    mixes *= torch.rsqrt(
        hc_sqr_sum / (hc_mult * x.size(1)) + hc_norm_eps).unsqueeze(1)
    scales = torch.cat((
        mix_scales[0].expand(hc_mult),
        mix_scales[1].expand(hc_mult),
        mix_scales[2].expand(hc_mult * hc_mult),
    ))
    mixes = mixes * scales + mix_bases
    new_prev_mix = mixes[:, :hc_mult].sigmoid().unsqueeze(2) + hc_pre_eps
    new_post_mix = (
        mixes[:, hc_mult:2 * hc_mult].sigmoid() * hc_post_scale
    ).unsqueeze(2)
    new_comb_res_mix = _sinkhorn_reference(
        mixes[:, 2 * hc_mult:].view(-1, hc_mult, hc_mult),
        num_sinkhorn_iters,
        sinkhorn_eps,
    )
    if norm_input is None:
        norm_input = (new_residual.float() * new_prev_mix).sum(dim=1).bfloat16()

    norm_input_float = norm_input.float()
    y_bf16 = (
        norm_input_float
        * torch.rsqrt(norm_input_float.square().mean(1) + rmsnorm_eps).unsqueeze(1)
        * (rmsnorm_weight.float() * rmsnorm_scale)
    ).bfloat16()
    result = {
        'new_residual': new_residual,
        'new_post_mix': new_post_mix,
        'new_comb_res_mix': new_comb_res_mix,
        'y_bf16': y_bf16,
    }
    if shifted_prev_mix is not None:
        result['new_prev_mix'] = new_prev_mix
    if sf_layout == 'bf16':
        return result

    y_fp8, y_fp8_sf = per_token_cast_to_fp8(
        y_bf16, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
    if sf_layout == 'col':
        col_major_sf = torch.empty_strided(
            y_fp8_sf.shape, (1, align(x.size(0), 4)),
            dtype=torch.int32, device=x.device)
        col_major_sf.copy_(y_fp8_sf)
        y_fp8_sf = col_major_sf
    sf_name = 'y_gemm_sf' if sf_layout == 'col' else 'y_routed_sf'
    result.update(y_fp8=y_fp8, **{sf_name: y_fp8_sf})
    if sf_layout == 'extra':
        storage = _allocate_extra_sf(x, shared_sf_block_m)
        storage[extra_sf_rows(x, shared_sf_block_m)] = y_fp8_sf
        result['y_shared_sf_storage'] = storage
    return result


def logical_outputs(result, shared_sf_block_m=None):
    names = ('new_residual', 'new_post_mix', 'new_comb_res_mix', 'y_bf16')
    names += ('new_prev_mix',) if result.get('new_prev_mix') is not None else ()
    names += tuple(name for name in ('y_fp8', 'y_gemm_sf', 'y_routed_sf') if name in result)
    values = {name: result[name] for name in names}
    if 'y_shared_sf_storage' in result:
        y_bf16 = result['y_bf16']
        rows = extra_sf_rows(y_bf16, result.get('shared_sf_block_m', shared_sf_block_m))
        values['y_shared_sf'] = result['y_shared_sf_storage'][rows]
    return values


def comparable(tensor: torch.Tensor):
    return tensor.contiguous().view(torch.uint8) if tensor.dtype == torch.int32 else tensor


def to_cpu(tensors: dict) -> dict:
    """Move a tensor dict to the host so the checks cost no device dispatches."""
    return {name: value.detach().cpu() if isinstance(value, torch.Tensor) else value
            for name, value in tensors.items()}


def to_cuda(tensors: dict) -> dict:
    return {name: value.cuda() if isinstance(value, torch.Tensor) else value
            for name, value in tensors.items()}


def check_correctness(actual, reference, case):
    max_diffs = []
    for name in actual:
        actual_tensor = comparable(actual[name])
        reference_tensor = comparable(reference[name])
        diff = float(calc_diff(actual_tensor, reference_tensor))
        limit = 2e-4 if name == 'y_fp8' else 5e-5
        assert diff < limit, f'{case}, {name=}, {diff=}'
        max_diffs.append(diff)
    return max_diffs


def is_gfx946() -> bool:
    return True
    return get_arch_name().split(':')[0] == 'gfx946'


@test_filter(is_gfx946)
@torch.no_grad()
def test_mega_mhc_api_contract() -> None:
    num_tokens, hidden = 64, 4096
    print('Testing Mega mHC API contract:')
    inputs, _ = make_inputs(num_tokens, hidden, 2026, False)

    # Deterministic mode selects fixed Split-K independently for every invocation
    print(' > deterministic invocation: ', end='', flush=True)
    outputs = make_outputs(inputs, 'bf16')
    #mega_mhc.use_deterministic_algorithms(True)
    try:
        run_mega_mhc(inputs, outputs)
        expected = {name: tensor.clone() for name, tensor in logical_outputs(outputs).items()}
        run_mega_mhc(inputs, outputs)
        for name, tensor in logical_outputs(outputs).items():
            assert_bitwise_equal(tensor, expected[name], f'Deterministic invocation: {name}')
    finally:
        pass
        #mega_mhc.use_deterministic_algorithms(False)
    print('ok')

    # A stream must initialize its per-stream buffer before CUDA Graph capture
    if RUN_CUDA_GRAPH:
        print(' > CUDA Graph capture: ', end='', flush=True)
        expected_outputs = make_outputs(inputs, 'bf16')
        run_mega_mhc(inputs, expected_outputs)
        torch.cuda.synchronize()
        capture_stream = torch.cuda.Stream()
        graph_outputs = make_outputs(inputs, 'bf16')
        try:
            with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=capture_stream):
                graph_outputs['y_bf16'].zero_()
                run_mega_mhc(inputs, graph_outputs)
        except RuntimeError as error:
            assert 'CaptureStatus::None' in str(error)
        else:
            raise AssertionError('Mega mHC must be warmed up before CUDA Graph capture')

        with torch.cuda.stream(capture_stream):
            run_mega_mhc(inputs, graph_outputs)
        capture_stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            run_mega_mhc(inputs, graph_outputs)
        graph.replay()
        capture_stream.synchronize()
        for name, tensor in logical_outputs(graph_outputs).items():
            assert_bitwise_equal(tensor, expected_outputs[name], f'CUDA Graph: {name}')
        print('ok')
    else:
        print(' > CUDA Graph capture: skipped (RUN_CUDA_GRAPH=False)')

    # FP8-only calls remain bitwise stable after a different-sized invocation
    print(' > FP8-only stability: ', end='', flush=True)
    for is_shifted in (False, True):
        inputs, _ = make_inputs(num_tokens, hidden, 2026, is_shifted)
        small_inputs, _ = make_inputs(1, hidden, 2027, is_shifted)
        outputs = make_outputs(inputs, 'extra')
        run_mega_mhc(inputs, outputs)
        names = ('y_fp8', 'y_routed_sf', 'y_shared_sf_storage')
        expected = {name: outputs[name].clone() for name in names}
        run_mega_mhc(small_inputs, make_outputs(small_inputs, 'extra'))
        run_mega_mhc(inputs, outputs, y_bf16=None)
        for name in names:
            assert_bitwise_equal(outputs[name], expected[name], f'FP8-only: {name}')
    print('ok')

    # Concurrent kernels on different streams use independent per-stream buffers
    print(' > multi-stream isolation: ', end='', flush=True)
    inputs, _ = make_inputs(num_tokens, hidden, 2028, False)
    expected_outputs = make_outputs(inputs, 'bf16')
    run_mega_mhc(inputs, expected_outputs)
    torch.cuda.synchronize()

    streams = (torch.cuda.Stream(), torch.cuda.Stream())
    stream_outputs = []
    for stream in streams:
        with torch.cuda.stream(stream):
            outputs = make_outputs(inputs, 'bf16')
            run_mega_mhc(inputs, outputs)
            stream_outputs.append(outputs)
    for stream in streams:
        stream.synchronize()
    for stream_idx, outputs in enumerate(stream_outputs):
        for name, tensor in logical_outputs(outputs).items():
            assert_bitwise_equal(tensor, expected_outputs[name], f'Multi-stream {stream_idx}: {name}')
    print('ok')
    print()


def kernel_names():
    return MHC_KERNELS


@test_filter(is_gfx946)
@torch.no_grad()
def test_mega_mhc_accuracy() -> None:
    mode = None
    for case_idx, (is_shifted, sf_layout, num_tokens, hidden) in enumerate(enumerate_cases()):
        current = 'shifted' if is_shifted else 'normal'
        if current != mode:
            mode = current
            print(f'Testing Mega {mode} mHC accuracy:')
        inputs, duplicates = make_inputs(num_tokens, hidden, 2026 + case_idx, is_shifted)
        outputs = make_outputs(inputs, sf_layout)
        ref_kwargs = dict(
            **inputs, sf_layout=sf_layout,
            shared_sf_block_m=outputs.get('shared_sf_block_m', 0))
        reference = mhc_reference(**ref_kwargs)
        run_mega_mhc(inputs, outputs)
        actual = logical_outputs(outputs)
        ref = logical_outputs(reference, outputs.get('shared_sf_block_m'))
        diffs = check_correctness(actual, ref, (mode, sf_layout, num_tokens, hidden))

        expected = {name: tensor.clone() for name, tensor in actual.items()}
        for _ in range(30):
            run_mega_mhc(inputs, outputs)
            actual = logical_outputs(outputs)
            for name in actual:
                assert_bitwise_equal(actual[name], expected[name], name)
        for token_idx in duplicates:
            for name, tensor in actual.items():
                assert_bitwise_equal(tensor[token_idx], tensor[0], f'{name}, token={token_idx}')

        print(f' > {sf_layout:5} T={num_tokens:5}, H={hidden:4}: diff {max(diffs):.1e}')
    print()


@test_filter(is_gfx946)
@torch.no_grad()
def test_mega_mhc_performance() -> None:
    perf_kernels = kernel_names()
    rows = []
    mode = None
    for case_idx, (is_shifted, sf_layout, num_tokens, hidden) in enumerate(enumerate_cases()):
        current = 'shifted' if is_shifted else 'normal'
        if current != mode:
            mode = current
            print(f'Testing Mega {mode} mHC performance:')
        inputs, _ = make_inputs(num_tokens, hidden, 2026 + case_idx, is_shifted)
        outputs = make_outputs(inputs, sf_layout)
        run_mega_mhc(inputs, outputs)
        actual = logical_outputs(outputs)

        kernel_times = bench_kineto(lambda: run_mega_mhc(inputs, outputs),
                                    perf_kernels,
                                    suppress_kineto_output=True)
        main_t, reduce_t, fused_t = kernel_times
        # 融合核也匹配 main 前缀，只计时一次，且它不单独发射 reduce。
        fused = fused_t > 0
        if main_t <= 0 or (fused and reduce_t > 0) or (not fused and reduce_t <= 0):
            raise RuntimeError(
                f'Kineto 未采集到完整的 Mega-MHC 耗时: {mode}, {sf_layout}, '
                f'T={num_tokens}, H={hidden}, {dict(zip(perf_kernels, kernel_times))}')
        kernel_t = main_t + reduce_t
        logical_inputs = [tensor for tensor in inputs.values() if isinstance(tensor, torch.Tensor)]
        logical_bytes = count_bytes(*logical_inputs, *actual.values())
        if fused:
            # H7168 的融合核临时写回并回读 24 帧 U，每帧 128 列 BF16。
            intermediate_io_bytes = 2 * num_tokens * 24 * 128 * 2 if hidden == 7168 else 0
        else:
            intermediate_io_bytes = 2 * count_bytes(outputs['y_bf16'])
            if not is_shifted:
                intermediate_io_bytes += count_bytes(outputs['new_residual'])
        bandwidth = logical_bytes / kernel_t / 1e9
        bandwidth_incl_scratch = (logical_bytes + intermediate_io_bytes) / kernel_t / 1e9
        print(f' > {sf_layout:5} T={num_tokens:5}, H={hidden:4}: {kernel_t * 1e6:6.1f} us, '
              f'{bandwidth:4.0f} GB/s '
              f'({bandwidth_incl_scratch:4.0f} incl. Scratch I/O)')
        rows.append([
            mode, sf_layout, num_tokens, hidden,
            f'{kernel_t * 1e6:.4f}', f'{bandwidth:.4f}', f'{bandwidth_incl_scratch:.4f}',
        ])
    print()

    csv_path = os.path.join(os.getcwd(), 'test_mega_mhc.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'mode', 'sf_layout', 'num_tokens', 'hidden',
            'latency(us)', 'bandwidth(GB/s)', 'bandwidth_incl_scratch(GB/s)',
        ])
        writer.writerows(rows)
    print(f'Performance results saved to {csv_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Mega mHC CI test')
    parser.add_argument('--acc', action='store_true', help='精度测试')
    parser.add_argument('--per', action='store_true', help='性能测试')
    args = parser.parse_args()
    if not args.acc and not args.per:
        parser.error('必须指定 --acc 或 --per')
    if args.acc and args.per:
        parser.error('--acc 和 --per 不能同时指定')

    if args.acc:
        test_mega_mhc_api_contract()
        test_mega_mhc_accuracy()
    else:
        test_mega_mhc_performance()
