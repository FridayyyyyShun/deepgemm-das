# deepgemm API 接口文档

## Grouped_GEMM算子接口

### 通用接口（gfx936/gfx938/gfx92a）

#### `m_grouped_i8_gemm_nt_contiguous`

来源：`test_deepgemm_contiguous_w8a8_int8_shuffle_unique.py`、`test_deepgemm_contiguous_w8a8_int8_non_shuffle_unique.py`

contiguous grouped W8A8/INT8 GEMM 统一入口。

```python
def m_grouped_i8_gemm_nt_contiguous(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    output: torch.Tensor,
    m_indices: torch.Tensor,
    config: Optional[Dict[str, Any]] = None,
    *,
    shuffle_unique: int = 1,
) :
```

参数：

- `a`：`(q_a, a_scale)`，`q_a` 为 `[M, K]` int8，`a_scale` 为 `[M]` 或 `[M, 1]`。
- `b`：`(packed_weight, b_scale)`，`packed_weight` 必须使用  `marlin_i8_contiguous_weight`/`pack_i8_contiguous_weight`生成，`b_scale` 为 `[E, N]` 或 `[E, N, 1]`。
- `output`：输出 tensor，shape `[M, N]`，通常为 bf16/fp16。
- `m_indices`：shape `[M]`，dtype int32。`m_indices[i]` 表示第 `i` 行属于哪个 expert，padding 行填 `-1`。
- `shuffle_unique`：权重重排格式选择，默认 `1`。`1` 表示Prefill-Decode统一权重重排格式，`0` 表示Prefill-Decode非统一权重重排格式。

调用顺序：先重排权重，再调用 GEMM。`pack_i8_contiguous_weight` 和 GEMM 的 `shuffle_unique` 必须保持一致。

```python
packed_b = pack_i8_contiguous_weight(
    b_int8,
    shuffle_unique=shuffle_unique,
)
b = [packed_b, b_scale]

m_grouped_i8_gemm_nt_contiguous(
    a,
    b,
    output,
    m_indices,
    shuffle_unique=shuffle_unique,
)
```

计算语义：

```text
output[i] = q_a[i] @ weight[e].T * a_scale[i] * b_scale[e]
e = m_indices[i], m_indices[i] >= 0
```

`m_indices[i] == -1` 的 padding 行不保证输出有效。

#### `marlin_i8_contiguous_weight`

来源：`deepgemm/group_gemm_weight_pack.py`

contiguous INT8/W8A8 权重重排入口。

```python
def marlin_i8_contiguous_weight(
    weight: torch.Tensor,
    *,
    shuffle_unique: int = 1,
    arch: Optional[str] = None,
) -> torch.Tensor:
```

参数：

- `weight`：原始权重，shape `[E, N, K]`，dtype int8。
- `shuffle_unique`：权重重排格式选择，需与 `m_grouped_i8_gemm_nt_contiguous` 的同名参数保持一致。`1` 表示统一权重重排格式，`0` 表示非统一权重重排格式。
- `arch`：默认 `None`，内部使用当前 GPU 架构；一般不需要显式传入。

#### `m_grouped_i8_gemm_nt_masked`

来源：`test_deepgemm_masked_w8a8_int8_shuffle_unique.py`、`test_deepgemm_masked_w8a8_int8_non_shuffle_unique.py`

masked grouped W8A8/INT8 GEMM 统一入口。

```python
def m_grouped_i8_gemm_nt_masked(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m_per_group: int,
    config: Optional[Dict[str, Any]] = None,
    *,
    shuffle_unique: int = 1,
    block_wise: bool = False,
    cu: Optional[int] = None,
) :
```

参数：

- `a`：`(q_a, a_scale)`，`q_a` 为 `[E, M_pad, K]` int8，`a_scale` 为 `[E, M_pad]` 或 `[E, M_pad, 1]`。
- `b`：`(packed_weight, b_scale)`，`packed_weight` 必须使用  `marlin_i8_masked_weight`/`pack_i8_masked_weight` 生成，`b_scale` 为 `[E, N]` 或 `[E, N, 1]`。
- `d`：输出 tensor，shape `[E, M_pad, N]`，通常为 bf16/fp16。
- `masked_m`：shape `[E]`，dtype int32，表示每个 expert 的有效行数。
- `expected_m_per_group`：kernel launch 使用的每个 expert token 上限，通常由框架侧按固定 bucket/capacity 传入，可大于实际 `masked_m`；避免在 GEMM 调用热路径里通过 `masked_m.max().item()` 临时计算。
- `shuffle_unique`：权重重排格式选择，默认 `1`。`1` 表示统一权重重排格式，`0` 表示非统一权重重排格式。

调用顺序：先重排权重，再调用 GEMM。`pack_i8_masked_weight` 和 GEMM 的 `shuffle_unique` 必须保持一致。

```python
packed_weight = pack_i8_masked_weight(
    weight,
    shuffle_unique=shuffle_unique,
)
b = [packed_weight, b_scale]

m_grouped_i8_gemm_nt_masked(
    a,
    b,
    d,
    masked_m,
    expected_m_per_group,
    shuffle_unique=shuffle_unique,
)
```

计算语义：

```text
d[e, :masked_m[e], :] = q_a[e, :masked_m[e], :] @ weight[e].T * a_scale * b_scale
```

`d[e, masked_m[e]:, :]` 不保证输出有效。

#### `marlin_i8_masked_weight`

来源：`deepgemm/group_gemm_weight_pack.py`

masked INT8/W8A8 权重重排入口。

```python
def marlin_i8_masked_weight(
    weight: torch.Tensor,
    *,
    shuffle_unique: int = 1,
    arch: Optional[str] = None,
) -> torch.Tensor:
```

参数：

- `weight`：原始权重，shape `[E, N, K]`，dtype int8。
- `shuffle_unique`：权重重排格式选择，需与 `m_grouped_i8_gemm_nt_masked` 的同名参数保持一致。`1` 表示统一权重重排格式，`0` 表示非统一权重重排格式。
- `arch`：默认 `None`，内部使用当前 GPU 架构；一般不需要显式传入。

#### `m_grouped_w4a8_gemm_nt_contiguous_hipc`

来源：`deepgemm/m_group_gemm_nt_contiguous.py`、`op_test/test_deepgemm_contiguous_w4a8_hipc.py`

contiguous grouped W4A8 GEMM 入口。

```python
def m_grouped_w4a8_gemm_nt_contiguous_hipc(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    output: torch.Tensor,
    m_indices: torch.Tensor,
    config: Optional[Dict[str, Any]] = None,
):
```

参数：

- `a`：`(q_a, a_scale)`，`q_a` 为 `[M, K]` int8，`a_scale` 为 `[M]` 或 `[M, 1]`。
- `b`：`(packed_weight, b_scale)`，`packed_weight` 必须使用 `pack_w4a8_moe_hipc_weight`/`pack_w4a8_contiguous_weight`生成，`b_scale` 为 `[E, N]` 或 `[E, N, 1]`。
- `output`：输出 tensor，shape `[M, N]`，仅支持 BF16。
- `m_indices`：shape `[M]`，dtype int32。`m_indices[i]` 表示第 `i` 行属于哪个 expert，padding 行填 `-1`。

默认 `MODE=1006`，兼容值 `MODE=1002` 在同一架构上调用相同的 WASP 内核。每个 expert 的行数须独立补齐到 128 的倍数，有效行在前，补齐行的 `m_indices=-1`。gfx92a 要求 N、K 分别为 256、128 的倍数，gfx936 和 gfx938 要求 N、K 分别为 512、64 的倍数。

#### `m_grouped_w4a8_gemm_nt_masked_hipc`

来源：`test_deepgemm_masked_w4a8_hipc.py`

masked grouped W4A8 GEMM 入口。

```python
def m_grouped_w4a8_gemm_nt_masked_hipc(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m_per_group: int,
    config: Optional[Dict[str, Any]] = None,
    *,
    enable_overlap: bool = False,
    signal: Optional[torch.Tensor] = None,
) -> (int, int):
    """
	masked grouped W4A8 GEMM。
    """
```

参数：

- `a`：`(q_a, a_scale)`，`q_a` 为 `[E, M_pad, K]` int8，`a_scale` 为 `[E, M_pad]` 或 `[E, M_pad, 1]`。
- `b`：`(packed_weight, b_scale)`，`packed_weight` 必须使用 `pack_w4a8_moe_hipc_weight` /`pack_w4a8_masked_weight`生成，`b_scale` 为 `[E, N]` 或 `[E, N, 1]`。
- `d`：输出 tensor，shape `[E, M_pad, N]`，为 bf16/fp16。
- `masked_m`：shape `[E]`，dtype int32，表示每个 expert 的有效行数。
- `expected_m_per_group`：kernel launch 使用的每个 expert token 上限，通常由框架侧按固定 bucket/capacity 传入，可大于实际 `masked_m`；避免在 GEMM 调用热路径里通过 `masked_m.max().item()` 临时计算。
- `enable_overlap`/`signal`：overlap--SBO(Single-Batch Overlap) 特性，详见[overlap特性](#overlap特性)
- 返回值：`(batch_m, threshold)`配合实现overlap特性，不启用overlap特性可不接收。

#### `pack_w4a8_moe_hipc_weight`

来源：`deepgemm/group_gemm_weight_pack.py`

contiguous W4A8 权重重排入口。

```python
def pack_w4a8_moe_hipc_weight(
    weight: torch.Tensor,
) -> torch.Tensor:
```

参数：

- `weight`：原始`K`方向连续 int4 打包权重权重，shape `[E, N, K/2]`，dtype int8。

该函数在当前实现中会原地重写输入存储，并返回保持 `[E,N,K/2]` shape 的 HIPC 权重。若还要使用原始权重，请传入 `weight.clone()`。该行为同样适用于别名 `pack_w4a8_contiguous_weight` 和 `pack_w4a8_masked_weight`。

```python
from deepgemm import (
    m_grouped_w4a8_gemm_nt_contiguous_hipc,
    pack_w4a8_moe_hipc_weight,
)

weight_hipc = pack_w4a8_moe_hipc_weight(weight_raw.clone())
m_grouped_w4a8_gemm_nt_contiguous_hipc(
    (a_q, a_scale), (weight_hipc, b_scale), out, m_indices,
)
```

示例中的 tensor、scale 和 padding 需按所选路径准备；完整构造见 `op_test/test_deepgemm_contiguous_w4a8_hipc.py`。ASM/marlin2 与 HIPC 权重不能直接混用。

#### `m_grouped_bf16_gemm_nt_contiguous`

来源：`deepgemm/m_group_gemm_nt_contiguous.py`

```python
def m_grouped_bf16_gemm_nt_contiguous(
    a: torch.Tensor,                       # bf16 激活 [M, K]
    b: torch.Tensor,                       # bf16 权重 [E, N, K]
    output: torch.Tensor,                  # bf16 输出 [M, N]
    m_indices: torch.Tensor,               # [M] int32，行到 expert 的映射，padding 行为 -1
    config: Optional[Dict[str, Any]] = {"MODE": 1000},
) :
    """
    contiguous grouped BF16 GEMM。
    语义：对 m_indices[i] >= 0 的行，计算 output[i] = a[i] @ b[e].T。
    """
```

#### `m_grouped_bf16_gemm_nt_masked`

来源：`test_deepgemm_masked_w16a16_bf16.py`

```python
def m_grouped_bf16_gemm_nt_masked(
    a: torch.Tensor,                       # bf16 激活 [E, M_pad, K]
    b: torch.Tensor,                       # bf16 权重 [E, N, K]
    d: torch.Tensor,                       # bf16 输出 [E, M_pad, N]
    masked_m: torch.Tensor,                # [E] int32
    expected_m_per_group: int,
    config: Optional[Dict[str, Any]] = {"MODE": 1000},
) :
    """
    masked grouped BF16 GEMM。
    语义：d[e, :masked_m[e], :] = a[e, :masked_m[e], :] @ b[e].T。
    """
```

### gfx938/gfx92a

#### `m_grouped_fp8_gemm_nt_contiguous`

来源：`test_deepgemm_contiguous_w8a8_fp8.py`

```python
def m_grouped_fp8_gemm_nt_contiguous(
    a: tuple[torch.Tensor, torch.Tensor],   # (a_fp8, a_scale)，a_fp8 [M, K] fp8，a_scale [M]
    b: tuple[torch.Tensor, torch.Tensor],   # (weight, b_scale)，b_scale [E, N]
    output: torch.Tensor,                   # bf16 输出 [M, N]
    m_indices: torch.Tensor,                # [M] int32，padding 行为 -1
    config: Optional[Dict[str, Any]] = None,
) :
    """
    contiguous grouped FP8 GEMM，per-channel weight scale。
    weight 由 pack_fp8_contiguous_weight(weight_fp8) 生成。
    """
```

参数：

- `a`：`(q_a, a_scale)`，`q_a` 为 `[M, K]` fp8，`a_scale` 为 `[M]` 或 `[M, 1]`。
- `b`：`(packed_weight, b_scale)`，`packed_weight` 必须使用  `marlin_fp8_contiguous_weight`/`pack_fp8_contiguous_weight`生成，`b_scale` 为 `[E, N]` 或 `[E, N, 1]`。
- `output`：输出 tensor，shape `[M, N]`，通常为 bf16。
- `m_indices`：shape `[M]`，dtype int32。`m_indices[i]` 表示第 `i` 行属于哪个 expert，padding 行填 `-1`。
- `shuffle_unique`：权重重排格式选择，默认 `1`。`1` 表示Prefill-Decode统一权重重排格式，`0` 表示Prefill-Decode非统一权重重排格式。

gfx938 的 FP8 contiguous pair32 和 pair32_v2 仅支持 `MODE=1000`。每个 expert 的有效行后用 `m_indices=-1` 补齐到 256 行的倍数。N 必须是 256 的倍数，K 必须是 128 的倍数。

#### `marlin_fp8_contiguous_weight`

来源：`deepgemm/group_gemm_weight_pack.py`

contiguous W8A8/FP8 权重重排入口，配套 `m_grouped_fp8_gemm_nt_contiguous` 使用。

```python
def marlin_fp8_contiguous_weight(
    weight: torch.Tensor,
    *,
    arch: Optional[str] = None,
) -> torch.Tensor:
```

参数：

- `weight`：原始 FP8 权重，shape `[E, N, K]`。
- `arch`：默认 `None`，内部使用当前 GPU 架构；一般不需要显式传入。
- 返回值：重排后的 `weight`，作为 GEMM 的 `b[0]` 传入。

#### `m_grouped_fp8_gemm_nt_masked`

来源：`test_deepgemm_masked_w8a8_fp8.py`

```python
def m_grouped_fp8_gemm_nt_masked(
    a: tuple[torch.Tensor, torch.Tensor],   # (input_fp8, input_scale)，input_fp8 [E, M_pad, K]
    b: tuple[torch.Tensor, torch.Tensor],   # (weight, weight_scale)，weight_scale [E, N, 1]
    d: torch.Tensor,                        # bf16 输出 [E, M_pad, N]
    masked_m: torch.Tensor,                 # [E] int32
    expected_m_per_group: int,
    enable_overlap: bool = False,
    signal: Optional[torch.Tensor] = None,
    config: Optional[Dict[str, Any]] = None,
    *,
    block_wise: bool = False,
    cu: int = 128,
) -> (int, int):
    """
    masked grouped FP8 GEMM，per-channel weight scale。
    """
```

参数：

- `a`：`(q_a, a_scale)`，`q_a` 为 `[E, M_pad, K]` fp8，`a_scale` 为 `[E, M_pad]` 或 `[E, M_pad, 1]`。
- `b`：`(packed_weight, b_scale)`，`packed_weight` 必须使用  `marlin_fp8_masked_weight`/`pack_fp8_masked_weight`生成，`b_scale` 为 `[E, N]` 或 `[E, N, 1]`。
- `d`：输出 tensor，shape `[E, M_pad, N]`，通常为 bf16。
- `masked_m`：shape `[E]`，dtype int32，表示每个 expert 的有效行数。
- `expected_m_per_group`：kernel launch 使用的每个 expert token 上限，通常由框架侧按固定 bucket/capacity 传入，可大于实际 `masked_m`；避免在 GEMM 调用热路径里通过 `masked_m.max().item()` 临时计算。
- `enable_overlap`/`signal`：overlap--SBO(Single-Batch Overlap) 特性，详见[overlap特性](#overlap特性)
- 返回值：`(batch_m, threshold)`配合实现overlap特性，不启用overlap特性可不接收。

#### `marlin_fp8_masked_weight`

来源：`deepgemm/group_gemm_weight_pack.py`

masked W8A8/FP8 权重重排入口，配套 `m_grouped_fp8_gemm_nt_masked` 使用。

```python
def marlin_fp8_masked_weight(
    weight: torch.Tensor,
    *,
    arch: Optional[str] = None,
) -> torch.Tensor:
```

参数：

- `weight`：原始 FP8 权重，shape `[E, N, K]`。
- `arch`：默认 `None`，内部使用当前 GPU 架构；一般不需要显式传入。
- 返回值：重排后的 `weight`，作为 GEMM 的 `b[0]` 传入。

### m_grouped_fp8_gemm_nt_masked_act_fused

推荐使用 `m_grouped_{fp8,int8,w4a8}_gemm_nt_masked_act_fused`。Python 保留
原 `m_grouped_{fp8,int8,w4a8}_gemm_nt_masked_actop_fused` 名称作为同一函数的兼容别名。

在 pair32_v2 FP8 masked GEMM 上融合激活。权重使用 `pack_fp8_weight_pair32_v2` 打包；仅支持 gfx938。

```python
batch_m, threshold = deepgemm.m_grouped_fp8_gemm_nt_masked_act_fused(
    a, b, d, masked_m, expected_m_per_group,
    enable_overlap=False, signal=None, config={"MODE": 1001},
    activation="swiglustep", activation_params={"limit": 7.0},
)
```

前八个参数及其顺序与 `m_grouped_fp8_gemm_nt_masked_pair32_v2` 相同，新增参数为 keyword-only：

- `activation`：激活名称，默认 `"none"`。
- `activation_params`：数学参数字典，默认 `None`。未知参数报错，不能用于配置 kernel。

| activation | 公式 | activation_params | 输出最后一维 |
|---|---|---|---|
| `none` | x | 无 | N |
| `silu` | SiLU(x) | 无 | N |
| `gelu` | GELU(x)，erf 形式 | 无 | N |
| `gelu_tanh` | GELU(x)，tanh 近似 | 无 | N |
| `swiglu` | SiLU(g) × u | 无 | N/2 |
| `geglu` | GELU(g) × u | 无 | N/2 |
| `swiglustep` | min(SiLU(g), L) × clamp(u, -L, L) | `limit=7.0` | N/2 |
| `swiglu_gpt_oss` | g′ × sigmoid(alpha × g′) × (u′ + 1) | `alpha=1.702, limit=7.0` | N/2 |

N 为激活前 GEMM 宽度。gated 类型按前 N/2 列 gate、后 N/2 列 up 配对；`g′=min(g,L)`，`u′=clamp(u,-L,L)`，不使用交错布局。`limit` 必须有限且非负，`alpha` 必须有限且为正。

所有非 identity 激活都先将乘 scale 的 FP32 GEMM 结果舍入到 BF16，再以 FP32 计算激活，最后写 BF16；`none` 保留原 BF16 GEMM 写回路径。

mode `1001` 使用 BM128，返回 `(128, ceil_div(N,256))`；mode `1002` 使用 BM32，返回 `(64, 2*ceil_div(N,256))`。signal 必须在最终激活结果写回后通知。BM32 的 64 行通知和尾批补齐规则与 pair32_v2 一致，且保留最多 64 experts、K>0 的限制。N 必须为 256 的倍数，K 必须为 128 的倍数。

INT8、W4A8 的 `act_fused` 和 `act_quant_fused` 也支持显式 `config={"MODE": 1001}` 选择 BM128，默认仍为 BM32（1002）。BM128 的 signal 形状为 `[E, ceil_div(M,128)]`，每个有效 M128 批次的终值为 `ceil_div(N,256)`。BM128 使用 32 KiB LDS：A 双缓冲结束后复用为 scale，scale 读入寄存器并经过 barrier 后再复用为 BF16 up 暂存。INT8 权重使用 pair32 打包；W4A8 使用 HIPC 打包，`b_scale` 仍需除以 16。

FP8 省略 `config['MODE']` 时复用 `hipc_pair32_v2` 的选型表，以激活前 N 查询；该选型表并未单独为融合激活调优。C++ host 按激活类型分发到模板实例，GPU GEMM 主循环中没有运行时激活类型分支。

### overlap特性

overlap特性是在做grouped_gemm时，向外通知已完成并写回显存的数据，供下游使用的特性。

#### 接口说明

以`m_grouped_fp8_gemm_nt_masked`为例

```python
def m_grouped_fp8_gemm_nt_masked(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m_per_group: int,
    enable_overlap: bool = False,
    signal: Optional[torch.Tensor] = None,
    config: Optional[Dict[str, Any]] = None,
    *,
) -> (int, int):
    """
    masked grouped FP8 GEMM，per-channel weight scale。
    """
```

当`overlap`值为`True`时启用overlap特性，已写回的结果通过`signal`传递。
- signal 需要传入全 0 数组，shape = `size_e × ceil_div(size_m, 64)`
- `m_grouped_fp8_gemm_nt_masked`返回值为`(batch_m, threshold)`, `batch_m`等于`64`或`128`
- 当grouped_gemm完成第`e`个专家的第`m`个`batch_m`计算写回时，`signal`的第`e*ceil_div(size_m/batch_m)+m`的值会等于`threshold`，表示数据已准备完成。
- 已支持overlap特性算子：`m_grouped_fp8_gemm_nt_masked`，`m_grouped_w4a8_gemm_nt_masked_hipc`，`m_grouped_fp8_gemm_nt_masked_act_fused`

## 其余算子

#### `fp8_gemm`

来源：`test_fp8_gemm.py`

```python
def fp8_gemm(
    a: tuple[torch.Tensor, torch.Tensor],   # (a_fp8, scale_a)，a_fp8 [M, K]，scale_a [M]
    b: tuple[torch.Tensor, torch.Tensor],   # (b_fp8, scale_b)，b_fp8 [N, K]，scale_b [N]
    d: torch.Tensor,                        # 输出 [M, N]，bf16 或 fp16
    c: Optional[torch.Tensor] = None,
    recipe: Optional[tuple[int, int, int]] = None,
    compiled_dims: str = "nk",
    disable_ue8m0_cast: bool = False,
) -> None:
    """
    FP8 GEMM，NT 布局。
    语义：d = (a_fp8 * scale_a) @ (b_fp8 * scale_b).T。
    """
```

#### `einsum`

来源：`test_einsum.py`

```python
def einsum(
    pattern: str,
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    c: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    BF16 einsum。op_test 覆盖模式：
    - "bmk,bnk->mn"
    - "bhr,hdr->bhd"
    - "bhd,hdr->bhr"
    """
```

#### `fp8_einsum`

来源：`test_einsum.py`

```python
def fp8_einsum(
    pattern: str,
    x: tuple[torch.Tensor, torch.Tensor],
    y: tuple[torch.Tensor, torch.Tensor],
    z: torch.Tensor,
    recipe: Optional[tuple[int, int, int]] = None,
) -> torch.Tensor:
    """
    FP8 einsum。op_test 覆盖模式：
    - "bhr,hdr->bhd"
    - "bhd,hdr->bhr"
    - "bhd,bhr->hdr"
    """
```

#### `tf32_hc_prenorm_gemm`

来源：`test_tf32_hc_prenorm_gemm.py`

```python
def tf32_hc_prenorm_gemm(
    a: torch.Tensor,                       # bf16 输入 [M, K]
    b: torch.Tensor,                       # float32 权重 [N, K]
    d: torch.Tensor,                       # float32 输出 [M, N] 或 [num_splits, M, N]
    sqr_sum: torch.Tensor,                 # float32 行平方和 [M] 或 [num_splits, M]
    num_splits: Optional[int] = None,
) -> None:
    """
    TF32 hyperconnection pernorm GEMM。
    输出 d 对应 a.float() @ b.T；sqr_sum 对应 a.float().square().sum(-1)。
    num_splits 不为 None 时，测试中使用分片输出后再 sum(0) 得到最终结果。
    """
```

### mHC（Mega-MHC）

来源：`op_test/ci_test/test_mega_mhc.py`

Mega-MHC 支持 `gfx936` / `gfx938`。`T=0` 不发射 kernel。`fn` 是必需的 FP32 投影权重。
`fn_packed` 只是可选的预打包加速，不替代 `fn` 的接口契约校验。

#### `mega_mhc`

```python
def mega_mhc(
    x: torch.Tensor,                        # [T, H] bf16
    residual: torch.Tensor,                 # [T, 4, H] bf16
    shifted_prev_mix,                       # [T, 4, 1] fp32 或 None
    post_mix: torch.Tensor,                 # [T, 4, 1] fp32
    comb_res_mix: torch.Tensor,             # [T, 4, 4] fp32
    fn: torch.Tensor,                       # [24, 4H] fp32，必需
    mix_scales: torch.Tensor,               # [3] fp32
    mix_bases: torch.Tensor,                # [24] fp32
    hc_mult: int,
    hc_norm_eps: float,
    hc_pre_eps: float,
    hc_post_scale: float,
    sinkhorn_eps: float,
    num_sinkhorn_iters: int,
    rmsnorm_weight: torch.Tensor,           # [H] bf16
    rmsnorm_eps: float,
    rmsnorm_scale: float,
    new_residual: torch.Tensor,             # [T, 4, H] bf16 输出
    new_prev_mix,                           # [T, 4, 1] fp32 输出或 None
    new_post_mix: torch.Tensor,             # [T, 4, 1] fp32 输出
    new_comb_res_mix: torch.Tensor,         # [T, 4, 4] fp32 输出
    y_bf16=None,                            # [T, H] bf16 输出或 None
    y_fp8=None,                             # [T, H] e4m3fn 输出或 None
    y_gemm_sf=None,                         # [T, H/128] int32，列主序
    y_routed_sf=None,                       # [T, H/128] int32，行主序
    y_shared_sf=None,                       # [T, H/128] int32，共享布局
    shared_sf_block_m: int = 0,
    fn_packed=None,                         # mega_mhc_prepare_fn 的返回值
) -> None:
```

- 所有输出由调用方预分配，函数返回 `None`。
- `shifted_prev_mix` 与 `new_prev_mix` 必须成对提供或同为 `None`。
- `y_bf16` / `y_fp8` 至少提供一个。`y_fp8` 必须同时给出对应的缩放因子。
- `H` 必须是 32 的倍数且落在 `[32, 32768]`。FP8 输出要求 `H % 256 == 0`。FP8 的 SF 布局约束沿用现有接口。
- 传入 `fn_packed` 后不再发射打包 kernel，直接使用该缓冲的数据地址。

两种调用方式：

```python
import deepgemm

# 1) 每次调用在内部打包 Fn。
deepgemm.mega_mhc(..., fn=fn)

# 2) 同一批权重只 prepare 一次，之后多次复用。
packed = deepgemm.mega_mhc_prepare_fn(fn)
deepgemm.mega_mhc(..., fn=fn, fn_packed=packed)
deepgemm.mega_mhc(..., fn=fn, fn_packed=packed)
```

#### `mega_mhc_prepare_fn`

```python
def mega_mhc_prepare_fn(fn: torch.Tensor) -> torch.Tensor:
    """把 [24, 4H] 的连续 FP32 Fn 打包为形状 (H/32, 4, 3, 64, 2, 4) 的 BF16 缓冲。"""
```

- 返回与 `fn` 同设备、连续、BF16 的 tensor，总元素数为 `192H`。内部布局是私有约定，调用方应将其视为不透明缓冲。
- `H` 必须是 32 的倍数且落在 `[32, 32768]`。非法 H 在分配和 kernel 发射之前拒绝。
- 只在该批权重值、设备或打包格式变化后重新 prepare。跨 stream 使用时由调用方维护依赖与生命周期。
- 旧版 flat buffer、形状或 dtype 不匹配、非连续、跨设备的 `fn_packed` 都会被拒绝。诊断会提示重新调用 `mega_mhc_prepare_fn`。不要用 `view` / `reshape` 把旧数据解释成新格式。
- `fn` 可以是基址非 16 B 对齐的连续 offset view。打包按标量读取回退，结果与对齐输入一致。

## 兼容说明

当前版本保留部分旧接口名称，用于兼容已有框架侧调用；兼容入口集中在 `legacy_compat.py`，不作为新代码推荐用法。新代码建议使用本文档中的统一 GEMM 接口和 `marlin_*_weight` 权重重排接口。旧接口名称仅作兼容保留，后续版本会逐步移除，新增调用不要继续依赖旧名称。

### 分页 Attention 接口（gfx936/gfx938）

#### Dense Paged MQA

```python
get_paged_mqa_logits_metadata(context_lens, block_kv, num_sms=None, indices=None)
fp8_fp4_paged_mqa_logits(
    q, kv_cache, weights, context_lens, block_table,
    schedule_meta, max_context_len, indices=None, *, is_prefill=False,
)
```

- `q` 为 `(payload, q_sf)`，payload 形状为 `[B,next_n,H,D]`。BF16、FP16、INT8 和非 MX 的 E4M3FN 传入 `q_sf=None`。MXFP4 的 packed payload 末维为 64 字节，`q_sf` 为 `int32[B,1,H]`，每个元素包含四个 UE8M0 scale。
- `kv_cache` 为 `[P,block_kv,1,payload_bytes_with_scale]`。BF16 和 FP16 直接存储 KV。量化布局在每页的全部 payload 字节后存放每 token 的四字节 scale，标准 FP8 和 INT8 使用 FP32 scale，MXFP4 使用 packed UE8M0。
- `context_lens` 为连续的 `int32[B,next_n]`，每个元素是对应 query 的可见长度。`block_table` 为 `int32[B,T]`，每行从逻辑页映射到物理页。`weights` 为 `float32[B*next_n,H]`。
- 普通 Dense 路径支持 `H=8/16/32/64`、`block_kv=4/8/16/32/64`。MXFP4 使用 `next_n=1`、`H=16/32/64`、`block_kv=8/64`。在 MXFP4 下，相邻相同 `indices` 归入同一请求，每行仍使用自己的长度和页表。
- HCU 的 `is_prefill=True` 选择 prefix prefill，支持 gfx936/gfx938 的 INT8，以及 gfx938 的 E4M3FN。该路径要求 `next_n=1`、共享的页表和已乘入 Q scale 的 FP32 weights。页表须覆盖 `max_context_len`。
- metadata 由本接口的 producer 生成，并使用同样的长度、页大小和请求索引。显式传入 `schedule_meta=None` 时，计算入口按需准备调度。持久化 CTA 预算由设备架构和计算路径决定。Graph replay 更新长度或请求索引时，应一并捕获 metadata producer 和计算。
- `num_sms` 为兼容旧调用保留，可省略。
- 输出为 FP32 `[B*next_n,max_context_len]`。每个有效位置计算 QK 点积，逐 head 执行 ReLU，再按 weights 加权求和。可见区域外的输出未定义。

```python
metadata = deepgemm.get_paged_mqa_logits_metadata(context_lens, kv_cache.size(1))
logits = deepgemm.fp8_fp4_paged_mqa_logits(
    (q, None), kv_cache, weights, context_lens, block_table, metadata, max_context_len,
)
```

#### Sparse Paged MQA

```python
get_paged_sparse_mqa_logits_metadata(
    context_lens, block_table, indices, page_kv,
    sparse_kv_block_indices, qk_dtype, sparse_block_kv,
)
fp8_fp4_paged_sparse_mqa_logits(
    q, kv_cache, weights, metadata, num_max_sparse_blocks, sparse_block_kv,
)
```

- `q` 为 MXFP4 或 MXFP8 的 `(payload, q_sf)`，布局分别为 `[B,1,H,D_packed]` 和 `int32[B,1,H]`。逻辑 head 维度为 128，`H` 是 4 至 32 之间的 4 的倍数。KV 使用对应的页内 payload 与 packed UE8M0 scale 布局。`weights` 和 logits 均为 FP32。
- 相邻的相同 `indices` 为同一请求。producer 使用每行长度、候选块索引及页表生成调度。有效候选按逻辑块索引严格递增。`num_max_sparse_blocks` 是不超过 4096 的正 4 倍数。`sparse_block_kv` 为 8 或 16，`page_kv` 为其正整数倍。
- compute 需要 producer 生成的 metadata。输出形状为 `[B,num_max_sparse_blocks*sparse_block_kv]`，按原候选槽位写出。选中的候选块整块写回，未选中的槽位未定义。Graph replay 更新映射时，应一并捕获 producer 和 compute。

单测命令为 `python3 op_test/test_paged_mqa_logits.py --no-benchmark`。

#### `page_mqa_logits_sparse_mask`

来源：`op_test/test_paged_mqa_logits.py`

独立 query 行的分页 MQA，返回稀疏 logits 及每 token 一位的 mask。

```python
def page_mqa_logits_sparse_mask(
    q: torch.Tensor,                   # [B, 1, H, 128]
    fused_kv_cache: torch.Tensor,      # BF16 [P, 64, 1, 128] 或 uint8 [P, 64, 1, 132]
    weights: torch.Tensor,             # [B, H] float32
    context_lens: torch.Tensor,        # [B] int32
    block_table: torch.Tensor,         # [B, T] int32
    max_model_len: int,
    *,
    clean_logits: bool = True,
    num_warps: int = 4,
    persistent_ctas: int = 0,
) -> list[torch.Tensor]:
```

- 支持 gfx936/80CU、gfx938/64CU/72CU，`B>0`，`H=8/16/32/64`，page size 固定为 64。
- Q/KV 支持 BF16/BF16，或 BF16、E4M3FN、E4M3FNUZ Q 配合 packed E4M3FN KV。
  KV 的 uint8 cache 每页先存 64×128 个 E4M3FN bytes，再存 64 个 FP32 scale；Q scale 须提前乘入 weights。
- 所有 tensor 位于同一 GPU。Q/cache/weights/context_lens 连续，页表行内连续。
- `max_model_len` 必须等于 `T*64`，`clean_logits=True`、`num_warps=4`。
  `persistent_ctas=0` 自动选择调度规模；显式值支持 1–4096。
- 返回 `[values, mask]`：values 为 FP32 `[B, max_model_len]`，mask 为 INT16 `[B, ceil(max_model_len/16)]`。
  每个 mask 元素的低至高位对应连续 16 个 token；置位表示该位置存有结果，包括非有限值和负零。
- 消费者必须先用 context 限定有效位置，再读取置位的 values；有效范围内未置位表示 `+0`。
  未置位 values 及 context 外的 mask 不保证初始化，不能作为 dense logits 直接消费。

```python
values, mask = deepgemm.page_mqa_logits_sparse_mask(
    q, fused_kv_cache, weights, context_lens, block_table,
    max_model_len=block_table.size(1) * 64,
)
```

#### `page_mqa_logits_sparse_mask_grouped`

来源：`op_test/test_paged_mqa_logits.py`

在 sparse MQA 中复用同一请求的 KV，支持独立行或连续多 query 行分组。

```python
def page_mqa_logits_sparse_mask_grouped(
    q: torch.Tensor,
    fused_kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    max_model_len: int,
    *,
    clean_logits: bool = True,
    num_warps: int = 4,
    persistent_ctas: int = 0,
    group_size: int = 5,
) -> list[torch.Tensor]:
```

shape、dtype、架构和输出契约与 `page_mqa_logits_sparse_mask` 相同，区别如下：

- `group_size=1` 为独立行；3/4/5/6 对应每请求连续的 3/4/5/6 行，`B` 须被 group_size 整除。
- 组内所有行的 block table 内容必须相同，Q、weights 和 context_lens 则各行独立；不同组可使用不同页表。
- cache 允许页间 padding，但页内须连续；页表允许行间 padding。

```python
values, mask = deepgemm.page_mqa_logits_sparse_mask_grouped(
    q, fused_kv_cache, weights, context_lens, block_table,
    max_model_len=block_table.size(1) * 64, group_size=6,
)
```

#### `page_mqa_logits_sparse_mask_grouped_int8`

来源：`op_test/test_paged_mqa_logits.py`

支持 packed INT8 KV 的 grouped sparse MQA，KV 在 kernel 内反量化为 BF16 后计算。

```python
def page_mqa_logits_sparse_mask_grouped_int8(
    q: torch.Tensor,                   # BF16/E4M3FN/E4M3FNUZ [B, 1, H, 128]
    packed_kv_cache: torch.Tensor,     # uint8 [P, 64, 1, 132]，包含 INT8 bytes 和 FP32 scale
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    max_model_len: int,
    *,
    clean_logits: bool = True,
    num_warps: int = 4,
    persistent_ctas: int = 0,
    group_size: int = 5,
) -> list[torch.Tensor]:
```

分组、shape、架构和 values/mask 契约与前述 grouped 接口一致。与 dense INT8 模式不同，
此接口的 KV 容器 dtype 为 uint8，其中前 64×128 bytes 按有符号 INT8 解释；Q 不接受 INT8。

单测：`python3 op_test/test_paged_mqa_logits.py`，直接输出正确性、Graph 和计时结果。

### 非分页 Attention 接口（gfx936/gfx938）

#### `mqa_logits`

来源：`op_test/test_mqa_logits.py`

非分页 MQA logits 接口。Q/K 使用连续存储。每行从第 0 列开始写入该行窗口内的 logits。单侧格式输出 FP32，SM100 双侧 MXFP8 / MXFP4 格式的输出类型与 `weights` 一致，为 BF16 或 FP32。算子对各 head 的 QK 点积做 ReLU，再按 `weights` 加权求和，不包含 softmax 或 value 聚合。

```python
def mqa_logits(
    q: Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]],   # q_fp 或 (q_fp [M, H, D] / packed MXFP4 [M, H, D/2], q_sf)
    kv: Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]],  # kv_fp 或 (kv_fp [N, D] / packed FP4 [N, D/2], kv_sf)
    weights: torch.Tensor,                            # [M, H] float32（MXFP8/MXFP4 支持 bfloat16 或 float32）
    cu_seq_len_k_start: torch.Tensor,                 # [M] int32，每行窗口起点
    cu_seq_len_k_end: torch.Tensor,                   # [M] int32，每行窗口终点，不含该位置
    max_seqlen_k: int,                                # 输出逻辑宽度 W，[1, INT32_MAX] 内的非 bool 整数
    schedule_meta: None = None,                       # 当前仅支持 None（尚未支持预调度元数据）
) -> torch.Tensor:
```

接口按 Q/K dtype 以及 `q_sf` / `kv_sf` 格式分发到 BF16、INT8、FP8、BF16-Q/packed-FP4-K 或 SM100 双侧 MXFP8 / MXFP4 实现。

参数：

- `M`（`seq_len`）是 query 数，`N`（`seq_len_kv`）是 KV token 数，均可为零。`H`（`num_heads`）是查询头数，`D`（`head_dim`）是每个头的逻辑维度。FP4 打包后最后一维为 `D/2`，`head_dim` 仍为 `D`。
- `q` 支持直接传入 `q_fp`（等价于 `(q_fp, None)`）或二元组 `(q_fp, q_sf)`。单侧格式不接受 Q scale（传裸张量或 `q_sf=None`），INT8、FP8 的 Q scale 由调用方提前乘入 `weights`。双侧 MX 格式的 `q_sf` 为连续 `int32 [M,H]`，按 UE8M0 打包。
- `weights` 的形状为 `[M,H]`。BF16 Q / packed FP4 K 要求连续的 FP32 权重。其他格式允许行间 padding，须满足 `stride(1) == 1` 和 `stride(0) >= H`。
- `cu_seq_len_k_start`、`cu_seq_len_k_end`（记作 `ks`、`ke`）为连续 int32 向量，表示每行的半开窗口 `[ks[m], ke[m])`。BF16 Q / packed FP4 K 要求两个向量的长度均为 `M`，其他格式要求长度至少为 `M`。设备端将起点、终点分别裁剪到 `[0, N]`，裁剪后终点不大于起点时该行窗口为空。
- `kv` 支持直接传入 `kv_fp`（等价于 `(kv_fp, None)`，适用于 BF16 及省略 scale 的普通 FP8）或二元组 `(kv_fp, kv_sf)`。`kv_fp` 按上述形状连续存储，各格式对 `kv_sf` 的要求见下表。缺少必需的 scale、传入不允许的 scale 或 scale 张量的格式不符合要求时，Python 接口抛出 `ValueError`。
- `max_seqlen_k=W` 指定每行输出的逻辑宽度，接受 `[1, INT32_MAX]` 内的非 bool 整数。
- `schedule_meta` 当前**仅支持 `None`**（传入非 `None` 会抛出 `NotImplementedError`；尚未实现与官方 `get_mqa_logits_metadata` 对应的可选预调度路径）。
- **不兼容变更**。原 Python dense `[M,N]` 输出接口及其 `kv_scale`、`clean_logit`、`D_out` 参数已移除。原先单独传入的 `kv_scale` 改为通过 `kv=(kv_fp, kv_sf)` 传入。无 scale 的一侧可以直接传 `Tensor`。调用时须指定 `max_seqlen_k=W`，下游只读取每行的有效前缀。

支持组合：

| Q / K dtype | 支持的 D | 支持的 H | GPU 架构 | q_sf / kv_sf | Weights / 输出 dtype |
| --- | --- | --- | --- | --- | --- |
| BF16 / BF16 | 32、64、128 | 2 的幂（1..128） | gfx936、gfx938 | 均为 `None` | FP32 / FP32 |
| INT8 / INT8 | 32、64、128 | 2 的幂（1..128） | gfx936、gfx938 | `q_sf=None`；`kv_sf` 必传连续 FP32 一维向量（至少 N 项） | FP32 / FP32 |
| FP8 E4M3FN / FP8 E4M3FN | 32、64、128 | 2 的幂（1..128） | gfx938 | `q_sf=None`；`kv_sf` 可选连续 FP32 一维向量（至少 N 项）（缺省按 `1`） | FP32 / FP32 |
| BF16 / packed FP4 E2M1 | 64、128 | 正整数，受缓冲区偏移限制 | gfx936、gfx938 | `q_sf=None`；`kv_sf` 打包 int32 UE8M0（低 `D/32` 字节） | FP32 / FP32 |
| MXFP8（FP8 / FP8） | 32、64、128 | 任意 `1..128` | gfx936、gfx938 | 双侧打包 int32 UE8M0：`q_sf [M,H]`、`kv_sf [N]` | BF16 / BF16 或 FP32 / FP32 |
| MXFP4（packed FP4 / packed FP4） | 64、128 | 任意 `1..128` | gfx936、gfx938 | 双侧打包 int32 UE8M0：`q_sf [M,H]`、`kv_sf [N]` | BF16 / BF16 或 FP32 / FP32 |

所有输入须位于同一 GPU。BF16 的 Q/K 地址须 16 字节对齐，INT8/FP8/BF16-FP4/MX 的 Q/K 与 scale 地址须 4 字节对齐；BF16 `weights` 须 2 字节对齐，其余张量地址须 4 字节对齐。
接口使用当前 PyTorch stream 异步执行，无主机同步，支持 Graph 捕获和回放；回放时读取设备上当前的 `ks`、`ke`。

对每个有效位置，先对每个 head 的点积做 ReLU，再按 `weights` 加权求和。普通 INT8 和 FP8 使用每个 key 的 `scale[n]`，FP8 未传入时按 1 计算。BF16 和 BF16 Q / packed FP4 K 的 `scale[n]` 为 1，后者在计算点积前先按每 32 个通道的 UE8M0 scale 还原 K。双侧 MX 格式对 Q 和 K 分别应用组内 scale，最后将结果转换为输出 dtype。

```text
s[m] = min(max(ks[m], 0), N)
e[m] = min(max(ke[m], 0), N)
L[m] = max(e[m] - s[m], 0)
# BF16、BF16 × FP4、INT8 和普通 FP8
logits[m, j] = sum_h(weights[m, h] * fmax(dot(Q[m, h, :], K[s[m] + j, :]), 0)) * scale[s[m] + j]
# MXFP8 / MXFP4 格式（g = 0 .. D/32 - 1）：
dot_mx(m, h, n) = sum_g(dot(Q_g, K_g) * 2^(q_e[m, h, g] - 127) * 2^(k_e[n, g] - 127))
logits[m, j] = cast_out(sum_h(weights[m, h] * relu_mx(dot_mx(m, h, s[m] + j))))
有效位置：0 <= j < L[m]
```

普通格式的 `fmax` 将当前 head 的 NaN 点积映射为 0。双侧 MX 的 `relu_mx` 保留 NaN。两者都保留 `+Inf`，并把 `-Inf` 映射为 0。权重和普通 INT8 / FP8 的逐 key 浮点 scale 在 ReLU 之后参与计算，产生的 NaN 会传播到相应输出。UE8M0 的有效组尺度为 `0xFF` 时，该组解码为 NaN。未使用的高字节不参与计算。

- 输出形状为 `[M,W]`，行步长按 1024 字节对齐。FP32 为 `ceil(W/256)*256` 个元素，BF16 为 `ceil(W/512)*512` 个元素。下游算子须使用实际的 `stride(0)`。
- 调用方必须保证 `W >= L[m]` 对所有行成立。接口不会在主机端读取窗口来检查容量，Graph 回放时也须满足该约束。
- 输出由算子分配，有效前缀 `0 <= j < L[m]` 之后的区域不做填充，内容未指定。
- 调用 `topk` 前先将无效尾部掩码为 `-inf`。对每个有效的局部列号 `j`，用 `s[m] + j` 还原全局 key 下标。例如 `ks=3`、`ke=5`、`N=8`、`W=4` 时，只有前两列有效，分别对应 key 3 和 4。若该行可用的 key 少于请求的数量，须丢弃无效位置。
- BF16 / INT8 根据形状选择分块。gfx938 的 MX 主核使用 `64×256` 分块，序列尾部按有效长度处理。

调用示例：

```python
# W 由调用方提供，须覆盖所有行裁剪后的窗口长度。
# 无 scale 的一侧（如 BF16 的 Q/K、INT8/FP8 的 Q、省略 scale 的 FP8 K）可直接传 Tensor，等价于 (tensor, None)。
logits_bf16 = deepgemm.mqa_logits(
    q=q_bf16,
    kv=k_bf16,
    weights=weights,
    cu_seq_len_k_start=ks,
    cu_seq_len_k_end=ke,
    max_seqlen_k=W,
)

# 带 KV scale 的格式（如 INT8 / FP8 / BF16×FP4）可对 Q 传裸 Tensor、对 KV 传 (kv_fp, kv_sf) 元组。
logits = deepgemm.mqa_logits(
    q=q_fp,
    kv=(kv_fp, kv_sf),
    weights=weights,
    cu_seq_len_k_start=ks,
    cu_seq_len_k_end=ke,
    max_seqlen_k=W,
    schedule_meta=None,
)
```

单测：`python3 -m pytest -q op_test/test_mqa_logits.py`。
直接执行 `python3 op_test/test_mqa_logits.py -q` 同样运行 pytest 回归。
可用 `-k official` / `-k offsets` 分别筛选官方矩阵和偏移回归；设置 `MQA_TEST_REPORT` 可导出逐用例数值误差。

##### BF16 Q / packed FP4 K

BF16 Q 可直接传入 `q=q_fp`（或 `q=(q_fp, None)`）。packed FP4 K 传入 `kv=(kv_fp, kv_sf)`，其中 `kv_fp` 存放打包的 E2M1 数据，`kv_sf` 存放打包的 UE8M0 scale。

```python
logits = deepgemm.mqa_logits(
    q=(q_fp, None),
    kv=(kv_fp, kv_sf),
    weights=weights,
    cu_seq_len_k_start=ks,
    cu_seq_len_k_end=ke,
    max_seqlen_k=W,
    schedule_meta=None,
)
```

- `q_fp` 为连续 BF16 `[M,H,D]`，`D` 取 64 或 128。`kv_fp` 为连续 int8 `[N,D/2]`，每个字节的低、高 4 位依次存放两个 E2M1 元素。Q、K 地址均须 4 字节对齐。
- `H` 为正整数。缓冲区字节偏移须满足 `max(M, 1) * H * D * 2 <= INT32_MAX` 和 `N * (D/2) <= INT32_MAX`。
- `kv_sf` 为连续 int32 `[N]`。低 `D/32` 个字节依次存储每 32 个 K 元素的 UE8M0 指数。有效字节 `0xff` 表示整组为 NaN，包含 E2M1 编码为零的元素。`D=64` 时忽略高两个字节。
- 两种架构都在 ReLU 处将该 head 的 NaN 点积转为 0。例如 K 的有效组尺度为 `0xff` 时，该 key 的所有 head 在加权前均为 0。
- `weights` 为连续 FP32 `[M,H]`。`ks` 和 `ke` 均为同设备的连续 int32 `[M]`。输出为 FP32 `[M,W]`，行步长为 `align(W,256)`。

##### SM100 双侧 MXFP8 / MXFP4

双侧 MX 格式通过 `q=(q_fp, q_sf)`、`kv=(kv_fp, kv_sf)` 传入打包 UE8M0 指数，匹配官方 SM100 语义并支持 BF16 或 FP32 权重/输出。

```python
logits = deepgemm.mqa_logits(
    q=(q_fp, q_sf),
    kv=(kv_fp, kv_sf),
    weights=weights,
    cu_seq_len_k_start=ks,
    cu_seq_len_k_end=ke,
    max_seqlen_k=W,
    schedule_meta=None,
)
```

- **MXFP8**：`q_fp` 为连续 `float8_e4m3fn [M,H,D]`，`kv_fp` 为连续 `float8_e4m3fn [N,D]`，`D ∈ {32, 64, 128}`。
- **MXFP4**：`q_fp` 为连续 `int8 [M,H,D/2]`，`kv_fp` 为连续 `int8 [N,D/2]`，`D ∈ {64, 128}`，每字节低/高 nibble 存放两个 E2M1 元素。
- MXFP8 数据中的 `0x7F` 和 `0xFF` 均为 NaN。MXFP4 的 E2M1 数据没有 NaN 编码。两种格式都保留由有效组尺度产生的 NaN，即使对应的权重为 0。
- **双侧 scale** 为连续 `int32`，其中 `q_sf` 形状为 `[M,H]`，`kv_sf` 为 `[N]`。低 `D/32` 个字节各表示 32 个元素的 UE8M0 指数。有效字节 `e=0..254` 对应 `2^(e-127)`，`e=255` 表示整组为 NaN。`D=32/64` 时忽略未使用的高位字节。
- **权重与输出**：`weights` 为 `[M,H]` 列连续 `bfloat16` 或 `float32`（支持行间 padding）；输出与 `weights` 同 dtype，逻辑形状 `[M,W]`，物理步长为 `align(W,512)`（BF16）或 `align(W,256)`（FP32），均为 1024 字节对齐。
- gfx938 在网格规模和指数范围允许时使用 FP8 MMAC。对于 D=64 或 128 的 MXFP8，统一指数会损失精度的 Q 行按原 head 顺序重算，随后从原始数据重算受影响的 K 列。任一列表超过 1024 项或指数超出范围时，设备端切换到回退路径。
- gfx936 对满足条件的 MXFP4 使用 INT8 MMAC。两种架构共用 BF16 MMAC。统一指数时，只有确认低指数组的 32 个元素全为正零或负零，才允许调高该组的指数。NaN 指数仍触发回退。
- 极端指数可能使点积在乘权重之前就超出 FP32 范围。回退路径用 FP32 计算未缩放的组内点积，用 FP64 恢复尺度并按 head 顺序加权累加，最后转为输出类型。不同计算路径的末位舍入可能不同。

在仓库根目录构建本地扩展后可直接运行测试。

```bash
AICC=/opt/dtk/bin/aicc PYTORCH_ROCM_ARCH=gfx938 python3 setup.py build_ext --inplace
python3 -m pytest -q op_test/test_mqa_logits.py
```

### Masked GEMM + activation + quant（两个 kernel）

新增 `m_grouped_w4a8_gemm_nt_masked_act_quant_fused`、
`m_grouped_fp8_gemm_nt_masked_act_quant_fused`、
`m_grouped_int8_gemm_nt_masked_act_quant_fused`。第一个 kernel 执行现有
GEMM + activation 并写入 BF16 workspace；第二个 kernel 在同一 stream
对有效行按 token（整行全部 D 列）动态量化。GEMM 中间结果及 activation 输出沿用
`act_fused` 的 BF16 舍入规则，权重打包和输入 scale 约定也保持一致。

```python
batch_m, threshold = deepgemm.m_grouped_fp8_gemm_nt_masked_act_quant_fused(
    (a, a_scale), (packed_b, b_scale), (q, q_scale),
    masked_m, expected_m_per_group,
    config={"MODE": 1002},
    workspace=bf16_workspace,  # 可省略，由接口分配
    activation="swiglu",
)
```

- `q` 为连续 `[E,M,D]`：FP8/W4A8 算子输出 `torch.float8_e4m3fn`，INT8 算子输出 `torch.int8`。
- `q_scale` 为连续 FP32 `[E,M,1]`，反量化为 `q * q_scale`。
- 每个 token 的 scale 为 `max(absmax, 1e-4) / qmax`，FP8 的 qmax 为 448，INT8 为 127；INT8 使用最近偶数舍入。
- `bf16_workspace` 为连续 BF16 `[E,M,D]`，与输出位于同一设备。仅有效行被写入，mask 外的 workspace、q、q_scale 保持原值。
- 支持原有八种 activation 及其参数。门控激活的 GEMM 输出列数为 `2D`。
- FP8、INT8、W4A8 均支持 MODE 1001（BM128）和 MODE 1002（BM32）。架构范围沿用对应 `act_fused`。
- 首版不支持 overlap：`enable_overlap` 必须为 False，`signal` 必须为 None；返回值是 GEMM 调度信息，不表示可用于量化输出的 overlap 通知。

源码入口统一为 `m_grouped_{fp8,int8,w4a8}_gemm_nt_masked_fused.cu`，
分别 include 同名目录下的 `act_fused/dispatch.inc.cuh` 与
`act_quant_fused/dispatch.inc.cuh`。共享量化 kernel 位于
`csrc/include/masked_act_quant.cuh`。
