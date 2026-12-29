# deepgemm

## 简介

DeepGEMM 是面向 HCU 的高效矩阵乘法库，支持多种数据类型的 GEMM 和 MoE 分组计算。

## 上游归属

本仓库基于 DeepGEMM 进行 HCU 平台适配和扩展。

- 上游仓库：[deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM.git)
- 上游分支：`main`
- 初始公开版登记的上游 Commit：`559d79fb6994a58b8a15b4b93bf13ccc16edf247`
- 上游许可证：MIT
- Modified by Hygon Information Technology Co., Ltd.

## 安装

环境要求沿用当前实现：PyTorch 2.0 以上、DTK 24.04 / 25.04 / 26.04 / 26.10。不同算子和架构的具体要求见 API 文档与对应测试。

```bash
python3 setup.py bdist_wheel
```

MegaMoE fabric 通信需要 DTK 26.10+；旧 DTK 下的 HIP IPC 路径和构建说明见 [MegaMoE 文档](megamoe/README.md)。

## 算子介绍

### Grouped GEMM

下表列出主要 Python 接口。权重重排函数必须与对应算子及配置配套使用；不同路径的权重布局不能直接混用。

| 算子接口 | 权重准备 / 说明 | 架构支持 |
| --- | --- | --- |
| `m_grouped_w4a8_gemm_nt_contiguous_hipc` | `pack_w4a8_moe_hipc_weight`；contiguous W4A8 | gfx936 / gfx938 / gfx92a |
| `m_grouped_w4a8_gemm_nt_masked_hipc` | `pack_w4a8_moe_hipc_weight`；masked W4A8 | gfx936 / gfx938 / gfx92a |
| `m_grouped_i8_gemm_nt_contiguous` | `marlin_i8_contiguous_weight` / `pack_i8_contiguous_weight` | gfx936 / gfx938 / gfx92a |
| `m_grouped_i8_gemm_nt_masked` | `marlin_i8_masked_weight` / `pack_i8_masked_weight` | gfx936 / gfx938 / gfx92a |
| `m_grouped_fp8_gemm_nt_contiguous` | `marlin_fp8_contiguous_weight` / `pack_fp8_contiguous_weight` | gfx938 / gfx92a |
| `m_grouped_fp8_gemm_nt_masked` | `marlin_fp8_masked_weight` / `pack_fp8_masked_weight` | gfx938 / gfx92a |
| `m_grouped_bf16_gemm_nt_contiguous` | BF16 contiguous grouped GEMM，参数见 API 文档 | gfx936 / gfx938 / gfx92a |
| `m_grouped_bf16_gemm_nt_masked` | BF16 masked grouped GEMM，参数见 API 文档 | gfx936 / gfx938 / gfx92a |

当前实现还提供 pair32 / pair32_v2、FP8 masked activation 融合、W4A16 / WFP4A16 等接口。具体 dtype、shape、scale、默认配置和权重布局以当前接口实现及 [API 文档](<doc/deepgemm API 接口文档.md>) 为准。

历史 ASM 接口与 HIPC 接口继续保留。`deepgemm.op.*` 包含底层入口；框架集成建议优先使用 Python 封装。

### 其他 GEMM 接口

- `fp8_gemm` / `fp8_gemm_hipc`：普通 FP8 GEMM。
- `einsum` / `fp8_einsum`：einsum 表达式接口。
- `tf32_hc_prenorm_gemm`：TF32 GEMM 与平方和计算接口。
- `w8a16_linear`：W8A16 linear 接口。

### 非分页与分页 MQA logits

- `mqa_logits`：窗口内的 query-key 分数计算，包含 BF16、INT8、FP8、BF16/FP4 以及双侧 MXFP8 / MXFP4 路径，统一按行输出有效窗口 `[M, W]`（无 scale 的一侧可直接传 `Tensor`）。
- `fp8_fp4_paged_mqa_logits`：Dense 分页 logits，调度元数据由 `get_paged_mqa_logits_metadata` 生成。
- `page_mqa_logits_sparse_mask`、`page_mqa_logits_sparse_mask_grouped`、`page_mqa_logits_sparse_mask_grouped_int8`：稀疏分页接口。
- `fp8_fp4_paged_sparse_mqa_logits`：候选 Sparse 分页 logits，使用 `get_paged_sparse_mqa_logits_metadata` 生成的元数据。

各接口的格式、架构支持、有效输出范围和调用示例见 [API 文档](<doc/deepgemm API 接口文档.md#兼容说明>)。非分页 MQA 回归测试：

```bash
python3 -m pytest -q op_test/test_mqa_logits.py
```

### mHC 与 MegaMoE

- `mega_mhc` / `mega_mhc_prepare_fn`：mHC 融合计算与可选 Fn 预打包。prepare 返回的缓冲可以在同一批权重的多次调用间复用。`fn` 仍是必需入参。参数见 [Python 接口](deepgemm/mega_mhc.py) 与 [API 文档](<doc/deepgemm API 接口文档.md>)。
- `deepgemm.mega`：提供对称缓冲区、权重准备与融合 MoE 接口，包含 FP8、INT8、W4A8 路径。通信、架构及多卡测试要求见 [MegaMoE 文档](megamoe/README.md)。

详细算子参数与调用示例见 [API 文档](<doc/deepgemm API 接口文档.md>)。

## 发布说明

- MQA logits：新增双侧 MXFP8 / MXFP4 支持并统一为按行窗口输出 `[M, W]`，移除原 dense `[M, N]` 输出及 `kv_scale`、`clean_logit`、`D_out` 参数；无 scale 一侧可直接传 `Tensor`，调用须显式传入 `max_seqlen_k=W`。
- Mega-MHC：`mega_mhc_prepare_fn` 改为返回形状 `(H/32, 4, 3, 64, 2, 4)` 的连续 BF16 tensor。旧版 flat buffer 会被拒绝，并提示重新 prepare。
- Mega-MHC：`MEGA_MHC_LAUNCH` 试验模式退出。默认的 main + reduce 两段式发射是唯一路径。

## 差异

本仓库提供 HCU 平台上的 GEMM、量化权重重排、MQA logits 与融合 MoE 适配。架构、dtype、对齐要求和权重布局按接口与实现路径区分，见上述算子说明及 API 文档。

## 调试

### 算子 size 打印

```bash
DEEPGEMM_PRINT_OP_SIZE=1 python3 your_script.py
DEEPGEMM_PRINT_OP_SIZE=1 DEEPGEMM_PRINT_OP_SIZE_FILTER=w8a8 python3 your_script.py
DEEPGEMM_PRINT_OP_SIZE=1 DEEPGEMM_PRINT_OP_SIZE_STATS=1 python3 your_script.py
```

该功能默认关闭。`DEEPGEMM_PRINT_OP_SIZE_STATS=1` 会触发 GPU 同步，性能测试时请关闭。

## 提交代码

所有贡献者都从个人 fork 向本仓库的 `main` 提交 PR。提交后，**Quality Gate 会自动运行**。wheel 编译和 HCU 测试由有仓库写权限的人手动添加 `run-hygon-ci` 标签后启动。

### 内部人员（仓库维护者）

1. 提交 PR 后，在右侧 **Labels** 中手动添加 `run-hygon-ci`，启动 wheel 编译和 HCU 测试。
2. 如果页面显示 **Update branch**，先更新 PR 分支，再为新提交添加 `run-hygon-ci`。如果旧标签还在，先移除再添加。
3. 本次PR的提交人员需要负责跟进 本次 CI 的所有流程和评审，及时处理失败或评审意见，直到这笔 PR 合入 `main`。

### 外部贡献者

1. 从个人 fork 提交 PR 后，请在 PR 里留言联系内部人员或仓库维护者，由有写权限的人添加 `run-hygon-ci`，启动 wheel 编译和 HCU 测试。
2. 如果页面显示 **Update branch**，先更新自己的 PR 分支，再联系维护者为新提交重新添加标签。更新前的 CI 结果对应旧提交。
3. 在 **Checks** 中跟进结果，并处理评审意见。Quality Gate、wheel 编译和 HCU 测试都通过且评审批准后，由维护者合入 `main`。

详细步骤见 [DeepGEMM 代码提交流程](doc/deepgemm代码提交流程.md)。

## License

本项目名称：deepgemm-das

上游 DeepGEMM 采用 MIT License，许可证全文见 [LICENSE](LICENSE)。文件中已有的独立许可证与第三方版权声明继续适用，Apache-2.0 全文见 [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)。

Copyright (c) 2025 DeepSeek

Copyright (c) 2026 Hygon Information Technology Co., Ltd.

Modified by Hygon Information Technology Co., Ltd.

海光独立开发的新增代码与原创修改采用 MIT License；已有上游或第三方代码的版权和许可证声明继续适用。各文件已有的独立许可证声明不因本说明而变更。

## Third-Party

依赖、第三方代码、版权声明及来源核对状态见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
