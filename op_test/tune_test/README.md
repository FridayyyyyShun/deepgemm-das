## 说明

该文件夹用于生成 DeepGEMM GROUPED GEEM 算子在不同架构，不同量化方式，不同输入大小下的最佳底层内核实现，输出整数 mode 表示最佳内核。

#### tune脚本调用

`tune_xxxx.py`脚本用于生成最佳实现表

```bash
python3 tune_xxxx.py
```

最佳实现表由json文件表示，包括：

- `XXXX_Ee_Nn_Kk.json`
- `XXXX_Nn_Kk.json`
- `XXXX_DEFAULT.json`

表中数据如下所示：

```json
{
    "configs": {
        "16": {
            "MODE": 1161
        },
        "32": {
            "MODE": 1322
        },
        "128": {
            "MODE": 1642
        },
        "2048": {
            "MODE": 1644
        }
    }
}
```

最佳实现表生成逻辑

- `XXXX_Ee_Nn_Kk.json`实验测试内核对比产生

- `XXXX_Nn_Kk.json` 提炼`XXXX_Ee_Nn_Kk.json`取众数
- `XXXX_DEFAULT.json`提炼`XXXX_Nn_Kk.json`取众数

内核查找逻辑：

- 算子输入 `e` 、`m`、 `k`、`expected_m` 进行查找
- 算子查找路径：`XXX_Ee_Nn_Kk.json` →（无命中 fallback）→ `XXX_Nn_Kk.json` →（无命中 fallback）→ `XXX_DEFAULT.json`
- 算子接口会选择第一个大于 `expected_m` 的键值对应的内核编号 `MODE`。

#### 算子侧改动

在调用C++算子前最后一层python层，要求按照当前架构、硬件CU数量（可能）、矩阵形状大小进行内核mode选择, 调用`deepgemm/configs/xx.py` 中方法 `select_xxxx_masked_mode` 进行选择。

## TODO
