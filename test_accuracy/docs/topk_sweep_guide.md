# Group Top-K 超参数搜索测试指南

本文档介绍如何使用 `test_topk_sweep.py` 脚本测试不同 k 值对 GLM4 和 Qwen-MoE 模型的影响。

## 概述

Group Top-K 是一种离群点分离方法，在每个 group 内选择 top-k 个最大值作为离群点，保留为 FP16 精度，其余值进行低精度量化。

### 两阶段量化架构

- **第一阶段 (Stage1)**: `INT8_Mix_Group` - 对 `target_layers[0]` 层的 hidden states 进行 INT8 混合精度分组量化
- **第二阶段 (Stage2)**: `INTx_Delta_Mix_Group` - 对 delta（差值）进行 INTx 混合精度分组量化

**两个阶段都使用 Group Top-K 进行离群值判断，且共享同一个 k 值。**

### 测试指标

超参数 k 的选择直接影响：

- **PPL (困惑度)**: k 越大，保留的高精度值越多，PPL 通常越低（越好）
- **传输大小**: k 越大，需要传输的离群点数据越多，传输大小越大
- **通信时延**: 基于传输大小和带宽计算，支持多种带宽配置（1.0G, 5.0G, 10.0G）
- **计算时间**: 分阶段统计离群提取、量化、反量化的时间
- **Accuracy**: 在特定任务上的准确率

## 文件结构

```
llm_test_frame-main/
├── test_topk_sweep.py          # 主测试脚本
├── analyze_topk_results.py     # 结果分析和可视化脚本
├── output/
│   └── topk_sweep/             # 测试结果输出目录
│       ├── glm4_topk_sweep_*.json
│       ├── qwen_moe_topk_sweep_*.json
│       └── ...
└── module/
    ├── engine.py               # 推理引擎（OUTLIER_METHOD="group_topk"）
    └── edit_tools.py           # 量化工具（包含 Group Top-K 实现）
```

## 使用方法

### 基本用法

```bash
# 测试 GLM4 模型（默认 INT4 量化，k=1,2,4,7,8,12,16,24,32）
python test_topk_sweep.py --model glm

# 测试 Qwen-MoE 模型
python test_topk_sweep.py --model qwen_moe

# 同时测试两个模型
python test_topk_sweep.py --model both
```

### 自定义 k 值范围

```bash
# 只测试特定的 k 值
python test_topk_sweep.py --model glm --k_values 1 2 3 4 5 6 7 8 9

# 细粒度测试
python test_topk_sweep.py --model both --k_values 1 2 3 4 5 6 7 8 9
```

### 指定测试类型

```bash
# 只测试 PPL 和时间指标
python test_topk_sweep.py --model glm --k_values 1 2 3 4 5 6 7 8 9 --test_types ppl timing

# 只测试传输大小和通信时延
python test_topk_sweep.py --model glm --test_types size
```

### 测试不同量化位宽

```bash
# 使用 INT2 量化（第二阶段）
python test_topk_sweep.py --model glm --quant_bits 2

# 使用 INT8 量化（第二阶段）
python test_topk_sweep.py --model glm --quant_bits 8

# 对比多种量化位宽
python test_topk_sweep.py --model glm --multi_bits --quant_bits 2 4 8
```

### 包含 Accuracy 测试

```bash
# 添加 Accuracy 测试（使用 LongChat 数据集，较耗时）
python test_topk_sweep.py --model glm --with_accuracy
```

### 完整参数说明

```
参数说明:
  --model {glm,qwen_moe,both}  要测试的模型
  --k_values K [K ...]         要测试的 k 值列表 (默认: 1 2 4 7 8 12 16 24 32)
  --quant_bits BITS [BITS ...] 量化位宽 (默认: 4)
  --multi_bits                 是否对多个量化位宽进行对比测试
  --with_accuracy              是否运行 accuracy 测试
  --test_types TYPE [TYPE ...] 测试类型 (ppl, size, timing, accuracy)
```

## 输出指标说明

### 传输大小和通信时延

| 指标 | 说明 |
|------|------|
| Stage1 Size | 第一阶段（INT8_Mix_Group）量化后的传输大小 |
| Stage2 Size | 第二阶段（Delta_Mix_Group）量化后的传输大小 |
| Total Size | 两阶段传输大小之和 |
| Lat@1.0G (s) | 在 1.0 Gbps 带宽下的通信时延 |
| Lat@5.0G (s) | 在 5.0 Gbps 带宽下的通信时延 |
| Lat@10.0G (s) | 在 10.0 Gbps 带宽下的通信时延 |

### 计算时间（分阶段）

| 指标 | 说明 |
|------|------|
| S1-Outlier | 第一阶段离群点提取时间 (ms) |
| S1-Quant | 第一阶段量化时间 (ms) |
| S1-Dequant | 第一阶段反量化时间 (ms) |
| S1-Total | 第一阶段总计算时间 (ms) |
| S2-Outlier | 第二阶段离群点提取时间 (ms) |
| S2-Quant | 第二阶段量化时间 (ms) |
| S2-Dequant | 第二阶段反量化时间 (ms) |
| S2-Total | 第二阶段总计算时间 (ms) |
| Total | 两阶段总计算时间 (ms) |

## 示例输出

### 表1: PPL & Accuracy
```
+-------+---------+----------+
| k值   | PPL     | Accuracy |
+-------+---------+----------+
| 1     | 12.3456 | N/A      |
| 2     | 11.8765 | N/A      |
| ...   | ...     | ...      |
+-------+---------+----------+
```

### 表2: Transfer Size & Latency
```
+-------+-------------+-------------+------------+---------------+---------------+----------------+
| k值   | Stage1 Size | Stage2 Size | Total Size | Lat@1.0G (s)  | Lat@5.0G (s)  | Lat@10.0G (s)  |
+-------+-------------+-------------+------------+---------------+---------------+----------------+
| 1     | 1.23 MB     | 0.56 MB     | 1.79 MB    | 0.014320      | 0.002864      | 0.001432       |
| 2     | 1.34 MB     | 0.67 MB     | 2.01 MB    | 0.016080      | 0.003216      | 0.001608       |
| ...   | ...         | ...         | ...        | ...           | ...           | ...            |
+-------+-------------+-------------+------------+---------------+---------------+----------------+
```

### 表3: Compute Time (ms)
```
+-------+------------+----------+------------+----------+------------+----------+------------+----------+--------+
| k值   | S1-Outlier | S1-Quant | S1-Dequant | S1-Total | S2-Outlier | S2-Quant | S2-Dequant | S2-Total | Total  |
+-------+------------+----------+------------+----------+------------+----------+------------+----------+--------+
| 1     | 1.23       | 2.34     | 1.56       | 5.13     | 1.45       | 2.56     | 1.78       | 5.79     | 10.92  |
| 2     | 1.34       | 2.45     | 1.67       | 5.46     | 1.56       | 2.67     | 1.89       | 6.12     | 11.58  |
| ...   | ...        | ...      | ...        | ...      | ...        | ...      | ...        | ...      | ...    |
+-------+------------+----------+------------+----------+------------+----------+------------+----------+--------+
```

## 配置修改

### 修改模型路径

编辑 `test_topk_sweep.py` 中的 CONFIG 字典：

```python
CONFIG = {
    "glm": {
        "model_path": "/your/path/to/glm-4-9b-chat-1m",
        "target_layers": [4, 34],
        ...
    },
    ...
}
```

### 修改带宽配置

```python
# 通信带宽配置 (Gbps)
BANDWIDTH_LIST = [1.0, 5.0, 10.0]  # 可以修改为其他值
```

### 修改默认 k 值范围

```python
DEFAULT_K_VALUES = [1, 2, 4, 7, 8, 12, 16, 24, 32]
```

## 注意事项

1. **两阶段共用 k 值**: 修改 k 值会同时影响第一阶段和第二阶段的离群点判断
2. **离群点方法**: 确保 `engine.edit_tools.outlier_method = "group_topk"`
3. **内存需求**: 测试需要加载完整模型，确保有足够的 GPU 显存
4. **测试时间**: 完整测试可能需要数小时

## 依赖安装

```bash
pip install tabulate matplotlib numpy datasets transformers safetensors
```
