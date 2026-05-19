# Transformer模型变体实现与比较

本项目实现了一个面向中文古诗文本生成任务的 Transformer 消融实验框架。项目通过逐步替换 Transformer 的关键模块，对比经典 Transformer 与现代类 LLaMA 结构在同一数据集、同一训练流程下的参数量、训练困惑度、训练耗时、显存占用和生成效果。

## 项目目标

- 从零实现一个可配置的自回归 Transformer 语言模型。
- 在中文古诗数据集上训练多个 Transformer 变体。
- 比较不同结构组件对训练效果和资源消耗的影响。
- 保存模型 checkpoint、训练日志、结果汇总和可视化曲线。
- 使用 prompt 进行中文文本生成测试。

## 技术栈

- Python
- PyTorch
- NumPy
- Matplotlib
- JSON / CSV
- Git

## 项目结构

```text
.
├── data.json                 # 中文古诗训练数据
├── test.py                   # Transformer 消融实验主程序
├── sanmen.py                 # 三门问题 Tkinter 模拟程序，独立练习文件
├── checkpoints/              # 模型权重输出目录，默认不纳入 Git
├── results/                  # 实验结果输出目录，默认不纳入 Git
└── README.md                 # 项目说明文档
```

## 核心功能

### 1. 数据读取与预处理

`test.py` 支持从 `data.json` 中读取古诗文本，兼容以下常见字段：

- `paragraphs`
- `content`
- `text`
- `data`
- `items`

项目内置了一个简单中文 tokenizer：

- 中文字符按单字切分。
- 英文和数字按连续串保留。
- 自动加入 `<pad>`、`<unk>`、`<bos>`、`<eos>` 特殊 token。

### 2. 自回归语言模型训练

项目将文本构造成 next-token prediction 任务：

- 输入：当前 token 序列
- 目标：下一个 token 序列

模型训练使用：

- `AdamW` 优化器
- 交叉熵损失
- padding mask
- causal mask
- 梯度裁剪
- CUDA / CPU 自动选择

### 3. Transformer 组件实现

项目手动实现并封装了多个 Transformer 关键组件：

- Token Embedding
- Sinusoidal Positional Encoding
- RoPE 旋转位置编码
- LayerNorm
- RMSNorm
- Causal Self-Attention
- PyTorch SDPA Attention
- FFN
- SwiGLU
- Pre-LN / Post-LN Transformer Block
- Weight Tying

### 4. 多模型变体消融实验

项目定义了 8 个模型变体，用于逐步比较不同现代组件的影响：

| 变体 | 主要结构 |
| --- | --- |
| `V0_BaseClassic` | Post-LN + LayerNorm + Sinusoidal PE + FFN + 手写 Attention |
| `V1_PreLN` | Pre-LN + LayerNorm |
| `V2_PreRMS` | Pre-LN + RMSNorm |
| `V3_RoPE` | RMSNorm + RoPE |
| `V4_SwiGLU` | RoPE + SwiGLU |
| `V5_SDPA` | SwiGLU + PyTorch SDPA |
| `V6_ModernLLaMA` | 类 LLaMA：SDPA + RoPE + RMSNorm + SwiGLU + Weight Tying + 无 Embedding Scale |
| `V6a_ModernNoTying` | 现代组件齐全，但不启用 Weight Tying，保留 Embedding Scale |

### 5. 文本生成测试

训练完成后，项目会使用以下 prompt 进行生成测试：

```text
春
月
山
风
```

其中 `风` 会在生成测试阶段按词表情况做最小简繁映射，以适配繁体训练数据。

### 6. 实验结果保存

默认输出目录为 `results/`，包含：

- `results_summary.json`：各模型参数量、训练困惑度、耗时、显存、生成样例
- `curves.json`：训练 loss / PPL 曲线数据
- `loss_curves.png`：训练 loss 曲线图
- `ppl_curves.png`：训练 PPL 曲线图
- `step_log.csv`：按 step 记录的 loss / PPL 日志

模型权重默认保存到 `checkpoints/`。

## 快速开始

安装依赖：

```bash
pip install torch numpy matplotlib
```

运行完整训练与比较：

```bash
python test.py --data data.json --epochs 30 --max_len 128 --batch_size 8
```

只加载或初始化模型并进行生成测试：

```bash
python test.py --data data.json --no_train
```

常用参数：

```text
--data              数据文件路径，默认 data.json
--max_lines         最多读取文本数量，默认 20000
--max_len           最大序列长度，默认 128
--epochs            训练轮数，默认 30
--batch_size        batch size，默认 8
--lr                学习率，默认 2e-4
--wd                weight decay，默认 0.01
--out_dir           结果输出目录，默认 results
--no_plot           不生成 PNG 曲线图
--step_log_every    每隔多少 step 记录一次日志，默认 50
```

## 当前实验结论简述

根据已有 `results_summary.json`，在当前数据与训练配置下：

- `V5_SDPA`、`V4_SwiGLU`、`V6a_ModernNoTying` 的训练 PPL 较低。
- RoPE、SwiGLU 和 SDPA 对实验表现有明显帮助。
- `V6_ModernLLaMA` 在当前小规模配置下 PPL 较高，说明 weight tying 与去除 embedding scale 的组合可能需要进一步调参，不能简单认为类 LLaMA 配置一定在小实验中最优。

## 说明

`checkpoints/` 和 `results/` 属于训练生成产物，体积可能较大，已在 `.gitignore` 中默认忽略。需要复现实验时，可以重新运行 `test.py` 生成对应输出。
