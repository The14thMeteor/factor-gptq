# Factor GPTQ

[English](README.md) · [算法推导](docs/algorithm.md) · [Python API](docs/usage.md) · [LLM Compressor 集成](integrations/llmcompressor/README.md) · [测试结果](docs/results.md)

Factor GPTQ 是一个基于 PyTorch 的 INT4 权重量化库，适用于输入维度较大的线性层。
它采用[带对角校正的 Nyström 近似](docs/algorithm.md)代替完整的 Hessian 矩阵，降低量化阶段的显存占用。

在 RTX 5090 上量化 Qwen2.5-7B 时，Factor GPTQ 的[峰值显存占用](#基准测试)比常规 GPTQ 低 **4.44 GiB**。

## 安装

Factor GPTQ 依赖 Python 3.10+ 和 PyTorch 2.5+，可在仓库根目录安装。

```sh
python -m pip install .
```

## 单层量化

`quantize` 根据线性层的权重和输入激活生成 `QuantizedWeight` 对象，不修改原始权重。
以下示例可在 CPU 上运行。

```python
import torch
from factor_gptq import quantize

torch.manual_seed(7)
layer = torch.nn.Linear(512, 64, bias=False)
x = torch.randn(1024, 512)
q = quantize(layer.weight, x, rank=32)

# 每个字节存储两个 INT4 权重
print(q.packed.shape)  # torch.Size([64, 256])
weight = q.dequantize(layer.weight.dtype)
```

- `x` 为该层的输入激活，可以是单个张量或[按批次生成张量的迭代器](examples/linear.py)。`quantize` 仅遍历一次校准数据。
- `rank` 指定随机投影的维度，默认为 `128`。当 `rank=None` 或 `in_features <= 2 * rank + 1` 时，使用常规 GPTQ。

Qwen2.5-7B 的 MLP 下投影层（`down_proj`）有 18,944 个输入特征。
以 FP32 存储校准统计量时，常规 GPTQ 每层占用 1,369 MiB，Factor GPTQ（`rank=128`）每层占用 **18.57 MiB**。

## 模型量化与导出

模型量化需要安装 [LLM Compressor 补丁](integrations/llmcompressor/README.md)，并使用支持 BF16 的 CUDA GPU。
当前仅支持单进程校准。

[导出脚本](examples/compress.py)读取本地模型和校准文本（UTF-8 编码，每行一个样本）。
请为 `--out` 指定一个尚未创建的目录。

```sh
python examples/compress.py ./Qwen2.5-7B ./calibration.txt --low-vram --out runs/qwen
```

脚本对输出层以外的 `torch.nn.Linear` 层采用 W4A16 量化（4 位权重、16 位激活）。
Factor GPTQ 和常规 GPTQ 的导出格式均为 `compressed-tensors`。

| 参数 | 说明 |
| --- | --- |
| `--low-vram` | 按需将权重从 CPU 加载到 GPU，并在 CPU 上导出模型。默认情况下，权重常驻 GPU。 |
| `--dense` | 使用常规 GPTQ，保留完整的 Hessian 矩阵。 |
| `--one-module-at-a-time` | 每批仅量化一个线性层，避免可用显存影响[批次划分](docs/results.md#variable-length-calibration)。 |
| `--refit-scales` | 固定当前层的 INT4 编码，重新拟合各组的缩放因子。默认关闭，可在 Python 中设置 [`refit_scales=True`](docs/usage.md#refitting-group-scales) 启用。 |

## 基准测试

### 显存占用与量化时间

测试使用单张 RTX 5090。两种方法均采用 W4A16 量化，每组包含 128 个权重。
Factor GPTQ 仅对 `down_proj` 层使用低秩近似（`rank=128`）。

下表列出从加载模型到导出权重期间 PyTorch 的显存分配峰值，不含分配器缓存和 CUDA 上下文占用的显存。

| 模型 | 权重加载方式 | 常规 GPTQ | Factor GPTQ |
| --- | --- | ---: | ---: |
| Qwen2.5-7B | 按需加载 | 6,752.5 MiB | 2,206.2 MiB |
| Qwen2.5-7B | 常驻 GPU | 20,879.8 MiB | 16,334.0 MiB |
| Qwen3-4B-Instruct-2507 | 按需加载 | 1,968.6 MiB | 918.6 MiB |
| Qwen3-4B-Instruct-2507 | 常驻 GPU | 9,502.6 MiB | 8,452.5 MiB |

按需加载 Qwen2.5-7B 权重时，校准和量化的总耗时从 56.18 秒缩短至 38.93 秒（预热后三次运行的中位数）。
Factor GPTQ 的系统内存占用峰值为 19.61 GiB。

在 [RTX 3080 10 GB](docs/results.md#rtx-3080) 上，独立进程将初始可用显存降至 **3,070 MiB**。
Factor GPTQ 按需加载权重，完成了 Qwen2.5-7B 的量化和导出。重新加载模型后，评测覆盖全部 120 个文本窗口。

### 困惑度与末词预测

[WikiText-2 评测](docs/results.md#perplexity)以常规 GPTQ 为基准，要求困惑度相对增幅的单侧 95% 置信上限不超过 1%。
5 个模型中有 4 个在两组数据上均达到这一标准。[Pythia-160m](docs/results.md#pythia-160m) 的困惑度分别上升 0.67% 和 1.17%，对应的置信上限为 2.54% 和 2.28%。

对 Qwen2.5-7B [重新拟合缩放因子](docs/results.md#scale-refitting)后，两组 WikiText-2 数据上的困惑度均下降。
LAMBADA 验证集上的末词预测准确率变化为 −0.37 个百分点（95% 置信区间为 −1.09 至 +0.33 个百分点）。

### 复现方法

```sh
python -m pip install ".[test,bench]"
python -m pytest -q
python benchmarks/replay.py --low-vram
```

`replay.py` 根据仓库中的原始记录在 CPU 上重新计算统计指标。完整的量化和评测流程见[基准测试说明](benchmarks/README.md)。
显存不足时，可在评测阶段[逐层加载权重](benchmarks/README.md#scoring-with-cpu-offload)，或使用 `--factor-only` 跳过常规 GPTQ 对照。

## 许可证

本项目的原创代码采用 [MIT 许可证](LICENSE)。LLM Compressor 的代码、测试模型及数据集均沿用[各自的许可条款](docs/provenance.md#licensing)。
