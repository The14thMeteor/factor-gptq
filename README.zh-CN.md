# Factor GPTQ

[English](README.md) · [算法推导](docs/algorithm.md) · [Python 接口](docs/usage.md) · [测试结果](docs/results.md)

Factor GPTQ 用更少的显存把线性层的权重量化为 INT4。常规 GPTQ 要保存完整的 Hessian 矩阵。输入维度翻一倍，存储开销就变成原来的四倍。以 Qwen2.5-7B 为例，一个 MLP 下投影层（`down_proj`）有 18,944 个输入特征，光是用 FP32 存下这份矩阵就要 1,369 MiB。

Factor GPTQ 在校准时保留 Hessian 的对角元，通过随机投影构造 [Nyström 低秩近似](docs/algorithm.md)。设 `rank=128` 时，同一层的校准统计量只占 **18.57 MiB**。省下的是量化过程中的显存。导出的 W4A16 权重格式和常规 GPTQ 相同。

## 单层量化

[示例](examples/linear.py)可在 CPU 上运行，需要 Python 3.10+ 和 PyTorch 2.5+。在仓库根目录安装即可。

```sh
python -m pip install .
```

```python
import torch
from factor_gptq import quantize

torch.manual_seed(7)
layer = torch.nn.Linear(512, 64, bias=False)
x = torch.randn(1024, 512)
q = quantize(layer.weight, x, rank=32)

print(q.packed.shape)  # torch.Size([64, 256])，每字节存两个 INT4 权重
weight = q.dequantize(layer.weight.dtype)
```

量化已有模型时，把 `x` 换成这一层的输入激活。可以一次传入整个张量，也可以用迭代器分批传入。`quantize` 只读一遍校准数据，不会修改原权重。传入 `rank=None` 可使用常规 GPTQ。当 `in_features <= 2 * rank + 1` 时，低秩近似不再节省存储空间，程序会自动使用完整的 Hessian 矩阵。

## 量化完整模型

按[集成说明](integrations/llmcompressor/README.md)安装 LLM Compressor 补丁。给[导出脚本](examples/compress.py)传入本地模型目录和校准文本文件，每行一条样本。

```sh
python examples/compress.py ./Qwen2.5-7B ./calibration.txt --low-vram --out runs/qwen
```

`--low-vram` 让暂时用不到的权重留在系统内存里，最后在 CPU 上导出 `compressed-tensors` 格式的模型。去掉这个选项，权重就常驻 GPU。加上 `--dense` 可用常规 GPTQ 做对照。低秩近似目前只支持单进程校准，适用于 `torch.nn.Linear` 层。

[缩放因子重拟合](docs/results.md#scale-refitting)默认关闭。加上 `--refit-scales`，或在 Python 中设置 `refit_scales=True`，即可在每层量化后固定该层的 INT4 编码，重新拟合各组的缩放因子。Qwen2.5-7B 开启后，两组 WikiText-2 文本的困惑度都降了，但在 LAMBADA 的 4,858 道末词补全题中少答对 18 道。准确率变化的 95% 置信区间包含零。

## 显存占用与困惑度

下表列出 PyTorch 从加载到导出期间的显存分配峰值。测试使用一张 RTX 5090。两种方法都使用 W4A16，每 128 个权重一组。Factor GPTQ 只在 MLP 下投影层使用秩为 128 的近似。

| 模型 | 权重加载方式 | 常规 GPTQ | Factor GPTQ |
| --- | --- | ---: | ---: |
| Qwen2.5-7B | 按需加载 | 6,752.5 MiB | 2,206.2 MiB |
| Qwen2.5-7B | 常驻 GPU | 20,879.8 MiB | 16,334.0 MiB |
| Qwen3-4B-Instruct-2507 | 按需加载 | 1,968.6 MiB | 918.6 MiB |
| Qwen3-4B-Instruct-2507 | 常驻 GPU | 9,502.6 MiB | 8,452.5 MiB |

量化 Qwen2.5-7B 时，两种加载方式都省了 **4.44 GiB** 显存。按需加载时，校准和量化用时从 56.18 秒缩短到 38.93 秒，取预热后三次运行的中位数。Factor GPTQ 的系统内存占用峰值为 19.61 GiB。

CUDA 上下文和分配器缓存还会占用额外显存。我们在一张 [RTX 3080 10 GB](docs/results.md#rtx-3080) 上用另一个进程占住部分显存，只留 **3,070 MiB** 可用。按需加载权重后，Qwen2.5-7B 能完成量化和导出，重新加载后跑完了全部 120 个评测窗口。[校准文本长短不一](docs/results.md#variable-length-calibration)时，可加 `--one-module-at-a-time`，避免剩余显存影响分批方式。

五个模型中有四个在两组 WikiText-2 文本上都通过了[困惑度测试](docs/results.md#perplexity)。[Pythia-160m](docs/results.md#pythia-160m) 的困惑度比常规 GPTQ 分别高了 0.67% 和 1.17%。两组增幅的单侧 95% 置信上限分别为 2.54% 和 2.28%，都没能确认增幅在 1% 以内。

## 复现结果

```sh
python -m pip install ".[test,bench]"
python -m pytest -q
python benchmarks/replay.py --low-vram
```

`replay.py` 在 CPU 上复算仓库里保存的结果。要重新量化和评测模型，见[复现说明](benchmarks/README.md)。显存不足时，可以[逐层加载权重评测](benchmarks/README.md#scoring-with-cpu-offload)，也可以加 `--factor-only` 跳过常规 GPTQ 对照。

## 许可证

本项目的原创代码采用 [MIT 许可证](LICENSE)。来自 LLM Compressor 的代码以及测试用的模型和数据集各自沿用[原有许可条款](docs/provenance.md#licensing)。
