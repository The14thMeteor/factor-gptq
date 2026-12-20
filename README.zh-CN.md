# Factor GPTQ

[English](README.md) · [算法原理](docs/algorithm.md) · [使用说明](docs/usage.md) · [复现实验](benchmarks/README.md)

Factor GPTQ 将 `torch.nn.Linear` 的权重量化为 INT4。校准时，它用 Nyström 低秩近似和对角修正来表示 Hessian 矩阵，保留原矩阵的对角元。

以 Qwen2.5-7B 为例，MLP 下投影层（`down_proj`）有 18,944 个输入特征。用 FP32 保存完整的 Hessian 矩阵，每层需要 1,369 MiB。设 `rank=128` 后，每层的校准统计量只占 18.57 MiB。

## 快速开始

示例可在 CPU 上运行，需要 Python 3.10+ 和 PyTorch 2.5+。在仓库根目录执行以下命令。

```sh
python -m pip install .
python examples/linear.py
```

```python
import torch
from factor_gptq import quantize

torch.manual_seed(7)
layer = torch.nn.Linear(512, 64, bias=False)
x = torch.randn(1024, 512)
q = quantize(layer.weight, x, rank=32)

print(q.packed.shape)  # torch.Size([64, 256])，每字节存两个权重
weight = q.dequantize(layer.weight.dtype)
```

校准时，把 `x` 换成该层的输入激活。可以传入形状为 `[..., in_features]` 的张量，也可以用迭代器分批传入。`quantize` 不会修改原权重。

当 `rank=None` 或 `in_features <= 2 * rank + 1` 时，`quantize` 使用完整的 Hessian 矩阵。

## LLM Compressor 集成

按[集成说明](integrations/llmcompressor/README.md)安装补丁，准备好本地模型和校准文本，每行一条样本。用 [compress.py](examples/compress.py) 导出 `compressed-tensors` 格式的权重。

```sh
python examples/compress.py ./Qwen2.5-7B ./calibration.txt --low-vram --out runs/qwen
```

脚本默认将模型放在 GPU 上，对较宽的线性层使用 Factor GPTQ。加上 `--low-vram` 后，脚本按需将权重从系统内存加载到 GPU，最后在 CPU 上导出模型。加 `--dense` 可切换到常规 GPTQ。低秩近似目前只支持单进程校准。

如果希望由 LLM Compressor 直接导出模型，可以把 `--low-vram` 换成 `--standard-offload`，也可以直接调用 [`oneshot`](integrations/llmcompressor/README.md#recipe-options)。安装两份可选补丁后，校准时用不到的输出层权重留在 CPU 上，保存时也在 CPU 上检查输入嵌入和输出层能否共享权重。用 Factor GPTQ 量化 Qwen2.5-7B 时，[显存分配峰值](docs/results.md#factor-gptq-with-the-standard-pipeline)从 3,240.7 降至 2,206.2 MiB。

上面的 `--low-vram` 示例本身就能达到 2,206.2 MiB。加上[校准补丁](integrations/llmcompressor/README.md#keep-the-output-projection-on-cpu)，还能把 PyTorch 的预留显存峰值从 4,174 降至 3,134 MiB。

## 基准测试

在一张 RTX 5090 上用 LLM Compressor 做 W4A16 量化，组大小为 128。仅 MLP 下投影层使用低秩近似（`rank=128`）。下表列出从加载到导出期间，PyTorch 实际分配的显存峰值。按需加载的两组测试使用 `--low-vram`，未安装上述可选补丁。

| 模型 | 权重加载方式 | 常规 GPTQ | Factor GPTQ |
| --- | --- | ---: | ---: |
| Qwen2.5-7B | 按需加载 | 6,752.5 MiB | 2,206.2 MiB |
| Qwen2.5-7B | 常驻 GPU | 20,879.8 MiB | 16,334.0 MiB |
| Qwen3-4B-Instruct-2507 | 按需加载 | 1,968.6 MiB | 918.6 MiB |
| Qwen3-4B-Instruct-2507 | 常驻 GPU | 9,502.6 MiB | 8,452.5 MiB |

量化 Qwen2.5-7B 时，Factor GPTQ 在两种加载方式下都节省了 **4.44 GiB** 显存。权重常驻 GPU 时，峰值降低了 22%，按需加载时降低了 67%。

按需加载时，常规 GPTQ 的校准和量化耗时为 56.18 秒，Factor GPTQ 为 38.93 秒。让权重常驻 GPU，Factor GPTQ 用时 32.11 秒。耗时均为预热后三次运行的中位数。

按需加载 7B 模型时，Factor GPTQ 的系统内存峰值为 19.61 GiB。我们还在 Windows 上单独测了[进程的专用显存用量](docs/results.md#dedicated-gpu-memory-on-windows)。算上 PyTorch 预留的显存和 CUDA 上下文等开销，常规 GPTQ 最高占用 9,087 MiB，Factor GPTQ 最高占用 4,837 MiB。显存紧张时，可以[给 PyTorch 设置分配上限](integrations/llmcompressor/README.md#limiting-the-cuda-allocator)。

评测困惑度时，`benchmarks/model.py` 默认将整个模型加载到 GPU。加上 [`--offload-eval`](benchmarks/README.md#scoring-with-cpu-offload) 后，脚本逐层加载权重。以 Factor GPTQ 导出的 7B 模型为例，评测时的显存分配峰值从 15.81 GiB 降至 1.43 GiB，耗时从 14.16 秒增加到 34.39 秒。

在 [RTX 3080 10 GB](docs/results.md#rtx-3080) 上按需加载 Qwen2.5-7B，常规 GPTQ 的校准和量化耗时为 94.26 秒，Factor GPTQ 为 40.95 秒。我们用另一个进程占用部分显存，只留 **3,070 MiB**。Factor GPTQ 仍能完成量化和导出，重新加载后跑完了全部 120 个评测窗口。评测进程最多占用 19.85 GiB 系统内存。

用 32 条等长样本校准时（每条 256 个 token），导出的 7 个文件和 73,608 个预测位置的损失都与显存充足时一致。

换用[长度不一的文本](docs/results.md#variable-length-calibration)后，LLM Compressor 根据剩余显存调整了分批方式，导出的权重也随之变化。给 `examples/compress.py` 加上 `--one-module-at-a-time`，每次只量化一个模块，剩余显存为 3,070 和 4,094 MiB 时导出的文件就完全一致了。

运行基准测试时，可以用 `--factor-only` 跳过常规 GPTQ 对照。

```sh
python benchmarks/model.py qwen25-7b --download --low-vram --offload-eval --factor-only --out runs/qwen7b-factor
```

[困惑度评测](docs/results.md#perplexity)以常规 GPTQ 为基准，要求困惑度相对增幅的单侧 95% 置信上限不超过 1%。Qwen2.5-7B、Qwen3-4B、Qwen2.5-0.5B 和 SmolLM2-1.7B 通过了两组测试，Pythia-160m 两组都未通过。

```sh
python -m pip install ".[test,bench]"
python -m pytest -q
python benchmarks/linear.py --device cpu   # 单层基准测试
python benchmarks/replay.py                # 复算最初四个模型的结果
python benchmarks/replay.py --low-vram     # 比较五个模型在两种权重加载方式下的结果
python benchmarks/replay.py --historical   # 五款 GPU 的历史结果（含写回优化）
```
