# Factor GPTQ

[English](README.md) · [算法原理](docs/algorithm.md) · [使用说明](docs/usage.md) · [复现实验](benchmarks/README.md)

Factor GPTQ 将 `torch.nn.Linear` 的权重量化为 INT4。为节省校准时的显存，它对每层的 Hessian 矩阵做 Nyström 低秩近似，同时保留原矩阵的对角元。

Qwen3-4B 的 MLP 下投影层（`down_proj`）有 9,728 个输入特征。用 FP32 保存完整的 Hessian 矩阵，每层需要 361 MiB。使用 Factor GPTQ（`rank=128`）时，每层的校准统计量只占 9.54 MiB。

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
python examples/compress.py ./Qwen3-4B ./calibration.txt --low-vram --out runs/qwen
```

`--low-vram` 让暂时用不到的权重留在系统内存中，导出时也无需把权重搬回 GPU。省略这个参数则将整个模型放在 GPU 上。脚本默认对较宽的线性层使用 Factor GPTQ，加 `--dense` 可切换到常规 GPTQ。低秩近似目前只支持单进程校准。

## 基准测试

在 RTX 5090 上用 LLM Compressor 量化 Qwen3-4B-Instruct-2507（W4A16，组大小 128）。参与量化的 252 个线性层中，仅 36 个 `down_proj` 层使用了低秩近似（`rank=128`）。

| 转换期间的峰值显存 | 常规 GPTQ | Factor GPTQ |
| --- | ---: | ---: |
| 权重常驻 GPU | 9,502.6 MiB | 8,452.5 MiB |
| 按需加载权重（`--low-vram`） | 1,968.6 MiB | 918.6 MiB |

同样按需加载权重时，Factor GPTQ 比常规 GPTQ 少用 53% 的峰值显存。表中统计的是 PyTorch 实际分配的显存。在峰值为 918.6 MiB 的这组实验中，PyTorch 最多预留了 2,080 MiB 显存，进程最多占用约 12 GiB 系统内存。详见[耗时和内存统计](docs/results.md)。

[困惑度评测](docs/results.md)以常规 GPTQ 为基准，要求困惑度相对增幅的单侧 95% 置信上限不超过 1%。Qwen3-4B、Qwen2.5-0.5B 和 SmolLM2-1.7B 通过了两组测试，Pythia-160m 两组都未通过。

```sh
python -m pip install ".[test,bench]"
python -m pytest -q
python benchmarks/linear.py --device cpu   # 单层基准测试
python benchmarks/replay.py                # 用已有数据重算四个模型的结果
python benchmarks/replay.py --low-vram     # 比较权重常驻 GPU 和按需加载的结果
python benchmarks/replay.py --historical   # 五款 GPU 的历史结果（含写回优化）
```
