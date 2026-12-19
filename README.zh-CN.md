# Factor GPTQ

[English](README.md) · [算法推导](docs/algorithm.md) · [复现实验](benchmarks/README.md) · [LLM Compressor 集成](integrations/llmcompressor/README.md)

Factor GPTQ 面向输入很宽的线性层。校准时保留每个输入特征的平方和，再用低秩矩阵近似特征之间的相关性。以 Qwen3-4B 的 MLP 下投影为例，输入宽度为 9,728，秩为 128，单层校准统计量从 361 MiB 减到 9.54 MiB。整模实测还要计入权重、激活和求解过程的临时空间。

## 先试一层

在装有 PyTorch 的 Python 3.10 或更高版本环境里，从仓库根目录运行以下命令。无需模型或数据集。

```sh
python -m pip install .
python examples/linear.py
```

```python
import torch
from factor_gptq import quantize

layer = torch.nn.Linear(512, 64, bias=False)
batches = (torch.randn(128, 512) for _ in range(8))
q = quantize(layer.weight, batches, rank=32, seed=7)
print(q.packed.shape, q.scales.shape, q.used_rtn)
weight = q.dequantize(layer.weight.dtype)
```

- `batches` 可以换成形状为 `[..., 输入宽度]` 的张量。校准只遍历一遍。有填充时先用 `x[mask.bool()]` 选出有效行。
- 设置 `rank=None` 可以在同一量化网格上做稠密对照。若输入宽度不超过 `2 * rank + 1`，自动使用稠密算法。默认组宽和块宽都是 128，阻尼为 0.01。
- `q.packed` 每字节存两个有符号 4 位整数。原权重保持不变。`q.used_rtn` 表示是否退回普通舍入。保存、回读与尾组处理见[使用说明](docs/usage.md)。
- 量化整模时，按[集成说明](integrations/llmcompressor/README.md)给 LLM Compressor 打补丁。它沿用上游的观察器、计算内核和模型格式。支持单进程 Linear 校准。

## 看实测结果

在 RTX 5090 上用 Qwen3-4B 复跑，252 个线性层中只近似 36 个 MLP 下投影层。转换峰值从 9,502.6 降到 8,452.5 MiB。三轮热缓存的校准量化中位数从 33.59 降到 29.79 秒，其中一轮稠密版更快。这里测的是离线转换，不能据此推算推理速度。

四个模型中，Qwen3-4B、Qwen2.5-0.5B 和 SmolLM2-1.7B 在两组文章上都满足预设的 1% 困惑度容差。Pythia-160m 两组都没通过。换模型要重测。[原始轮次和限制](docs/results.md)

```sh
python -m pip install ".[test,bench]"
python -m pytest -q
python benchmarks/linear.py --device cpu
python benchmarks/replay.py
python benchmarks/replay.py --historical
```

倒数第二条命令复核当前补丁的四模型结果。最后一条复核历史五卡实验，那一版同时包含旧写回优化。两份报告分别保留，显存收益不能相加。
