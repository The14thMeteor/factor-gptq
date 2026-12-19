"""Streaming GPTQ for linear weights. Only PyTorch is required."""

from .quantize import QuantizedWeight, quantize

__all__ = ["QuantizedWeight", "quantize"]
