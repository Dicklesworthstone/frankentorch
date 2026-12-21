"""Functional neural-network operators backed by FrankenTorch Rust kernels."""

from __future__ import annotations

from typing import Any, Sequence

from frankentorch import _frankentorch as _C
from frankentorch._frankentorch import Tensor


def linear(input: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    return _C.functional_linear(input, weight, bias)


def relu(input: Tensor, inplace: bool = False) -> Tensor:
    return _C.functional_relu(input, bool(inplace))


def tanh(input: Tensor) -> Tensor:
    return _C.functional_tanh(input)


def sigmoid(input: Tensor) -> Tensor:
    return _C.functional_sigmoid(input)


def gelu(input: Tensor, approximate: str = "none") -> Tensor:
    return _C.functional_gelu(input, approximate)


def softmax(input: Tensor, dim: int | None = None, dtype: Any = None) -> Tensor:
    if dim is None:
        raise ValueError("softmax requires explicit dim argument")
    return _C.functional_softmax(input, int(dim), dtype=dtype)


def log_softmax(input: Tensor, dim: int | None = None, dtype: Any = None) -> Tensor:
    if dim is None:
        raise ValueError("log_softmax requires explicit dim argument")
    return _C.functional_log_softmax(input, int(dim), dtype=dtype)


def layer_norm(
    input: Tensor,
    normalized_shape: int | Sequence[int],
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    eps: float = 1e-5,
) -> Tensor:
    shape_list = [int(normalized_shape)] if isinstance(normalized_shape, int) else [int(d) for d in normalized_shape]
    return _C.functional_layer_norm(input, shape_list, weight, bias, float(eps))


def mse_loss(input: Tensor, target: Tensor, reduction: str = "mean") -> Tensor:
    return _C.functional_mse_loss(input, target, reduction=reduction)


def cross_entropy(
    input: Tensor,
    target: Tensor,
    weight: Tensor | None = None,
    ignore_index: int = -100,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> Tensor:
    return _C.functional_cross_entropy(
        input,
        target,
        weight=weight,
        ignore_index=int(ignore_index),
        reduction=reduction,
        label_smoothing=float(label_smoothing),
    )


def __getattr__(name: str) -> Any:
    if (name.startswith("__") and name.endswith("__")) or name.startswith("_pytest"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    raise NotImplementedError(
        f"frankentorch.nn.functional.{name} is not implemented in the declared FrankenTorch Python adapter subset "
        "(strict native Rust mode; no silent fallback)"
    )
