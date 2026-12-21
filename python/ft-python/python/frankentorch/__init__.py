"""FrankenTorch optional Python adapter backed by native Rust CPU kernels, autograd, and optimizers.

Drop-in compatible with `import frankentorch as torch` for the declared CPU tensor,
module, autograd, and optimizer subset, with zero dependency on PyTorch or NumPy and
zero coupling back into `ft-kernel-cpu`.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

from frankentorch import _frankentorch as _C
from frankentorch import autograd as autograd
from frankentorch import nn as nn
from frankentorch import optim as optim
from frankentorch._frankentorch import (
    GradFn,
    Tensor,
    UntypedStorage,
    add,
    addmm,
    arange,
    bfloat16,
    bool,
    cat,
    clamp,
    div,
    double,
    dtype,
    empty,
    exp,
    float,
    float16,
    float32,
    float64,
    full,
    half,
    int,
    int32,
    int64,
    log,
    long,
    manual_seed,
    matmul,
    mm,
    mul,
    neg,
    ones,
    promote_types,
    rand,
    randn,
    sqrt,
    stack,
    sub,
    tensor,
    zeros,
)
from frankentorch.autograd import enable_grad, is_grad_enabled, no_grad, set_grad_enabled

__version__ = "0.1.0"


def get_default_dtype() -> dtype:
    return _C.get_default_dtype_fn()


def set_default_dtype(d: dtype) -> None:
    _C.set_default_dtype_fn(d)


def pow(input: Tensor, exponent: Any) -> Tensor:
    return input.pow(exponent)


def sum(input: Tensor, dim: int | Sequence[int] | None = None, keepdim: bool = False, *, dtype: Any = None) -> Tensor:
    return input.sum(dim=dim, keepdim=keepdim, dtype=dtype)


def mean(input: Tensor, dim: int | Sequence[int] | None = None, keepdim: bool = False, *, dtype: Any = None) -> Tensor:
    return input.mean(dim=dim, keepdim=keepdim, dtype=dtype)


def relu(input: Tensor) -> Tensor:
    return input.relu()


def tanh(input: Tensor) -> Tensor:
    return input.tanh()


def sigmoid(input: Tensor) -> Tensor:
    return input.sigmoid()


def gelu(input: Tensor, approximate: str = "none") -> Tensor:
    return input.gelu(approximate=approximate)


def softmax(input: Tensor, dim: int, dtype: Any = None) -> Tensor:
    return input.softmax(dim, dtype=dtype)


def log_softmax(input: Tensor, dim: int, dtype: Any = None) -> Tensor:
    return input.log_softmax(dim, dtype=dtype)


def transpose(input: Tensor, dim0: int, dim1: int) -> Tensor:
    return input.transpose(dim0, dim1)


def narrow(input: Tensor, dim: int, start: int, length: int) -> Tensor:
    return input.narrow(dim, start, length)


def squeeze(input: Tensor, dim: int | None = None) -> Tensor:
    return input.squeeze(dim)


def unsqueeze(input: Tensor, dim: int) -> Tensor:
    return input.unsqueeze(dim)


def as_strided(input: Tensor, size: Sequence[int], stride: Sequence[int], storage_offset: int | None = None) -> Tensor:
    return input.as_strided(list(size), list(stride), storage_offset)


def equal(input: Tensor, other: Tensor) -> builtins_bool:
    return input.equal(other)


def _flatten(v: Any) -> list[Any]:
    if isinstance(v, list):
        out: list[Any] = []
        for x in v:
            out.extend(_flatten(x))
        return out
    return [v]


builtins_bool = __builtins__["bool"] if isinstance(__builtins__, dict) else __builtins__.bool


def allclose(
    input: Tensor,
    other: Tensor,
    rtol: float = 1e-5,
    atol: float = 1e-8,
    equal_nan: builtins_bool = False,
) -> builtins_bool:
    if input.shape != other.shape:
        raise RuntimeError(f"allclose shape mismatch: {input.shape} vs {other.shape}")
    a_vals = _flatten(input.tolist())
    b_vals = _flatten(other.tolist())
    for av, bv in zip(a_vals, b_vals):
        af = builtins_float(av)
        bf = builtins_float(bv)
        if math.isnan(af) or math.isnan(bf):
            if equal_nan and math.isnan(af) and math.isnan(bf):
                continue
            return False
        if math.isinf(af) or math.isinf(bf):
            if af == bf:
                continue
            return False
        if abs(af - bf) > atol + rtol * abs(bf):
            return False
    return True


builtins_float = __builtins__["float"] if isinstance(__builtins__, dict) else __builtins__.float


def reset_dispatch_counters() -> None:
    """Reset runtime Rust crate dispatch counters."""
    _C.reset_dispatch_counters_fn()


def coverage_report() -> dict[str, Any]:
    """Report Python binding coverage separately from underlying Rust kernel/crate coverage.

    Never conflates Python-exposed bindings with the broader set of kernels implemented
    in the Rust workspace crates.
    """
    binding_surfaces: dict[str, list[str]] = {
        "tensor_creation": [
            "tensor",
            "zeros",
            "ones",
            "full",
            "empty",
            "arange",
            "randn",
            "rand",
            "manual_seed",
        ],
        "tensor_math": [
            "add",
            "sub",
            "mul",
            "div",
            "neg",
            "abs",
            "exp",
            "log",
            "sqrt",
            "pow",
            "clamp",
            "sum",
            "mean",
            "matmul",
            "mm",
            "addmm",
            "relu",
            "tanh",
            "sigmoid",
            "gelu",
            "softmax",
            "log_softmax",
            "cat",
            "stack",
            "allclose",
            "equal",
            "promote_types",
        ],
        "views_and_aliasing": [
            "view",
            "reshape",
            "transpose",
            "t",
            "T",
            "permute",
            "narrow",
            "__getitem__",
            "__setitem__",
            "squeeze",
            "unsqueeze",
            "expand",
            "as_strided",
            "contiguous",
            "clone",
            "detach",
            "storage_offset",
            "stride",
            "is_contiguous",
            "storage_id",
            "untyped_storage",
            "_version",
        ],
        "inplace_mutations": [
            "add_",
            "sub_",
            "mul_",
            "div_",
            "fill_",
            "zero_",
            "copy_",
            "relu_",
            "detach_",
            "requires_grad_",
        ],
        "autograd": [
            "requires_grad",
            "grad",
            "grad_fn",
            "is_leaf",
            "backward",
            "retain_grad",
            "no_grad",
            "enable_grad",
            "is_grad_enabled",
            "set_grad_enabled",
            "autograd.grad",
            "autograd.gradcheck",
        ],
        "nn_modules": [
            "Module",
            "Parameter",
            "Linear",
            "ReLU",
            "Tanh",
            "Sigmoid",
            "GELU",
            "LayerNorm",
            "Sequential",
            "MSELoss",
            "CrossEntropyLoss",
        ],
        "nn_functional": [
            "linear",
            "relu",
            "tanh",
            "sigmoid",
            "gelu",
            "softmax",
            "log_softmax",
            "layer_norm",
            "mse_loss",
            "cross_entropy",
        ],
        "optimizers": [
            "SGD",
            "Adam",
            "AdamW",
        ],
        "dtypes": [
            "float32",
            "float64",
            "float16",
            "bfloat16",
            "int32",
            "int64",
            "bool",
        ],
    }

    unsupported_explicit_surfaces: dict[str, list[str]] = {
        "devices": ["cuda", "mps", "metal"],
        "nn_modules": [
            "Conv1d",
            "Conv2d",
            "Conv3d",
            "BatchNorm1d",
            "BatchNorm2d",
            "GroupNorm",
            "Dropout",
            "Embedding",
            "MultiheadAttention",
            "LSTM",
            "GRU",
        ],
        "nn_functional": [
            "conv2d",
            "conv3d",
            "batch_norm",
            "group_norm",
            "scaled_dot_product_attention",
            "dropout",
            "max_pool2d",
            "avg_pool2d",
        ],
        "tensor_ops": [
            "einsum",
            "fft",
            "svd",
            "qr",
            "cholesky",
            "eigh",
            "lu",
            "gather",
            "scatter",
            "index_select",
            "sort",
            "topk",
        ],
        "optimizers": ["RMSprop", "Adagrad", "LBFGS", "NAdam", "RAdam", "Muon"],
        "autograd": ["create_graph=True", "double_backward", "custom_autograd_Function"],
        "dtypes": ["complex64", "complex128", "qint8", "quint8"],
    }

    kernel_crate_bound_ops = [
        "ft_core::DType::promote_types",
        "ft_core::TensorMeta::from_shape_and_strides",
        "ft_core::TensorMeta::is_contiguous",
        "ft_core::contiguous_strides",
        "ft_kernel_cpu::compute_broadcast_shape",
        "ft_kernel_cpu::reduce_sum_for_broadcast",
        "ft_kernel_cpu::{add,sub,mul,div}_tensor_contiguous_{f32,f64}",
        "ft_kernel_cpu::{neg,abs,exp,log,sqrt,relu,tanh,sigmoid,gelu,pow,clamp}_tensor_contiguous_{f32,f64}",
        "ft_kernel_cpu::{sum,mean,sum_dim,mean_dim}_tensor_contiguous_{f32,f64}",
        "ft_kernel_cpu::{softmax_dim,log_softmax_dim}_tensor_contiguous_{f32,f64}",
        "ft_kernel_cpu::{matmul,dot}_tensor_contiguous_{f32,f64}",
        "ft_kernel_cpu::linear_tensor_{f32,f64}",
        "ft_kernel_cpu::linear_backward_f64",
        "ft_kernel_cpu::layer_norm_{forward,backward}_{f32,f64}",
        "ft_kernel_cpu::cross_entropy_{forward,backward}_{f32,f64}",
        "ft_kernel_cpu::{cat,stack}_tensor_contiguous_{f32,f64}",
        "ft_api::FrankenTorchSession::{manual_seed,randn,rand}",
        "ft_optim::{SGD,Adam,AdamW}::step/state_dict/load_state_dict",
    ]

    kernel_crate_unbound_families = [
        "ft_kernel_cpu::conv2d/conv3d/conv_transpose2d/depthwise_conv",
        "ft_kernel_cpu::max_pool/avg_pool",
        "ft_kernel_cpu::sdpa_forward/sdpa_backward",
        "ft_kernel_cpu::batch_norm/group_norm/rms_norm",
        "ft_kernel_cpu::linalg (cholesky, qr, svd, eigh, lu, matrix_exp)",
        "ft_kernel_cpu::dynamic_int8_x86",
        "ft_kernel_cpu::gather/scatter/index_select/sort/topk/cumsum/cumprod",
        "ft_optim::{RMSprop,Adagrad,RAdam,SparseAdam,NAdam,Asgd,Adamax,Adadelta,Rprop,Muon,LBFGS,Adafactor}",
        "ft_core::{SparseCOOTensor,SparseCSRTensor,Complex64,Complex128,QInt8,QUInt8}",
        "ft_kernel_cuda / ft_kernel_metal",
    ]

    binding_implemented_count = builtins_sum(len(v) for v in binding_surfaces.values())
    binding_unsupported_count = builtins_sum(len(v) for v in unsupported_explicit_surfaces.values())

    return {
        "adapter_version": __version__,
        "execution_mode": "native-rust-strict",
        "fallback_to_pytorch_or_numpy": False,
        "rust_crates_bound": [
            "frankentorch-core",
            "frankentorch-kernel-cpu",
            "frankentorch-autograd",
            "frankentorch-api",
            "ft-optim",
        ],
        "binding_coverage": {
            "implemented_symbol_count": binding_implemented_count,
            "explicit_unsupported_symbol_count": binding_unsupported_count,
            "implemented_by_category": binding_surfaces,
            "unsupported_raising_not_implemented": unsupported_explicit_surfaces,
        },
        "kernel_coverage": {
            "bound_rust_kernel_families_count": len(kernel_crate_bound_ops),
            "unbound_rust_kernel_families_count": len(kernel_crate_unbound_families),
            "bound_rust_kernel_families": kernel_crate_bound_ops,
            "present_in_rust_crates_but_unbound_in_python": kernel_crate_unbound_families,
        },
        "runtime_dispatch_counters": _C.dispatch_counters(),
    }


builtins_sum = __builtins__["sum"] if isinstance(__builtins__, dict) else __builtins__.sum


def __getattr__(name: str) -> Any:
    if (name.startswith("__") and name.endswith("__")) or name.startswith("_pytest"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    raise NotImplementedError(
        f"frankentorch.{name} is not implemented in the declared FrankenTorch Python adapter subset "
        "(strict native Rust mode; no silent fallback)"
    )


__all__ = [
    "GradFn",
    "Tensor",
    "UntypedStorage",
    "__version__",
    "add",
    "addmm",
    "allclose",
    "arange",
    "as_strided",
    "autograd",
    "bfloat16",
    "bool",
    "cat",
    "clamp",
    "coverage_report",
    "div",
    "double",
    "dtype",
    "empty",
    "enable_grad",
    "equal",
    "exp",
    "float",
    "float16",
    "float32",
    "float64",
    "full",
    "gelu",
    "get_default_dtype",
    "half",
    "int",
    "int32",
    "int64",
    "is_grad_enabled",
    "log",
    "log_softmax",
    "long",
    "manual_seed",
    "matmul",
    "mean",
    "mm",
    "mul",
    "narrow",
    "neg",
    "nn",
    "no_grad",
    "ones",
    "optim",
    "pow",
    "promote_types",
    "rand",
    "randn",
    "relu",
    "reset_dispatch_counters",
    "set_default_dtype",
    "set_grad_enabled",
    "sigmoid",
    "softmax",
    "sqrt",
    "squeeze",
    "stack",
    "sub",
    "sum",
    "tanh",
    "tensor",
    "transpose",
    "unsqueeze",
    "zeros",
]
