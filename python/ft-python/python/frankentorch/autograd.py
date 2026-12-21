"""Autograd context managers, functional gradient evaluation, and finite-difference gradcheck."""

from __future__ import annotations

import functools
import math
from typing import Any, Callable, Iterable, Sequence

from frankentorch import _frankentorch as _C
from frankentorch._frankentorch import Tensor


def is_grad_enabled() -> bool:
    return _C.is_grad_enabled_fn()


def set_grad_enabled(mode: bool) -> bool:
    return _C.set_grad_enabled_fn(bool(mode))


class _GradModeContext:
    def __init__(self, target_mode: bool) -> None:
        self._target_mode = bool(target_mode)
        self._prev: bool | None = None

    def __enter__(self) -> None:
        self._prev = set_grad_enabled(self._target_mode)

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._prev is not None:
            set_grad_enabled(self._prev)
            self._prev = None

    def __call__(self, func: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(func)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            with self.__class__(self._target_mode):
                return func(*args, **kwargs)

        return wrapped


class no_grad(_GradModeContext):
    """Context manager and decorator that disables gradient recording."""

    def __init__(self) -> None:
        super().__init__(False)


class enable_grad(_GradModeContext):
    """Context manager and decorator that enables gradient recording."""

    def __init__(self) -> None:
        super().__init__(True)


def grad(
    outputs: Tensor | Sequence[Tensor],
    inputs: Tensor | Sequence[Tensor],
    grad_outputs: Tensor | Sequence[Tensor] | None = None,
    retain_graph: bool | None = None,
    create_graph: bool = False,
    allow_unused: bool = False,
) -> tuple[Tensor | None, ...]:
    """Compute and return the sum of gradients of outputs with respect to inputs."""
    out_list = [outputs] if isinstance(outputs, Tensor) else list(outputs)
    in_list = [inputs] if isinstance(inputs, Tensor) else list(inputs)
    if grad_outputs is None:
        go_list = None
    elif isinstance(grad_outputs, Tensor):
        go_list = [grad_outputs]
    else:
        go_list = list(grad_outputs)
    result = _C.autograd_grad(
        out_list,
        in_list,
        go_list,
        retain_graph,
        bool(create_graph),
        bool(allow_unused),
    )
    return tuple(result)


def _flatten_nested(value: Any) -> list[float]:
    if isinstance(value, list):
        out: list[float] = []
        for item in value:
            out.extend(_flatten_nested(item))
        return out
    return [float(value)]


def _rebuild_nested(flat: list[float], shape: tuple[int, ...], offset: int = 0) -> tuple[Any, int]:
    if not shape:
        return flat[offset], offset + 1
    size = shape[0]
    rest = shape[1:]
    out = []
    cur = offset
    for _ in range(size):
        item, cur = _rebuild_nested(flat, rest, cur)
        out.append(item)
    return out, cur


def gradcheck(
    func: Callable[..., Tensor],
    inputs: Tensor | Iterable[Tensor],
    *,
    eps: float = 1e-6,
    atol: float = 1e-5,
    rtol: float = 1e-3,
    raise_exception: bool = True,
) -> bool:
    """Verify analytical gradients against central finite differences (float64 recommended)."""
    in_tuple = (inputs,) if isinstance(inputs, Tensor) else tuple(inputs)
    diff_inputs = [t for t in in_tuple if isinstance(t, Tensor) and t.requires_grad]
    if not diff_inputs:
        if raise_exception:
            raise RuntimeError("gradcheck requires at least one input with requires_grad=True")
        return False

    out = func(*in_tuple)
    if not isinstance(out, Tensor):
        raise TypeError("gradcheck currently requires func to return a single Tensor")
    out_numel = out.numel()
    out_shape = out.shape

    # Compute analytical Jacobian rows (one backward per scalar output element)
    analytical_jacobians: list[list[list[float]]] = [
        [] for _ in diff_inputs
    ]
    for out_idx in range(out_numel):
        flat_go = [0.0] * out_numel
        flat_go[out_idx] = 1.0
        nested_go, _ = _rebuild_nested(flat_go, out_shape)
        go_tensor = _C.tensor(nested_go, dtype=out.dtype, requires_grad=False)
        grads = grad(out, diff_inputs, grad_outputs=go_tensor, retain_graph=True, allow_unused=True)
        for inp_i, g in enumerate(grads):
            if g is None:
                analytical_jacobians[inp_i].append([0.0] * diff_inputs[inp_i].numel())
            else:
                analytical_jacobians[inp_i].append(_flatten_nested(g.tolist()))

    # Compute numerical Jacobian via central finite differences under no_grad
    for inp_i, inp in enumerate(diff_inputs):
        base_flat = _flatten_nested(inp.tolist())
        inp_numel = len(base_flat)
        numerical_cols: list[list[float]] = [[0.0] * inp_numel for _ in range(out_numel)]

        for k in range(inp_numel):
            plus_flat = list(base_flat)
            minus_flat = list(base_flat)
            plus_flat[k] += eps
            minus_flat[k] -= eps

            plus_nested, _ = _rebuild_nested(plus_flat, inp.shape)
            minus_nested, _ = _rebuild_nested(minus_flat, inp.shape)
            plus_t = _C.tensor(plus_nested, dtype=inp.dtype, requires_grad=False)
            minus_t = _C.tensor(minus_nested, dtype=inp.dtype, requires_grad=False)

            args_plus = [plus_t if x is inp else x for x in in_tuple]
            args_minus = [minus_t if x is inp else x for x in in_tuple]
            with no_grad():
                y_plus = _flatten_nested(func(*args_plus).tolist())
                y_minus = _flatten_nested(func(*args_minus).tolist())
            for out_idx in range(out_numel):
                numerical_cols[out_idx][k] = (y_plus[out_idx] - y_minus[out_idx]) / (2.0 * eps)

        for out_idx in range(out_numel):
            for k in range(inp_numel):
                a_val = analytical_jacobians[inp_i][out_idx][k]
                n_val = numerical_cols[out_idx][k]
                tol = atol + rtol * abs(n_val)
                if math.isnan(a_val) or math.isnan(n_val) or abs(a_val - n_val) > tol:
                    if raise_exception:
                        raise RuntimeError(
                            f"Jacobian mismatch for input {inp_i}, output {out_idx}, element {k}: "
                            f"analytical={a_val:.12g}, numerical={n_val:.12g}, diff={abs(a_val - n_val):.3e}, tol={tol:.3e}"
                        )
                    return False
    return True


def __getattr__(name: str) -> Any:
    if (name.startswith("__") and name.endswith("__")) or name.startswith("_pytest"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    raise NotImplementedError(
        f"frankentorch.autograd.{name} is not implemented in the declared FrankenTorch Python adapter subset "
        "(strict native Rust mode; no silent fallback)"
    )
