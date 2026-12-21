"""Optimizers backed by FrankenTorch's native Rust `ft-optim` crate."""

from __future__ import annotations

from typing import Any, Callable, Iterable

from frankentorch import _frankentorch as _C
from frankentorch._frankentorch import Tensor, _RustOptimizer


def _normalize_param_groups(
    params: Iterable[Any],
    defaults: dict[str, Any],
) -> list[dict[str, Any]]:
    param_list = list(params)
    if not param_list:
        raise ValueError("optimizer got an empty parameter list")
    if isinstance(param_list[0], dict):
        groups: list[dict[str, Any]] = []
        for raw_group in param_list:
            group = dict(defaults)
            group.update(raw_group)
            group["params"] = list(group["params"])
            if not group["params"]:
                raise ValueError("optimizer param group has no parameters")
            groups.append(group)
        return groups
    group = dict(defaults)
    group["params"] = param_list
    return [group]


class Optimizer:
    """Base optimizer wrapper delegating updates and state persistence to Rust `ft-optim`."""

    param_groups: list[dict[str, Any]]
    _rust: _RustOptimizer

    def _sync_lrs_to_rust(self) -> None:
        for idx, group in enumerate(self.param_groups):
            self._rust.set_group_lr(idx, float(group["lr"]))

    def zero_grad(self, set_to_none: bool = True) -> None:
        self._rust.zero_grad(bool(set_to_none))

    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
        loss = None
        if closure is not None:
            from frankentorch.autograd import enable_grad

            with enable_grad():
                loss = closure()
        self._sync_lrs_to_rust()
        self._rust.step()
        return loss

    def state_dict(self) -> dict[str, Any]:
        rust_state = self._rust.export_state_dict()
        packed_groups: list[dict[str, Any]] = []
        idx = 0
        for group in self.param_groups:
            packed = {k: v for k, v in group.items() if k != "params"}
            n = len(group["params"])
            packed["params"] = list(range(idx, idx + n))
            idx += n
            packed_groups.append(packed)
        return {"state": rust_state, "param_groups": packed_groups}


class SGD(Optimizer):
    """Stochastic Gradient Descent backed by `ft_optim::SGD`."""

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        momentum: float = 0.0,
        dampening: float = 0.0,
        weight_decay: float = 0.0,
        nesterov: bool = False,
        *,
        maximize: bool = False,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if nesterov and (momentum <= 0.0 or dampening != 0.0):
            raise ValueError("Nesterov momentum requires a momentum and zero dampening")

        defaults = {
            "lr": float(lr),
            "momentum": float(momentum),
            "dampening": float(dampening),
            "weight_decay": float(weight_decay),
            "nesterov": bool(nesterov),
            "maximize": bool(maximize),
        }
        self.param_groups = _normalize_param_groups(params, defaults)
        self._rust = _RustOptimizer.new_sgd(self.param_groups)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        saved_groups = state_dict["param_groups"]
        saved_state = state_dict["state"]
        if len(saved_groups) != len(self.param_groups):
            raise ValueError("loaded state dict has a different number of parameter groups")
        for g_idx, (cur_g, saved_g) in enumerate(zip(self.param_groups, saved_groups)):
            saved_param_ids = saved_g["params"]
            if len(saved_param_ids) != len(cur_g["params"]):
                raise ValueError("loaded state dict contains a parameter group that doesn't match the size of optimizer's group")
            for k in ("lr", "momentum", "dampening", "weight_decay", "nesterov", "maximize"):
                if k in saved_g:
                    cur_g[k] = saved_g[k]
            buffers: list[Tensor | None] = []
            for p_idx, pid in enumerate(saved_param_ids):
                entry = saved_state.get(pid)
                if entry and entry.get("momentum_buffer") is not None:
                    buf = entry["momentum_buffer"]
                    if not isinstance(buf, Tensor):
                        buf = _C.tensor(buf, dtype=cur_g["params"][p_idx].dtype)
                    buffers.append(buf)
                else:
                    buffers.append(None)
            self._rust.load_sgd_group(g_idx, cur_g, buffers)


class _AdamBase(Optimizer):
    _decoupled_weight_decay: bool = False

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        amsgrad: bool = False,
        *,
        maximize: bool = False,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not (0.0 <= betas[0] < 1.0):
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not (0.0 <= betas[1] < 1.0):
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = {
            "lr": float(lr),
            "betas": (float(betas[0]), float(betas[1])),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
            "amsgrad": bool(amsgrad),
            "maximize": bool(maximize),
        }
        self.param_groups = _normalize_param_groups(params, defaults)
        self._rust = _RustOptimizer.new_adam(self.param_groups, self._decoupled_weight_decay)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        saved_groups = state_dict["param_groups"]
        saved_state = state_dict["state"]
        if len(saved_groups) != len(self.param_groups):
            raise ValueError("loaded state dict has a different number of parameter groups")
        for g_idx, (cur_g, saved_g) in enumerate(zip(self.param_groups, saved_groups)):
            saved_param_ids = saved_g["params"]
            if len(saved_param_ids) != len(cur_g["params"]):
                raise ValueError("loaded state dict contains a parameter group that doesn't match the size of optimizer's group")
            for k in ("lr", "betas", "eps", "weight_decay", "amsgrad", "maximize"):
                if k in saved_g:
                    cur_g[k] = saved_g[k]
            param_states: list[tuple[int, Tensor, Tensor, Tensor | None] | None] = []
            for p_idx, pid in enumerate(saved_param_ids):
                entry = saved_state.get(pid)
                if entry and "exp_avg" in entry and "exp_avg_sq" in entry:
                    step_raw = entry["step"]
                    step_int = int(step_raw.item()) if isinstance(step_raw, Tensor) else int(step_raw)
                    dt = cur_g["params"][p_idx].dtype
                    m = entry["exp_avg"] if isinstance(entry["exp_avg"], Tensor) else _C.tensor(entry["exp_avg"], dtype=dt)
                    v = entry["exp_avg_sq"] if isinstance(entry["exp_avg_sq"], Tensor) else _C.tensor(entry["exp_avg_sq"], dtype=dt)
                    vmax_raw = entry.get("max_exp_avg_sq")
                    vmax = None if vmax_raw is None else (vmax_raw if isinstance(vmax_raw, Tensor) else _C.tensor(vmax_raw, dtype=dt))
                    param_states.append((step_int, m, v, vmax))
                else:
                    param_states.append(None)
            self._rust.load_adam_group(g_idx, cur_g, self._decoupled_weight_decay, param_states)


class Adam(_AdamBase):
    """Adam optimizer backed by `ft_optim::Adam`."""

    _decoupled_weight_decay = False

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        amsgrad: bool = False,
        *,
        maximize: bool = False,
    ) -> None:
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
            maximize=maximize,
        )


class AdamW(_AdamBase):
    """AdamW optimizer (decoupled weight decay) backed by `ft_optim::AdamW`."""

    _decoupled_weight_decay = True

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        amsgrad: bool = False,
        *,
        maximize: bool = False,
    ) -> None:
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
            maximize=maximize,
        )


def __getattr__(name: str) -> Any:
    if (name.startswith("__") and name.endswith("__")) or name.startswith("_pytest"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    raise NotImplementedError(
        f"frankentorch.optim.{name} is not implemented in the declared FrankenTorch Python adapter subset "
        "(strict native Rust mode; no silent fallback)"
    )


__all__ = ["Adam", "AdamW", "Optimizer", "SGD"]
