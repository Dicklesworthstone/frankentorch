"""Neural network modules and Parameter container for FrankenTorch."""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any, Iterator, Mapping, NamedTuple, Sequence

from frankentorch import _frankentorch as _C
from frankentorch._frankentorch import Tensor
from frankentorch.autograd import no_grad
from frankentorch.nn import functional as functional


class IncompatibleKeys(NamedTuple):
    missing_keys: list[str]
    unexpected_keys: list[str]


class Parameter(Tensor):
    """A Tensor subclass automatically registered as a trainable module parameter."""

    def __new__(cls, data: Any = None, requires_grad: bool = True) -> Parameter:
        if data is None:
            data = _C.empty(0)
        return super().__new__(cls, data, requires_grad=bool(requires_grad))

    def __repr__(self) -> str:
        return f"Parameter containing:\n{super().__repr__()}"


class Module:
    """Base class for all FrankenTorch neural network modules."""

    training: bool

    def __init__(self) -> None:
        object.__setattr__(self, "training", True)
        object.__setattr__(self, "_parameters", OrderedDict())
        object.__setattr__(self, "_buffers", OrderedDict())
        object.__setattr__(self, "_non_persistent_buffers_set", set())
        object.__setattr__(self, "_modules", OrderedDict())

    def _ensure_initialized(self) -> None:
        if "_parameters" not in self.__dict__:
            raise AttributeError("cannot assign module before Module.__init__() call")

    def register_parameter(self, name: str, param: Parameter | None) -> None:
        self._ensure_initialized()
        if not isinstance(name, str) or not name or "." in name:
            raise KeyError(f"invalid parameter name: {name!r}")
        if param is not None and not isinstance(param, Parameter):
            raise TypeError(f"cannot assign {type(param).__name__!r} as parameter '{name}' (Parameter or None expected)")
        self._parameters[name] = param

    def register_buffer(self, name: str, tensor: Tensor | None, persistent: bool = True) -> None:
        self._ensure_initialized()
        if not isinstance(name, str) or not name or "." in name:
            raise KeyError(f"invalid buffer name: {name!r}")
        if tensor is not None and not isinstance(tensor, Tensor):
            raise TypeError(f"cannot assign {type(tensor).__name__!r} as buffer '{name}' (Tensor or None expected)")
        self._buffers[name] = tensor
        if persistent:
            self._non_persistent_buffers_set.discard(name)
        else:
            self._non_persistent_buffers_set.add(name)

    def add_module(self, name: str, module: Module | None) -> None:
        self._ensure_initialized()
        if not isinstance(name, str) or not name or "." in name:
            raise KeyError(f"invalid module name: {name!r}")
        if module is not None and not isinstance(module, Module):
            raise TypeError(f"{type(module).__name__} is not a Module subclass")
        self._modules[name] = module

    def __setattr__(self, name: str, value: Any) -> None:
        params = self.__dict__.get("_parameters")
        if isinstance(value, Parameter):
            if params is None:
                raise AttributeError("cannot assign parameters before Module.__init__() call")
            self.register_parameter(name, value)
            return
        if params is not None and name in params:
            if value is not None:
                raise TypeError(f"cannot assign {type(value).__name__!r} as parameter '{name}'")
            self.register_parameter(name, None)
            return

        modules = self.__dict__.get("_modules")
        if isinstance(value, Module):
            if modules is None:
                raise AttributeError("cannot assign module before Module.__init__() call")
            self.add_module(name, value)
            return
        if modules is not None and name in modules:
            if value is not None:
                raise TypeError(f"cannot assign {type(value).__name__!r} as child module '{name}'")
            modules[name] = None
            return

        buffers = self.__dict__.get("_buffers")
        if buffers is not None and name in buffers:
            if value is not None and not isinstance(value, Tensor):
                raise TypeError(f"cannot assign {type(value).__name__!r} as buffer '{name}'")
            buffers[name] = value
            return

        object.__setattr__(self, name, value)

    def __getattr__(self, name: str) -> Any:
        if "_parameters" in self.__dict__:
            params = self.__dict__["_parameters"]
            if name in params:
                return params[name]
        if "_buffers" in self.__dict__:
            buffers = self.__dict__["_buffers"]
            if name in buffers:
                return buffers[name]
        if "_modules" in self.__dict__:
            modules = self.__dict__["_modules"]
            if name in modules:
                return modules[name]
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(f"Module [{type(self).__name__}] is missing the required 'forward' function")

    def named_children(self) -> Iterator[tuple[str, Module]]:
        memo: set[Module] = set()
        for name, module in self._modules.items():
            if module is not None and module not in memo:
                memo.add(module)
                yield name, module

    def children(self) -> Iterator[Module]:
        for _, module in self.named_children():
            yield module

    def named_modules(self, memo: set[Module] | None = None, prefix: str = "") -> Iterator[tuple[str, Module]]:
        if memo is None:
            memo = set()
        if self not in memo:
            memo.add(self)
            yield prefix, self
            for name, module in self._modules.items():
                if module is None:
                    continue
                sub_prefix = prefix + ("." if prefix else "") + name
                yield from module.named_modules(memo, sub_prefix)

    def modules(self) -> Iterator[Module]:
        for _, module in self.named_modules():
            yield module

    def named_parameters(self, prefix: str = "", recurse: bool = True) -> Iterator[tuple[str, Parameter]]:
        memo: set[int] = set()
        modules_iter = self.named_modules(prefix=prefix) if recurse else [(prefix, self)]
        for mod_prefix, module in modules_iter:
            for name, param in module._parameters.items():
                if param is None or id(param) in memo:
                    continue
                memo.add(id(param))
                full_name = mod_prefix + ("." if mod_prefix else "") + name
                yield full_name, param

    def parameters(self, recurse: bool = True) -> Iterator[Parameter]:
        for _, param in self.named_parameters(recurse=recurse):
            yield param

    def named_buffers(self, prefix: str = "", recurse: bool = True) -> Iterator[tuple[str, Tensor]]:
        memo: set[int] = set()
        modules_iter = self.named_modules(prefix=prefix) if recurse else [(prefix, self)]
        for mod_prefix, module in modules_iter:
            for name, buf in module._buffers.items():
                if buf is None or id(buf) in memo:
                    continue
                memo.add(id(buf))
                full_name = mod_prefix + ("." if mod_prefix else "") + name
                yield full_name, buf

    def buffers(self, recurse: bool = True) -> Iterator[Tensor]:
        for _, buf in self.named_buffers(recurse=recurse):
            yield buf

    def state_dict(self, destination: OrderedDict[str, Tensor] | None = None, prefix: str = "") -> OrderedDict[str, Tensor]:
        if destination is None:
            destination = OrderedDict()
        for name, param in self._parameters.items():
            if param is not None:
                destination[prefix + name] = param.detach().clone()
        for name, buf in self._buffers.items():
            if buf is not None and name not in self._non_persistent_buffers_set:
                destination[prefix + name] = buf.detach().clone()
        for name, module in self._modules.items():
            if module is not None:
                module.state_dict(destination, prefix + name + ".")
        return destination

    def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True) -> IncompatibleKeys:
        own_targets: OrderedDict[str, Tensor] = OrderedDict()
        for name, param in self.named_parameters():
            own_targets[name] = param
        for mod_prefix, module in self.named_modules():
            for name, buf in module._buffers.items():
                if buf is not None and name not in module._non_persistent_buffers_set:
                    full = mod_prefix + ("." if mod_prefix else "") + name
                    own_targets[full] = buf

        missing_keys = [k for k in own_targets if k not in state_dict]
        unexpected_keys = [k for k in state_dict if k not in own_targets]

        errors: list[str] = []
        if strict:
            if unexpected_keys:
                errors.append(f"Unexpected key(s) in state_dict: {unexpected_keys}")
            if missing_keys:
                errors.append(f"Missing key(s) in state_dict: {missing_keys}")

        prepared: list[tuple[Tensor, Tensor]] = []
        for k, target in own_targets.items():
            if k not in state_dict:
                continue
            src_raw = state_dict[k]
            src = src_raw if isinstance(src_raw, Tensor) else _C.tensor(src_raw, dtype=target.dtype)
            if src.shape != target.shape:
                errors.append(
                    f"size mismatch for {k}: copying a param with shape {src.shape} from checkpoint, "
                    f"the shape in current model is {target.shape}"
                )
            else:
                prepared.append((target, src))

        if errors:
            raise RuntimeError("Error(s) in loading state_dict for " + type(self).__name__ + ":\n\t" + "\n\t".join(errors))

        with no_grad():
            for target, src in prepared:
                target.copy_(src)
        return IncompatibleKeys(missing_keys=missing_keys, unexpected_keys=unexpected_keys)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.parameters():
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                with no_grad():
                    p.grad.zero_()

    def train(self, mode: bool = True) -> Module:
        if not isinstance(mode, bool):
            raise ValueError("training mode is expected to be boolean")
        self.training = mode
        for child in self.children():
            child.train(mode)
        return self

    def eval(self) -> Module:
        return self.train(False)

    def to(self, dtype: Any = None, device: str | None = None) -> Module:
        if device is not None and device.lower() != "cpu":
            raise NotImplementedError(
                f"Module.to(device={device!r}) is not implemented in the CPU-only FrankenTorch Python adapter"
            )
        if isinstance(dtype, str):
            if dtype.lower() == "cpu":
                return self
            if dtype.lower().startswith(("cuda", "mps")):
                raise NotImplementedError(
                    f"Module.to({dtype!r}) is not implemented in the CPU-only FrankenTorch Python adapter"
                )
        if dtype is None:
            return self
        with no_grad():
            for name, p in list(self._parameters.items()):
                if p is not None:
                    self._parameters[name] = Parameter(p.to(dtype), requires_grad=p.requires_grad)
            for name, b in list(self._buffers.items()):
                if b is not None:
                    self._buffers[name] = b.to(dtype)
            for child in self.children():
                child.to(dtype=dtype, device=device)
        return self

    def float(self) -> Module:
        return self.to(dtype=_C.float32)

    def double(self) -> Module:
        return self.to(dtype=_C.float64)


class Linear(Module):
    """Applies an affine linear transformation: y = x @ A^T + b."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        dtype: Any = None,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError(
                f"Linear requires positive in_features and out_features, got ({in_features}, {out_features})"
            )
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        dt = dtype if dtype is not None else _C.get_default_dtype_fn()
        bound = 1.0 / math.sqrt(self.in_features)
        with no_grad():
            w_init = _C.rand(self.out_features, self.in_features, dtype=dt) * (2.0 * bound) - bound
        self.weight = Parameter(w_init, requires_grad=True)
        if bias:
            with no_grad():
                b_init = _C.rand(self.out_features, dtype=dt) * (2.0 * bound) - bound
            self.bias: Parameter | None = Parameter(b_init, requires_grad=True)
        else:
            self.register_parameter("bias", None)

    def forward(self, input: Tensor) -> Tensor:
        return functional.linear(input, self.weight, self.bias)


class ReLU(Module):
    def __init__(self, inplace: bool = False) -> None:
        super().__init__()
        self.inplace = bool(inplace)

    def forward(self, input: Tensor) -> Tensor:
        return functional.relu(input, inplace=self.inplace)


class Tanh(Module):
    def forward(self, input: Tensor) -> Tensor:
        return functional.tanh(input)


class Sigmoid(Module):
    def forward(self, input: Tensor) -> Tensor:
        return functional.sigmoid(input)


class GELU(Module):
    def __init__(self, approximate: str = "none") -> None:
        super().__init__()
        if approximate not in ("none", "tanh"):
            raise RuntimeError(f"approximate argument must be either none or tanh, got {approximate}")
        self.approximate = approximate

    def forward(self, input: Tensor) -> Tensor:
        return functional.gelu(input, approximate=self.approximate)


class LayerNorm(Module):
    def __init__(
        self,
        normalized_shape: int | Sequence[int],
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        bias: bool = True,
        dtype: Any = None,
    ) -> None:
        super().__init__()
        if isinstance(normalized_shape, int):
            self.normalized_shape = (int(normalized_shape),)
        else:
            self.normalized_shape = tuple(int(d) for d in normalized_shape)
        if not self.normalized_shape or any(d <= 0 for d in self.normalized_shape):
            raise ValueError(f"LayerNorm requires positive normalized_shape, got {normalized_shape}")
        self.eps = float(eps)
        self.elementwise_affine = bool(elementwise_affine)
        dt = dtype if dtype is not None else _C.get_default_dtype_fn()
        if self.elementwise_affine:
            self.weight: Parameter | None = Parameter(_C.ones(self.normalized_shape, dtype=dt), requires_grad=True)
            if bias:
                self.bias: Parameter | None = Parameter(_C.zeros(self.normalized_shape, dtype=dt), requires_grad=True)
            else:
                self.register_parameter("bias", None)
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, input: Tensor) -> Tensor:
        return functional.layer_norm(input, self.normalized_shape, self.weight, self.bias, self.eps)


class Sequential(Module):
    def __init__(self, *args: Any) -> None:
        super().__init__()
        if len(args) == 1 and isinstance(args[0], OrderedDict):
            for key, module in args[0].items():
                self.add_module(key, module)
        else:
            for idx, module in enumerate(args):
                self.add_module(str(idx), module)

    def __len__(self) -> int:
        return len(self._modules)

    def __getitem__(self, idx: int) -> Module:
        keys = list(self._modules.keys())
        return self._modules[keys[idx]]

    def __iter__(self) -> Iterator[Module]:
        return iter(self._modules.values())

    def forward(self, input: Tensor) -> Tensor:
        x = input
        for module in self._modules.values():
            x = module(x)
        return x


class MSELoss(Module):
    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        if reduction not in ("none", "mean", "sum"):
            raise ValueError(f"{reduction} is not a valid value for reduction")
        self.reduction = reduction

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        return functional.mse_loss(input, target, reduction=self.reduction)


class CrossEntropyLoss(Module):
    def __init__(
        self,
        weight: Tensor | None = None,
        ignore_index: int = -100,
        reduction: str = "mean",
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        if reduction not in ("none", "mean", "sum"):
            raise ValueError(f"{reduction} is not a valid value for reduction")
        self.register_buffer("weight", weight)
        self.ignore_index = int(ignore_index)
        self.reduction = reduction
        self.label_smoothing = float(label_smoothing)

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        return functional.cross_entropy(
            input,
            target,
            weight=self.weight,
            ignore_index=self.ignore_index,
            reduction=self.reduction,
            label_smoothing=self.label_smoothing,
        )


def __getattr__(name: str) -> Any:
    if (name.startswith("__") and name.endswith("__")) or name.startswith("_pytest"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    raise NotImplementedError(
        f"frankentorch.nn.{name} is not implemented in the declared FrankenTorch Python adapter subset "
        "(strict native Rust mode; no silent fallback)"
    )


__all__ = [
    "CrossEntropyLoss",
    "GELU",
    "IncompatibleKeys",
    "LayerNorm",
    "Linear",
    "MSELoss",
    "Module",
    "Parameter",
    "ReLU",
    "Sequential",
    "Sigmoid",
    "Tanh",
    "functional",
]
