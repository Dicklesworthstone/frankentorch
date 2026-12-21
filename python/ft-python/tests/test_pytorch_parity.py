"""Differential parity acceptance suite comparing `frankentorch` against pinned PyTorch.

Runs UNCHANGED Python training steps, inference workloads, gradient checks, view/aliasing
semantics, in-place mutation rules, dtype promotion, error boundaries, and negative controls
against PyTorch under fixed seeds.
"""

from __future__ import annotations

import gc
import math
import weakref

import pytest
import torch as pt

import frankentorch as ft


def _flatten(val):
    if isinstance(val, list):
        out = []
        for x in val:
            out.extend(_flatten(x))
        return out
    return [val]


def assert_tensors_close(ft_t, pt_t, *, atol: float = 1e-5, rtol: float = 1e-4, msg: str = ""):
    assert tuple(ft_t.shape) == tuple(pt_t.shape), f"shape mismatch {msg}: {ft_t.shape} vs {pt_t.shape}"
    ft_vals = _flatten(ft_t.tolist())
    pt_vals = _flatten(pt_t.detach().cpu().tolist())
    assert len(ft_vals) == len(pt_vals), f"numel mismatch {msg}"
    for i, (a, b) in enumerate(zip(ft_vals, pt_vals)):
        af, bf = float(a), float(b)
        if math.isnan(bf):
            assert math.isnan(af), f"idx {i} {msg}: expected NaN, got {af}"
            continue
        tol = atol + rtol * abs(bf)
        assert abs(af - bf) <= tol, f"idx {i} {msg}: ft={af} vs pt={bf} (diff={abs(af - bf):.3e}, tol={tol:.3e})"


def _dtype_of(backend, name: str):
    return getattr(backend, name)


def _dtype_name(dt) -> str:
    return str(dt).split(".")[-1]


# ── Unchanged User Workload Functions (run identically on `torch` and `frankentorch`) ──


def build_unchanged_mlp(backend, in_dim: int, hidden: int, out_dim: int, dtype, activation: str = "gelu"):
    class TwoLayerMLP(backend.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = backend.nn.Linear(in_dim, hidden, dtype=dtype)
            self.norm = backend.nn.LayerNorm(hidden, eps=1e-5, dtype=dtype)
            if activation == "gelu":
                self.act = backend.nn.GELU()
            elif activation == "relu":
                self.act = backend.nn.ReLU()
            elif activation == "tanh":
                self.act = backend.nn.Tanh()
            else:
                self.act = backend.nn.Sigmoid()
            self.fc2 = backend.nn.Linear(hidden, out_dim, dtype=dtype)

        def forward(self, x):
            return self.fc2(self.act(self.norm(self.fc1(x))))

    return TwoLayerMLP()


def run_unchanged_training_steps(
    backend,
    init_state: dict[str, list],
    x_data: list,
    y_data: list,
    *,
    dtype_name: str,
    loss_kind: str,
    opt_kind: str,
    steps: int = 3,
    activation: str = "gelu",
):
    dt = _dtype_of(backend, dtype_name)
    in_dim = len(x_data[0])
    out_dim = len(init_state["fc2.bias"])
    hidden = len(init_state["fc1.bias"])

    model = build_unchanged_mlp(backend, in_dim, hidden, out_dim, dtype=dt, activation=activation)
    model.load_state_dict({k: backend.tensor(v, dtype=dt) for k, v in init_state.items()})

    if opt_kind == "adamw":
        optimizer = backend.optim.AdamW(model.parameters(), lr=2e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2)
    elif opt_kind == "adam":
        optimizer = backend.optim.Adam(model.parameters(), lr=2e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2)
    elif opt_kind == "adam_amsgrad":
        optimizer = backend.optim.Adam(
            model.parameters(), lr=2e-2, betas=(0.85, 0.95), eps=1e-8, weight_decay=5e-3, amsgrad=True
        )
    elif opt_kind == "sgd_mom":
        optimizer = backend.optim.SGD(model.parameters(), lr=5e-2, momentum=0.9, weight_decay=1e-2)
    elif opt_kind == "sgd_nesterov":
        optimizer = backend.optim.SGD(model.parameters(), lr=5e-2, momentum=0.8, weight_decay=1e-2, nesterov=True)
    else:
        raise ValueError(opt_kind)

    criterion = backend.nn.MSELoss() if loss_kind == "mse" else backend.nn.CrossEntropyLoss()

    x = backend.tensor(x_data, dtype=dt)
    y = backend.tensor(y_data, dtype=dt if loss_kind == "mse" else backend.int64)

    step_records = []
    for _ in range(steps):
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        grads = {name: p.grad.detach().clone() for name, p in model.named_parameters()}
        optimizer.step()
        params_after = {name: p.detach().clone() for name, p in model.named_parameters()}
        step_records.append((out.detach().clone(), loss.detach().clone(), grads, params_after))

    return step_records, optimizer.state_dict()


def run_unchanged_inference_workload(backend, init_state: dict[str, list], x_data: list, dtype_name: str):
    dt = _dtype_of(backend, dtype_name)
    model = build_unchanged_mlp(backend, len(x_data[0]), len(init_state["fc1.bias"]), len(init_state["fc2.bias"]), dt)
    model.load_state_dict({k: backend.tensor(v, dtype=dt) for k, v in init_state.items()})
    model.eval()
    x = backend.tensor(x_data, dtype=dt, requires_grad=True)
    with backend.no_grad():
        logits = model(x)
        probs = backend.nn.functional.softmax(logits, dim=-1)
        log_probs = backend.nn.functional.log_softmax(logits, dim=-1)
        combined = backend.cat([probs, log_probs], dim=-1)
        clamped = backend.clamp(combined, min=-2.0, max=0.9)
    return logits, probs, log_probs, clamped


def _make_fixed_mlp_fixture(seed: int = 2026):
    gen = pt.Generator().manual_seed(seed)
    init_state = {
        "fc1.weight": pt.randn(6, 4, generator=gen, dtype=pt.float64).tolist(),
        "fc1.bias": pt.randn(6, generator=gen, dtype=pt.float64).tolist(),
        "norm.weight": (pt.ones(6, dtype=pt.float64) + 0.1 * pt.randn(6, generator=gen, dtype=pt.float64)).tolist(),
        "norm.bias": (0.1 * pt.randn(6, generator=gen, dtype=pt.float64)).tolist(),
        "fc2.weight": pt.randn(3, 6, generator=gen, dtype=pt.float64).tolist(),
        "fc2.bias": pt.randn(3, generator=gen, dtype=pt.float64).tolist(),
    }
    x_data = pt.randn(5, 4, generator=gen, dtype=pt.float64).tolist()
    y_mse = pt.randn(5, 3, generator=gen, dtype=pt.float64).tolist()
    y_cls = [0, 2, 1, 0, 2]
    return init_state, x_data, y_mse, y_cls


# ── 1. Unchanged CPU Training Step & Optimizer State Parity ──


@pytest.mark.parametrize(
    "dtype_name,loss_kind,opt_kind,activation,atol,rtol",
    [
        ("float64", "mse", "adamw", "gelu", 1e-10, 1e-9),
        ("float32", "mse", "adamw", "gelu", 1e-5, 1e-4),
        ("float64", "mse", "adam", "relu", 1e-10, 1e-9),
        ("float64", "mse", "adam_amsgrad", "tanh", 1e-10, 1e-9),
        ("float64", "ce", "sgd_mom", "gelu", 1e-10, 1e-9),
        ("float32", "ce", "sgd_mom", "relu", 1e-5, 1e-4),
        ("float64", "ce", "sgd_nesterov", "sigmoid", 1e-10, 1e-9),
    ],
)
def test_unchanged_training_step_parity(dtype_name, loss_kind, opt_kind, activation, atol, rtol):
    ft.reset_dispatch_counters()
    init_state, x_data, y_mse, y_cls = _make_fixed_mlp_fixture(seed=101)
    y_data = y_mse if loss_kind == "mse" else y_cls

    pt_records, pt_opt_sd = run_unchanged_training_steps(
        pt,
        init_state,
        x_data,
        y_data,
        dtype_name=dtype_name,
        loss_kind=loss_kind,
        opt_kind=opt_kind,
        steps=3,
        activation=activation,
    )
    ft_records, ft_opt_sd = run_unchanged_training_steps(
        ft,
        init_state,
        x_data,
        y_data,
        dtype_name=dtype_name,
        loss_kind=loss_kind,
        opt_kind=opt_kind,
        steps=3,
        activation=activation,
    )

    for step_idx, ((ft_out, ft_loss, ft_grads, ft_params), (pt_out, pt_loss, pt_grads, pt_params)) in enumerate(
        zip(ft_records, pt_records)
    ):
        assert_tensors_close(ft_out, pt_out, atol=atol, rtol=rtol, msg=f"step {step_idx} out")
        assert_tensors_close(ft_loss, pt_loss, atol=atol, rtol=rtol, msg=f"step {step_idx} loss")
        assert set(ft_grads.keys()) == set(pt_grads.keys())
        for name in pt_grads:
            assert_tensors_close(ft_grads[name], pt_grads[name], atol=atol, rtol=rtol, msg=f"step {step_idx} grad {name}")
            assert_tensors_close(
                ft_params[name], pt_params[name], atol=atol, rtol=rtol, msg=f"step {step_idx} param {name}"
            )

    # Compare optimizer state_dict tensor-by-tensor
    assert set(ft_opt_sd["state"].keys()) == set(pt_opt_sd["state"].keys())
    for pid, pt_entry in pt_opt_sd["state"].items():
        ft_entry = ft_opt_sd["state"][pid]
        assert set(ft_entry.keys()) == set(pt_entry.keys())
        for k, pt_val in pt_entry.items():
            assert_tensors_close(ft_entry[k], pt_val, atol=atol, rtol=rtol, msg=f"opt_state[{pid}][{k}]")

    counters = ft.coverage_report()["runtime_dispatch_counters"]
    assert counters["ft_kernel_cpu_calls"] > 0
    assert counters["ft_optim_steps"] == 3
    assert counters["autograd_backward_calls"] == 3


def test_optimizer_checkpoint_reload_and_none_grad_skip():
    """Saving/reloading optimizer state_dict and skipping params with grad=None match PyTorch."""
    p_init_a = [[1.0, -0.5], [0.25, 2.0]]
    p_init_b = [0.5, -1.5]
    g_a = [[0.2, -0.3], [0.4, 0.1]]

    def run_flow(backend):
        pa = backend.nn.Parameter(backend.tensor(p_init_a, dtype=backend.float64))
        pb = backend.nn.Parameter(backend.tensor(p_init_b, dtype=backend.float64))
        opt = backend.optim.AdamW([pa, pb], lr=0.05, weight_decay=0.01)

        # Step 1: only pa receives a gradient; pb.grad is None (must be untouched!)
        pa.grad = backend.tensor(g_a, dtype=backend.float64)
        opt.step()
        sd = opt.state_dict()

        # Reload into fresh optimizer and run step 2 with both grads
        pa2 = backend.nn.Parameter(pa.detach().clone())
        pb2 = backend.nn.Parameter(pb.detach().clone())
        opt2 = backend.optim.AdamW([pa2, pb2], lr=0.05, weight_decay=0.01)
        opt2.load_state_dict(sd)
        pa2.grad = backend.tensor(g_a, dtype=backend.float64)
        pb2.grad = backend.tensor([0.3, -0.2], dtype=backend.float64)
        opt2.step()
        return pa, pb, pa2, pb2, opt2.state_dict()

    pt_pa, pt_pb, pt_pa2, pt_pb2, pt_sd2 = run_flow(pt)
    ft_pa, ft_pb, ft_pa2, ft_pb2, ft_sd2 = run_flow(ft)

    assert_tensors_close(ft_pa, pt_pa, atol=1e-12, rtol=1e-11)
    assert_tensors_close(ft_pb, pt_pb, atol=1e-12, rtol=1e-11)  # skipped when grad is None
    assert_tensors_close(ft_pa2, pt_pa2, atol=1e-12, rtol=1e-11)
    assert_tensors_close(ft_pb2, pt_pb2, atol=1e-12, rtol=1e-11)
    assert int(ft_sd2["state"][0]["step"].item()) == 2
    assert int(ft_sd2["state"][1]["step"].item()) == 1
    assert_tensors_close(ft_sd2["state"][0]["exp_avg"], pt_sd2["state"][0]["exp_avg"], atol=1e-12, rtol=1e-11)
    assert_tensors_close(ft_sd2["state"][1]["exp_avg_sq"], pt_sd2["state"][1]["exp_avg_sq"], atol=1e-12, rtol=1e-11)


# ── 2. Unchanged CPU Inference Workload Parity ──


@pytest.mark.parametrize("dtype_name,atol,rtol", [("float64", 1e-11, 1e-10), ("float32", 1e-5, 1e-4)])
def test_unchanged_inference_workload_parity(dtype_name, atol, rtol):
    init_state, x_data, _, _ = _make_fixed_mlp_fixture(seed=777)
    pt_outs = run_unchanged_inference_workload(pt, init_state, x_data, dtype_name)
    ft_outs = run_unchanged_inference_workload(ft, init_state, x_data, dtype_name)

    for idx, (f_o, p_o) in enumerate(zip(ft_outs, pt_outs)):
        assert not f_o.requires_grad
        assert f_o.grad_fn is None
        assert not p_o.requires_grad
        assert_tensors_close(f_o, p_o, atol=atol, rtol=rtol, msg=f"inference output {idx}")


# ── 3. Analytical vs Numerical Gradient Checks (float64) ──


def test_gradcheck_parity_across_declared_ops():
    gen = pt.Generator().manual_seed(314)
    x_data = pt.randn(3, 4, generator=gen, dtype=pt.float64).tolist()
    y_data = (pt.rand(3, 4, generator=gen, dtype=pt.float64) + 0.5).tolist()
    w_data = pt.randn(4, 5, generator=gen, dtype=pt.float64).tolist()
    b_data = pt.randn(5, generator=gen, dtype=pt.float64).tolist()
    ln_w = pt.randn(5, generator=gen, dtype=pt.float64).tolist()
    ln_b = pt.randn(5, generator=gen, dtype=pt.float64).tolist()

    def composite_fn(backend, x, y, w, b, gamma, beta):
        # Exercises non-contiguous transpose, slice, broadcast add/mul/div, pow, exp, log,
        # clamp, matmul, addmm, layer_norm, gelu (exact & tanh), softmax, log_softmax, cat, stack
        t = (x * y + 0.25).clamp(min=-2.0, max=2.0)
        t2 = backend.exp(t * 0.2) + backend.log(y + 0.5) - (y ** 2.0)
        z = backend.addmm(b, t2, w, beta=0.7, alpha=1.3)
        z_norm = backend.nn.functional.layer_norm(z, (5,), gamma, beta, eps=1e-5)
        h1 = backend.nn.functional.gelu(z_norm, approximate="none")
        h2 = backend.nn.functional.gelu(z_norm, approximate="tanh")
        merged = backend.cat([h1[:, :3], h2[:, 3:]], dim=1)
        stacked = backend.stack([merged.t(), (merged * 0.5).t()], dim=0)
        probs = backend.nn.functional.softmax(stacked, dim=-1)
        return (probs * backend.nn.functional.log_softmax(stacked, dim=-1)).mean()

    # Check FrankenTorch analytical vs numerical Jacobian
    ft_inputs = tuple(
        ft.tensor(d, dtype=ft.float64, requires_grad=True) for d in (x_data, y_data, w_data, b_data, ln_w, ln_b)
    )
    assert ft.autograd.gradcheck(lambda *args: composite_fn(ft, *args), ft_inputs, eps=1e-6, atol=1e-5, rtol=1e-4)

    # Also compare directly against PyTorch's analytical gradients & gradcheck
    pt_inputs = tuple(
        pt.tensor(d, dtype=pt.float64, requires_grad=True) for d in (x_data, y_data, w_data, b_data, ln_w, ln_b)
    )
    assert pt.autograd.gradcheck(lambda *args: composite_fn(pt, *args), pt_inputs, eps=1e-6, atol=1e-5, rtol=1e-4)

    ft_loss = composite_fn(ft, *ft_inputs)
    pt_loss = composite_fn(pt, *pt_inputs)
    assert_tensors_close(ft_loss, pt_loss, atol=1e-11, rtol=1e-10)

    ft_grads = ft.autograd.grad(ft_loss, ft_inputs)
    pt_grads = pt.autograd.grad(pt_loss, pt_inputs)
    for idx, (fg, pg) in enumerate(zip(ft_grads, pt_grads)):
        assert_tensors_close(fg, pg, atol=1e-10, rtol=1e-9, msg=f"gradcheck input {idx}")


def test_cross_entropy_variants_parity():
    """Verify cross_entropy hard targets, ignore_index, label_smoothing, reduction, and soft targets."""
    gen = pt.Generator().manual_seed(99)
    logits_data = pt.randn(4, 5, generator=gen, dtype=pt.float64).tolist()
    hard_targets = [1, -100, 3, 0]
    soft_targets = pt.softmax(pt.randn(4, 5, generator=gen, dtype=pt.float64), dim=-1).tolist()

    for reduction in ("none", "mean", "sum"):
        for smoothing in (0.0, 0.15):
            pt_l = pt.tensor(logits_data, dtype=pt.float64, requires_grad=True)
            ft_l = ft.tensor(logits_data, dtype=ft.float64, requires_grad=True)
            pt_t = pt.tensor(hard_targets, dtype=pt.int64)
            ft_t = ft.tensor(hard_targets, dtype=ft.int64)

            p_loss = pt.nn.functional.cross_entropy(
                pt_l, pt_t, ignore_index=-100, reduction=reduction, label_smoothing=smoothing
            )
            f_loss = ft.nn.functional.cross_entropy(
                ft_l, ft_t, ignore_index=-100, reduction=reduction, label_smoothing=smoothing
            )
            assert_tensors_close(f_loss, p_loss, atol=1e-11, rtol=1e-10, msg=f"ce hard {reduction} {smoothing}")
            p_loss.sum().backward()
            f_loss.sum().backward()
            assert_tensors_close(ft_l.grad, pt_l.grad, atol=1e-11, rtol=1e-10, msg=f"ce hard grad {reduction} {smoothing}")

    # Soft probability targets
    pt_l = pt.tensor(logits_data, dtype=pt.float64, requires_grad=True)
    ft_l = ft.tensor(logits_data, dtype=ft.float64, requires_grad=True)
    pt_s = pt.tensor(soft_targets, dtype=pt.float64, requires_grad=True)
    ft_s = ft.tensor(soft_targets, dtype=ft.float64, requires_grad=True)
    p_loss = pt.nn.functional.cross_entropy(pt_l, pt_s, label_smoothing=0.1)
    f_loss = ft.nn.functional.cross_entropy(ft_l, ft_s, label_smoothing=0.1)
    assert_tensors_close(f_loss, p_loss, atol=1e-11, rtol=1e-10)
    p_loss.backward()
    f_loss.backward()
    assert_tensors_close(ft_l.grad, pt_l.grad, atol=1e-11, rtol=1e-10)
    assert_tensors_close(ft_s.grad, pt_s.grad, atol=1e-11, rtol=1e-10)


# ── 4. In-Place Mutations, View Aliasing, Overlapping Views, Non-Contiguous & Lifetime ──


def test_view_aliasing_strides_and_inplace_visibility_parity():
    def run_views(backend):
        base = backend.arange(12, dtype=backend.float32).reshape(3, 4)
        v_slice = base[:, 1:3]
        v_trans = base.t()
        v_perm = base.reshape(2, 2, 3).permute(2, 0, 1)
        v_narrow = base.narrow(1, 2, 2)
        v_det = base.detach()

        same_ptr = all(
            v.untyped_storage().data_ptr() == base.untyped_storage().data_ptr()
            for v in (v_slice, v_trans, v_perm, v_narrow, v_det)
        )
        ver_before = base._version
        v_slice.add_(50.0)
        ver_after = base._version
        v_trans[0, 1] = -7.0
        ver_after_2 = base._version
        return (
            same_ptr,
            (v_slice.storage_offset(), tuple(v_slice.stride()), v_slice.is_contiguous()),
            (v_trans.storage_offset(), tuple(v_trans.stride()), v_trans.is_contiguous()),
            (ver_before, ver_after, ver_after_2, v_slice._version, v_trans._version),
            base,
            v_slice,
            v_trans,
            v_perm,
            v_narrow,
        )

    p_same, p_sm, p_tm, p_vers, p_base, p_sl, p_tr, p_pm, p_nr = run_views(pt)
    f_same, f_sm, f_tm, f_vers, f_base, f_sl, f_tr, f_pm, f_nr = run_views(ft)

    assert f_same is True and p_same is True
    assert f_sm == p_sm
    assert f_tm == p_tm
    assert f_vers == p_vers
    for f_t, p_t in [(f_base, p_base), (f_sl, p_sl), (f_tr, p_tr), (f_pm, p_pm), (f_nr, p_nr)]:
        assert_tensors_close(f_t, p_t, atol=0.0, rtol=0.0)


def test_lifetime_ownership_after_base_gc():
    """Deleting & garbage-collecting the base tensor must leave views valid and writable."""
    base = ft.arange(12, dtype=ft.float32).reshape(3, 4)
    view = base[1:, 1:3]
    weak_base = weakref.ref(base)
    expected_before = [[5.0, 6.0], [9.0, 10.0]]
    assert view.tolist() == expected_before

    del base
    gc.collect()
    assert weak_base() is None
    assert view.tolist() == expected_before
    view.mul_(3.0)
    assert view.tolist() == [[15.0, 18.0], [27.0, 30.0]]


def test_overlapping_views_and_self_aliasing_inplace():
    # Zero-stride overlapping views (expand & as_strided with stride 0) rejected on mutating ops in BOTH
    for backend in (pt, ft):
        x = backend.arange(6, dtype=backend.float32)
        with pytest.raises(RuntimeError):
            x[:3].expand(2, 3).add_(1.0)
        with pytest.raises(RuntimeError):
            x.as_strided((2, 3), (0, 1)).add_(1.0)
        with pytest.raises(RuntimeError):
            x.as_strided((2, 3), (0, 1)).mul_(2.0)

    # General overlapping as_strided((3, 3), (1, 1)) is also caught by FrankenTorch's exact detector
    x_ft = ft.arange(6, dtype=ft.float32)
    with pytest.raises(RuntimeError):
        x_ft.as_strided((3, 3), (1, 1)).add_(1.0)
    with pytest.raises(RuntimeError):
        x_ft.as_strided((3, 3), (1, 1)).zero_()

    # Partial memory overlap between src and dst rejected in BOTH (matches PyTorch assert_no_partial_overlap)
    for backend in (pt, ft):
        sq = backend.tensor([[1.0, 2.0], [3.0, 4.0]])
        with pytest.raises(RuntimeError):
            sq.add_(sq.t())
        with pytest.raises(RuntimeError):
            sq.copy_(sq.t())
        sl = backend.arange(6, dtype=backend.float32)
        with pytest.raises(RuntimeError):
            sl[:3].add_(sl[1:4])
        with pytest.raises(RuntimeError):
            sl[:3].copy_(sl[1:4])

    # Non-overlapping strided views, disjoint slices, and exact self-overlap succeed identically in BOTH
    def run_non_overlap(backend):
        a = backend.arange(6, dtype=backend.float32)
        a.as_strided((2, 2), (2, 3)).add_(10.0)
        b = backend.arange(6, dtype=backend.float32)
        b[::2].mul_(5.0)
        c = backend.tensor([[1.0, 2.0], [3.0, 4.0]])
        c.add_(c)
        d = backend.arange(6, dtype=backend.float32)
        d[:2].add_(d[2:4])
        e = backend.arange(6, dtype=backend.float32)
        e[::2].add_(e[1::2])
        return a, b, c, d, e

    for f_t, p_t in zip(run_non_overlap(ft), run_non_overlap(pt)):
        assert_tensors_close(f_t, p_t, atol=0.0, rtol=0.0)


def test_noncontiguous_view_reshape_matmul_and_backward_parity():
    def run_noncontig(backend):
        x = backend.arange(12, dtype=backend.float64).reshape(3, 4).detach().requires_grad_(True)
        w = backend.arange(15, dtype=backend.float64).reshape(3, 5).detach().requires_grad_(True)
        x_t = x.t()  # (4, 3), non-contiguous
        assert not x_t.is_contiguous()
        with pytest.raises(RuntimeError):
            x_t.view(12)
        flat = x_t.reshape(12)
        # Matmul and reduction directly on non-contiguous views
        mm_out = x_t @ w  # (4, 5)
        sliced = mm_out[::2, 1:4]  # non-contiguous stepped slice
        loss = (sliced.sum() + flat.mean())
        loss.backward()
        return flat, mm_out, sliced, loss, x.grad, w.grad

    for f_t, p_t in zip(run_noncontig(ft), run_noncontig(pt)):
        assert_tensors_close(f_t, p_t, atol=1e-11, rtol=1e-10)


def test_autograd_inplace_guards_and_version_counter_parity():
    for backend in (pt, ft):
        # 1. Leaf tensor requiring grad cannot be mutated in-place outside no_grad
        a = backend.tensor([1.0, 2.0, 3.0], requires_grad=True)
        with pytest.raises(RuntimeError):
            a.add_(1.0)
        with pytest.raises(RuntimeError):
            a[:2].mul_(2.0)

        # 2. Saved tensor modified in-place directly -> backward RuntimeError
        b = backend.tensor([2.0, 3.0], requires_grad=True)
        y = b * 2.0
        z = (y * y).sum()
        y.add_(1.0)
        with pytest.raises(RuntimeError):
            z.backward()

        # 3. Saved tensor modified in-place via an aliased view -> backward RuntimeError
        c = backend.tensor([2.0, 3.0, 4.0], requires_grad=True)
        y2 = c.sigmoid()
        z2 = (y2 * 3.0).sum()
        y2[1:3].fill_(0.5)
        with pytest.raises(RuntimeError):
            z2.backward()

        # 4. Double backward without retain_graph=True raises RuntimeError
        d = backend.tensor([1.0, 2.0], requires_grad=True)
        loss = (d * d).sum()
        loss.backward()
        with pytest.raises(RuntimeError):
            loss.backward()

    # 5. Safe non-leaf in-place (add_ & relu_) + retain_grad + retain_graph=True parity
    def run_safe_inplace(backend):
        x = backend.tensor([-1.5, 0.5, 2.0], dtype=backend.float64, requires_grad=True)
        y = x * 2.0
        y.retain_grad()
        y.add_(0.5)
        y.relu_()
        loss = y.sum()
        loss.backward(retain_graph=True)
        g1 = x.grad.detach().clone()
        loss.backward()
        g2 = x.grad.detach().clone()
        return y.detach().clone(), g1, g2

    for f_t, p_t in zip(run_safe_inplace(ft), run_safe_inplace(pt)):
        assert_tensors_close(f_t, p_t, atol=1e-12, rtol=1e-11)


# ── 5. Dtype Promotion Matrix Parity ──


def test_dtype_promotion_matrix_parity():
    names = ["bool", "int32", "int64", "float32", "float64"]
    for a in names:
        for b in names:
            p_res = _dtype_name(pt.promote_types(_dtype_of(pt, a), _dtype_of(pt, b)))
            f_res = _dtype_name(ft.promote_types(_dtype_of(ft, a), _dtype_of(ft, b)))
            assert f_res == p_res, f"promote_types({a}, {b}): ft={f_res} vs pt={p_res}"

            pt_a = pt.ones(2, dtype=_dtype_of(pt, a))
            pt_b = pt.ones(2, dtype=_dtype_of(pt, b))
            ft_a = ft.ones(2, dtype=_dtype_of(ft, a))
            ft_b = ft.ones(2, dtype=_dtype_of(ft, b))

            assert _dtype_name((ft_a + ft_b).dtype) == _dtype_name((pt_a + pt_b).dtype)
            assert _dtype_name((ft_a * ft_b).dtype) == _dtype_name((pt_a * pt_b).dtype)
            assert _dtype_name((ft_a / ft_b).dtype) == _dtype_name((pt_a / pt_b).dtype)

    # Scalar + tensor promotion matrix
    for dt_name in names:
        for sc in (1, 1.5, True):
            p_r = pt.ones(2, dtype=_dtype_of(pt, dt_name)) + sc
            f_r = ft.ones(2, dtype=_dtype_of(ft, dt_name)) + sc
            assert _dtype_name(f_r.dtype) == _dtype_name(p_r.dtype), f"{dt_name} + {sc!r}"


# ── 6. Invalid Shapes / Dtypes / Args Error Parity ──


def test_invalid_shapes_dtypes_and_args_error_parity():
    cases = [
        ("matmul_shape", lambda b: b.zeros(2, 3) @ b.zeros(4, 2), RuntimeError),
        ("broadcast_shape", lambda b: b.zeros(2, 3) + b.zeros(2, 4), RuntimeError),
        ("view_numel", lambda b: b.zeros(2, 3).view(5), RuntimeError),
        ("neg_dim_zeros", lambda b: b.zeros(2, -1), RuntimeError),
        ("ragged_tensor", lambda b: b.tensor([[1.0, 2.0], [3.0]]), ValueError),
        ("dim_oob", lambda b: b.zeros(2, 3).sum(dim=5), IndexError),
        ("neg_slice_step", lambda b: b.arange(5)[::-1], ValueError),
        ("as_strided_oob", lambda b: b.arange(4, dtype=b.float32).as_strided((3, 3), (2, 1)), RuntimeError),
        ("int_requires_grad", lambda b: b.tensor([1, 2], dtype=b.int64, requires_grad=True), RuntimeError),
        ("non_scalar_backward", lambda b: b.ones(2, requires_grad=True).backward(), RuntimeError),
        ("mean_int64", lambda b: b.arange(4).mean(), RuntimeError),
        ("ce_target_oob", lambda b: b.nn.functional.cross_entropy(b.zeros(2, 3), b.tensor([0, 5], dtype=b.int64)), IndexError),
        ("cat_mismatch", lambda b: b.cat([b.zeros(2, 3), b.zeros(2, 4)], dim=0), RuntimeError),
        ("stack_mismatch", lambda b: b.stack([b.zeros(2, 3), b.zeros(3, 2)], dim=0), RuntimeError),
        ("bad_opt_lr", lambda b: b.optim.SGD([b.nn.Parameter(b.ones(2))], lr=-0.1), ValueError),
        ("bad_adam_beta", lambda b: b.optim.Adam([b.nn.Parameter(b.ones(2))], betas=(1.5, 0.999)), ValueError),
        ("bad_nesterov", lambda b: b.optim.SGD([b.nn.Parameter(b.ones(2))], lr=0.1, momentum=0.0, nesterov=True), ValueError),
    ]
    for name, fn, expected_exc in cases:
        with pytest.raises(expected_exc):
            fn(pt)
        with pytest.raises(expected_exc):
            fn(ft)


# ── 7. Negative Controls: Unsupported Ops Must Raise NotImplementedError ──


def test_unsupported_operations_fail_closed_with_not_implemented():
    t = ft.zeros(2, 2, requires_grad=True)
    unsupported = [
        lambda: getattr(ft, "conv2d"),
        lambda: getattr(ft, "einsum"),
        lambda: getattr(ft, "fft"),
        lambda: getattr(ft.nn, "Conv2d"),
        lambda: getattr(ft.nn, "BatchNorm2d"),
        lambda: getattr(ft.nn.functional, "conv2d"),
        lambda: getattr(ft.nn.functional, "scaled_dot_product_attention"),
        lambda: getattr(ft.optim, "RMSprop"),
        lambda: getattr(ft.optim, "LBFGS"),
        lambda: getattr(t, "svd"),
        lambda: getattr(t, "qr"),
        lambda: t.to("cuda"),
        lambda: ft.zeros(2, device="cuda"),
        lambda: t.sum().backward(create_graph=True),
        lambda: ft.autograd.grad(t.sum(), t, create_graph=True),
    ]
    for thunk in unsupported:
        with pytest.raises(NotImplementedError):
            thunk()


# ── 8. Separate Coverage Report (Binding vs Kernel) ──


def test_separate_binding_and_kernel_coverage_report():
    report = ft.coverage_report()
    assert report["execution_mode"] == "native-rust-strict"
    assert report["fallback_to_pytorch_or_numpy"] is False
    assert "binding_coverage" in report
    assert "kernel_coverage" in report
    assert report["binding_coverage"]["implemented_symbol_count"] > 0
    assert report["binding_coverage"]["explicit_unsupported_symbol_count"] > 0
    assert report["kernel_coverage"]["bound_rust_kernel_families_count"] > 0
    assert report["kernel_coverage"]["unbound_rust_kernel_families_count"] > 0
    # Binding symbols and kernel families are distinctly tracked
    assert report["binding_coverage"] != report["kernel_coverage"]


# ── 9. Additional Parity: Batched Matmul, Multi-Group Optim, Sequential, View Backward ──


def test_batched_matmul_and_view_backward_parity():
    gen = pt.Generator().manual_seed(555)
    v1 = pt.randn(4, generator=gen, dtype=pt.float64).tolist()
    v2 = pt.randn(4, generator=gen, dtype=pt.float64).tolist()
    m1 = pt.randn(3, 4, generator=gen, dtype=pt.float64).tolist()
    b1 = pt.randn(2, 1, 3, 4, generator=gen, dtype=pt.float64).tolist()
    b2 = pt.randn(1, 3, 4, 2, generator=gen, dtype=pt.float64).tolist()

    def run_all(backend):
        a = backend.tensor(v1, dtype=backend.float64, requires_grad=True)
        b = backend.tensor(v2, dtype=backend.float64, requires_grad=True)
        m = backend.tensor(m1, dtype=backend.float64, requires_grad=True)
        x = backend.tensor(b1, dtype=backend.float64, requires_grad=True)
        y = backend.tensor(b2, dtype=backend.float64, requires_grad=True)

        dot = a @ b  # 1D @ 1D -> 0D
        mv = m @ a  # 2D @ 1D -> 1D
        vm = b @ m.t()  # 1D @ 2D -> 1D
        batched = x @ y  # [2, 1, 3, 4] @ [1, 3, 4, 2] -> [2, 3, 3, 2]
        # Overlapping as_strided forward & backward (accumulation into aliased input cells)
        s = a.as_strided((2, 3), (1, 1)).sum()
        exp_sum = a.unsqueeze(0).expand(3, 4).squeeze(0).sum()
        loss = dot + mv.sum() + vm.sum() + batched.sum() + s + exp_sum
        loss.backward()
        return dot, mv, vm, batched, a.grad, b.grad, m.grad, x.grad, y.grad

    for idx, (f_t, p_t) in enumerate(zip(run_all(ft), run_all(pt))):
        assert_tensors_close(f_t, p_t, atol=1e-11, rtol=1e-10, msg=f"batched/view item {idx}")


def test_multi_param_group_lr_schedule_and_autograd_grad_parity():
    def run_multi(backend):
        w1 = backend.nn.Parameter(backend.tensor([[1.0, -0.5], [0.25, 0.75]], dtype=backend.float64))
        w2 = backend.nn.Parameter(backend.tensor([0.5, -1.0], dtype=backend.float64))
        opt = backend.optim.SGD(
            [
                {"params": [w1], "lr": 0.1, "momentum": 0.5},
                {"params": [w2], "lr": 0.02, "momentum": 0.0, "weight_decay": 0.01},
            ]
        )
        x = backend.tensor([[2.0, -1.0]], dtype=backend.float64)
        for step in range(2):
            if step == 1:
                opt.param_groups[0]["lr"] = 0.05
            opt.zero_grad()
            y = (x @ w1.t() + w2).pow(2).sum()
            y.backward()
            opt.step()

        # Verify autograd.grad with intermediate non-leaf input & allow_unused
        a = backend.tensor([1.0, 2.0], dtype=backend.float64, requires_grad=True)
        unused = backend.tensor([3.0, 4.0], dtype=backend.float64, requires_grad=True)
        mid = a * 3.0
        out = (mid * mid).sum()
        g_mid, g_unused = backend.autograd.grad(out, (mid, unused), allow_unused=True)
        assert g_unused is None
        with pytest.raises(RuntimeError):
            backend.autograd.grad(out, (mid, unused), allow_unused=False)
        return w1.detach().clone(), w2.detach().clone(), g_mid

    for idx, (f_t, p_t) in enumerate(zip(run_multi(ft), run_multi(pt))):
        assert_tensors_close(f_t, p_t, atol=1e-12, rtol=1e-11, msg=f"multi-group/autograd item {idx}")


def test_nested_grad_mode_and_sequential_state_dict_parity():
    for backend in (pt, ft):
        assert backend.is_grad_enabled() is True
        with backend.no_grad():
            assert backend.is_grad_enabled() is False
            with backend.enable_grad():
                assert backend.is_grad_enabled() is True
                x = backend.tensor([2.0], requires_grad=True)
                y = x * 3.0
                assert y.requires_grad is True
            assert backend.is_grad_enabled() is False
        assert backend.is_grad_enabled() is True

        seq = backend.nn.Sequential(
            backend.nn.Linear(3, 4),
            backend.nn.ReLU(),
            backend.nn.Linear(4, 2),
        )
        sd = seq.state_dict()
        assert list(sd.keys()) == ["0.weight", "0.bias", "2.weight", "2.bias"]
        with pytest.raises(RuntimeError):
            seq.load_state_dict({"0.weight": sd["0.weight"]}, strict=True)
        res = seq.load_state_dict({"0.weight": sd["0.weight"], "extra": sd["0.bias"]}, strict=False)
        assert set(res.missing_keys) == {"0.bias", "2.weight", "2.bias"}
        assert res.unexpected_keys == ["extra"]

