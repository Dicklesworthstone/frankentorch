"""Standalone verification suite for the installed `frankentorch` wheel.

Runs using ONLY the Python standard library and `frankentorch` (ZERO PyTorch,
ZERO NumPy). When `FT_REQUIRE_NO_TORCH_NUMPY=1` is set (the isolated-venv gate),
asserts that neither `torch` nor `numpy` is importable in the environment.
"""

from __future__ import annotations

import gc
import importlib
import math
import os
import sys
import unittest
import weakref

import frankentorch as torch
import frankentorch.nn as nn
import frankentorch.nn.functional as F
import frankentorch.optim as optim


def _flatten(val):
    if isinstance(val, list):
        out = []
        for x in val:
            out.extend(_flatten(x))
        return out
    return [val]


def assert_close(tc: unittest.TestCase, actual, expected, atol: float = 1e-5, rtol: float = 1e-4):
    a_flat = _flatten(actual.tolist() if isinstance(actual, torch.Tensor) else actual)
    e_flat = _flatten(expected.tolist() if isinstance(expected, torch.Tensor) else expected)
    tc.assertEqual(len(a_flat), len(e_flat))
    for i, (a, e) in enumerate(zip(a_flat, e_flat)):
        tol = atol + rtol * abs(float(e))
        tc.assertLessEqual(
            abs(float(a) - float(e)),
            tol,
            f"element {i}: actual={a}, expected={e}, diff={abs(float(a) - float(e))}, tol={tol}",
        )


class TestIsolatedFrankenTorch(unittest.TestCase):
    def test_01_isolated_environment_has_no_torch_or_numpy(self):
        if os.environ.get("FT_REQUIRE_NO_TORCH_NUMPY") == "1":
            with self.assertRaises(ModuleNotFoundError):
                importlib.import_module("torch")
            with self.assertRaises(ModuleNotFoundError):
                importlib.import_module("numpy")

    def test_02_creation_dtypes_and_rng_determinism(self):
        torch.manual_seed(12345)
        a = torch.randn(3, 4, dtype=torch.float64)
        torch.manual_seed(12345)
        b = torch.randn(3, 4, dtype=torch.float64)
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(a.shape, (3, 4))
        self.assertEqual(a.dtype, torch.float64)

        self.assertEqual(torch.arange(5).tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(torch.arange(5).dtype, torch.int64)
        self.assertEqual(torch.zeros(2, 3).tolist(), [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        self.assertEqual(torch.ones((2, 2), dtype=torch.int32).tolist(), [[1, 1], [1, 1]])
        self.assertEqual(torch.full((2, 2), 3.5).tolist(), [[3.5, 3.5], [3.5, 3.5]])
        self.assertEqual(torch.promote_types(torch.int32, torch.float32), torch.float32)
        self.assertEqual(torch.promote_types(torch.float32, torch.float64), torch.float64)
        self.assertEqual(torch.promote_types(torch.bool, torch.int64), torch.int64)

    def test_03_shared_storage_views_aliasing_and_lifetime(self):
        base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        v_slice = base[:, 1:3]
        v_trans = base.t()
        v_narrow = base.narrow(0, 1, 2)
        v_detach = base.detach()

        # All views share the exact same Rust-owned backing storage
        base_sid = base.storage_id()
        base_ptr = base.untyped_storage().data_ptr()
        for v in (v_slice, v_trans, v_narrow, v_detach):
            self.assertEqual(v.storage_id(), base_sid)
            self.assertEqual(v.untyped_storage().data_ptr(), base_ptr)

        self.assertEqual(v_slice.storage_offset(), 1)
        self.assertEqual(v_slice.stride(), (4, 1))
        self.assertFalse(v_slice.is_contiguous())
        self.assertEqual(v_trans.stride(), (1, 4))
        self.assertFalse(v_trans.is_contiguous())

        # Mutate slice in-place -> immediately visible in base, transpose, narrow, detach + version bumps
        ver0 = base._version
        v_slice.add_(100.0)
        self.assertEqual(base._version, ver0 + 1)
        self.assertEqual(v_trans._version, ver0 + 1)
        self.assertEqual(base[0, 1].item(), 101.0)
        self.assertEqual(v_trans[1, 0].item(), 101.0)
        self.assertEqual(v_narrow[0, 1].item(), 105.0)
        self.assertEqual(v_detach[2, 2].item(), 110.0)

        # Lifetime ownership: delete base and GC it; views keep storage alive & writable
        base_ref = weakref.ref(base)
        del base, v_trans, v_narrow, v_detach
        gc.collect()
        self.assertIsNone(base_ref())
        self.assertEqual(v_slice.tolist(), [[101.0, 102.0], [105.0, 106.0], [109.0, 110.0]])
        v_slice.mul_(2.0)
        self.assertEqual(v_slice.tolist(), [[202.0, 204.0], [210.0, 212.0], [218.0, 220.0]])

    def test_04_overlap_noncontiguous_and_inplace_safety(self):
        x = torch.arange(6, dtype=torch.float32)
        # Overlapping views must reject in-place writes
        with self.assertRaises(RuntimeError):
            x[:3].expand(2, 3).add_(1.0)
        with self.assertRaises(RuntimeError):
            x.as_strided((3, 3), (1, 1)).add_(1.0)
        # Non-overlapping strided view is allowed
        non_overlap = x.as_strided((2, 2), (2, 3))
        non_overlap.add_(10.0)
        self.assertEqual(x.tolist(), [10.0, 1.0, 12.0, 13.0, 4.0, 15.0])

        # Non-contiguous view error vs reshape success
        m = torch.arange(6, dtype=torch.float32).reshape(2, 3).t()
        self.assertFalse(m.is_contiguous())
        with self.assertRaises(RuntimeError):
            m.view(6)
        self.assertEqual(m.reshape(6).tolist(), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0])

        # Partial memory overlap (x.add_(x.t()) / x[:3].add_(x[1:4])) rejected; exact/disjoint allowed
        sq = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        with self.assertRaises(RuntimeError):
            sq.add_(sq.t())
        with self.assertRaises(RuntimeError):
            sq.copy_(sq.t())
        sq.add_(sq)
        self.assertEqual(sq.tolist(), [[2.0, 4.0], [6.0, 8.0]])
        disjoint = torch.arange(6, dtype=torch.float32)
        disjoint[:2].add_(disjoint[2:4])
        self.assertEqual(disjoint.tolist(), [2.0, 4.0, 2.0, 3.0, 4.0, 5.0])

    def test_05_autograd_version_checks_and_gradcheck(self):
        # Leaf with grad rejects in-place outside no_grad
        a = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        with self.assertRaises(RuntimeError):
            a.add_(1.0)
        with self.assertRaises(RuntimeError):
            a[:2].add_(1.0)

        # Saved tensor version bump via aliased view triggers RuntimeError on backward
        b = torch.tensor([2.0, 3.0, 4.0], requires_grad=True)
        y = b * 2.0
        z = (y * y).sum()
        y_view = y[0:2]
        y_view.add_(1.0)
        with self.assertRaises(RuntimeError):
            z.backward()

        # Finite-difference gradcheck in float64 on composed non-contiguous + LayerNorm + GELU + Linear
        torch.manual_seed(7)
        x = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
        w = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
        bias = torch.randn(2, dtype=torch.float64, requires_grad=True)
        ln_w = torch.ones(4, dtype=torch.float64, requires_grad=True)
        ln_b = torch.zeros(4, dtype=torch.float64, requires_grad=True)

        def fn(inp, weight, b_vec, gamma, beta):
            h = F.layer_norm(inp, (4,), gamma, beta, eps=1e-5)
            h = F.gelu(h)
            out = F.linear(h, weight, b_vec)
            return F.log_softmax(out, dim=-1).sum()

        self.assertTrue(torch.autograd.gradcheck(fn, (x, w, bias, ln_w, ln_b)))

    def test_06_mlp_training_and_state_dict_roundtrip(self):
        torch.reset_dispatch_counters()
        torch.manual_seed(42)

        model = nn.Sequential(
            nn.Linear(4, 8),
            nn.LayerNorm(8),
            nn.GELU(),
            nn.Linear(8, 3),
        )
        optimizer = optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-2)
        criterion = nn.CrossEntropyLoss()

        x = torch.randn(5, 4)
        targets = torch.tensor([0, 1, 2, 1, 0], dtype=torch.int64)

        losses = []
        for _ in range(4):
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, targets)
            self.assertEqual(loss.shape, ())
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        self.assertLess(losses[-1], losses[0])

        # Verify state_dict round-trip for model and optimizer
        sd = model.state_dict()
        opt_sd = optimizer.state_dict()
        self.assertIn(0, opt_sd["state"])
        self.assertEqual(int(opt_sd["state"][0]["step"].item()), 4)

        model2 = nn.Sequential(
            nn.Linear(4, 8),
            nn.LayerNorm(8),
            nn.GELU(),
            nn.Linear(8, 3),
        )
        model2.load_state_dict(sd)
        with torch.no_grad():
            model.eval()
            model2.eval()
            out1 = model(x)
            out2 = model2(x)
            self.assertIsNone(out1.grad_fn)
            self.assertFalse(out1.requires_grad)
            assert_close(self, out1, out2, atol=0.0, rtol=0.0)

        # Verify real Rust execution counters & separate coverage report
        report = torch.coverage_report()
        self.assertFalse(report["fallback_to_pytorch_or_numpy"])
        self.assertEqual(report["execution_mode"], "native-rust-strict")
        self.assertGreater(report["binding_coverage"]["implemented_symbol_count"], 50)
        self.assertGreater(report["kernel_coverage"]["bound_rust_kernel_families_count"], 10)
        self.assertGreater(report["kernel_coverage"]["unbound_rust_kernel_families_count"], 5)
        counters = report["runtime_dispatch_counters"]
        self.assertGreater(counters["ft_core_calls"], 0)
        self.assertGreater(counters["ft_kernel_cpu_calls"], 0)
        self.assertGreater(counters["ft_api_calls"], 0)
        self.assertGreater(counters["ft_optim_steps"], 0)
        self.assertGreater(counters["autograd_backward_calls"], 0)

    def test_07_unsupported_ops_raise_not_implemented_never_silent(self):
        t = torch.zeros(2, 2, requires_grad=True)
        for thunk in [
            lambda: getattr(torch, "conv2d"),
            lambda: getattr(torch, "einsum"),
            lambda: getattr(nn, "Conv2d"),
            lambda: getattr(F, "conv2d"),
            lambda: getattr(optim, "RMSprop"),
            lambda: getattr(t, "svd"),
            lambda: t.to("cuda"),
            lambda: torch.zeros(2, device="cuda"),
            lambda: t.sum().backward(create_graph=True),
            lambda: torch.autograd.grad(t.sum(), t, create_graph=True),
        ]:
            with self.assertRaises(NotImplementedError):
                thunk()


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestIsolatedFrankenTorch)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
