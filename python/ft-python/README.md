# `frankentorch` Optional Python Adapter (`python/ft-python`)

This package is an **optional, standalone Python extension adapter** (`maturin` + `PyO3`) that exposes a declared CPU tensor, neural-network module, autograd, and optimizer subset of FrankenTorch to Python (`import frankentorch as torch`) **without coupling `frankentorch-kernel-cpu` or any Rust workspace consumer to Python or libtorch**.

## Dependency Boundary Guarantee

- `python/ft-python` is explicitly excluded from the root Rust workspace (`exclude = ["python/ft-python"]` in root `Cargo.toml`) and carries its own `[workspace]` table.
- `crates/ft-kernel-cpu/Cargo.toml` and all existing Rust workspace crates are untouched and contain **zero** `pyo3`, Python, `torch`, or `libtorch` dependencies.
- The Python package has **zero runtime dependency on PyTorch or NumPy**; all numeric kernels, dtype promotions, metadata validation, and optimizer steps execute in native Rust (`frankentorch-core`, `frankentorch-kernel-cpu`, `frankentorch-autograd`, `frankentorch-api`, `ft-optim`).
- Any operator, module, device, or option outside the declared subset fails closed with an explicit `NotImplementedError` rather than silently succeeding through an empty wrapper or delegating to PyTorch/NumPy.

## Storage Ownership, View Aliasing, and Autograd Contract

- Every Python `Tensor` holds Rust-owned shared storage (`Arc<RwLock<SharedStorage>>`) with:
  - a stable monotonic `storage_id()` and backing `untyped_storage().data_ptr()`,
  - a monotonic `_version` counter incremented on every in-place mutation,
  - exact `(shape, strides, storage_offset)` validated via `ft_core::TensorMeta`,
  - zero-copy view aliasing (`view`, `reshape` when stride-compatible, `transpose`, `t`, `permute`, `narrow`, basic slicing `__getitem__`, `squeeze`, `unsqueeze`, `expand`, `as_strided`, `detach`),
  - lifetime ownership where views keep backing `SharedStorage` alive even after the base Python `Tensor` is deleted and garbage-collected (`del base; gc.collect()`),
  - internal-overlap detection rejecting in-place mutations on overlapping views (both zero-stride broadcast views like `expand` and overlapping `as_strided` views),
  - autograd leaf-mutation guards and saved-tensor version-counter mismatch detection raising `RuntimeError` during `backward()` / `autograd.grad()`.

## Separate Coverage Reporting (Binding vs Kernel)

Call `frankentorch.coverage_report()` to inspect:

1. **`binding_coverage`**: exact declared Python API surface implemented vs explicitly unsupported surfaces that raise `NotImplementedError`.
2. **`kernel_coverage`**: underlying Rust crate kernel families bound by this adapter vs Rust kernel families present in the workspace crates (`conv2d`, `sdpa`, `group_norm`, `batch_norm`, `linalg`, `sparse`, additional optimizers, CUDA/Metal) that are not yet exposed in Python.
3. **`runtime_dispatch_counters`**: live atomic counters (`ft_core_calls`, `ft_kernel_cpu_calls`, `ft_api_calls`, `ft_optim_steps`, `autograd_backward_calls`) confirming real Rust execution.

## Building and Verifying

```bash
# 1. Build installable wheel
uvx --quiet maturin build --release -m python/ft-python/Cargo.toml -o dist/

# 2. Verify wheel in an isolated venv (ZERO PyTorch / ZERO NumPy)
uv venv /tmp/ft-isolated --python 3.14
uv pip install --python /tmp/ft-isolated/bin/python dist/frankentorch-*.whl
/tmp/ft-isolated/bin/python python/ft-python/tests/test_isolated_smoke.py

# 3. Run differential acceptance suite against pinned PyTorch
python3 -m pytest -v python/ft-python/tests/test_pytorch_parity.py

# 4. Verify zero Python/libtorch coupling on Rust CPU kernel consumer
cargo tree -p frankentorch-kernel-cpu --no-default-features --features caller-profile
cargo tree -p frankentorch-kernel-cpu
cargo +stable check --locked -p frankentorch-core -p frankentorch-kernel-cpu
cargo +stable test --locked -p frankentorch-kernel-cpu --no-default-features --features caller-profile --test caller_profile_acceptance
```
