mod autograd;
mod error;
mod ops;
mod optim;
mod storage;
mod tensor;

use std::sync::Arc;

use ft_core::DType;
use pyo3::exceptions::{PyNotImplementedError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::autograd::{
    TensorInner, get_default_dtype, is_grad_enabled, reset_dispatch_counters, run_backward,
    set_default_dtype, set_grad_enabled, snapshot_dispatch_counters,
};
use crate::error::FtPyError;
use crate::ops::{BinaryKind, ScalarKind, UnaryKind};
use crate::optim::{AdamConfig, ExportedParamState, RustOptimizerHandle, SgdConfig};
use crate::tensor::{
    PyDType, PyGradFn, PyTensor, PyUntypedStorage, extract_dtype, extract_shape_usize,
    tensor_from_py_data,
};

// ── Creation Functions ──────────────────────────────────────────────────

#[pyfunction(name = "tensor")]
#[pyo3(signature = (data, *, dtype=None, requires_grad=false, device=None))]
fn make_tensor(
    data: &Bound<'_, PyAny>,
    dtype: Option<&Bound<'_, PyAny>>,
    requires_grad: bool,
    device: Option<&str>,
) -> PyResult<PyTensor> {
    if let Some(dev) = device
        && !dev.eq_ignore_ascii_case("cpu")
    {
        return Err(PyNotImplementedError::new_err(format!(
            "tensor(..., device={dev:?}) is not implemented in the CPU-only FrankenTorch Python adapter"
        )));
    }
    let dt = extract_dtype(dtype)?;
    let inner = tensor_from_py_data(data, dt, requires_grad)?;
    Ok(PyTensor::wrap(inner))
}

#[pyfunction]
#[pyo3(signature = (*size, dtype=None, requires_grad=false, device=None))]
fn zeros(
    size: &Bound<'_, PyTuple>,
    dtype: Option<&Bound<'_, PyAny>>,
    requires_grad: bool,
    device: Option<&str>,
) -> PyResult<PyTensor> {
    ensure_cpu_device(device, "zeros")?;
    let shape = extract_shape_usize(size)?;
    let dt = extract_dtype(dtype)?.unwrap_or_else(get_default_dtype);
    Ok(PyTensor::wrap(ops::zeros(shape, dt, requires_grad)?))
}

#[pyfunction]
#[pyo3(signature = (*size, dtype=None, requires_grad=false, device=None))]
fn ones(
    size: &Bound<'_, PyTuple>,
    dtype: Option<&Bound<'_, PyAny>>,
    requires_grad: bool,
    device: Option<&str>,
) -> PyResult<PyTensor> {
    ensure_cpu_device(device, "ones")?;
    let shape = extract_shape_usize(size)?;
    let dt = extract_dtype(dtype)?.unwrap_or_else(get_default_dtype);
    Ok(PyTensor::wrap(ops::ones(shape, dt, requires_grad)?))
}

#[pyfunction]
#[pyo3(signature = (*size, dtype=None, requires_grad=false, device=None))]
fn empty(
    size: &Bound<'_, PyTuple>,
    dtype: Option<&Bound<'_, PyAny>>,
    requires_grad: bool,
    device: Option<&str>,
) -> PyResult<PyTensor> {
    ensure_cpu_device(device, "empty")?;
    let shape = extract_shape_usize(size)?;
    let dt = extract_dtype(dtype)?.unwrap_or_else(get_default_dtype);
    Ok(PyTensor::wrap(ops::empty(shape, dt, requires_grad)?))
}

#[pyfunction]
#[pyo3(signature = (size, fill_value, *, dtype=None, requires_grad=false, device=None))]
fn full(
    size: &Bound<'_, PyAny>,
    fill_value: &Bound<'_, PyAny>,
    dtype: Option<&Bound<'_, PyAny>>,
    requires_grad: bool,
    device: Option<&str>,
) -> PyResult<PyTensor> {
    ensure_cpu_device(device, "full")?;
    let signed: Vec<isize> = size.extract()?;
    let mut shape = Vec::with_capacity(signed.len());
    for d in signed {
        if d < 0 {
            return Err(FtPyError::runtime(format!(
                "Trying to create tensor with negative dimension {d}"
            ))
            .into());
        }
        shape.push(usize::try_from(d).map_err(|_| FtPyError::runtime("invalid dimension"))?);
    }
    let (val, inferred) = if fill_value.is_instance_of::<pyo3::types::PyBool>() {
        let b: bool = fill_value.extract()?;
        (if b { 1.0 } else { 0.0 }, DType::Bool)
    } else if fill_value.is_instance_of::<pyo3::types::PyInt>() {
        let i: i64 = fill_value.extract()?;
        #[allow(clippy::cast_precision_loss)]
        (i as f64, DType::I64)
    } else if fill_value.is_instance_of::<pyo3::types::PyFloat>() {
        let f: f64 = fill_value.extract()?;
        (f, get_default_dtype())
    } else {
        return Err(PyTypeError::new_err(
            "full() fill_value must be a number or bool",
        ));
    };
    let dt = extract_dtype(dtype)?.unwrap_or(inferred);
    Ok(PyTensor::wrap(ops::full(shape, val, dt, requires_grad)?))
}

#[pyfunction]
#[pyo3(signature = (start, end=None, step=None, *, dtype=None, requires_grad=false, device=None))]
fn arange(
    start: &Bound<'_, PyAny>,
    end: Option<&Bound<'_, PyAny>>,
    step: Option<&Bound<'_, PyAny>>,
    dtype: Option<&Bound<'_, PyAny>>,
    requires_grad: bool,
    device: Option<&str>,
) -> PyResult<PyTensor> {
    ensure_cpu_device(device, "arange")?;
    let mut any_float = start.is_instance_of::<pyo3::types::PyFloat>();
    let (s, e) = match end {
        Some(e_obj) if !e_obj.is_none() => {
            any_float |= e_obj.is_instance_of::<pyo3::types::PyFloat>();
            (start.extract::<f64>()?, e_obj.extract::<f64>()?)
        }
        _ => (0.0, start.extract::<f64>()?),
    };
    let st = match step {
        Some(st_obj) if !st_obj.is_none() => {
            any_float |= st_obj.is_instance_of::<pyo3::types::PyFloat>();
            st_obj.extract::<f64>()?
        }
        _ => 1.0,
    };
    let dt = extract_dtype(dtype)?.unwrap_or_else(|| {
        if any_float {
            get_default_dtype()
        } else {
            DType::I64
        }
    });
    Ok(PyTensor::wrap(ops::arange(s, e, st, dt, requires_grad)?))
}

#[pyfunction]
#[pyo3(signature = (*size, dtype=None, requires_grad=false, device=None))]
fn randn(
    size: &Bound<'_, PyTuple>,
    dtype: Option<&Bound<'_, PyAny>>,
    requires_grad: bool,
    device: Option<&str>,
) -> PyResult<PyTensor> {
    ensure_cpu_device(device, "randn")?;
    let shape = extract_shape_usize(size)?;
    let dt = extract_dtype(dtype)?.unwrap_or_else(get_default_dtype);
    Ok(PyTensor::wrap(ops::randn(shape, dt, requires_grad)?))
}

#[pyfunction]
#[pyo3(signature = (*size, dtype=None, requires_grad=false, device=None))]
fn rand(
    size: &Bound<'_, PyTuple>,
    dtype: Option<&Bound<'_, PyAny>>,
    requires_grad: bool,
    device: Option<&str>,
) -> PyResult<PyTensor> {
    ensure_cpu_device(device, "rand")?;
    let shape = extract_shape_usize(size)?;
    let dt = extract_dtype(dtype)?.unwrap_or_else(get_default_dtype);
    Ok(PyTensor::wrap(ops::rand(shape, dt, requires_grad)?))
}

#[pyfunction]
fn manual_seed(seed: i64) -> PyResult<i64> {
    #[allow(clippy::cast_sign_loss)]
    ops::manual_seed(seed as u64)?;
    Ok(seed)
}

fn ensure_cpu_device(device: Option<&str>, op: &str) -> PyResult<()> {
    if let Some(dev) = device
        && !dev.eq_ignore_ascii_case("cpu")
    {
        return Err(PyNotImplementedError::new_err(format!(
            "{op}(..., device={dev:?}) is not implemented in the CPU-only FrankenTorch Python adapter"
        )));
    }
    Ok(())
}

// ── Global Grad & Default Dtype Controls ────────────────────────────────

#[pyfunction]
fn is_grad_enabled_fn() -> bool {
    is_grad_enabled()
}

#[pyfunction]
fn set_grad_enabled_fn(mode: bool) -> bool {
    set_grad_enabled(mode)
}

#[pyfunction]
fn get_default_dtype_fn() -> PyDType {
    PyDType::new(get_default_dtype())
}

#[pyfunction]
fn set_default_dtype_fn(dtype: &Bound<'_, PyAny>) -> PyResult<()> {
    let dt = extract_dtype(Some(dtype))?
        .ok_or_else(|| PyTypeError::new_err("dtype must not be None"))?;
    set_default_dtype(dt)?;
    Ok(())
}

#[pyfunction]
fn promote_types(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<PyDType> {
    let da = extract_dtype(Some(a))?.ok_or_else(|| PyTypeError::new_err("invalid dtype a"))?;
    let db = extract_dtype(Some(b))?.ok_or_else(|| PyTypeError::new_err("invalid dtype b"))?;
    Ok(PyDType::new(ops::promote_tensor_dtypes(da, db)))
}

// ── Top-Level Math, NN Functional & Autograd Ops ────────────────────────

#[pyfunction]
#[pyo3(signature = (a, b, *, alpha=1.0))]
fn add(a: &PyTensor, b: &Bound<'_, PyAny>, alpha: f64) -> PyResult<PyTensor> {
    if let Ok(rhs) = b.extract::<PyRef<'_, PyTensor>>() {
        return Ok(PyTensor::wrap(ops::binary_op(
            &a.inner,
            &rhs.inner,
            BinaryKind::Add,
            alpha,
        )?));
    }
    if b.is_instance_of::<pyo3::types::PyBool>() {
        let v: bool = b.extract()?;
        return Ok(PyTensor::wrap(ops::binary_scalar_op(
            &a.inner,
            if v { 1.0 } else { 0.0 },
            ScalarKind::Bool,
            BinaryKind::Add,
            alpha,
            false,
        )?));
    }
    if b.is_instance_of::<pyo3::types::PyInt>() {
        let v: i64 = b.extract()?;
        #[allow(clippy::cast_precision_loss)]
        return Ok(PyTensor::wrap(ops::binary_scalar_op(
            &a.inner,
            v as f64,
            ScalarKind::Int,
            BinaryKind::Add,
            alpha,
            false,
        )?));
    }
    if b.is_instance_of::<pyo3::types::PyFloat>() {
        let v: f64 = b.extract()?;
        return Ok(PyTensor::wrap(ops::binary_scalar_op(
            &a.inner,
            v,
            ScalarKind::Float,
            BinaryKind::Add,
            alpha,
            false,
        )?));
    }
    Err(PyTypeError::new_err(
        "add() second argument must be Tensor or number",
    ))
}

#[pyfunction]
#[pyo3(signature = (a, b, *, alpha=1.0))]
fn sub(a: &PyTensor, b: &Bound<'_, PyAny>, alpha: f64) -> PyResult<PyTensor> {
    if let Ok(rhs) = b.extract::<PyRef<'_, PyTensor>>() {
        return Ok(PyTensor::wrap(ops::binary_op(
            &a.inner,
            &rhs.inner,
            BinaryKind::Sub,
            alpha,
        )?));
    }
    if b.is_instance_of::<pyo3::types::PyInt>() && !b.is_instance_of::<pyo3::types::PyBool>() {
        let v: i64 = b.extract()?;
        #[allow(clippy::cast_precision_loss)]
        return Ok(PyTensor::wrap(ops::binary_scalar_op(
            &a.inner,
            v as f64,
            ScalarKind::Int,
            BinaryKind::Sub,
            alpha,
            false,
        )?));
    }
    if b.is_instance_of::<pyo3::types::PyFloat>() {
        let v: f64 = b.extract()?;
        return Ok(PyTensor::wrap(ops::binary_scalar_op(
            &a.inner,
            v,
            ScalarKind::Float,
            BinaryKind::Sub,
            alpha,
            false,
        )?));
    }
    Err(PyTypeError::new_err(
        "sub() second argument must be Tensor or number",
    ))
}

#[pyfunction]
fn mul(a: &PyTensor, b: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
    if let Ok(rhs) = b.extract::<PyRef<'_, PyTensor>>() {
        return Ok(PyTensor::wrap(ops::binary_op(
            &a.inner,
            &rhs.inner,
            BinaryKind::Mul,
            1.0,
        )?));
    }
    if b.is_instance_of::<pyo3::types::PyInt>() && !b.is_instance_of::<pyo3::types::PyBool>() {
        let v: i64 = b.extract()?;
        #[allow(clippy::cast_precision_loss)]
        return Ok(PyTensor::wrap(ops::binary_scalar_op(
            &a.inner,
            v as f64,
            ScalarKind::Int,
            BinaryKind::Mul,
            1.0,
            false,
        )?));
    }
    if b.is_instance_of::<pyo3::types::PyFloat>() {
        let v: f64 = b.extract()?;
        return Ok(PyTensor::wrap(ops::binary_scalar_op(
            &a.inner,
            v,
            ScalarKind::Float,
            BinaryKind::Mul,
            1.0,
            false,
        )?));
    }
    Err(PyTypeError::new_err(
        "mul() second argument must be Tensor or number",
    ))
}

#[pyfunction]
fn div(a: &PyTensor, b: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
    if let Ok(rhs) = b.extract::<PyRef<'_, PyTensor>>() {
        return Ok(PyTensor::wrap(ops::binary_op(
            &a.inner,
            &rhs.inner,
            BinaryKind::Div,
            1.0,
        )?));
    }
    if b.is_instance_of::<pyo3::types::PyInt>() && !b.is_instance_of::<pyo3::types::PyBool>() {
        let v: i64 = b.extract()?;
        #[allow(clippy::cast_precision_loss)]
        return Ok(PyTensor::wrap(ops::binary_scalar_op(
            &a.inner,
            v as f64,
            ScalarKind::Int,
            BinaryKind::Div,
            1.0,
            false,
        )?));
    }
    if b.is_instance_of::<pyo3::types::PyFloat>() {
        let v: f64 = b.extract()?;
        return Ok(PyTensor::wrap(ops::binary_scalar_op(
            &a.inner,
            v,
            ScalarKind::Float,
            BinaryKind::Div,
            1.0,
            false,
        )?));
    }
    Err(PyTypeError::new_err(
        "div() second argument must be Tensor or number",
    ))
}

#[pyfunction]
fn neg(x: &PyTensor) -> PyResult<PyTensor> {
    Ok(PyTensor::wrap(ops::unary_op(&x.inner, UnaryKind::Neg)?))
}

#[pyfunction]
fn exp(x: &PyTensor) -> PyResult<PyTensor> {
    Ok(PyTensor::wrap(ops::unary_op(&x.inner, UnaryKind::Exp)?))
}

#[pyfunction]
fn log(x: &PyTensor) -> PyResult<PyTensor> {
    Ok(PyTensor::wrap(ops::unary_op(&x.inner, UnaryKind::Log)?))
}

#[pyfunction]
fn sqrt(x: &PyTensor) -> PyResult<PyTensor> {
    Ok(PyTensor::wrap(ops::unary_op(&x.inner, UnaryKind::Sqrt)?))
}

#[pyfunction]
fn matmul(a: &PyTensor, b: &PyTensor) -> PyResult<PyTensor> {
    Ok(PyTensor::wrap(ops::matmul(&a.inner, &b.inner)?))
}

#[pyfunction]
fn mm(a: &PyTensor, b: &PyTensor) -> PyResult<PyTensor> {
    Ok(PyTensor::wrap(ops::mm(&a.inner, &b.inner)?))
}

#[pyfunction]
#[pyo3(signature = (input, mat1, mat2, *, beta=1.0, alpha=1.0))]
fn addmm(
    input: &PyTensor,
    mat1: &PyTensor,
    mat2: &PyTensor,
    beta: f64,
    alpha: f64,
) -> PyResult<PyTensor> {
    Ok(PyTensor::wrap(ops::addmm(
        &input.inner,
        &mat1.inner,
        &mat2.inner,
        beta,
        alpha,
    )?))
}

#[pyfunction]
#[pyo3(signature = (input, weight, bias=None))]
fn functional_linear(
    input: &PyTensor,
    weight: &PyTensor,
    bias: Option<&PyTensor>,
) -> PyResult<PyTensor> {
    Ok(PyTensor::wrap(ops::linear(
        &input.inner,
        &weight.inner,
        bias.map(|b| &b.inner),
    )?))
}

#[pyfunction]
#[pyo3(signature = (input, inplace=false))]
fn functional_relu(input: &Bound<'_, PyTensor>, inplace: bool) -> PyResult<PyTensor> {
    if inplace {
        let borrowed = input.borrow();
        ops::relu_inplace(&borrowed.inner)?;
        return Ok(PyTensor::wrap(Arc::clone(&borrowed.inner)));
    }
    Ok(PyTensor::wrap(ops::unary_op(
        &input.borrow().inner,
        UnaryKind::Relu,
    )?))
}

#[pyfunction]
fn functional_tanh(input: &PyTensor) -> PyResult<PyTensor> {
    Ok(PyTensor::wrap(ops::unary_op(
        &input.inner,
        UnaryKind::Tanh,
    )?))
}

#[pyfunction]
fn functional_sigmoid(input: &PyTensor) -> PyResult<PyTensor> {
    Ok(PyTensor::wrap(ops::unary_op(
        &input.inner,
        UnaryKind::Sigmoid,
    )?))
}

#[pyfunction]
#[pyo3(signature = (input, approximate="none"))]
fn functional_gelu(input: &PyTensor, approximate: &str) -> PyResult<PyTensor> {
    let kind = match approximate {
        "none" => UnaryKind::GeluExact,
        "tanh" => UnaryKind::GeluTanh,
        other => {
            return Err(FtPyError::runtime(format!(
                "approximate argument must be either none or tanh, got {other}"
            ))
            .into());
        }
    };
    Ok(PyTensor::wrap(ops::unary_op(&input.inner, kind)?))
}

#[pyfunction]
#[pyo3(signature = (input, dim, *, dtype=None))]
fn functional_softmax(
    input: &PyTensor,
    dim: isize,
    dtype: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyTensor> {
    let dt = extract_dtype(dtype)?;
    Ok(PyTensor::wrap(ops::softmax(&input.inner, dim, false, dt)?))
}

#[pyfunction]
#[pyo3(signature = (input, dim, *, dtype=None))]
fn functional_log_softmax(
    input: &PyTensor,
    dim: isize,
    dtype: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyTensor> {
    let dt = extract_dtype(dtype)?;
    Ok(PyTensor::wrap(ops::softmax(&input.inner, dim, true, dt)?))
}

#[pyfunction]
#[pyo3(signature = (input, normalized_shape, weight=None, bias=None, eps=1e-5))]
fn functional_layer_norm(
    input: &PyTensor,
    normalized_shape: Vec<isize>,
    weight: Option<&PyTensor>,
    bias: Option<&PyTensor>,
    eps: f64,
) -> PyResult<PyTensor> {
    let mut norm_u = Vec::with_capacity(normalized_shape.len());
    for d in normalized_shape {
        if d <= 0 {
            return Err(FtPyError::runtime(format!(
                "layer_norm normalized_shape must contain positive ints, got {d}"
            ))
            .into());
        }
        norm_u
            .push(usize::try_from(d).map_err(|_| FtPyError::runtime("invalid normalized_shape"))?);
    }
    Ok(PyTensor::wrap(ops::layer_norm(
        &input.inner,
        norm_u,
        weight.map(|w| &w.inner),
        bias.map(|b| &b.inner),
        eps,
    )?))
}

#[pyfunction]
#[pyo3(signature = (input, target, *, reduction="mean"))]
fn functional_mse_loss(input: &PyTensor, target: &PyTensor, reduction: &str) -> PyResult<PyTensor> {
    Ok(PyTensor::wrap(ops::mse_loss(
        &input.inner,
        &target.inner,
        reduction,
    )?))
}

#[pyfunction]
#[pyo3(signature = (input, target, weight=None, ignore_index=-100, reduction="mean", label_smoothing=0.0))]
fn functional_cross_entropy(
    input: &PyTensor,
    target: &PyTensor,
    weight: Option<&PyTensor>,
    ignore_index: i64,
    reduction: &str,
    label_smoothing: f64,
) -> PyResult<PyTensor> {
    Ok(PyTensor::wrap(ops::cross_entropy(
        &input.inner,
        &target.inner,
        weight.map(|w| &w.inner),
        ignore_index,
        reduction,
        label_smoothing,
    )?))
}

#[pyfunction]
#[pyo3(signature = (tensors, dim=0))]
fn cat(tensors: Vec<PyRef<'_, PyTensor>>, dim: isize) -> PyResult<PyTensor> {
    let inners: Vec<Arc<TensorInner>> = tensors.iter().map(|t| Arc::clone(&t.inner)).collect();
    Ok(PyTensor::wrap(ops::cat(&inners, dim)?))
}

#[pyfunction]
#[pyo3(signature = (tensors, dim=0))]
fn stack(tensors: Vec<PyRef<'_, PyTensor>>, dim: isize) -> PyResult<PyTensor> {
    let inners: Vec<Arc<TensorInner>> = tensors.iter().map(|t| Arc::clone(&t.inner)).collect();
    Ok(PyTensor::wrap(ops::stack(&inners, dim)?))
}

#[pyfunction]
#[pyo3(signature = (input, min=None, max=None))]
fn clamp(input: &PyTensor, min: Option<f64>, max: Option<f64>) -> PyResult<PyTensor> {
    Ok(PyTensor::wrap(ops::clamp(&input.inner, min, max)?))
}

#[pyfunction]
#[pyo3(signature = (outputs, inputs, grad_outputs=None, retain_graph=None, create_graph=false, allow_unused=false))]
fn autograd_grad(
    outputs: Vec<PyRef<'_, PyTensor>>,
    inputs: Vec<PyRef<'_, PyTensor>>,
    grad_outputs: Option<Vec<PyRef<'_, PyTensor>>>,
    retain_graph: Option<bool>,
    create_graph: bool,
    allow_unused: bool,
) -> PyResult<Vec<Option<PyTensor>>> {
    if create_graph {
        return Err(PyNotImplementedError::new_err(
            "autograd.grad(create_graph=True) is not implemented in the declared FrankenTorch Python adapter subset",
        ));
    }
    let out_arcs: Vec<Arc<TensorInner>> = outputs.iter().map(|t| Arc::clone(&t.inner)).collect();
    let in_arcs: Vec<Arc<TensorInner>> = inputs.iter().map(|t| Arc::clone(&t.inner)).collect();
    let g_arcs: Option<Vec<Arc<TensorInner>>> =
        grad_outputs.map(|gs| gs.iter().map(|t| Arc::clone(&t.inner)).collect());
    let retain = retain_graph.unwrap_or(false);
    let grads = run_backward(
        &out_arcs,
        g_arcs.as_deref(),
        Some(&in_arcs),
        retain,
        allow_unused,
        false,
    )?;
    Ok(grads.into_iter().map(|g| g.map(PyTensor::wrap)).collect())
}

// ── Rust-Backed Optimizer Bridge (driving ft-optim) ─────────────────────

#[pyclass(name = "_RustOptimizer", module = "frankentorch")]
pub struct PyRustOptimizer {
    handle: RustOptimizerHandle,
    kind: &'static str,
}

#[pymethods]
impl PyRustOptimizer {
    #[staticmethod]
    fn new_sgd(groups: &Bound<'_, PyList>) -> PyResult<Self> {
        let mut parsed = Vec::with_capacity(groups.len());
        for item in groups.iter() {
            let d = item.cast::<PyDict>()?;
            let params = extract_param_list(d)?;
            let cfg = extract_sgd_config(d)?;
            parsed.push((params, cfg));
        }
        Ok(Self {
            handle: RustOptimizerHandle::new_sgd(parsed)?,
            kind: "sgd",
        })
    }

    #[staticmethod]
    fn new_adam(groups: &Bound<'_, PyList>, decoupled_weight_decay: bool) -> PyResult<Self> {
        let mut parsed = Vec::with_capacity(groups.len());
        for item in groups.iter() {
            let d = item.cast::<PyDict>()?;
            let params = extract_param_list(d)?;
            let cfg = extract_adam_config(d, decoupled_weight_decay)?;
            parsed.push((params, cfg));
        }
        Ok(Self {
            handle: RustOptimizerHandle::new_adam(parsed)?,
            kind: if decoupled_weight_decay {
                "adamw"
            } else {
                "adam"
            },
        })
    }

    fn set_group_lr(&self, group_idx: usize, lr: f64) -> PyResult<()> {
        self.handle.set_group_lr(group_idx, lr)?;
        Ok(())
    }

    fn step(&self) -> PyResult<()> {
        self.handle.step()?;
        Ok(())
    }

    #[pyo3(signature = (set_to_none=true))]
    fn zero_grad(&self, set_to_none: bool) -> PyResult<()> {
        self.handle.zero_grad(set_to_none)?;
        Ok(())
    }

    fn export_state_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let states = self.handle.export_states()?;
        let out = PyDict::new(py);
        for (idx, st) in states {
            let entry = PyDict::new(py);
            match st {
                ExportedParamState::Sgd { momentum_buffer } => {
                    if let Some(buf) = momentum_buffer {
                        entry.set_item("momentum_buffer", PyTensor::wrap(buf))?;
                    }
                }
                ExportedParamState::Adam {
                    step,
                    exp_avg,
                    exp_avg_sq,
                    max_exp_avg_sq,
                } => {
                    #[allow(clippy::cast_precision_loss)]
                    let step_t = ops::full(Vec::new(), step as f64, DType::F32, false)?;
                    entry.set_item("step", PyTensor::wrap(step_t))?;
                    entry.set_item("exp_avg", PyTensor::wrap(exp_avg))?;
                    entry.set_item("exp_avg_sq", PyTensor::wrap(exp_avg_sq))?;
                    if let Some(m) = max_exp_avg_sq {
                        entry.set_item("max_exp_avg_sq", PyTensor::wrap(m))?;
                    }
                }
            }
            out.set_item(idx, entry)?;
        }
        Ok(out)
    }

    fn load_sgd_group(
        &self,
        group_idx: usize,
        group_dict: &Bound<'_, PyDict>,
        buffers: Vec<Option<PyRef<'_, PyTensor>>>,
    ) -> PyResult<()> {
        let cfg = extract_sgd_config(group_dict)?;
        let mut raw_bufs = Vec::with_capacity(buffers.len());
        for b in buffers {
            raw_bufs.push(match b {
                Some(t) => Some(t.inner.to_f64_vec()?),
                None => None,
            });
        }
        self.handle.load_sgd_group(group_idx, cfg, raw_bufs)?;
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    fn load_adam_group(
        &self,
        group_idx: usize,
        group_dict: &Bound<'_, PyDict>,
        decoupled_weight_decay: bool,
        param_states: Vec<
            Option<(
                u64,
                PyRef<'_, PyTensor>,
                PyRef<'_, PyTensor>,
                Option<PyRef<'_, PyTensor>>,
            )>,
        >,
    ) -> PyResult<()> {
        let cfg = extract_adam_config(group_dict, decoupled_weight_decay)?;
        let mut parsed = Vec::with_capacity(param_states.len());
        for opt in param_states {
            match opt {
                Some((step, m, v, vmax)) => {
                    let mv = m.inner.to_f64_vec()?;
                    let vv = v.inner.to_f64_vec()?;
                    let vmax_v = match vmax {
                        Some(vm) => Some(vm.inner.to_f64_vec()?),
                        None => None,
                    };
                    parsed.push(Some((step, mv, vv, vmax_v)));
                }
                None => parsed.push(None),
            }
        }
        self.handle.load_adam_group(group_idx, cfg, parsed)?;
        Ok(())
    }

    #[getter]
    fn kind(&self) -> &'static str {
        self.kind
    }
}

fn extract_param_list(d: &Bound<'_, PyDict>) -> PyResult<Vec<Arc<TensorInner>>> {
    let params_any = d
        .get_item("params")?
        .ok_or_else(|| PyValueError::new_err("param group missing 'params'"))?;
    let list: Vec<PyRef<'_, PyTensor>> = params_any.extract()?;
    Ok(list.iter().map(|t| Arc::clone(&t.inner)).collect())
}

fn extract_sgd_config(d: &Bound<'_, PyDict>) -> PyResult<SgdConfig> {
    let lr: f64 = d
        .get_item("lr")?
        .ok_or_else(|| PyValueError::new_err("SGD missing 'lr'"))?
        .extract()?;
    let momentum: f64 = d
        .get_item("momentum")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(0.0);
    let dampening: f64 = d
        .get_item("dampening")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(0.0);
    let weight_decay: f64 = d
        .get_item("weight_decay")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(0.0);
    let nesterov: bool = d
        .get_item("nesterov")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(false);
    let maximize: bool = d
        .get_item("maximize")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(false);
    Ok(SgdConfig {
        lr,
        momentum,
        dampening,
        weight_decay,
        nesterov,
        maximize,
    })
}

fn extract_adam_config(
    d: &Bound<'_, PyDict>,
    decoupled_weight_decay: bool,
) -> PyResult<AdamConfig> {
    let lr: f64 = d
        .get_item("lr")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(1e-3);
    let (beta1, beta2): (f64, f64) = d
        .get_item("betas")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or((0.9, 0.999));
    let eps: f64 = d
        .get_item("eps")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(1e-8);
    let weight_decay: f64 = d
        .get_item("weight_decay")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(if decoupled_weight_decay { 1e-2 } else { 0.0 });
    let amsgrad: bool = d
        .get_item("amsgrad")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(false);
    let maximize: bool = d
        .get_item("maximize")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(false);
    Ok(AdamConfig {
        lr,
        beta1,
        beta2,
        eps,
        weight_decay,
        amsgrad,
        maximize,
        decoupled_weight_decay,
    })
}

// ── Runtime Dispatch Telemetry ──────────────────────────────────────────

#[pyfunction]
fn dispatch_counters<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let c = snapshot_dispatch_counters();
    let d = PyDict::new(py);
    d.set_item("ft_core_calls", c.ft_core_calls)?;
    d.set_item("ft_kernel_cpu_calls", c.ft_kernel_cpu_calls)?;
    d.set_item("ft_api_calls", c.ft_api_calls)?;
    d.set_item("ft_optim_steps", c.ft_optim_steps)?;
    d.set_item("autograd_backward_calls", c.autograd_backward_calls)?;
    Ok(d)
}

#[pyfunction]
fn reset_dispatch_counters_fn() {
    reset_dispatch_counters();
}

// ── Python Module Entrypoint ────────────────────────────────────────────

#[pymodule]
fn _frankentorch(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTensor>()?;
    m.add_class::<PyUntypedStorage>()?;
    m.add_class::<PyDType>()?;
    m.add_class::<PyGradFn>()?;
    m.add_class::<PyRustOptimizer>()?;

    // DType singletons
    m.add("float32", PyDType::new(DType::F32))?;
    m.add("float", PyDType::new(DType::F32))?;
    m.add("float64", PyDType::new(DType::F64))?;
    m.add("double", PyDType::new(DType::F64))?;
    m.add("float16", PyDType::new(DType::F16))?;
    m.add("half", PyDType::new(DType::F16))?;
    m.add("bfloat16", PyDType::new(DType::BF16))?;
    m.add("int32", PyDType::new(DType::I32))?;
    m.add("int", PyDType::new(DType::I32))?;
    m.add("int64", PyDType::new(DType::I64))?;
    m.add("long", PyDType::new(DType::I64))?;
    m.add("bool", PyDType::new(DType::Bool))?;

    // Creation & RNG
    m.add_function(wrap_pyfunction!(make_tensor, m)?)?;
    m.add_function(wrap_pyfunction!(zeros, m)?)?;
    m.add_function(wrap_pyfunction!(ones, m)?)?;
    m.add_function(wrap_pyfunction!(empty, m)?)?;
    m.add_function(wrap_pyfunction!(full, m)?)?;
    m.add_function(wrap_pyfunction!(arange, m)?)?;
    m.add_function(wrap_pyfunction!(randn, m)?)?;
    m.add_function(wrap_pyfunction!(rand, m)?)?;
    m.add_function(wrap_pyfunction!(manual_seed, m)?)?;

    // Grad & dtype state
    m.add_function(wrap_pyfunction!(is_grad_enabled_fn, m)?)?;
    m.add_function(wrap_pyfunction!(set_grad_enabled_fn, m)?)?;
    m.add_function(wrap_pyfunction!(get_default_dtype_fn, m)?)?;
    m.add_function(wrap_pyfunction!(set_default_dtype_fn, m)?)?;
    m.add_function(wrap_pyfunction!(promote_types, m)?)?;

    // Math & functional ops
    m.add_function(wrap_pyfunction!(add, m)?)?;
    m.add_function(wrap_pyfunction!(sub, m)?)?;
    m.add_function(wrap_pyfunction!(mul, m)?)?;
    m.add_function(wrap_pyfunction!(div, m)?)?;
    m.add_function(wrap_pyfunction!(neg, m)?)?;
    m.add_function(wrap_pyfunction!(exp, m)?)?;
    m.add_function(wrap_pyfunction!(log, m)?)?;
    m.add_function(wrap_pyfunction!(sqrt, m)?)?;
    m.add_function(wrap_pyfunction!(matmul, m)?)?;
    m.add_function(wrap_pyfunction!(mm, m)?)?;
    m.add_function(wrap_pyfunction!(addmm, m)?)?;
    m.add_function(wrap_pyfunction!(cat, m)?)?;
    m.add_function(wrap_pyfunction!(stack, m)?)?;
    m.add_function(wrap_pyfunction!(clamp, m)?)?;
    m.add_function(wrap_pyfunction!(autograd_grad, m)?)?;

    m.add_function(wrap_pyfunction!(functional_linear, m)?)?;
    m.add_function(wrap_pyfunction!(functional_relu, m)?)?;
    m.add_function(wrap_pyfunction!(functional_tanh, m)?)?;
    m.add_function(wrap_pyfunction!(functional_sigmoid, m)?)?;
    m.add_function(wrap_pyfunction!(functional_gelu, m)?)?;
    m.add_function(wrap_pyfunction!(functional_softmax, m)?)?;
    m.add_function(wrap_pyfunction!(functional_log_softmax, m)?)?;
    m.add_function(wrap_pyfunction!(functional_layer_norm, m)?)?;
    m.add_function(wrap_pyfunction!(functional_mse_loss, m)?)?;
    m.add_function(wrap_pyfunction!(functional_cross_entropy, m)?)?;

    // Telemetry
    m.add_function(wrap_pyfunction!(dispatch_counters, m)?)?;
    m.add_function(wrap_pyfunction!(reset_dispatch_counters_fn, m)?)?;

    Ok(())
}
