use std::sync::{Arc, RwLock};

use ft_core::DType;
use pyo3::IntoPyObjectExt;
use pyo3::basic::CompareOp;
use pyo3::exceptions::{
    PyAttributeError, PyIndexError, PyNotImplementedError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyEllipsis, PyFloat, PyInt, PyList, PySequence, PySlice, PyTuple};

use crate::autograd::{GradNode, SliceStep, TensorInner, get_default_dtype, run_backward};
use crate::error::FtPyError;
use crate::ops::{self, BinaryKind, ScalarKind, UnaryKind};
use crate::storage::{SharedStorage, StorageData, checked_numel};

// ── PyDType ─────────────────────────────────────────────────────────────

#[pyclass(
    name = "dtype",
    module = "frankentorch",
    frozen,
    eq,
    hash,
    from_py_object
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PyDType {
    pub inner: DType,
}

impl PyDType {
    #[must_use]
    pub const fn new(inner: DType) -> Self {
        Self { inner }
    }

    #[must_use]
    pub fn py_name(dtype: DType) -> &'static str {
        match dtype {
            DType::F32 => "frankentorch.float32",
            DType::F64 => "frankentorch.float64",
            DType::F16 => "frankentorch.float16",
            DType::BF16 => "frankentorch.bfloat16",
            DType::I32 => "frankentorch.int32",
            DType::I64 => "frankentorch.int64",
            DType::Bool => "frankentorch.bool",
            DType::QInt8 => "frankentorch.qint8",
            DType::QUInt8 => "frankentorch.quint8",
            DType::Complex64 => "frankentorch.complex64",
            DType::Complex128 => "frankentorch.complex128",
        }
    }
}

#[pymethods]
impl PyDType {
    #[getter]
    fn is_floating_point(&self) -> bool {
        self.inner.is_floating_point()
    }

    #[getter]
    fn is_complex(&self) -> bool {
        self.inner.is_complex()
    }

    #[getter]
    fn is_signed(&self) -> bool {
        self.inner.is_floating_point() || self.inner.is_integer() || self.inner.is_complex()
    }

    #[getter]
    fn itemsize(&self) -> usize {
        self.inner.element_size()
    }

    fn __repr__(&self) -> &'static str {
        Self::py_name(self.inner)
    }

    fn __str__(&self) -> &'static str {
        Self::py_name(self.inner)
    }
}

pub fn extract_dtype(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<DType>> {
    let Some(obj) = obj else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(dt) = obj.extract::<PyRef<'_, PyDType>>() {
        return Ok(Some(dt.inner));
    }
    if let Ok(s) = obj.extract::<String>() {
        let parsed = match s.as_str() {
            "float32" | "float" | "f32" | "frankentorch.float32" | "torch.float32" => DType::F32,
            "float64" | "double" | "f64" | "frankentorch.float64" | "torch.float64" => DType::F64,
            "float16" | "half" | "f16" | "frankentorch.float16" | "torch.float16" => DType::F16,
            "bfloat16" | "bf16" | "frankentorch.bfloat16" | "torch.bfloat16" => DType::BF16,
            "int32" | "int" | "i32" | "frankentorch.int32" | "torch.int32" => DType::I32,
            "int64" | "long" | "i64" | "frankentorch.int64" | "torch.int64" => DType::I64,
            "bool" | "frankentorch.bool" | "torch.bool" => DType::Bool,
            other => {
                return Err(PyTypeError::new_err(format!("unsupported dtype: {other}")));
            }
        };
        return Ok(Some(parsed));
    }
    Err(PyTypeError::new_err(format!(
        "dtype must be a frankentorch.dtype, got {}",
        obj.get_type().name()?
    )))
}

// ── PyUntypedStorage ────────────────────────────────────────────────────

#[pyclass(name = "UntypedStorage", module = "frankentorch")]
pub struct PyUntypedStorage {
    pub storage: Arc<RwLock<SharedStorage>>,
}

#[pymethods]
impl PyUntypedStorage {
    fn data_ptr(&self) -> PyResult<usize> {
        let guard = self
            .storage
            .read()
            .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
        Ok(guard.data.data_ptr())
    }

    fn nbytes(&self) -> PyResult<usize> {
        let guard = self
            .storage
            .read()
            .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
        Ok(guard.data.nbytes())
    }

    fn size(&self) -> PyResult<usize> {
        self.nbytes()
    }

    fn storage_id(&self) -> PyResult<u64> {
        let guard = self
            .storage
            .read()
            .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
        Ok(guard.id)
    }

    #[getter(_version)]
    fn version(&self) -> PyResult<u64> {
        let guard = self
            .storage
            .read()
            .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
        Ok(guard.version)
    }

    fn __len__(&self) -> PyResult<usize> {
        self.nbytes()
    }

    fn __repr__(&self) -> PyResult<String> {
        let guard = self
            .storage
            .read()
            .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
        Ok(format!(
            "UntypedStorage(id={}, nbytes={}, dtype={}, version={})",
            guard.id,
            guard.data.nbytes(),
            PyDType::py_name(guard.data.dtype()),
            guard.version
        ))
    }
}

// ── PyGradFn ────────────────────────────────────────────────────────────

#[pyclass(name = "GradFn", module = "frankentorch")]
pub struct PyGradFn {
    pub node: Arc<GradNode>,
}

#[pymethods]
impl PyGradFn {
    fn name(&self) -> &'static str {
        self.node.name
    }

    fn __repr__(&self) -> String {
        format!("<{} object at 0x{:x}>", self.node.name, self.node.id)
    }
}

// ── Python nested sequence parser ───────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InferredKind {
    Empty,
    Bool,
    Int,
    Float,
}

impl InferredKind {
    fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Empty, x) | (x, Self::Empty) => x,
            (Self::Float, _) | (_, Self::Float) => Self::Float,
            (Self::Int, _) | (_, Self::Int) => Self::Int,
            (Self::Bool, Self::Bool) => Self::Bool,
        }
    }
}

enum FlatVal {
    Bool(bool),
    Int(i64),
    Float(f64),
}

fn parse_nested_data(
    obj: &Bound<'_, PyAny>,
    shape: &mut Vec<usize>,
    depth: usize,
    out: &mut Vec<FlatVal>,
    inferred: &mut InferredKind,
) -> PyResult<()> {
    if obj.is_instance_of::<PyBool>() {
        if shape.len() > depth {
            return Err(PyValueError::new_err(
                "expected sequence of consistent depth (ragged nested sequence)",
            ));
        }
        let b = obj.extract::<bool>()?;
        out.push(FlatVal::Bool(b));
        *inferred = inferred.merge(InferredKind::Bool);
        return Ok(());
    }
    if obj.is_instance_of::<PyInt>() {
        if shape.len() > depth {
            return Err(PyValueError::new_err(
                "expected sequence of consistent depth (ragged nested sequence)",
            ));
        }
        let i = obj.extract::<i64>()?;
        out.push(FlatVal::Int(i));
        *inferred = inferred.merge(InferredKind::Int);
        return Ok(());
    }
    if obj.is_instance_of::<PyFloat>() {
        if shape.len() > depth {
            return Err(PyValueError::new_err(
                "expected sequence of consistent depth (ragged nested sequence)",
            ));
        }
        let f = obj.extract::<f64>()?;
        out.push(FlatVal::Float(f));
        *inferred = inferred.merge(InferredKind::Float);
        return Ok(());
    }
    if obj.is_instance_of::<pyo3::types::PyString>() || obj.is_instance_of::<pyo3::types::PyBytes>()
    {
        return Err(PyTypeError::new_err(
            "strings/bytes cannot be converted to a Tensor",
        ));
    }
    if let Ok(seq) = obj.cast::<PySequence>() {
        let len = seq.len()?;
        if shape.len() == depth {
            shape.push(len);
        } else if shape[depth] != len {
            return Err(PyValueError::new_err(format!(
                "expected sequence of length {} at dim {depth} (got {len})",
                shape[depth]
            )));
        }
        for i in 0..len {
            let item = seq.get_item(i)?;
            parse_nested_data(&item, shape, depth + 1, out, inferred)?;
        }
        return Ok(());
    }
    Err(PyTypeError::new_err(format!(
        "must be real number or nested sequence, not {}",
        obj.get_type().name()?
    )))
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub fn tensor_from_py_data(
    obj: &Bound<'_, PyAny>,
    dtype_opt: Option<DType>,
    requires_grad: bool,
) -> PyResult<Arc<TensorInner>> {
    if let Ok(existing) = obj.extract::<PyRef<'_, PyTensor>>() {
        let target_dtype = dtype_opt.unwrap_or(existing.inner.dtype);
        let data = {
            let guard = existing
                .inner
                .storage
                .read()
                .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
            crate::storage::gather_to_storage(
                &guard.data,
                &existing.inner.shape,
                &existing.inner.strides,
                existing.inner.storage_offset,
                target_dtype,
            )?
        };
        return Ok(TensorInner::new_contiguous(
            data,
            existing.inner.shape.clone(),
            requires_grad,
        )?);
    }

    let mut shape = Vec::new();
    let mut flat = Vec::new();
    let mut inferred = InferredKind::Empty;
    parse_nested_data(obj, &mut shape, 0, &mut flat, &mut inferred)?;

    let expected_numel = checked_numel(&shape)?;
    if flat.len() != expected_numel {
        return Err(PyValueError::new_err(
            "ragged nested sequence cannot be converted to a dense Tensor",
        ));
    }

    let target_dtype = dtype_opt.unwrap_or_else(|| match inferred {
        InferredKind::Bool => DType::Bool,
        InferredKind::Int => DType::I64,
        InferredKind::Float | InferredKind::Empty => get_default_dtype(),
    });

    let data = match target_dtype {
        DType::F32 => StorageData::F32(
            flat.into_iter()
                .map(|v| match v {
                    FlatVal::Bool(b) => {
                        if b {
                            1.0f32
                        } else {
                            0.0f32
                        }
                    }
                    FlatVal::Int(i) => i as f32,
                    FlatVal::Float(f) => f as f32,
                })
                .collect(),
        ),
        DType::F64 => StorageData::F64(
            flat.into_iter()
                .map(|v| match v {
                    FlatVal::Bool(b) => {
                        if b {
                            1.0f64
                        } else {
                            0.0f64
                        }
                    }
                    FlatVal::Int(i) => i as f64,
                    FlatVal::Float(f) => f,
                })
                .collect(),
        ),
        DType::F16 => StorageData::F16(
            flat.into_iter()
                .map(|v| {
                    let f = match v {
                        FlatVal::Bool(b) => {
                            if b {
                                1.0f32
                            } else {
                                0.0f32
                            }
                        }
                        FlatVal::Int(i) => i as f32,
                        FlatVal::Float(x) => x as f32,
                    };
                    ft_core::Float16::from_f32(f)
                })
                .collect(),
        ),
        DType::BF16 => StorageData::BF16(
            flat.into_iter()
                .map(|v| {
                    let f = match v {
                        FlatVal::Bool(b) => {
                            if b {
                                1.0f32
                            } else {
                                0.0f32
                            }
                        }
                        FlatVal::Int(i) => i as f32,
                        FlatVal::Float(x) => x as f32,
                    };
                    ft_core::BFloat16::from_f32(f)
                })
                .collect(),
        ),
        DType::I64 => StorageData::I64(
            flat.into_iter()
                .map(|v| match v {
                    FlatVal::Bool(b) => i64::from(b),
                    FlatVal::Int(i) => i,
                    FlatVal::Float(f) => f as i64,
                })
                .collect(),
        ),
        DType::I32 => StorageData::I32(
            flat.into_iter()
                .map(|v| match v {
                    FlatVal::Bool(b) => i32::from(b),
                    FlatVal::Int(i) => i as i32,
                    FlatVal::Float(f) => f as i32,
                })
                .collect(),
        ),
        DType::Bool => StorageData::Bool(
            flat.into_iter()
                .map(|v| match v {
                    FlatVal::Bool(b) => b,
                    FlatVal::Int(i) => i != 0,
                    FlatVal::Float(f) => f != 0.0,
                })
                .collect(),
        ),
        other => {
            return Err(PyNotImplementedError::new_err(format!(
                "dtype {other:?} is not supported in the declared FrankenTorch Python adapter subset"
            )));
        }
    };

    Ok(TensorInner::new_contiguous(data, shape, requires_grad)?)
}

/// Extract a scalar (value, kind) from a Python bool/int/float.
fn extract_scalar(obj: &Bound<'_, PyAny>) -> Option<(f64, ScalarKind)> {
    if obj.is_instance_of::<PyBool>()
        && let Ok(b) = obj.extract::<bool>()
    {
        return Some((if b { 1.0 } else { 0.0 }, ScalarKind::Bool));
    }
    if obj.is_instance_of::<PyInt>()
        && let Ok(i) = obj.extract::<i64>()
    {
        #[allow(clippy::cast_precision_loss)]
        return Some((i as f64, ScalarKind::Int));
    }
    if obj.is_instance_of::<PyFloat>()
        && let Ok(f) = obj.extract::<f64>()
    {
        return Some((f, ScalarKind::Float));
    }
    None
}

/// Extract a shape specified as either `(*args)` like `(2, 3)` or a single tuple/list `((2, 3),)`.
pub fn extract_shape_isize(args: &Bound<'_, PyTuple>) -> PyResult<Vec<isize>> {
    if args.len() == 1 {
        let first = args.get_item(0)?;
        if let Ok(v) = first.extract::<Vec<isize>>() {
            return Ok(v);
        }
    }
    let mut out = Vec::with_capacity(args.len());
    for item in args.iter() {
        out.push(item.extract::<isize>()?);
    }
    Ok(out)
}

pub fn extract_shape_usize(args: &Bound<'_, PyTuple>) -> PyResult<Vec<usize>> {
    let signed = extract_shape_isize(args)?;
    let mut out = Vec::with_capacity(signed.len());
    for &d in &signed {
        if d < 0 {
            return Err(FtPyError::runtime(format!(
                "Trying to create tensor with negative dimension {d}: {signed:?}"
            ))
            .into());
        }
        out.push(usize::try_from(d).map_err(|_| FtPyError::runtime("invalid dimension"))?);
    }
    Ok(out)
}

fn extract_dims_opt(dim: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<isize>>> {
    let Some(obj) = dim else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(d) = obj.extract::<isize>() {
        return Ok(Some(vec![d]));
    }
    if let Ok(ds) = obj.extract::<Vec<isize>>() {
        return Ok(Some(ds));
    }
    Err(PyTypeError::new_err(
        "dim must be an int, tuple of ints, or None",
    ))
}

fn to_py_nested<'py>(py: Python<'py>, t: &TensorInner) -> PyResult<Bound<'py, PyAny>> {
    let total = t.numel();
    match t.dtype {
        DType::F64 => {
            let vals = t.to_f64_vec()?;
            build_nested_list(py, &vals, &t.shape, 0, &|py, &v| v.into_bound_py_any(py))
        }
        DType::F32 | DType::F16 | DType::BF16 => {
            let vals = t.to_f32_vec()?;
            build_nested_list(py, &vals, &t.shape, 0, &|py, &v| {
                f64::from(v).into_bound_py_any(py)
            })
        }
        DType::I64 => {
            let vals = t.to_i64_vec()?;
            build_nested_list(py, &vals, &t.shape, 0, &|py, &v| v.into_bound_py_any(py))
        }
        DType::I32 => {
            let vals = t.to_i32_vec()?;
            build_nested_list(py, &vals, &t.shape, 0, &|py, &v| v.into_bound_py_any(py))
        }
        DType::Bool => {
            let vals = t.to_bool_vec()?;
            let _ = total;
            build_nested_list(py, &vals, &t.shape, 0, &|py, &v| v.into_bound_py_any(py))
        }
        other => Err(PyNotImplementedError::new_err(format!(
            "tolist unsupported for dtype {other:?}"
        ))),
    }
}

fn build_nested_list<'py, T>(
    py: Python<'py>,
    flat: &[T],
    shape: &[usize],
    offset: usize,
    convert: &dyn Fn(Python<'py>, &T) -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    if shape.is_empty() {
        return convert(py, &flat[offset]);
    }
    let dim = shape[0];
    let stride: usize = shape[1..].iter().product();
    let list = PyList::empty(py);
    for i in 0..dim {
        let item = build_nested_list(py, flat, &shape[1..], offset + i * stride, convert)?;
        list.append(item)?;
    }
    Ok(list.into_any())
}

fn parse_index_spec(idx_obj: &Bound<'_, PyAny>, shape: &[usize]) -> PyResult<Vec<SliceStep>> {
    let items: Vec<Bound<'_, PyAny>> = if let Ok(tup) = idx_obj.cast::<PyTuple>() {
        tup.iter().collect()
    } else {
        vec![idx_obj.clone()]
    };

    // Count ellipses and consumed tensor dimensions
    let mut ellipsis_pos: Option<usize> = None;
    let mut consumed_dims = 0usize;
    for (i, item) in items.iter().enumerate() {
        if item.is_instance_of::<PyEllipsis>() {
            if ellipsis_pos.is_some() {
                return Err(PyIndexError::new_err(
                    "an index can only have a single ellipsis ('...')",
                ));
            }
            ellipsis_pos = Some(i);
        } else if !item.is_none() {
            consumed_dims += 1;
        }
    }
    if consumed_dims > shape.len() {
        return Err(PyIndexError::new_err(format!(
            "too many indices for tensor of dimension {}",
            shape.len()
        )));
    }
    let ellipsis_expand = shape.len() - consumed_dims;

    let mut steps = Vec::new();
    let mut src_dim = 0usize;

    for item in items {
        if item.is_none() {
            steps.push(SliceStep::NewAxis);
        } else if item.is_instance_of::<PyEllipsis>() {
            for _ in 0..ellipsis_expand {
                steps.push(SliceStep::Range {
                    start: 0,
                    step: 1,
                    len: shape[src_dim],
                });
                src_dim += 1;
            }
        } else if let Ok(sl) = item.cast::<PySlice>() {
            let dim_len = isize::try_from(shape[src_dim])
                .map_err(|_| FtPyError::runtime("dimension size overflow"))?;
            let indices = sl.indices(dim_len)?;
            if indices.step <= 0 {
                return Err(PyValueError::new_err("step must be greater than zero"));
            }
            let start = usize::try_from(indices.start.max(0))
                .map_err(|_| FtPyError::index("slice start out of range"))?;
            let step = usize::try_from(indices.step)
                .map_err(|_| FtPyError::value("step must be greater than zero"))?;
            let len = indices.slicelength;
            steps.push(SliceStep::Range { start, step, len });
            src_dim += 1;
        } else if item.is_instance_of::<PyInt>() && !item.is_instance_of::<PyBool>() {
            let raw = item.extract::<isize>()?;
            let dim_len = isize::try_from(shape[src_dim])
                .map_err(|_| FtPyError::runtime("dimension size overflow"))?;
            let resolved = if raw < 0 { raw + dim_len } else { raw };
            if resolved < 0 || resolved >= dim_len {
                return Err(PyIndexError::new_err(format!(
                    "index {raw} is out of bounds for dimension {src_dim} with size {}",
                    shape[src_dim]
                )));
            }
            steps.push(SliceStep::Int(
                usize::try_from(resolved).map_err(|_| FtPyError::index("index out of bounds"))?,
            ));
            src_dim += 1;
        } else {
            return Err(PyNotImplementedError::new_err(format!(
                "advanced/fancy indexing with {} is not implemented in the declared FrankenTorch Python adapter subset",
                item.get_type().name()?
            )));
        }
    }

    Ok(steps)
}

// ── PyTensor ────────────────────────────────────────────────────────────

#[pyclass(
    subclass,
    weakref,
    name = "Tensor",
    module = "frankentorch",
    from_py_object
)]
#[derive(Clone)]
pub struct PyTensor {
    pub inner: Arc<TensorInner>,
}

impl PyTensor {
    #[must_use]
    pub fn wrap(inner: Arc<TensorInner>) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyTensor {
    #[new]
    #[pyo3(signature = (data=None, *, dtype=None, requires_grad=None))]
    fn py_new(
        data: Option<&Bound<'_, PyAny>>,
        dtype: Option<&Bound<'_, PyAny>>,
        requires_grad: Option<bool>,
    ) -> PyResult<Self> {
        let dt_opt = extract_dtype(dtype)?;
        let req = requires_grad.unwrap_or(false);
        let Some(obj) = data else {
            let dt = dt_opt.unwrap_or_else(get_default_dtype);
            return Ok(Self::wrap(ops::empty(vec![0], dt, req)?));
        };
        if let Ok(existing) = obj.extract::<PyRef<'_, PyTensor>>()
            && (dt_opt.is_none() || dt_opt == Some(existing.inner.dtype))
        {
            // Share storage (matching torch.nn.Parameter(tensor)) as a leaf tensor
            let view = TensorInner::new_view(
                &existing.inner,
                existing.inner.shape.clone(),
                existing.inner.strides.clone(),
                existing.inner.storage_offset,
                None,
                true,
            )?;
            view.set_requires_grad(req)?;
            return Ok(Self::wrap(view));
        }
        let inner = tensor_from_py_data(obj, dt_opt, req)?;
        Ok(Self::wrap(inner))
    }

    // ── Metadata & Storage Properties ──────────────────────────────────

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.shape.iter().copied())
    }

    #[pyo3(signature = (dim=None))]
    fn size<'py>(&self, py: Python<'py>, dim: Option<isize>) -> PyResult<Bound<'py, PyAny>> {
        if let Some(d) = dim {
            let idx = crate::storage::normalize_dim(d, self.inner.shape.len())?;
            return self.inner.shape[idx].into_bound_py_any(py);
        }
        Ok(PyTuple::new(py, self.inner.shape.iter().copied())?.into_any())
    }

    #[pyo3(signature = (dim=None))]
    fn stride<'py>(&self, py: Python<'py>, dim: Option<isize>) -> PyResult<Bound<'py, PyAny>> {
        if let Some(d) = dim {
            let idx = crate::storage::normalize_dim(d, self.inner.strides.len())?;
            return self.inner.strides[idx].into_bound_py_any(py);
        }
        Ok(PyTuple::new(py, self.inner.strides.iter().copied())?.into_any())
    }

    fn storage_offset(&self) -> usize {
        self.inner.storage_offset
    }

    fn is_contiguous(&self) -> bool {
        self.inner.is_contiguous()
    }

    fn storage_id(&self) -> u64 {
        self.inner.storage_id()
    }

    fn untyped_storage(&self) -> PyUntypedStorage {
        PyUntypedStorage {
            storage: Arc::clone(&self.inner.storage),
        }
    }

    #[getter(_version)]
    fn version(&self) -> u64 {
        self.inner.version()
    }

    #[getter]
    fn dtype(&self) -> PyDType {
        PyDType::new(self.inner.dtype)
    }

    #[getter]
    fn device(&self) -> &'static str {
        "cpu"
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.inner.shape.len()
    }

    fn dim(&self) -> usize {
        self.inner.shape.len()
    }

    fn ndimension(&self) -> usize {
        self.inner.shape.len()
    }

    fn numel(&self) -> usize {
        self.inner.numel()
    }

    fn nelement(&self) -> usize {
        self.inner.numel()
    }

    fn element_size(&self) -> usize {
        self.inner.dtype.element_size()
    }

    fn is_floating_point(&self) -> bool {
        self.inner.dtype.is_floating_point()
    }

    // ── Autograd Properties & Methods ──────────────────────────────────

    #[getter]
    fn requires_grad(&self) -> bool {
        self.inner.requires_grad()
    }

    #[setter]
    fn set_requires_grad(&self, req: bool) -> PyResult<()> {
        self.inner.set_requires_grad(req)?;
        Ok(())
    }

    #[pyo3(signature = (requires_grad=true))]
    fn requires_grad_(slf: PyRef<'_, Self>, requires_grad: bool) -> PyResult<Py<Self>> {
        slf.inner.set_requires_grad(requires_grad)?;
        Ok(slf.into())
    }

    #[getter]
    fn is_leaf(&self) -> bool {
        self.inner.is_leaf()
    }

    #[getter]
    fn grad_fn(&self) -> Option<PyGradFn> {
        self.inner.current_grad_fn().map(|node| PyGradFn { node })
    }

    #[getter]
    fn grad(&self) -> PyResult<Option<PyTensor>> {
        let guard = self
            .inner
            .grad
            .read()
            .map_err(|_| FtPyError::runtime("grad lock poisoned"))?;
        Ok(guard.as_ref().map(|g| PyTensor::wrap(Arc::clone(g))))
    }

    #[setter]
    fn set_grad(&self, value: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let mut guard = self
            .inner
            .grad
            .write()
            .map_err(|_| FtPyError::runtime("grad lock poisoned"))?;
        let Some(val) = value else {
            *guard = None;
            return Ok(());
        };
        if val.is_none() {
            *guard = None;
            return Ok(());
        }
        let g = val.extract::<PyRef<'_, PyTensor>>()?;
        if g.inner.shape != self.inner.shape {
            return Err(FtPyError::runtime(format!(
                "assigned grad has data of a different size: expected {:?}, got {:?}",
                self.inner.shape, g.inner.shape
            ))
            .into());
        }
        if g.inner.dtype != self.inner.dtype {
            return Err(FtPyError::runtime(format!(
                "assigned grad has data of a different type: expected {:?}, got {:?}",
                self.inner.dtype, g.inner.dtype
            ))
            .into());
        }
        *guard = Some(Arc::clone(&g.inner));
        Ok(())
    }

    fn retain_grad(&self) -> PyResult<()> {
        self.inner.set_retain_grad()?;
        Ok(())
    }

    #[pyo3(signature = (gradient=None, retain_graph=None, create_graph=false))]
    fn backward(
        &self,
        gradient: Option<&Bound<'_, PyAny>>,
        retain_graph: Option<bool>,
        create_graph: bool,
    ) -> PyResult<()> {
        if create_graph {
            return Err(PyNotImplementedError::new_err(
                "Tensor.backward(create_graph=True) is not implemented in the declared FrankenTorch Python adapter subset",
            ));
        }
        let retain = retain_graph.unwrap_or(false);
        let grad_out = match gradient {
            Some(obj) if !obj.is_none() => {
                let g = obj.extract::<PyRef<'_, PyTensor>>()?;
                Some(vec![Arc::clone(&g.inner)])
            }
            _ => None,
        };
        let _ = run_backward(
            &[Arc::clone(&self.inner)],
            grad_out.as_deref(),
            None,
            retain,
            true,
            true,
        )?;
        Ok(())
    }

    fn detach(&self) -> PyResult<PyTensor> {
        Ok(PyTensor::wrap(ops::detach(&self.inner)?))
    }

    fn detach_(slf: PyRef<'_, Self>) -> PyResult<Py<Self>> {
        slf.inner
            .requires_grad
            .store(false, std::sync::atomic::Ordering::Release);
        slf.inner
            .is_leaf
            .store(true, std::sync::atomic::Ordering::Release);
        if let Ok(mut gf) = slf.inner.grad_fn.write() {
            *gf = None;
        }
        Ok(slf.into())
    }

    #[getter]
    fn data(&self) -> PyResult<PyTensor> {
        self.detach()
    }

    // ── View / Layout / Copy Methods ───────────────────────────────────

    fn contiguous(&self) -> PyResult<PyTensor> {
        Ok(PyTensor::wrap(ops::contiguous(&self.inner)?))
    }

    fn clone(&self) -> PyResult<PyTensor> {
        Ok(PyTensor::wrap(ops::clone_tensor(&self.inner)?))
    }

    #[pyo3(signature = (*shape))]
    fn view(&self, shape: &Bound<'_, PyTuple>) -> PyResult<PyTensor> {
        let req = extract_shape_isize(shape)?;
        Ok(PyTensor::wrap(ops::view(&self.inner, &req)?))
    }

    #[pyo3(signature = (*shape))]
    fn reshape(&self, shape: &Bound<'_, PyTuple>) -> PyResult<PyTensor> {
        let req = extract_shape_isize(shape)?;
        Ok(PyTensor::wrap(ops::reshape(&self.inner, &req)?))
    }

    fn transpose(&self, dim0: isize, dim1: isize) -> PyResult<PyTensor> {
        Ok(PyTensor::wrap(ops::transpose(&self.inner, dim0, dim1)?))
    }

    fn t(&self) -> PyResult<PyTensor> {
        Ok(PyTensor::wrap(ops::t_2d(&self.inner)?))
    }

    #[getter(T)]
    fn prop_t(&self) -> PyResult<PyTensor> {
        let ndim = self.inner.shape.len();
        let dims: Vec<isize> = (0..ndim)
            .rev()
            .map(|d| isize::try_from(d).unwrap_or(0))
            .collect();
        Ok(PyTensor::wrap(ops::permute(&self.inner, &dims)?))
    }

    #[pyo3(signature = (*dims))]
    fn permute(&self, dims: &Bound<'_, PyTuple>) -> PyResult<PyTensor> {
        let req = extract_shape_isize(dims)?;
        Ok(PyTensor::wrap(ops::permute(&self.inner, &req)?))
    }

    fn narrow(&self, dim: isize, start: isize, length: isize) -> PyResult<PyTensor> {
        Ok(PyTensor::wrap(ops::narrow(
            &self.inner,
            dim,
            start,
            length,
        )?))
    }

    #[pyo3(signature = (dim=None))]
    fn squeeze(&self, dim: Option<isize>) -> PyResult<PyTensor> {
        Ok(PyTensor::wrap(ops::squeeze(&self.inner, dim)?))
    }

    fn unsqueeze(&self, dim: isize) -> PyResult<PyTensor> {
        Ok(PyTensor::wrap(ops::unsqueeze(&self.inner, dim)?))
    }

    #[pyo3(signature = (*sizes))]
    fn expand(&self, sizes: &Bound<'_, PyTuple>) -> PyResult<PyTensor> {
        let req = extract_shape_isize(sizes)?;
        Ok(PyTensor::wrap(ops::expand(&self.inner, &req)?))
    }

    #[pyo3(signature = (size, stride, storage_offset=None))]
    fn as_strided(
        &self,
        size: Vec<isize>,
        stride: Vec<isize>,
        storage_offset: Option<isize>,
    ) -> PyResult<PyTensor> {
        let mut sz_u = Vec::with_capacity(size.len());
        for d in size {
            if d < 0 {
                return Err(FtPyError::runtime(format!(
                    "as_strided: negative size {d} is not allowed"
                ))
                .into());
            }
            sz_u.push(usize::try_from(d).map_err(|_| FtPyError::runtime("invalid size"))?);
        }
        let mut st_u = Vec::with_capacity(stride.len());
        for s in stride {
            if s < 0 {
                return Err(FtPyError::runtime(format!(
                    "as_strided: negative stride {s} is not allowed"
                ))
                .into());
            }
            st_u.push(usize::try_from(s).map_err(|_| FtPyError::runtime("invalid stride"))?);
        }
        let off_u = match storage_offset {
            Some(o) if o < 0 => {
                return Err(FtPyError::runtime(format!(
                    "as_strided: negative storage_offset {o} is not allowed"
                ))
                .into());
            }
            Some(o) => Some(usize::try_from(o).map_err(|_| FtPyError::runtime("invalid offset"))?),
            None => None,
        };
        Ok(PyTensor::wrap(ops::as_strided(
            &self.inner,
            sz_u,
            st_u,
            off_u,
        )?))
    }

    // ── Indexing (__getitem__, __setitem__) ────────────────────────────

    fn __getitem__(&self, index: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        let steps = parse_index_spec(index, &self.inner.shape)?;
        Ok(PyTensor::wrap(ops::basic_index(&self.inner, steps)?))
    }

    fn __setitem__(&self, index: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let steps = parse_index_spec(index, &self.inner.shape)?;
        let view = ops::basic_index(&self.inner, steps)?;
        if let Ok(src) = value.extract::<PyRef<'_, PyTensor>>() {
            ops::copy_inplace(&view, &src.inner)?;
            return Ok(());
        }
        if let Some((scalar, _)) = extract_scalar(value) {
            ops::fill_inplace(&view, scalar)?;
            return Ok(());
        }
        let src = tensor_from_py_data(value, Some(self.inner.dtype), false)?;
        ops::copy_inplace(&view, &src)?;
        Ok(())
    }

    // ── Conversion & Data Extraction ───────────────────────────────────

    #[pyo3(signature = (dtype=None, *, device=None))]
    fn to(&self, dtype: Option<&Bound<'_, PyAny>>, device: Option<&str>) -> PyResult<PyTensor> {
        if let Some(dev) = device
            && !dev.eq_ignore_ascii_case("cpu")
        {
            return Err(PyNotImplementedError::new_err(format!(
                "Tensor.to(device={dev:?}) is not implemented in the CPU-only FrankenTorch Python adapter"
            )));
        }
        // Allow positional `to("cpu")`
        if let Some(d_obj) = dtype
            && let Ok(s) = d_obj.extract::<String>()
        {
            if s.eq_ignore_ascii_case("cpu") {
                return Ok(PyTensor::wrap(Arc::clone(&self.inner)));
            }
            if s.eq_ignore_ascii_case("cuda")
                || s.starts_with("cuda:")
                || s.eq_ignore_ascii_case("mps")
            {
                return Err(PyNotImplementedError::new_err(format!(
                    "Tensor.to({s:?}) is not implemented in the CPU-only FrankenTorch Python adapter"
                )));
            }
        }
        let Some(target) = extract_dtype(dtype)? else {
            return Ok(PyTensor::wrap(Arc::clone(&self.inner)));
        };
        Ok(PyTensor::wrap(ops::to_dtype(&self.inner, target)?))
    }

    fn float(&self) -> PyResult<PyTensor> {
        Ok(PyTensor::wrap(ops::to_dtype(&self.inner, DType::F32)?))
    }

    fn double(&self) -> PyResult<PyTensor> {
        Ok(PyTensor::wrap(ops::to_dtype(&self.inner, DType::F64)?))
    }

    fn half(&self) -> PyResult<PyTensor> {
        Ok(PyTensor::wrap(ops::to_dtype(&self.inner, DType::F16)?))
    }

    fn bfloat16(&self) -> PyResult<PyTensor> {
        Ok(PyTensor::wrap(ops::to_dtype(&self.inner, DType::BF16)?))
    }

    fn int(&self) -> PyResult<PyTensor> {
        Ok(PyTensor::wrap(ops::to_dtype(&self.inner, DType::I32)?))
    }

    fn long(&self) -> PyResult<PyTensor> {
        Ok(PyTensor::wrap(ops::to_dtype(&self.inner, DType::I64)?))
    }

    fn bool(&self) -> PyResult<PyTensor> {
        Ok(PyTensor::wrap(ops::to_dtype(&self.inner, DType::Bool)?))
    }

    fn cpu(&self) -> PyTensor {
        PyTensor::wrap(Arc::clone(&self.inner))
    }

    fn item<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        if self.inner.numel() != 1 {
            return Err(FtPyError::runtime(format!(
                "a Tensor with {} elements cannot be converted to Scalar",
                self.inner.numel()
            ))
            .into());
        }
        match self.inner.dtype {
            DType::F64 => self.inner.to_f64_vec()?[0].into_bound_py_any(py),
            DType::F32 | DType::F16 | DType::BF16 => {
                f64::from(self.inner.to_f32_vec()?[0]).into_bound_py_any(py)
            }
            DType::I64 => self.inner.to_i64_vec()?[0].into_bound_py_any(py),
            DType::I32 => self.inner.to_i32_vec()?[0].into_bound_py_any(py),
            DType::Bool => self.inner.to_bool_vec()?[0].into_bound_py_any(py),
            other => Err(PyNotImplementedError::new_err(format!(
                "item() unsupported for dtype {other:?}"
            ))),
        }
    }

    fn tolist<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_py_nested(py, &self.inner)
    }

    // ── Arithmetic, Math, Linear Algebra, Reductions, Activations ──────

    #[pyo3(signature = (other, *, alpha=1.0))]
    fn add(&self, other: &Bound<'_, PyAny>, alpha: f64) -> PyResult<PyTensor> {
        if let Ok(rhs) = other.extract::<PyRef<'_, PyTensor>>() {
            return Ok(PyTensor::wrap(ops::binary_op(
                &self.inner,
                &rhs.inner,
                BinaryKind::Add,
                alpha,
            )?));
        }
        if let Some((val, kind)) = extract_scalar(other) {
            return Ok(PyTensor::wrap(ops::binary_scalar_op(
                &self.inner,
                val,
                kind,
                BinaryKind::Add,
                alpha,
                false,
            )?));
        }
        Err(PyTypeError::new_err(
            "add() argument 'other' must be Tensor or number",
        ))
    }

    #[pyo3(signature = (other, *, alpha=1.0))]
    fn sub(&self, other: &Bound<'_, PyAny>, alpha: f64) -> PyResult<PyTensor> {
        if let Ok(rhs) = other.extract::<PyRef<'_, PyTensor>>() {
            return Ok(PyTensor::wrap(ops::binary_op(
                &self.inner,
                &rhs.inner,
                BinaryKind::Sub,
                alpha,
            )?));
        }
        if let Some((val, kind)) = extract_scalar(other) {
            return Ok(PyTensor::wrap(ops::binary_scalar_op(
                &self.inner,
                val,
                kind,
                BinaryKind::Sub,
                alpha,
                false,
            )?));
        }
        Err(PyTypeError::new_err(
            "sub() argument 'other' must be Tensor or number",
        ))
    }

    fn mul(&self, other: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        if let Ok(rhs) = other.extract::<PyRef<'_, PyTensor>>() {
            return Ok(PyTensor::wrap(ops::binary_op(
                &self.inner,
                &rhs.inner,
                BinaryKind::Mul,
                1.0,
            )?));
        }
        if let Some((val, kind)) = extract_scalar(other) {
            return Ok(PyTensor::wrap(ops::binary_scalar_op(
                &self.inner,
                val,
                kind,
                BinaryKind::Mul,
                1.0,
                false,
            )?));
        }
        Err(PyTypeError::new_err(
            "mul() argument 'other' must be Tensor or number",
        ))
    }

    fn div(&self, other: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        if let Ok(rhs) = other.extract::<PyRef<'_, PyTensor>>() {
            return Ok(PyTensor::wrap(ops::binary_op(
                &self.inner,
                &rhs.inner,
                BinaryKind::Div,
                1.0,
            )?));
        }
        if let Some((val, kind)) = extract_scalar(other) {
            return Ok(PyTensor::wrap(ops::binary_scalar_op(
                &self.inner,
                val,
                kind,
                BinaryKind::Div,
                1.0,
                false,
            )?));
        }
        Err(PyTypeError::new_err(
            "div() argument 'other' must be Tensor or number",
        ))
    }

    fn neg(&self) -> PyResult<PyTensor> {
        Ok(PyTensor::wrap(ops::unary_op(&self.inner, UnaryKind::Neg)?))
    }

    fn abs(&self) -> PyResult<PyTensor> {
        Ok(PyTensor::wrap(ops::unary_op(&self.inner, UnaryKind::Abs)?))
    }

    fn exp(&self) -> PyResult<PyTensor> {
        Ok(PyTensor::wrap(ops::unary_op(&self.inner, UnaryKind::Exp)?))
    }

    fn log(&self) -> PyResult<PyTensor> {
        Ok(PyTensor::wrap(ops::unary_op(&self.inner, UnaryKind::Log)?))
    }

    fn sqrt(&self) -> PyResult<PyTensor> {
        Ok(PyTensor::wrap(ops::unary_op(&self.inner, UnaryKind::Sqrt)?))
    }

    fn pow(&self, exponent: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        if let Ok(exp_t) = exponent.extract::<PyRef<'_, PyTensor>>() {
            return Ok(PyTensor::wrap(ops::pow_tensor(&self.inner, &exp_t.inner)?));
        }
        if let Some((val, kind)) = extract_scalar(exponent) {
            return Ok(PyTensor::wrap(ops::pow_scalar(&self.inner, val, kind)?));
        }
        Err(PyTypeError::new_err(
            "pow() exponent must be Tensor or number",
        ))
    }

    #[pyo3(signature = (min=None, max=None))]
    fn clamp(&self, min: Option<f64>, max: Option<f64>) -> PyResult<PyTensor> {
        Ok(PyTensor::wrap(ops::clamp(&self.inner, min, max)?))
    }

    fn relu(&self) -> PyResult<PyTensor> {
        Ok(PyTensor::wrap(ops::unary_op(&self.inner, UnaryKind::Relu)?))
    }

    fn tanh(&self) -> PyResult<PyTensor> {
        Ok(PyTensor::wrap(ops::unary_op(&self.inner, UnaryKind::Tanh)?))
    }

    fn sigmoid(&self) -> PyResult<PyTensor> {
        Ok(PyTensor::wrap(ops::unary_op(
            &self.inner,
            UnaryKind::Sigmoid,
        )?))
    }

    #[pyo3(signature = (approximate="none"))]
    fn gelu(&self, approximate: &str) -> PyResult<PyTensor> {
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
        Ok(PyTensor::wrap(ops::unary_op(&self.inner, kind)?))
    }

    #[pyo3(signature = (dim, dtype=None))]
    fn softmax(&self, dim: isize, dtype: Option<&Bound<'_, PyAny>>) -> PyResult<PyTensor> {
        let dt = extract_dtype(dtype)?;
        Ok(PyTensor::wrap(ops::softmax(&self.inner, dim, false, dt)?))
    }

    #[pyo3(signature = (dim, dtype=None))]
    fn log_softmax(&self, dim: isize, dtype: Option<&Bound<'_, PyAny>>) -> PyResult<PyTensor> {
        let dt = extract_dtype(dtype)?;
        Ok(PyTensor::wrap(ops::softmax(&self.inner, dim, true, dt)?))
    }

    #[pyo3(signature = (dim=None, keepdim=false, *, dtype=None))]
    fn sum(
        &self,
        dim: Option<&Bound<'_, PyAny>>,
        keepdim: bool,
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyTensor> {
        let dims = extract_dims_opt(dim)?;
        let dt = extract_dtype(dtype)?;
        Ok(PyTensor::wrap(ops::sum(
            &self.inner,
            dims.as_deref(),
            keepdim,
            dt,
        )?))
    }

    #[pyo3(signature = (dim=None, keepdim=false, *, dtype=None))]
    fn mean(
        &self,
        dim: Option<&Bound<'_, PyAny>>,
        keepdim: bool,
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyTensor> {
        let dims = extract_dims_opt(dim)?;
        let dt = extract_dtype(dtype)?;
        Ok(PyTensor::wrap(ops::mean(
            &self.inner,
            dims.as_deref(),
            keepdim,
            dt,
        )?))
    }

    fn matmul(&self, other: &PyTensor) -> PyResult<PyTensor> {
        Ok(PyTensor::wrap(ops::matmul(&self.inner, &other.inner)?))
    }

    fn mm(&self, other: &PyTensor) -> PyResult<PyTensor> {
        Ok(PyTensor::wrap(ops::mm(&self.inner, &other.inner)?))
    }

    #[pyo3(signature = (mat1, mat2, *, beta=1.0, alpha=1.0))]
    fn addmm(&self, mat1: &PyTensor, mat2: &PyTensor, beta: f64, alpha: f64) -> PyResult<PyTensor> {
        Ok(PyTensor::wrap(ops::addmm(
            &self.inner,
            &mat1.inner,
            &mat2.inner,
            beta,
            alpha,
        )?))
    }

    // ── In-Place Mutations ─────────────────────────────────────────────

    #[pyo3(signature = (other, *, alpha=1.0))]
    fn add_(slf: PyRef<'_, Self>, other: &Bound<'_, PyAny>, alpha: f64) -> PyResult<Py<Self>> {
        if let Ok(rhs) = other.extract::<PyRef<'_, PyTensor>>() {
            ops::binary_inplace(&slf.inner, &rhs.inner, BinaryKind::Add, alpha)?;
            return Ok(slf.into());
        }
        if let Some((val, kind)) = extract_scalar(other) {
            ops::binary_scalar_inplace(&slf.inner, val, kind, BinaryKind::Add, alpha)?;
            return Ok(slf.into());
        }
        Err(PyTypeError::new_err(
            "add_() argument 'other' must be Tensor or number",
        ))
    }

    #[pyo3(signature = (other, *, alpha=1.0))]
    fn sub_(slf: PyRef<'_, Self>, other: &Bound<'_, PyAny>, alpha: f64) -> PyResult<Py<Self>> {
        if let Ok(rhs) = other.extract::<PyRef<'_, PyTensor>>() {
            ops::binary_inplace(&slf.inner, &rhs.inner, BinaryKind::Sub, alpha)?;
            return Ok(slf.into());
        }
        if let Some((val, kind)) = extract_scalar(other) {
            ops::binary_scalar_inplace(&slf.inner, val, kind, BinaryKind::Sub, alpha)?;
            return Ok(slf.into());
        }
        Err(PyTypeError::new_err(
            "sub_() argument 'other' must be Tensor or number",
        ))
    }

    fn mul_(slf: PyRef<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Py<Self>> {
        if let Ok(rhs) = other.extract::<PyRef<'_, PyTensor>>() {
            ops::binary_inplace(&slf.inner, &rhs.inner, BinaryKind::Mul, 1.0)?;
            return Ok(slf.into());
        }
        if let Some((val, kind)) = extract_scalar(other) {
            ops::binary_scalar_inplace(&slf.inner, val, kind, BinaryKind::Mul, 1.0)?;
            return Ok(slf.into());
        }
        Err(PyTypeError::new_err(
            "mul_() argument 'other' must be Tensor or number",
        ))
    }

    fn div_(slf: PyRef<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<Py<Self>> {
        if let Ok(rhs) = other.extract::<PyRef<'_, PyTensor>>() {
            ops::binary_inplace(&slf.inner, &rhs.inner, BinaryKind::Div, 1.0)?;
            return Ok(slf.into());
        }
        if let Some((val, kind)) = extract_scalar(other) {
            ops::binary_scalar_inplace(&slf.inner, val, kind, BinaryKind::Div, 1.0)?;
            return Ok(slf.into());
        }
        Err(PyTypeError::new_err(
            "div_() argument 'other' must be Tensor or number",
        ))
    }

    fn fill_(slf: PyRef<'_, Self>, value: &Bound<'_, PyAny>) -> PyResult<Py<Self>> {
        let (val, _) = extract_scalar(value)
            .ok_or_else(|| PyTypeError::new_err("fill_() value must be a number or bool"))?;
        ops::fill_inplace(&slf.inner, val)?;
        Ok(slf.into())
    }

    fn zero_(slf: PyRef<'_, Self>) -> PyResult<Py<Self>> {
        ops::fill_inplace(&slf.inner, 0.0)?;
        Ok(slf.into())
    }

    fn copy_(slf: PyRef<'_, Self>, src: &PyTensor) -> PyResult<Py<Self>> {
        ops::copy_inplace(&slf.inner, &src.inner)?;
        Ok(slf.into())
    }

    fn relu_(slf: PyRef<'_, Self>) -> PyResult<Py<Self>> {
        ops::relu_inplace(&slf.inner)?;
        Ok(slf.into())
    }

    // ── Python Operator Dunders ────────────────────────────────────────

    fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        self.add(other, 1.0)
    }

    fn __radd__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        if let Some((val, kind)) = extract_scalar(other) {
            return Ok(PyTensor::wrap(ops::binary_scalar_op(
                &self.inner,
                val,
                kind,
                BinaryKind::Add,
                1.0,
                true,
            )?));
        }
        self.add(other, 1.0)
    }

    fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        self.sub(other, 1.0)
    }

    fn __rsub__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        if let Some((val, kind)) = extract_scalar(other) {
            return Ok(PyTensor::wrap(ops::binary_scalar_op(
                &self.inner,
                val,
                kind,
                BinaryKind::Sub,
                1.0,
                true,
            )?));
        }
        Err(PyTypeError::new_err("unsupported operand types for -"))
    }

    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        self.mul(other)
    }

    fn __rmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        if let Some((val, kind)) = extract_scalar(other) {
            return Ok(PyTensor::wrap(ops::binary_scalar_op(
                &self.inner,
                val,
                kind,
                BinaryKind::Mul,
                1.0,
                true,
            )?));
        }
        self.mul(other)
    }

    fn __truediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        self.div(other)
    }

    fn __rtruediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        if let Some((val, kind)) = extract_scalar(other) {
            return Ok(PyTensor::wrap(ops::binary_scalar_op(
                &self.inner,
                val,
                kind,
                BinaryKind::Div,
                1.0,
                true,
            )?));
        }
        Err(PyTypeError::new_err("unsupported operand types for /"))
    }

    fn __neg__(&self) -> PyResult<PyTensor> {
        self.neg()
    }

    fn __pos__(&self) -> PyTensor {
        PyTensor::wrap(Arc::clone(&self.inner))
    }

    fn __abs__(&self) -> PyResult<PyTensor> {
        self.abs()
    }

    fn __pow__(
        &self,
        exponent: &Bound<'_, PyAny>,
        modulo: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyTensor> {
        if modulo.is_some_and(|m| !m.is_none()) {
            return Err(PyNotImplementedError::new_err(
                "3-argument pow() is not supported for Tensors",
            ));
        }
        self.pow(exponent)
    }

    fn __rpow__(
        &self,
        base: &Bound<'_, PyAny>,
        modulo: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyTensor> {
        if modulo.is_some_and(|m| !m.is_none()) {
            return Err(PyNotImplementedError::new_err(
                "3-argument pow() is not supported for Tensors",
            ));
        }
        if let Some((val, kind)) = extract_scalar(base) {
            let dt = ops::promote_scalar_dtype(self.inner.dtype, kind);
            let base_t = ops::full(Vec::new(), val, dt, false)?;
            return Ok(PyTensor::wrap(ops::pow_tensor(&base_t, &self.inner)?));
        }
        Err(PyTypeError::new_err("unsupported operand types for **"))
    }

    fn __matmul__(&self, other: &PyTensor) -> PyResult<PyTensor> {
        self.matmul(other)
    }

    fn __iadd__(&self, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(rhs) = other.extract::<PyRef<'_, PyTensor>>() {
            ops::binary_inplace(&self.inner, &rhs.inner, BinaryKind::Add, 1.0)?;
            return Ok(());
        }
        if let Some((val, kind)) = extract_scalar(other) {
            ops::binary_scalar_inplace(&self.inner, val, kind, BinaryKind::Add, 1.0)?;
            return Ok(());
        }
        Err(PyTypeError::new_err("unsupported operand types for +="))
    }

    fn __isub__(&self, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(rhs) = other.extract::<PyRef<'_, PyTensor>>() {
            ops::binary_inplace(&self.inner, &rhs.inner, BinaryKind::Sub, 1.0)?;
            return Ok(());
        }
        if let Some((val, kind)) = extract_scalar(other) {
            ops::binary_scalar_inplace(&self.inner, val, kind, BinaryKind::Sub, 1.0)?;
            return Ok(());
        }
        Err(PyTypeError::new_err("unsupported operand types for -="))
    }

    fn __imul__(&self, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(rhs) = other.extract::<PyRef<'_, PyTensor>>() {
            ops::binary_inplace(&self.inner, &rhs.inner, BinaryKind::Mul, 1.0)?;
            return Ok(());
        }
        if let Some((val, kind)) = extract_scalar(other) {
            ops::binary_scalar_inplace(&self.inner, val, kind, BinaryKind::Mul, 1.0)?;
            return Ok(());
        }
        Err(PyTypeError::new_err("unsupported operand types for *="))
    }

    fn __itruediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(rhs) = other.extract::<PyRef<'_, PyTensor>>() {
            ops::binary_inplace(&self.inner, &rhs.inner, BinaryKind::Div, 1.0)?;
            return Ok(());
        }
        if let Some((val, kind)) = extract_scalar(other) {
            ops::binary_scalar_inplace(&self.inner, val, kind, BinaryKind::Div, 1.0)?;
            return Ok(());
        }
        Err(PyTypeError::new_err("unsupported operand types for /="))
    }

    fn __len__(&self) -> PyResult<usize> {
        if self.inner.shape.is_empty() {
            return Err(PyTypeError::new_err("len() of a 0-d tensor"));
        }
        Ok(self.inner.shape[0])
    }

    fn __bool__(&self) -> PyResult<bool> {
        if self.inner.numel() == 0 {
            return Err(
                FtPyError::runtime("Boolean value of Tensor with no values is ambiguous").into(),
            );
        }
        if self.inner.numel() > 1 {
            return Err(FtPyError::runtime(
                "Boolean value of Tensor with more than one value is ambiguous",
            )
            .into());
        }
        Ok(self.inner.to_bool_vec()?[0])
    }

    fn __float__(&self) -> PyResult<f64> {
        if self.inner.numel() != 1 {
            return Err(PyTypeError::new_err(
                "only one element tensors can be converted to Python scalars",
            ));
        }
        Ok(self.inner.to_f64_vec()?[0])
    }

    fn __int__(&self) -> PyResult<i64> {
        if self.inner.numel() != 1 {
            return Err(PyTypeError::new_err(
                "only one element tensors can be converted to Python scalars",
            ));
        }
        Ok(self.inner.to_i64_vec()?[0])
    }

    fn __hash__(&self) -> isize {
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        {
            self.inner.id as isize
        }
    }

    fn __richcmp__<'py>(
        &self,
        py: Python<'py>,
        other: &Bound<'py, PyAny>,
        op: CompareOp,
    ) -> PyResult<Bound<'py, PyAny>> {
        let rhs_opt: Option<Arc<TensorInner>> =
            if let Ok(t) = other.extract::<PyRef<'_, PyTensor>>() {
                Some(Arc::clone(&t.inner))
            } else if let Some((val, kind)) = extract_scalar(other) {
                let dt = ops::promote_scalar_dtype(self.inner.dtype, kind);
                Some(ops::full(Vec::new(), val, dt, false)?)
            } else {
                None
            };
        let Some(rhs) = rhs_opt else {
            return match op {
                CompareOp::Eq => false.into_bound_py_any(py),
                CompareOp::Ne => true.into_bound_py_any(py),
                _ => Err(PyTypeError::new_err(
                    "unsupported comparison operand for Tensor",
                )),
            };
        };

        let out_shape = ft_kernel_cpu::compute_broadcast_shape(&self.inner.shape, &rhs.shape)
            .map_err(FtPyError::from)?;
        let numel = checked_numel(&out_shape)?;
        let a_strides = crate::storage::broadcast_strides_for_target(
            &self.inner.shape,
            &self.inner.strides,
            &out_shape,
        )?;
        let b_strides =
            crate::storage::broadcast_strides_for_target(&rhs.shape, &rhs.strides, &out_shape)?;
        let a_vals: Vec<f64> = {
            let g = self
                .inner
                .storage
                .read()
                .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
            let mut v = vec![0.0; numel];
            crate::storage::for_each_storage_index(
                &out_shape,
                &a_strides,
                self.inner.storage_offset,
                |i, s| {
                    v[i] = g.data.get_as_f64(s);
                },
            );
            v
        };
        let b_vals: Vec<f64> = {
            let g = rhs
                .storage
                .read()
                .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
            let mut v = vec![0.0; numel];
            crate::storage::for_each_storage_index(
                &out_shape,
                &b_strides,
                rhs.storage_offset,
                |i, s| {
                    v[i] = g.data.get_as_f64(s);
                },
            );
            v
        };
        let res: Vec<bool> = a_vals
            .into_iter()
            .zip(b_vals)
            .map(|(a, b)| match op {
                CompareOp::Eq => a == b,
                CompareOp::Ne => a != b,
                CompareOp::Lt => a < b,
                CompareOp::Le => a <= b,
                CompareOp::Gt => a > b,
                CompareOp::Ge => a >= b,
            })
            .collect();
        let out = TensorInner::new_contiguous(StorageData::Bool(res), out_shape, false)?;
        PyTensor::wrap(out).into_bound_py_any(py)
    }

    fn equal(&self, other: &PyTensor) -> PyResult<bool> {
        if self.inner.shape != other.inner.shape || self.inner.dtype != other.inner.dtype {
            return Ok(false);
        }
        Ok(self.inner.to_f64_vec()? == other.inner.to_f64_vec()?)
    }

    fn all(&self) -> PyResult<PyTensor> {
        let vals = self.inner.to_bool_vec()?;
        let res = vals.into_iter().all(|b| b);
        Ok(PyTensor::wrap(TensorInner::new_contiguous(
            StorageData::Bool(vec![res]),
            Vec::new(),
            false,
        )?))
    }

    fn any(&self) -> PyResult<PyTensor> {
        let vals = self.inner.to_bool_vec()?;
        let res = vals.into_iter().any(|b| b);
        Ok(PyTensor::wrap(TensorInner::new_contiguous(
            StorageData::Bool(vec![res]),
            Vec::new(),
            false,
        )?))
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let list_repr = to_py_nested(py, &self.inner)?.repr()?.to_string();
        let mut extras = Vec::new();
        if self.inner.dtype != get_default_dtype() {
            extras.push(format!("dtype={}", PyDType::py_name(self.inner.dtype)));
        }
        if let Some(gf) = self.inner.grad_fn_name() {
            extras.push(format!("grad_fn=<{gf}>"));
        } else if self.inner.requires_grad() {
            extras.push("requires_grad=True".to_string());
        }
        if extras.is_empty() {
            Ok(format!("tensor({list_repr})"))
        } else {
            Ok(format!("tensor({list_repr}, {})", extras.join(", ")))
        }
    }

    fn __str__(&self, py: Python<'_>) -> PyResult<String> {
        self.__repr__(py)
    }

    fn __getattr__(&self, name: &str) -> PyResult<Py<PyAny>> {
        if (name.starts_with("__") && name.ends_with("__"))
            || name.starts_with("_pytest")
            || name == "_is_param"
        {
            return Err(PyAttributeError::new_err(format!(
                "'Tensor' object has no attribute '{name}'"
            )));
        }
        Err(PyNotImplementedError::new_err(format!(
            "Tensor.{name} is not implemented in the declared FrankenTorch Python adapter subset (strict native Rust mode; no silent fallback)"
        )))
    }
}
