#![forbid(unsafe_code)]

use std::sync::Arc;

use ft_core::{DType, Device, TensorMeta, contiguous_strides};

use crate::autograd::{
    BackwardOp, Edge, GradNode, SavedTensor, SliceStep, TensorInner, get_default_dtype,
    global_rng_session, inc_ft_api_calls, inc_ft_core_calls, inc_ft_kernel_cpu_calls,
    is_grad_enabled,
};
use crate::error::{FtPyError, FtPyResult};
use crate::storage::{
    StorageData, broadcast_strides_for_target, checked_numel, compute_view_strides,
    fill_storage_scalar, for_each_storage_index, gather_to_storage, has_internal_overlap,
    has_partial_overlap, normalize_dim, resolve_shape_with_neg_one, scatter_write_storage,
};

#[derive(Debug, Clone, Copy)]
pub enum ScalarKind {
    Bool,
    Int,
    Float,
}

#[derive(Debug, Clone, Copy)]
pub enum BinaryKind {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Debug, Clone, Copy)]
pub enum UnaryKind {
    Neg,
    Abs,
    Exp,
    Log,
    Sqrt,
    Relu,
    Tanh,
    Sigmoid,
    GeluExact,
    GeluTanh,
}

/// Promote two tensor dtypes via `ft_core::DType::promote_types`.
#[must_use]
pub fn promote_tensor_dtypes(a: DType, b: DType) -> DType {
    inc_ft_core_calls();
    a.promote_types(b)
}

/// Promote a tensor dtype with a Python scalar category matching PyTorch 2.x rules.
#[must_use]
pub fn promote_scalar_dtype(tensor_dtype: DType, kind: ScalarKind) -> DType {
    inc_ft_core_calls();
    match kind {
        ScalarKind::Bool => tensor_dtype,
        ScalarKind::Int => {
            if tensor_dtype == DType::Bool {
                DType::I64
            } else {
                tensor_dtype
            }
        }
        ScalarKind::Float => {
            if tensor_dtype.is_floating_point() {
                tensor_dtype
            } else {
                get_default_dtype()
            }
        }
    }
}

/// Compute dtype for true division (`/`): integers & bool promote to default float dtype.
#[must_use]
pub fn promote_div_dtype(a: DType, b: DType) -> DType {
    let p = promote_tensor_dtypes(a, b);
    if p.is_floating_point() {
        p
    } else {
        get_default_dtype()
    }
}

/// Check if an in-place arithmetic op can write `src_dtype` into `dst_dtype`.
fn ensure_inplace_dtype_castable(dst: DType, result: DType) -> FtPyResult<()> {
    if dst == result {
        return Ok(());
    }
    if result.is_floating_point() && !dst.is_floating_point() {
        return Err(FtPyError::runtime(format!(
            "result type {result:?} can't be cast to the desired output type {dst:?}"
        )));
    }
    if result.is_integer() && dst == DType::Bool {
        return Err(FtPyError::runtime(format!(
            "result type {result:?} can't be cast to the desired output type {dst:?}"
        )));
    }
    Ok(())
}

/// Check autograd & overlap invariants before any in-place write to `target`.
fn validate_inplace_target(target: &Arc<TensorInner>, check_grad: bool) -> FtPyResult<()> {
    if check_grad && is_grad_enabled() {
        if target.is_leaf() && target.requires_grad() {
            return Err(FtPyError::runtime(
                "a leaf Variable that requires grad is being used in an in-place operation.",
            ));
        }
        if target.is_view_of_leaf_requiring_grad() && target.requires_grad() {
            return Err(FtPyError::runtime(
                "a view of a leaf Variable that requires grad is being used in an in-place operation.",
            ));
        }
    }
    if has_internal_overlap(&target.shape, &target.strides) {
        return Err(FtPyError::runtime(
            "unsupported operation: more than one element of the written-to tensor refers to a single memory location. Please clone() the tensor before performing the operation.",
        ));
    }
    Ok(())
}

// ── Creation ops ────────────────────────────────────────────────────────

pub fn zeros(shape: Vec<usize>, dtype: DType, requires_grad: bool) -> FtPyResult<Arc<TensorInner>> {
    let numel = checked_numel(&shape)?;
    let data = StorageData::zeros(dtype, numel).ok_or_else(|| {
        FtPyError::not_implemented(format!(
            "zeros does not support dtype {dtype:?} in the declared subset"
        ))
    })?;
    TensorInner::new_contiguous(data, shape, requires_grad)
}

pub fn ones(shape: Vec<usize>, dtype: DType, requires_grad: bool) -> FtPyResult<Arc<TensorInner>> {
    full(shape, 1.0, dtype, requires_grad)
}

#[allow(clippy::cast_possible_truncation)]
pub fn full(
    shape: Vec<usize>,
    fill_value: f64,
    dtype: DType,
    requires_grad: bool,
) -> FtPyResult<Arc<TensorInner>> {
    let numel = checked_numel(&shape)?;
    let data = match dtype {
        DType::F32 => StorageData::F32(vec![fill_value as f32; numel]),
        DType::F64 => StorageData::F64(vec![fill_value; numel]),
        DType::I32 => StorageData::I32(vec![fill_value as i32; numel]),
        DType::I64 => StorageData::I64(vec![fill_value as i64; numel]),
        DType::Bool => StorageData::Bool(vec![fill_value != 0.0; numel]),
        DType::F16 => StorageData::F16(vec![ft_core::Float16::from_f32(fill_value as f32); numel]),
        DType::BF16 => {
            StorageData::BF16(vec![ft_core::BFloat16::from_f32(fill_value as f32); numel])
        }
        other => {
            return Err(FtPyError::not_implemented(format!(
                "full does not support dtype {other:?} in the declared subset"
            )));
        }
    };
    TensorInner::new_contiguous(data, shape, requires_grad)
}

pub fn empty(shape: Vec<usize>, dtype: DType, requires_grad: bool) -> FtPyResult<Arc<TensorInner>> {
    // Safe zero-initialized backing allocation (no uninitialized memory exposure).
    zeros(shape, dtype, requires_grad)
}

pub fn ones_like_no_grad(t: &Arc<TensorInner>) -> FtPyResult<Arc<TensorInner>> {
    ones(t.shape.clone(), t.dtype, false)
}

pub fn zeros_like_no_grad(t: &Arc<TensorInner>) -> FtPyResult<Arc<TensorInner>> {
    zeros(t.shape.clone(), t.dtype, false)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn arange(
    start: f64,
    end: f64,
    step: f64,
    dtype: DType,
    requires_grad: bool,
) -> FtPyResult<Arc<TensorInner>> {
    if !start.is_finite() || !end.is_finite() || !step.is_finite() {
        return Err(FtPyError::runtime(
            "arange requires finite start, end, step",
        ));
    }
    if step == 0.0 {
        return Err(FtPyError::runtime("step must be nonzero"));
    }
    if (step > 0.0 && start > end) || (step < 0.0 && start < end) {
        return Err(FtPyError::runtime(
            "upper bound and larger bound inconsistent with step sign",
        ));
    }
    let count = if start == end {
        0usize
    } else {
        ((end - start) / step).ceil().max(0.0) as usize
    };
    let data = match dtype {
        DType::I64 => {
            let s = start as i64;
            let st = step as i64;
            StorageData::I64((0..count).map(|i| s + (i as i64) * st).collect())
        }
        DType::I32 => {
            let s = start as i32;
            let st = step as i32;
            StorageData::I32((0..count).map(|i| s + (i as i32) * st).collect())
        }
        DType::F32 => {
            let vals: Vec<f32> = (0..count)
                .map(|i| (start + (i as f64) * step) as f32)
                .collect();
            StorageData::F32(vals)
        }
        DType::F64 => {
            let vals: Vec<f64> = (0..count).map(|i| start + (i as f64) * step).collect();
            StorageData::F64(vals)
        }
        DType::F16 => {
            let vals = (0..count)
                .map(|i| ft_core::Float16::from_f32((start + (i as f64) * step) as f32))
                .collect();
            StorageData::F16(vals)
        }
        DType::BF16 => {
            let vals = (0..count)
                .map(|i| ft_core::BFloat16::from_f32((start + (i as f64) * step) as f32))
                .collect();
            StorageData::BF16(vals)
        }
        other => {
            return Err(FtPyError::runtime(format!(
                "arange does not support dtype {other:?}"
            )));
        }
    };
    TensorInner::new_contiguous(data, vec![count], requires_grad)
}

pub fn manual_seed(seed: u64) -> FtPyResult<()> {
    let mut sess = global_rng_session()
        .lock()
        .map_err(|_| FtPyError::runtime("RNG session lock poisoned"))?;
    sess.manual_seed(seed);
    inc_ft_api_calls();
    Ok(())
}

#[allow(clippy::cast_possible_truncation)]
pub fn randn(shape: Vec<usize>, dtype: DType, requires_grad: bool) -> FtPyResult<Arc<TensorInner>> {
    if !dtype.is_floating_point() {
        return Err(FtPyError::runtime(format!(
            "\"normal_kernel_cpu\" not implemented for '{dtype:?}'"
        )));
    }
    let numel = checked_numel(&shape)?;
    if numel == 0 {
        return zeros(shape, dtype, requires_grad);
    }
    let vals_f64 = {
        let mut sess = global_rng_session()
            .lock()
            .map_err(|_| FtPyError::runtime("RNG session lock poisoned"))?;
        let node = sess.randn(vec![numel], false)?;
        let values = sess.tensor_values(node)?;
        sess.clear_autograd_graph();
        inc_ft_api_calls();
        values
    };
    let data = match dtype {
        DType::F64 => StorageData::F64(vals_f64),
        DType::F32 => StorageData::F32(vals_f64.into_iter().map(|v| v as f32).collect()),
        DType::F16 => StorageData::F16(
            vals_f64
                .into_iter()
                .map(|v| ft_core::Float16::from_f32(v as f32))
                .collect(),
        ),
        DType::BF16 => StorageData::BF16(
            vals_f64
                .into_iter()
                .map(|v| ft_core::BFloat16::from_f32(v as f32))
                .collect(),
        ),
        other => {
            return Err(FtPyError::runtime(format!(
                "randn does not support dtype {other:?}"
            )));
        }
    };
    TensorInner::new_contiguous(data, shape, requires_grad)
}

#[allow(clippy::cast_possible_truncation)]
pub fn rand(shape: Vec<usize>, dtype: DType, requires_grad: bool) -> FtPyResult<Arc<TensorInner>> {
    if !dtype.is_floating_point() {
        return Err(FtPyError::runtime(format!(
            "\"uniform_kernel_cpu\" not implemented for '{dtype:?}'"
        )));
    }
    let numel = checked_numel(&shape)?;
    if numel == 0 {
        return zeros(shape, dtype, requires_grad);
    }
    let vals_f64 = {
        let mut sess = global_rng_session()
            .lock()
            .map_err(|_| FtPyError::runtime("RNG session lock poisoned"))?;
        let node = sess.rand(vec![numel], false)?;
        let values = sess.tensor_values(node)?;
        sess.clear_autograd_graph();
        inc_ft_api_calls();
        values
    };
    let data = match dtype {
        DType::F64 => StorageData::F64(vals_f64),
        DType::F32 => StorageData::F32(vals_f64.into_iter().map(|v| v as f32).collect()),
        DType::F16 => StorageData::F16(
            vals_f64
                .into_iter()
                .map(|v| ft_core::Float16::from_f32(v as f32))
                .collect(),
        ),
        DType::BF16 => StorageData::BF16(
            vals_f64
                .into_iter()
                .map(|v| ft_core::BFloat16::from_f32(v as f32))
                .collect(),
        ),
        other => {
            return Err(FtPyError::runtime(format!(
                "rand does not support dtype {other:?}"
            )));
        }
    };
    TensorInner::new_contiguous(data, shape, requires_grad)
}

// ── Cast / Contiguous / Clone / Detach ──────────────────────────────────

pub fn cast_no_grad(t: &Arc<TensorInner>, target_dtype: DType) -> FtPyResult<Arc<TensorInner>> {
    let data = {
        let guard = t
            .storage
            .read()
            .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
        gather_to_storage(
            &guard.data,
            &t.shape,
            &t.strides,
            t.storage_offset,
            target_dtype,
        )?
    };
    TensorInner::new_contiguous(data, t.shape.clone(), false)
}

pub fn to_dtype(t: &Arc<TensorInner>, target_dtype: DType) -> FtPyResult<Arc<TensorInner>> {
    if t.dtype == target_dtype {
        return Ok(Arc::clone(t));
    }
    let data = {
        let guard = t
            .storage
            .read()
            .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
        gather_to_storage(
            &guard.data,
            &t.shape,
            &t.strides,
            t.storage_offset,
            target_dtype,
        )?
    };
    let grad_fn = if is_grad_enabled() && t.requires_grad() && target_dtype.is_floating_point() {
        Some(GradNode::new(
            BackwardOp::ToDType {
                input_dtype: t.dtype,
            },
            vec![Edge::to_tensor(t)],
            Vec::new(),
        ))
    } else {
        None
    };
    TensorInner::new_with_grad_fn(data, t.shape.clone(), grad_fn)
}

pub fn contiguous(t: &Arc<TensorInner>) -> FtPyResult<Arc<TensorInner>> {
    if t.is_contiguous() {
        return Ok(Arc::clone(t));
    }
    let data = {
        let guard = t
            .storage
            .read()
            .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
        gather_to_storage(&guard.data, &t.shape, &t.strides, t.storage_offset, t.dtype)?
    };
    let grad_fn = if is_grad_enabled() && t.requires_grad() {
        Some(GradNode::new(
            BackwardOp::Identity,
            vec![Edge::to_tensor(t)],
            Vec::new(),
        ))
    } else {
        None
    };
    TensorInner::new_with_grad_fn(data, t.shape.clone(), grad_fn)
}

pub fn clone_tensor(t: &Arc<TensorInner>) -> FtPyResult<Arc<TensorInner>> {
    let data = {
        let guard = t
            .storage
            .read()
            .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
        gather_to_storage(&guard.data, &t.shape, &t.strides, t.storage_offset, t.dtype)?
    };
    let grad_fn = if is_grad_enabled() && t.requires_grad() {
        Some(GradNode::new(
            BackwardOp::Identity,
            vec![Edge::to_tensor(t)],
            Vec::new(),
        ))
    } else {
        None
    };
    TensorInner::new_with_grad_fn(data, t.shape.clone(), grad_fn)
}

pub fn detach(t: &Arc<TensorInner>) -> FtPyResult<Arc<TensorInner>> {
    TensorInner::new_view(
        t,
        t.shape.clone(),
        t.strides.clone(),
        t.storage_offset,
        None,
        true,
    )
}

// ── Zero-Copy View Operations ───────────────────────────────────────────

pub fn view(t: &Arc<TensorInner>, requested: &[isize]) -> FtPyResult<Arc<TensorInner>> {
    let new_shape = resolve_shape_with_neg_one(t.numel(), requested)?;
    let Some(new_strides) = compute_view_strides(&t.shape, &t.strides, &new_shape) else {
        return Err(FtPyError::runtime(
            "view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.",
        ));
    };
    let grad_fn = if is_grad_enabled() && t.requires_grad() {
        Some(GradNode::new(
            BackwardOp::View {
                input_shape: t.shape.clone(),
            },
            vec![Edge::to_tensor(t)],
            Vec::new(),
        ))
    } else {
        None
    };
    TensorInner::new_view(t, new_shape, new_strides, t.storage_offset, grad_fn, false)
}

pub fn reshape(t: &Arc<TensorInner>, requested: &[isize]) -> FtPyResult<Arc<TensorInner>> {
    let new_shape = resolve_shape_with_neg_one(t.numel(), requested)?;
    if let Some(new_strides) = compute_view_strides(&t.shape, &t.strides, &new_shape) {
        let grad_fn = if is_grad_enabled() && t.requires_grad() {
            Some(GradNode::new(
                BackwardOp::View {
                    input_shape: t.shape.clone(),
                },
                vec![Edge::to_tensor(t)],
                Vec::new(),
            ))
        } else {
            None
        };
        return TensorInner::new_view(t, new_shape, new_strides, t.storage_offset, grad_fn, false);
    }
    let contig = contiguous(t)?;
    let new_strides = contiguous_strides(&new_shape);
    let grad_fn = if is_grad_enabled() && contig.requires_grad() {
        Some(GradNode::new(
            BackwardOp::View {
                input_shape: contig.shape.clone(),
            },
            vec![Edge::to_tensor(&contig)],
            Vec::new(),
        ))
    } else {
        None
    };
    TensorInner::new_view(
        &contig,
        new_shape,
        new_strides,
        contig.storage_offset,
        grad_fn,
        false,
    )
}

pub fn transpose(t: &Arc<TensorInner>, dim0: isize, dim1: isize) -> FtPyResult<Arc<TensorInner>> {
    let ndim = t.shape.len();
    let d0 = normalize_dim(dim0, ndim)?;
    let d1 = normalize_dim(dim1, ndim)?;
    let mut new_shape = t.shape.clone();
    let mut new_strides = t.strides.clone();
    new_shape.swap(d0, d1);
    new_strides.swap(d0, d1);
    let grad_fn = if is_grad_enabled() && t.requires_grad() {
        Some(GradNode::new(
            BackwardOp::Transpose { dim0: d0, dim1: d1 },
            vec![Edge::to_tensor(t)],
            Vec::new(),
        ))
    } else {
        None
    };
    TensorInner::new_view(t, new_shape, new_strides, t.storage_offset, grad_fn, false)
}

pub fn t_2d(t: &Arc<TensorInner>) -> FtPyResult<Arc<TensorInner>> {
    if t.shape.len() > 2 {
        return Err(FtPyError::runtime(format!(
            "t() expects a tensor with <= 2 dimensions, but self is {}D",
            t.shape.len()
        )));
    }
    if t.shape.len() < 2 {
        return TensorInner::new_view(
            t,
            t.shape.clone(),
            t.strides.clone(),
            t.storage_offset,
            if is_grad_enabled() && t.requires_grad() {
                Some(GradNode::new(
                    BackwardOp::Identity,
                    vec![Edge::to_tensor(t)],
                    Vec::new(),
                ))
            } else {
                None
            },
            false,
        );
    }
    transpose(t, 0, 1)
}

pub fn permute(t: &Arc<TensorInner>, dims: &[isize]) -> FtPyResult<Arc<TensorInner>> {
    let ndim = t.shape.len();
    if dims.len() != ndim {
        return Err(FtPyError::runtime(format!(
            "permute(sparse_coo): number of dimensions in the tensor input ({ndim}) does not match the length of the desired ordering of dimensions ({}).",
            dims.len()
        )));
    }
    let mut seen = vec![false; ndim];
    let mut resolved = Vec::with_capacity(ndim);
    for &d in dims {
        let u = normalize_dim(d, ndim)?;
        if seen[u] {
            return Err(FtPyError::runtime(
                "permute(): duplicate dims are not allowed.",
            ));
        }
        seen[u] = true;
        resolved.push(u);
    }
    let new_shape: Vec<usize> = resolved.iter().map(|&i| t.shape[i]).collect();
    let new_strides: Vec<usize> = resolved.iter().map(|&i| t.strides[i]).collect();
    let grad_fn = if is_grad_enabled() && t.requires_grad() {
        Some(GradNode::new(
            BackwardOp::Permute { dims: resolved },
            vec![Edge::to_tensor(t)],
            Vec::new(),
        ))
    } else {
        None
    };
    TensorInner::new_view(t, new_shape, new_strides, t.storage_offset, grad_fn, false)
}

pub fn narrow(
    t: &Arc<TensorInner>,
    dim: isize,
    start: isize,
    length: isize,
) -> FtPyResult<Arc<TensorInner>> {
    if t.shape.is_empty() {
        return Err(FtPyError::runtime(
            "narrow() cannot be applied to a 0-dim tensor.",
        ));
    }
    let d = normalize_dim(dim, t.shape.len())?;
    let dim_size = t.shape[d];
    let dim_size_i = isize::try_from(dim_size).map_err(|_| FtPyError::runtime("size overflow"))?;
    let mut s = start;
    if s < 0 {
        s += dim_size_i;
    }
    if s < 0 || s > dim_size_i {
        return Err(FtPyError::runtime(format!(
            "start out of range (expected to be in range of [-{dim_size}, {dim_size}], but got {start})"
        )));
    }
    if length < 0 {
        return Err(FtPyError::runtime("narrow(): length must be non-negative."));
    }
    let s_u = usize::try_from(s).map_err(|_| FtPyError::runtime("start out of range"))?;
    let l_u = usize::try_from(length).map_err(|_| FtPyError::runtime("length out of range"))?;
    if s_u + l_u > dim_size {
        return Err(FtPyError::runtime(format!(
            "start ({s_u}) + length ({l_u}) exceeds dimension size ({dim_size})."
        )));
    }
    let mut new_shape = t.shape.clone();
    new_shape[d] = l_u;
    let new_offset = t
        .storage_offset
        .checked_add(
            s_u.checked_mul(t.strides[d])
                .ok_or_else(|| FtPyError::runtime("narrow offset overflow"))?,
        )
        .ok_or_else(|| FtPyError::runtime("narrow offset overflow"))?;
    let grad_fn = if is_grad_enabled() && t.requires_grad() {
        Some(GradNode::new(
            BackwardOp::Narrow {
                input_shape: t.shape.clone(),
                dim: d,
                start: s_u,
            },
            vec![Edge::to_tensor(t)],
            Vec::new(),
        ))
    } else {
        None
    };
    TensorInner::new_view(t, new_shape, t.strides.clone(), new_offset, grad_fn, false)
}

pub fn squeeze(t: &Arc<TensorInner>, dim: Option<isize>) -> FtPyResult<Arc<TensorInner>> {
    let mut new_shape = Vec::new();
    let mut new_strides = Vec::new();
    if let Some(d_in) = dim {
        if t.shape.is_empty() {
            if d_in != 0 && d_in != -1 {
                return Err(FtPyError::index(format!(
                    "Dimension out of range (expected to be in range of [-1, 0], but got {d_in})"
                )));
            }
            new_shape = t.shape.clone();
            new_strides = t.strides.clone();
        } else {
            let d = normalize_dim(d_in, t.shape.len())?;
            for i in 0..t.shape.len() {
                if i == d && t.shape[i] == 1 {
                    continue;
                }
                new_shape.push(t.shape[i]);
                new_strides.push(t.strides[i]);
            }
        }
    } else {
        for i in 0..t.shape.len() {
            if t.shape[i] != 1 {
                new_shape.push(t.shape[i]);
                new_strides.push(t.strides[i]);
            }
        }
    }
    let grad_fn = if is_grad_enabled() && t.requires_grad() {
        Some(GradNode::new(
            BackwardOp::Squeeze {
                input_shape: t.shape.clone(),
            },
            vec![Edge::to_tensor(t)],
            Vec::new(),
        ))
    } else {
        None
    };
    TensorInner::new_view(t, new_shape, new_strides, t.storage_offset, grad_fn, false)
}

pub fn unsqueeze(t: &Arc<TensorInner>, dim: isize) -> FtPyResult<Arc<TensorInner>> {
    let new_ndim = t.shape.len() + 1;
    let d = normalize_dim(dim, new_ndim)?;
    let mut new_shape = t.shape.clone();
    let mut new_strides = t.strides.clone();
    let stride = if d < t.shape.len() {
        t.shape[d].saturating_mul(t.strides[d])
    } else {
        1
    };
    new_shape.insert(d, 1);
    new_strides.insert(d, stride);
    let grad_fn = if is_grad_enabled() && t.requires_grad() {
        Some(GradNode::new(
            BackwardOp::Unsqueeze { dim: d },
            vec![Edge::to_tensor(t)],
            Vec::new(),
        ))
    } else {
        None
    };
    TensorInner::new_view(t, new_shape, new_strides, t.storage_offset, grad_fn, false)
}

pub fn expand(t: &Arc<TensorInner>, sizes: &[isize]) -> FtPyResult<Arc<TensorInner>> {
    if sizes.len() < t.shape.len() {
        return Err(FtPyError::runtime(format!(
            "expand(sizes={sizes:?}): the number of sizes provided ({}) must be greater or equal to the number of dimensions in the tensor ({})",
            sizes.len(),
            t.shape.len()
        )));
    }
    let lead = sizes.len() - t.shape.len();
    let mut new_shape = Vec::with_capacity(sizes.len());
    let mut new_strides = Vec::with_capacity(sizes.len());

    for (i, &req) in sizes.iter().enumerate() {
        if i < lead {
            if req < 0 {
                return Err(FtPyError::runtime(format!(
                    "The expanded size of the tensor ({req}) isn't allowed in a leading, non-existing dimension {i}"
                )));
            }
            let sz = usize::try_from(req).map_err(|_| FtPyError::runtime("invalid expand size"))?;
            new_shape.push(sz);
            new_strides.push(0);
        } else {
            let src_i = i - lead;
            let src_sz = t.shape[src_i];
            if req == -1 {
                new_shape.push(src_sz);
                new_strides.push(t.strides[src_i]);
            } else if req < 0 {
                return Err(FtPyError::runtime(format!("invalid expand size {req}")));
            } else {
                let sz =
                    usize::try_from(req).map_err(|_| FtPyError::runtime("invalid expand size"))?;
                if sz == src_sz {
                    new_shape.push(sz);
                    new_strides.push(t.strides[src_i]);
                } else if src_sz == 1 {
                    new_shape.push(sz);
                    new_strides.push(0);
                } else {
                    return Err(FtPyError::runtime(format!(
                        "The expanded size of the tensor ({sz}) must match the existing size ({src_sz}) at non-singleton dimension {i}."
                    )));
                }
            }
        }
    }

    let grad_fn = if is_grad_enabled() && t.requires_grad() {
        Some(GradNode::new(
            BackwardOp::Expand {
                input_shape: t.shape.clone(),
            },
            vec![Edge::to_tensor(t)],
            Vec::new(),
        ))
    } else {
        None
    };
    TensorInner::new_view(t, new_shape, new_strides, t.storage_offset, grad_fn, false)
}

pub fn as_strided(
    t: &Arc<TensorInner>,
    size: Vec<usize>,
    stride: Vec<usize>,
    storage_offset: Option<usize>,
) -> FtPyResult<Arc<TensorInner>> {
    if size.len() != stride.len() {
        return Err(FtPyError::runtime(format!(
            "mismatch in length of strides and shape: {} vs {}",
            stride.len(),
            size.len()
        )));
    }
    let offset = storage_offset.unwrap_or(t.storage_offset);
    let storage_len = t
        .storage
        .read()
        .map_err(|_| FtPyError::runtime("storage lock poisoned"))?
        .data
        .len();
    let grad_fn = if is_grad_enabled() && t.requires_grad() {
        Some(GradNode::new(
            BackwardOp::AsStrided {
                input_shape: t.shape.clone(),
                input_strides: t.strides.clone(),
                input_offset: t.storage_offset,
                view_shape: size.clone(),
                view_strides: stride.clone(),
                view_offset: offset,
                storage_len,
            },
            vec![Edge::to_tensor(t)],
            Vec::new(),
        ))
    } else {
        None
    };
    TensorInner::new_view(t, size, stride, offset, grad_fn, false)
}

pub fn basic_index(t: &Arc<TensorInner>, steps: Vec<SliceStep>) -> FtPyResult<Arc<TensorInner>> {
    let mut new_shape = Vec::new();
    let mut new_strides = Vec::new();
    let mut new_offset = t.storage_offset;
    let mut src_dim = 0usize;

    for step in &steps {
        match step {
            SliceStep::NewAxis => {
                new_shape.push(1);
                let st = if src_dim < t.shape.len() {
                    t.shape[src_dim].saturating_mul(t.strides[src_dim])
                } else {
                    1
                };
                new_strides.push(st);
            }
            SliceStep::Int(idx) => {
                if src_dim >= t.shape.len() {
                    return Err(FtPyError::index(format!(
                        "too many indices for tensor of dimension {}",
                        t.shape.len()
                    )));
                }
                if *idx >= t.shape[src_dim] {
                    return Err(FtPyError::index(format!(
                        "index {idx} is out of bounds for dimension {src_dim} with size {}",
                        t.shape[src_dim]
                    )));
                }
                new_offset = new_offset
                    .checked_add(idx * t.strides[src_dim])
                    .ok_or_else(|| FtPyError::runtime("index offset overflow"))?;
                src_dim += 1;
            }
            SliceStep::Range { start, step, len } => {
                if src_dim >= t.shape.len() {
                    return Err(FtPyError::index(format!(
                        "too many indices for tensor of dimension {}",
                        t.shape.len()
                    )));
                }
                if *len > 0 {
                    new_offset = new_offset
                        .checked_add(start * t.strides[src_dim])
                        .ok_or_else(|| FtPyError::runtime("slice offset overflow"))?;
                }
                new_shape.push(*len);
                new_strides.push(t.strides[src_dim].saturating_mul(*step));
                src_dim += 1;
            }
        }
    }
    while src_dim < t.shape.len() {
        new_shape.push(t.shape[src_dim]);
        new_strides.push(t.strides[src_dim]);
        src_dim += 1;
    }

    let grad_fn = if is_grad_enabled() && t.requires_grad() {
        Some(GradNode::new(
            BackwardOp::Slice {
                input_shape: t.shape.clone(),
                steps,
            },
            vec![Edge::to_tensor(t)],
            Vec::new(),
        ))
    } else {
        None
    };
    TensorInner::new_view(t, new_shape, new_strides, new_offset, grad_fn, false)
}

// ── Elementwise Binary Operations (driving ft-kernel-cpu) ───────────────

fn broadcast_materialize_f64(t: &Arc<TensorInner>, target_shape: &[usize]) -> FtPyResult<Vec<f64>> {
    let b_strides = broadcast_strides_for_target(&t.shape, &t.strides, target_shape)?;
    let guard = t
        .storage
        .read()
        .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
    let numel = checked_numel(target_shape)?;
    let mut out = vec![0.0f64; numel];
    for_each_storage_index(target_shape, &b_strides, t.storage_offset, |i, s_idx| {
        out[i] = guard.data.get_as_f64(s_idx);
    });
    Ok(out)
}

fn broadcast_materialize_f32(t: &Arc<TensorInner>, target_shape: &[usize]) -> FtPyResult<Vec<f32>> {
    let b_strides = broadcast_strides_for_target(&t.shape, &t.strides, target_shape)?;
    let guard = t
        .storage
        .read()
        .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
    let numel = checked_numel(target_shape)?;
    let mut out = vec![0.0f32; numel];
    for_each_storage_index(target_shape, &b_strides, t.storage_offset, |i, s_idx| {
        out[i] = guard.data.get_as_f32(s_idx);
    });
    Ok(out)
}

fn broadcast_materialize_i64(t: &Arc<TensorInner>, target_shape: &[usize]) -> FtPyResult<Vec<i64>> {
    let b_strides = broadcast_strides_for_target(&t.shape, &t.strides, target_shape)?;
    let guard = t
        .storage
        .read()
        .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
    let numel = checked_numel(target_shape)?;
    let mut out = vec![0i64; numel];
    for_each_storage_index(target_shape, &b_strides, t.storage_offset, |i, s_idx| {
        out[i] = guard.data.get_as_i64(s_idx);
    });
    Ok(out)
}

fn broadcast_materialize_i32(t: &Arc<TensorInner>, target_shape: &[usize]) -> FtPyResult<Vec<i32>> {
    let b_strides = broadcast_strides_for_target(&t.shape, &t.strides, target_shape)?;
    let guard = t
        .storage
        .read()
        .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
    let numel = checked_numel(target_shape)?;
    let mut out = vec![0i32; numel];
    for_each_storage_index(target_shape, &b_strides, t.storage_offset, |i, s_idx| {
        out[i] = guard.data.get_as_i32(s_idx);
    });
    Ok(out)
}

fn broadcast_materialize_bool(
    t: &Arc<TensorInner>,
    target_shape: &[usize],
) -> FtPyResult<Vec<bool>> {
    let b_strides = broadcast_strides_for_target(&t.shape, &t.strides, target_shape)?;
    let guard = t
        .storage
        .read()
        .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
    let numel = checked_numel(target_shape)?;
    let mut out = vec![false; numel];
    for_each_storage_index(target_shape, &b_strides, t.storage_offset, |i, s_idx| {
        out[i] = guard.data.get_as_bool(s_idx);
    });
    Ok(out)
}

#[allow(clippy::cast_possible_truncation)]
fn binary_compute_raw(
    lhs: &Arc<TensorInner>,
    rhs: &Arc<TensorInner>,
    kind: BinaryKind,
    alpha: f64,
    out_dtype: DType,
) -> FtPyResult<(StorageData, Vec<usize>)> {
    let out_shape = ft_kernel_cpu::compute_broadcast_shape(&lhs.shape, &rhs.shape)?;
    inc_ft_kernel_cpu_calls();

    let data = match out_dtype {
        DType::F64 => {
            let a = broadcast_materialize_f64(lhs, &out_shape)?;
            let mut b = broadcast_materialize_f64(rhs, &out_shape)?;
            if matches!(kind, BinaryKind::Add | BinaryKind::Sub) && alpha != 1.0 {
                for v in &mut b {
                    *v *= alpha;
                }
            }
            let meta = TensorMeta::from_shape(out_shape.clone(), DType::F64, Device::Cpu);
            let res = match kind {
                BinaryKind::Add => ft_kernel_cpu::add_tensor_contiguous_f64(&a, &b, &meta, &meta)?,
                BinaryKind::Sub => ft_kernel_cpu::sub_tensor_contiguous_f64(&a, &b, &meta, &meta)?,
                BinaryKind::Mul => ft_kernel_cpu::mul_tensor_contiguous_f64(&a, &b, &meta, &meta)?,
                BinaryKind::Div => ft_kernel_cpu::div_tensor_contiguous_f64(&a, &b, &meta, &meta)?,
            };
            inc_ft_kernel_cpu_calls();
            StorageData::F64(res)
        }
        DType::F32 | DType::F16 | DType::BF16 => {
            let a = broadcast_materialize_f32(lhs, &out_shape)?;
            let mut b = broadcast_materialize_f32(rhs, &out_shape)?;
            if matches!(kind, BinaryKind::Add | BinaryKind::Sub) && alpha != 1.0 {
                let af = alpha as f32;
                for v in &mut b {
                    *v *= af;
                }
            }
            let meta = TensorMeta::from_shape(out_shape.clone(), DType::F32, Device::Cpu);
            let res = match kind {
                BinaryKind::Add => ft_kernel_cpu::add_tensor_contiguous_f32(&a, &b, &meta, &meta)?,
                BinaryKind::Sub => ft_kernel_cpu::sub_tensor_contiguous_f32(&a, &b, &meta, &meta)?,
                BinaryKind::Mul => ft_kernel_cpu::mul_tensor_contiguous_f32(&a, &b, &meta, &meta)?,
                BinaryKind::Div => ft_kernel_cpu::div_tensor_contiguous_f32(&a, &b, &meta, &meta)?,
            };
            inc_ft_kernel_cpu_calls();
            match out_dtype {
                DType::F32 => StorageData::F32(res),
                DType::F16 => {
                    StorageData::F16(res.into_iter().map(ft_core::Float16::from_f32).collect())
                }
                DType::BF16 => {
                    StorageData::BF16(res.into_iter().map(ft_core::BFloat16::from_f32).collect())
                }
                _ => unreachable!(),
            }
        }
        DType::I64 => {
            let a = broadcast_materialize_i64(lhs, &out_shape)?;
            let b = broadcast_materialize_i64(rhs, &out_shape)?;
            let alpha_i = alpha as i64;
            let res: Vec<i64> = a
                .into_iter()
                .zip(b)
                .map(|(x, y)| match kind {
                    BinaryKind::Add => x.wrapping_add(y.wrapping_mul(alpha_i)),
                    BinaryKind::Sub => x.wrapping_sub(y.wrapping_mul(alpha_i)),
                    BinaryKind::Mul => x.wrapping_mul(y),
                    BinaryKind::Div => x / y,
                })
                .collect();
            StorageData::I64(res)
        }
        DType::I32 => {
            let a = broadcast_materialize_i32(lhs, &out_shape)?;
            let b = broadcast_materialize_i32(rhs, &out_shape)?;
            let alpha_i = alpha as i32;
            let res: Vec<i32> = a
                .into_iter()
                .zip(b)
                .map(|(x, y)| match kind {
                    BinaryKind::Add => x.wrapping_add(y.wrapping_mul(alpha_i)),
                    BinaryKind::Sub => x.wrapping_sub(y.wrapping_mul(alpha_i)),
                    BinaryKind::Mul => x.wrapping_mul(y),
                    BinaryKind::Div => x / y,
                })
                .collect();
            StorageData::I32(res)
        }
        DType::Bool => {
            if matches!(kind, BinaryKind::Sub) {
                return Err(FtPyError::runtime(
                    "Subtraction, the `-` operator, with two bool tensors is not supported.",
                ));
            }
            let a = broadcast_materialize_bool(lhs, &out_shape)?;
            let b = broadcast_materialize_bool(rhs, &out_shape)?;
            let res: Vec<bool> = a
                .into_iter()
                .zip(b)
                .map(|(x, y)| match kind {
                    BinaryKind::Add => x || y,
                    BinaryKind::Mul => x && y,
                    _ => unreachable!(),
                })
                .collect();
            StorageData::Bool(res)
        }
        other => {
            return Err(FtPyError::not_implemented(format!(
                "binary op does not support dtype {other:?}"
            )));
        }
    };

    Ok((data, out_shape))
}

pub fn binary_op(
    lhs: &Arc<TensorInner>,
    rhs: &Arc<TensorInner>,
    kind: BinaryKind,
    alpha: f64,
) -> FtPyResult<Arc<TensorInner>> {
    let out_dtype = match kind {
        BinaryKind::Div => promote_div_dtype(lhs.dtype, rhs.dtype),
        _ => promote_tensor_dtypes(lhs.dtype, rhs.dtype),
    };
    let (data, out_shape) = binary_compute_raw(lhs, rhs, kind, alpha, out_dtype)?;

    let needs_grad = is_grad_enabled()
        && out_dtype.is_floating_point()
        && (lhs.requires_grad() || rhs.requires_grad());

    let grad_fn = if needs_grad {
        let op = match kind {
            BinaryKind::Add => BackwardOp::Add {
                lhs_shape: lhs.shape.clone(),
                rhs_shape: rhs.shape.clone(),
                lhs_dtype: lhs.dtype,
                rhs_dtype: rhs.dtype,
                alpha,
            },
            BinaryKind::Sub => BackwardOp::Sub {
                lhs_shape: lhs.shape.clone(),
                rhs_shape: rhs.shape.clone(),
                lhs_dtype: lhs.dtype,
                rhs_dtype: rhs.dtype,
                alpha,
            },
            BinaryKind::Mul => BackwardOp::Mul {
                lhs_shape: lhs.shape.clone(),
                rhs_shape: rhs.shape.clone(),
                lhs_dtype: lhs.dtype,
                rhs_dtype: rhs.dtype,
            },
            BinaryKind::Div => BackwardOp::Div {
                lhs_shape: lhs.shape.clone(),
                rhs_shape: rhs.shape.clone(),
                lhs_dtype: lhs.dtype,
                rhs_dtype: rhs.dtype,
            },
        };
        let saved = match kind {
            BinaryKind::Add | BinaryKind::Sub => Vec::new(),
            BinaryKind::Mul | BinaryKind::Div => {
                vec![SavedTensor::capture(lhs), SavedTensor::capture(rhs)]
            }
        };
        Some(GradNode::new(
            op,
            vec![Edge::to_tensor(lhs), Edge::to_tensor(rhs)],
            saved,
        ))
    } else {
        None
    };

    TensorInner::new_with_grad_fn(data, out_shape, grad_fn)
}

pub fn add_no_grad(
    lhs: &Arc<TensorInner>,
    rhs: &Arc<TensorInner>,
    alpha: f64,
) -> FtPyResult<Arc<TensorInner>> {
    let out_dtype = promote_tensor_dtypes(lhs.dtype, rhs.dtype);
    let (data, out_shape) = binary_compute_raw(lhs, rhs, BinaryKind::Add, alpha, out_dtype)?;
    TensorInner::new_contiguous(data, out_shape, false)
}

pub fn binary_scalar_op(
    lhs: &Arc<TensorInner>,
    scalar: f64,
    scalar_kind: ScalarKind,
    kind: BinaryKind,
    alpha: f64,
    rhs_is_tensor: bool,
) -> FtPyResult<Arc<TensorInner>> {
    let promoted = match kind {
        BinaryKind::Div => {
            let p = promote_scalar_dtype(lhs.dtype, scalar_kind);
            if p.is_floating_point() {
                p
            } else {
                get_default_dtype()
            }
        }
        _ => promote_scalar_dtype(lhs.dtype, scalar_kind),
    };
    let scalar_tensor = full(Vec::new(), scalar, promoted, false)?;
    if rhs_is_tensor {
        binary_op(&scalar_tensor, lhs, kind, alpha)
    } else {
        binary_op(lhs, &scalar_tensor, kind, alpha)
    }
}

// ── Elementwise Unary Operations (driving ft-kernel-cpu) ────────────────

#[allow(clippy::cast_possible_truncation)]
fn gelu_tanh_f64(x: f64) -> f64 {
    const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
    let inner = SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

#[allow(clippy::cast_possible_truncation)]
fn gelu_tanh_f32(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    let inner = SQRT_2_OVER_PI * (x + 0.044_715_f32 * x * x * x);
    0.5_f32 * x * (1.0_f32 + inner.tanh())
}

#[allow(clippy::cast_possible_truncation)]
pub fn unary_op(input: &Arc<TensorInner>, kind: UnaryKind) -> FtPyResult<Arc<TensorInner>> {
    let out_dtype = match kind {
        UnaryKind::Exp
        | UnaryKind::Log
        | UnaryKind::Sqrt
        | UnaryKind::Tanh
        | UnaryKind::Sigmoid
        | UnaryKind::GeluExact
        | UnaryKind::GeluTanh => {
            if input.dtype.is_floating_point() {
                input.dtype
            } else {
                get_default_dtype()
            }
        }
        UnaryKind::Neg => {
            if input.dtype == DType::Bool {
                return Err(FtPyError::runtime(
                    "Negation, the `-` operator, on a bool tensor is not supported.",
                ));
            }
            input.dtype
        }
        UnaryKind::Abs | UnaryKind::Relu => input.dtype,
    };

    let data = match out_dtype {
        DType::F64 => {
            let vals = input.to_f64_vec()?;
            let meta = TensorMeta::from_shape(input.shape.clone(), DType::F64, Device::Cpu);
            let res = match kind {
                UnaryKind::Neg => ft_kernel_cpu::neg_tensor_contiguous_f64(&vals, &meta)?,
                UnaryKind::Abs => ft_kernel_cpu::abs_tensor_contiguous_f64(&vals, &meta)?,
                UnaryKind::Exp => ft_kernel_cpu::exp_tensor_contiguous_f64(&vals, &meta)?,
                UnaryKind::Log => ft_kernel_cpu::log_tensor_contiguous_f64(&vals, &meta)?,
                UnaryKind::Sqrt => ft_kernel_cpu::sqrt_tensor_contiguous_f64(&vals, &meta)?,
                UnaryKind::Relu => ft_kernel_cpu::relu_tensor_contiguous_f64(&vals, &meta)?,
                UnaryKind::Tanh => ft_kernel_cpu::tanh_tensor_contiguous_f64(&vals, &meta)?,
                UnaryKind::Sigmoid => ft_kernel_cpu::sigmoid_tensor_contiguous_f64(&vals, &meta)?,
                UnaryKind::GeluExact => ft_kernel_cpu::gelu_tensor_contiguous_f64(&vals, &meta)?,
                UnaryKind::GeluTanh => vals.into_iter().map(gelu_tanh_f64).collect(),
            };
            inc_ft_kernel_cpu_calls();
            StorageData::F64(res)
        }
        DType::F32 | DType::F16 | DType::BF16 => {
            let vals = input.to_f32_vec()?;
            let meta = TensorMeta::from_shape(input.shape.clone(), DType::F32, Device::Cpu);
            let res = match kind {
                UnaryKind::Neg => ft_kernel_cpu::neg_tensor_contiguous_f32(&vals, &meta)?,
                UnaryKind::Abs => ft_kernel_cpu::abs_tensor_contiguous_f32(&vals, &meta)?,
                UnaryKind::Exp => ft_kernel_cpu::exp_tensor_contiguous_f32(&vals, &meta)?,
                UnaryKind::Log => ft_kernel_cpu::log_tensor_contiguous_f32(&vals, &meta)?,
                UnaryKind::Sqrt => ft_kernel_cpu::sqrt_tensor_contiguous_f32(&vals, &meta)?,
                UnaryKind::Relu => ft_kernel_cpu::relu_tensor_contiguous_f32(&vals, &meta)?,
                UnaryKind::Tanh => ft_kernel_cpu::tanh_tensor_contiguous_f32(&vals, &meta)?,
                UnaryKind::Sigmoid => ft_kernel_cpu::sigmoid_tensor_contiguous_f32(&vals, &meta)?,
                UnaryKind::GeluExact => ft_kernel_cpu::gelu_tensor_contiguous_f32(&vals, &meta)?,
                UnaryKind::GeluTanh => vals.into_iter().map(gelu_tanh_f32).collect(),
            };
            inc_ft_kernel_cpu_calls();
            match out_dtype {
                DType::F32 => StorageData::F32(res),
                DType::F16 => {
                    StorageData::F16(res.into_iter().map(ft_core::Float16::from_f32).collect())
                }
                DType::BF16 => {
                    StorageData::BF16(res.into_iter().map(ft_core::BFloat16::from_f32).collect())
                }
                _ => unreachable!(),
            }
        }
        DType::I64 => {
            let vals = input.to_i64_vec()?;
            let res: Vec<i64> = vals
                .into_iter()
                .map(|v| match kind {
                    UnaryKind::Neg => v.wrapping_neg(),
                    UnaryKind::Abs => v.abs(),
                    UnaryKind::Relu => v.max(0),
                    _ => unreachable!(),
                })
                .collect();
            StorageData::I64(res)
        }
        DType::I32 => {
            let vals = input.to_i32_vec()?;
            let res: Vec<i32> = vals
                .into_iter()
                .map(|v| match kind {
                    UnaryKind::Neg => v.wrapping_neg(),
                    UnaryKind::Abs => v.abs(),
                    UnaryKind::Relu => v.max(0),
                    _ => unreachable!(),
                })
                .collect();
            StorageData::I32(res)
        }
        DType::Bool => {
            let vals = input.to_bool_vec()?;
            StorageData::Bool(vals)
        }
        other => {
            return Err(FtPyError::not_implemented(format!(
                "unary op does not support dtype {other:?}"
            )));
        }
    };

    let out = TensorInner::new_contiguous(data, input.shape.clone(), false)?;
    if is_grad_enabled() && input.requires_grad() && out_dtype.is_floating_point() {
        let (op, saved) = match kind {
            UnaryKind::Neg => (BackwardOp::Neg, Vec::new()),
            UnaryKind::Abs => (BackwardOp::Abs, vec![SavedTensor::capture(input)]),
            UnaryKind::Exp => (BackwardOp::Exp, vec![SavedTensor::capture(&out)]),
            UnaryKind::Log => (BackwardOp::Log, vec![SavedTensor::capture(input)]),
            UnaryKind::Sqrt => (BackwardOp::Sqrt, vec![SavedTensor::capture(&out)]),
            UnaryKind::Relu => (BackwardOp::Relu, vec![SavedTensor::capture(&out)]),
            UnaryKind::Tanh => (BackwardOp::Tanh, vec![SavedTensor::capture(&out)]),
            UnaryKind::Sigmoid => (BackwardOp::Sigmoid, vec![SavedTensor::capture(&out)]),
            UnaryKind::GeluExact => (
                BackwardOp::Gelu {
                    approximate_tanh: false,
                },
                vec![SavedTensor::capture(input)],
            ),
            UnaryKind::GeluTanh => (
                BackwardOp::Gelu {
                    approximate_tanh: true,
                },
                vec![SavedTensor::capture(input)],
            ),
        };
        let node = GradNode::new(op, vec![Edge::to_tensor(input)], saved);
        out.requires_grad
            .store(true, std::sync::atomic::Ordering::Release);
        out.is_leaf
            .store(false, std::sync::atomic::Ordering::Release);
        if let Ok(mut g) = out.grad_fn.write() {
            *g = Some(node);
        }
    }
    Ok(out)
}

#[allow(clippy::cast_possible_truncation)]
pub fn pow_scalar(
    input: &Arc<TensorInner>,
    exponent: f64,
    exp_kind: ScalarKind,
) -> FtPyResult<Arc<TensorInner>> {
    let out_dtype = promote_scalar_dtype(input.dtype, exp_kind);
    let data = match out_dtype {
        DType::F64 => {
            let vals = input.to_f64_vec()?;
            let meta = TensorMeta::from_shape(input.shape.clone(), DType::F64, Device::Cpu);
            let res = ft_kernel_cpu::pow_tensor_contiguous_f64(&vals, &meta, exponent)?;
            inc_ft_kernel_cpu_calls();
            StorageData::F64(res)
        }
        DType::F32 | DType::F16 | DType::BF16 => {
            let vals = input.to_f32_vec()?;
            let meta = TensorMeta::from_shape(input.shape.clone(), DType::F32, Device::Cpu);
            let res = ft_kernel_cpu::pow_tensor_contiguous_f32(&vals, &meta, exponent as f32)?;
            inc_ft_kernel_cpu_calls();
            match out_dtype {
                DType::F32 => StorageData::F32(res),
                DType::F16 => {
                    StorageData::F16(res.into_iter().map(ft_core::Float16::from_f32).collect())
                }
                DType::BF16 => {
                    StorageData::BF16(res.into_iter().map(ft_core::BFloat16::from_f32).collect())
                }
                _ => unreachable!(),
            }
        }
        DType::I64 => {
            let p = exponent as i64;
            if p < 0 {
                return Err(FtPyError::runtime(
                    "Integers to negative integer powers are not allowed.",
                ));
            }
            let p_u = u32::try_from(p).map_err(|_| FtPyError::runtime("exponent overflow"))?;
            let vals = input.to_i64_vec()?;
            StorageData::I64(vals.into_iter().map(|v| v.wrapping_pow(p_u)).collect())
        }
        DType::I32 => {
            let p = exponent as i64;
            if p < 0 {
                return Err(FtPyError::runtime(
                    "Integers to negative integer powers are not allowed.",
                ));
            }
            let p_u = u32::try_from(p).map_err(|_| FtPyError::runtime("exponent overflow"))?;
            let vals = input.to_i32_vec()?;
            StorageData::I32(vals.into_iter().map(|v| v.wrapping_pow(p_u)).collect())
        }
        other => {
            return Err(FtPyError::runtime(format!(
                "pow does not support dtype {other:?}"
            )));
        }
    };
    let grad_fn = if is_grad_enabled() && input.requires_grad() && out_dtype.is_floating_point() {
        Some(GradNode::new(
            BackwardOp::PowScalar { exponent },
            vec![Edge::to_tensor(input)],
            vec![SavedTensor::capture(input)],
        ))
    } else {
        None
    };
    TensorInner::new_with_grad_fn(data, input.shape.clone(), grad_fn)
}

#[allow(clippy::cast_possible_truncation)]
pub fn pow_tensor(
    base: &Arc<TensorInner>,
    exponent: &Arc<TensorInner>,
) -> FtPyResult<Arc<TensorInner>> {
    let out_dtype = promote_tensor_dtypes(base.dtype, exponent.dtype);
    let out_shape = ft_kernel_cpu::compute_broadcast_shape(&base.shape, &exponent.shape)?;
    inc_ft_kernel_cpu_calls();
    let data = match out_dtype {
        DType::F64 => {
            let a = broadcast_materialize_f64(base, &out_shape)?;
            let b = broadcast_materialize_f64(exponent, &out_shape)?;
            StorageData::F64(a.into_iter().zip(b).map(|(x, y)| x.powf(y)).collect())
        }
        DType::F32 | DType::F16 | DType::BF16 => {
            let a = broadcast_materialize_f32(base, &out_shape)?;
            let b = broadcast_materialize_f32(exponent, &out_shape)?;
            let res: Vec<f32> = a.into_iter().zip(b).map(|(x, y)| x.powf(y)).collect();
            match out_dtype {
                DType::F32 => StorageData::F32(res),
                DType::F16 => {
                    StorageData::F16(res.into_iter().map(ft_core::Float16::from_f32).collect())
                }
                DType::BF16 => {
                    StorageData::BF16(res.into_iter().map(ft_core::BFloat16::from_f32).collect())
                }
                _ => unreachable!(),
            }
        }
        DType::I64 => {
            let a = broadcast_materialize_i64(base, &out_shape)?;
            let b = broadcast_materialize_i64(exponent, &out_shape)?;
            let mut res = Vec::with_capacity(a.len());
            for (x, y) in a.into_iter().zip(b) {
                if y < 0 {
                    return Err(FtPyError::runtime(
                        "Integers to negative integer powers are not allowed.",
                    ));
                }
                let p = u32::try_from(y).map_err(|_| FtPyError::runtime("exponent overflow"))?;
                res.push(x.wrapping_pow(p));
            }
            StorageData::I64(res)
        }
        DType::I32 => {
            let a = broadcast_materialize_i32(base, &out_shape)?;
            let b = broadcast_materialize_i32(exponent, &out_shape)?;
            let mut res = Vec::with_capacity(a.len());
            for (x, y) in a.into_iter().zip(b) {
                if y < 0 {
                    return Err(FtPyError::runtime(
                        "Integers to negative integer powers are not allowed.",
                    ));
                }
                let p = u32::try_from(y).map_err(|_| FtPyError::runtime("exponent overflow"))?;
                res.push(x.wrapping_pow(p));
            }
            StorageData::I32(res)
        }
        other => {
            return Err(FtPyError::runtime(format!(
                "pow does not support dtype {other:?}"
            )));
        }
    };
    let grad_fn = if is_grad_enabled()
        && out_dtype.is_floating_point()
        && (base.requires_grad() || exponent.requires_grad())
    {
        Some(GradNode::new(
            BackwardOp::PowTensor {
                lhs_shape: base.shape.clone(),
                rhs_shape: exponent.shape.clone(),
                lhs_dtype: base.dtype,
                rhs_dtype: exponent.dtype,
            },
            vec![Edge::to_tensor(base), Edge::to_tensor(exponent)],
            vec![SavedTensor::capture(base), SavedTensor::capture(exponent)],
        ))
    } else {
        None
    };
    TensorInner::new_with_grad_fn(data, out_shape, grad_fn)
}

#[allow(clippy::cast_possible_truncation)]
pub fn clamp(
    input: &Arc<TensorInner>,
    min_val: Option<f64>,
    max_val: Option<f64>,
) -> FtPyResult<Arc<TensorInner>> {
    if min_val.is_none() && max_val.is_none() {
        return Err(FtPyError::runtime(
            "torch.clamp: At least one of 'min' or 'max' must not be None",
        ));
    }
    let lo = min_val.unwrap_or(f64::NEG_INFINITY);
    let hi = max_val.unwrap_or(f64::INFINITY);
    let data = match input.dtype {
        DType::F64 => {
            let vals = input.to_f64_vec()?;
            let meta = TensorMeta::from_shape(input.shape.clone(), DType::F64, Device::Cpu);
            let res = ft_kernel_cpu::clamp_tensor_contiguous_f64(&vals, &meta, lo, hi)?;
            inc_ft_kernel_cpu_calls();
            StorageData::F64(res)
        }
        DType::F32 | DType::F16 | DType::BF16 => {
            let vals = input.to_f32_vec()?;
            let meta = TensorMeta::from_shape(input.shape.clone(), DType::F32, Device::Cpu);
            let lo32 = min_val.map_or(f32::NEG_INFINITY, |v| v as f32);
            let hi32 = max_val.map_or(f32::INFINITY, |v| v as f32);
            let res = ft_kernel_cpu::clamp_tensor_contiguous_f32(&vals, &meta, lo32, hi32)?;
            inc_ft_kernel_cpu_calls();
            match input.dtype {
                DType::F32 => StorageData::F32(res),
                DType::F16 => {
                    StorageData::F16(res.into_iter().map(ft_core::Float16::from_f32).collect())
                }
                DType::BF16 => {
                    StorageData::BF16(res.into_iter().map(ft_core::BFloat16::from_f32).collect())
                }
                _ => unreachable!(),
            }
        }
        DType::I64 => {
            let vals = input.to_i64_vec()?;
            let res: Vec<i64> = vals
                .into_iter()
                .map(|v| {
                    let mut x = v;
                    if let Some(m) = min_val {
                        x = x.max(m as i64);
                    }
                    if let Some(m) = max_val {
                        x = x.min(m as i64);
                    }
                    x
                })
                .collect();
            StorageData::I64(res)
        }
        DType::I32 => {
            let vals = input.to_i32_vec()?;
            let res: Vec<i32> = vals
                .into_iter()
                .map(|v| {
                    let mut x = v;
                    if let Some(m) = min_val {
                        x = x.max(m as i32);
                    }
                    if let Some(m) = max_val {
                        x = x.min(m as i32);
                    }
                    x
                })
                .collect();
            StorageData::I32(res)
        }
        other => {
            return Err(FtPyError::runtime(format!(
                "clamp does not support dtype {other:?}"
            )));
        }
    };
    let grad_fn = if is_grad_enabled() && input.requires_grad() && input.dtype.is_floating_point() {
        Some(GradNode::new(
            BackwardOp::Clamp { min_val, max_val },
            vec![Edge::to_tensor(input)],
            vec![SavedTensor::capture(input)],
        ))
    } else {
        None
    };
    TensorInner::new_with_grad_fn(data, input.shape.clone(), grad_fn)
}

// ── In-Place Operations ─────────────────────────────────────────────────

pub fn binary_inplace(
    target: &Arc<TensorInner>,
    other: &Arc<TensorInner>,
    kind: BinaryKind,
    alpha: f64,
) -> FtPyResult<()> {
    validate_inplace_target(target, true)?;
    let out_shape = ft_kernel_cpu::compute_broadcast_shape(&target.shape, &other.shape)?;
    inc_ft_kernel_cpu_calls();
    if out_shape != target.shape {
        return Err(FtPyError::runtime(format!(
            "output with shape {:?} doesn't match the broadcast shape {out_shape:?}",
            target.shape
        )));
    }
    if target.storage_id() == other.storage_id()
        && has_partial_overlap(
            &target.shape,
            &target.strides,
            target.storage_offset,
            &other.shape,
            &other.strides,
            other.storage_offset,
        )
    {
        return Err(FtPyError::runtime(
            "unsupported operation: some elements of the input tensor and the written-to tensor refer to a single memory location. Please clone() the tensor before performing the operation.",
        ));
    }
    let result_dtype = match kind {
        BinaryKind::Div => promote_div_dtype(target.dtype, other.dtype),
        _ => promote_tensor_dtypes(target.dtype, other.dtype),
    };
    ensure_inplace_dtype_castable(target.dtype, result_dtype)?;

    // Snapshot pre-mutation state if non-leaf autograd needs it
    let record_grad = is_grad_enabled() && target.requires_grad();
    let old_edge = if record_grad {
        Some(Edge::to_tensor(target))
    } else {
        None
    };
    let old_target_snapshot = if record_grad && matches!(kind, BinaryKind::Mul | BinaryKind::Div) {
        let data = {
            let guard = target
                .storage
                .read()
                .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
            gather_to_storage(
                &guard.data,
                &target.shape,
                &target.strides,
                target.storage_offset,
                target.dtype,
            )?
        };
        Some(TensorInner::new_contiguous(
            data,
            target.shape.clone(),
            false,
        )?)
    } else {
        None
    };
    let other_saved = if record_grad && matches!(kind, BinaryKind::Mul | BinaryKind::Div) {
        Some(SavedTensor::capture(other))
    } else {
        None
    };

    // Compute new logical values BEFORE taking write lock (handles self-aliasing like x.add_(x.t())!)
    let (computed, _) = binary_compute_raw(target, other, kind, alpha, result_dtype)?;
    let write_data = if computed.dtype() != target.dtype {
        computed
            .cast_to(target.dtype)
            .ok_or_else(|| FtPyError::runtime("failed to cast in-place result to target dtype"))?
    } else {
        computed
    };

    {
        let mut guard = target
            .storage
            .write()
            .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
        scatter_write_storage(
            &mut guard,
            &target.shape,
            &target.strides,
            target.storage_offset,
            &write_data,
        )?;
    }

    if let Some(prev_edge) = old_edge {
        let op = match kind {
            BinaryKind::Add => BackwardOp::Add {
                lhs_shape: target.shape.clone(),
                rhs_shape: other.shape.clone(),
                lhs_dtype: target.dtype,
                rhs_dtype: other.dtype,
                alpha,
            },
            BinaryKind::Sub => BackwardOp::Sub {
                lhs_shape: target.shape.clone(),
                rhs_shape: other.shape.clone(),
                lhs_dtype: target.dtype,
                rhs_dtype: other.dtype,
                alpha,
            },
            BinaryKind::Mul => BackwardOp::Mul {
                lhs_shape: target.shape.clone(),
                rhs_shape: other.shape.clone(),
                lhs_dtype: target.dtype,
                rhs_dtype: other.dtype,
            },
            BinaryKind::Div => BackwardOp::Div {
                lhs_shape: target.shape.clone(),
                rhs_shape: other.shape.clone(),
                lhs_dtype: target.dtype,
                rhs_dtype: other.dtype,
            },
        };
        let mut saved = Vec::new();
        if let Some(snap) = old_target_snapshot {
            saved.push(SavedTensor::capture(&snap));
        }
        if let Some(o_saved) = other_saved {
            saved.push(o_saved);
        }
        let node = GradNode::new(op, vec![prev_edge, Edge::to_tensor(other)], saved);
        if let Ok(mut gf) = target.grad_fn.write() {
            *gf = Some(node);
        }
    }
    Ok(())
}

pub fn binary_scalar_inplace(
    target: &Arc<TensorInner>,
    scalar: f64,
    scalar_kind: ScalarKind,
    kind: BinaryKind,
    alpha: f64,
) -> FtPyResult<()> {
    let result_dtype = match kind {
        BinaryKind::Div => {
            let p = promote_scalar_dtype(target.dtype, scalar_kind);
            if p.is_floating_point() {
                p
            } else {
                get_default_dtype()
            }
        }
        _ => promote_scalar_dtype(target.dtype, scalar_kind),
    };
    ensure_inplace_dtype_castable(target.dtype, result_dtype)?;
    let scalar_tensor = full(Vec::new(), scalar, result_dtype, false)?;
    binary_inplace(target, &scalar_tensor, kind, alpha)
}

pub fn fill_inplace(target: &Arc<TensorInner>, value: f64) -> FtPyResult<()> {
    validate_inplace_target(target, true)?;
    let record_grad = is_grad_enabled() && target.requires_grad();
    let old_edge = if record_grad {
        Some(Edge::to_tensor(target))
    } else {
        None
    };

    {
        let mut guard = target
            .storage
            .write()
            .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
        fill_storage_scalar(
            &mut guard,
            &target.shape,
            &target.strides,
            target.storage_offset,
            value,
        )?;
    }

    if let Some(prev_edge) = old_edge {
        let node = GradNode::new(BackwardOp::Zero, vec![prev_edge], Vec::new());
        if let Ok(mut gf) = target.grad_fn.write() {
            *gf = Some(node);
        }
    }
    Ok(())
}

pub fn copy_inplace(target: &Arc<TensorInner>, src: &Arc<TensorInner>) -> FtPyResult<()> {
    validate_inplace_target(target, true)?;
    let b_shape = ft_kernel_cpu::compute_broadcast_shape(&target.shape, &src.shape)?;
    inc_ft_kernel_cpu_calls();
    if b_shape != target.shape {
        return Err(FtPyError::runtime(format!(
            "The size of tensor a ({:?}) must match the size of tensor b ({:?}) in copy_",
            target.shape, src.shape
        )));
    }
    if target.storage_id() == src.storage_id()
        && has_partial_overlap(
            &target.shape,
            &target.strides,
            target.storage_offset,
            &src.shape,
            &src.strides,
            src.storage_offset,
        )
    {
        return Err(FtPyError::runtime(
            "unsupported operation: some elements of the input tensor and the written-to tensor refer to a single memory location. Please clone() the tensor before performing the operation.",
        ));
    }
    let record_grad = is_grad_enabled() && (target.requires_grad() || src.requires_grad());
    let old_edge = if record_grad {
        Some(Edge::to_tensor(target))
    } else {
        None
    };

    // Materialize broadcast src in target's dtype before write lock (handles self-aliasing)
    let src_data = {
        let b_strides = broadcast_strides_for_target(&src.shape, &src.strides, &target.shape)?;
        let guard = src
            .storage
            .read()
            .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
        gather_to_storage(
            &guard.data,
            &target.shape,
            &b_strides,
            src.storage_offset,
            target.dtype,
        )?
    };

    {
        let mut guard = target
            .storage
            .write()
            .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
        scatter_write_storage(
            &mut guard,
            &target.shape,
            &target.strides,
            target.storage_offset,
            &src_data,
        )?;
    }

    if let Some(prev_edge) = old_edge
        && target.dtype.is_floating_point()
    {
        let node = GradNode::new(
            BackwardOp::CopyFrom {
                src_shape: src.shape.clone(),
                src_dtype: src.dtype,
            },
            vec![prev_edge, Edge::to_tensor(src)],
            Vec::new(),
        );
        target
            .requires_grad
            .store(true, std::sync::atomic::Ordering::Release);
        target
            .is_leaf
            .store(false, std::sync::atomic::Ordering::Release);
        if let Ok(mut gf) = target.grad_fn.write() {
            *gf = Some(node);
        }
    }
    Ok(())
}

pub fn relu_inplace(target: &Arc<TensorInner>) -> FtPyResult<()> {
    validate_inplace_target(target, true)?;
    let record_grad = is_grad_enabled() && target.requires_grad();
    let old_edge = if record_grad {
        Some(Edge::to_tensor(target))
    } else {
        None
    };

    let relu_data = match target.dtype {
        DType::F64 => {
            let vals = target.to_f64_vec()?;
            let meta = TensorMeta::from_shape(target.shape.clone(), DType::F64, Device::Cpu);
            let res = ft_kernel_cpu::relu_tensor_contiguous_f64(&vals, &meta)?;
            inc_ft_kernel_cpu_calls();
            StorageData::F64(res)
        }
        DType::F32 | DType::F16 | DType::BF16 => {
            let vals = target.to_f32_vec()?;
            let meta = TensorMeta::from_shape(target.shape.clone(), DType::F32, Device::Cpu);
            let res = ft_kernel_cpu::relu_tensor_contiguous_f32(&vals, &meta)?;
            inc_ft_kernel_cpu_calls();
            match target.dtype {
                DType::F32 => StorageData::F32(res),
                DType::F16 => {
                    StorageData::F16(res.into_iter().map(ft_core::Float16::from_f32).collect())
                }
                DType::BF16 => {
                    StorageData::BF16(res.into_iter().map(ft_core::BFloat16::from_f32).collect())
                }
                _ => unreachable!(),
            }
        }
        DType::I64 => {
            StorageData::I64(target.to_i64_vec()?.into_iter().map(|v| v.max(0)).collect())
        }
        DType::I32 => {
            StorageData::I32(target.to_i32_vec()?.into_iter().map(|v| v.max(0)).collect())
        }
        DType::Bool => StorageData::Bool(target.to_bool_vec()?),
        other => {
            return Err(FtPyError::runtime(format!(
                "relu_ does not support dtype {other:?}"
            )));
        }
    };

    {
        let mut guard = target
            .storage
            .write()
            .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
        scatter_write_storage(
            &mut guard,
            &target.shape,
            &target.strides,
            target.storage_offset,
            &relu_data,
        )?;
    }

    // PyTorch saves post-mutation output for ReluBackward0 so `y = x*2; y.relu_(); y.sum().backward()` succeeds.
    if let Some(prev_edge) = old_edge {
        let node = GradNode::new(
            BackwardOp::Relu,
            vec![prev_edge],
            vec![SavedTensor::capture(target)],
        );
        if let Ok(mut gf) = target.grad_fn.write() {
            *gf = Some(node);
        }
    }
    Ok(())
}

/// Direct storage write used by optimizers (`no_grad` semantics, bumps storage version).
pub fn optimizer_write_param_f64(target: &Arc<TensorInner>, values: &[f64]) -> FtPyResult<()> {
    validate_inplace_target(target, false)?;
    #[allow(clippy::cast_possible_truncation)]
    let data = match target.dtype {
        DType::F64 => StorageData::F64(values.to_vec()),
        DType::F32 => StorageData::F32(values.iter().map(|&v| v as f32).collect()),
        DType::F16 => StorageData::F16(
            values
                .iter()
                .map(|&v| ft_core::Float16::from_f32(v as f32))
                .collect(),
        ),
        DType::BF16 => StorageData::BF16(
            values
                .iter()
                .map(|&v| ft_core::BFloat16::from_f32(v as f32))
                .collect(),
        ),
        other => {
            return Err(FtPyError::runtime(format!(
                "optimizer parameter must be floating-point, got {other:?}"
            )));
        }
    };
    let mut guard = target
        .storage
        .write()
        .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
    scatter_write_storage(
        &mut guard,
        &target.shape,
        &target.strides,
        target.storage_offset,
        &data,
    )
}

// ── Linear Algebra (matmul, mm, addmm, linear) ──────────────────────────

fn ensure_same_float_dtype(a: DType, b: DType, op_name: &str) -> FtPyResult<DType> {
    if a != b {
        return Err(FtPyError::runtime(format!(
            "{op_name}: expected mat1 and mat2 to have the same dtype, but got: {a:?} != {b:?}"
        )));
    }
    if !a.is_floating_point() {
        return Err(FtPyError::runtime(format!(
            "{op_name} is only implemented for floating-point tensors in the declared subset, got {a:?}"
        )));
    }
    Ok(a)
}

fn matmul_2d_f64(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> FtPyResult<Vec<f64>> {
    let a_meta = TensorMeta::from_shape(vec![m, k], DType::F64, Device::Cpu);
    let b_meta = TensorMeta::from_shape(vec![k, n], DType::F64, Device::Cpu);
    let res = ft_kernel_cpu::matmul_tensor_contiguous_f64(a, b, &a_meta, &b_meta)?;
    inc_ft_kernel_cpu_calls();
    Ok(res)
}

fn matmul_2d_f32(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> FtPyResult<Vec<f32>> {
    let a_meta = TensorMeta::from_shape(vec![m, k], DType::F32, Device::Cpu);
    let b_meta = TensorMeta::from_shape(vec![k, n], DType::F32, Device::Cpu);
    let res = ft_kernel_cpu::matmul_tensor_contiguous_f32(a, b, &a_meta, &b_meta)?;
    inc_ft_kernel_cpu_calls();
    Ok(res)
}

fn matmul_raw_no_grad(
    lhs: &Arc<TensorInner>,
    rhs: &Arc<TensorInner>,
    dtype: DType,
) -> FtPyResult<Arc<TensorInner>> {
    let a_ndim = lhs.shape.len();
    let b_ndim = rhs.shape.len();
    if a_ndim == 0 || b_ndim == 0 {
        return Err(FtPyError::runtime(
            "both arguments to matmul need to be at least 1D, but they are 0D",
        ));
    }

    // 1D @ 1D -> 0D scalar dot product
    if a_ndim == 1 && b_ndim == 1 {
        if lhs.shape[0] != rhs.shape[0] {
            return Err(FtPyError::runtime(format!(
                "inconsistent tensor size, expected tensor [{}] and src [{}] to have the same number of elements",
                lhs.shape[0], rhs.shape[0]
            )));
        }
        let n = lhs.shape[0];
        let data = match dtype {
            DType::F64 => {
                let av = lhs.to_f64_vec()?;
                let bv = rhs.to_f64_vec()?;
                let meta = TensorMeta::from_shape(vec![n], DType::F64, Device::Cpu);
                let dot = ft_kernel_cpu::dot_tensor_contiguous_f64(&av, &bv, &meta, &meta)?;
                inc_ft_kernel_cpu_calls();
                StorageData::F64(vec![dot])
            }
            DType::F32 | DType::F16 | DType::BF16 => {
                let av = lhs.to_f32_vec()?;
                let bv = rhs.to_f32_vec()?;
                let meta = TensorMeta::from_shape(vec![n], DType::F32, Device::Cpu);
                let dot = ft_kernel_cpu::dot_tensor_contiguous_f32(&av, &bv, &meta, &meta)?;
                inc_ft_kernel_cpu_calls();
                match dtype {
                    DType::F32 => StorageData::F32(vec![dot]),
                    DType::F16 => StorageData::F16(vec![ft_core::Float16::from_f32(dot)]),
                    DType::BF16 => StorageData::BF16(vec![ft_core::BFloat16::from_f32(dot)]),
                    _ => unreachable!(),
                }
            }
            _ => unreachable!(),
        };
        return TensorInner::new_contiguous(data, Vec::new(), false);
    }

    // Normalize 1D operands by prepending / appending singleton dim
    let (a_expanded, squeeze_m) = if a_ndim == 1 {
        (vec![1, lhs.shape[0]], true)
    } else {
        (lhs.shape.clone(), false)
    };
    let (b_expanded, squeeze_n) = if b_ndim == 1 {
        (vec![rhs.shape[0], 1], true)
    } else {
        (rhs.shape.clone(), false)
    };

    let m = a_expanded[a_expanded.len() - 2];
    let k_a = a_expanded[a_expanded.len() - 1];
    let k_b = b_expanded[b_expanded.len() - 2];
    let n = b_expanded[b_expanded.len() - 1];
    if k_a != k_b {
        return Err(FtPyError::runtime(format!(
            "mat1 and mat2 shapes cannot be multiplied ({:?} and {:?})",
            lhs.shape, rhs.shape
        )));
    }

    let a_batch = &a_expanded[..a_expanded.len() - 2];
    let b_batch = &b_expanded[..b_expanded.len() - 2];
    let batch_shape = ft_kernel_cpu::compute_broadcast_shape(a_batch, b_batch)?;
    inc_ft_kernel_cpu_calls();
    let batch_numel = checked_numel(&batch_shape)?;

    let mut out_shape = batch_shape.clone();
    if !squeeze_m {
        out_shape.push(m);
    }
    if !squeeze_n {
        out_shape.push(n);
    }

    if batch_numel == 0 || m == 0 || n == 0 {
        return zeros(out_shape, dtype, false);
    }

    // Fast path: 2D @ 2D (no batch dimensions)
    if batch_shape.is_empty() {
        let data = match dtype {
            DType::F64 => {
                let av = lhs.to_f64_vec()?;
                let bv = rhs.to_f64_vec()?;
                StorageData::F64(matmul_2d_f64(&av, &bv, m, k_a, n)?)
            }
            DType::F32 | DType::F16 | DType::BF16 => {
                let av = lhs.to_f32_vec()?;
                let bv = rhs.to_f32_vec()?;
                let res = matmul_2d_f32(&av, &bv, m, k_a, n)?;
                match dtype {
                    DType::F32 => StorageData::F32(res),
                    DType::F16 => {
                        StorageData::F16(res.into_iter().map(ft_core::Float16::from_f32).collect())
                    }
                    DType::BF16 => StorageData::BF16(
                        res.into_iter().map(ft_core::BFloat16::from_f32).collect(),
                    ),
                    _ => unreachable!(),
                }
            }
            _ => unreachable!(),
        };
        return TensorInner::new_contiguous(data, out_shape, false);
    }

    // Batched ND matmul: broadcast batch dims and invoke 2D ft_kernel_cpu GEMM per batch slice
    let mut a_bcast_shape = batch_shape.clone();
    a_bcast_shape.push(m);
    a_bcast_shape.push(k_a);
    let mut b_bcast_shape = batch_shape;
    b_bcast_shape.push(k_b);
    b_bcast_shape.push(n);

    // Reshape 1D operands conceptually to a_expanded / b_expanded for broadcasting
    let a_strides_exp = if a_ndim == 1 {
        vec![0, lhs.strides[0]]
    } else {
        lhs.strides.clone()
    };
    let b_strides_exp = if b_ndim == 1 {
        vec![rhs.strides[0], 0]
    } else {
        rhs.strides.clone()
    };
    let a_b_strides = broadcast_strides_for_target(&a_expanded, &a_strides_exp, &a_bcast_shape)?;
    let b_b_strides = broadcast_strides_for_target(&b_expanded, &b_strides_exp, &b_bcast_shape)?;

    let a_slice_len = m * k_a;
    let b_slice_len = k_b * n;
    let out_slice_len = m * n;

    let data = match dtype {
        DType::F64 => {
            let a_all = {
                let g = lhs
                    .storage
                    .read()
                    .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
                let mut v = vec![0.0f64; batch_numel * a_slice_len];
                for_each_storage_index(&a_bcast_shape, &a_b_strides, lhs.storage_offset, |i, s| {
                    v[i] = g.data.get_as_f64(s);
                });
                v
            };
            let b_all = {
                let g = rhs
                    .storage
                    .read()
                    .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
                let mut v = vec![0.0f64; batch_numel * b_slice_len];
                for_each_storage_index(&b_bcast_shape, &b_b_strides, rhs.storage_offset, |i, s| {
                    v[i] = g.data.get_as_f64(s);
                });
                v
            };
            let mut out = vec![0.0f64; batch_numel * out_slice_len];
            for b in 0..batch_numel {
                let res = matmul_2d_f64(
                    &a_all[b * a_slice_len..(b + 1) * a_slice_len],
                    &b_all[b * b_slice_len..(b + 1) * b_slice_len],
                    m,
                    k_a,
                    n,
                )?;
                out[b * out_slice_len..(b + 1) * out_slice_len].copy_from_slice(&res);
            }
            StorageData::F64(out)
        }
        DType::F32 | DType::F16 | DType::BF16 => {
            let a_all = {
                let g = lhs
                    .storage
                    .read()
                    .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
                let mut v = vec![0.0f32; batch_numel * a_slice_len];
                for_each_storage_index(&a_bcast_shape, &a_b_strides, lhs.storage_offset, |i, s| {
                    v[i] = g.data.get_as_f32(s);
                });
                v
            };
            let b_all = {
                let g = rhs
                    .storage
                    .read()
                    .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
                let mut v = vec![0.0f32; batch_numel * b_slice_len];
                for_each_storage_index(&b_bcast_shape, &b_b_strides, rhs.storage_offset, |i, s| {
                    v[i] = g.data.get_as_f32(s);
                });
                v
            };
            let mut out = vec![0.0f32; batch_numel * out_slice_len];
            for b in 0..batch_numel {
                let res = matmul_2d_f32(
                    &a_all[b * a_slice_len..(b + 1) * a_slice_len],
                    &b_all[b * b_slice_len..(b + 1) * b_slice_len],
                    m,
                    k_a,
                    n,
                )?;
                out[b * out_slice_len..(b + 1) * out_slice_len].copy_from_slice(&res);
            }
            match dtype {
                DType::F32 => StorageData::F32(out),
                DType::F16 => {
                    StorageData::F16(out.into_iter().map(ft_core::Float16::from_f32).collect())
                }
                DType::BF16 => {
                    StorageData::BF16(out.into_iter().map(ft_core::BFloat16::from_f32).collect())
                }
                _ => unreachable!(),
            }
        }
        _ => unreachable!(),
    };

    TensorInner::new_contiguous(data, out_shape, false)
}

pub fn matmul(lhs: &Arc<TensorInner>, rhs: &Arc<TensorInner>) -> FtPyResult<Arc<TensorInner>> {
    let dtype = ensure_same_float_dtype(lhs.dtype, rhs.dtype, "matmul")?;
    let out = matmul_raw_no_grad(lhs, rhs, dtype)?;
    if is_grad_enabled() && (lhs.requires_grad() || rhs.requires_grad()) {
        let node = GradNode::new(
            BackwardOp::MatMul {
                lhs_shape: lhs.shape.clone(),
                rhs_shape: rhs.shape.clone(),
                lhs_dtype: lhs.dtype,
                rhs_dtype: rhs.dtype,
            },
            vec![Edge::to_tensor(lhs), Edge::to_tensor(rhs)],
            vec![SavedTensor::capture(lhs), SavedTensor::capture(rhs)],
        );
        out.requires_grad
            .store(true, std::sync::atomic::Ordering::Release);
        out.is_leaf
            .store(false, std::sync::atomic::Ordering::Release);
        if let Ok(mut gf) = out.grad_fn.write() {
            *gf = Some(node);
        }
    }
    Ok(out)
}

pub fn mm(lhs: &Arc<TensorInner>, rhs: &Arc<TensorInner>) -> FtPyResult<Arc<TensorInner>> {
    if lhs.shape.len() != 2 {
        return Err(FtPyError::runtime(format!(
            "self must be a matrix, got {}D",
            lhs.shape.len()
        )));
    }
    if rhs.shape.len() != 2 {
        return Err(FtPyError::runtime(format!(
            "mat2 must be a matrix, got {}D",
            rhs.shape.len()
        )));
    }
    matmul(lhs, rhs)
}

pub fn addmm(
    input: &Arc<TensorInner>,
    mat1: &Arc<TensorInner>,
    mat2: &Arc<TensorInner>,
    beta: f64,
    alpha: f64,
) -> FtPyResult<Arc<TensorInner>> {
    if mat1.shape.len() != 2 || mat2.shape.len() != 2 {
        return Err(FtPyError::runtime(
            "addmm expects 2D matrices mat1 and mat2",
        ));
    }
    let dtype = ensure_same_float_dtype(mat1.dtype, mat2.dtype, "addmm")?;
    if input.dtype != dtype {
        return Err(FtPyError::runtime(format!(
            "addmm: expected self and mat1 to have the same dtype, but got {:?} != {:?}",
            input.dtype, dtype
        )));
    }
    let prod = matmul_raw_no_grad(mat1, mat2, dtype)?;
    let b_shape = ft_kernel_cpu::compute_broadcast_shape(&input.shape, &prod.shape)?;
    inc_ft_kernel_cpu_calls();
    if b_shape != prod.shape {
        return Err(FtPyError::runtime(format!(
            "addmm: input shape {:?} is not broadcastable to matmul output shape {:?}",
            input.shape, prod.shape
        )));
    }

    let scaled_input = if beta == 1.0 {
        Arc::clone(input)
    } else if beta == 0.0 {
        zeros(prod.shape.clone(), dtype, false)?
    } else {
        let beta_t = full(Vec::new(), beta, dtype, false)?;
        let (d, s) = binary_compute_raw(input, &beta_t, BinaryKind::Mul, 1.0, dtype)?;
        TensorInner::new_contiguous(d, s, false)?
    };
    let (data, out_shape) =
        binary_compute_raw(&scaled_input, &prod, BinaryKind::Add, alpha, dtype)?;

    let grad_fn = if is_grad_enabled()
        && (input.requires_grad() || mat1.requires_grad() || mat2.requires_grad())
    {
        Some(GradNode::new(
            BackwardOp::Addmm {
                input_shape: input.shape.clone(),
                mat1_shape: mat1.shape.clone(),
                mat2_shape: mat2.shape.clone(),
                input_dtype: input.dtype,
                mat1_dtype: mat1.dtype,
                mat2_dtype: mat2.dtype,
                beta,
                alpha,
            },
            vec![
                Edge::to_tensor(input),
                Edge::to_tensor(mat1),
                Edge::to_tensor(mat2),
            ],
            vec![SavedTensor::capture(mat1), SavedTensor::capture(mat2)],
        ))
    } else {
        None
    };

    TensorInner::new_with_grad_fn(data, out_shape, grad_fn)
}

pub fn linear(
    input: &Arc<TensorInner>,
    weight: &Arc<TensorInner>,
    bias: Option<&Arc<TensorInner>>,
) -> FtPyResult<Arc<TensorInner>> {
    let dtype = ensure_same_float_dtype(input.dtype, weight.dtype, "linear")?;
    if weight.shape.len() != 2 {
        return Err(FtPyError::runtime(format!(
            "linear expects 2D weight [out_features, in_features], got {:?}",
            weight.shape
        )));
    }
    if input.shape.is_empty() {
        return Err(FtPyError::runtime("linear expects input with at least 1D"));
    }
    let out_features = weight.shape[0];
    let in_features = weight.shape[1];
    if *input.shape.last().unwrap_or(&0) != in_features {
        return Err(FtPyError::runtime(format!(
            "mat1 and mat2 shapes cannot be multiplied ({:?} and [{}, {}])",
            input.shape, in_features, out_features
        )));
    }
    if let Some(b) = bias {
        if b.dtype != dtype {
            return Err(FtPyError::runtime(format!(
                "linear bias dtype {:?} does not match input dtype {dtype:?}",
                b.dtype
            )));
        }
        if b.shape != [out_features] {
            return Err(FtPyError::runtime(format!(
                "linear bias shape {:?} does not match out_features {out_features}",
                b.shape
            )));
        }
    }

    let mut out_shape = input.shape.clone();
    if let Some(last) = out_shape.last_mut() {
        *last = out_features;
    }
    let batch = checked_numel(&input.shape[..input.shape.len() - 1])?;

    let data = match dtype {
        DType::F64 => {
            let x = input.to_f64_vec()?;
            let w = weight.to_f64_vec()?;
            let b_vec = match bias {
                Some(b) => Some(b.to_f64_vec()?),
                None => None,
            };
            let res = ft_kernel_cpu::linear_tensor_f64(
                &x,
                &w,
                b_vec.as_deref(),
                batch,
                in_features,
                out_features,
            );
            inc_ft_kernel_cpu_calls();
            StorageData::F64(res)
        }
        DType::F32 | DType::F16 | DType::BF16 => {
            let x = input.to_f32_vec()?;
            let w = weight.to_f32_vec()?;
            let b_vec = match bias {
                Some(b) => Some(b.to_f32_vec()?),
                None => None,
            };
            let res = ft_kernel_cpu::linear_tensor_f32(
                &x,
                &w,
                b_vec.as_deref(),
                batch,
                in_features,
                out_features,
            );
            inc_ft_kernel_cpu_calls();
            match dtype {
                DType::F32 => StorageData::F32(res),
                DType::F16 => {
                    StorageData::F16(res.into_iter().map(ft_core::Float16::from_f32).collect())
                }
                DType::BF16 => {
                    StorageData::BF16(res.into_iter().map(ft_core::BFloat16::from_f32).collect())
                }
                _ => unreachable!(),
            }
        }
        _ => unreachable!(),
    };

    let needs_grad = is_grad_enabled()
        && (input.requires_grad()
            || weight.requires_grad()
            || bias.is_some_and(|b| b.requires_grad()));
    let grad_fn = if needs_grad {
        let mut edges = vec![Edge::to_tensor(input), Edge::to_tensor(weight)];
        if let Some(b) = bias {
            edges.push(Edge::to_tensor(b));
        }
        Some(GradNode::new(
            BackwardOp::Linear {
                input_shape: input.shape.clone(),
                weight_shape: weight.shape.clone(),
                bias_shape: bias.map(|b| b.shape.clone()),
                input_dtype: input.dtype,
            },
            edges,
            vec![SavedTensor::capture(input), SavedTensor::capture(weight)],
        ))
    } else {
        None
    };

    TensorInner::new_with_grad_fn(data, out_shape, grad_fn)
}

// ── Reductions (sum, mean) ──────────────────────────────────────────────

fn resolve_reduction_dims(dims: &[isize], ndim: usize) -> FtPyResult<Vec<usize>> {
    let mut resolved = Vec::with_capacity(dims.len());
    for &d in dims {
        let u = if ndim == 0 && (d == 0 || d == -1) {
            0
        } else {
            normalize_dim(d, ndim)?
        };
        if resolved.contains(&u) {
            return Err(FtPyError::runtime(format!(
                "dim {u} appears multiple times in the list of dims"
            )));
        }
        resolved.push(u);
    }
    resolved.sort_unstable();
    Ok(resolved)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub fn sum(
    input: &Arc<TensorInner>,
    dims: Option<&[isize]>,
    keepdim: bool,
    dtype_override: Option<DType>,
) -> FtPyResult<Arc<TensorInner>> {
    let out_dtype = dtype_override.unwrap_or(if input.dtype.is_floating_point() {
        input.dtype
    } else {
        DType::I64
    });

    if let Some(raw_dims) = dims {
        if input.shape.is_empty() {
            let _ = resolve_reduction_dims(raw_dims, 0)?;
            let out_t = cast_no_grad(input, out_dtype)?;
            let grad_fn =
                if is_grad_enabled() && input.requires_grad() && out_dtype.is_floating_point() {
                    Some(GradNode::new(
                        BackwardOp::Identity,
                        vec![Edge::to_tensor(input)],
                        Vec::new(),
                    ))
                } else {
                    None
                };
            if let Some(node) = grad_fn {
                out_t
                    .requires_grad
                    .store(true, std::sync::atomic::Ordering::Release);
                out_t
                    .is_leaf
                    .store(false, std::sync::atomic::Ordering::Release);
                if let Ok(mut gf) = out_t.grad_fn.write() {
                    *gf = Some(node);
                }
            }
            return Ok(out_t);
        }
        let sorted_dims = resolve_reduction_dims(raw_dims, input.shape.len())?;

        // Sequentially reduce from highest dim to lowest so indices stay valid
        let mut cur_shape = input.shape.clone();
        let data = match out_dtype {
            DType::F64 => {
                let mut cur = input.to_f64_vec()?;
                for &d in sorted_dims.iter().rev() {
                    let meta = TensorMeta::from_shape(cur_shape.clone(), DType::F64, Device::Cpu);
                    cur = ft_kernel_cpu::sum_dim_tensor_contiguous_f64(&cur, &meta, d)?;
                    inc_ft_kernel_cpu_calls();
                    cur_shape.remove(d);
                }
                StorageData::F64(cur)
            }
            DType::F32 | DType::F16 | DType::BF16 => {
                let mut cur = input.to_f32_vec()?;
                for &d in sorted_dims.iter().rev() {
                    let meta = TensorMeta::from_shape(cur_shape.clone(), DType::F32, Device::Cpu);
                    cur = ft_kernel_cpu::sum_dim_tensor_contiguous_f32(&cur, &meta, d)?;
                    inc_ft_kernel_cpu_calls();
                    cur_shape.remove(d);
                }
                match out_dtype {
                    DType::F32 => StorageData::F32(cur),
                    DType::F16 => {
                        StorageData::F16(cur.into_iter().map(ft_core::Float16::from_f32).collect())
                    }
                    DType::BF16 => StorageData::BF16(
                        cur.into_iter().map(ft_core::BFloat16::from_f32).collect(),
                    ),
                    _ => unreachable!(),
                }
            }
            DType::I64 | DType::I32 => {
                let mut cur = input.to_f64_vec()?;
                for &d in sorted_dims.iter().rev() {
                    let meta = TensorMeta::from_shape(cur_shape.clone(), DType::F64, Device::Cpu);
                    cur = ft_kernel_cpu::sum_dim_tensor_contiguous_f64(&cur, &meta, d)?;
                    inc_ft_kernel_cpu_calls();
                    cur_shape.remove(d);
                }
                if out_dtype == DType::I64 {
                    StorageData::I64(cur.into_iter().map(|v| v as i64).collect())
                } else {
                    StorageData::I32(cur.into_iter().map(|v| v as i32).collect())
                }
            }
            other => {
                return Err(FtPyError::runtime(format!(
                    "sum does not support output dtype {other:?}"
                )));
            }
        };

        let out_shape = if keepdim {
            let mut s = input.shape.clone();
            for &d in &sorted_dims {
                s[d] = 1;
            }
            s
        } else {
            cur_shape
        };

        let grad_fn = if is_grad_enabled() && input.requires_grad() && out_dtype.is_floating_point()
        {
            Some(GradNode::new(
                BackwardOp::Sum {
                    input_shape: input.shape.clone(),
                    dims: Some(sorted_dims),
                    keepdim,
                    input_dtype: input.dtype,
                },
                vec![Edge::to_tensor(input)],
                Vec::new(),
            ))
        } else {
            None
        };
        return TensorInner::new_with_grad_fn(data, out_shape, grad_fn);
    }

    // Full reduction -> 0-D scalar (or all-1s shape if keepdim)
    let data = match out_dtype {
        DType::F64 => {
            let vals = input.to_f64_vec()?;
            let meta = TensorMeta::from_shape(input.shape.clone(), DType::F64, Device::Cpu);
            let s = ft_kernel_cpu::sum_tensor_contiguous_f64(&vals, &meta)?;
            inc_ft_kernel_cpu_calls();
            StorageData::F64(vec![s])
        }
        DType::F32 | DType::F16 | DType::BF16 => {
            let vals = input.to_f32_vec()?;
            let meta = TensorMeta::from_shape(input.shape.clone(), DType::F32, Device::Cpu);
            let s = ft_kernel_cpu::sum_tensor_contiguous_f32(&vals, &meta)?;
            inc_ft_kernel_cpu_calls();
            match out_dtype {
                DType::F32 => StorageData::F32(vec![s]),
                DType::F16 => StorageData::F16(vec![ft_core::Float16::from_f32(s)]),
                DType::BF16 => StorageData::BF16(vec![ft_core::BFloat16::from_f32(s)]),
                _ => unreachable!(),
            }
        }
        DType::I64 => {
            let vals = input.to_i64_vec()?;
            let s: i64 = vals.into_iter().fold(0i64, i64::wrapping_add);
            StorageData::I64(vec![s])
        }
        DType::I32 => {
            let vals = input.to_i32_vec()?;
            let s: i32 = vals.into_iter().fold(0i32, i32::wrapping_add);
            StorageData::I32(vec![s])
        }
        other => {
            return Err(FtPyError::runtime(format!(
                "sum does not support output dtype {other:?}"
            )));
        }
    };
    let out_shape = if keepdim {
        vec![1; input.shape.len()]
    } else {
        Vec::new()
    };
    let grad_fn = if is_grad_enabled() && input.requires_grad() && out_dtype.is_floating_point() {
        Some(GradNode::new(
            BackwardOp::Sum {
                input_shape: input.shape.clone(),
                dims: None,
                keepdim,
                input_dtype: input.dtype,
            },
            vec![Edge::to_tensor(input)],
            Vec::new(),
        ))
    } else {
        None
    };
    TensorInner::new_with_grad_fn(data, out_shape, grad_fn)
}

#[allow(clippy::cast_precision_loss)]
pub fn mean(
    input: &Arc<TensorInner>,
    dims: Option<&[isize]>,
    keepdim: bool,
    dtype_override: Option<DType>,
) -> FtPyResult<Arc<TensorInner>> {
    let out_dtype = match dtype_override {
        Some(d) => {
            if !d.is_floating_point() {
                return Err(FtPyError::runtime(format!(
                    "mean(): could not infer output dtype. Got {d:?}, expected floating point"
                )));
            }
            d
        }
        None => {
            if !input.dtype.is_floating_point() {
                return Err(FtPyError::runtime(format!(
                    "mean(): could not infer output dtype. Input dtype must be either a floating point or complex dtype. Got: {:?}",
                    input.dtype
                )));
            }
            input.dtype
        }
    };

    if let Some(raw_dims) = dims {
        if input.shape.is_empty() {
            let _ = resolve_reduction_dims(raw_dims, 0)?;
            return to_dtype(input, out_dtype);
        }
        let sorted_dims = resolve_reduction_dims(raw_dims, input.shape.len())?;
        let mut count = 1usize;
        for &d in &sorted_dims {
            count = count.saturating_mul(input.shape[d]);
        }
        let mut cur_shape = input.shape.clone();
        let data = match out_dtype {
            DType::F64 => {
                let mut cur = input.to_f64_vec()?;
                for &d in sorted_dims.iter().rev() {
                    let meta = TensorMeta::from_shape(cur_shape.clone(), DType::F64, Device::Cpu);
                    cur = ft_kernel_cpu::mean_dim_tensor_contiguous_f64(&cur, &meta, d)?;
                    inc_ft_kernel_cpu_calls();
                    cur_shape.remove(d);
                }
                StorageData::F64(cur)
            }
            DType::F32 | DType::F16 | DType::BF16 => {
                let mut cur = input.to_f32_vec()?;
                for &d in sorted_dims.iter().rev() {
                    let meta = TensorMeta::from_shape(cur_shape.clone(), DType::F32, Device::Cpu);
                    cur = ft_kernel_cpu::mean_dim_tensor_contiguous_f32(&cur, &meta, d)?;
                    inc_ft_kernel_cpu_calls();
                    cur_shape.remove(d);
                }
                match out_dtype {
                    DType::F32 => StorageData::F32(cur),
                    DType::F16 => {
                        StorageData::F16(cur.into_iter().map(ft_core::Float16::from_f32).collect())
                    }
                    DType::BF16 => StorageData::BF16(
                        cur.into_iter().map(ft_core::BFloat16::from_f32).collect(),
                    ),
                    _ => unreachable!(),
                }
            }
            _ => unreachable!(),
        };
        let out_shape = if keepdim {
            let mut s = input.shape.clone();
            for &d in &sorted_dims {
                s[d] = 1;
            }
            s
        } else {
            cur_shape
        };
        let grad_fn = if is_grad_enabled() && input.requires_grad() {
            Some(GradNode::new(
                BackwardOp::Mean {
                    input_shape: input.shape.clone(),
                    dims: Some(sorted_dims),
                    keepdim,
                    count,
                    input_dtype: input.dtype,
                },
                vec![Edge::to_tensor(input)],
                Vec::new(),
            ))
        } else {
            None
        };
        return TensorInner::new_with_grad_fn(data, out_shape, grad_fn);
    }

    let count = input.numel();
    let data = match out_dtype {
        DType::F64 => {
            let vals = input.to_f64_vec()?;
            let meta = TensorMeta::from_shape(input.shape.clone(), DType::F64, Device::Cpu);
            let m = ft_kernel_cpu::mean_tensor_contiguous_f64(&vals, &meta)?;
            inc_ft_kernel_cpu_calls();
            StorageData::F64(vec![m])
        }
        DType::F32 | DType::F16 | DType::BF16 => {
            let vals = input.to_f32_vec()?;
            let meta = TensorMeta::from_shape(input.shape.clone(), DType::F32, Device::Cpu);
            let m = ft_kernel_cpu::mean_tensor_contiguous_f32(&vals, &meta)?;
            inc_ft_kernel_cpu_calls();
            match out_dtype {
                DType::F32 => StorageData::F32(vec![m]),
                DType::F16 => StorageData::F16(vec![ft_core::Float16::from_f32(m)]),
                DType::BF16 => StorageData::BF16(vec![ft_core::BFloat16::from_f32(m)]),
                _ => unreachable!(),
            }
        }
        _ => unreachable!(),
    };
    let out_shape = if keepdim {
        vec![1; input.shape.len()]
    } else {
        Vec::new()
    };
    let grad_fn = if is_grad_enabled() && input.requires_grad() {
        Some(GradNode::new(
            BackwardOp::Mean {
                input_shape: input.shape.clone(),
                dims: None,
                keepdim,
                count,
                input_dtype: input.dtype,
            },
            vec![Edge::to_tensor(input)],
            Vec::new(),
        ))
    } else {
        None
    };
    TensorInner::new_with_grad_fn(data, out_shape, grad_fn)
}

// ── Softmax & LogSoftmax ────────────────────────────────────────────────

pub fn softmax(
    input: &Arc<TensorInner>,
    dim: isize,
    log: bool,
    dtype_override: Option<DType>,
) -> FtPyResult<Arc<TensorInner>> {
    let out_dtype = dtype_override.unwrap_or(input.dtype);
    if !out_dtype.is_floating_point() {
        return Err(FtPyError::runtime(format!(
            "\"softmax\" not implemented for '{out_dtype:?}'"
        )));
    }
    if input.shape.is_empty() {
        let _ = resolve_reduction_dims(&[dim], 0)?;
        let val = if log { 0.0 } else { 1.0 };
        let out = full(Vec::new(), val, out_dtype, false)?;
        if is_grad_enabled() && input.requires_grad() {
            let node = GradNode::new(BackwardOp::Zero, vec![Edge::to_tensor(input)], Vec::new());
            out.requires_grad
                .store(true, std::sync::atomic::Ordering::Release);
            out.is_leaf
                .store(false, std::sync::atomic::Ordering::Release);
            if let Ok(mut gf) = out.grad_fn.write() {
                *gf = Some(node);
            }
        }
        return Ok(out);
    }
    let d = normalize_dim(dim, input.shape.len())?;
    let data = match out_dtype {
        DType::F64 => {
            let vals = input.to_f64_vec()?;
            let meta = TensorMeta::from_shape(input.shape.clone(), DType::F64, Device::Cpu);
            let res = if log {
                ft_kernel_cpu::log_softmax_dim_tensor_contiguous_f64(&vals, &meta, d)?
            } else {
                ft_kernel_cpu::softmax_dim_tensor_contiguous_f64(&vals, &meta, d)?
            };
            inc_ft_kernel_cpu_calls();
            StorageData::F64(res)
        }
        DType::F32 | DType::F16 | DType::BF16 => {
            let vals = input.to_f32_vec()?;
            let meta = TensorMeta::from_shape(input.shape.clone(), DType::F32, Device::Cpu);
            let res = if log {
                ft_kernel_cpu::log_softmax_dim_tensor_contiguous_f32(&vals, &meta, d)?
            } else {
                ft_kernel_cpu::softmax_dim_tensor_contiguous_f32(&vals, &meta, d)?
            };
            inc_ft_kernel_cpu_calls();
            match out_dtype {
                DType::F32 => StorageData::F32(res),
                DType::F16 => {
                    StorageData::F16(res.into_iter().map(ft_core::Float16::from_f32).collect())
                }
                DType::BF16 => {
                    StorageData::BF16(res.into_iter().map(ft_core::BFloat16::from_f32).collect())
                }
                _ => unreachable!(),
            }
        }
        _ => unreachable!(),
    };

    let out = TensorInner::new_contiguous(data, input.shape.clone(), false)?;
    if is_grad_enabled() && input.requires_grad() {
        let op = if log {
            BackwardOp::LogSoftmax { dim: d }
        } else {
            BackwardOp::Softmax { dim: d }
        };
        let node = GradNode::new(
            op,
            vec![Edge::to_tensor(input)],
            vec![SavedTensor::capture(&out)],
        );
        out.requires_grad
            .store(true, std::sync::atomic::Ordering::Release);
        out.is_leaf
            .store(false, std::sync::atomic::Ordering::Release);
        if let Ok(mut gf) = out.grad_fn.write() {
            *gf = Some(node);
        }
    }
    Ok(out)
}

// ── LayerNorm (driving ft-kernel-cpu layer_norm_forward/backward) ───────

#[allow(clippy::cast_possible_truncation)]
pub fn layer_norm(
    input: &Arc<TensorInner>,
    normalized_shape: Vec<usize>,
    weight: Option<&Arc<TensorInner>>,
    bias: Option<&Arc<TensorInner>>,
    eps: f64,
) -> FtPyResult<Arc<TensorInner>> {
    if !input.dtype.is_floating_point() {
        return Err(FtPyError::runtime(format!(
            "layer_norm requires floating-point input, got {:?}",
            input.dtype
        )));
    }
    if normalized_shape.is_empty() {
        return Err(FtPyError::runtime(
            "layer_norm: normalized_shape must be non-empty",
        ));
    }
    let ndim = input.shape.len();
    let norm_ndim = normalized_shape.len();
    if ndim < norm_ndim || input.shape[ndim - norm_ndim..] != normalized_shape[..] {
        return Err(FtPyError::runtime(format!(
            "Given normalized_shape={normalized_shape:?}, expected input with shape [*, {normalized_shape:?}], but got input of size {:?}",
            input.shape
        )));
    }
    if let Some(w) = weight {
        if w.shape != normalized_shape {
            return Err(FtPyError::runtime(format!(
                "Given normalized_shape={normalized_shape:?}, expected weight of size {normalized_shape:?}, got {:?}",
                w.shape
            )));
        }
        if w.dtype != input.dtype {
            return Err(FtPyError::runtime(format!(
                "layer_norm weight dtype {:?} does not match input dtype {:?}",
                w.dtype, input.dtype
            )));
        }
    }
    if let Some(b) = bias {
        if b.shape != normalized_shape {
            return Err(FtPyError::runtime(format!(
                "Given normalized_shape={normalized_shape:?}, expected bias of size {normalized_shape:?}, got {:?}",
                b.shape
            )));
        }
        if b.dtype != input.dtype {
            return Err(FtPyError::runtime(format!(
                "layer_norm bias dtype {:?} does not match input dtype {:?}",
                b.dtype, input.dtype
            )));
        }
    }

    let batch = checked_numel(&input.shape[..ndim - norm_ndim])?;
    let norm_size = checked_numel(&normalized_shape)?;
    if norm_size == 0 {
        return zeros(input.shape.clone(), input.dtype, false);
    }

    let data = match input.dtype {
        DType::F64 => {
            let x = input.to_f64_vec()?;
            let w_vec = match weight {
                Some(w) => Some(w.to_f64_vec()?),
                None => None,
            };
            let b_vec = match bias {
                Some(b) => Some(b.to_f64_vec()?),
                None => None,
            };
            let res = ft_kernel_cpu::layer_norm_forward_f64(
                &x,
                w_vec.as_deref(),
                b_vec.as_deref(),
                batch,
                norm_size,
                eps,
            );
            inc_ft_kernel_cpu_calls();
            StorageData::F64(res)
        }
        DType::F32 | DType::F16 | DType::BF16 => {
            let x = input.to_f32_vec()?;
            let w_vec = match weight {
                Some(w) => Some(w.to_f32_vec()?),
                None => None,
            };
            let b_vec = match bias {
                Some(b) => Some(b.to_f32_vec()?),
                None => None,
            };
            let res = ft_kernel_cpu::layer_norm_forward_f32(
                &x,
                w_vec.as_deref(),
                b_vec.as_deref(),
                batch,
                norm_size,
                eps as f32,
            );
            inc_ft_kernel_cpu_calls();
            match input.dtype {
                DType::F32 => StorageData::F32(res),
                DType::F16 => {
                    StorageData::F16(res.into_iter().map(ft_core::Float16::from_f32).collect())
                }
                DType::BF16 => {
                    StorageData::BF16(res.into_iter().map(ft_core::BFloat16::from_f32).collect())
                }
                _ => unreachable!(),
            }
        }
        _ => unreachable!(),
    };

    let needs_grad = is_grad_enabled()
        && (input.requires_grad()
            || weight.is_some_and(|w| w.requires_grad())
            || bias.is_some_and(|b| b.requires_grad()));
    let grad_fn = if needs_grad {
        let mut edges = vec![Edge::to_tensor(input)];
        let mut saved = vec![SavedTensor::capture(input)];
        if let Some(w) = weight {
            edges.push(Edge::to_tensor(w));
            saved.push(SavedTensor::capture(w));
        }
        if let Some(b) = bias {
            edges.push(Edge::to_tensor(b));
        }
        Some(GradNode::new(
            BackwardOp::LayerNorm {
                normalized_shape,
                eps,
                has_weight: weight.is_some(),
                has_bias: bias.is_some(),
            },
            edges,
            saved,
        ))
    } else {
        None
    };

    TensorInner::new_with_grad_fn(data, input.shape.clone(), grad_fn)
}

// ── Losses (MSELoss, CrossEntropyLoss) ──────────────────────────────────

pub fn mse_loss(
    input: &Arc<TensorInner>,
    target: &Arc<TensorInner>,
    reduction: &str,
) -> FtPyResult<Arc<TensorInner>> {
    if !matches!(reduction, "none" | "mean" | "sum") {
        return Err(FtPyError::value(format!(
            "{reduction} is not a valid value for reduction"
        )));
    }
    let out_dtype = promote_tensor_dtypes(input.dtype, target.dtype);
    if !out_dtype.is_floating_point() {
        return Err(FtPyError::runtime(format!(
            "mse_loss requires floating-point tensors, got {out_dtype:?}"
        )));
    }
    let b_shape = ft_kernel_cpu::compute_broadcast_shape(&input.shape, &target.shape)?;
    inc_ft_kernel_cpu_calls();
    let (diff_data, _) = binary_compute_raw(input, target, BinaryKind::Sub, 1.0, out_dtype)?;
    let diff_t = TensorInner::new_contiguous(diff_data, b_shape.clone(), false)?;
    let (sq_data, _) = binary_compute_raw(&diff_t, &diff_t, BinaryKind::Mul, 1.0, out_dtype)?;
    let sq_t = TensorInner::new_contiguous(sq_data, b_shape, false)?;

    let out = match reduction {
        "none" => sq_t,
        "sum" => {
            let prev = crate::autograd::set_grad_enabled(false);
            let res = sum(&sq_t, None, false, Some(out_dtype));
            crate::autograd::set_grad_enabled(prev);
            res?
        }
        "mean" => {
            let prev = crate::autograd::set_grad_enabled(false);
            let res = mean(&sq_t, None, false, Some(out_dtype));
            crate::autograd::set_grad_enabled(prev);
            res?
        }
        _ => unreachable!(),
    };

    if is_grad_enabled() && (input.requires_grad() || target.requires_grad()) {
        let node = GradNode::new(
            BackwardOp::MseLoss {
                input_shape: input.shape.clone(),
                target_shape: target.shape.clone(),
                input_dtype: input.dtype,
                target_dtype: target.dtype,
                reduction: reduction.to_string(),
            },
            vec![Edge::to_tensor(input), Edge::to_tensor(target)],
            vec![SavedTensor::capture(input), SavedTensor::capture(target)],
        );
        out.requires_grad
            .store(true, std::sync::atomic::Ordering::Release);
        out.is_leaf
            .store(false, std::sync::atomic::Ordering::Release);
        if let Ok(mut gf) = out.grad_fn.write() {
            *gf = Some(node);
        }
    }
    Ok(out)
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn cross_entropy(
    input: &Arc<TensorInner>,
    target: &Arc<TensorInner>,
    weight: Option<&Arc<TensorInner>>,
    ignore_index: i64,
    reduction: &str,
    label_smoothing: f64,
) -> FtPyResult<Arc<TensorInner>> {
    if !matches!(reduction, "none" | "mean" | "sum") {
        return Err(FtPyError::value(format!(
            "{reduction} is not a valid value for reduction"
        )));
    }
    if !(0.0..=1.0).contains(&label_smoothing) || !label_smoothing.is_finite() {
        return Err(FtPyError::value(format!(
            "label_smoothing must be in [0.0, 1.0], got {label_smoothing}"
        )));
    }
    if !input.dtype.is_floating_point() {
        return Err(FtPyError::runtime(format!(
            "cross_entropy requires floating-point logits, got {:?}",
            input.dtype
        )));
    }
    if input.shape.is_empty() || input.shape.len() > 2 {
        return Err(FtPyError::runtime(format!(
            "Expected 1D or 2D input for cross_entropy in declared subset, got shape {:?}",
            input.shape
        )));
    }

    let is_1d = input.shape.len() == 1;
    let (batch, classes) = if is_1d {
        (1usize, input.shape[0])
    } else {
        (input.shape[0], input.shape[1])
    };
    if classes == 0 {
        return Err(FtPyError::runtime("cross_entropy requires classes > 0"));
    }

    let class_weights: Option<Vec<f64>> = if let Some(w) = weight {
        if w.shape != [classes] {
            return Err(FtPyError::runtime(format!(
                "weight tensor should be defined either for all {classes} classes or no classes but got weight tensor of shape {:?}",
                w.shape
            )));
        }
        Some(w.to_f64_vec()?)
    } else {
        None
    };

    // Case 1: Integer class indices target
    if target.dtype.is_integer() {
        let expected_target_shape: Vec<usize> = if is_1d { vec![] } else { vec![batch] };
        if target.shape != expected_target_shape {
            return Err(FtPyError::runtime(format!(
                "Expected target shape {expected_target_shape:?}, got {:?}",
                target.shape
            )));
        }
        let raw_targets = target.to_i64_vec()?;
        let mut indices = Vec::with_capacity(batch);
        let mut keep = Vec::with_capacity(batch);
        let mut has_ignored = false;
        for &t_val in &raw_targets {
            if t_val == ignore_index {
                has_ignored = true;
                indices.push(0usize);
                keep.push(0.0f64);
            } else if t_val < 0 || usize::try_from(t_val).is_ok_and(|u| u >= classes) {
                return Err(FtPyError::index(format!(
                    "Target {t_val} is out of bounds."
                )));
            } else {
                let u = usize::try_from(t_val)
                    .map_err(|_| FtPyError::index(format!("Target {t_val} is out of bounds.")))?;
                indices.push(u);
                keep.push(1.0f64);
            }
        }

        // Fast native ft_kernel_cpu cross_entropy path when no ignore/weight/smoothing
        let use_fast_kernel = !has_ignored && class_weights.is_none() && label_smoothing == 0.0;
        let per_row_f64: Vec<f64> = if use_fast_kernel {
            match input.dtype {
                DType::F64 => {
                    let logits = input.to_f64_vec()?;
                    let losses =
                        ft_kernel_cpu::cross_entropy_forward_f64(&logits, &indices, batch, classes);
                    inc_ft_kernel_cpu_calls();
                    losses
                }
                DType::F32 | DType::F16 | DType::BF16 => {
                    let logits = input.to_f32_vec()?;
                    let losses =
                        ft_kernel_cpu::cross_entropy_forward_f32(&logits, &indices, batch, classes);
                    inc_ft_kernel_cpu_calls();
                    losses.into_iter().map(f64::from).collect()
                }
                _ => unreachable!(),
            }
        } else {
            // Compute log_softmax via ft_kernel_cpu, then weighted & label-smoothed NLL
            let logits = input.to_f64_vec()?;
            let meta = TensorMeta::from_shape(vec![batch, classes], DType::F64, Device::Cpu);
            let log_probs =
                ft_kernel_cpu::log_softmax_dim_tensor_contiguous_f64(&logits, &meta, 1)?;
            inc_ft_kernel_cpu_calls();
            let mut per_row = vec![0.0f64; batch];
            for i in 0..batch {
                if keep[i] == 0.0 {
                    per_row[i] = 0.0;
                    continue;
                }
                let row = &log_probs[i * classes..(i + 1) * classes];
                let tgt = indices[i];
                let w_tgt = class_weights.as_ref().map_or(1.0, |w| w[tgt]);
                let nll = -row[tgt] * w_tgt;
                if label_smoothing > 0.0 {
                    let smooth_loss: f64 = row
                        .iter()
                        .enumerate()
                        .map(|(c, &lp)| {
                            let wc = class_weights.as_ref().map_or(1.0, |w| w[c]);
                            -lp * wc
                        })
                        .sum::<f64>()
                        / (classes as f64);
                    per_row[i] = (1.0 - label_smoothing) * nll + label_smoothing * smooth_loss;
                } else {
                    per_row[i] = nll;
                }
            }
            per_row
        };

        let (out_vals_f64, out_shape) = match reduction {
            "none" => (per_row_f64, if is_1d { vec![] } else { vec![batch] }),
            "sum" => (vec![per_row_f64.iter().sum()], vec![]),
            "mean" => {
                let denom: f64 = (0..batch)
                    .map(|i| {
                        if keep[i] == 0.0 {
                            0.0
                        } else {
                            class_weights.as_ref().map_or(1.0, |w| w[indices[i]])
                        }
                    })
                    .sum();
                let s: f64 = per_row_f64.iter().sum();
                let m = if denom == 0.0 { f64::NAN } else { s / denom };
                (vec![m], vec![])
            }
            _ => unreachable!(),
        };

        let data = match input.dtype {
            DType::F64 => StorageData::F64(out_vals_f64),
            DType::F32 => StorageData::F32(out_vals_f64.into_iter().map(|v| v as f32).collect()),
            DType::F16 => StorageData::F16(
                out_vals_f64
                    .into_iter()
                    .map(|v| ft_core::Float16::from_f32(v as f32))
                    .collect(),
            ),
            DType::BF16 => StorageData::BF16(
                out_vals_f64
                    .into_iter()
                    .map(|v| ft_core::BFloat16::from_f32(v as f32))
                    .collect(),
            ),
            _ => unreachable!(),
        };

        let grad_fn = if is_grad_enabled() && input.requires_grad() {
            Some(GradNode::new(
                BackwardOp::CrossEntropy {
                    input_shape: input.shape.clone(),
                    classes,
                    target_indices: Some(indices),
                    keep_mask: Some(keep),
                    class_weights,
                    reduction: reduction.to_string(),
                    label_smoothing,
                },
                vec![Edge::to_tensor(input)],
                vec![SavedTensor::capture(input)],
            ))
        } else {
            None
        };
        return TensorInner::new_with_grad_fn(data, out_shape, grad_fn);
    }

    // Case 2: Floating probability target of same shape as input
    if target.dtype.is_floating_point() {
        if target.shape != input.shape {
            return Err(FtPyError::runtime(format!(
                "Expected target shape {:?} for probability targets, got {:?}",
                input.shape, target.shape
            )));
        }
        let logits = input.to_f64_vec()?;
        let probs_raw = target.to_f64_vec()?;
        let meta = TensorMeta::from_shape(vec![batch, classes], DType::F64, Device::Cpu);
        let log_probs = ft_kernel_cpu::log_softmax_dim_tensor_contiguous_f64(&logits, &meta, 1)?;
        inc_ft_kernel_cpu_calls();
        let mut per_row = vec![0.0f64; batch];
        for i in 0..batch {
            let mut acc = 0.0f64;
            for c in 0..classes {
                let p = probs_raw[i * classes + c] * (1.0 - label_smoothing)
                    + label_smoothing / (classes as f64);
                let wc = class_weights.as_ref().map_or(1.0, |w| w[c]);
                acc -= p * wc * log_probs[i * classes + c];
            }
            per_row[i] = acc;
        }
        let (out_vals_f64, out_shape) = match reduction {
            "none" => (per_row, if is_1d { vec![] } else { vec![batch] }),
            "sum" => (vec![per_row.iter().sum()], vec![]),
            "mean" => (vec![per_row.iter().sum::<f64>() / (batch as f64)], vec![]),
            _ => unreachable!(),
        };
        let data = match input.dtype {
            DType::F64 => StorageData::F64(out_vals_f64),
            DType::F32 => StorageData::F32(out_vals_f64.into_iter().map(|v| v as f32).collect()),
            DType::F16 => StorageData::F16(
                out_vals_f64
                    .into_iter()
                    .map(|v| ft_core::Float16::from_f32(v as f32))
                    .collect(),
            ),
            DType::BF16 => StorageData::BF16(
                out_vals_f64
                    .into_iter()
                    .map(|v| ft_core::BFloat16::from_f32(v as f32))
                    .collect(),
            ),
            _ => unreachable!(),
        };
        let grad_fn = if is_grad_enabled() && (input.requires_grad() || target.requires_grad()) {
            Some(GradNode::new(
                BackwardOp::CrossEntropy {
                    input_shape: input.shape.clone(),
                    classes,
                    target_indices: None,
                    keep_mask: None,
                    class_weights,
                    reduction: reduction.to_string(),
                    label_smoothing,
                },
                vec![Edge::to_tensor(input), Edge::to_tensor(target)],
                vec![SavedTensor::capture(input), SavedTensor::capture(target)],
            ))
        } else {
            None
        };
        return TensorInner::new_with_grad_fn(data, out_shape, grad_fn);
    }

    Err(FtPyError::runtime(format!(
        "cross_entropy target must be integer class indices or floating probabilities, got {:?}",
        target.dtype
    )))
}

// ── Joining (cat, stack) ────────────────────────────────────────────────

pub fn cat(tensors: &[Arc<TensorInner>], dim: isize) -> FtPyResult<Arc<TensorInner>> {
    if tensors.is_empty() {
        return Err(FtPyError::runtime(
            "torch.cat(): expected a non-empty list of Tensors",
        ));
    }
    let ndim = tensors[0].shape.len();
    if ndim == 0 {
        return Err(FtPyError::runtime(
            "zero-dimensional tensor (at position 0) cannot be concatenated",
        ));
    }
    let d = normalize_dim(dim, ndim)?;
    let mut out_dtype = tensors[0].dtype;
    let mut total_dim = 0usize;
    let mut sizes = Vec::with_capacity(tensors.len());
    for (idx, t) in tensors.iter().enumerate() {
        if t.shape.len() != ndim {
            return Err(FtPyError::runtime(format!(
                "Tensors must have same number of dimensions: got {ndim} and {}",
                t.shape.len()
            )));
        }
        for ax in 0..ndim {
            if ax != d && t.shape[ax] != tensors[0].shape[ax] {
                return Err(FtPyError::runtime(format!(
                    "Sizes of tensors must match except in dimension {d}. Expected size {} but got size {} for tensor number {idx} in the list.",
                    tensors[0].shape[ax], t.shape[ax]
                )));
            }
        }
        out_dtype = promote_tensor_dtypes(out_dtype, t.dtype);
        sizes.push(t.shape[d]);
        total_dim += t.shape[d];
    }
    let mut out_shape = tensors[0].shape.clone();
    out_shape[d] = total_dim;

    let data = match out_dtype {
        DType::F64 => {
            let bufs: Vec<Vec<f64>> = tensors
                .iter()
                .map(|t| t.to_f64_vec())
                .collect::<FtPyResult<_>>()?;
            let metas: Vec<TensorMeta> = tensors
                .iter()
                .map(|t| TensorMeta::from_shape(t.shape.clone(), DType::F64, Device::Cpu))
                .collect();
            let refs: Vec<(&[f64], &TensorMeta)> = bufs
                .iter()
                .zip(metas.iter())
                .map(|(v, m)| (v.as_slice(), m))
                .collect();
            let res = ft_kernel_cpu::cat_tensor_contiguous_f64(&refs, d)?;
            inc_ft_kernel_cpu_calls();
            StorageData::F64(res)
        }
        DType::F32 | DType::F16 | DType::BF16 => {
            let bufs: Vec<Vec<f32>> = tensors
                .iter()
                .map(|t| t.to_f32_vec())
                .collect::<FtPyResult<_>>()?;
            let metas: Vec<TensorMeta> = tensors
                .iter()
                .map(|t| TensorMeta::from_shape(t.shape.clone(), DType::F32, Device::Cpu))
                .collect();
            let refs: Vec<(&[f32], &TensorMeta)> = bufs
                .iter()
                .zip(metas.iter())
                .map(|(v, m)| (v.as_slice(), m))
                .collect();
            let res = ft_kernel_cpu::cat_tensor_contiguous_f32(&refs, d)?;
            inc_ft_kernel_cpu_calls();
            match out_dtype {
                DType::F32 => StorageData::F32(res),
                DType::F16 => {
                    StorageData::F16(res.into_iter().map(ft_core::Float16::from_f32).collect())
                }
                DType::BF16 => {
                    StorageData::BF16(res.into_iter().map(ft_core::BFloat16::from_f32).collect())
                }
                _ => unreachable!(),
            }
        }
        DType::I64 | DType::I32 | DType::Bool => {
            // Integer/bool concatenation using block layout
            let outer: usize = tensors[0].shape[..d].iter().product();
            let inner: usize = tensors[0].shape[d + 1..].iter().product();
            match out_dtype {
                DType::I64 => {
                    let bufs: Vec<Vec<i64>> = tensors
                        .iter()
                        .map(|t| t.to_i64_vec())
                        .collect::<FtPyResult<_>>()?;
                    let mut out = Vec::with_capacity(outer * total_dim * inner);
                    for o in 0..outer {
                        for (t_idx, buf) in bufs.iter().enumerate() {
                            let bl = sizes[t_idx] * inner;
                            out.extend_from_slice(&buf[o * bl..(o + 1) * bl]);
                        }
                    }
                    StorageData::I64(out)
                }
                DType::I32 => {
                    let bufs: Vec<Vec<i32>> = tensors
                        .iter()
                        .map(|t| t.to_i32_vec())
                        .collect::<FtPyResult<_>>()?;
                    let mut out = Vec::with_capacity(outer * total_dim * inner);
                    for o in 0..outer {
                        for (t_idx, buf) in bufs.iter().enumerate() {
                            let bl = sizes[t_idx] * inner;
                            out.extend_from_slice(&buf[o * bl..(o + 1) * bl]);
                        }
                    }
                    StorageData::I32(out)
                }
                DType::Bool => {
                    let bufs: Vec<Vec<bool>> = tensors
                        .iter()
                        .map(|t| t.to_bool_vec())
                        .collect::<FtPyResult<_>>()?;
                    let mut out = Vec::with_capacity(outer * total_dim * inner);
                    for o in 0..outer {
                        for (t_idx, buf) in bufs.iter().enumerate() {
                            let bl = sizes[t_idx] * inner;
                            out.extend_from_slice(&buf[o * bl..(o + 1) * bl]);
                        }
                    }
                    StorageData::Bool(out)
                }
                _ => unreachable!(),
            }
        }
        other => {
            return Err(FtPyError::runtime(format!(
                "cat does not support dtype {other:?}"
            )));
        }
    };

    let needs_grad = is_grad_enabled()
        && out_dtype.is_floating_point()
        && tensors.iter().any(|t| t.requires_grad());
    let grad_fn = if needs_grad {
        Some(GradNode::new(
            BackwardOp::Cat {
                dim: d,
                sizes,
                input_dtypes: tensors.iter().map(|t| t.dtype).collect(),
            },
            tensors.iter().map(Edge::to_tensor).collect(),
            Vec::new(),
        ))
    } else {
        None
    };

    TensorInner::new_with_grad_fn(data, out_shape, grad_fn)
}

pub fn stack(tensors: &[Arc<TensorInner>], dim: isize) -> FtPyResult<Arc<TensorInner>> {
    if tensors.is_empty() {
        return Err(FtPyError::runtime("stack expects a non-empty TensorList"));
    }
    let base_shape = &tensors[0].shape;
    let d = normalize_dim(dim, base_shape.len() + 1)?;
    let mut out_dtype = tensors[0].dtype;
    for (idx, t) in tensors.iter().enumerate() {
        if &t.shape != base_shape {
            return Err(FtPyError::runtime(format!(
                "stack expects each tensor to be equal size, but got {base_shape:?} at entry 0 and {:?} at entry {idx}",
                t.shape
            )));
        }
        out_dtype = promote_tensor_dtypes(out_dtype, t.dtype);
    }
    let mut out_shape = base_shape.clone();
    out_shape.insert(d, tensors.len());

    let data = match out_dtype {
        DType::F64 => {
            let bufs: Vec<Vec<f64>> = tensors
                .iter()
                .map(|t| t.to_f64_vec())
                .collect::<FtPyResult<_>>()?;
            let metas: Vec<TensorMeta> = tensors
                .iter()
                .map(|t| TensorMeta::from_shape(t.shape.clone(), DType::F64, Device::Cpu))
                .collect();
            let refs: Vec<(&[f64], &TensorMeta)> = bufs
                .iter()
                .zip(metas.iter())
                .map(|(v, m)| (v.as_slice(), m))
                .collect();
            let res = ft_kernel_cpu::stack_tensor_contiguous_f64(&refs, d)?;
            inc_ft_kernel_cpu_calls();
            StorageData::F64(res)
        }
        DType::F32 | DType::F16 | DType::BF16 => {
            let bufs: Vec<Vec<f32>> = tensors
                .iter()
                .map(|t| t.to_f32_vec())
                .collect::<FtPyResult<_>>()?;
            let metas: Vec<TensorMeta> = tensors
                .iter()
                .map(|t| TensorMeta::from_shape(t.shape.clone(), DType::F32, Device::Cpu))
                .collect();
            let refs: Vec<(&[f32], &TensorMeta)> = bufs
                .iter()
                .zip(metas.iter())
                .map(|(v, m)| (v.as_slice(), m))
                .collect();
            let res = ft_kernel_cpu::stack_tensor_contiguous_f32(&refs, d)?;
            inc_ft_kernel_cpu_calls();
            match out_dtype {
                DType::F32 => StorageData::F32(res),
                DType::F16 => {
                    StorageData::F16(res.into_iter().map(ft_core::Float16::from_f32).collect())
                }
                DType::BF16 => {
                    StorageData::BF16(res.into_iter().map(ft_core::BFloat16::from_f32).collect())
                }
                _ => unreachable!(),
            }
        }
        DType::I64 | DType::I32 | DType::Bool => {
            let outer: usize = base_shape[..d].iter().product();
            let inner: usize = base_shape[d..].iter().product();
            match out_dtype {
                DType::I64 => {
                    let bufs: Vec<Vec<i64>> = tensors
                        .iter()
                        .map(|t| t.to_i64_vec())
                        .collect::<FtPyResult<_>>()?;
                    let mut out = Vec::with_capacity(outer * tensors.len() * inner);
                    for o in 0..outer {
                        for buf in &bufs {
                            out.extend_from_slice(&buf[o * inner..(o + 1) * inner]);
                        }
                    }
                    StorageData::I64(out)
                }
                DType::I32 => {
                    let bufs: Vec<Vec<i32>> = tensors
                        .iter()
                        .map(|t| t.to_i32_vec())
                        .collect::<FtPyResult<_>>()?;
                    let mut out = Vec::with_capacity(outer * tensors.len() * inner);
                    for o in 0..outer {
                        for buf in &bufs {
                            out.extend_from_slice(&buf[o * inner..(o + 1) * inner]);
                        }
                    }
                    StorageData::I32(out)
                }
                DType::Bool => {
                    let bufs: Vec<Vec<bool>> = tensors
                        .iter()
                        .map(|t| t.to_bool_vec())
                        .collect::<FtPyResult<_>>()?;
                    let mut out = Vec::with_capacity(outer * tensors.len() * inner);
                    for o in 0..outer {
                        for buf in &bufs {
                            out.extend_from_slice(&buf[o * inner..(o + 1) * inner]);
                        }
                    }
                    StorageData::Bool(out)
                }
                _ => unreachable!(),
            }
        }
        other => {
            return Err(FtPyError::runtime(format!(
                "stack does not support dtype {other:?}"
            )));
        }
    };

    let needs_grad = is_grad_enabled()
        && out_dtype.is_floating_point()
        && tensors.iter().any(|t| t.requires_grad());
    let grad_fn = if needs_grad {
        Some(GradNode::new(
            BackwardOp::Stack {
                dim: d,
                input_dtypes: tensors.iter().map(|t| t.dtype).collect(),
            },
            tensors.iter().map(Edge::to_tensor).collect(),
            Vec::new(),
        ))
    } else {
        None
    };

    TensorInner::new_with_grad_fn(data, out_shape, grad_fn)
}

// ── Reverse-Mode VJP Engine (driving ft-kernel-cpu backward kernels) ────

#[allow(clippy::cast_possible_truncation)]
fn reduce_grad_to_shape(
    grad: &Arc<TensorInner>,
    target_shape: &[usize],
    target_dtype: DType,
) -> FtPyResult<Arc<TensorInner>> {
    if grad.shape == target_shape {
        return if grad.dtype == target_dtype {
            Ok(Arc::clone(grad))
        } else {
            cast_no_grad(grad, target_dtype)
        };
    }
    let out_ndim = grad.shape.len();
    let tgt_ndim = target_shape.len();
    if tgt_ndim > out_ndim {
        return Err(FtPyError::runtime(format!(
            "cannot reduce gradient of shape {:?} to larger rank {target_shape:?}",
            grad.shape
        )));
    }
    let mut padded = vec![1usize; out_ndim - tgt_ndim];
    padded.extend_from_slice(target_shape);

    let g_f64 = grad.to_f64_vec()?;
    let reduced_f64 = ft_kernel_cpu::reduce_sum_for_broadcast(&g_f64, &grad.shape, &padded)?;
    inc_ft_kernel_cpu_calls();

    let data = match target_dtype {
        DType::F64 => StorageData::F64(reduced_f64),
        DType::F32 => StorageData::F32(reduced_f64.into_iter().map(|v| v as f32).collect()),
        DType::F16 => StorageData::F16(
            reduced_f64
                .into_iter()
                .map(|v| ft_core::Float16::from_f32(v as f32))
                .collect(),
        ),
        DType::BF16 => StorageData::BF16(
            reduced_f64
                .into_iter()
                .map(|v| ft_core::BFloat16::from_f32(v as f32))
                .collect(),
        ),
        other => {
            return Err(FtPyError::runtime(format!(
                "gradient target must be floating-point, got {other:?}"
            )));
        }
    };
    TensorInner::new_contiguous(data, target_shape.to_vec(), false)
}

#[allow(clippy::cast_possible_truncation)]
fn from_f64_with_dtype(
    vals: Vec<f64>,
    shape: Vec<usize>,
    dtype: DType,
) -> FtPyResult<Arc<TensorInner>> {
    let data = match dtype {
        DType::F64 => StorageData::F64(vals),
        DType::F32 => StorageData::F32(vals.into_iter().map(|v| v as f32).collect()),
        DType::F16 => StorageData::F16(
            vals.into_iter()
                .map(|v| ft_core::Float16::from_f32(v as f32))
                .collect(),
        ),
        DType::BF16 => StorageData::BF16(
            vals.into_iter()
                .map(|v| ft_core::BFloat16::from_f32(v as f32))
                .collect(),
        ),
        other => {
            return Err(FtPyError::runtime(format!(
                "cannot construct gradient of non-floating dtype {other:?}"
            )));
        }
    };
    TensorInner::new_contiguous(data, shape, false)
}

#[allow(clippy::cast_possible_truncation)]
fn from_f32_with_dtype(
    vals: Vec<f32>,
    shape: Vec<usize>,
    dtype: DType,
) -> FtPyResult<Arc<TensorInner>> {
    let data = match dtype {
        DType::F32 => StorageData::F32(vals),
        DType::F64 => StorageData::F64(vals.into_iter().map(f64::from).collect()),
        DType::F16 => StorageData::F16(vals.into_iter().map(ft_core::Float16::from_f32).collect()),
        DType::BF16 => {
            StorageData::BF16(vals.into_iter().map(ft_core::BFloat16::from_f32).collect())
        }
        other => {
            return Err(FtPyError::runtime(format!(
                "cannot construct gradient of non-floating dtype {other:?}"
            )));
        }
    };
    TensorInner::new_contiguous(data, shape, false)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub fn compute_vjp(
    op: &BackwardOp,
    grad_out: &Arc<TensorInner>,
    saved: &[SavedTensor],
) -> FtPyResult<Vec<Option<Arc<TensorInner>>>> {
    match op {
        BackwardOp::Add {
            lhs_shape,
            rhs_shape,
            lhs_dtype,
            rhs_dtype,
            alpha,
        } => {
            let d_lhs = if lhs_dtype.is_floating_point() {
                Some(reduce_grad_to_shape(grad_out, lhs_shape, *lhs_dtype)?)
            } else {
                None
            };
            let d_rhs = if rhs_dtype.is_floating_point() {
                let scaled = if *alpha == 1.0 {
                    Arc::clone(grad_out)
                } else {
                    let a_t = full(Vec::new(), *alpha, grad_out.dtype, false)?;
                    let (d, s) =
                        binary_compute_raw(grad_out, &a_t, BinaryKind::Mul, 1.0, grad_out.dtype)?;
                    TensorInner::new_contiguous(d, s, false)?
                };
                Some(reduce_grad_to_shape(&scaled, rhs_shape, *rhs_dtype)?)
            } else {
                None
            };
            Ok(vec![d_lhs, d_rhs])
        }

        BackwardOp::Sub {
            lhs_shape,
            rhs_shape,
            lhs_dtype,
            rhs_dtype,
            alpha,
        } => {
            let d_lhs = if lhs_dtype.is_floating_point() {
                Some(reduce_grad_to_shape(grad_out, lhs_shape, *lhs_dtype)?)
            } else {
                None
            };
            let d_rhs = if rhs_dtype.is_floating_point() {
                let a_t = full(Vec::new(), -*alpha, grad_out.dtype, false)?;
                let (d, s) =
                    binary_compute_raw(grad_out, &a_t, BinaryKind::Mul, 1.0, grad_out.dtype)?;
                let scaled = TensorInner::new_contiguous(d, s, false)?;
                Some(reduce_grad_to_shape(&scaled, rhs_shape, *rhs_dtype)?)
            } else {
                None
            };
            Ok(vec![d_lhs, d_rhs])
        }

        BackwardOp::Mul {
            lhs_shape,
            rhs_shape,
            lhs_dtype,
            rhs_dtype,
        } => {
            let lhs = &saved[0].tensor;
            let rhs = &saved[1].tensor;
            let d_lhs = if lhs_dtype.is_floating_point() {
                let (d, s) =
                    binary_compute_raw(grad_out, rhs, BinaryKind::Mul, 1.0, grad_out.dtype)?;
                let prod = TensorInner::new_contiguous(d, s, false)?;
                Some(reduce_grad_to_shape(&prod, lhs_shape, *lhs_dtype)?)
            } else {
                None
            };
            let d_rhs = if rhs_dtype.is_floating_point() {
                let (d, s) =
                    binary_compute_raw(grad_out, lhs, BinaryKind::Mul, 1.0, grad_out.dtype)?;
                let prod = TensorInner::new_contiguous(d, s, false)?;
                Some(reduce_grad_to_shape(&prod, rhs_shape, *rhs_dtype)?)
            } else {
                None
            };
            Ok(vec![d_lhs, d_rhs])
        }

        BackwardOp::Div {
            lhs_shape,
            rhs_shape,
            lhs_dtype,
            rhs_dtype,
        } => {
            let lhs = &saved[0].tensor;
            let rhs = &saved[1].tensor;
            let d_lhs = if lhs_dtype.is_floating_point() {
                let (d, s) =
                    binary_compute_raw(grad_out, rhs, BinaryKind::Div, 1.0, grad_out.dtype)?;
                let q = TensorInner::new_contiguous(d, s, false)?;
                Some(reduce_grad_to_shape(&q, lhs_shape, *lhs_dtype)?)
            } else {
                None
            };
            let d_rhs = if rhs_dtype.is_floating_point() {
                let (num_d, num_s) =
                    binary_compute_raw(grad_out, lhs, BinaryKind::Mul, 1.0, grad_out.dtype)?;
                let num = TensorInner::new_contiguous(num_d, num_s, false)?;
                let neg_num = unary_op(&num, UnaryKind::Neg)?;
                let (sq_d, sq_s) =
                    binary_compute_raw(rhs, rhs, BinaryKind::Mul, 1.0, grad_out.dtype)?;
                let sq = TensorInner::new_contiguous(sq_d, sq_s, false)?;
                let (q_d, q_s) =
                    binary_compute_raw(&neg_num, &sq, BinaryKind::Div, 1.0, grad_out.dtype)?;
                let q = TensorInner::new_contiguous(q_d, q_s, false)?;
                Some(reduce_grad_to_shape(&q, rhs_shape, *rhs_dtype)?)
            } else {
                None
            };
            Ok(vec![d_lhs, d_rhs])
        }

        BackwardOp::Neg => Ok(vec![Some(unary_op(grad_out, UnaryKind::Neg)?)]),

        BackwardOp::Abs => {
            let x = saved[0].tensor.to_f64_vec()?;
            let g = grad_out.to_f64_vec()?;
            let dx: Vec<f64> = g
                .into_iter()
                .zip(x)
                .map(|(gi, xi)| {
                    if xi > 0.0 {
                        gi
                    } else if xi < 0.0 {
                        -gi
                    } else {
                        0.0
                    }
                })
                .collect();
            Ok(vec![Some(from_f64_with_dtype(
                dx,
                grad_out.shape.clone(),
                grad_out.dtype,
            )?)])
        }

        BackwardOp::Exp => {
            let y = &saved[0].tensor;
            let (d, s) = binary_compute_raw(grad_out, y, BinaryKind::Mul, 1.0, grad_out.dtype)?;
            Ok(vec![Some(TensorInner::new_contiguous(d, s, false)?)])
        }

        BackwardOp::Log => {
            let x = &saved[0].tensor;
            let (d, s) = binary_compute_raw(grad_out, x, BinaryKind::Div, 1.0, grad_out.dtype)?;
            Ok(vec![Some(TensorInner::new_contiguous(d, s, false)?)])
        }

        BackwardOp::Sqrt => {
            let y = &saved[0].tensor;
            let two = full(Vec::new(), 2.0, grad_out.dtype, false)?;
            let (den_d, den_s) = binary_compute_raw(&two, y, BinaryKind::Mul, 1.0, grad_out.dtype)?;
            let den = TensorInner::new_contiguous(den_d, den_s, false)?;
            let (d, s) = binary_compute_raw(grad_out, &den, BinaryKind::Div, 1.0, grad_out.dtype)?;
            Ok(vec![Some(TensorInner::new_contiguous(d, s, false)?)])
        }

        BackwardOp::PowScalar { exponent } => {
            if *exponent == 0.0 {
                return Ok(vec![Some(zeros_like_no_grad(grad_out)?)]);
            }
            let x = saved[0].tensor.to_f64_vec()?;
            let g = grad_out.to_f64_vec()?;
            let dx: Vec<f64> = g
                .into_iter()
                .zip(x)
                .map(|(gi, xi)| gi * (*exponent) * xi.powf(*exponent - 1.0))
                .collect();
            Ok(vec![Some(from_f64_with_dtype(
                dx,
                grad_out.shape.clone(),
                grad_out.dtype,
            )?)])
        }

        BackwardOp::PowTensor {
            lhs_shape,
            rhs_shape,
            lhs_dtype,
            rhs_dtype,
        } => {
            let base = broadcast_materialize_f64(&saved[0].tensor, &grad_out.shape)?;
            let exp = broadcast_materialize_f64(&saved[1].tensor, &grad_out.shape)?;
            let g = grad_out.to_f64_vec()?;
            let d_base: Vec<f64> = g
                .iter()
                .zip(base.iter().zip(exp.iter()))
                .map(|(&gi, (&a, &b))| {
                    if b == 0.0 {
                        0.0
                    } else {
                        gi * b * a.powf(b - 1.0)
                    }
                })
                .collect();
            let d_exp: Vec<f64> = g
                .iter()
                .zip(base.iter().zip(exp.iter()))
                .map(|(&gi, (&a, &b))| {
                    if a == 0.0 {
                        0.0
                    } else {
                        gi * a.powf(b) * a.ln()
                    }
                })
                .collect();
            let db_t = from_f64_with_dtype(d_base, grad_out.shape.clone(), grad_out.dtype)?;
            let de_t = from_f64_with_dtype(d_exp, grad_out.shape.clone(), grad_out.dtype)?;
            Ok(vec![
                if lhs_dtype.is_floating_point() {
                    Some(reduce_grad_to_shape(&db_t, lhs_shape, *lhs_dtype)?)
                } else {
                    None
                },
                if rhs_dtype.is_floating_point() {
                    Some(reduce_grad_to_shape(&de_t, rhs_shape, *rhs_dtype)?)
                } else {
                    None
                },
            ])
        }

        BackwardOp::Clamp { min_val, max_val } => {
            let x = saved[0].tensor.to_f64_vec()?;
            let g = grad_out.to_f64_vec()?;
            let inverted = match (min_val, max_val) {
                (Some(lo), Some(hi)) => lo > hi,
                _ => false,
            };
            let dx: Vec<f64> = g
                .into_iter()
                .zip(x)
                .map(|(gi, xi)| {
                    if inverted {
                        0.0
                    } else {
                        let ge_min = min_val.is_none_or(|lo| xi >= lo);
                        let le_max = max_val.is_none_or(|hi| xi <= hi);
                        if ge_min && le_max { gi } else { 0.0 }
                    }
                })
                .collect();
            Ok(vec![Some(from_f64_with_dtype(
                dx,
                grad_out.shape.clone(),
                grad_out.dtype,
            )?)])
        }

        BackwardOp::Relu => {
            let y = saved[0].tensor.to_f64_vec()?;
            let g = grad_out.to_f64_vec()?;
            let dx: Vec<f64> = g
                .into_iter()
                .zip(y)
                .map(|(gi, yi)| if yi > 0.0 { gi } else { 0.0 })
                .collect();
            Ok(vec![Some(from_f64_with_dtype(
                dx,
                grad_out.shape.clone(),
                grad_out.dtype,
            )?)])
        }

        BackwardOp::Tanh => {
            let y = &saved[0].tensor;
            let one = full(Vec::new(), 1.0, grad_out.dtype, false)?;
            let (yy_d, yy_s) = binary_compute_raw(y, y, BinaryKind::Mul, 1.0, grad_out.dtype)?;
            let yy = TensorInner::new_contiguous(yy_d, yy_s, false)?;
            let (om_d, om_s) = binary_compute_raw(&one, &yy, BinaryKind::Sub, 1.0, grad_out.dtype)?;
            let om = TensorInner::new_contiguous(om_d, om_s, false)?;
            let (dx_d, dx_s) =
                binary_compute_raw(grad_out, &om, BinaryKind::Mul, 1.0, grad_out.dtype)?;
            Ok(vec![Some(TensorInner::new_contiguous(dx_d, dx_s, false)?)])
        }

        BackwardOp::Sigmoid => {
            let y = &saved[0].tensor;
            let one = full(Vec::new(), 1.0, grad_out.dtype, false)?;
            let (om_d, om_s) = binary_compute_raw(&one, y, BinaryKind::Sub, 1.0, grad_out.dtype)?;
            let om = TensorInner::new_contiguous(om_d, om_s, false)?;
            let (dy_d, dy_s) = binary_compute_raw(y, &om, BinaryKind::Mul, 1.0, grad_out.dtype)?;
            let dy = TensorInner::new_contiguous(dy_d, dy_s, false)?;
            let (dx_d, dx_s) =
                binary_compute_raw(grad_out, &dy, BinaryKind::Mul, 1.0, grad_out.dtype)?;
            Ok(vec![Some(TensorInner::new_contiguous(dx_d, dx_s, false)?)])
        }

        BackwardOp::Gelu { approximate_tanh } => {
            let x = saved[0].tensor.to_f64_vec()?;
            let g = grad_out.to_f64_vec()?;
            let dx: Vec<f64> = if *approximate_tanh {
                const K: f64 = 0.797_884_560_802_865_4; // sqrt(2/pi)
                const C: f64 = 0.044_715;
                g.into_iter()
                    .zip(x)
                    .map(|(gi, xi)| {
                        let x2 = xi * xi;
                        let u = K * (xi + C * x2 * xi);
                        let t = u.tanh();
                        let sech2 = 1.0 - t * t;
                        let du = K * (1.0 + 3.0 * C * x2);
                        gi * (0.5 * (1.0 + t) + 0.5 * xi * sech2 * du)
                    })
                    .collect()
            } else {
                const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
                g.into_iter()
                    .zip(x)
                    .map(|(gi, xi)| {
                        let cdf = 0.5 * (1.0 + libm::erf(xi * std::f64::consts::FRAC_1_SQRT_2));
                        let pdf = INV_SQRT_2PI * (-0.5 * xi * xi).exp();
                        gi * (cdf + xi * pdf)
                    })
                    .collect()
            };
            Ok(vec![Some(from_f64_with_dtype(
                dx,
                grad_out.shape.clone(),
                grad_out.dtype,
            )?)])
        }

        BackwardOp::MatMul {
            lhs_shape,
            rhs_shape,
            lhs_dtype,
            rhs_dtype,
        } => {
            let lhs = &saved[0].tensor;
            let rhs = &saved[1].tensor;
            let dtype = grad_out.dtype;
            let a_ndim = lhs_shape.len();
            let b_ndim = rhs_shape.len();

            if a_ndim == 1 && b_ndim == 1 {
                let (da_d, da_s) = binary_compute_raw(grad_out, rhs, BinaryKind::Mul, 1.0, dtype)?;
                let (db_d, db_s) = binary_compute_raw(grad_out, lhs, BinaryKind::Mul, 1.0, dtype)?;
                return Ok(vec![
                    Some(TensorInner::new_contiguous(da_d, da_s, false)?),
                    Some(TensorInner::new_contiguous(db_d, db_s, false)?),
                ]);
            }

            // Expand 1D operands into 2D for unified batched matmul VJP
            let g_exp = if a_ndim == 1 {
                unsqueeze(grad_out, -2)?
            } else if b_ndim == 1 {
                unsqueeze(grad_out, -1)?
            } else {
                Arc::clone(grad_out)
            };
            let lhs_exp = if a_ndim == 1 {
                unsqueeze(lhs, 0)?
            } else {
                Arc::clone(lhs)
            };
            let rhs_exp = if b_ndim == 1 {
                unsqueeze(rhs, -1)?
            } else {
                Arc::clone(rhs)
            };

            let rhs_t = transpose(&rhs_exp, -2, -1)?;
            let lhs_t = transpose(&lhs_exp, -2, -1)?;

            let da_full = matmul_raw_no_grad(&g_exp, &rhs_t, dtype)?;
            let db_full = matmul_raw_no_grad(&lhs_t, &g_exp, dtype)?;

            let da_red = reduce_grad_to_shape(&da_full, &lhs_exp.shape, *lhs_dtype)?;
            let db_red = reduce_grad_to_shape(&db_full, &rhs_exp.shape, *rhs_dtype)?;

            let da = if a_ndim == 1 {
                squeeze(&da_red, Some(0))?
            } else {
                da_red
            };
            let db = if b_ndim == 1 {
                squeeze(&db_red, Some(-1))?
            } else {
                db_red
            };
            Ok(vec![Some(da), Some(db)])
        }

        BackwardOp::Addmm {
            input_shape,
            mat1_shape: _,
            mat2_shape: _,
            input_dtype,
            mat1_dtype,
            mat2_dtype,
            beta,
            alpha,
        } => {
            let mat1 = &saved[0].tensor;
            let mat2 = &saved[1].tensor;
            let dtype = grad_out.dtype;

            let beta_t = full(Vec::new(), *beta, dtype, false)?;
            let (di_d, di_s) = binary_compute_raw(grad_out, &beta_t, BinaryKind::Mul, 1.0, dtype)?;
            let di_full = TensorInner::new_contiguous(di_d, di_s, false)?;
            let d_input = reduce_grad_to_shape(&di_full, input_shape, *input_dtype)?;

            let alpha_g = if *alpha == 1.0 {
                Arc::clone(grad_out)
            } else {
                let a_t = full(Vec::new(), *alpha, dtype, false)?;
                let (d, s) = binary_compute_raw(grad_out, &a_t, BinaryKind::Mul, 1.0, dtype)?;
                TensorInner::new_contiguous(d, s, false)?
            };
            let mat2_t = transpose(mat2, 0, 1)?;
            let mat1_t = transpose(mat1, 0, 1)?;
            let d_mat1 = cast_no_grad(&matmul_raw_no_grad(&alpha_g, &mat2_t, dtype)?, *mat1_dtype)?;
            let d_mat2 = cast_no_grad(&matmul_raw_no_grad(&mat1_t, &alpha_g, dtype)?, *mat2_dtype)?;
            Ok(vec![Some(d_input), Some(d_mat1), Some(d_mat2)])
        }

        BackwardOp::Linear {
            input_shape,
            weight_shape,
            bias_shape,
            input_dtype,
        } => {
            let x = &saved[0].tensor;
            let w = &saved[1].tensor;
            let out_features = weight_shape[0];
            let in_features = weight_shape[1];
            let batch = checked_numel(&input_shape[..input_shape.len() - 1])?;

            let (dx, dw, db) = match input_dtype {
                DType::F64 => {
                    let dy_v = grad_out.to_f64_vec()?;
                    let x_v = x.to_f64_vec()?;
                    let w_v = w.to_f64_vec()?;
                    let (dx_v, dw_v, db_v) = ft_kernel_cpu::linear_backward_f64(
                        &dy_v,
                        &x_v,
                        &w_v,
                        batch,
                        in_features,
                        out_features,
                        bias_shape.is_some(),
                    );
                    inc_ft_kernel_cpu_calls();
                    let dx_t = TensorInner::new_contiguous(
                        StorageData::F64(dx_v),
                        input_shape.clone(),
                        false,
                    )?;
                    let dw_t = TensorInner::new_contiguous(
                        StorageData::F64(dw_v),
                        weight_shape.clone(),
                        false,
                    )?;
                    let db_t = match db_v {
                        Some(v) => Some(TensorInner::new_contiguous(
                            StorageData::F64(v),
                            vec![out_features],
                            false,
                        )?),
                        None => None,
                    };
                    (dx_t, dw_t, db_t)
                }
                DType::F32 | DType::F16 | DType::BF16 => {
                    let dy_v = grad_out.to_f32_vec()?;
                    let x_v = x.to_f32_vec()?;
                    let w_v = w.to_f32_vec()?;
                    // dx = dy @ weight
                    let dx_v = matmul_2d_f32(&dy_v, &w_v, batch, out_features, in_features)?;
                    // dweight = dy^T @ x
                    let mut dy_t = vec![0.0f32; out_features * batch];
                    for b in 0..batch {
                        for o in 0..out_features {
                            dy_t[o * batch + b] = dy_v[b * out_features + o];
                        }
                    }
                    let dw_v = matmul_2d_f32(&dy_t, &x_v, out_features, batch, in_features)?;
                    let db_t = if bias_shape.is_some() {
                        let dy_meta = TensorMeta::from_shape(
                            vec![batch, out_features],
                            DType::F32,
                            Device::Cpu,
                        );
                        let db_v =
                            ft_kernel_cpu::sum_dim_tensor_contiguous_f32(&dy_v, &dy_meta, 0)?;
                        inc_ft_kernel_cpu_calls();
                        Some(from_f32_with_dtype(db_v, vec![out_features], *input_dtype)?)
                    } else {
                        None
                    };
                    (
                        from_f32_with_dtype(dx_v, input_shape.clone(), *input_dtype)?,
                        from_f32_with_dtype(dw_v, weight_shape.clone(), *input_dtype)?,
                        db_t,
                    )
                }
                _ => unreachable!(),
            };

            let mut out = vec![Some(dx), Some(dw)];
            if bias_shape.is_some() {
                out.push(db);
            }
            Ok(out)
        }

        BackwardOp::Sum {
            input_shape,
            dims,
            keepdim,
            input_dtype,
        } => {
            let expanded = expand_reduced_grad(grad_out, input_shape, dims.as_deref(), *keepdim)?;
            let dx = cast_no_grad(&expanded, *input_dtype)?;
            Ok(vec![Some(dx)])
        }

        BackwardOp::Mean {
            input_shape,
            dims,
            keepdim,
            count,
            input_dtype,
        } => {
            let expanded = expand_reduced_grad(grad_out, input_shape, dims.as_deref(), *keepdim)?;
            let inv = if *count == 0 {
                f64::NAN
            } else {
                1.0 / (*count as f64)
            };
            let scale = full(Vec::new(), inv, expanded.dtype, false)?;
            let (d, s) =
                binary_compute_raw(&expanded, &scale, BinaryKind::Mul, 1.0, expanded.dtype)?;
            let scaled = TensorInner::new_contiguous(d, s, false)?;
            let dx = cast_no_grad(&scaled, *input_dtype)?;
            Ok(vec![Some(dx)])
        }

        BackwardOp::Softmax { dim } => {
            let y = &saved[0].tensor;
            let (gy_d, gy_s) = binary_compute_raw(grad_out, y, BinaryKind::Mul, 1.0, y.dtype)?;
            let gy = TensorInner::new_contiguous(gy_d, gy_s, false)?;
            let sum_gy = sum(&gy, Some(&[*dim as isize]), true, Some(y.dtype))?;
            let (diff_d, diff_s) =
                binary_compute_raw(grad_out, &sum_gy, BinaryKind::Sub, 1.0, y.dtype)?;
            let diff = TensorInner::new_contiguous(diff_d, diff_s, false)?;
            let (dx_d, dx_s) = binary_compute_raw(y, &diff, BinaryKind::Mul, 1.0, y.dtype)?;
            Ok(vec![Some(TensorInner::new_contiguous(dx_d, dx_s, false)?)])
        }

        BackwardOp::LogSoftmax { dim } => {
            let y = &saved[0].tensor;
            let probs = unary_op(y, UnaryKind::Exp)?;
            let sum_g = sum(grad_out, Some(&[*dim as isize]), true, Some(y.dtype))?;
            let (p_d, p_s) = binary_compute_raw(&probs, &sum_g, BinaryKind::Mul, 1.0, y.dtype)?;
            let p_sum = TensorInner::new_contiguous(p_d, p_s, false)?;
            let (dx_d, dx_s) = binary_compute_raw(grad_out, &p_sum, BinaryKind::Sub, 1.0, y.dtype)?;
            Ok(vec![Some(TensorInner::new_contiguous(dx_d, dx_s, false)?)])
        }

        BackwardOp::LayerNorm {
            normalized_shape,
            eps,
            has_weight,
            has_bias,
        } => {
            let x = &saved[0].tensor;
            let ndim = x.shape.len();
            let norm_ndim = normalized_shape.len();
            let batch = checked_numel(&x.shape[..ndim - norm_ndim])?;
            let norm_size = checked_numel(normalized_shape)?;

            let (dx, dw, db) = match x.dtype {
                DType::F64 => {
                    let dy_v = grad_out.to_f64_vec()?;
                    let x_v = x.to_f64_vec()?;
                    let w_v = if *has_weight {
                        saved[1].tensor.to_f64_vec()?
                    } else {
                        vec![1.0f64; norm_size]
                    };
                    let (dx_v, dw_v, db_v) = ft_kernel_cpu::layer_norm_backward_f64(
                        &dy_v, &x_v, &w_v, batch, norm_size, *eps,
                    );
                    inc_ft_kernel_cpu_calls();
                    (
                        TensorInner::new_contiguous(
                            StorageData::F64(dx_v),
                            x.shape.clone(),
                            false,
                        )?,
                        TensorInner::new_contiguous(
                            StorageData::F64(dw_v),
                            normalized_shape.clone(),
                            false,
                        )?,
                        TensorInner::new_contiguous(
                            StorageData::F64(db_v),
                            normalized_shape.clone(),
                            false,
                        )?,
                    )
                }
                DType::F32 | DType::F16 | DType::BF16 => {
                    let dy_v = grad_out.to_f32_vec()?;
                    let x_v = x.to_f32_vec()?;
                    let w_v = if *has_weight {
                        saved[1].tensor.to_f32_vec()?
                    } else {
                        vec![1.0f32; norm_size]
                    };
                    let (dx_v, dw_v, db_v) = ft_kernel_cpu::layer_norm_backward_f32(
                        &dy_v,
                        &x_v,
                        &w_v,
                        batch,
                        norm_size,
                        *eps as f32,
                    );
                    inc_ft_kernel_cpu_calls();
                    (
                        from_f32_with_dtype(dx_v, x.shape.clone(), x.dtype)?,
                        from_f32_with_dtype(dw_v, normalized_shape.clone(), x.dtype)?,
                        from_f32_with_dtype(db_v, normalized_shape.clone(), x.dtype)?,
                    )
                }
                _ => unreachable!(),
            };

            let mut out = vec![Some(dx)];
            if *has_weight {
                out.push(Some(dw));
            }
            if *has_bias {
                out.push(Some(db));
            }
            Ok(out)
        }

        BackwardOp::MseLoss {
            input_shape,
            target_shape,
            input_dtype,
            target_dtype,
            reduction,
        } => {
            let inp = &saved[0].tensor;
            let tgt = &saved[1].tensor;
            let b_shape = ft_kernel_cpu::compute_broadcast_shape(input_shape, target_shape)?;
            let b_numel = checked_numel(&b_shape)?;
            let (diff_d, _) = binary_compute_raw(inp, tgt, BinaryKind::Sub, 1.0, grad_out.dtype)?;
            let diff = TensorInner::new_contiguous(diff_d, b_shape.clone(), false)?;
            let scale_val = match reduction.as_str() {
                "mean" => 2.0 / (b_numel.max(1) as f64),
                _ => 2.0,
            };
            let scale_t = full(Vec::new(), scale_val, grad_out.dtype, false)?;
            let (sdiff_d, sdiff_s) =
                binary_compute_raw(&diff, &scale_t, BinaryKind::Mul, 1.0, grad_out.dtype)?;
            let sdiff = TensorInner::new_contiguous(sdiff_d, sdiff_s, false)?;
            let (full_dx_d, full_dx_s) =
                binary_compute_raw(&sdiff, grad_out, BinaryKind::Mul, 1.0, grad_out.dtype)?;
            let full_dx = TensorInner::new_contiguous(full_dx_d, full_dx_s, false)?;
            let full_dt = unary_op(&full_dx, UnaryKind::Neg)?;
            Ok(vec![
                if input_dtype.is_floating_point() {
                    Some(reduce_grad_to_shape(&full_dx, input_shape, *input_dtype)?)
                } else {
                    None
                },
                if target_dtype.is_floating_point() {
                    Some(reduce_grad_to_shape(&full_dt, target_shape, *target_dtype)?)
                } else {
                    None
                },
            ])
        }

        BackwardOp::CrossEntropy {
            input_shape,
            classes,
            target_indices,
            keep_mask,
            class_weights,
            reduction,
            label_smoothing,
        } => {
            let logits_t = &saved[0].tensor;
            let is_1d = input_shape.len() == 1;
            let batch = if is_1d { 1 } else { input_shape[0] };

            if let (Some(indices), Some(keep)) = (target_indices, keep_mask) {
                let has_ignored = keep.contains(&0.0);
                let use_fast = !has_ignored && class_weights.is_none() && *label_smoothing == 0.0;

                // Per-row upstream dloss
                let dloss_f64: Vec<f64> = match reduction.as_str() {
                    "none" => grad_out.to_f64_vec()?,
                    "sum" => vec![grad_out.to_f64_vec()?[0]; batch],
                    "mean" => {
                        let g0 = grad_out.to_f64_vec()?[0];
                        let denom: f64 = (0..batch)
                            .map(|i| {
                                if keep[i] == 0.0 {
                                    0.0
                                } else {
                                    class_weights.as_ref().map_or(1.0, |w| w[indices[i]])
                                }
                            })
                            .sum();
                        if denom == 0.0 {
                            vec![0.0; batch]
                        } else {
                            vec![g0 / denom; batch]
                        }
                    }
                    _ => unreachable!(),
                };

                if use_fast {
                    let dx = match logits_t.dtype {
                        DType::F64 => {
                            let lv = logits_t.to_f64_vec()?;
                            let grad = ft_kernel_cpu::cross_entropy_backward_f64(
                                &lv, indices, &dloss_f64, batch, *classes,
                            );
                            inc_ft_kernel_cpu_calls();
                            TensorInner::new_contiguous(
                                StorageData::F64(grad),
                                input_shape.clone(),
                                false,
                            )?
                        }
                        DType::F32 | DType::F16 | DType::BF16 => {
                            let lv = logits_t.to_f32_vec()?;
                            let dl32: Vec<f32> = dloss_f64.into_iter().map(|v| v as f32).collect();
                            let grad = ft_kernel_cpu::cross_entropy_backward_f32(
                                &lv, indices, &dl32, batch, *classes,
                            );
                            inc_ft_kernel_cpu_calls();
                            from_f32_with_dtype(grad, input_shape.clone(), logits_t.dtype)?
                        }
                        _ => unreachable!(),
                    };
                    return Ok(vec![Some(dx)]);
                }

                // General weighted / ignored / label-smoothed backward via ft_kernel_cpu softmax
                let lv = logits_t.to_f64_vec()?;
                let meta = TensorMeta::from_shape(vec![batch, *classes], DType::F64, Device::Cpu);
                let probs = ft_kernel_cpu::softmax_dim_tensor_contiguous_f64(&lv, &meta, 1)?;
                inc_ft_kernel_cpu_calls();
                let mut dlogits = vec![0.0f64; batch * classes];
                let eps_s = *label_smoothing;
                let inv_c = 1.0 / (*classes as f64);
                for i in 0..batch {
                    if keep[i] == 0.0 {
                        continue;
                    }
                    let tgt = indices[i];
                    let w_tgt = class_weights.as_ref().map_or(1.0, |w| w[tgt]);
                    let w_sum: f64 = (0..*classes)
                        .map(|c| {
                            let p_target =
                                (if c == tgt { 1.0 - eps_s } else { 0.0 }) + eps_s * inv_c;
                            let wc = class_weights.as_ref().map_or(1.0, |w| w[c]);
                            p_target * wc
                        })
                        .sum();
                    let _ = w_tgt;
                    for c in 0..*classes {
                        let p_target = (if c == tgt { 1.0 - eps_s } else { 0.0 }) + eps_s * inv_c;
                        let wc = class_weights.as_ref().map_or(1.0, |w| w[c]);
                        let pc = probs[i * classes + c];
                        dlogits[i * classes + c] = dloss_f64[i] * (w_sum * pc - p_target * wc);
                    }
                }
                return Ok(vec![Some(from_f64_with_dtype(
                    dlogits,
                    input_shape.clone(),
                    logits_t.dtype,
                )?)]);
            }

            // Soft probability targets
            let target_t = &saved[1].tensor;
            let lv = logits_t.to_f64_vec()?;
            let tv = target_t.to_f64_vec()?;
            let meta = TensorMeta::from_shape(vec![batch, *classes], DType::F64, Device::Cpu);
            let probs = ft_kernel_cpu::softmax_dim_tensor_contiguous_f64(&lv, &meta, 1)?;
            let log_probs = ft_kernel_cpu::log_softmax_dim_tensor_contiguous_f64(&lv, &meta, 1)?;
            inc_ft_kernel_cpu_calls();
            let dloss_f64: Vec<f64> = match reduction.as_str() {
                "none" => grad_out.to_f64_vec()?,
                "sum" => vec![grad_out.to_f64_vec()?[0]; batch],
                "mean" => vec![grad_out.to_f64_vec()?[0] / (batch as f64); batch],
                _ => unreachable!(),
            };
            let eps_s = *label_smoothing;
            let inv_c = 1.0 / (*classes as f64);
            let mut dlogits = vec![0.0f64; batch * classes];
            let mut dtarget = vec![0.0f64; batch * classes];
            for i in 0..batch {
                let mut w_sum = 0.0f64;
                for c in 0..*classes {
                    let p_eff = tv[i * classes + c] * (1.0 - eps_s) + eps_s * inv_c;
                    let wc = class_weights.as_ref().map_or(1.0, |w| w[c]);
                    w_sum += p_eff * wc;
                }
                for c in 0..*classes {
                    let p_eff = tv[i * classes + c] * (1.0 - eps_s) + eps_s * inv_c;
                    let wc = class_weights.as_ref().map_or(1.0, |w| w[c]);
                    dlogits[i * classes + c] =
                        dloss_f64[i] * (w_sum * probs[i * classes + c] - p_eff * wc);
                    dtarget[i * classes + c] =
                        -dloss_f64[i] * (1.0 - eps_s) * wc * log_probs[i * classes + c];
                }
            }
            Ok(vec![
                Some(from_f64_with_dtype(
                    dlogits,
                    input_shape.clone(),
                    logits_t.dtype,
                )?),
                Some(from_f64_with_dtype(
                    dtarget,
                    target_t.shape.clone(),
                    target_t.dtype,
                )?),
            ])
        }

        BackwardOp::Cat {
            dim,
            sizes,
            input_dtypes,
        } => {
            let mut offset = 0usize;
            let mut out = Vec::with_capacity(sizes.len());
            for (&sz, &dt) in sizes.iter().zip(input_dtypes.iter()) {
                if dt.is_floating_point() {
                    let slice = narrow(grad_out, *dim as isize, offset as isize, sz as isize)?;
                    out.push(Some(cast_no_grad(&slice, dt)?));
                } else {
                    out.push(None);
                }
                offset += sz;
            }
            Ok(out)
        }

        BackwardOp::Stack { dim, input_dtypes } => {
            let mut out = Vec::with_capacity(input_dtypes.len());
            for (i, &dt) in input_dtypes.iter().enumerate() {
                if dt.is_floating_point() {
                    let narrowed = narrow(grad_out, *dim as isize, i as isize, 1)?;
                    let squeezed = squeeze(&narrowed, Some(*dim as isize))?;
                    out.push(Some(cast_no_grad(&squeezed, dt)?));
                } else {
                    out.push(None);
                }
            }
            Ok(out)
        }

        BackwardOp::View { input_shape } | BackwardOp::Squeeze { input_shape } => {
            let req: Vec<isize> = input_shape.iter().map(|&d| d as isize).collect();
            Ok(vec![Some(reshape(grad_out, &req)?)])
        }

        BackwardOp::Transpose { dim0, dim1 } => Ok(vec![Some(transpose(
            grad_out,
            *dim0 as isize,
            *dim1 as isize,
        )?)]),

        BackwardOp::Permute { dims } => {
            let mut inv = vec![0isize; dims.len()];
            for (out_i, &in_i) in dims.iter().enumerate() {
                inv[in_i] = out_i as isize;
            }
            Ok(vec![Some(permute(grad_out, &inv)?)])
        }

        BackwardOp::Narrow {
            input_shape,
            dim,
            start,
        } => {
            let mut acc = vec![0.0f64; checked_numel(input_shape)?];
            let g = grad_out.to_f64_vec()?;
            let in_strides = contiguous_strides(input_shape);
            let mut view_offset = start * in_strides[*dim];
            let _ = &mut view_offset;
            for_each_storage_index(&grad_out.shape, &in_strides, view_offset, |i, dst_idx| {
                acc[dst_idx] += g[i];
            });
            Ok(vec![Some(from_f64_with_dtype(
                acc,
                input_shape.clone(),
                grad_out.dtype,
            )?)])
        }

        BackwardOp::Slice { input_shape, steps } => {
            let in_strides = contiguous_strides(input_shape);
            let mut view_shape = Vec::new();
            let mut view_strides = Vec::new();
            let mut view_offset = 0usize;
            let mut src_dim = 0usize;
            for step in steps {
                match step {
                    SliceStep::NewAxis => {
                        view_shape.push(1);
                        view_strides.push(0);
                    }
                    SliceStep::Int(idx) => {
                        view_offset += idx * in_strides[src_dim];
                        src_dim += 1;
                    }
                    SliceStep::Range { start, step, len } => {
                        if *len > 0 {
                            view_offset += start * in_strides[src_dim];
                        }
                        view_shape.push(*len);
                        view_strides.push(in_strides[src_dim] * step);
                        src_dim += 1;
                    }
                }
            }
            while src_dim < input_shape.len() {
                view_shape.push(input_shape[src_dim]);
                view_strides.push(in_strides[src_dim]);
                src_dim += 1;
            }
            let mut acc = vec![0.0f64; checked_numel(input_shape)?];
            let g = grad_out.to_f64_vec()?;
            for_each_storage_index(&view_shape, &view_strides, view_offset, |i, dst_idx| {
                acc[dst_idx] += g[i];
            });
            Ok(vec![Some(from_f64_with_dtype(
                acc,
                input_shape.clone(),
                grad_out.dtype,
            )?)])
        }

        BackwardOp::AsStrided {
            input_shape,
            input_strides,
            input_offset,
            view_shape,
            view_strides,
            view_offset,
            storage_len,
        } => {
            let mut storage_acc = vec![0.0f64; *storage_len];
            let g = grad_out.to_f64_vec()?;
            for_each_storage_index(view_shape, view_strides, *view_offset, |i, s_idx| {
                if s_idx < storage_acc.len() {
                    storage_acc[s_idx] += g[i];
                }
            });
            let mut dx = vec![0.0f64; checked_numel(input_shape)?];
            for_each_storage_index(input_shape, input_strides, *input_offset, |i, s_idx| {
                if s_idx < storage_acc.len() {
                    dx[i] = storage_acc[s_idx];
                }
            });
            Ok(vec![Some(from_f64_with_dtype(
                dx,
                input_shape.clone(),
                grad_out.dtype,
            )?)])
        }

        BackwardOp::Unsqueeze { dim } => Ok(vec![Some(squeeze(grad_out, Some(*dim as isize))?)]),

        BackwardOp::Expand { input_shape } => Ok(vec![Some(reduce_grad_to_shape(
            grad_out,
            input_shape,
            grad_out.dtype,
        )?)]),

        BackwardOp::Identity => Ok(vec![Some(Arc::clone(grad_out))]),

        BackwardOp::ToDType { input_dtype } => {
            if input_dtype.is_floating_point() {
                Ok(vec![Some(cast_no_grad(grad_out, *input_dtype)?)])
            } else {
                Ok(vec![None])
            }
        }

        BackwardOp::Zero => Ok(vec![Some(zeros_like_no_grad(grad_out)?)]),

        BackwardOp::CopyFrom {
            src_shape,
            src_dtype,
        } => {
            let d_target = zeros_like_no_grad(grad_out)?;
            let d_src = if src_dtype.is_floating_point() {
                Some(reduce_grad_to_shape(grad_out, src_shape, *src_dtype)?)
            } else {
                None
            };
            Ok(vec![Some(d_target), d_src])
        }
    }
}

fn expand_reduced_grad(
    grad_out: &Arc<TensorInner>,
    input_shape: &[usize],
    dims: Option<&[usize]>,
    keepdim: bool,
) -> FtPyResult<Arc<TensorInner>> {
    let shaped = if keepdim {
        Arc::clone(grad_out)
    } else if let Some(reduced) = dims {
        let mut target = grad_out.shape.clone();
        for &d in reduced {
            target.insert(d, 1);
        }
        let req: Vec<isize> = target.iter().map(|&v| v as isize).collect();
        reshape(grad_out, &req)?
    } else {
        let req = vec![1isize; input_shape.len()];
        reshape(grad_out, &req)?
    };
    let expand_req: Vec<isize> = input_shape.iter().map(|&v| v as isize).collect();
    let expanded = expand(&shaped, &expand_req)?;
    contiguous(&expanded)
}
