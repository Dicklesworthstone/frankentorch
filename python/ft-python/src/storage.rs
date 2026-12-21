#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use ft_core::{BFloat16, DType, Device, Float16, TensorMeta, contiguous_strides};

use crate::error::{FtPyError, FtPyResult};

static NEXT_STORAGE_ID: AtomicU64 = AtomicU64::new(1);

/// Concrete typed buffer stored inside a shared Rust-owned storage block.
#[derive(Debug, Clone)]
pub enum StorageData {
    F32(Vec<f32>),
    F64(Vec<f64>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    Bool(Vec<bool>),
    F16(Vec<Float16>),
    BF16(Vec<BFloat16>),
}

impl StorageData {
    #[must_use]
    pub fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::F64(_) => DType::F64,
            Self::I32(_) => DType::I32,
            Self::I64(_) => DType::I64,
            Self::Bool(_) => DType::Bool,
            Self::F16(_) => DType::F16,
            Self::BF16(_) => DType::BF16,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::F16(v) => v.len(),
            Self::BF16(v) => v.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn data_ptr(&self) -> usize {
        if self.is_empty() {
            return 0;
        }
        match self {
            Self::F32(v) => v.as_ptr() as usize,
            Self::F64(v) => v.as_ptr() as usize,
            Self::I32(v) => v.as_ptr() as usize,
            Self::I64(v) => v.as_ptr() as usize,
            Self::Bool(v) => v.as_ptr() as usize,
            Self::F16(v) => v.as_ptr() as usize,
            Self::BF16(v) => v.as_ptr() as usize,
        }
    }

    #[must_use]
    pub fn nbytes(&self) -> usize {
        self.len() * self.dtype().element_size()
    }

    #[must_use]
    pub fn zeros(dtype: DType, len: usize) -> Option<Self> {
        match dtype {
            DType::F32 => Some(Self::F32(vec![0.0; len])),
            DType::F64 => Some(Self::F64(vec![0.0; len])),
            DType::I32 => Some(Self::I32(vec![0; len])),
            DType::I64 => Some(Self::I64(vec![0; len])),
            DType::Bool => Some(Self::Bool(vec![false; len])),
            DType::F16 => Some(Self::F16(vec![Float16::from_f32(0.0); len])),
            DType::BF16 => Some(Self::BF16(vec![BFloat16::from_f32(0.0); len])),
            _ => None,
        }
    }

    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn get_as_f64(&self, idx: usize) -> f64 {
        match self {
            Self::F32(v) => f64::from(v[idx]),
            Self::F64(v) => v[idx],
            Self::I32(v) => f64::from(v[idx]),
            Self::I64(v) => v[idx] as f64,
            Self::Bool(v) => {
                if v[idx] {
                    1.0
                } else {
                    0.0
                }
            }
            Self::F16(v) => f64::from(v[idx].to_f32()),
            Self::BF16(v) => f64::from(v[idx].to_f32()),
        }
    }

    #[must_use]
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn get_as_f32(&self, idx: usize) -> f32 {
        match self {
            Self::F32(v) => v[idx],
            Self::F64(v) => v[idx] as f32,
            Self::I32(v) => v[idx] as f32,
            Self::I64(v) => v[idx] as f32,
            Self::Bool(v) => {
                if v[idx] {
                    1.0
                } else {
                    0.0
                }
            }
            Self::F16(v) => v[idx].to_f32(),
            Self::BF16(v) => v[idx].to_f32(),
        }
    }

    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn get_as_i64(&self, idx: usize) -> i64 {
        match self {
            Self::F32(v) => v[idx] as i64,
            Self::F64(v) => v[idx] as i64,
            Self::I32(v) => i64::from(v[idx]),
            Self::I64(v) => v[idx],
            Self::Bool(v) => i64::from(v[idx]),
            Self::F16(v) => v[idx].to_f32() as i64,
            Self::BF16(v) => v[idx].to_f32() as i64,
        }
    }

    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn get_as_i32(&self, idx: usize) -> i32 {
        match self {
            Self::F32(v) => v[idx] as i32,
            Self::F64(v) => v[idx] as i32,
            Self::I32(v) => v[idx],
            Self::I64(v) => v[idx] as i32,
            Self::Bool(v) => i32::from(v[idx]),
            Self::F16(v) => v[idx].to_f32() as i32,
            Self::BF16(v) => v[idx].to_f32() as i32,
        }
    }

    #[must_use]
    pub fn get_as_bool(&self, idx: usize) -> bool {
        match self {
            Self::F32(v) => v[idx] != 0.0,
            Self::F64(v) => v[idx] != 0.0,
            Self::I32(v) => v[idx] != 0,
            Self::I64(v) => v[idx] != 0,
            Self::Bool(v) => v[idx],
            Self::F16(v) => v[idx].to_f32() != 0.0,
            Self::BF16(v) => v[idx].to_f32() != 0.0,
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    pub fn set_from_f64(&mut self, idx: usize, val: f64) {
        match self {
            Self::F32(v) => v[idx] = val as f32,
            Self::F64(v) => v[idx] = val,
            Self::I32(v) => v[idx] = val as i32,
            Self::I64(v) => v[idx] = val as i64,
            Self::Bool(v) => v[idx] = val != 0.0,
            Self::F16(v) => v[idx] = Float16::from_f32(val as f32),
            Self::BF16(v) => v[idx] = BFloat16::from_f32(val as f32),
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    pub fn set_from_f32(&mut self, idx: usize, val: f32) {
        match self {
            Self::F32(v) => v[idx] = val,
            Self::F64(v) => v[idx] = f64::from(val),
            Self::I32(v) => v[idx] = val as i32,
            Self::I64(v) => v[idx] = val as i64,
            Self::Bool(v) => v[idx] = val != 0.0,
            Self::F16(v) => v[idx] = Float16::from_f32(val),
            Self::BF16(v) => v[idx] = BFloat16::from_f32(val),
        }
    }

    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn set_from_i64(&mut self, idx: usize, val: i64) {
        match self {
            Self::F32(v) => v[idx] = val as f32,
            Self::F64(v) => v[idx] = val as f64,
            Self::I32(v) => v[idx] = val as i32,
            Self::I64(v) => v[idx] = val,
            Self::Bool(v) => v[idx] = val != 0,
            Self::F16(v) => v[idx] = Float16::from_f32(val as f32),
            Self::BF16(v) => v[idx] = BFloat16::from_f32(val as f32),
        }
    }

    pub fn set_from_bool(&mut self, idx: usize, val: bool) {
        match self {
            Self::F32(v) => v[idx] = if val { 1.0 } else { 0.0 },
            Self::F64(v) => v[idx] = if val { 1.0 } else { 0.0 },
            Self::I32(v) => v[idx] = i32::from(val),
            Self::I64(v) => v[idx] = i64::from(val),
            Self::Bool(v) => v[idx] = val,
            Self::F16(v) => v[idx] = Float16::from_f32(if val { 1.0 } else { 0.0 }),
            Self::BF16(v) => v[idx] = BFloat16::from_f32(if val { 1.0 } else { 0.0 }),
        }
    }

    #[must_use]
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn cast_to(&self, target: DType) -> Option<Self> {
        if self.dtype() == target {
            return Some(self.clone());
        }
        let n = self.len();
        match target {
            DType::F32 => Some(Self::F32((0..n).map(|i| self.get_as_f32(i)).collect())),
            DType::F64 => Some(Self::F64((0..n).map(|i| self.get_as_f64(i)).collect())),
            DType::I32 => Some(Self::I32((0..n).map(|i| self.get_as_i32(i)).collect())),
            DType::I64 => Some(Self::I64((0..n).map(|i| self.get_as_i64(i)).collect())),
            DType::Bool => Some(Self::Bool((0..n).map(|i| self.get_as_bool(i)).collect())),
            DType::F16 => Some(Self::F16(
                (0..n)
                    .map(|i| Float16::from_f32(self.get_as_f32(i)))
                    .collect(),
            )),
            DType::BF16 => Some(Self::BF16(
                (0..n)
                    .map(|i| BFloat16::from_f32(self.get_as_f32(i)))
                    .collect(),
            )),
            _ => None,
        }
    }
}

/// Rust-owned shared storage with stable ID and monotonic mutation version counter.
#[derive(Debug)]
pub struct SharedStorage {
    pub id: u64,
    pub version: u64,
    pub data: StorageData,
}

impl SharedStorage {
    #[must_use]
    pub fn new(data: StorageData) -> Arc<RwLock<Self>> {
        let id = NEXT_STORAGE_ID.fetch_add(1, Ordering::Relaxed);
        Arc::new(RwLock::new(Self {
            id,
            version: 0,
            data,
        }))
    }

    pub fn bump_version(&mut self) -> FtPyResult<u64> {
        self.version = self
            .version
            .checked_add(1)
            .ok_or_else(|| FtPyError::runtime("tensor storage version counter overflow"))?;
        Ok(self.version)
    }
}

/// Checked shape numel calculation.
pub fn checked_numel(shape: &[usize]) -> FtPyResult<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    let mut prod = 1usize;
    for &d in shape {
        prod = prod
            .checked_mul(d)
            .ok_or_else(|| FtPyError::runtime(format!("shape volume overflow for {shape:?}")))?;
    }
    Ok(prod)
}

/// Validate that `(shape, strides, storage_offset)` stays within `storage_len` and
/// satisfies `ft_core::TensorMeta` invariants.
pub fn validate_view_bounds(
    shape: &[usize],
    strides: &[usize],
    storage_offset: usize,
    dtype: DType,
    storage_len: usize,
) -> FtPyResult<TensorMeta> {
    let meta = TensorMeta::from_shape_and_strides(
        shape.to_vec(),
        strides.to_vec(),
        storage_offset,
        dtype,
        Device::Cpu,
    )?;
    let numel = checked_numel(shape)?;
    if numel == 0 {
        // PyTorch allows zero-element views as long as storage_offset <= storage_len.
        if storage_offset > storage_len {
            return Err(FtPyError::runtime(format!(
                "setStorage: storage offset {storage_offset} is out of bounds for storage of size {storage_len}"
            )));
        }
        return Ok(meta);
    }
    let mut max_offset = storage_offset;
    for (&s, &st) in shape.iter().zip(strides.iter()) {
        if s > 1 {
            let span = (s - 1)
                .checked_mul(st)
                .ok_or_else(|| FtPyError::runtime("stride arithmetic overflow"))?;
            max_offset = max_offset
                .checked_add(span)
                .ok_or_else(|| FtPyError::runtime("storage offset arithmetic overflow"))?;
        }
    }
    let required = max_offset
        .checked_add(1)
        .ok_or_else(|| FtPyError::runtime("storage size arithmetic overflow"))?;
    if required > storage_len {
        return Err(FtPyError::runtime(format!(
            "setStorage: sizes {shape:?}, strides {strides:?}, storage offset {storage_offset}, and itemsize {} requiring a storage size of {} are out of bounds for storage of size {}",
            dtype.element_size(),
            required * dtype.element_size(),
            storage_len * dtype.element_size(),
        )));
    }
    Ok(meta)
}

/// Check contiguity using `ft_core::TensorMeta::is_contiguous`.
#[must_use]
pub fn is_view_contiguous(
    shape: &[usize],
    strides: &[usize],
    storage_offset: usize,
    dtype: DType,
) -> bool {
    TensorMeta::from_shape_and_strides(
        shape.to_vec(),
        strides.to_vec(),
        storage_offset,
        dtype,
        Device::Cpu,
    )
    .is_ok_and(|meta| meta.is_contiguous())
}

/// Detect whether two distinct logical coordinates of `(shape, strides)` map to the
/// same backing storage index.
///
/// Rejects both zero-stride broadcast views (e.g., `expand`) and general overlapping
/// `as_strided` views (e.g., shape `(3, 3)` with strides `(1, 1)`), while allowing
/// non-overlapping strided views (e.g., transpose, slice, stepped slice, `(2, 2)`
/// with strides `(2, 3)`).
#[must_use]
pub fn has_internal_overlap(shape: &[usize], strides: &[usize]) -> bool {
    let numel = match checked_numel(shape) {
        Ok(n) => n,
        Err(_) => return true,
    };
    if numel <= 1 {
        return false;
    }

    let mut active: Vec<(usize, usize)> = shape
        .iter()
        .copied()
        .zip(strides.iter().copied())
        .filter(|&(size, _)| size > 1)
        .collect();

    if active.iter().any(|&(_, stride)| stride == 0) {
        return true;
    }

    active.sort_unstable_by_key(|&(_, stride)| stride);

    // Sufficient condition for strict non-overlap: each sorted dimension's stride
    // exceeds the maximum span reachable by all smaller-stride dimensions.
    let mut max_span = 0usize;
    let mut strictly_disjoint = true;
    for &(size, stride) in &active {
        if stride <= max_span {
            strictly_disjoint = false;
            break;
        }
        let Some(span) = (size - 1).checked_mul(stride) else {
            return true;
        };
        let Some(next_max) = max_span.checked_add(span) else {
            return true;
        };
        max_span = next_max;
    }
    if strictly_disjoint {
        return false;
    }

    // Exact collision check for non-monotonic strides where spans interleave
    // (distinguishes genuine overlaps like (3,3)/(1,1) from disjoint layouts like (2,2)/(2,3)).
    const EXACT_CHECK_LIMIT: usize = 1_000_000;
    if numel > EXACT_CHECK_LIMIT {
        return true;
    }

    let mut seen = HashSet::with_capacity(numel);
    let mut coords = vec![0usize; active.len()];
    for _ in 0..numel {
        let mut offset = 0usize;
        for (i, &(_, stride)) in active.iter().enumerate() {
            offset += coords[i] * stride;
        }
        if !seen.insert(offset) {
            return true;
        }
        for i in (0..active.len()).rev() {
            coords[i] += 1;
            if coords[i] < active[i].0 {
                break;
            }
            coords[i] = 0;
        }
    }
    false
}

/// Detect whether two views sharing the same backing storage have partial memory overlap
/// (their accessed storage offsets intersect without identical element-wise layout).
#[must_use]
pub fn has_partial_overlap(
    dst_shape: &[usize],
    dst_strides: &[usize],
    dst_offset: usize,
    src_shape: &[usize],
    src_strides: &[usize],
    src_offset: usize,
) -> bool {
    let dst_numel = match checked_numel(dst_shape) {
        Ok(n) => n,
        Err(_) => return true,
    };
    let src_numel = match checked_numel(src_shape) {
        Ok(n) => n,
        Err(_) => return true,
    };
    if dst_numel == 0 || src_numel == 0 {
        return false;
    }
    let Ok(src_b) = broadcast_strides_for_target(src_shape, src_strides, dst_shape) else {
        return false;
    };

    // Identical element-to-element memory mapping (e.g. `x.add_(x)`): safe exact overlap.
    let same_layout = dst_offset == src_offset
        && dst_shape
            .iter()
            .copied()
            .zip(dst_strides.iter().copied())
            .zip(src_b.iter().copied())
            .all(|((sz, ds), ss)| sz <= 1 || ds == ss);
    if same_layout {
        return false;
    }

    // Fast bounding-box disjointness check (e.g. `x[:2].add_(x[2:4])`).
    let span_max = |shape: &[usize], strides: &[usize], offset: usize| -> Option<usize> {
        let mut max_idx = offset;
        for (&sz, &st) in shape.iter().zip(strides.iter()) {
            if sz > 1 {
                max_idx = max_idx.checked_add((sz - 1).checked_mul(st)?)?;
            }
        }
        Some(max_idx)
    };
    let (Some(dst_max), Some(src_max)) = (
        span_max(dst_shape, dst_strides, dst_offset),
        span_max(dst_shape, &src_b, src_offset),
    ) else {
        return true;
    };
    if dst_max < src_offset || src_max < dst_offset {
        return false;
    }

    const EXACT_CHECK_LIMIT: usize = 1_000_000;
    if dst_numel > EXACT_CHECK_LIMIT {
        return true;
    }

    let mut dst_offsets = HashSet::with_capacity(dst_numel);
    for_each_storage_index(dst_shape, dst_strides, dst_offset, |_i, s_idx| {
        dst_offsets.insert(s_idx);
    });
    let mut overlaps = false;
    for_each_storage_index(dst_shape, &src_b, src_offset, |_i, s_idx| {
        if dst_offsets.contains(&s_idx) {
            overlaps = true;
        }
    });
    overlaps
}

/// Resolve a requested view/reshape target shape allowing at most one `-1` dimension.
pub fn resolve_shape_with_neg_one(numel: usize, requested: &[isize]) -> FtPyResult<Vec<usize>> {
    let mut infer_idx: Option<usize> = None;
    let mut known_product: usize = 1;
    let mut out = Vec::with_capacity(requested.len());

    for (i, &dim) in requested.iter().enumerate() {
        if dim == -1 {
            if infer_idx.is_some() {
                return Err(FtPyError::runtime("only one dimension can be inferred"));
            }
            infer_idx = Some(i);
            out.push(0);
        } else if dim < -1 {
            return Err(FtPyError::runtime(format!("invalid shape dimension {dim}")));
        } else {
            let d = usize::try_from(dim)
                .map_err(|_| FtPyError::runtime(format!("invalid shape dimension {dim}")))?;
            known_product = known_product
                .checked_mul(d)
                .ok_or_else(|| FtPyError::runtime(format!("shape overflow for {requested:?}")))?;
            out.push(d);
        }
    }

    if let Some(idx) = infer_idx {
        if known_product == 0 {
            return Err(FtPyError::runtime(format!(
                "cannot reshape tensor of {numel} elements into shape {requested:?} because the unspecified dimension size -1 can be any value and is ambiguous"
            )));
        }
        if !numel.is_multiple_of(known_product) {
            return Err(FtPyError::runtime(format!(
                "shape '{requested:?}' is invalid for input of size {numel}"
            )));
        }
        out[idx] = numel / known_product;
    } else if known_product != numel {
        return Err(FtPyError::runtime(format!(
            "shape '{requested:?}' is invalid for input of size {numel}"
        )));
    }

    Ok(out)
}

/// Compute PyTorch-compatible zero-copy view strides (`at::detail::computeStride`),
/// returning `None` if `new_shape` spans across non-contiguous subspaces.
#[must_use]
pub fn compute_view_strides(
    old_shape: &[usize],
    old_strides: &[usize],
    new_shape: &[usize],
) -> Option<Vec<usize>> {
    let old_numel = checked_numel(old_shape).ok()?;
    let new_numel = checked_numel(new_shape).ok()?;
    if old_numel != new_numel {
        return None;
    }
    if old_numel == 0 {
        return Some(contiguous_strides(new_shape));
    }
    if new_shape.is_empty() {
        return Some(Vec::new());
    }

    // Merge contiguous non-singleton dimensions of the source tensor into chunks
    // ordered from innermost (rightmost) to outermost (leftmost).
    let mut chunks: Vec<(usize, usize)> = Vec::new();
    for (&sz, &st) in old_shape.iter().zip(old_strides.iter()).rev() {
        if sz == 1 {
            continue;
        }
        if let Some((last_sz, last_st)) = chunks.last_mut()
            && st == (*last_sz).saturating_mul(*last_st)
        {
            *last_sz = (*last_sz).checked_mul(sz)?;
            continue;
        }
        chunks.push((sz, st));
    }

    // All dimensions were size 1 (single-element tensor): any shape with numel=1 works.
    if chunks.is_empty() {
        return Some(vec![1; new_shape.len()]);
    }

    let mut new_strides = vec![0usize; new_shape.len()];
    let mut chunk_idx = 0usize;
    let mut rem_size = chunks[0].0;
    let mut cur_stride = chunks[0].1;

    for new_d in (0..new_shape.len()).rev() {
        let dim = new_shape[new_d];
        if dim == 1 {
            new_strides[new_d] = if new_d + 1 < new_shape.len() {
                new_strides[new_d + 1].saturating_mul(new_shape[new_d + 1])
            } else {
                1
            };
            continue;
        }
        while rem_size == 1 {
            chunk_idx += 1;
            if chunk_idx >= chunks.len() {
                return None;
            }
            rem_size = chunks[chunk_idx].0;
            cur_stride = chunks[chunk_idx].1;
        }
        if !rem_size.is_multiple_of(dim) {
            return None;
        }
        new_strides[new_d] = cur_stride;
        cur_stride = cur_stride.checked_mul(dim)?;
        rem_size /= dim;
    }

    Some(new_strides)
}

/// Normalize a signed dimension index into `[0, ndim)`.
pub fn normalize_dim(dim: isize, ndim: usize) -> FtPyResult<usize> {
    let ndim_i = isize::try_from(ndim).map_err(|_| FtPyError::runtime("rank overflow"))?;
    let resolved = if dim < 0 { dim + ndim_i } else { dim };
    if resolved < 0 || resolved >= ndim_i {
        return Err(FtPyError::index(format!(
            "Dimension out of range (expected to be in range of [-{}, {}], but got {})",
            ndim.max(1),
            ndim.saturating_sub(1),
            dim
        )));
    }
    usize::try_from(resolved).map_err(|_| FtPyError::index("dimension out of range"))
}

/// Iterate logical storage indices in row-major order for `(shape, strides, storage_offset)`.
pub fn for_each_storage_index(
    shape: &[usize],
    strides: &[usize],
    storage_offset: usize,
    mut f: impl FnMut(usize, usize),
) {
    let numel = match checked_numel(shape) {
        Ok(n) => n,
        Err(_) => return,
    };
    if numel == 0 {
        return;
    }
    if shape.is_empty() {
        f(0, storage_offset);
        return;
    }
    let ndim = shape.len();
    let mut coords = vec![0usize; ndim];
    let mut offset = storage_offset;
    for logical_idx in 0..numel {
        f(logical_idx, offset);
        for d in (0..ndim).rev() {
            coords[d] += 1;
            if coords[d] < shape[d] {
                offset += strides[d];
                break;
            }
            offset -= (coords[d] - 1) * strides[d];
            coords[d] = 0;
        }
    }
}

/// Gather logical elements of a strided view as contiguous `Vec<f64>`.
pub fn gather_f64(
    storage: &StorageData,
    shape: &[usize],
    strides: &[usize],
    storage_offset: usize,
) -> FtPyResult<Vec<f64>> {
    let numel = checked_numel(shape)?;
    if numel == 0 {
        return Ok(Vec::new());
    }
    if let StorageData::F64(v) = storage
        && is_view_contiguous(shape, strides, storage_offset, DType::F64)
    {
        return Ok(v[storage_offset..storage_offset + numel].to_vec());
    }
    let mut out = vec![0.0f64; numel];
    for_each_storage_index(shape, strides, storage_offset, |i, s_idx| {
        out[i] = storage.get_as_f64(s_idx);
    });
    Ok(out)
}

/// Gather logical elements of a strided view as contiguous `Vec<f32>`.
pub fn gather_f32(
    storage: &StorageData,
    shape: &[usize],
    strides: &[usize],
    storage_offset: usize,
) -> FtPyResult<Vec<f32>> {
    let numel = checked_numel(shape)?;
    if numel == 0 {
        return Ok(Vec::new());
    }
    if let StorageData::F32(v) = storage
        && is_view_contiguous(shape, strides, storage_offset, DType::F32)
    {
        return Ok(v[storage_offset..storage_offset + numel].to_vec());
    }
    let mut out = vec![0.0f32; numel];
    for_each_storage_index(shape, strides, storage_offset, |i, s_idx| {
        out[i] = storage.get_as_f32(s_idx);
    });
    Ok(out)
}

/// Gather logical elements of a strided view as contiguous `Vec<i64>`.
pub fn gather_i64(
    storage: &StorageData,
    shape: &[usize],
    strides: &[usize],
    storage_offset: usize,
) -> FtPyResult<Vec<i64>> {
    let numel = checked_numel(shape)?;
    if numel == 0 {
        return Ok(Vec::new());
    }
    if let StorageData::I64(v) = storage
        && is_view_contiguous(shape, strides, storage_offset, DType::I64)
    {
        return Ok(v[storage_offset..storage_offset + numel].to_vec());
    }
    let mut out = vec![0i64; numel];
    for_each_storage_index(shape, strides, storage_offset, |i, s_idx| {
        out[i] = storage.get_as_i64(s_idx);
    });
    Ok(out)
}

/// Gather logical elements of a strided view as contiguous `Vec<i32>`.
pub fn gather_i32(
    storage: &StorageData,
    shape: &[usize],
    strides: &[usize],
    storage_offset: usize,
) -> FtPyResult<Vec<i32>> {
    let numel = checked_numel(shape)?;
    if numel == 0 {
        return Ok(Vec::new());
    }
    if let StorageData::I32(v) = storage
        && is_view_contiguous(shape, strides, storage_offset, DType::I32)
    {
        return Ok(v[storage_offset..storage_offset + numel].to_vec());
    }
    let mut out = vec![0i32; numel];
    for_each_storage_index(shape, strides, storage_offset, |i, s_idx| {
        out[i] = storage.get_as_i32(s_idx);
    });
    Ok(out)
}

/// Gather logical elements of a strided view as contiguous `Vec<bool>`.
pub fn gather_bool(
    storage: &StorageData,
    shape: &[usize],
    strides: &[usize],
    storage_offset: usize,
) -> FtPyResult<Vec<bool>> {
    let numel = checked_numel(shape)?;
    if numel == 0 {
        return Ok(Vec::new());
    }
    if let StorageData::Bool(v) = storage
        && is_view_contiguous(shape, strides, storage_offset, DType::Bool)
    {
        return Ok(v[storage_offset..storage_offset + numel].to_vec());
    }
    let mut out = vec![false; numel];
    for_each_storage_index(shape, strides, storage_offset, |i, s_idx| {
        out[i] = storage.get_as_bool(s_idx);
    });
    Ok(out)
}

/// Gather a strided view into a contiguous `StorageData` of `target_dtype`.
pub fn gather_to_storage(
    storage: &StorageData,
    shape: &[usize],
    strides: &[usize],
    storage_offset: usize,
    target_dtype: DType,
) -> FtPyResult<StorageData> {
    match target_dtype {
        DType::F32 => Ok(StorageData::F32(gather_f32(
            storage,
            shape,
            strides,
            storage_offset,
        )?)),
        DType::F64 => Ok(StorageData::F64(gather_f64(
            storage,
            shape,
            strides,
            storage_offset,
        )?)),
        DType::I32 => Ok(StorageData::I32(gather_i32(
            storage,
            shape,
            strides,
            storage_offset,
        )?)),
        DType::I64 => Ok(StorageData::I64(gather_i64(
            storage,
            shape,
            strides,
            storage_offset,
        )?)),
        DType::Bool => Ok(StorageData::Bool(gather_bool(
            storage,
            shape,
            strides,
            storage_offset,
        )?)),
        DType::F16 => {
            let f32s = gather_f32(storage, shape, strides, storage_offset)?;
            Ok(StorageData::F16(
                f32s.into_iter().map(Float16::from_f32).collect(),
            ))
        }
        DType::BF16 => {
            let f32s = gather_f32(storage, shape, strides, storage_offset)?;
            Ok(StorageData::BF16(
                f32s.into_iter().map(BFloat16::from_f32).collect(),
            ))
        }
        other => Err(FtPyError::not_implemented(format!(
            "dtype {other:?} is not supported in the declared FrankenTorch Python adapter subset"
        ))),
    }
}

/// Compute expanded strides for broadcasting `(shape, strides)` to `target_shape`.
pub fn broadcast_strides_for_target(
    shape: &[usize],
    strides: &[usize],
    target_shape: &[usize],
) -> FtPyResult<Vec<usize>> {
    if shape.len() > target_shape.len() {
        return Err(FtPyError::runtime(format!(
            "cannot broadcast shape {shape:?} into {target_shape:?}"
        )));
    }
    let lead = target_shape.len() - shape.len();
    let mut out = vec![0usize; target_shape.len()];
    for i in 0..shape.len() {
        let s = shape[i];
        let t = target_shape[lead + i];
        if s == t {
            out[lead + i] = strides[i];
        } else if s == 1 {
            out[lead + i] = 0;
        } else {
            return Err(FtPyError::runtime(format!(
                "The size of tensor a ({s}) must match the size of tensor b ({t}) at non-singleton dimension {}",
                lead + i
            )));
        }
    }
    Ok(out)
}

/// Write a contiguous `StorageData` into a strided view of `dst`, bumping version.
pub fn scatter_write_storage(
    dst: &mut SharedStorage,
    dst_shape: &[usize],
    dst_strides: &[usize],
    dst_offset: usize,
    src: &StorageData,
) -> FtPyResult<()> {
    let numel = checked_numel(dst_shape)?;
    if src.len() != numel {
        return Err(FtPyError::runtime(format!(
            "scatter_write_storage length mismatch: expected {numel}, got {}",
            src.len()
        )));
    }
    if numel > 0 {
        match (&mut dst.data, src) {
            (StorageData::F32(d), StorageData::F32(s))
                if is_view_contiguous(dst_shape, dst_strides, dst_offset, DType::F32) =>
            {
                d[dst_offset..dst_offset + numel].copy_from_slice(s);
            }
            (StorageData::F64(d), StorageData::F64(s))
                if is_view_contiguous(dst_shape, dst_strides, dst_offset, DType::F64) =>
            {
                d[dst_offset..dst_offset + numel].copy_from_slice(s);
            }
            (StorageData::I64(d), StorageData::I64(s))
                if is_view_contiguous(dst_shape, dst_strides, dst_offset, DType::I64) =>
            {
                d[dst_offset..dst_offset + numel].copy_from_slice(s);
            }
            (StorageData::I32(d), StorageData::I32(s))
                if is_view_contiguous(dst_shape, dst_strides, dst_offset, DType::I32) =>
            {
                d[dst_offset..dst_offset + numel].copy_from_slice(s);
            }
            (StorageData::Bool(d), StorageData::Bool(s))
                if is_view_contiguous(dst_shape, dst_strides, dst_offset, DType::Bool) =>
            {
                d[dst_offset..dst_offset + numel].copy_from_slice(s);
            }
            (dst_data, src_data) => {
                for_each_storage_index(
                    dst_shape,
                    dst_strides,
                    dst_offset,
                    |i, s_idx| match src_data {
                        StorageData::F64(v) => dst_data.set_from_f64(s_idx, v[i]),
                        StorageData::F32(v) => dst_data.set_from_f32(s_idx, v[i]),
                        StorageData::I64(v) => dst_data.set_from_i64(s_idx, v[i]),
                        StorageData::I32(v) => dst_data.set_from_i64(s_idx, i64::from(v[i])),
                        StorageData::Bool(v) => dst_data.set_from_bool(s_idx, v[i]),
                        StorageData::F16(v) => dst_data.set_from_f32(s_idx, v[i].to_f32()),
                        StorageData::BF16(v) => dst_data.set_from_f32(s_idx, v[i].to_f32()),
                    },
                );
            }
        }
    }
    dst.bump_version()?;
    Ok(())
}

/// Write a single scalar value across all elements of a strided view, bumping version.
pub fn fill_storage_scalar(
    dst: &mut SharedStorage,
    dst_shape: &[usize],
    dst_strides: &[usize],
    dst_offset: usize,
    value: f64,
) -> FtPyResult<()> {
    for_each_storage_index(dst_shape, dst_strides, dst_offset, |_i, s_idx| {
        dst.data.set_from_f64(s_idx, value);
    });
    dst.bump_version()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn internal_overlap_detection_matches_geometry() {
        assert!(!has_internal_overlap(&[2, 3], &[3, 1]));
        assert!(!has_internal_overlap(&[3, 2], &[1, 3])); // transpose
        assert!(!has_internal_overlap(&[2, 2], &[2, 3])); // non-overlapping strided
        assert!(has_internal_overlap(&[2, 3], &[0, 1])); // expand / broadcast
        assert!(has_internal_overlap(&[3, 3], &[1, 1])); // overlapping sliding window
        assert!(!has_internal_overlap(&[1, 5], &[0, 1])); // size-1 dim with stride 0
    }

    #[test]
    fn partial_overlap_detection_matches_pytorch_rules() {
        // Exact same layout (c.add_(c)): allowed
        assert!(!has_partial_overlap(
            &[2, 2],
            &[2, 1],
            0,
            &[2, 2],
            &[2, 1],
            0
        ));
        // Transposed alias (c.add_(c.t())): partial overlap -> rejected
        assert!(has_partial_overlap(
            &[2, 2],
            &[2, 1],
            0,
            &[2, 2],
            &[1, 2],
            0
        ));
        // Overlapping slices (x[:3].add_(x[1:4])): partial overlap -> rejected
        assert!(has_partial_overlap(&[3], &[1], 0, &[3], &[1], 1));
        // Disjoint slices (x[:2].add_(x[2:4])): allowed
        assert!(!has_partial_overlap(&[2], &[1], 0, &[2], &[1], 2));
        // Interleaved disjoint slices (x[::2].add_(x[1::2])): allowed
        assert!(!has_partial_overlap(&[3], &[2], 0, &[3], &[2], 1));
    }

    #[test]
    fn compute_view_strides_rejects_noncontig_merge_and_accepts_subspace_split() {
        // Transposed 2x3 -> shape (3,2), strides (1,3): cannot view as (6,)
        assert_eq!(compute_view_strides(&[3, 2], &[1, 3], &[6]), None);
        // Can insert singleton dim
        assert_eq!(
            compute_view_strides(&[3, 2], &[1, 3], &[3, 1, 2]),
            Some(vec![1, 6, 3])
        );
        // Can split contiguous trailing dim
        assert_eq!(
            compute_view_strides(&[3, 2, 4], &[4, 12, 1], &[3, 2, 2, 2]),
            Some(vec![4, 12, 2, 1])
        );
    }
}
