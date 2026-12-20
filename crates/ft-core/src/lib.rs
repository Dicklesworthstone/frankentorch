#![forbid(unsafe_code)]

pub mod buffer_pool;
pub mod shared_inference;

use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Half-precision float types re-exported from the `half` crate.
/// Named `Float16`/`BFloat16` to avoid conflict with Rust 2024 primitive `f16`.
pub type Float16 = half::f16;
pub type BFloat16 = half::bf16;

/// Complex number types re-exported from the `num_complex` crate.
pub type Complex64 = num_complex::Complex<f32>;
pub type Complex128 = num_complex::Complex<f64>;

static NEXT_TENSOR_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_STORAGE_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F64,
    F32,
    F16,
    BF16,
    QInt8,
    QUInt8,
    I64,
    I32,
    Bool,
    Complex64,
    Complex128,
}

impl DType {
    /// Size of one element in bytes.
    #[must_use]
    pub fn element_size(self) -> usize {
        match self {
            Self::Complex128 => 16,
            Self::F64 | Self::I64 | Self::Complex64 => 8,
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::QInt8 | Self::QUInt8 | Self::Bool => 1,
        }
    }

    /// Returns true for floating-point dtypes.
    #[must_use]
    pub fn is_floating_point(self) -> bool {
        matches!(self, Self::F64 | Self::F32 | Self::F16 | Self::BF16)
    }

    /// Returns true for half-precision floating-point dtypes (F16 or BF16).
    #[must_use]
    pub fn is_half(self) -> bool {
        matches!(self, Self::F16 | Self::BF16)
    }

    /// Returns true for integer dtypes (not bool).
    #[must_use]
    pub fn is_integer(self) -> bool {
        matches!(self, Self::I32 | Self::I64)
    }

    /// Returns true for quantized storage dtypes.
    #[must_use]
    pub fn is_quantized(self) -> bool {
        matches!(self, Self::QInt8 | Self::QUInt8)
    }

    /// Returns true for the boolean dtype.
    #[must_use]
    pub fn is_bool(self) -> bool {
        matches!(self, Self::Bool)
    }

    /// Returns true for complex dtypes (Complex64 or Complex128).
    #[must_use]
    pub fn is_complex(self) -> bool {
        matches!(self, Self::Complex64 | Self::Complex128)
    }

    /// Promote two floating-point or complex dtypes: F32+F64→F64, same→same.
    /// Half-precision types promote to F32. F16+BF16→F32.
    /// Complex types: Complex64+F32→Complex64, Complex64+F64→Complex128, etc.
    /// Returns `None` for non-floating-point/non-complex dtypes.
    #[must_use]
    pub fn promote(self, other: Self) -> Option<Self> {
        match (self, other) {
            // Complex + Complex
            (Self::Complex128, Self::Complex128) => Some(Self::Complex128),
            (Self::Complex64, Self::Complex64) => Some(Self::Complex64),
            (Self::Complex128, Self::Complex64) | (Self::Complex64, Self::Complex128) => {
                Some(Self::Complex128)
            }
            // Complex + real float → complex (widen component if needed)
            (Self::Complex128, Self::F64 | Self::F32 | Self::F16 | Self::BF16)
            | (Self::F64 | Self::F32 | Self::F16 | Self::BF16, Self::Complex128) => {
                Some(Self::Complex128)
            }
            (Self::Complex64, Self::F64) | (Self::F64, Self::Complex64) => Some(Self::Complex128),
            (Self::Complex64, Self::F32 | Self::F16 | Self::BF16)
            | (Self::F32 | Self::F16 | Self::BF16, Self::Complex64) => Some(Self::Complex64),
            // Real floats
            (Self::F64, Self::F64) => Some(Self::F64),
            (Self::F32, Self::F32) => Some(Self::F32),
            (Self::F64, Self::F32) | (Self::F32, Self::F64) => Some(Self::F64),
            // Half-precision: same type stays, mixed half → F32
            (Self::F16, Self::F16) => Some(Self::F16),
            (Self::BF16, Self::BF16) => Some(Self::BF16),
            (Self::F16, Self::BF16) | (Self::BF16, Self::F16) => Some(Self::F32),
            // Half + wider float → wider float
            (Self::F16 | Self::BF16, Self::F32) | (Self::F32, Self::F16 | Self::BF16) => {
                Some(Self::F32)
            }
            (Self::F16 | Self::BF16, Self::F64) | (Self::F64, Self::F16 | Self::BF16) => {
                Some(Self::F64)
            }
            _ => None,
        }
    }

    /// Promote two dtypes following PyTorch's promotion hierarchy:
    /// Bool → I32 → I64 → F16/BF16 → F32 → F64 → Complex64 → Complex128.
    ///
    /// Any pair of dtypes returns the wider type in this hierarchy.
    /// Int + Float always promotes to the float type (or wider float).
    /// F16 + BF16 promotes to F32 (matching PyTorch semantics).
    /// Real + Complex promotes to Complex (widening component type if needed).
    /// This matches PyTorch's `torch.promote_types()`.
    #[must_use]
    pub fn promote_types(self, other: Self) -> Self {
        if self == other {
            return self;
        }
        // Special case: F16 + BF16 → F32 (PyTorch semantics)
        if matches!(
            (self, other),
            (Self::F16, Self::BF16) | (Self::BF16, Self::F16)
        ) {
            return Self::F32;
        }
        // Special case: Complex64 + F64 → Complex128 (widen component)
        if matches!(
            (self, other),
            (Self::Complex64, Self::F64) | (Self::F64, Self::Complex64)
        ) {
            return Self::Complex128;
        }
        // Assign a rank following PyTorch's promotion hierarchy.
        let rank = |d: Self| -> u8 {
            match d {
                Self::Bool => 0,
                Self::QInt8 | Self::QUInt8 => 1,
                Self::I32 => 2,
                Self::I64 => 3,
                Self::F16 | Self::BF16 => 4,
                Self::F32 => 5,
                Self::F64 => 6,
                Self::Complex64 => 7,
                Self::Complex128 => 8,
            }
        };
        if rank(self) >= rank(other) {
            self
        } else {
            other
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Device {
    Cpu,
    Cuda,
    Metal,
}

impl Device {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::Metal => "metal",
        }
    }

    #[must_use]
    pub const fn is_cpu(self) -> bool {
        matches!(self, Self::Cpu)
    }

    #[must_use]
    pub const fn is_cuda(self) -> bool {
        matches!(self, Self::Cuda)
    }

    #[must_use]
    pub const fn is_metal(self) -> bool {
        matches!(self, Self::Metal)
    }

    #[must_use]
    pub const fn is_accelerator(self) -> bool {
        matches!(self, Self::Cuda | Self::Metal)
    }

    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        let base = trimmed
            .split_once(':')
            .map_or(trimmed, |(prefix, _)| prefix);
        if base.eq_ignore_ascii_case("cpu") {
            Some(Self::Cpu)
        } else if base.eq_ignore_ascii_case("cuda") {
            Some(Self::Cuda)
        } else if base.eq_ignore_ascii_case("metal") || base.eq_ignore_ascii_case("mps") {
            Some(Self::Metal)
        } else {
            None
        }
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionMode {
    Strict,
    Hardened,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct QuantizationParams {
    scale_bits: Vec<u64>,
    zero_points: Vec<i64>,
    axis: Option<usize>,
}

impl QuantizationParams {
    /// Create affine quantization parameters.
    ///
    /// `scale` must be finite and strictly positive. It is stored by bit pattern
    /// so tensor metadata remains equality/hash stable.
    pub fn new(scale: f64, zero_point: i64) -> Result<Self, TensorMetaError> {
        let scale_bits = Self::validate_scale(scale)?;
        Ok(Self {
            scale_bits: vec![scale_bits],
            zero_points: vec![zero_point],
            axis: None,
        })
    }

    /// Create per-channel affine quantization parameters.
    ///
    /// `axis` identifies the quantized channel dimension in the tensor shape.
    /// `scales` and `zero_points` must have the same non-zero length.
    pub fn per_channel(
        scales: Vec<f64>,
        zero_points: Vec<i64>,
        axis: usize,
    ) -> Result<Self, TensorMetaError> {
        if scales.is_empty() {
            return Err(TensorMetaError::EmptyQuantizationChannels);
        }
        if scales.len() != zero_points.len() {
            return Err(TensorMetaError::QuantizationVectorLengthMismatch {
                scales: scales.len(),
                zero_points: zero_points.len(),
            });
        }

        let mut scale_bits = Vec::with_capacity(scales.len());
        for scale in scales {
            scale_bits.push(Self::validate_scale(scale)?);
        }

        Ok(Self {
            scale_bits,
            zero_points,
            axis: Some(axis),
        })
    }

    fn validate_scale(scale: f64) -> Result<u64, TensorMetaError> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(TensorMetaError::InvalidQuantizationScale {
                scale_bits: scale.to_bits(),
            });
        }
        Ok(scale.to_bits())
    }

    #[must_use]
    pub fn scale(&self) -> f64 {
        self.scale_at(0).unwrap_or(f64::NAN)
    }

    #[must_use]
    pub fn zero_point(&self) -> i64 {
        self.zero_point_at(0).unwrap_or_default()
    }

    fn scale_at(&self, channel: usize) -> Option<f64> {
        self.scale_bits
            .get(channel)
            .map(|bits| f64::from_bits(*bits))
    }

    fn zero_point_at(&self, channel: usize) -> Option<i64> {
        self.zero_points.get(channel).copied()
    }

    #[must_use]
    pub fn scales(&self) -> Vec<f64> {
        self.scale_bits
            .iter()
            .map(|&bits| f64::from_bits(bits))
            .collect()
    }

    #[must_use]
    pub fn zero_points(&self) -> &[i64] {
        &self.zero_points
    }

    #[must_use]
    pub fn axis(&self) -> Option<usize> {
        self.axis
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.scale_bits.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.scale_bits.is_empty()
    }

    fn validate_for_shape(&self, shape: &[usize]) -> Result<(), TensorMetaError> {
        if self.scale_bits.is_empty() {
            return Err(TensorMetaError::EmptyQuantizationChannels);
        }
        if self.scale_bits.len() != self.zero_points.len() {
            return Err(TensorMetaError::QuantizationVectorLengthMismatch {
                scales: self.scale_bits.len(),
                zero_points: self.zero_points.len(),
            });
        }

        if let Some(axis) = self.axis {
            if axis >= shape.len() {
                return Err(TensorMetaError::InvalidQuantizationAxis {
                    axis,
                    rank: shape.len(),
                });
            }
            let Some(&expected) = shape.get(axis) else {
                return Err(TensorMetaError::InvalidQuantizationAxis {
                    axis,
                    rank: shape.len(),
                });
            };
            let actual = self.scale_bits.len();
            if expected != actual {
                return Err(TensorMetaError::QuantizationChannelCountMismatch {
                    axis,
                    expected,
                    actual,
                });
            }
        } else if self.scale_bits.len() != 1 {
            return Err(TensorMetaError::QuantizationVectorLengthMismatch {
                scales: self.scale_bits.len(),
                zero_points: self.zero_points.len(),
            });
        }

        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorMeta {
    shape: Vec<usize>,
    strides: Vec<usize>,
    numel: usize,
    storage_offset: usize,
    dtype: DType,
    device: Device,
    quantization: Option<QuantizationParams>,
}

impl TensorMeta {
    #[must_use]
    pub fn scalar(dtype: DType, device: Device) -> Self {
        Self {
            shape: Vec::new(),
            strides: Vec::new(),
            numel: 1,
            storage_offset: 0,
            dtype,
            device,
            quantization: None,
        }
    }

    #[must_use]
    pub fn from_shape(shape: Vec<usize>, dtype: DType, device: Device) -> Self {
        let strides = contiguous_strides(&shape);
        let numel = saturated_numel(&shape);
        Self {
            shape,
            strides,
            numel,
            storage_offset: 0,
            dtype,
            device,
            quantization: None,
        }
    }

    pub fn quantized_from_shape(
        shape: Vec<usize>,
        dtype: DType,
        device: Device,
        scale: f64,
        zero_point: i64,
    ) -> Result<Self, TensorMetaError> {
        let quantization = QuantizationParams::new(scale, zero_point)?;
        let meta = Self::from_shape(shape, dtype, device).with_quantization(quantization);
        meta.validate()?;
        Ok(meta)
    }

    pub fn quantized_per_channel_from_shape(
        shape: Vec<usize>,
        dtype: DType,
        device: Device,
        scales: Vec<f64>,
        zero_points: Vec<i64>,
        axis: usize,
    ) -> Result<Self, TensorMetaError> {
        let quantization = QuantizationParams::per_channel(scales, zero_points, axis)?;
        let meta = Self::from_shape(shape, dtype, device).with_quantization(quantization);
        meta.validate()?;
        Ok(meta)
    }

    pub fn from_shape_and_strides(
        shape: Vec<usize>,
        strides: Vec<usize>,
        storage_offset: usize,
        dtype: DType,
        device: Device,
    ) -> Result<Self, TensorMetaError> {
        let numel = saturated_numel(&shape);
        let meta = Self {
            shape,
            strides,
            numel,
            storage_offset,
            dtype,
            device,
            quantization: None,
        };
        meta.validate()?;
        Ok(meta)
    }

    pub fn quantized_from_shape_and_strides(
        shape: Vec<usize>,
        strides: Vec<usize>,
        storage_offset: usize,
        dtype: DType,
        device: Device,
        scale: f64,
        zero_point: i64,
    ) -> Result<Self, TensorMetaError> {
        let quantization = QuantizationParams::new(scale, zero_point)?;
        let numel = saturated_numel(&shape);
        let meta = Self {
            shape,
            strides,
            numel,
            storage_offset,
            dtype,
            device,
            quantization: Some(quantization),
        };
        meta.validate()?;
        Ok(meta)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn quantized_per_channel_from_shape_and_strides(
        shape: Vec<usize>,
        strides: Vec<usize>,
        storage_offset: usize,
        dtype: DType,
        device: Device,
        scales: Vec<f64>,
        zero_points: Vec<i64>,
        axis: usize,
    ) -> Result<Self, TensorMetaError> {
        let quantization = QuantizationParams::per_channel(scales, zero_points, axis)?;
        let numel = saturated_numel(&shape);
        let meta = Self {
            shape,
            strides,
            numel,
            storage_offset,
            dtype,
            device,
            quantization: Some(quantization),
        };
        meta.validate()?;
        Ok(meta)
    }

    #[must_use]
    pub fn with_storage_offset(mut self, storage_offset: usize) -> Self {
        self.storage_offset = storage_offset;
        self
    }

    #[must_use]
    pub fn with_dtype(mut self, dtype: DType) -> Self {
        self.dtype = dtype;
        if !dtype.is_quantized() {
            self.quantization = None;
        }
        self
    }

    #[must_use]
    pub fn with_quantization(mut self, quantization: QuantizationParams) -> Self {
        self.quantization = Some(quantization);
        self
    }

    pub fn validate(&self) -> Result<(), TensorMetaError> {
        match (self.dtype.is_quantized(), self.quantization.as_ref()) {
            (true, Some(quantization)) => quantization.validate_for_shape(&self.shape)?,
            (true, None) => {
                return Err(TensorMetaError::MissingQuantizationParams { dtype: self.dtype });
            }
            (false, Some(_)) => {
                return Err(TensorMetaError::UnexpectedQuantizationParams { dtype: self.dtype });
            }
            (false, None) => {}
        }

        if self.shape.len() != self.strides.len() {
            return Err(TensorMetaError::RankStrideMismatch {
                rank: self.shape.len(),
                strides: self.strides.len(),
            });
        }

        let mut max_linear_offset = 0usize;
        for (size, stride) in self.shape.iter().copied().zip(self.strides.iter().copied()) {
            if size == 0 {
                continue;
            }

            let span = stride
                .checked_mul(size.saturating_sub(1))
                .ok_or(TensorMetaError::StrideOverflow { size, stride })?;
            max_linear_offset = max_linear_offset.checked_add(span).ok_or(
                TensorMetaError::StorageOffsetOverflow {
                    storage_offset: self.storage_offset,
                    max_linear_offset,
                },
            )?;
        }

        let _ = self.storage_offset.checked_add(max_linear_offset).ok_or(
            TensorMetaError::StorageOffsetOverflow {
                storage_offset: self.storage_offset,
                max_linear_offset,
            },
        )?;

        Ok(())
    }

    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    #[must_use]
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    #[must_use]
    pub fn storage_offset(&self) -> usize {
        self.storage_offset
    }

    #[must_use]
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    #[must_use]
    pub fn device(&self) -> Device {
        self.device
    }

    #[must_use]
    pub fn quantization(&self) -> Option<&QuantizationParams> {
        self.quantization.as_ref()
    }

    #[must_use]
    pub fn numel(&self) -> usize {
        self.numel
    }

    #[must_use]
    pub fn is_contiguous(&self) -> bool {
        if self.shape.len() != self.strides.len() {
            return false;
        }
        // Empty views have no conflicting element order, regardless of the
        // strides retained from their backing tensor.
        if self.numel == 0 {
            return true;
        }

        let mut expected_stride = 1usize;
        for (size, stride) in self
            .shape
            .iter()
            .copied()
            .zip(self.strides.iter().copied())
            .rev()
        {
            // Match PyTorch semantics: singleton dimensions are contiguous
            // regardless of stride.
            if size == 1 {
                continue;
            }
            if stride != expected_stride {
                return false;
            }
            let Some(next_expected) = expected_stride.checked_mul(size) else {
                return false;
            };
            expected_stride = next_expected;
        }
        true
    }

    /// Whether logical elements occupy one dense, non-overlapping span.
    /// Dimension permutations are allowed; stepped and broadcast views are not.
    #[must_use]
    pub fn is_non_overlapping_and_dense(&self) -> bool {
        if self.shape.len() != self.strides.len() {
            return false;
        }
        if self.numel == 0 {
            return true;
        }
        let mut dimensions: Vec<_> = self
            .shape
            .iter()
            .copied()
            .zip(self.strides.iter().copied())
            .filter(|&(size, _)| size > 1)
            .collect();
        dimensions.sort_unstable_by_key(|&(_, stride)| stride);
        let mut expected_stride = 1usize;
        for (size, stride) in dimensions {
            if stride != expected_stride {
                return false;
            }
            let Some(next) = expected_stride.checked_mul(size) else {
                return false;
            };
            expected_stride = next;
        }
        true
    }

    pub fn storage_index_for(&self, index: &[usize]) -> Result<usize, TensorMetaError> {
        if index.len() != self.shape.len() {
            return Err(TensorMetaError::IndexRankMismatch {
                expected: self.shape.len(),
                actual: index.len(),
            });
        }

        let mut linear = self.storage_offset;
        for (dim, ((idx, dim_size), stride)) in index
            .iter()
            .copied()
            .zip(self.shape.iter().copied())
            .zip(self.strides.iter().copied())
            .enumerate()
        {
            if idx >= dim_size {
                return Err(TensorMetaError::IndexOutOfBounds {
                    dim,
                    index: idx,
                    size: dim_size,
                });
            }

            let step = idx
                .checked_mul(stride)
                .ok_or(TensorMetaError::StrideOverflow { size: idx, stride })?;
            linear = linear
                .checked_add(step)
                .ok_or(TensorMetaError::StorageOffsetOverflow {
                    storage_offset: self.storage_offset,
                    max_linear_offset: step,
                })?;
        }

        Ok(linear)
    }

    #[must_use]
    pub fn fingerprint64(&self) -> u64 {
        let mut hasher = DetHasher::new();
        self.shape.hash(&mut hasher);
        self.strides.hash(&mut hasher);
        self.storage_offset.hash(&mut hasher);
        self.dtype.hash(&mut hasher);
        self.device.hash(&mut hasher);
        self.quantization.hash(&mut hasher);
        hasher.finish()
    }
}

struct DetHasher(u64);

impl DetHasher {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl Hasher for DetHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorMetaError {
    RankStrideMismatch {
        rank: usize,
        strides: usize,
    },
    StrideOverflow {
        size: usize,
        stride: usize,
    },
    StorageOffsetOverflow {
        storage_offset: usize,
        max_linear_offset: usize,
    },
    IndexRankMismatch {
        expected: usize,
        actual: usize,
    },
    IndexOutOfBounds {
        dim: usize,
        index: usize,
        size: usize,
    },
    MissingQuantizationParams {
        dtype: DType,
    },
    UnexpectedQuantizationParams {
        dtype: DType,
    },
    InvalidQuantizationScale {
        scale_bits: u64,
    },
    EmptyQuantizationChannels,
    QuantizationVectorLengthMismatch {
        scales: usize,
        zero_points: usize,
    },
    InvalidQuantizationAxis {
        axis: usize,
        rank: usize,
    },
    QuantizationChannelCountMismatch {
        axis: usize,
        expected: usize,
        actual: usize,
    },
}

impl fmt::Display for TensorMetaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RankStrideMismatch { rank, strides } => {
                write!(f, "shape rank {rank} does not match strides rank {strides}")
            }
            Self::StrideOverflow { size, stride } => {
                write!(f, "stride overflow for size={size}, stride={stride}")
            }
            Self::StorageOffsetOverflow {
                storage_offset,
                max_linear_offset,
            } => write!(
                f,
                "storage offset overflow for storage_offset={storage_offset}, max_linear_offset={max_linear_offset}"
            ),
            Self::IndexRankMismatch { expected, actual } => {
                write!(
                    f,
                    "index rank mismatch expected={expected}, actual={actual}"
                )
            }
            Self::IndexOutOfBounds { dim, index, size } => {
                write!(
                    f,
                    "index out of bounds at dim={dim}: index={index}, size={size}"
                )
            }
            Self::MissingQuantizationParams { dtype } => {
                write!(
                    f,
                    "quantized dtype {dtype:?} requires quantization metadata"
                )
            }
            Self::UnexpectedQuantizationParams { dtype } => {
                write!(
                    f,
                    "non-quantized dtype {dtype:?} cannot carry quantization metadata"
                )
            }
            Self::InvalidQuantizationScale { scale_bits } => {
                write!(
                    f,
                    "quantization scale must be finite and > 0: bits={scale_bits:#x}"
                )
            }
            Self::EmptyQuantizationChannels => {
                write!(f, "per-channel quantization requires at least one channel")
            }
            Self::QuantizationVectorLengthMismatch {
                scales,
                zero_points,
            } => write!(
                f,
                "quantization scales/zero_points length mismatch: scales={scales}, zero_points={zero_points}"
            ),
            Self::InvalidQuantizationAxis { axis, rank } => {
                write!(
                    f,
                    "quantization axis out of range: axis={axis}, rank={rank}"
                )
            }
            Self::QuantizationChannelCountMismatch {
                axis,
                expected,
                actual,
            } => write!(
                f,
                "quantization channel count mismatch at axis={axis}: expected={expected}, actual={actual}"
            ),
        }
    }
}

impl std::error::Error for TensorMetaError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorCompatError {
    DTypeMismatch { lhs: DType, rhs: DType },
    DeviceMismatch { lhs: Device, rhs: Device },
}

impl fmt::Display for TensorCompatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DTypeMismatch { lhs, rhs } => {
                write!(f, "dtype mismatch: lhs={lhs:?}, rhs={rhs:?}")
            }
            Self::DeviceMismatch { lhs, rhs } => {
                write!(f, "device mismatch: lhs={lhs:?}, rhs={rhs:?}")
            }
        }
    }
}

impl std::error::Error for TensorCompatError {}

#[derive(Debug, Clone, PartialEq)]
pub struct ScalarTensor {
    id: u64,
    storage_id: u64,
    meta: TensorMeta,
    value: f64,
    version: u64,
}

impl ScalarTensor {
    #[must_use]
    pub fn new(value: f64, dtype: DType, device: Device) -> Self {
        Self {
            id: NEXT_TENSOR_ID.fetch_add(1, Ordering::Relaxed),
            storage_id: NEXT_STORAGE_ID.fetch_add(1, Ordering::Relaxed),
            meta: TensorMeta::scalar(dtype, device),
            value,
            version: 0,
        }
    }

    #[must_use]
    pub fn with_value(&self, value: f64) -> Self {
        Self {
            id: NEXT_TENSOR_ID.fetch_add(1, Ordering::Relaxed),
            storage_id: NEXT_STORAGE_ID.fetch_add(1, Ordering::Relaxed),
            meta: self.meta.clone(),
            value,
            version: self.version.saturating_add(1),
        }
    }

    pub fn alias_view(&self, storage_offset: usize) -> Result<Self, TensorMetaError> {
        let meta = self.meta.clone().with_storage_offset(storage_offset);
        meta.validate()?;
        Ok(Self {
            id: NEXT_TENSOR_ID.fetch_add(1, Ordering::Relaxed),
            storage_id: self.storage_id,
            meta,
            value: self.value,
            version: self.version,
        })
    }

    pub fn set_in_place(&mut self, value: f64) {
        self.value = value;
        self.version = self.version.saturating_add(1);
    }

    #[must_use]
    pub fn id(&self) -> u64 {
        self.id
    }

    #[must_use]
    pub fn storage_id(&self) -> u64 {
        self.storage_id
    }

    #[must_use]
    pub fn value(&self) -> f64 {
        self.value
    }

    #[must_use]
    pub fn meta(&self) -> &TensorMeta {
        &self.meta
    }

    #[must_use]
    pub fn version(&self) -> u64 {
        self.version
    }

    #[must_use]
    pub fn evidence_fingerprint64(&self) -> u64 {
        let mut hasher = DetHasher::new();
        self.id.hash(&mut hasher);
        self.storage_id.hash(&mut hasher);
        self.version.hash(&mut hasher);
        self.meta.fingerprint64().hash(&mut hasher);
        self.value.to_bits().hash(&mut hasher);
        hasher.finish()
    }
}

// ── Typed Tensor Storage ────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq)]
pub enum TensorStorage {
    F32(Arc<Vec<f32>>),
    F64(Arc<Vec<f64>>),
    F64Inline4([f64; 4]),
    F16(Arc<Vec<Float16>>),
    BF16(Arc<Vec<BFloat16>>),
    I32(Arc<Vec<i32>>),
    I64(Arc<Vec<i64>>),
    Bool(Arc<Vec<bool>>),
    QInt8(Arc<Vec<i8>>),
    QUInt8(Arc<Vec<u8>>),
    Complex64(Arc<Vec<Complex64>>),
    Complex128(Arc<Vec<Complex128>>),
}

impl TensorStorage {
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
            Self::F64Inline4(v) => v.len(),
            Self::F16(v) => v.len(),
            Self::BF16(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::QInt8(v) => v.len(),
            Self::QUInt8(v) => v.len(),
            Self::Complex64(v) => v.len(),
            Self::Complex128(v) => v.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::F64(_) | Self::F64Inline4(_) => DType::F64,
            Self::F16(_) => DType::F16,
            Self::BF16(_) => DType::BF16,
            Self::I32(_) => DType::I32,
            Self::I64(_) => DType::I64,
            Self::Bool(_) => DType::Bool,
            Self::QInt8(_) => DType::QInt8,
            Self::QUInt8(_) => DType::QUInt8,
            Self::Complex64(_) => DType::Complex64,
            Self::Complex128(_) => DType::Complex128,
        }
    }

    #[must_use]
    pub fn as_f64(&self) -> Option<&[f64]> {
        match self {
            Self::F64(v) => Some(v.as_slice()),
            Self::F64Inline4(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_f32(&self) -> Option<&[f32]> {
        match self {
            Self::F32(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_f16(&self) -> Option<&[Float16]> {
        match self {
            Self::F16(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_bf16(&self) -> Option<&[BFloat16]> {
        match self {
            Self::BF16(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_i32(&self) -> Option<&[i32]> {
        match self {
            Self::I32(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_i64(&self) -> Option<&[i64]> {
        match self {
            Self::I64(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_bool(&self) -> Option<&[bool]> {
        match self {
            Self::Bool(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_qint8(&self) -> Option<&[i8]> {
        match self {
            Self::QInt8(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_quint8(&self) -> Option<&[u8]> {
        match self {
            Self::QUInt8(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_complex64(&self) -> Option<&[Complex64]> {
        match self {
            Self::Complex64(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_complex128(&self) -> Option<&[Complex128]> {
        match self {
            Self::Complex128(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Convert storage to f64 values, promoting from any numeric/bool type.
    /// Complex types extract the real part.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn to_f64_vec(&self) -> Vec<f64> {
        match self {
            Self::F64(v) => v.as_ref().clone(),
            Self::F64Inline4(v) => v.to_vec(),
            Self::F32(v) => v.iter().map(|&x| f64::from(x)).collect(),
            Self::F16(v) => v.iter().map(|&x| f64::from(x.to_f32())).collect(),
            Self::BF16(v) => v.iter().map(|&x| f64::from(x.to_f32())).collect(),
            Self::I32(v) => v.iter().map(|&x| f64::from(x)).collect(),
            Self::I64(v) => v.iter().map(|&x| x as f64).collect(),
            Self::Bool(v) => v.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect(),
            Self::QInt8(v) => v.iter().map(|&x| f64::from(x)).collect(),
            Self::QUInt8(v) => v.iter().map(|&x| f64::from(x)).collect(),
            Self::Complex64(v) => v.iter().map(|z| f64::from(z.re)).collect(),
            Self::Complex128(v) => v.iter().map(|z| z.re).collect(),
        }
    }

    /// Convert storage to f32 values, promoting from half/int/bool or demoting from f64.
    /// Complex types extract the real part.
    #[must_use]
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn to_f32_vec(&self) -> Vec<f32> {
        match self {
            Self::F32(v) => v.as_ref().clone(),
            Self::F64(v) => v.iter().map(|&x| x as f32).collect(),
            Self::F64Inline4(v) => v.iter().map(|&x| x as f32).collect(),
            Self::F16(v) => v.iter().map(|&x| x.to_f32()).collect(),
            Self::BF16(v) => v.iter().map(|&x| x.to_f32()).collect(),
            Self::I32(v) => v.iter().map(|&x| x as f32).collect(),
            Self::I64(v) => v.iter().map(|&x| x as f32).collect(),
            Self::Bool(v) => v
                .iter()
                .map(|&b| if b { 1.0_f32 } else { 0.0_f32 })
                .collect(),
            Self::QInt8(v) => v.iter().map(|&x| f32::from(x)).collect(),
            Self::QUInt8(v) => v.iter().map(|&x| f32::from(x)).collect(),
            Self::Complex64(v) => v.iter().map(|z| z.re).collect(),
            Self::Complex128(v) => v.iter().map(|z| z.re as f32).collect(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DenseTensor {
    id: u64,
    storage_id: u64,
    meta: TensorMeta,
    storage: TensorStorage,
    version: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DenseTensorError {
    Meta(TensorMetaError),
    UnsupportedDType(DType),
    UnsupportedLayout,
    UnsupportedStorageAccess {
        dtype: DType,
    },
    StorageSpanOverflow {
        storage_offset: usize,
        numel: usize,
    },
    InsufficientStorage {
        needed: usize,
        actual: usize,
    },
    ShapeOverflow {
        shape: Vec<usize>,
    },
    ShapeMismatch {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    QuantizationMismatch,
    OverlappingLayout,
    VersionOverflow,
}

impl fmt::Display for DenseTensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Meta(error) => write!(f, "invalid tensor metadata: {error}"),
            Self::UnsupportedDType(dtype) => write!(
                f,
                "unsupported tensor dtype for this storage type: {dtype:?}"
            ),
            Self::UnsupportedLayout => {
                write!(f, "dense tensor requires contiguous layout")
            }
            Self::UnsupportedStorageAccess { dtype } => write!(
                f,
                "raw f64 storage access is unsupported for tensor dtype {dtype:?}; use typed_storage() or contiguous_values_as_f64()"
            ),
            Self::StorageSpanOverflow {
                storage_offset,
                numel,
            } => write!(
                f,
                "dense tensor storage span overflow for storage_offset={storage_offset}, numel={numel}"
            ),
            Self::InsufficientStorage { needed, actual } => write!(
                f,
                "dense tensor storage length is insufficient: needed={needed}, actual={actual}"
            ),
            Self::ShapeOverflow { shape } => {
                write!(f, "dense tensor shape volume overflow for shape={shape:?}")
            }
            Self::ShapeMismatch { expected, actual } => {
                write!(
                    f,
                    "dense tensor shape mismatch: expected={expected:?}, actual={actual:?}"
                )
            }
            Self::QuantizationMismatch => {
                write!(f, "tensor copy requires matching quantization parameters")
            }
            Self::OverlappingLayout => {
                write!(f, "tensor copy destination has overlapping elements")
            }
            Self::VersionOverflow => write!(f, "dense tensor version counter overflow"),
        }
    }
}

impl std::error::Error for DenseTensorError {}

impl From<TensorMetaError> for DenseTensorError {
    fn from(value: TensorMetaError) -> Self {
        Self::Meta(value)
    }
}

fn contiguous_required_len(meta: &TensorMeta) -> Result<usize, DenseTensorError> {
    meta.storage_offset()
        .checked_add(meta.numel())
        .ok_or(DenseTensorError::StorageSpanOverflow {
            storage_offset: meta.storage_offset(),
            numel: meta.numel(),
        })
}

fn checked_shape_numel(shape: &[usize]) -> Result<usize, DenseTensorError> {
    if shape.contains(&0) {
        return Ok(0);
    }
    let mut product = 1usize;
    for &dim in shape {
        product = product
            .checked_mul(dim)
            .ok_or_else(|| DenseTensorError::ShapeOverflow {
                shape: shape.to_vec(),
            })?;
    }
    Ok(product)
}

/// A logical view can be much larger than its backing storage. Check both
/// element arithmetic and Vec's byte-capacity bound before materializing it.
fn checked_allocation_numel(
    shape: &[usize],
    element_size: usize,
) -> Result<usize, DenseTensorError> {
    if shape.contains(&0) {
        return Ok(0);
    }
    let numel = checked_shape_numel(shape)?;
    if numel
        .checked_mul(element_size)
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(DenseTensorError::ShapeOverflow {
            shape: shape.to_vec(),
        });
    }
    Ok(numel)
}

fn gather_logical_storage<T: Copy>(
    meta: &TensorMeta,
    storage: &[T],
) -> Result<Vec<T>, DenseTensorError> {
    let numel = checked_allocation_numel(meta.shape(), meta.dtype().element_size())?;
    if numel == 0 {
        return Ok(Vec::new());
    }
    if meta.is_contiguous() {
        let end = contiguous_required_len(meta)?;
        return storage
            .get(meta.storage_offset()..end)
            .map(<[T]>::to_vec)
            .ok_or(DenseTensorError::InsufficientStorage {
                needed: end,
                actual: storage.len(),
            });
    }
    let mut values = Vec::with_capacity(numel);
    let mut index = vec![0; meta.shape().len()];
    for _ in 0..numel {
        let offset = meta.storage_index_for(&index)?;
        let &value = storage
            .get(offset)
            .ok_or(DenseTensorError::InsufficientStorage {
                needed: offset.saturating_add(1),
                actual: storage.len(),
            })?;
        values.push(value);
        for dim in (0..index.len()).rev() {
            index[dim] += 1;
            if index[dim] < meta.shape()[dim] {
                break;
            }
            index[dim] = 0;
        }
    }
    Ok(values)
}

/// Infer strides for a metadata-only reshape. Walking from the innermost
/// dimension out, each run with a constant linear step can be split or merged
/// freely. A target dimension may never straddle a boundary between runs.
fn view_strides(meta: &TensorMeta, shape: &[usize]) -> Option<Vec<usize>> {
    let source = meta.shape();
    let strides = meta.strides();
    if meta.numel() == 0 {
        if source == shape {
            return Some(strides.to_vec());
        }
        let mut result = vec![1; shape.len()];
        let mut stride = 1usize;
        for dim in (0..shape.len()).rev() {
            result[dim] = stride;
            stride = stride.saturating_mul(shape[dim].max(1));
        }
        return Some(result);
    }
    if source.is_empty() {
        return Some(vec![1; shape.len()]);
    }

    let mut result = vec![0; shape.len()];
    let mut target_end = shape.len();
    let mut step = strides[source.len() - 1];
    let mut run_size = 1usize;
    for dim in (0..source.len()).rev() {
        run_size = run_size.checked_mul(source[dim])?;
        if dim > 0 && (source[dim - 1] == 1 || step.checked_mul(run_size) == Some(strides[dim - 1]))
        {
            continue;
        }

        let mut covered = 1usize;
        while target_end > 0 && (covered < run_size || shape[target_end - 1] == 1) {
            target_end -= 1;
            result[target_end] = step.checked_mul(covered)?;
            covered = covered.checked_mul(shape[target_end])?;
        }
        if covered != run_size {
            return None;
        }
        if dim > 0 {
            step = strides[dim - 1];
            run_size = 1;
        }
    }
    (target_end == 0).then_some(result)
}

enum TensorCopyPlan {
    Contiguous {
        target_start: usize,
        source_start: usize,
        len: usize,
    },
    Strided(Vec<(usize, usize)>),
}

impl TensorCopyPlan {
    fn new(target: &TensorMeta, source: &TensorMeta) -> Result<Self, DenseTensorError> {
        if target.is_contiguous() && source.is_contiguous() {
            return Ok(Self::Contiguous {
                target_start: target.storage_offset(),
                source_start: source.storage_offset(),
                len: target.numel(),
            });
        }
        let mut positions = Vec::with_capacity(target.numel());
        let mut seen = std::collections::BTreeSet::new();
        let mut index = vec![0; target.shape().len()];
        for _ in 0..target.numel() {
            let target_offset = target.storage_index_for(&index)?;
            if !seen.insert(target_offset) {
                return Err(DenseTensorError::OverlappingLayout);
            }
            positions.push((target_offset, source.storage_index_for(&index)?));
            for dim in (0..index.len()).rev() {
                index[dim] += 1;
                if index[dim] < target.shape()[dim] {
                    break;
                }
                index[dim] = 0;
            }
        }
        Ok(Self::Strided(positions))
    }

    fn copy<T: Copy>(&self, target: &mut [T], source: &[T]) {
        match self {
            Self::Contiguous {
                target_start,
                source_start,
                len,
            } => {
                target[*target_start..*target_start + *len]
                    .copy_from_slice(&source[*source_start..*source_start + *len]);
            }
            Self::Strided(positions) => {
                for &(target_offset, source_offset) in positions {
                    target[target_offset] = source[source_offset];
                }
            }
        }
    }
}

impl DenseTensor {
    pub fn from_typed_storage(
        meta: TensorMeta,
        storage: TensorStorage,
    ) -> Result<Self, DenseTensorError> {
        meta.validate()?;
        if meta.dtype() != storage.dtype() {
            return Err(DenseTensorError::UnsupportedDType(meta.dtype()));
        }
        if !meta.dtype().is_floating_point()
            && !meta.dtype().is_complex()
            && !meta.dtype().is_quantized()
            && !meta.dtype().is_integer()
            && !meta.dtype().is_bool()
        {
            return Err(DenseTensorError::UnsupportedDType(meta.dtype()));
        }

        let needed = Self::storage_span_required_len(&meta)?;
        if storage.len() < needed {
            return Err(DenseTensorError::InsufficientStorage {
                needed,
                actual: storage.len(),
            });
        }

        Ok(Self {
            id: NEXT_TENSOR_ID.fetch_add(1, Ordering::Relaxed),
            storage_id: NEXT_STORAGE_ID.fetch_add(1, Ordering::Relaxed),
            meta,
            storage,
            version: 0,
        })
    }

    pub fn from_storage(meta: TensorMeta, storage: Vec<f64>) -> Result<Self, DenseTensorError> {
        if meta.dtype() != DType::F64 {
            return Err(DenseTensorError::UnsupportedDType(meta.dtype()));
        }
        Self::from_typed_storage(meta, TensorStorage::F64(Arc::new(storage)))
    }

    pub fn from_storage_f64_inline4(
        meta: TensorMeta,
        storage: [f64; 4],
    ) -> Result<Self, DenseTensorError> {
        if meta.dtype() != DType::F64 {
            return Err(DenseTensorError::UnsupportedDType(meta.dtype()));
        }
        Self::from_typed_storage(meta, TensorStorage::F64Inline4(storage))
    }

    pub fn from_storage_f32(meta: TensorMeta, storage: Vec<f32>) -> Result<Self, DenseTensorError> {
        if meta.dtype() != DType::F32 {
            return Err(DenseTensorError::UnsupportedDType(meta.dtype()));
        }
        Self::from_typed_storage(meta, TensorStorage::F32(Arc::new(storage)))
    }

    pub fn from_storage_f16(
        meta: TensorMeta,
        storage: Vec<Float16>,
    ) -> Result<Self, DenseTensorError> {
        if meta.dtype() != DType::F16 {
            return Err(DenseTensorError::UnsupportedDType(meta.dtype()));
        }
        Self::from_typed_storage(meta, TensorStorage::F16(Arc::new(storage)))
    }

    pub fn from_storage_bf16(
        meta: TensorMeta,
        storage: Vec<BFloat16>,
    ) -> Result<Self, DenseTensorError> {
        if meta.dtype() != DType::BF16 {
            return Err(DenseTensorError::UnsupportedDType(meta.dtype()));
        }
        Self::from_typed_storage(meta, TensorStorage::BF16(Arc::new(storage)))
    }

    pub fn from_storage_i32(meta: TensorMeta, storage: Vec<i32>) -> Result<Self, DenseTensorError> {
        if meta.dtype() != DType::I32 {
            return Err(DenseTensorError::UnsupportedDType(meta.dtype()));
        }
        Self::from_typed_storage(meta, TensorStorage::I32(Arc::new(storage)))
    }

    pub fn from_storage_i64(meta: TensorMeta, storage: Vec<i64>) -> Result<Self, DenseTensorError> {
        if meta.dtype() != DType::I64 {
            return Err(DenseTensorError::UnsupportedDType(meta.dtype()));
        }
        Self::from_typed_storage(meta, TensorStorage::I64(Arc::new(storage)))
    }

    pub fn from_storage_bool(
        meta: TensorMeta,
        storage: Vec<bool>,
    ) -> Result<Self, DenseTensorError> {
        if meta.dtype() != DType::Bool {
            return Err(DenseTensorError::UnsupportedDType(meta.dtype()));
        }
        Self::from_typed_storage(meta, TensorStorage::Bool(Arc::new(storage)))
    }

    pub fn from_storage_qint8(
        meta: TensorMeta,
        storage: Vec<i8>,
    ) -> Result<Self, DenseTensorError> {
        if meta.dtype() != DType::QInt8 {
            return Err(DenseTensorError::UnsupportedDType(meta.dtype()));
        }
        Self::from_typed_storage(meta, TensorStorage::QInt8(Arc::new(storage)))
    }

    pub fn from_storage_quint8(
        meta: TensorMeta,
        storage: Vec<u8>,
    ) -> Result<Self, DenseTensorError> {
        if meta.dtype() != DType::QUInt8 {
            return Err(DenseTensorError::UnsupportedDType(meta.dtype()));
        }
        Self::from_typed_storage(meta, TensorStorage::QUInt8(Arc::new(storage)))
    }

    pub fn from_storage_complex64(
        meta: TensorMeta,
        storage: Vec<Complex64>,
    ) -> Result<Self, DenseTensorError> {
        if meta.dtype() != DType::Complex64 {
            return Err(DenseTensorError::UnsupportedDType(meta.dtype()));
        }
        Self::from_typed_storage(meta, TensorStorage::Complex64(Arc::new(storage)))
    }

    pub fn from_storage_complex128(
        meta: TensorMeta,
        storage: Vec<Complex128>,
    ) -> Result<Self, DenseTensorError> {
        if meta.dtype() != DType::Complex128 {
            return Err(DenseTensorError::UnsupportedDType(meta.dtype()));
        }
        Self::from_typed_storage(meta, TensorStorage::Complex128(Arc::new(storage)))
    }

    pub fn from_contiguous_values(
        values: Vec<f64>,
        shape: Vec<usize>,
        device: Device,
    ) -> Result<Self, DenseTensorError> {
        let meta = TensorMeta::from_shape(shape, DType::F64, device);
        Self::from_storage(meta, values)
    }

    pub fn from_contiguous_values_f32(
        values: Vec<f32>,
        shape: Vec<usize>,
        device: Device,
    ) -> Result<Self, DenseTensorError> {
        let meta = TensorMeta::from_shape(shape, DType::F32, device);
        Self::from_storage_f32(meta, values)
    }

    pub fn from_contiguous_values_f16(
        values: Vec<Float16>,
        shape: Vec<usize>,
        device: Device,
    ) -> Result<Self, DenseTensorError> {
        let meta = TensorMeta::from_shape(shape, DType::F16, device);
        Self::from_storage_f16(meta, values)
    }

    pub fn from_contiguous_values_bf16(
        values: Vec<BFloat16>,
        shape: Vec<usize>,
        device: Device,
    ) -> Result<Self, DenseTensorError> {
        let meta = TensorMeta::from_shape(shape, DType::BF16, device);
        Self::from_storage_bf16(meta, values)
    }

    pub fn from_contiguous_values_i32(
        values: Vec<i32>,
        shape: Vec<usize>,
        device: Device,
    ) -> Result<Self, DenseTensorError> {
        let meta = TensorMeta::from_shape(shape, DType::I32, device);
        Self::from_storage_i32(meta, values)
    }

    pub fn from_contiguous_values_i64(
        values: Vec<i64>,
        shape: Vec<usize>,
        device: Device,
    ) -> Result<Self, DenseTensorError> {
        let meta = TensorMeta::from_shape(shape, DType::I64, device);
        Self::from_storage_i64(meta, values)
    }

    pub fn from_contiguous_values_bool(
        values: Vec<bool>,
        shape: Vec<usize>,
        device: Device,
    ) -> Result<Self, DenseTensorError> {
        let meta = TensorMeta::from_shape(shape, DType::Bool, device);
        Self::from_storage_bool(meta, values)
    }

    pub fn from_contiguous_values_complex64(
        values: Vec<Complex64>,
        shape: Vec<usize>,
        device: Device,
    ) -> Result<Self, DenseTensorError> {
        let meta = TensorMeta::from_shape(shape, DType::Complex64, device);
        Self::from_storage_complex64(meta, values)
    }

    pub fn from_contiguous_values_complex128(
        values: Vec<Complex128>,
        shape: Vec<usize>,
        device: Device,
    ) -> Result<Self, DenseTensorError> {
        let meta = TensorMeta::from_shape(shape, DType::Complex128, device);
        Self::from_storage_complex128(meta, values)
    }

    pub fn from_contiguous_values_qint8(
        values: Vec<i8>,
        shape: Vec<usize>,
        device: Device,
        scale: f64,
        zero_point: i64,
    ) -> Result<Self, DenseTensorError> {
        let meta =
            TensorMeta::quantized_from_shape(shape, DType::QInt8, device, scale, zero_point)?;
        Self::from_storage_qint8(meta, values)
    }

    pub fn from_contiguous_values_qint8_per_channel(
        values: Vec<i8>,
        shape: Vec<usize>,
        device: Device,
        scales: Vec<f64>,
        zero_points: Vec<i64>,
        axis: usize,
    ) -> Result<Self, DenseTensorError> {
        let meta = TensorMeta::quantized_per_channel_from_shape(
            shape,
            DType::QInt8,
            device,
            scales,
            zero_points,
            axis,
        )?;
        Self::from_storage_qint8(meta, values)
    }

    pub fn from_contiguous_values_quint8(
        values: Vec<u8>,
        shape: Vec<usize>,
        device: Device,
        scale: f64,
        zero_point: i64,
    ) -> Result<Self, DenseTensorError> {
        let meta =
            TensorMeta::quantized_from_shape(shape, DType::QUInt8, device, scale, zero_point)?;
        Self::from_storage_quint8(meta, values)
    }

    pub fn from_contiguous_values_quint8_per_channel(
        values: Vec<u8>,
        shape: Vec<usize>,
        device: Device,
        scales: Vec<f64>,
        zero_points: Vec<i64>,
        axis: usize,
    ) -> Result<Self, DenseTensorError> {
        let meta = TensorMeta::quantized_per_channel_from_shape(
            shape,
            DType::QUInt8,
            device,
            scales,
            zero_points,
            axis,
        )?;
        Self::from_storage_quint8(meta, values)
    }

    fn contiguous_required_len(meta: &TensorMeta) -> Result<usize, DenseTensorError> {
        contiguous_required_len(meta)
    }

    fn storage_span_required_len(meta: &TensorMeta) -> Result<usize, DenseTensorError> {
        let mut max_linear_offset = 0usize;
        for (size, stride) in meta
            .shape()
            .iter()
            .copied()
            .zip(meta.strides().iter().copied())
        {
            if size == 0 {
                continue;
            }
            let span = stride.checked_mul(size.saturating_sub(1)).ok_or(
                DenseTensorError::StorageSpanOverflow {
                    storage_offset: meta.storage_offset(),
                    numel: meta.numel(),
                },
            )?;
            max_linear_offset = max_linear_offset.checked_add(span).ok_or(
                DenseTensorError::StorageSpanOverflow {
                    storage_offset: meta.storage_offset(),
                    numel: meta.numel(),
                },
            )?;
        }

        if meta.numel() == 0 {
            return Ok(meta.storage_offset());
        }

        let max_index = meta.storage_offset().checked_add(max_linear_offset).ok_or(
            DenseTensorError::StorageSpanOverflow {
                storage_offset: meta.storage_offset(),
                numel: meta.numel(),
            },
        )?;
        max_index
            .checked_add(1)
            .ok_or(DenseTensorError::StorageSpanOverflow {
                storage_offset: meta.storage_offset(),
                numel: meta.numel(),
            })
    }

    pub fn dispatch_values(&self) -> Result<&[f64], DenseTensorError> {
        let start = self.meta.storage_offset();
        let end = Self::storage_span_required_len(&self.meta)?;
        match &self.storage {
            TensorStorage::F64(v) => Ok(&v[start..end]),
            TensorStorage::F64Inline4(v) => Ok(&v[start..end]),
            _ => Err(DenseTensorError::UnsupportedDType(self.meta.dtype())),
        }
    }

    pub fn contiguous_values(&self) -> Result<&[f64], DenseTensorError> {
        if !self.meta.is_contiguous() {
            return Err(DenseTensorError::UnsupportedLayout);
        }
        self.dispatch_values()
    }

    pub fn contiguous_values_f32(&self) -> Result<&[f32], DenseTensorError> {
        if !self.meta.is_contiguous() {
            return Err(DenseTensorError::UnsupportedLayout);
        }
        let start = self.meta.storage_offset();
        let end = Self::storage_span_required_len(&self.meta)?;
        match &self.storage {
            TensorStorage::F32(v) => Ok(&v[start..end]),
            _ => Err(DenseTensorError::UnsupportedDType(self.meta.dtype())),
        }
    }

    pub fn contiguous_values_f16(&self) -> Result<&[Float16], DenseTensorError> {
        if !self.meta.is_contiguous() {
            return Err(DenseTensorError::UnsupportedLayout);
        }
        let start = self.meta.storage_offset();
        let end = Self::storage_span_required_len(&self.meta)?;
        match &self.storage {
            TensorStorage::F16(v) => Ok(&v[start..end]),
            _ => Err(DenseTensorError::UnsupportedDType(self.meta.dtype())),
        }
    }

    pub fn contiguous_values_bf16(&self) -> Result<&[BFloat16], DenseTensorError> {
        if !self.meta.is_contiguous() {
            return Err(DenseTensorError::UnsupportedLayout);
        }
        let start = self.meta.storage_offset();
        let end = Self::storage_span_required_len(&self.meta)?;
        match &self.storage {
            TensorStorage::BF16(v) => Ok(&v[start..end]),
            _ => Err(DenseTensorError::UnsupportedDType(self.meta.dtype())),
        }
    }

    pub fn contiguous_values_i32(&self) -> Result<&[i32], DenseTensorError> {
        if !self.meta.is_contiguous() {
            return Err(DenseTensorError::UnsupportedLayout);
        }
        let start = self.meta.storage_offset();
        let end = Self::storage_span_required_len(&self.meta)?;
        match &self.storage {
            TensorStorage::I32(v) => Ok(&v[start..end]),
            _ => Err(DenseTensorError::UnsupportedDType(self.meta.dtype())),
        }
    }

    pub fn contiguous_values_i64(&self) -> Result<&[i64], DenseTensorError> {
        if !self.meta.is_contiguous() {
            return Err(DenseTensorError::UnsupportedLayout);
        }
        let start = self.meta.storage_offset();
        let end = Self::storage_span_required_len(&self.meta)?;
        match &self.storage {
            TensorStorage::I64(v) => Ok(&v[start..end]),
            _ => Err(DenseTensorError::UnsupportedDType(self.meta.dtype())),
        }
    }

    pub fn contiguous_values_bool(&self) -> Result<&[bool], DenseTensorError> {
        if !self.meta.is_contiguous() {
            return Err(DenseTensorError::UnsupportedLayout);
        }
        let start = self.meta.storage_offset();
        let end = Self::storage_span_required_len(&self.meta)?;
        match &self.storage {
            TensorStorage::Bool(v) => Ok(&v[start..end]),
            _ => Err(DenseTensorError::UnsupportedDType(self.meta.dtype())),
        }
    }

    pub fn contiguous_values_complex64(&self) -> Result<&[Complex64], DenseTensorError> {
        if !self.meta.is_contiguous() {
            return Err(DenseTensorError::UnsupportedLayout);
        }
        let start = self.meta.storage_offset();
        let end = Self::storage_span_required_len(&self.meta)?;
        match &self.storage {
            TensorStorage::Complex64(v) => Ok(&v[start..end]),
            _ => Err(DenseTensorError::UnsupportedDType(self.meta.dtype())),
        }
    }

    pub fn contiguous_values_complex128(&self) -> Result<&[Complex128], DenseTensorError> {
        if !self.meta.is_contiguous() {
            return Err(DenseTensorError::UnsupportedLayout);
        }
        let start = self.meta.storage_offset();
        let end = Self::storage_span_required_len(&self.meta)?;
        match &self.storage {
            TensorStorage::Complex128(v) => Ok(&v[start..end]),
            _ => Err(DenseTensorError::UnsupportedDType(self.meta.dtype())),
        }
    }

    /// Mutable view of a contiguous f32 tensor's values — the in-place counterpart
    /// of [`Self::contiguous_values_f32`]. Lets an inference-only consumer rewrite a
    /// dead intermediate's storage (e.g. a fused softmax / GELU) without
    /// materializing a fresh tensor. The caller is responsible for the value being
    /// used as a single-owner intermediate (no aliasing tape node depends on the
    /// pre-mutation contents).
    pub fn contiguous_values_f32_mut(&mut self) -> Result<&mut [f32], DenseTensorError> {
        if !self.meta.is_contiguous() {
            return Err(DenseTensorError::UnsupportedLayout);
        }
        let start = self.meta.storage_offset();
        let end = Self::storage_span_required_len(&self.meta)?;
        let dtype = self.meta.dtype();
        match &mut self.storage {
            // `make_mut` mutates in place when this is the sole owner (the common
            // case for a fresh single-use intermediate) and performs a safe
            // copy-on-write clone if the storage is shared, so no other tensor's
            // values are ever clobbered.
            TensorStorage::F32(v) => Ok(&mut Arc::make_mut(v)[start..end]),
            _ => Err(DenseTensorError::UnsupportedDType(dtype)),
        }
    }

    pub fn contiguous_values_qint8(&self) -> Result<&[i8], DenseTensorError> {
        if !self.meta.is_contiguous() {
            return Err(DenseTensorError::UnsupportedLayout);
        }
        let start = self.meta.storage_offset();
        let end = Self::storage_span_required_len(&self.meta)?;
        match &self.storage {
            TensorStorage::QInt8(v) => Ok(&v[start..end]),
            _ => Err(DenseTensorError::UnsupportedDType(self.meta.dtype())),
        }
    }

    pub fn contiguous_values_quint8(&self) -> Result<&[u8], DenseTensorError> {
        if !self.meta.is_contiguous() {
            return Err(DenseTensorError::UnsupportedLayout);
        }
        let start = self.meta.storage_offset();
        let end = Self::storage_span_required_len(&self.meta)?;
        match &self.storage {
            TensorStorage::QUInt8(v) => Ok(&v[start..end]),
            _ => Err(DenseTensorError::UnsupportedDType(self.meta.dtype())),
        }
    }

    /// Returns contiguous values as f64, converting from any float type.
    /// Used by backward pass to keep gradient computation in f64.
    pub fn contiguous_values_as_f64(&self) -> Result<Vec<f64>, DenseTensorError> {
        if !self.meta.is_contiguous() {
            return Err(DenseTensorError::UnsupportedLayout);
        }
        let start = self.meta.storage_offset();
        let end = Self::storage_span_required_len(&self.meta)?;
        match &self.storage {
            TensorStorage::F64(v) => Ok(v[start..end].to_vec()),
            TensorStorage::F64Inline4(v) => Ok(v[start..end].to_vec()),
            TensorStorage::F32(v) => Ok(v[start..end].iter().map(|&x| f64::from(x)).collect()),
            TensorStorage::F16(v) => Ok(v[start..end]
                .iter()
                .map(|&x| f64::from(x.to_f32()))
                .collect()),
            TensorStorage::BF16(v) => Ok(v[start..end]
                .iter()
                .map(|&x| f64::from(x.to_f32()))
                .collect()),
            TensorStorage::I32(v) => Ok(v[start..end].iter().map(|&x| f64::from(x)).collect()),
            #[allow(clippy::cast_precision_loss)]
            TensorStorage::I64(v) => Ok(v[start..end].iter().map(|&x| x as f64).collect()),
            TensorStorage::Bool(v) => Ok(v[start..end]
                .iter()
                .map(|&b| if b { 1.0 } else { 0.0 })
                .collect()),
            TensorStorage::Complex64(v) => {
                Ok(v[start..end].iter().map(|z| f64::from(z.re)).collect())
            }
            TensorStorage::Complex128(v) => Ok(v[start..end].iter().map(|z| z.re).collect()),
            TensorStorage::QInt8(v) => Ok(v[start..end].iter().map(|&x| f64::from(x)).collect()),
            TensorStorage::QUInt8(v) => Ok(v[start..end].iter().map(|&x| f64::from(x)).collect()),
        }
    }

    fn contiguous_complex_values_as_complex128(&self) -> Result<Vec<Complex128>, DenseTensorError> {
        if !self.meta.is_contiguous() {
            return Err(DenseTensorError::UnsupportedLayout);
        }
        let start = self.meta.storage_offset();
        let end = Self::storage_span_required_len(&self.meta)?;
        match &self.storage {
            TensorStorage::Complex64(v) => Ok(v[start..end]
                .iter()
                .map(|z| Complex128::new(f64::from(z.re), f64::from(z.im)))
                .collect()),
            TensorStorage::Complex128(v) => Ok(v[start..end].to_vec()),
            _ => Err(DenseTensorError::UnsupportedDType(self.meta.dtype())),
        }
    }

    pub fn dequantized_values_as_f64(&self) -> Result<Vec<f64>, DenseTensorError> {
        if !self.meta.is_contiguous() {
            return Err(DenseTensorError::UnsupportedLayout);
        }
        let Some(qparams) = self.meta.quantization() else {
            return Err(DenseTensorError::UnsupportedDType(self.meta.dtype()));
        };
        let start = self.meta.storage_offset();
        let end = Self::storage_span_required_len(&self.meta)?;
        // Per-channel layout (`channel_count` = shape[axis], `inner` =
        // shape[axis+1..].product()) is shape/axis-derived, NOT element-dependent.
        // Hoist it out of the per-element closure so the inner-dims product loop
        // runs ONCE instead of for every element (was O(numel * rank); now O(numel)
        // + O(rank) once). Bit-for-bit identical to the prior `channel_index_for_flat`
        // path: the same Option checks and the same per-element index formula
        // `(flat_idx / inner) % channel_count` are preserved, only the product
        // recomputation moves out.
        let rank = self.meta.shape().len();
        let channel_layout = qparams.axis().map(|axis| {
            let shape = self.meta.shape();
            let channel_count = shape.get(axis).copied();
            let inner = shape
                .get(axis.saturating_add(1)..)
                .map(|rest| rest.iter().copied().product::<usize>());
            (axis, channel_count, inner)
        });
        let dequantize = |flat_idx: usize, qvalue: f64| -> Result<f64, DenseTensorError> {
            let channel = match channel_layout {
                Some((axis, channel_count, inner)) => {
                    let invalid_axis = || {
                        DenseTensorError::Meta(TensorMetaError::InvalidQuantizationAxis {
                            axis,
                            rank,
                        })
                    };
                    let channel_count = channel_count.ok_or_else(invalid_axis)?;
                    let inner = inner.ok_or_else(invalid_axis)?;
                    if channel_count == 0 || inner == 0 {
                        return Err(invalid_axis());
                    }
                    (flat_idx / inner) % channel_count
                }
                None => 0,
            };
            let scale = qparams.scale_at(channel).ok_or(DenseTensorError::Meta(
                TensorMetaError::QuantizationChannelCountMismatch {
                    axis: qparams.axis().unwrap_or(0),
                    expected: qparams.len(),
                    actual: channel.saturating_add(1),
                },
            ))?;
            let zero_point = qparams
                .zero_point_at(channel)
                .ok_or(DenseTensorError::Meta(
                    TensorMetaError::QuantizationVectorLengthMismatch {
                        scales: qparams.scale_bits.len(),
                        zero_points: qparams.zero_points.len(),
                    },
                ))?;
            // frankentorch-9rvxq: compute in f32 and widen ONCE, matching
            // `torch.Tensor.dequantize()`, which produces float32 — callers wanting f64 widen
            // afterwards, so torch's f32 rounding is baked into the value. Doing this in f64 is
            // strictly MORE accurate and therefore diverges: a quantized linear consuming
            // f64-dequantized weights landed 1.16e-6 off torch on an f64 dot product, because
            // every weight carried ~16 significant digits here against torch's ~7. Verified
            // bit-exact (full-tensor equality, not a tolerance) against
            // `torch.quantize_per_tensor(...).dequantize()`. Being more precise than the
            // reference is still a parity bug when the reference's rounding is observable.
            #[allow(clippy::cast_possible_truncation)]
            let scale = scale as f32;
            #[allow(clippy::cast_precision_loss)]
            let zero_point = zero_point as f32;
            #[allow(clippy::cast_possible_truncation)]
            let qvalue = qvalue as f32;
            Ok(f64::from((qvalue - zero_point) * scale))
        };
        match &self.storage {
            TensorStorage::QInt8(v) => Ok(v[start..end]
                .iter()
                .enumerate()
                .map(|(flat_idx, &q)| dequantize(flat_idx, f64::from(q)))
                .collect::<Result<Vec<_>, _>>()?),
            TensorStorage::QUInt8(v) => Ok(v[start..end]
                .iter()
                .enumerate()
                .map(|(flat_idx, &q)| dequantize(flat_idx, f64::from(q)))
                .collect::<Result<Vec<_>, _>>()?),
            _ => Err(DenseTensorError::UnsupportedDType(self.meta.dtype())),
        }
    }

    #[must_use]
    pub fn typed_storage(&self) -> &TensorStorage {
        &self.storage
    }

    /// Returns the raw f64 storage slice.
    ///
    /// This is only available for `F64` tensors. Callers that need a dtype-agnostic
    /// path should use `typed_storage()` or `contiguous_values_as_f64()`.
    pub fn storage(&self) -> Result<&[f64], DenseTensorError> {
        match &self.storage {
            TensorStorage::F64(v) => Ok(v.as_slice()),
            TensorStorage::F64Inline4(v) => Ok(v.as_slice()),
            other => Err(DenseTensorError::UnsupportedStorageAccess {
                dtype: other.dtype(),
            }),
        }
    }

    #[must_use]
    pub fn meta(&self) -> &TensorMeta {
        &self.meta
    }

    #[must_use]
    pub fn id(&self) -> u64 {
        self.id
    }

    #[must_use]
    pub fn storage_id(&self) -> u64 {
        self.storage_id
    }

    #[must_use]
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Materialize logical row-major storage without converting any values.
    ///
    /// The result has zero storage offset and contiguous strides, preserving
    /// shape, dtype, device, quantization parameters and every stored bit. A
    /// tensor that already owns a compact contiguous span shares its storage
    /// through copy-on-write; views are copied without their backing padding.
    pub fn to_contiguous(&self) -> Result<Self, DenseTensorError> {
        if self.meta.is_contiguous()
            && self.meta.storage_offset() == 0
            && self.storage.len() == self.meta.numel()
        {
            return Ok(self.clone());
        }
        let mut meta = TensorMeta::from_shape(
            self.meta.shape().to_vec(),
            self.meta.dtype(),
            self.meta.device(),
        );
        if let Some(quantization) = self.meta.quantization() {
            meta = meta.with_quantization(quantization.clone());
        }
        macro_rules! gather {
            ($values:expr, $variant:ident) => {
                TensorStorage::$variant(Arc::new(gather_logical_storage(&self.meta, $values)?))
            };
        }
        let storage = match &self.storage {
            TensorStorage::F64(values) => gather!(values, F64),
            TensorStorage::F64Inline4(values) => gather!(values, F64),
            TensorStorage::F32(values) => gather!(values, F32),
            TensorStorage::F16(values) => gather!(values, F16),
            TensorStorage::BF16(values) => gather!(values, BF16),
            TensorStorage::I32(values) => gather!(values, I32),
            TensorStorage::I64(values) => gather!(values, I64),
            TensorStorage::Bool(values) => gather!(values, Bool),
            TensorStorage::Complex64(values) => gather!(values, Complex64),
            TensorStorage::Complex128(values) => gather!(values, Complex128),
            TensorStorage::QInt8(values) => gather!(values, QInt8),
            TensorStorage::QUInt8(values) => gather!(values, QUInt8),
        };
        Self::from_typed_storage(meta, storage)
    }

    /// Cast this tensor to a different floating-point, discrete (I32/I64/Bool),
    /// or complex dtype. Quantized targets (`QInt8`/`QUInt8`) remain rejected
    /// because quantization requires explicit scale and zero-point parameters.
    pub fn to_dtype(&self, dtype: DType) -> Result<Self, DenseTensorError> {
        if !dtype.is_floating_point()
            && !dtype.is_complex()
            && !dtype.is_integer()
            && !dtype.is_bool()
        {
            return Err(DenseTensorError::UnsupportedDType(dtype));
        }
        if self.meta.dtype() == dtype {
            return Ok(self.clone());
        }
        let new_meta =
            TensorMeta::from_shape(self.meta.shape().to_vec(), dtype, self.meta.device());
        let compact;
        let source = if self.meta.is_contiguous() {
            self
        } else {
            compact = self.to_contiguous()?;
            &compact
        };
        let start = source.meta.storage_offset();
        let end = Self::storage_span_required_len(&source.meta)?;

        // PyTorch CPU (x86_64) float-to-integer truncation semantics:
        // finite values whose truncated value lies within the signed target
        // range truncate toward zero; NaN / +/-Inf / out-of-range values yield
        // the signed minimum sentinel (`i32::MIN` / `i64::MIN`).
        let f64_to_i32 = |v: f64| -> i32 {
            let t = v.trunc();
            if t.is_finite() && (-2_147_483_648.0..=2_147_483_647.0).contains(&t) {
                #[allow(clippy::cast_possible_truncation)]
                {
                    t as i32
                }
            } else {
                i32::MIN
            }
        };
        let f64_to_i64 = |v: f64| -> i64 {
            let t = v.trunc();
            if t.is_finite()
                && (-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0).contains(&t)
            {
                #[allow(clippy::cast_possible_truncation)]
                {
                    t as i64
                }
            } else {
                i64::MIN
            }
        };

        let as_f64 = || {
            if source.meta.dtype().is_quantized() {
                source.dequantized_values_as_f64()
            } else {
                source.contiguous_values_as_f64()
            }
        };
        let as_f32 = || -> Result<Vec<f32>, DenseTensorError> {
            #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
            match &source.storage {
                TensorStorage::F32(v) => Ok(v[start..end].to_vec()),
                TensorStorage::I32(v) => Ok(v[start..end].iter().map(|&x| x as f32).collect()),
                TensorStorage::I64(v) => Ok(v[start..end].iter().map(|&x| x as f32).collect()),
                TensorStorage::Bool(v) => Ok(v[start..end]
                    .iter()
                    .map(|&b| if b { 1.0_f32 } else { 0.0_f32 })
                    .collect()),
                _ => Ok(as_f64()?.into_iter().map(|value| value as f32).collect()),
            }
        };
        let as_complex128 = || -> Result<Vec<Complex128>, DenseTensorError> {
            if source.meta.dtype().is_complex() {
                source.contiguous_complex_values_as_complex128()
            } else {
                Ok(as_f64()?
                    .into_iter()
                    .map(|r| Complex128::new(r, 0.0))
                    .collect())
            }
        };

        let new_storage = match dtype {
            DType::F64 => TensorStorage::F64(Arc::new(as_f64()?)),
            DType::F32 => TensorStorage::F32(Arc::new(as_f32()?)),
            DType::F16 => {
                let vals: Vec<Float16> = match &source.storage {
                    #[allow(clippy::cast_precision_loss)]
                    TensorStorage::I64(v) => v[start..end]
                        .iter()
                        .map(|&x| Float16::from_f64(x as f64))
                        .collect(),
                    TensorStorage::I32(v) => v[start..end]
                        .iter()
                        .map(|&x| Float16::from_f64(f64::from(x)))
                        .collect(),
                    TensorStorage::Bool(v) => v[start..end]
                        .iter()
                        .map(|&b| Float16::from_f32(if b { 1.0_f32 } else { 0.0_f32 }))
                        .collect(),
                    _ => as_f32()?.into_iter().map(Float16::from_f32).collect(),
                };
                TensorStorage::F16(Arc::new(vals))
            }
            DType::BF16 => {
                let vals: Vec<BFloat16> = match &source.storage {
                    #[allow(clippy::cast_precision_loss)]
                    TensorStorage::I64(v) => v[start..end]
                        .iter()
                        .map(|&x| BFloat16::from_f64(x as f64))
                        .collect(),
                    TensorStorage::I32(v) => v[start..end]
                        .iter()
                        .map(|&x| BFloat16::from_f64(f64::from(x)))
                        .collect(),
                    TensorStorage::Bool(v) => v[start..end]
                        .iter()
                        .map(|&b| BFloat16::from_f32(if b { 1.0_f32 } else { 0.0_f32 }))
                        .collect(),
                    _ => as_f32()?.into_iter().map(BFloat16::from_f32).collect(),
                };
                TensorStorage::BF16(Arc::new(vals))
            }
            DType::I32 => {
                let vals: Vec<i32> = match &source.storage {
                    TensorStorage::I32(v) => v[start..end].to_vec(),
                    #[allow(clippy::cast_possible_truncation)]
                    TensorStorage::I64(v) => v[start..end].iter().map(|&x| x as i32).collect(),
                    TensorStorage::Bool(v) => v[start..end].iter().map(|&b| i32::from(b)).collect(),
                    TensorStorage::F64(v) => v[start..end].iter().map(|&x| f64_to_i32(x)).collect(),
                    TensorStorage::F64Inline4(v) => {
                        v[start..end].iter().map(|&x| f64_to_i32(x)).collect()
                    }
                    TensorStorage::F32(v) => v[start..end]
                        .iter()
                        .map(|&x| f64_to_i32(f64::from(x)))
                        .collect(),
                    TensorStorage::F16(v) => v[start..end]
                        .iter()
                        .map(|&x| f64_to_i32(f64::from(x.to_f32())))
                        .collect(),
                    TensorStorage::BF16(v) => v[start..end]
                        .iter()
                        .map(|&x| f64_to_i32(f64::from(x.to_f32())))
                        .collect(),
                    TensorStorage::QInt8(_) | TensorStorage::QUInt8(_) => {
                        as_f64()?.into_iter().map(f64_to_i32).collect()
                    }
                    TensorStorage::Complex64(_) | TensorStorage::Complex128(_) => {
                        return Err(DenseTensorError::UnsupportedDType(source.meta.dtype()));
                    }
                };
                TensorStorage::I32(Arc::new(vals))
            }
            DType::I64 => {
                let vals: Vec<i64> = match &source.storage {
                    TensorStorage::I64(v) => v[start..end].to_vec(),
                    TensorStorage::I32(v) => v[start..end].iter().map(|&x| i64::from(x)).collect(),
                    TensorStorage::Bool(v) => v[start..end].iter().map(|&b| i64::from(b)).collect(),
                    TensorStorage::F64(v) => v[start..end].iter().map(|&x| f64_to_i64(x)).collect(),
                    TensorStorage::F64Inline4(v) => {
                        v[start..end].iter().map(|&x| f64_to_i64(x)).collect()
                    }
                    TensorStorage::F32(v) => v[start..end]
                        .iter()
                        .map(|&x| f64_to_i64(f64::from(x)))
                        .collect(),
                    TensorStorage::F16(v) => v[start..end]
                        .iter()
                        .map(|&x| f64_to_i64(f64::from(x.to_f32())))
                        .collect(),
                    TensorStorage::BF16(v) => v[start..end]
                        .iter()
                        .map(|&x| f64_to_i64(f64::from(x.to_f32())))
                        .collect(),
                    TensorStorage::QInt8(_) | TensorStorage::QUInt8(_) => {
                        as_f64()?.into_iter().map(f64_to_i64).collect()
                    }
                    TensorStorage::Complex64(_) | TensorStorage::Complex128(_) => {
                        return Err(DenseTensorError::UnsupportedDType(source.meta.dtype()));
                    }
                };
                TensorStorage::I64(Arc::new(vals))
            }
            DType::Bool => {
                let vals: Vec<bool> = match &source.storage {
                    TensorStorage::Bool(v) => v[start..end].to_vec(),
                    TensorStorage::I32(v) => v[start..end].iter().map(|&x| x != 0).collect(),
                    TensorStorage::I64(v) => v[start..end].iter().map(|&x| x != 0).collect(),
                    TensorStorage::F64(v) => v[start..end].iter().map(|&x| x != 0.0).collect(),
                    TensorStorage::F64Inline4(v) => {
                        v[start..end].iter().map(|&x| x != 0.0).collect()
                    }
                    TensorStorage::F32(v) => v[start..end].iter().map(|&x| x != 0.0).collect(),
                    TensorStorage::F16(v) => {
                        v[start..end].iter().map(|&x| x.to_f32() != 0.0).collect()
                    }
                    TensorStorage::BF16(v) => {
                        v[start..end].iter().map(|&x| x.to_f32() != 0.0).collect()
                    }
                    TensorStorage::Complex64(v) => v[start..end]
                        .iter()
                        .map(|z| z.re != 0.0 || z.im != 0.0)
                        .collect(),
                    TensorStorage::Complex128(v) => v[start..end]
                        .iter()
                        .map(|z| z.re != 0.0 || z.im != 0.0)
                        .collect(),
                    TensorStorage::QInt8(_) | TensorStorage::QUInt8(_) => {
                        as_f64()?.into_iter().map(|x| x != 0.0).collect()
                    }
                };
                TensorStorage::Bool(Arc::new(vals))
            }
            DType::Complex64 => {
                let vals: Vec<Complex64> = if self.meta.dtype().is_complex() {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
                    {
                        as_complex128()?
                            .into_iter()
                            .map(|z| Complex64::new(z.re as f32, z.im as f32))
                            .collect()
                    }
                } else {
                    as_f32()?
                        .into_iter()
                        .map(|r| Complex64::new(r, 0.0))
                        .collect()
                };
                TensorStorage::Complex64(Arc::new(vals))
            }
            DType::Complex128 => {
                let vals: Vec<Complex128> = as_complex128()?;
                TensorStorage::Complex128(Arc::new(vals))
            }
            _ => return Err(DenseTensorError::UnsupportedDType(dtype)),
        };
        Self::from_typed_storage(new_meta, new_storage)
    }

    /// Update the contiguous values in-place and bump the version counter.
    ///
    /// The new values must exactly match the length of the contiguous slice.
    pub fn update_contiguous_values(&mut self, new_values: &[f64]) -> Result<(), DenseTensorError> {
        if !self.meta.is_contiguous() {
            return Err(DenseTensorError::UnsupportedLayout);
        }
        let start = self.meta.storage_offset();
        let end = Self::contiguous_required_len(&self.meta)?;
        match &mut self.storage {
            TensorStorage::F64(v) => {
                let buf = Arc::make_mut(v);
                let slice = &mut buf[start..end];
                if new_values.len() != slice.len() {
                    return Err(DenseTensorError::InsufficientStorage {
                        needed: slice.len(),
                        actual: new_values.len(),
                    });
                }
                slice.copy_from_slice(new_values);
            }
            TensorStorage::F64Inline4(v) => {
                let slice = &mut v[start..end];
                if new_values.len() != slice.len() {
                    return Err(DenseTensorError::InsufficientStorage {
                        needed: slice.len(),
                        actual: new_values.len(),
                    });
                }
                slice.copy_from_slice(new_values);
            }
            _ => {
                return Err(DenseTensorError::UnsupportedDType(self.meta.dtype()));
            }
        }
        self.version += 1;
        Ok(())
    }

    /// Mutate the contiguous f64 values in-place and bump the version counter.
    pub fn update_contiguous_values_with<F>(&mut self, update: F) -> Result<(), DenseTensorError>
    where
        F: FnOnce(&mut [f64]),
    {
        if !self.meta.is_contiguous() {
            return Err(DenseTensorError::UnsupportedLayout);
        }
        let start = self.meta.storage_offset();
        let end = Self::contiguous_required_len(&self.meta)?;
        match &mut self.storage {
            TensorStorage::F64(v) => {
                let buf = Arc::make_mut(v);
                update(&mut buf[start..end]);
            }
            TensorStorage::F64Inline4(v) => {
                update(&mut v[start..end]);
            }
            _ => {
                return Err(DenseTensorError::UnsupportedDType(self.meta.dtype()));
            }
        }
        self.version += 1;
        Ok(())
    }

    /// Transform the contiguous f32 values in place, the f32 twin of
    /// [`Self::update_contiguous_values_with`] — `frankentorch-f32-inplace-accessor-gap-5fxq2`.
    ///
    /// WHY THIS EXISTS RATHER THAN `contiguous_values_f32_mut`. That accessor already hands out
    /// `&mut [f32]`, so an in-place f32 op could have used it — but it does NOT bump `version`,
    /// and a silent in-place mutation that leaves the version unchanged is precisely the defect
    /// `[bug][autograd] no version check at backward` describes. This entry point mutates and
    /// bumps, exactly as the f64 twin does, so the two dtypes cannot drift apart on the
    /// invariant that matters most here.
    ///
    /// MEASURED MOTIVE. `apply_tensor_unary_in_place` had to do clone -> map -> writeback on f32
    /// for want of this function, and its cost is not the extra passes people assumed: an
    /// in-call decomposition of f32 `exp_` at 4,194,304 elements put **69.2% in the `to_vec`
    /// clone** (10.653 ms), 20.2% in the map and 10.6% in the writeback. The clone is a fresh
    /// 16 MB allocation whose first touch is serial page faults, which is why the f32 arm ran
    /// 9.6-11.2x its f64 twin while moving HALF the bytes. This function removes the allocation
    /// entirely rather than making it cheaper.
    ///
    /// `Arc::make_mut` keeps the copy-on-write contract: sole owner mutates in place, shared
    /// storage is cloned first, so no other tensor's values are ever clobbered.
    pub fn update_contiguous_values_f32_with<F>(
        &mut self,
        update: F,
    ) -> Result<(), DenseTensorError>
    where
        F: FnOnce(&mut [f32]),
    {
        if !self.meta.is_contiguous() {
            return Err(DenseTensorError::UnsupportedLayout);
        }
        let start = self.meta.storage_offset();
        let end = Self::contiguous_required_len(&self.meta)?;
        match &mut self.storage {
            TensorStorage::F32(v) => {
                let buf = Arc::make_mut(v);
                update(&mut buf[start..end]);
            }
            _ => {
                return Err(DenseTensorError::UnsupportedDType(self.meta.dtype()));
            }
        }
        self.version += 1;
        Ok(())
    }

    /// Update the contiguous f32 values in-place and bump the version counter.
    pub fn update_contiguous_values_f32(
        &mut self,
        new_values: &[f32],
    ) -> Result<(), DenseTensorError> {
        if !self.meta.is_contiguous() {
            return Err(DenseTensorError::UnsupportedLayout);
        }
        let start = self.meta.storage_offset();
        let end = Self::contiguous_required_len(&self.meta)?;
        match &mut self.storage {
            TensorStorage::F32(v) => {
                let buf = Arc::make_mut(v);
                let slice = &mut buf[start..end];
                if new_values.len() != slice.len() {
                    return Err(DenseTensorError::InsufficientStorage {
                        needed: slice.len(),
                        actual: new_values.len(),
                    });
                }
                slice.copy_from_slice(new_values);
            }
            _ => {
                return Err(DenseTensorError::UnsupportedDType(self.meta.dtype()));
            }
        }
        self.version += 1;
        Ok(())
    }

    /// Copy logical elements without converting their dtype or changing this
    /// tensor's identity, device, shape, strides, offset or quantization metadata.
    ///
    /// All storage types are copied exactly, including NaN payloads and signed
    /// zero. Source views and non-overlapping destination views are supported;
    /// storage outside the destination view is untouched. Validation precedes
    /// every write, and a successful copy increments the destination version.
    pub fn copy_values_from(&mut self, source: &Self) -> Result<(), DenseTensorError> {
        if self.meta.shape() != source.meta.shape() {
            return Err(DenseTensorError::ShapeMismatch {
                expected: self.meta.shape().to_vec(),
                actual: source.meta.shape().to_vec(),
            });
        }
        if self.meta.dtype() != source.meta.dtype() {
            return Err(DenseTensorError::UnsupportedDType(source.meta.dtype()));
        }
        if self.meta.quantization() != source.meta.quantization() {
            return Err(DenseTensorError::QuantizationMismatch);
        }
        let version = self
            .version
            .checked_add(1)
            .ok_or(DenseTensorError::VersionOverflow)?;
        let plan = TensorCopyPlan::new(&self.meta, &source.meta)?;
        match (&mut self.storage, &source.storage) {
            (TensorStorage::F64(target), TensorStorage::F64(values)) => {
                plan.copy(Arc::make_mut(target).as_mut_slice(), values)
            }
            (TensorStorage::F64(target), TensorStorage::F64Inline4(values)) => {
                plan.copy(Arc::make_mut(target).as_mut_slice(), values)
            }
            (TensorStorage::F64Inline4(target), TensorStorage::F64(values)) => {
                plan.copy(target, values)
            }
            (TensorStorage::F64Inline4(target), TensorStorage::F64Inline4(values)) => {
                plan.copy(target, values)
            }
            (TensorStorage::F32(target), TensorStorage::F32(values)) => {
                plan.copy(Arc::make_mut(target).as_mut_slice(), values)
            }
            (TensorStorage::F16(target), TensorStorage::F16(values)) => {
                plan.copy(Arc::make_mut(target).as_mut_slice(), values)
            }
            (TensorStorage::BF16(target), TensorStorage::BF16(values)) => {
                plan.copy(Arc::make_mut(target).as_mut_slice(), values)
            }
            (TensorStorage::I32(target), TensorStorage::I32(values)) => {
                plan.copy(Arc::make_mut(target).as_mut_slice(), values)
            }
            (TensorStorage::I64(target), TensorStorage::I64(values)) => {
                plan.copy(Arc::make_mut(target).as_mut_slice(), values)
            }
            (TensorStorage::Bool(target), TensorStorage::Bool(values)) => {
                plan.copy(Arc::make_mut(target).as_mut_slice(), values)
            }
            (TensorStorage::Complex64(target), TensorStorage::Complex64(values)) => {
                plan.copy(Arc::make_mut(target).as_mut_slice(), values)
            }
            (TensorStorage::Complex128(target), TensorStorage::Complex128(values)) => {
                plan.copy(Arc::make_mut(target).as_mut_slice(), values)
            }
            (TensorStorage::QInt8(target), TensorStorage::QInt8(values)) => {
                plan.copy(Arc::make_mut(target).as_mut_slice(), values)
            }
            (TensorStorage::QUInt8(target), TensorStorage::QUInt8(values)) => {
                plan.copy(Arc::make_mut(target).as_mut_slice(), values)
            }
            _ => return Err(DenseTensorError::UnsupportedDType(source.meta.dtype())),
        }
        self.version = version;
        Ok(())
    }

    /// Create a view of this tensor with a new shape.
    /// The view shares the same underlying storage (zero-copy).
    /// Each target dimension must fit within a run of compatible source strides.
    pub fn view(&self, new_shape: Vec<usize>) -> Result<Self, DenseTensorError> {
        let new_numel = checked_shape_numel(&new_shape)?;
        if new_numel != self.meta.numel() {
            return Err(DenseTensorError::InsufficientStorage {
                needed: new_numel,
                actual: self.meta.numel(),
            });
        }
        let new_meta = TensorMeta {
            strides: view_strides(&self.meta, &new_shape)
                .ok_or(DenseTensorError::UnsupportedLayout)?,
            shape: new_shape,
            numel: new_numel,
            storage_offset: self.meta.storage_offset(),
            dtype: self.meta.dtype(),
            device: self.meta.device(),
            quantization: self.meta.quantization.clone(),
        };
        new_meta.validate()?;
        Ok(Self {
            id: NEXT_TENSOR_ID.fetch_add(1, Ordering::Relaxed),
            storage_id: self.storage_id, // same storage
            meta: new_meta,
            storage: self.storage.clone(), // Arc clone = cheap refcount bump
            version: self.version,
        })
    }

    /// Returns true if this tensor shares storage with another.
    #[must_use]
    pub fn shares_storage_with(&self, other: &Self) -> bool {
        self.storage_id == other.storage_id
    }
}

// ── Integer Tensor Types ───────────────────────────────────────────────

/// Dense tensor backed by `Vec<i64>` storage.
///
/// Integer tensors do NOT participate in autograd (`requires_grad` is always false).
/// They are used for indexing, class labels, and shape operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DenseI64Tensor {
    id: u64,
    storage_id: u64,
    meta: TensorMeta,
    storage: Vec<i64>,
    version: u64,
}

impl DenseI64Tensor {
    pub fn from_storage(meta: TensorMeta, storage: Vec<i64>) -> Result<Self, DenseTensorError> {
        meta.validate()?;
        if meta.dtype() != DType::I64 {
            return Err(DenseTensorError::UnsupportedDType(meta.dtype()));
        }
        if !meta.is_contiguous() {
            return Err(DenseTensorError::UnsupportedLayout);
        }
        let needed = contiguous_required_len(&meta)?;
        if storage.len() < needed {
            return Err(DenseTensorError::InsufficientStorage {
                needed,
                actual: storage.len(),
            });
        }
        Ok(Self {
            id: NEXT_TENSOR_ID.fetch_add(1, Ordering::Relaxed),
            storage_id: NEXT_STORAGE_ID.fetch_add(1, Ordering::Relaxed),
            meta,
            storage,
            version: 0,
        })
    }

    pub fn from_contiguous_values(
        values: Vec<i64>,
        shape: Vec<usize>,
        device: Device,
    ) -> Result<Self, DenseTensorError> {
        let meta = TensorMeta::from_shape(shape, DType::I64, device);
        Self::from_storage(meta, values)
    }

    #[must_use]
    pub fn id(&self) -> u64 {
        self.id
    }

    #[must_use]
    pub fn storage_id(&self) -> u64 {
        self.storage_id
    }

    #[must_use]
    pub fn meta(&self) -> &TensorMeta {
        &self.meta
    }

    #[must_use]
    pub fn storage(&self) -> &[i64] {
        &self.storage
    }

    /// Return the contiguous values slice.
    pub fn contiguous_values(&self) -> Result<&[i64], DenseTensorError> {
        if !self.meta.is_contiguous() {
            return Err(DenseTensorError::UnsupportedLayout);
        }
        let start = self.meta.storage_offset();
        let end = contiguous_required_len(&self.meta)?;
        Ok(&self.storage[start..end])
    }

    #[must_use]
    pub fn version(&self) -> u64 {
        self.version
    }
}

/// Dense tensor backed by `Vec<i32>` storage.
///
/// Integer tensors do NOT participate in autograd (`requires_grad` is always false).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DenseI32Tensor {
    id: u64,
    storage_id: u64,
    meta: TensorMeta,
    storage: Vec<i32>,
    version: u64,
}

impl DenseI32Tensor {
    pub fn from_storage(meta: TensorMeta, storage: Vec<i32>) -> Result<Self, DenseTensorError> {
        meta.validate()?;
        if meta.dtype() != DType::I32 {
            return Err(DenseTensorError::UnsupportedDType(meta.dtype()));
        }
        if !meta.is_contiguous() {
            return Err(DenseTensorError::UnsupportedLayout);
        }
        let needed = contiguous_required_len(&meta)?;
        if storage.len() < needed {
            return Err(DenseTensorError::InsufficientStorage {
                needed,
                actual: storage.len(),
            });
        }
        Ok(Self {
            id: NEXT_TENSOR_ID.fetch_add(1, Ordering::Relaxed),
            storage_id: NEXT_STORAGE_ID.fetch_add(1, Ordering::Relaxed),
            meta,
            storage,
            version: 0,
        })
    }

    pub fn from_contiguous_values(
        values: Vec<i32>,
        shape: Vec<usize>,
        device: Device,
    ) -> Result<Self, DenseTensorError> {
        let meta = TensorMeta::from_shape(shape, DType::I32, device);
        Self::from_storage(meta, values)
    }

    #[must_use]
    pub fn id(&self) -> u64 {
        self.id
    }

    #[must_use]
    pub fn storage_id(&self) -> u64 {
        self.storage_id
    }

    #[must_use]
    pub fn meta(&self) -> &TensorMeta {
        &self.meta
    }

    #[must_use]
    pub fn storage(&self) -> &[i32] {
        &self.storage
    }

    /// Return the contiguous values slice.
    pub fn contiguous_values(&self) -> Result<&[i32], DenseTensorError> {
        if !self.meta.is_contiguous() {
            return Err(DenseTensorError::UnsupportedLayout);
        }
        let start = self.meta.storage_offset();
        let end = contiguous_required_len(&self.meta)?;
        Ok(&self.storage[start..end])
    }

    #[must_use]
    pub fn version(&self) -> u64 {
        self.version
    }
}

/// Dense tensor backed by `Vec<u8>` storage (0=false, 1=true).
///
/// Bool tensors do NOT participate in autograd (`requires_grad` is always false).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DenseBoolTensor {
    id: u64,
    storage_id: u64,
    meta: TensorMeta,
    storage: Vec<u8>,
    version: u64,
}

impl DenseBoolTensor {
    pub fn from_storage(meta: TensorMeta, storage: Vec<u8>) -> Result<Self, DenseTensorError> {
        meta.validate()?;
        if meta.dtype() != DType::Bool {
            return Err(DenseTensorError::UnsupportedDType(meta.dtype()));
        }
        if !meta.is_contiguous() {
            return Err(DenseTensorError::UnsupportedLayout);
        }
        let needed = contiguous_required_len(&meta)?;
        if storage.len() < needed {
            return Err(DenseTensorError::InsufficientStorage {
                needed,
                actual: storage.len(),
            });
        }
        Ok(Self {
            id: NEXT_TENSOR_ID.fetch_add(1, Ordering::Relaxed),
            storage_id: NEXT_STORAGE_ID.fetch_add(1, Ordering::Relaxed),
            meta,
            storage,
            version: 0,
        })
    }

    pub fn from_bools(
        values: &[bool],
        shape: Vec<usize>,
        device: Device,
    ) -> Result<Self, DenseTensorError> {
        let storage: Vec<u8> = values.iter().map(|&b| u8::from(b)).collect();
        let meta = TensorMeta::from_shape(shape, DType::Bool, device);
        Self::from_storage(meta, storage)
    }

    #[must_use]
    pub fn id(&self) -> u64 {
        self.id
    }

    #[must_use]
    pub fn storage_id(&self) -> u64 {
        self.storage_id
    }

    #[must_use]
    pub fn meta(&self) -> &TensorMeta {
        &self.meta
    }

    #[must_use]
    pub fn storage(&self) -> &[u8] {
        &self.storage
    }

    /// Return the contiguous values slice as u8 (0=false, 1=true).
    pub fn contiguous_values(&self) -> Result<&[u8], DenseTensorError> {
        if !self.meta.is_contiguous() {
            return Err(DenseTensorError::UnsupportedLayout);
        }
        let start = self.meta.storage_offset();
        let end = contiguous_required_len(&self.meta)?;
        Ok(&self.storage[start..end])
    }

    /// Return the contiguous values as a Vec<bool>.
    pub fn contiguous_bools(&self) -> Result<Vec<bool>, DenseTensorError> {
        let values = self.contiguous_values()?;
        Ok(values.iter().map(|&v| v != 0).collect())
    }

    #[must_use]
    pub fn version(&self) -> u64 {
        self.version
    }
}

pub fn ensure_compatible(lhs: &ScalarTensor, rhs: &ScalarTensor) -> Result<(), TensorCompatError> {
    if lhs.meta().dtype() != rhs.meta().dtype() {
        return Err(TensorCompatError::DTypeMismatch {
            lhs: lhs.meta().dtype(),
            rhs: rhs.meta().dtype(),
        });
    }

    if lhs.meta().device() != rhs.meta().device() {
        return Err(TensorCompatError::DeviceMismatch {
            lhs: lhs.meta().device(),
            rhs: rhs.meta().device(),
        });
    }

    Ok(())
}

#[must_use]
pub fn contiguous_strides(shape: &[usize]) -> Vec<usize> {
    if shape.is_empty() {
        return Vec::new();
    }

    let mut strides = vec![1; shape.len()];
    let mut running = 1usize;
    for idx in (0..shape.len()).rev() {
        strides[idx] = running;
        running = running.saturating_mul(shape[idx]);
    }
    strides
}

fn saturated_numel(shape: &[usize]) -> usize {
    if shape.is_empty() {
        return 1;
    }
    if shape.contains(&0) {
        return 0;
    }
    let mut product = 1usize;
    for dim in shape.iter().copied() {
        let Some(next) = product.checked_mul(dim) else {
            return usize::MAX;
        };
        product = next;
    }
    product
}

// ── Sparse Tensor Types ────────────────────────────────────────────────

/// Error type for sparse tensor operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SparseTensorError {
    /// Indices tensor has wrong rank (expected 2 for COO).
    InvalidIndicesRank { expected: usize, actual: usize },
    /// Indices tensor has wrong dtype (must be I64).
    InvalidIndicesDType { actual: DType },
    /// Indices tensor is on a different device than values.
    DeviceMismatch { expected: Device, actual: Device },
    /// Sparse operands must use the same value dtype.
    DTypeMismatch { expected: DType, actual: DType },
    /// Indices sparse_dim doesn't match the dense shape.
    SparseDimMismatch {
        indices_sparse_dim: usize,
        expected: usize,
    },
    /// Number of non-zero entries doesn't match between indices and values.
    NnzMismatch {
        indices_nnz: usize,
        values_nnz: usize,
    },
    /// Values tensor shape doesn't match expected [nnz, *dense_dims].
    InvalidValuesShape {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    /// Index out of bounds for the dense shape.
    IndexOutOfBounds { dim: usize, index: i64, size: usize },
    /// Negative index in indices tensor.
    NegativeIndex { dim: usize, index: i64 },
    /// CSR crow_indices has wrong length (expected nrows + 1).
    InvalidCrowIndicesLen { expected: usize, actual: usize },
    /// CSR col_indices has wrong length (expected nnz).
    InvalidColIndicesLen { expected: usize, actual: usize },
    /// CSR crow_indices values are not monotonically increasing.
    NonMonotonicCrowIndices { row: usize, prev: i64, curr: i64 },
    /// CSR crow_indices contains an invalid value.
    InvalidCrowIndexValue { index: usize, value: i64 },
    /// CSR column index out of bounds.
    ColIndexOutOfBounds { index: i64, ncols: usize },
    /// CSR row contains the same column index more than once.
    DuplicateCsrColumn { row: usize, col: i64 },
    /// A coalesced COO tensor contains duplicate coordinates.
    DuplicateCooIndex { position: usize, coord: Vec<i64> },
    /// A coalesced COO tensor contains coordinates out of lexicographic order.
    UnsortedCooIndex {
        position: usize,
        previous: Vec<i64>,
        current: Vec<i64>,
    },
    /// Dense tensor error during conversion.
    DenseTensor(DenseTensorError),
    /// Only 2D sparse CSR tensors are supported.
    UnsupportedRank { rank: usize },
}

impl fmt::Display for SparseTensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidIndicesRank { expected, actual } => {
                write!(f, "indices tensor has rank {actual}, expected {expected}")
            }
            Self::InvalidIndicesDType { actual } => {
                write!(f, "indices tensor has dtype {actual:?}, expected I64")
            }
            Self::DeviceMismatch { expected, actual } => {
                write!(
                    f,
                    "sparse tensor device mismatch: expected {expected:?}, got {actual:?}"
                )
            }
            Self::DTypeMismatch { expected, actual } => {
                write!(
                    f,
                    "sparse tensor dtype mismatch: expected {expected:?}, got {actual:?}"
                )
            }
            Self::SparseDimMismatch {
                indices_sparse_dim,
                expected,
            } => {
                write!(
                    f,
                    "indices sparse_dim is {indices_sparse_dim}, expected {expected}"
                )
            }
            Self::NnzMismatch {
                indices_nnz,
                values_nnz,
            } => {
                write!(
                    f,
                    "indices nnz ({indices_nnz}) != values nnz ({values_nnz})"
                )
            }
            Self::InvalidValuesShape { expected, actual } => {
                write!(f, "values shape is {actual:?}, expected {expected:?}")
            }
            Self::IndexOutOfBounds { dim, index, size } => {
                write!(
                    f,
                    "index {index} at dim {dim} out of bounds for size {size}"
                )
            }
            Self::NegativeIndex { dim, index } => {
                write!(f, "negative index {index} at dim {dim}")
            }
            Self::InvalidCrowIndicesLen { expected, actual } => {
                write!(f, "crow_indices length is {actual}, expected {expected}")
            }
            Self::InvalidColIndicesLen { expected, actual } => {
                write!(f, "col_indices length is {actual}, expected {expected}")
            }
            Self::NonMonotonicCrowIndices { row, prev, curr } => {
                write!(
                    f,
                    "crow_indices not monotonic at row {row}: {prev} > {curr}"
                )
            }
            Self::InvalidCrowIndexValue { index, value } => {
                write!(f, "crow_indices[{index}] has invalid value {value}")
            }
            Self::ColIndexOutOfBounds { index, ncols } => {
                write!(f, "column index {index} out of bounds for {ncols} columns")
            }
            Self::DuplicateCsrColumn { row, col } => {
                write!(f, "CSR row {row} contains duplicate column index {col}")
            }
            Self::DuplicateCooIndex { position, coord } => {
                write!(
                    f,
                    "coalesced COO index at position {position} duplicates coordinate {coord:?}"
                )
            }
            Self::UnsortedCooIndex {
                position,
                previous,
                current,
            } => {
                write!(
                    f,
                    "coalesced COO index at position {position} is out of order: {previous:?} > {current:?}"
                )
            }
            Self::DenseTensor(err) => write!(f, "dense tensor error: {err}"),
            Self::UnsupportedRank { rank } => {
                write!(f, "sparse CSR only supports 2D tensors, got rank {rank}")
            }
        }
    }
}

impl std::error::Error for SparseTensorError {}

impl From<DenseTensorError> for SparseTensorError {
    fn from(value: DenseTensorError) -> Self {
        Self::DenseTensor(value)
    }
}

fn coo_coordinate(
    indices_values: &[i64],
    sparse_dim: usize,
    nnz: usize,
    position: usize,
) -> Vec<i64> {
    (0..sparse_dim)
        .map(|dim| indices_values[dim * nnz + position])
        .collect()
}

/// Select nonzero logical elements without converting their storage dtype.
/// The coordinate lists are transposed once, after the number of entries is known.
fn dense_nonzero_coo_values<T: Copy + PartialEq>(
    meta: &TensorMeta,
    storage: &[T],
    zero: T,
) -> Result<(DenseI64Tensor, Vec<T>), SparseTensorError> {
    let rank = meta.shape().len();
    let contiguous = meta.is_contiguous();
    let mut coordinate = vec![0usize; rank];
    let mut coordinates = vec![Vec::new(); rank];
    let mut values = Vec::new();

    for linear in 0..meta.numel() {
        let offset = if contiguous {
            meta.storage_offset() + linear
        } else {
            meta.storage_index_for(&coordinate)
                .map_err(DenseTensorError::from)?
        };
        let value = storage[offset];
        if value != zero {
            for (dim, &index) in coordinate.iter().enumerate() {
                coordinates[dim].push(i64::try_from(index).map_err(|_| {
                    DenseTensorError::ShapeOverflow {
                        shape: meta.shape().to_vec(),
                    }
                })?);
            }
            values.push(value);
        }
        for dim in (0..rank).rev() {
            coordinate[dim] += 1;
            if coordinate[dim] < meta.shape()[dim] {
                break;
            }
            coordinate[dim] = 0;
        }
    }

    let nnz = values.len();
    let indices = DenseI64Tensor::from_contiguous_values(
        coordinates.into_iter().flatten().collect(),
        vec![rank, nnz],
        meta.device(),
    )?;
    Ok((indices, values))
}

/// Scatter logical sparse value blocks without widening their storage dtype.
/// Both layouts add into zero, matching sparse-to-dense accumulation semantics.
fn sparse_values_to_dense(
    values: &DenseTensor,
    shape: Vec<usize>,
    destinations: &[usize],
    coalesced: bool,
) -> Result<DenseTensor, SparseTensorError> {
    let meta = values.meta();
    let numel = checked_allocation_numel(&shape, meta.dtype().element_size())?;
    let block_width = if destinations.is_empty() {
        0
    } else {
        checked_allocation_numel(&meta.shape()[1..], std::mem::size_of::<usize>())?
    };
    let block_offsets: Vec<_> = (0..block_width)
        .map(|mut linear| {
            let mut offset = 0;
            for dim in (1..meta.shape().len()).rev() {
                offset += (linear % meta.shape()[dim]) * meta.strides()[dim];
                linear /= meta.shape()[dim];
            }
            offset
        })
        .collect();
    macro_rules! scatter {
        ($storage:expr, $variant:ident, $zero:expr) => {{
            let storage = $storage;
            let mut output = vec![$zero; numel];
            for (entry, &destination) in destinations.iter().enumerate() {
                let source = meta.storage_offset() + entry * meta.strides()[0];
                for (column, &offset) in block_offsets.iter().enumerate() {
                    if coalesced {
                        output[destination + column] = storage[source + offset];
                    } else {
                        output[destination + column] += storage[source + offset];
                    }
                }
            }
            TensorStorage::$variant(Arc::new(output))
        }};
    }
    let storage = match values.typed_storage() {
        TensorStorage::F64(storage) => scatter!(storage, F64, 0.0f64),
        TensorStorage::F64Inline4(storage) => scatter!(storage, F64, 0.0f64),
        TensorStorage::F32(storage) => scatter!(storage, F32, 0.0f32),
        TensorStorage::F16(storage) => scatter!(storage, F16, Float16::ZERO),
        TensorStorage::BF16(storage) => scatter!(storage, BF16, BFloat16::ZERO),
        TensorStorage::Complex64(storage) => scatter!(storage, Complex64, Complex64::new(0.0, 0.0)),
        TensorStorage::Complex128(storage) => {
            scatter!(storage, Complex128, Complex128::new(0.0, 0.0))
        }
        _ => return Err(DenseTensorError::UnsupportedDType(meta.dtype()).into()),
    };
    Ok(DenseTensor::from_typed_storage(
        TensorMeta::from_shape(shape, meta.dtype(), meta.device()),
        storage,
    )?)
}

/// Sparse tensor in COO (Coordinate) format.
///
/// COO format stores sparse tensors as a pair of tensors:
/// - `indices`: shape [sparse_dim, nnz], dtype I64 — the coordinates of non-zero elements
/// - `values`: shape [nnz, *dense_dims] — the values at those coordinates
///
/// For a sparse tensor with shape [3, 4, 5] and sparse_dim=2:
/// - indices has shape [2, nnz] (row and column indices)
/// - values has shape [nnz, 5] (the remaining dense dimension)
///
/// The `coalesced` flag indicates whether duplicate indices have been merged.
/// A coalesced tensor has unique, sorted indices.
#[derive(Debug, Clone, PartialEq)]
pub struct SparseCOOTensor {
    id: u64,
    /// The indices of non-zero elements, shape [sparse_dim, nnz], dtype I64.
    indices: DenseI64Tensor,
    /// The values at the indexed positions, shape [nnz, *dense_dims].
    values: DenseTensor,
    /// The full dense shape this sparse tensor represents.
    dense_shape: Vec<usize>,
    /// Number of sparse dimensions (indices.shape[0]).
    sparse_dim: usize,
    /// Whether the tensor is coalesced (no duplicate indices, sorted).
    coalesced: bool,
    device: Device,
    version: u64,
}

impl SparseCOOTensor {
    /// Convert a floating-point or complex dense tensor to fully sparse COO.
    ///
    /// Traverses logical row-major coordinates, including offset, transposed and
    /// broadcast views. Nonzero values retain their exact stored bits; complex
    /// entries are retained when either component is nonzero. The result has
    /// sorted, unique coordinates and is marked coalesced.
    pub fn from_dense(tensor: &DenseTensor) -> Result<Self, SparseTensorError> {
        let meta = tensor.meta();
        macro_rules! select {
            ($values:expr, $variant:ident, $zero:expr) => {{
                let (indices, values) = dense_nonzero_coo_values(meta, $values, $zero)?;
                (indices, TensorStorage::$variant(Arc::new(values)))
            }};
        }
        let (indices, storage) = match tensor.typed_storage() {
            TensorStorage::F64(values) => select!(values, F64, 0.0),
            TensorStorage::F64Inline4(values) => select!(values, F64, 0.0),
            TensorStorage::F32(values) => select!(values, F32, 0.0),
            TensorStorage::F16(values) => select!(values, F16, Float16::ZERO),
            TensorStorage::BF16(values) => select!(values, BF16, BFloat16::ZERO),
            TensorStorage::Complex64(values) => {
                select!(values, Complex64, Complex64::new(0.0, 0.0))
            }
            TensorStorage::Complex128(values) => {
                select!(values, Complex128, Complex128::new(0.0, 0.0))
            }
            _ => return Err(DenseTensorError::UnsupportedDType(meta.dtype()).into()),
        };
        let values_meta =
            TensorMeta::from_shape(vec![indices.meta().shape()[1]], meta.dtype(), meta.device());
        let values = DenseTensor::from_typed_storage(values_meta, storage)?;
        Self::new(indices, values, meta.shape().to_vec(), true)
    }

    /// Create a new sparse COO tensor.
    ///
    /// # Arguments
    /// * `indices` - shape [sparse_dim, nnz], dtype I64
    /// * `values` - shape [nnz, *dense_dims], any floating-point dtype
    /// * `dense_shape` - the full shape if this were a dense tensor
    /// * `coalesced` - whether indices are unique and sorted
    ///
    /// # Errors
    /// Returns error if indices/values shapes don't match or indices are out of bounds.
    pub fn new(
        indices: DenseI64Tensor,
        values: DenseTensor,
        dense_shape: Vec<usize>,
        coalesced: bool,
    ) -> Result<Self, SparseTensorError> {
        // Validate indices shape: must be [sparse_dim, nnz]
        let indices_shape = indices.meta().shape();
        if indices_shape.len() != 2 {
            return Err(SparseTensorError::InvalidIndicesRank {
                expected: 2,
                actual: indices_shape.len(),
            });
        }

        let sparse_dim = indices_shape[0];
        let nnz = indices_shape[1];

        // sparse_dim must not exceed dense_shape rank
        if sparse_dim > dense_shape.len() {
            return Err(SparseTensorError::SparseDimMismatch {
                indices_sparse_dim: sparse_dim,
                expected: dense_shape.len(),
            });
        }

        // Validate values shape: must be [nnz, *dense_dims]
        let values_shape = values.meta().shape();
        if values_shape.is_empty() {
            return Err(SparseTensorError::InvalidValuesShape {
                expected: vec![nnz],
                actual: values_shape.to_vec(),
            });
        }

        if values_shape[0] != nnz {
            return Err(SparseTensorError::NnzMismatch {
                indices_nnz: nnz,
                values_nnz: values_shape[0],
            });
        }

        // dense_dims are the remaining dimensions after sparse_dim
        let dense_dims = &dense_shape[sparse_dim..];
        let expected_values_shape: Vec<usize> = std::iter::once(nnz)
            .chain(dense_dims.iter().copied())
            .collect();

        if values_shape != expected_values_shape.as_slice() {
            return Err(SparseTensorError::InvalidValuesShape {
                expected: expected_values_shape,
                actual: values_shape.to_vec(),
            });
        }

        let device = values.meta().device();
        if indices.meta().device() != device {
            return Err(SparseTensorError::DeviceMismatch {
                expected: device,
                actual: indices.meta().device(),
            });
        }

        // Validate indices are within bounds even when not coalesced.
        let indices_values = indices.contiguous_values()?;
        for d in 0..sparse_dim {
            let dim_size = dense_shape[d];
            for i in 0..nnz {
                let idx = indices_values[d * nnz + i];
                if idx < 0 {
                    return Err(SparseTensorError::NegativeIndex { dim: d, index: idx });
                }
                if (idx as usize) >= dim_size {
                    return Err(SparseTensorError::IndexOutOfBounds {
                        dim: d,
                        index: idx,
                        size: dim_size,
                    });
                }
            }
        }

        if coalesced && nnz > 1 {
            for position in 1..nnz {
                let mut ordering = std::cmp::Ordering::Equal;
                for dim in 0..sparse_dim {
                    let previous = indices_values[dim * nnz + position - 1];
                    let current = indices_values[dim * nnz + position];
                    ordering = previous.cmp(&current);
                    if !ordering.is_eq() {
                        break;
                    }
                }
                match ordering {
                    std::cmp::Ordering::Less => {}
                    std::cmp::Ordering::Equal => {
                        return Err(SparseTensorError::DuplicateCooIndex {
                            position,
                            coord: coo_coordinate(indices_values, sparse_dim, nnz, position),
                        });
                    }
                    std::cmp::Ordering::Greater => {
                        return Err(SparseTensorError::UnsortedCooIndex {
                            position,
                            previous: coo_coordinate(indices_values, sparse_dim, nnz, position - 1),
                            current: coo_coordinate(indices_values, sparse_dim, nnz, position),
                        });
                    }
                }
            }
        }

        Ok(Self {
            id: NEXT_TENSOR_ID.fetch_add(1, Ordering::Relaxed),
            indices,
            values,
            dense_shape,
            sparse_dim,
            coalesced,
            device,
            version: 0,
        })
    }

    /// Create a sparse COO tensor from coordinate lists.
    ///
    /// # Arguments
    /// * `coords` - list of coordinate tuples, each of length sparse_dim
    /// * `values` - flat values for each coordinate
    /// * `dense_shape` - the full dense shape
    /// * `dtype` - dtype for the values
    /// * `device` - device for the tensor
    pub fn from_coords(
        coords: &[Vec<i64>],
        values: Vec<f64>,
        dense_shape: Vec<usize>,
        dtype: DType,
        device: Device,
    ) -> Result<Self, SparseTensorError> {
        let nnz = coords.len();
        if nnz == 0 {
            // Empty sparse tensor
            let sparse_dim = dense_shape.len();
            let indices =
                DenseI64Tensor::from_contiguous_values(vec![], vec![sparse_dim, 0], device)?;
            let values_tensor =
                DenseTensor::from_contiguous_values(vec![], vec![0], device)?.to_dtype(dtype)?;
            return Self::new(indices, values_tensor, dense_shape, true);
        }

        let sparse_dim = coords[0].len();
        if sparse_dim > dense_shape.len() {
            return Err(SparseTensorError::SparseDimMismatch {
                indices_sparse_dim: sparse_dim,
                expected: dense_shape.len(),
            });
        }

        // Build indices tensor [sparse_dim, nnz]
        let mut indices_data = vec![0i64; sparse_dim * nnz];
        for (i, coord) in coords.iter().enumerate() {
            if coord.len() != sparse_dim {
                return Err(SparseTensorError::SparseDimMismatch {
                    indices_sparse_dim: coord.len(),
                    expected: sparse_dim,
                });
            }
            for (d, &idx) in coord.iter().enumerate() {
                indices_data[d * nnz + i] = idx;
            }
        }

        let indices =
            DenseI64Tensor::from_contiguous_values(indices_data, vec![sparse_dim, nnz], device)?;

        let values_shape: Vec<usize> = std::iter::once(nnz)
            .chain(dense_shape[sparse_dim..].iter().copied())
            .collect();
        let values_tensor = DenseTensor::from_contiguous_values(values, values_shape, device)?;
        let values_tensor = values_tensor.to_dtype(dtype)?;

        Self::new(indices, values_tensor, dense_shape, false)
    }

    #[must_use]
    pub fn id(&self) -> u64 {
        self.id
    }

    #[must_use]
    pub fn indices(&self) -> &DenseI64Tensor {
        &self.indices
    }

    #[must_use]
    pub fn values(&self) -> &DenseTensor {
        &self.values
    }

    #[must_use]
    pub fn dense_shape(&self) -> &[usize] {
        &self.dense_shape
    }

    #[must_use]
    pub fn sparse_dim(&self) -> usize {
        self.sparse_dim
    }

    #[must_use]
    pub fn nnz(&self) -> usize {
        self.indices.meta().shape().get(1).copied().unwrap_or(0)
    }

    #[must_use]
    pub fn is_coalesced(&self) -> bool {
        self.coalesced
    }

    #[must_use]
    pub fn dtype(&self) -> DType {
        self.values.meta().dtype()
    }

    #[must_use]
    pub fn device(&self) -> Device {
        self.device
    }

    #[must_use]
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Convert this sparse tensor to a dense tensor.
    ///
    /// Duplicate coordinates accumulate in the stored dtype and order. Logical
    /// value strides and offsets are honored, including hybrid dense blocks.
    /// Coalesced values are copied without arithmetic to preserve their bits.
    pub fn to_dense(&self) -> Result<DenseTensor, SparseTensorError> {
        checked_allocation_numel(&self.dense_shape, self.dtype().element_size())?;
        checked_allocation_numel(&[self.nnz()], std::mem::size_of::<usize>())?;
        let indices = self.indices.contiguous_values()?;
        let strides = contiguous_strides(&self.dense_shape);
        let destinations: Vec<_> = (0..self.nnz())
            .map(|entry| {
                (0..self.sparse_dim)
                    .map(|dim| indices[dim * self.nnz() + entry] as usize * strides[dim])
                    .sum()
            })
            .collect();
        sparse_values_to_dense(
            &self.values,
            self.dense_shape.clone(),
            &destinations,
            self.coalesced,
        )
    }
}

/// Sparse tensor in CSR (Compressed Sparse Row) format.
///
/// CSR format is efficient for row-wise operations on 2D sparse matrices:
/// - `crow_indices`: shape [nrows + 1], dtype I64 — row pointers
/// - `col_indices`: shape [nnz], dtype I64 — column indices for each non-zero
/// - `values`: shape [nnz] — the non-zero values
///
/// For row `i`, the non-zeros are at positions crow_indices[i]..crow_indices[i+1]
/// in col_indices and values.
#[derive(Debug, Clone, PartialEq)]
pub struct SparseCSRTensor {
    id: u64,
    /// Row pointers, shape [nrows + 1], dtype I64.
    crow_indices: DenseI64Tensor,
    /// Column indices for each non-zero, shape [nnz], dtype I64.
    col_indices: DenseI64Tensor,
    /// Values at each non-zero position, shape [nnz].
    values: DenseTensor,
    /// The 2D shape [nrows, ncols].
    shape: [usize; 2],
    device: Device,
    version: u64,
}

impl SparseCSRTensor {
    /// Create a new sparse CSR tensor.
    ///
    /// # Arguments
    /// * `crow_indices` - shape [nrows + 1], dtype I64
    /// * `col_indices` - shape [nnz], dtype I64
    /// * `values` - shape [nnz], any floating-point dtype
    /// * `shape` - [nrows, ncols]
    ///
    /// # Errors
    /// Returns error if shapes don't match or indices are invalid.
    pub fn new(
        crow_indices: DenseI64Tensor,
        col_indices: DenseI64Tensor,
        values: DenseTensor,
        shape: [usize; 2],
    ) -> Result<Self, SparseTensorError> {
        let [nrows, ncols] = shape;

        // Validate crow_indices: shape [nrows + 1]
        let crow_shape = crow_indices.meta().shape();
        if crow_shape.len() != 1 {
            return Err(SparseTensorError::UnsupportedRank {
                rank: crow_shape.len(),
            });
        }
        let expected_crow_len = nrows.checked_add(1).ok_or_else(|| {
            SparseTensorError::DenseTensor(DenseTensorError::ShapeOverflow {
                shape: vec![nrows, ncols],
            })
        })?;
        if crow_shape[0] != expected_crow_len {
            return Err(SparseTensorError::InvalidCrowIndicesLen {
                expected: expected_crow_len,
                actual: crow_shape[0],
            });
        }

        let crow_data = crow_indices.contiguous_values()?;

        if crow_data[0] != 0 {
            return Err(SparseTensorError::InvalidCrowIndexValue {
                index: 0,
                value: crow_data[0],
            });
        }

        let nnz = usize::try_from(crow_data[nrows]).map_err(|_| {
            SparseTensorError::InvalidCrowIndexValue {
                index: nrows,
                value: crow_data[nrows],
            }
        })?;

        // Validate col_indices: shape [nnz]
        let col_shape = col_indices.meta().shape();
        if col_shape.len() != 1 {
            return Err(SparseTensorError::UnsupportedRank {
                rank: col_shape.len(),
            });
        }
        if col_shape[0] != nnz {
            return Err(SparseTensorError::InvalidColIndicesLen {
                expected: nnz,
                actual: col_shape[0],
            });
        }

        // Validate values: shape [nnz]
        let values_shape = values.meta().shape();
        if values_shape.len() != 1 {
            return Err(SparseTensorError::UnsupportedRank {
                rank: values_shape.len(),
            });
        }
        if values_shape[0] != nnz {
            return Err(SparseTensorError::NnzMismatch {
                indices_nnz: nnz,
                values_nnz: values_shape[0],
            });
        }

        let device = values.meta().device();
        if crow_indices.meta().device() != device {
            return Err(SparseTensorError::DeviceMismatch {
                expected: device,
                actual: crow_indices.meta().device(),
            });
        }
        if col_indices.meta().device() != device {
            return Err(SparseTensorError::DeviceMismatch {
                expected: device,
                actual: col_indices.meta().device(),
            });
        }

        // Validate crow_indices is monotonically increasing and within bounds.
        for i in 0..=nrows {
            let value = crow_data[i];
            if value < 0 {
                return Err(SparseTensorError::InvalidCrowIndexValue { index: i, value });
            }
            if i > 0 && crow_data[i - 1] > value {
                return Err(SparseTensorError::NonMonotonicCrowIndices {
                    row: i - 1,
                    prev: crow_data[i - 1],
                    curr: value,
                });
            }
        }

        // Validate col_indices are in bounds
        let col_data = col_indices.contiguous_values()?;
        for &col in col_data {
            if col < 0 || (col as usize) >= ncols {
                return Err(SparseTensorError::ColIndexOutOfBounds { index: col, ncols });
            }
        }
        for row in 0..nrows {
            let start = usize::try_from(crow_data[row]).map_err(|_| {
                SparseTensorError::InvalidCrowIndexValue {
                    index: row,
                    value: crow_data[row],
                }
            })?;
            let end = usize::try_from(crow_data[row + 1]).map_err(|_| {
                SparseTensorError::InvalidCrowIndexValue {
                    index: row + 1,
                    value: crow_data[row + 1],
                }
            })?;
            let columns = &col_data[start..end];
            if columns.windows(2).all(|pair| pair[0] < pair[1]) {
                continue;
            }
            let mut seen = std::collections::BTreeSet::new();
            for &col in columns {
                if !seen.insert(col) {
                    return Err(SparseTensorError::DuplicateCsrColumn { row, col });
                }
            }
        }

        Ok(Self {
            id: NEXT_TENSOR_ID.fetch_add(1, Ordering::Relaxed),
            crow_indices,
            col_indices,
            values,
            shape,
            device,
            version: 0,
        })
    }

    #[must_use]
    pub fn id(&self) -> u64 {
        self.id
    }

    #[must_use]
    pub fn crow_indices(&self) -> &DenseI64Tensor {
        &self.crow_indices
    }

    #[must_use]
    pub fn col_indices(&self) -> &DenseI64Tensor {
        &self.col_indices
    }

    #[must_use]
    pub fn values(&self) -> &DenseTensor {
        &self.values
    }

    #[must_use]
    pub fn shape(&self) -> [usize; 2] {
        self.shape
    }

    #[must_use]
    pub fn nrows(&self) -> usize {
        self.shape[0]
    }

    #[must_use]
    pub fn ncols(&self) -> usize {
        self.shape[1]
    }

    #[must_use]
    pub fn nnz(&self) -> usize {
        self.col_indices
            .meta()
            .shape()
            .first()
            .copied()
            .unwrap_or(0)
    }

    #[must_use]
    pub fn dtype(&self) -> DType {
        self.values.meta().dtype()
    }

    #[must_use]
    pub fn device(&self) -> Device {
        self.device
    }

    #[must_use]
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Convert this sparse CSR tensor to a dense tensor.
    ///
    /// Adds logical values into zero in their storage dtype, honoring strided
    /// and offset value views without converting through F64.
    pub fn to_dense(&self) -> Result<DenseTensor, SparseTensorError> {
        checked_allocation_numel(&self.shape, self.dtype().element_size())?;
        checked_allocation_numel(&[self.nnz()], std::mem::size_of::<usize>())?;
        let crow = self.crow_indices.contiguous_values()?;
        let columns = self.col_indices.contiguous_values()?;
        let mut destinations = Vec::with_capacity(self.nnz());
        for row in 0..self.nrows() {
            for &column in &columns[crow[row] as usize..crow[row + 1] as usize] {
                destinations.push(row * self.ncols() + column as usize);
            }
        }
        sparse_values_to_dense(&self.values, self.shape.to_vec(), &destinations, false)
    }

    /// Convert a two-dimensional floating-point or complex dense tensor to CSR.
    ///
    /// The shared COO selector traverses logical coordinates and retains exact
    /// stored values. Row compression does not cast or reorder those values.
    pub fn from_dense(tensor: &DenseTensor) -> Result<Self, SparseTensorError> {
        let shape = tensor.meta().shape();
        if shape.len() != 2 {
            return Err(SparseTensorError::UnsupportedRank { rank: shape.len() });
        }
        let crow_len = shape[0]
            .checked_add(1)
            .ok_or_else(|| DenseTensorError::ShapeOverflow {
                shape: shape.to_vec(),
            })?;
        let coo = SparseCOOTensor::from_dense(tensor)?;
        let indices = coo.indices().contiguous_values()?;
        let nnz = coo.nnz();
        let mut crow = vec![0i64; crow_len];
        for &row in &indices[..nnz] {
            crow[row as usize + 1] += 1;
        }
        for row in 1..crow.len() {
            crow[row] = crow[row].checked_add(crow[row - 1]).ok_or_else(|| {
                DenseTensorError::ShapeOverflow {
                    shape: shape.to_vec(),
                }
            })?;
        }
        let device = tensor.meta().device();
        Self::new(
            DenseI64Tensor::from_contiguous_values(crow, vec![crow_len], device)?,
            DenseI64Tensor::from_contiguous_values(indices[nnz..].to_vec(), vec![nnz], device)?,
            coo.values().clone(),
            [shape[0], shape[1]],
        )
    }

    /// Expand row pointers into COO coordinates without copying value storage.
    ///
    /// CSR permits unsorted distinct columns. Such rows retain their order and
    /// produce an uncoalesced COO tensor instead of falsely claiming sortedness.
    pub fn to_coo(&self) -> Result<SparseCOOTensor, SparseTensorError> {
        let nnz = self.nnz();
        let index_len = nnz
            .checked_mul(2)
            .ok_or_else(|| DenseTensorError::ShapeOverflow {
                shape: vec![2, nnz],
            })?;
        let crow = self.crow_indices.contiguous_values()?;
        let columns = self.col_indices.contiguous_values()?;
        let mut indices = Vec::with_capacity(index_len);
        let mut coalesced = true;
        for row in 0..self.nrows() {
            let start = crow[row] as usize;
            let end = crow[row + 1] as usize;
            if start == end {
                continue;
            }
            let row_index = i64::try_from(row).map_err(|_| DenseTensorError::ShapeOverflow {
                shape: self.shape.to_vec(),
            })?;
            indices.resize(indices.len() + end - start, row_index);
            coalesced &= columns[start..end].windows(2).all(|pair| pair[0] < pair[1]);
        }
        indices.extend_from_slice(columns);
        SparseCOOTensor::new(
            DenseI64Tensor::from_contiguous_values(indices, vec![2, nnz], self.device)?,
            self.values.clone(),
            self.shape.to_vec(),
            coalesced,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use proptest::prelude::*;

    use std::sync::Arc;

    use super::{
        BFloat16, Complex64, Complex128, DType, DenseBoolTensor, DenseI32Tensor, DenseI64Tensor,
        DenseTensor, DenseTensorError, Device, Float16, QuantizationParams, ScalarTensor,
        SparseCOOTensor, SparseCSRTensor, SparseTensorError, TensorMeta, TensorMetaError,
        TensorStorage, contiguous_strides, ensure_compatible,
    };

    fn det_seed(parts: &[usize]) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for value in parts {
            for byte in value.to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        hash
    }

    fn build_property_log(
        test_id: &str,
        mode: &str,
        seed: u64,
        input_digest: u64,
        output_digest: u64,
        reason_code: &str,
    ) -> BTreeMap<String, String> {
        let mut log = BTreeMap::new();
        let scenario_id = format!("ft_core_property/{mode}:{test_id}");
        log.insert("ts_utc".to_string(), "1970-01-01T00:00:00Z".to_string());
        log.insert("suite_id".to_string(), "ft_core_property".to_string());
        log.insert("test_id".to_string(), test_id.to_string());
        log.insert("packet_id".to_string(), "FT-P2C-001".to_string());
        log.insert(
            "fixture_id".to_string(),
            "ft_core_property_generated".to_string(),
        );
        log.insert("scenario_id".to_string(), scenario_id);
        log.insert("mode".to_string(), mode.to_string());
        log.insert("seed".to_string(), seed.to_string());
        log.insert(
            "input_digest".to_string(),
            format!("det64:{input_digest:016x}"),
        );
        log.insert(
            "output_digest".to_string(),
            format!("det64:{output_digest:016x}"),
        );
        log.insert(
            "env_fingerprint".to_string(),
            "det64:ft-core-test".to_string(),
        );
        log.insert(
            "artifact_refs".to_string(),
            "artifacts/phase2c/FT-P2C-001/fixture_manifest.json".to_string(),
        );
        log.insert(
            "replay_command".to_string(),
            format!("cargo test -p ft-core {test_id} -- --nocapture"),
        );
        log.insert("duration_ms".to_string(), "0".to_string());
        log.insert("outcome".to_string(), "pass".to_string());
        log.insert("contract_id".to_string(), reason_code.to_string());
        log.insert("shrink_trace".to_string(), "none".to_string());
        log.insert("reason_code".to_string(), reason_code.to_string());
        log
    }

    fn assert_log_contract(log: &BTreeMap<String, String>) {
        for key in [
            "ts_utc",
            "suite_id",
            "test_id",
            "packet_id",
            "fixture_id",
            "scenario_id",
            "mode",
            "seed",
            "input_digest",
            "output_digest",
            "env_fingerprint",
            "artifact_refs",
            "replay_command",
            "duration_ms",
            "outcome",
            "contract_id",
            "shrink_trace",
            "reason_code",
        ] {
            assert!(
                log.contains_key(key),
                "property log missing required key '{key}'"
            );
        }
    }

    #[test]
    fn scalar_meta_is_valid() {
        let meta = TensorMeta::scalar(DType::F64, Device::Cpu);
        assert!(meta.validate().is_ok());
        assert!(meta.shape().is_empty());
        assert!(meta.strides().is_empty());
        assert_eq!(meta.numel(), 1);
        assert!(meta.is_contiguous());
    }

    #[test]
    fn dense_tensor_from_contiguous_values_accepts_matching_storage() {
        let tensor = DenseTensor::from_contiguous_values(vec![1.0, 2.0, 3.0], vec![3], Device::Cpu)
            .expect("contiguous dense tensor should build");
        assert_eq!(
            tensor.contiguous_values().expect("slice should resolve"),
            &[1.0, 2.0, 3.0]
        );
        assert_eq!(tensor.meta().shape(), &[3]);
        assert_eq!(tensor.meta().dtype(), DType::F64);
    }

    #[test]
    fn dense_tensor_contiguous_view_rejects_non_contiguous_layout() {
        let meta =
            TensorMeta::from_shape_and_strides(vec![2, 2], vec![4, 1], 0, DType::F64, Device::Cpu)
                .expect("meta should validate");
        let tensor = DenseTensor::from_storage(meta, vec![1.0; 6])
            .expect("non-contiguous metadata should still construct tensor storage");
        let err = tensor
            .contiguous_values()
            .expect_err("non-contiguous layout must fail contiguous view");
        assert!(matches!(err, DenseTensorError::UnsupportedLayout));
    }

    #[test]
    fn dense_tensor_rejects_insufficient_storage_for_offset() {
        let meta = TensorMeta::from_shape(vec![3], DType::F64, Device::Cpu).with_storage_offset(2);
        let err = DenseTensor::from_storage(meta, vec![1.0, 2.0, 3.0])
            .expect_err("offset span must require enough storage");
        assert!(matches!(
            err,
            DenseTensorError::InsufficientStorage {
                needed: 5,
                actual: 3
            }
        ));
    }

    #[test]
    fn dense_tensor_rejects_insufficient_storage_for_strided_layout() {
        let meta =
            TensorMeta::from_shape_and_strides(vec![2, 2], vec![4, 1], 0, DType::F64, Device::Cpu)
                .expect("strided meta should validate");
        let err = DenseTensor::from_storage(meta, vec![1.0; 5])
            .expect_err("strided span must require enough backing storage");
        assert!(matches!(
            err,
            DenseTensorError::InsufficientStorage {
                needed: 6,
                actual: 5
            }
        ));
    }

    #[test]
    fn shape_builds_contiguous_strides() {
        let meta = TensorMeta::from_shape(vec![2, 3, 4], DType::F64, Device::Cpu);
        assert_eq!(meta.strides(), &[12, 4, 1]);
        assert_eq!(meta.numel(), 24);
        assert!(meta.is_contiguous());
    }

    #[test]
    fn singleton_dim_stride_variation_is_still_contiguous() {
        let broadcast_meta =
            TensorMeta::from_shape_and_strides(vec![1, 3], vec![0, 1], 0, DType::F64, Device::Cpu)
                .expect("broadcast shape should validate");
        assert!(
            broadcast_meta.is_contiguous(),
            "singleton stride should not break contiguous semantics"
        );

        let interior_singleton_meta = TensorMeta::from_shape_and_strides(
            vec![2, 1, 4],
            vec![4, 99, 1],
            0,
            DType::F64,
            Device::Cpu,
        )
        .expect("interior singleton stride should validate");
        assert!(
            interior_singleton_meta.is_contiguous(),
            "interior singleton stride should be ignored for contiguity"
        );
    }

    #[test]
    fn non_singleton_stride_mismatch_is_not_contiguous() {
        let meta =
            TensorMeta::from_shape_and_strides(vec![2, 3], vec![0, 1], 0, DType::F64, Device::Cpu)
                .expect("meta should validate");
        assert!(
            !meta.is_contiguous(),
            "non-singleton zero stride should fail contiguous check"
        );
    }

    #[test]
    fn empty_strided_views_are_contiguous_without_reading_storage() {
        let meta = TensorMeta::from_shape_and_strides(
            vec![2, 0, 3],
            vec![23, 777, 5],
            2,
            DType::F64,
            Device::Cpu,
        )
        .expect("empty strided metadata should validate");
        assert!(meta.is_contiguous());
        let tensor = DenseTensor::from_storage(meta.clone(), vec![5.0, 6.0])
            .expect("empty view needs storage only up to its offset");
        assert!(tensor.contiguous_values().unwrap().is_empty());
        assert!(tensor.contiguous_values_as_f64().unwrap().is_empty());

        let complex_meta = TensorMeta::from_shape_and_strides(
            meta.shape().to_vec(),
            meta.strides().to_vec(),
            meta.storage_offset(),
            DType::Complex128,
            Device::Cpu,
        )
        .unwrap();
        let complex = DenseTensor::from_storage_complex128(
            complex_meta,
            vec![Complex128::new(1.0, 2.0), Complex128::new(3.0, 4.0)],
        )
        .unwrap();
        assert!(complex.contiguous_values_complex128().unwrap().is_empty());

        assert!(matches!(
            DenseTensor::from_storage(meta.clone(), vec![5.0]),
            Err(DenseTensorError::InsufficientStorage {
                needed: 2,
                actual: 1,
            })
        ));
        let mut malformed = meta;
        malformed.strides.pop();
        assert!(
            !malformed.is_contiguous(),
            "empty shapes must still reject stride-rank mismatches"
        );
    }

    #[test]
    fn custom_strides_validate_and_index_into_storage() {
        let meta =
            TensorMeta::from_shape_and_strides(vec![2, 2], vec![4, 1], 3, DType::F64, Device::Cpu)
                .expect("meta should validate");

        assert_eq!(meta.storage_index_for(&[0, 0]).expect("index 0,0"), 3);
        assert_eq!(meta.storage_index_for(&[1, 1]).expect("index 1,1"), 8);
    }

    #[test]
    fn index_rank_and_bounds_are_guarded() {
        let meta = TensorMeta::from_shape(vec![2, 3], DType::F64, Device::Cpu);

        let rank_err = meta
            .storage_index_for(&[1])
            .expect_err("rank mismatch should fail");
        assert!(matches!(
            rank_err,
            TensorMetaError::IndexRankMismatch {
                expected: 2,
                actual: 1
            }
        ));

        let oob_err = meta
            .storage_index_for(&[2, 0])
            .expect_err("out-of-bounds index should fail");
        assert!(matches!(
            oob_err,
            TensorMetaError::IndexOutOfBounds {
                dim: 0,
                index: 2,
                size: 2
            }
        ));
    }

    #[test]
    fn validate_rejects_stride_overflow() {
        let err = TensorMeta::from_shape_and_strides(
            vec![3],
            vec![usize::MAX],
            0,
            DType::F64,
            Device::Cpu,
        )
        .expect_err("overflowing stride span must fail validation");

        assert!(matches!(
            err,
            TensorMetaError::StrideOverflow { size: 3, stride } if stride == usize::MAX
        ));
    }

    #[test]
    fn storage_index_for_rejects_storage_offset_overflow() {
        let meta = TensorMeta::from_shape(vec![2], DType::F64, Device::Cpu)
            .with_storage_offset(usize::MAX);
        let err = meta
            .storage_index_for(&[1])
            .expect_err("overflowing storage offset accumulation must fail");

        assert!(matches!(
            err,
            TensorMetaError::StorageOffsetOverflow {
                storage_offset,
                max_linear_offset: 1
            } if storage_offset == usize::MAX
        ));
    }

    #[test]
    fn compatibility_checks_dtype_and_device() {
        let lhs = ScalarTensor::new(1.0, DType::F64, Device::Cpu);
        let rhs = ScalarTensor::new(2.0, DType::F64, Device::Cpu);
        assert!(ensure_compatible(&lhs, &rhs).is_ok());
    }

    #[test]
    fn compatibility_checks_reject_dtype_mismatch() {
        let lhs = ScalarTensor::new(1.0, DType::F64, Device::Cpu);
        let rhs = ScalarTensor::new(2.0, DType::F32, Device::Cpu);
        let err = ensure_compatible(&lhs, &rhs).expect_err("dtype mismatch must fail");
        assert!(matches!(
            err,
            super::TensorCompatError::DTypeMismatch {
                lhs: DType::F64,
                rhs: DType::F32
            }
        ));
    }

    #[test]
    fn compatibility_checks_reject_device_mismatch() {
        let lhs = ScalarTensor::new(1.0, DType::F64, Device::Cpu);
        let rhs = ScalarTensor::new(2.0, DType::F64, Device::Cuda);
        let err = ensure_compatible(&lhs, &rhs).expect_err("device mismatch must fail");
        assert!(matches!(
            err,
            super::TensorCompatError::DeviceMismatch {
                lhs: Device::Cpu,
                rhs: Device::Cuda
            }
        ));
    }

    #[test]
    fn contiguous_stride_helper_handles_scalar() {
        assert_eq!(contiguous_strides(&[]), Vec::<usize>::new());
    }

    #[test]
    fn numel_saturates_on_overflow() {
        let meta = TensorMeta::from_shape(vec![usize::MAX, 2], DType::F64, Device::Cpu);
        assert_eq!(meta.numel(), usize::MAX);
    }

    #[test]
    fn numel_zero_dimension_short_circuits_before_overflow() {
        let meta = TensorMeta::from_shape(vec![usize::MAX, 2, 0], DType::F64, Device::Cpu);
        assert_eq!(meta.numel(), 0);
    }

    #[test]
    fn tensor_meta_numel_golden_summary_matches_fixture() {
        use std::fmt::Write as _;

        let scalar = TensorMeta::scalar(DType::F64, Device::Cpu);
        let normal_shape = vec![2, 3, 5, 7, 11, 13, 17, 19];
        let normal = TensorMeta::from_shape(normal_shape.clone(), DType::F64, Device::Cpu);
        let zero_shape = vec![8, 0, usize::MAX];
        let zero = TensorMeta::from_shape(zero_shape.clone(), DType::F64, Device::Cpu);
        let overflow_shape = vec![usize::MAX, 2];
        let overflow = TensorMeta::from_shape(overflow_shape.clone(), DType::F64, Device::Cpu);

        let mut summary = String::new();
        summary.push_str("ft_core_numel_pass22\n");
        let _ = writeln!(&mut summary, "scalar={}", scalar.numel());
        let _ = writeln!(&mut summary, "normal_shape={normal_shape:?}");
        let _ = writeln!(&mut summary, "normal_numel={}", normal.numel());
        let _ = writeln!(&mut summary, "normal_strides={:?}", normal.strides());
        let _ = writeln!(
            &mut summary,
            "normal_fingerprint={:016x}",
            normal.fingerprint64()
        );
        let _ = writeln!(&mut summary, "zero_shape={zero_shape:?}");
        let _ = writeln!(&mut summary, "zero_numel={}", zero.numel());
        let _ = writeln!(&mut summary, "overflow_shape={overflow_shape:?}");
        let _ = writeln!(&mut summary, "overflow_numel={}", overflow.numel());

        assert_eq!(
            summary,
            include_str!("../../../artifacts/optimization/golden_outputs/ft_core_numel_pass22.txt")
        );
    }

    #[test]
    fn dense_view_rejects_shape_overflow() {
        let tensor = DenseTensor::from_contiguous_values(vec![1.0], vec![1], Device::Cpu).unwrap();
        let err = tensor
            .view(vec![usize::MAX, 2])
            .expect_err("overflowing view shape must fail");
        assert!(matches!(err, DenseTensorError::ShapeOverflow { .. }));
    }

    #[test]
    fn dense_view_preserves_storage_offset() {
        let meta = TensorMeta::from_shape(vec![2], DType::F64, Device::Cpu).with_storage_offset(1);
        let tensor = DenseTensor::from_storage(meta, vec![99.0, 1.0, 2.0]).unwrap();

        let view = tensor.view(vec![1, 2]).unwrap();

        assert_eq!(view.storage_id(), tensor.storage_id());
        assert_eq!(view.meta().storage_offset(), 1);
        assert_eq!(view.meta().shape(), &[1, 2]);
        assert_eq!(view.contiguous_values().unwrap(), &[1.0, 2.0]);
    }

    #[test]
    fn dense_matrix_view_preserves_storage_offset() {
        let meta =
            TensorMeta::from_shape(vec![2, 2], DType::F64, Device::Cpu).with_storage_offset(2);
        let tensor = DenseTensor::from_storage(meta, vec![99.0, 98.0, 1.0, 2.0, 3.0, 4.0]).unwrap();

        let view = tensor.view(vec![4, 1]).unwrap();

        assert_eq!(view.storage_id(), tensor.storage_id());
        assert_eq!(view.meta().storage_offset(), 2);
        assert_eq!(view.meta().shape(), &[4, 1]);
        assert_eq!(view.contiguous_values().unwrap(), &[1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn dense_view_repartitions_strided_runs_without_copying() {
        let storage: Vec<f64> = (0..32).map(f64::from).collect();
        for (shape, strides, target, expected_strides) in [
            (vec![2, 3], vec![6, 2], vec![6], vec![2]),
            (vec![2, 3, 4], vec![1, 8, 2], vec![2, 12], vec![1, 2]),
            (vec![2, 3], vec![0, 0], vec![3, 2], vec![0, 0]),
            (vec![2, 1, 3], vec![9, 99, 2], vec![2, 3, 1], vec![9, 2, 2]),
            (vec![2, 3], vec![1, 2], vec![1, 2, 3, 1], vec![2, 1, 2, 2]),
        ] {
            let meta =
                TensorMeta::from_shape_and_strides(shape, strides, 1, DType::F64, Device::Cpu)
                    .unwrap();
            let input = DenseTensor::from_storage(meta, storage.clone()).unwrap();
            let output = input.view(target).unwrap();
            assert!(input.shares_storage_with(&output));
            assert_eq!(output.meta().storage_offset(), 1);
            assert_eq!(output.meta().strides(), expected_strides);
            assert_eq!(
                output.to_contiguous().unwrap().contiguous_values().unwrap(),
                input.to_contiguous().unwrap().contiguous_values().unwrap()
            );
        }
    }

    #[test]
    fn dense_view_rejects_merging_across_stride_breaks() {
        for strides in [vec![1, 2], vec![5, 1], vec![0, 1]] {
            let meta =
                TensorMeta::from_shape_and_strides(vec![2, 3], strides, 0, DType::F64, Device::Cpu)
                    .unwrap();
            let tensor = DenseTensor::from_storage(meta, vec![0.0; 8]).unwrap();
            assert!(matches!(
                tensor.view(vec![6]),
                Err(DenseTensorError::UnsupportedLayout)
            ));
        }
    }

    #[test]
    fn dense_view_empty_layout_preserves_or_recomputes_strides() {
        let meta =
            TensorMeta::from_shape_and_strides(vec![0, 2], vec![11, 3], 0, DType::F64, Device::Cpu)
                .unwrap();
        let tensor = DenseTensor::from_storage(meta, vec![]).unwrap();
        assert_eq!(tensor.view(vec![0, 2]).unwrap().meta().strides(), &[11, 3]);
        assert_eq!(
            tensor.view(vec![2, 0, 3]).unwrap().meta().strides(),
            &[3, 3, 1]
        );
    }

    #[test]
    fn dense_view_preserves_version_counter() {
        let mut tensor =
            DenseTensor::from_contiguous_values(vec![1.0, 2.0, 3.0, 4.0], vec![4], Device::Cpu)
                .unwrap();
        tensor
            .update_contiguous_values(&[5.0, 6.0, 7.0, 8.0])
            .unwrap();

        let view = tensor.view(vec![2, 2]).unwrap();

        assert_ne!(view.id(), tensor.id());
        assert_eq!(view.storage_id(), tensor.storage_id());
        assert_eq!(view.version(), tensor.version());
        assert_eq!(view.version(), 1);
        assert_eq!(view.contiguous_values().unwrap(), &[5.0, 6.0, 7.0, 8.0]);
    }

    #[test]
    fn dense_scalar_view_preserves_storage_offset() {
        let meta = TensorMeta::from_shape(vec![1], DType::F64, Device::Cpu).with_storage_offset(1);
        let tensor = DenseTensor::from_storage(meta, vec![99.0, 7.0]).unwrap();

        let view = tensor.view(vec![]).unwrap();

        assert_eq!(view.storage_id(), tensor.storage_id());
        assert_eq!(view.meta().storage_offset(), 1);
        assert_eq!(view.meta().shape(), &[] as &[usize]);
        assert_eq!(view.contiguous_values().unwrap(), &[7.0]);
    }

    #[test]
    fn dense_view_preserves_quantization_metadata() {
        let tensor = DenseTensor::from_contiguous_values_qint8(
            vec![0, 2, 4, 6],
            vec![4],
            Device::Cpu,
            0.5,
            -2,
        )
        .unwrap();

        let view = tensor.view(vec![2, 2]).unwrap();

        assert_eq!(view.storage_id(), tensor.storage_id());
        assert_eq!(view.meta().shape(), &[2, 2]);
        assert!(view.meta().quantization().is_some());
        assert_eq!(view.contiguous_values_qint8().unwrap(), &[0, 2, 4, 6]);
        assert_eq!(
            view.dequantized_values_as_f64().unwrap(),
            &[1.0, 2.0, 3.0, 4.0]
        );
    }

    #[test]
    fn dense_view_preserves_quint8_quantization_metadata() {
        let tensor = DenseTensor::from_contiguous_values_quint8(
            vec![10, 14, 18, 22],
            vec![4],
            Device::Cpu,
            0.25,
            10,
        )
        .unwrap();

        let view = tensor.view(vec![2, 2]).unwrap();

        assert_eq!(view.storage_id(), tensor.storage_id());
        assert_eq!(view.meta().shape(), &[2, 2]);
        assert!(view.meta().quantization().is_some());
        assert_eq!(view.contiguous_values_quint8().unwrap(), &[10, 14, 18, 22]);
        assert_eq!(
            view.dequantized_values_as_f64().unwrap(),
            &[0.0, 1.0, 2.0, 3.0]
        );
    }

    #[test]
    fn dense_quantized_offset_view_preserves_metadata() {
        let meta = TensorMeta::quantized_from_shape_and_strides(
            vec![2],
            vec![1],
            1,
            DType::QInt8,
            Device::Cpu,
            0.5,
            -2,
        )
        .unwrap();
        let tensor = DenseTensor::from_storage_qint8(meta, vec![99, 0, 2]).unwrap();

        let view = tensor.view(vec![1, 2]).unwrap();

        assert_eq!(view.storage_id(), tensor.storage_id());
        assert_eq!(view.meta().storage_offset(), 1);
        assert!(view.meta().quantization().is_some());
        assert_eq!(view.contiguous_values_qint8().unwrap(), &[0, 2]);
        assert_eq!(view.dequantized_values_as_f64().unwrap(), &[1.0, 2.0]);
    }

    #[test]
    fn sparse_coo_to_dense_rejects_shape_overflow() {
        let coords = vec![vec![0, 0]];
        let sparse = SparseCOOTensor::from_coords(
            &coords,
            vec![1.0],
            vec![usize::MAX, 2],
            DType::F64,
            Device::Cpu,
        )
        .expect("sparse COO should build with oversized shape");
        let err = sparse
            .to_dense()
            .expect_err("overflowing dense shape must fail");
        assert!(matches!(
            err,
            SparseTensorError::DenseTensor(DenseTensorError::ShapeOverflow { .. })
        ));
    }

    #[test]
    fn sparse_to_dense_rejects_byte_capacity_overflow_with_empty_storage() {
        for dtype in [
            DType::F64,
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::Complex64,
            DType::Complex128,
        ] {
            for columns in [isize::MAX as usize / dtype.element_size() + 1, usize::MAX] {
                let shape = vec![1, columns];
                let coo =
                    SparseCOOTensor::from_coords(&[], vec![], shape.clone(), dtype, Device::Cpu)
                        .unwrap();
                let csr = SparseCSRTensor::new(
                    DenseI64Tensor::from_contiguous_values(vec![0, 0], vec![2], Device::Cpu)
                        .unwrap(),
                    DenseI64Tensor::from_contiguous_values(vec![], vec![0], Device::Cpu).unwrap(),
                    coo.values().clone(),
                    [1, columns],
                )
                .unwrap();
                // Only empty value/index storage and two row pointers exist;
                // densification must reject both byte overflow cases as errors.
                for result in [coo.to_dense(), csr.to_dense()] {
                    assert!(matches!(
                        result,
                        Err(SparseTensorError::DenseTensor(DenseTensorError::ShapeOverflow {
                            shape: rejected,
                        })) if rejected == shape
                    ));
                }
            }
        }
    }

    #[test]
    fn sparse_to_dense_rejects_oversized_logical_index_temporaries() {
        let count = isize::MAX as usize / std::mem::size_of::<usize>() + 1;
        // Zero sparse dimensions permit many scalar entries with no coordinate
        // storage. Their broadcast values fit in one element, but the temporary
        // destination vector cannot be represented.
        let scalar = SparseCOOTensor::new(
            DenseI64Tensor::from_contiguous_values(vec![], vec![0, count], Device::Cpu).unwrap(),
            DenseTensor::from_storage_f32(
                TensorMeta::from_shape_and_strides(
                    vec![count],
                    vec![0],
                    0,
                    DType::F32,
                    Device::Cpu,
                )
                .unwrap(),
                vec![1.0],
            )
            .unwrap(),
            vec![],
            false,
        )
        .unwrap();
        assert!(matches!(
            scalar.to_dense(),
            Err(SparseTensorError::DenseTensor(
                DenseTensorError::ShapeOverflow { .. }
            ))
        ));

        // A single F16 dense block fits the output's two-byte element bound but
        // cannot allocate one usize offset for each broadcast block element.
        let block = SparseCOOTensor::new(
            DenseI64Tensor::from_contiguous_values(vec![0], vec![1, 1], Device::Cpu).unwrap(),
            DenseTensor::from_storage_f16(
                TensorMeta::from_shape_and_strides(
                    vec![1, count],
                    vec![0, 0],
                    0,
                    DType::F16,
                    Device::Cpu,
                )
                .unwrap(),
                vec![Float16::ONE],
            )
            .unwrap(),
            vec![1, count],
            true,
        )
        .unwrap();
        assert!(matches!(
            block.to_dense(),
            Err(SparseTensorError::DenseTensor(
                DenseTensorError::ShapeOverflow { .. }
            ))
        ));
    }

    #[test]
    fn out_of_place_result_gets_new_storage_and_version_bump() {
        let source = ScalarTensor::new(2.0, DType::F64, Device::Cpu);
        let derived = source.with_value(5.0);

        assert_ne!(source.id(), derived.id());
        assert_ne!(source.storage_id(), derived.storage_id());
        assert_eq!(derived.version(), source.version() + 1);
    }

    #[test]
    fn alias_view_shares_storage_identity() {
        let source = ScalarTensor::new(2.0, DType::F64, Device::Cpu);
        let alias = source.alias_view(0).expect("alias with zero offset");

        assert_ne!(source.id(), alias.id());
        assert_eq!(source.storage_id(), alias.storage_id());
        assert_eq!(source.version(), alias.version());
        assert_eq!(source.value(), alias.value());
    }

    #[test]
    fn in_place_updates_bump_version_and_fingerprint() {
        let mut tensor = ScalarTensor::new(2.0, DType::F64, Device::Cpu);
        let before = tensor.evidence_fingerprint64();
        tensor.set_in_place(7.0);
        let after = tensor.evidence_fingerprint64();

        assert_eq!(tensor.value(), 7.0);
        assert_eq!(tensor.version(), 1);
        assert_ne!(before, after);
    }

    #[test]
    fn meta_fingerprint_changes_when_offset_changes() {
        let a = TensorMeta::from_shape(vec![2, 2], DType::F64, Device::Cpu);
        let b = a.clone().with_storage_offset(1);
        assert_ne!(a.fingerprint64(), b.fingerprint64());
    }

    proptest! {
        #[test]
        fn prop_contiguous_stride_contract(shape in prop::collection::vec(1usize..=4, 1..=4)) {
            let strides = contiguous_strides(shape.as_slice());
            prop_assert_eq!(strides.len(), shape.len());
            prop_assert_eq!(strides.last().copied(), Some(1));

            let seed = det_seed(shape.as_slice());
            let log = build_property_log(
                "prop_contiguous_stride_contract",
                "strict",
                seed,
                seed,
                det_seed(strides.as_slice()),
                "contiguous_stride_contract_ok",
            );
            assert_log_contract(&log);
        }

        #[test]
        fn prop_numel_matches_shape_product(shape in prop::collection::vec(1usize..=6, 1..=4)) {
            let meta = TensorMeta::from_shape(shape.clone(), DType::F64, Device::Cpu);
            let expected: usize = shape.iter().copied().product();
            prop_assert_eq!(meta.numel(), expected);

            let seed = det_seed(shape.as_slice());
            let log = build_property_log(
                "prop_numel_matches_shape_product",
                "strict",
                seed,
                seed,
                expected as u64,
                "numel_product_contract_ok",
            );
            assert_log_contract(&log);
        }

        #[test]
        fn prop_contiguous_index_bounds(shape in prop::collection::vec(1usize..=4, 1..=4)) {
            let meta = TensorMeta::from_shape(shape.clone(), DType::F64, Device::Cpu);
            let zero_index = vec![0; shape.len()];
            let max_index = shape.iter().map(|dim| dim - 1).collect::<Vec<_>>();

            let zero_linear = meta.storage_index_for(zero_index.as_slice()).expect("zero index must be valid");
            let max_linear = meta.storage_index_for(max_index.as_slice()).expect("max index must be valid");

            prop_assert_eq!(zero_linear, 0);
            prop_assert!(max_linear < meta.numel());

            let seed = det_seed(shape.as_slice());
            let log = build_property_log(
                "prop_contiguous_index_bounds",
                "strict",
                seed,
                seed,
                max_linear as u64,
                "index_bounds_contract_ok",
            );
            assert_log_contract(&log);
        }

        #[test]
        fn prop_with_value_bumps_version_and_storage(
            source_value in -1_000.0f64..1_000.0f64,
            derived_value in -1_000.0f64..1_000.0f64,
        ) {
            let source = ScalarTensor::new(source_value, DType::F64, Device::Cpu);
            let derived = source.with_value(derived_value);

            prop_assert_eq!(derived.version(), source.version() + 1);
            prop_assert_ne!(derived.storage_id(), source.storage_id());

            let source_seed = source_value.to_bits() as usize;
            let derived_seed = derived_value.to_bits() as usize;
            let seed = det_seed([source_seed, derived_seed].as_slice());
            let log = build_property_log(
                "prop_with_value_bumps_version_and_storage",
                "strict",
                seed,
                source.evidence_fingerprint64(),
                derived.evidence_fingerprint64(),
                "version_storage_contract_ok",
            );
            assert_log_contract(&log);
        }

        #[test]
        fn prop_rank_stride_mismatch_fail_closed(
            shape in prop::collection::vec(1usize..=4, 1..=4),
            extra in 1usize..=3,
        ) {
            let strides = vec![1usize; shape.len() + extra];
            let err = TensorMeta::from_shape_and_strides(
                shape.clone(),
                strides,
                0,
                DType::F64,
                Device::Cpu,
            )
            .expect_err("rank/stride mismatch must fail");

            match err {
                TensorMetaError::RankStrideMismatch { .. } => {}
                other => prop_assert!(false, "expected RankStrideMismatch, got {other:?}"),
            }

            let seed = det_seed(shape.as_slice());
            let log = build_property_log(
                "prop_rank_stride_mismatch_fail_closed",
                "strict",
                seed,
                seed,
                0,
                "rank_stride_mismatch_fail_closed",
            );
            assert_log_contract(&log);
        }
    }

    // ── bd-2wwr: DenseTensor accessors and methods ──

    #[test]
    fn dense_tensor_id_storage_id_version_accessors() {
        let dt = DenseTensor::from_contiguous_values(vec![1.0, 2.0, 3.0], vec![3], Device::Cpu)
            .expect("create dense tensor");
        // id and storage_id should be nonzero (unique)
        assert!(dt.id() > 0);
        assert!(dt.storage_id() > 0);
        assert_eq!(dt.version(), 0);
    }

    #[test]
    fn dense_tensor_storage_accessor() {
        let vals = vec![10.0, 20.0, 30.0, 40.0];
        let dt = DenseTensor::from_contiguous_values(vals.clone(), vec![4], Device::Cpu)
            .expect("create dense tensor");
        assert_eq!(
            dt.storage().expect("f64 storage should be accessible"),
            &[10.0, 20.0, 30.0, 40.0]
        );
    }

    #[test]
    fn dense_tensor_storage_accessor_rejects_non_f64_dtype() {
        let dt = DenseTensor::from_storage_f32(
            TensorMeta::from_shape(vec![2], DType::F32, Device::Cpu),
            vec![1.0f32, 2.0],
        )
        .expect("create f32 dense tensor");
        let err = dt
            .storage()
            .expect_err("raw f64 storage access should reject f32 tensors");
        assert!(matches!(
            err,
            DenseTensorError::UnsupportedStorageAccess { dtype: DType::F32 }
        ));
    }

    #[test]
    fn dense_tensor_replace_storage_success() {
        let mut dt = DenseTensor::from_contiguous_values(vec![1.0, 2.0, 3.0], vec![3], Device::Cpu)
            .expect("create dense tensor");
        assert_eq!(dt.version(), 0);

        dt.update_contiguous_values(&[4.0, 5.0, 6.0])
            .expect("replace with same-length storage should succeed");
        assert_eq!(dt.version(), 1);
        assert_eq!(
            dt.storage().expect("f64 storage should be accessible"),
            &[4.0, 5.0, 6.0]
        );
    }

    #[test]
    fn dense_tensor_update_contiguous_values_with_mutates_in_place() {
        let mut dt = DenseTensor::from_contiguous_values(vec![1.0, 2.0, 3.0], vec![3], Device::Cpu)
            .expect("create dense tensor");
        assert_eq!(dt.version(), 0);

        dt.update_contiguous_values_with(|values| {
            for value in values {
                *value *= 2.0;
            }
        })
        .expect("closure update should succeed");

        assert_eq!(dt.version(), 1);
        assert_eq!(
            dt.storage().expect("f64 storage should be accessible"),
            &[2.0, 4.0, 6.0]
        );
    }

    #[test]
    fn dense_tensor_replace_storage_wrong_length() {
        let mut dt = DenseTensor::from_contiguous_values(vec![1.0, 2.0, 3.0], vec![3], Device::Cpu)
            .expect("create dense tensor");
        let err = dt
            .update_contiguous_values(&[1.0, 2.0])
            .expect_err("replace with different-length storage should fail");
        assert!(
            matches!(
                err,
                DenseTensorError::InsufficientStorage {
                    needed: 3,
                    actual: 2
                }
            ),
            "expected InsufficientStorage, got {err:?}"
        );
        // version should NOT have been bumped
        assert_eq!(dt.version(), 0);
    }

    #[test]
    fn dense_tensor_dispatch_values_returns_storage_slice() {
        let dt = DenseTensor::from_contiguous_values(vec![5.0, 6.0, 7.0], vec![3], Device::Cpu)
            .expect("create dense tensor");
        let vals = dt
            .dispatch_values()
            .expect("dispatch_values should succeed");
        assert_eq!(vals, &[5.0, 6.0, 7.0]);
    }

    #[test]
    fn dense_tensor_from_storage_rejects_dtype_mismatch() {
        // from_storage takes Vec<f64>, so passing F32 meta is a mismatch
        let meta = TensorMeta::from_shape(vec![2], DType::F32, Device::Cpu);
        let err = DenseTensor::from_storage(meta, vec![1.0, 2.0])
            .expect_err("F32 meta with f64 storage should be rejected");
        assert!(
            matches!(err, DenseTensorError::UnsupportedDType(DType::F32)),
            "expected UnsupportedDType(F32), got {err:?}"
        );

        // from_storage_f32 with F64 meta is also a mismatch
        let meta = TensorMeta::from_shape(vec![2], DType::F64, Device::Cpu);
        let err = DenseTensor::from_storage_f32(meta, vec![1.0f32, 2.0])
            .expect_err("F64 meta with f32 storage should be rejected");
        assert!(
            matches!(err, DenseTensorError::UnsupportedDType(DType::F64)),
            "expected UnsupportedDType(F64), got {err:?}"
        );
    }

    #[test]
    fn dense_tensor_from_storage_rejects_insufficient_storage() {
        let meta = TensorMeta::from_shape(vec![5], DType::F64, Device::Cpu);
        let err = DenseTensor::from_storage(meta, vec![1.0, 2.0])
            .expect_err("too-short storage should be rejected");
        assert!(
            matches!(
                err,
                DenseTensorError::InsufficientStorage {
                    needed: 5,
                    actual: 2
                }
            ),
            "expected InsufficientStorage, got {err:?}"
        );
    }

    #[test]
    fn dense_tensor_replace_storage_bumps_version_multiple() {
        let mut dt = DenseTensor::from_contiguous_values(vec![0.0, 0.0], vec![2], Device::Cpu)
            .expect("create dense tensor");
        for i in 1..=5 {
            dt.update_contiguous_values(&[i as f64, i as f64 * 2.0])
                .expect("replace should succeed");
        }
        assert_eq!(dt.version(), 5);
    }

    // ── Integer DType tests ───────────────────────────────────────────

    #[test]
    fn dtype_element_sizes() {
        assert_eq!(DType::F64.element_size(), 8);
        assert_eq!(DType::F32.element_size(), 4);
        assert_eq!(DType::QInt8.element_size(), 1);
        assert_eq!(DType::QUInt8.element_size(), 1);
        assert_eq!(DType::I64.element_size(), 8);
        assert_eq!(DType::I32.element_size(), 4);
    }

    #[test]
    fn dtype_is_floating_point() {
        assert!(DType::F64.is_floating_point());
        assert!(DType::F32.is_floating_point());
        assert!(!DType::QInt8.is_floating_point());
        assert!(!DType::QUInt8.is_floating_point());
        assert!(!DType::I64.is_floating_point());
        assert!(!DType::I32.is_floating_point());
    }

    #[test]
    fn dtype_is_integer() {
        assert!(!DType::F64.is_integer());
        assert!(!DType::F32.is_integer());
        assert!(!DType::QInt8.is_integer());
        assert!(!DType::QUInt8.is_integer());
        assert!(DType::I64.is_integer());
        assert!(DType::I32.is_integer());
    }

    #[test]
    fn dtype_is_quantized() {
        assert!(DType::QInt8.is_quantized());
        assert!(DType::QUInt8.is_quantized());
        assert!(!DType::F32.is_quantized());
        assert!(!DType::I64.is_quantized());
    }

    #[test]
    fn tensor_meta_requires_quantization_params_for_quantized_dtype() {
        let missing = TensorMeta::from_shape(vec![2], DType::QInt8, Device::Cpu)
            .validate()
            .expect_err("qint8 metadata requires qparams");
        assert!(matches!(
            missing,
            TensorMetaError::MissingQuantizationParams {
                dtype: DType::QInt8
            }
        ));

        let unexpected = TensorMeta::from_shape(vec![2], DType::F64, Device::Cpu)
            .with_quantization(QuantizationParams::new(0.25, 3).expect("qparams"))
            .validate()
            .expect_err("f64 metadata cannot carry qparams");
        assert!(matches!(
            unexpected,
            TensorMetaError::UnexpectedQuantizationParams { dtype: DType::F64 }
        ));

        let invalid_scale =
            QuantizationParams::new(0.0, 0).expect_err("zero quantization scale must be rejected");
        assert!(matches!(
            invalid_scale,
            TensorMetaError::InvalidQuantizationScale { .. }
        ));
    }

    #[test]
    fn dense_tensor_accepts_qint8_storage_with_quantized_meta() {
        let tensor = DenseTensor::from_contiguous_values_qint8(
            vec![-10, 0, 10],
            vec![3],
            Device::Cpu,
            0.5,
            0,
        )
        .expect("qint8 dense tensor");

        assert_eq!(tensor.meta().dtype(), DType::QInt8);
        let qparams = tensor
            .meta()
            .quantization()
            .expect("quantization params should be present");
        assert_eq!(qparams.scale(), 0.5);
        assert_eq!(qparams.zero_point(), 0);
        assert_eq!(
            tensor.contiguous_values_qint8().expect("raw qint8"),
            &[-10, 0, 10]
        );
        assert_eq!(
            tensor
                .dequantized_values_as_f64()
                .expect("dequantized qint8"),
            vec![-5.0, 0.0, 5.0]
        );
    }

    #[test]
    fn dense_tensor_dequantizes_qint8_per_channel_by_axis() {
        let tensor = DenseTensor::from_contiguous_values_qint8_per_channel(
            vec![1, 2, 3, 4, 5, 6],
            vec![2, 3],
            Device::Cpu,
            vec![0.5, 0.25],
            vec![1, 2],
            0,
        )
        .expect("per-channel qint8 dense tensor");

        let qparams = tensor
            .meta()
            .quantization()
            .expect("per-channel quantization params");
        assert_eq!(qparams.axis(), Some(0));
        assert_eq!(qparams.scales(), vec![0.5, 0.25]);
        assert_eq!(qparams.zero_points(), &[1, 2]);
        assert_eq!(
            tensor
                .dequantized_values_as_f64()
                .expect("dequantized per-channel qint8"),
            vec![0.0, 0.5, 1.0, 0.5, 0.75, 1.0]
        );
    }

    #[test]
    fn dense_tensor_dequantizes_per_channel_mid_axis_rank3() {
        // axis=1 on a rank-3 [2,2,2] tensor: `inner` = product(shape[2..]) = 2 spans
        // the trailing dim, exercising the hoisted multi-dim inner-product path.
        // channel index = (flat_idx / 2) % 2.
        let tensor = DenseTensor::from_contiguous_values_quint8_per_channel(
            vec![2, 4, 6, 8, 10, 12, 14, 16],
            vec![2, 2, 2],
            Device::Cpu,
            vec![0.5, 0.25],
            vec![0, 0],
            1,
        )
        .expect("per-channel quint8 rank-3 dense tensor");

        assert_eq!(
            tensor
                .dequantized_values_as_f64()
                .expect("dequantized per-channel quint8 rank-3"),
            vec![1.0, 2.0, 1.5, 2.0, 5.0, 6.0, 3.5, 4.0]
        );
    }

    #[test]
    fn tensor_meta_rejects_per_channel_qparams_with_wrong_axis_size() {
        let err = TensorMeta::quantized_per_channel_from_shape(
            vec![2, 3],
            DType::QInt8,
            Device::Cpu,
            vec![0.5, 0.25],
            vec![1, 2],
            1,
        )
        .expect_err("axis=1 requires three qparam channels");

        assert!(matches!(
            err,
            TensorMetaError::QuantizationChannelCountMismatch {
                axis: 1,
                expected: 3,
                actual: 2
            }
        ));
    }

    #[test]
    fn dense_tensor_accepts_quint8_storage_with_quantized_meta() {
        let tensor = DenseTensor::from_contiguous_values_quint8(
            vec![0, 128, 255],
            vec![3],
            Device::Cpu,
            0.25,
            128,
        )
        .expect("quint8 dense tensor");

        assert_eq!(tensor.meta().dtype(), DType::QUInt8);
        assert_eq!(
            tensor.contiguous_values_quint8().expect("raw quint8"),
            &[0, 128, 255]
        );
        assert_eq!(
            tensor
                .dequantized_values_as_f64()
                .expect("dequantized quint8"),
            vec![-32.0, 0.0, 31.75]
        );
    }

    proptest! {
        // Metamorphic/property coverage for the freshly-churned sparse COO path
        // (frankentorch-b2yob). (1) to_dense scatter-adds and SUMS duplicate
        // coordinates bit-exactly (torch non-coalesced parity); (2) coalesced
        // construction accepts exactly the strictly lex-sorted-unique inputs.
        #[test]
        fn prop_coo_to_dense_scatter_adds_and_sums_duplicates(
            rows in 1usize..=4,
            cols in 1usize..=4,
            raw in prop::collection::vec((0usize..16, 0usize..16, -100.0f64..100.0f64), 1..=12),
        ) {
            let nnz = raw.len();
            let mut row_idx: Vec<i64> = Vec::with_capacity(nnz);
            let mut col_idx: Vec<i64> = Vec::with_capacity(nnz);
            let mut vals: Vec<f64> = Vec::with_capacity(nnz);
            let mut expected = vec![0.0f64; rows * cols];
            for (r, c, v) in &raw {
                let rr = r % rows;
                let cc = c % cols;
                row_idx.push(rr as i64);
                col_idx.push(cc as i64);
                vals.push(*v);
                // Independent scatter-add in the SAME nnz order to_dense uses, so
                // the float summation is bit-for-bit comparable.
                expected[rr * cols + cc] += *v;
            }
            let mut flat = row_idx;
            flat.extend(col_idx.iter().copied());
            let indices = DenseI64Tensor::from_contiguous_values(flat, vec![2, nnz], Device::Cpu)
                .expect("indices");
            let values = DenseTensor::from_contiguous_values(vals, vec![nnz], Device::Cpu)
                .expect("values");
            // coalesced=false: duplicate coordinates are allowed and must be summed.
            let coo = SparseCOOTensor::new(indices, values, vec![rows, cols], false)
                .expect("coo construct");
            let dense = coo.to_dense().expect("to_dense");
            let got = dense.contiguous_values_as_f64().expect("dense values");
            for k in 0..rows * cols {
                prop_assert_eq!(got[k].to_bits(), expected[k].to_bits());
            }
            let seed = det_seed(&[rows, cols, nnz]);
            let log = build_property_log(
                "prop_coo_to_dense_scatter_adds_and_sums_duplicates",
                "strict",
                seed,
                seed,
                det_seed(&[got.len()]),
                "coo_to_dense_scatter_sum_ok",
            );
            assert_log_contract(&log);
        }

        #[test]
        fn prop_coalesced_coo_accepts_iff_strictly_sorted_unique(
            rows in 1usize..=4,
            cols in 1usize..=4,
            raw in prop::collection::vec((0usize..8, 0usize..8), 1..=8),
        ) {
            let nnz = raw.len();
            let coords: Vec<(i64, i64)> = raw
                .iter()
                .map(|(r, c)| ((r % rows) as i64, (c % cols) as i64))
                .collect();
            // Tuple Ord is lexicographic on (row, col) — exactly the dim-0-then-dim-1
            // order the coalesced validator enforces.
            let strictly_sorted_unique = (1..nnz).all(|i| coords[i - 1] < coords[i]);
            let mut flat: Vec<i64> = coords.iter().map(|(r, _)| *r).collect();
            flat.extend(coords.iter().map(|(_, c)| *c));
            let indices = DenseI64Tensor::from_contiguous_values(flat, vec![2, nnz], Device::Cpu)
                .expect("indices");
            let values =
                DenseTensor::from_contiguous_values(vec![1.0f64; nnz], vec![nnz], Device::Cpu)
                    .expect("values");
            let result = SparseCOOTensor::new(indices, values, vec![rows, cols], true);
            // Coordinates are in-bounds and shapes are consistent, so the ONLY
            // construction failure reason is the coalesced invariant.
            prop_assert_eq!(result.is_ok(), strictly_sorted_unique);
            let seed = det_seed(&[rows, cols, nnz]);
            let log = build_property_log(
                "prop_coalesced_coo_accepts_iff_strictly_sorted_unique",
                "strict",
                seed,
                seed,
                det_seed(&[usize::from(strictly_sorted_unique)]),
                "coalesced_coo_validation_characterized",
            );
            assert_log_contract(&log);
        }
    }

    #[test]
    fn tensor_meta_with_integer_dtypes() {
        let meta_i64 = TensorMeta::from_shape(vec![2, 3], DType::I64, Device::Cpu);
        assert_eq!(meta_i64.dtype(), DType::I64);
        assert_eq!(meta_i64.numel(), 6);
        assert_eq!(meta_i64.strides(), &[3, 1]);
        assert!(meta_i64.is_contiguous());

        let meta_i32 = TensorMeta::from_shape(vec![4], DType::I32, Device::Cpu);
        assert_eq!(meta_i32.dtype(), DType::I32);
        assert_eq!(meta_i32.numel(), 4);
    }

    #[test]
    fn dense_i64_tensor_from_contiguous_values() {
        let dt = DenseI64Tensor::from_contiguous_values(vec![1, 2, 3, 4], vec![2, 2], Device::Cpu)
            .expect("create i64 tensor");
        assert_eq!(dt.meta().shape(), &[2, 2]);
        assert_eq!(dt.meta().dtype(), DType::I64);
        assert_eq!(dt.contiguous_values().expect("values"), &[1i64, 2, 3, 4]);
        assert!(dt.id() > 0);
        assert_eq!(dt.version(), 0);
    }

    #[test]
    fn dense_i32_tensor_from_contiguous_values() {
        let dt = DenseI32Tensor::from_contiguous_values(vec![10, 20, 30], vec![3], Device::Cpu)
            .expect("create i32 tensor");
        assert_eq!(dt.meta().shape(), &[3]);
        assert_eq!(dt.meta().dtype(), DType::I32);
        assert_eq!(dt.contiguous_values().expect("values"), &[10i32, 20, 30]);
    }

    #[test]
    fn dense_i64_tensor_rejects_wrong_dtype() {
        let meta = TensorMeta::from_shape(vec![2], DType::F64, Device::Cpu);
        let err = DenseI64Tensor::from_storage(meta, vec![1, 2])
            .expect_err("wrong dtype should be rejected");
        assert!(matches!(
            err,
            DenseTensorError::UnsupportedDType(DType::F64)
        ));
    }

    #[test]
    fn dense_i32_tensor_rejects_wrong_dtype() {
        let meta = TensorMeta::from_shape(vec![2], DType::I64, Device::Cpu);
        let err = DenseI32Tensor::from_storage(meta, vec![1, 2])
            .expect_err("wrong dtype should be rejected");
        assert!(matches!(
            err,
            DenseTensorError::UnsupportedDType(DType::I64)
        ));
    }

    #[test]
    fn dense_i64_tensor_rejects_insufficient_storage() {
        let meta = TensorMeta::from_shape(vec![5], DType::I64, Device::Cpu);
        let err = DenseI64Tensor::from_storage(meta, vec![1, 2])
            .expect_err("insufficient storage should fail");
        assert!(matches!(
            err,
            DenseTensorError::InsufficientStorage {
                needed: 5,
                actual: 2
            }
        ));
    }

    #[test]
    fn dense_i64_tensor_rejects_storage_span_overflow() {
        let meta = TensorMeta::from_shape(vec![1], DType::I64, Device::Cpu)
            .with_storage_offset(usize::MAX);
        let err =
            DenseI64Tensor::from_storage(meta, vec![1]).expect_err("overflowing span must fail");
        assert!(matches!(
            err,
            DenseTensorError::StorageSpanOverflow {
                storage_offset,
                numel: 1
            } if storage_offset == usize::MAX
        ));
    }

    #[test]
    fn dense_i64_tensor_negative_values() {
        let dt = DenseI64Tensor::from_contiguous_values(
            vec![-100, 0, i64::MAX, i64::MIN],
            vec![4],
            Device::Cpu,
        )
        .expect("create with extreme values");
        let vals = dt.contiguous_values().expect("values");
        assert_eq!(vals[0], -100);
        assert_eq!(vals[2], i64::MAX);
        assert_eq!(vals[3], i64::MIN);
    }

    #[test]
    fn dense_i32_tensor_extreme_values() {
        let dt = DenseI32Tensor::from_contiguous_values(
            vec![i32::MAX, i32::MIN, 0, -1],
            vec![4],
            Device::Cpu,
        )
        .expect("create with extreme values");
        let vals = dt.contiguous_values().expect("values");
        assert_eq!(vals[0], i32::MAX);
        assert_eq!(vals[1], i32::MIN);
    }

    #[test]
    fn dense_i64_tensor_scalar() {
        let dt = DenseI64Tensor::from_contiguous_values(vec![42], vec![], Device::Cpu)
            .expect("scalar i64 tensor");
        assert_eq!(dt.meta().shape(), &[] as &[usize]);
        assert_eq!(dt.meta().numel(), 1);
        assert_eq!(dt.contiguous_values().expect("values"), &[42]);
    }

    #[test]
    fn dense_i64_tensor_empty() {
        let dt = DenseI64Tensor::from_contiguous_values(vec![], vec![0], Device::Cpu)
            .expect("empty i64 tensor");
        assert_eq!(dt.meta().numel(), 0);
        assert_eq!(dt.contiguous_values().expect("values"), &[] as &[i64]);
    }

    #[test]
    fn dense_i64_tensor_storage_accessor() {
        let dt = DenseI64Tensor::from_contiguous_values(vec![5, 6, 7], vec![3], Device::Cpu)
            .expect("create i64 tensor");
        assert_eq!(dt.storage(), &[5i64, 6, 7]);
    }

    #[test]
    fn dense_i32_tensor_storage_accessor() {
        let dt = DenseI32Tensor::from_contiguous_values(vec![8, 9], vec![2], Device::Cpu)
            .expect("create i32 tensor");
        assert_eq!(dt.storage(), &[8i32, 9]);
    }

    #[test]
    fn dense_i32_tensor_rejects_storage_span_overflow() {
        let meta = TensorMeta::from_shape(vec![1], DType::I32, Device::Cpu)
            .with_storage_offset(usize::MAX);
        let err =
            DenseI32Tensor::from_storage(meta, vec![1]).expect_err("overflowing span must fail");
        assert!(matches!(
            err,
            DenseTensorError::StorageSpanOverflow {
                storage_offset,
                numel: 1
            } if storage_offset == usize::MAX
        ));
    }

    // ---- Bool DType tests (bd-2do9.2) ----

    #[test]
    fn bool_dtype_element_size_is_1() {
        assert_eq!(DType::Bool.element_size(), 1);
    }

    #[test]
    fn bool_dtype_is_not_floating_point() {
        assert!(!DType::Bool.is_floating_point());
    }

    #[test]
    fn bool_dtype_is_not_integer() {
        assert!(!DType::Bool.is_integer());
    }

    #[test]
    fn bool_dtype_is_bool() {
        assert!(DType::Bool.is_bool());
        assert!(!DType::F64.is_bool());
        assert!(!DType::F32.is_bool());
        assert!(!DType::I64.is_bool());
        assert!(!DType::I32.is_bool());
    }

    #[test]
    fn dense_bool_tensor_from_bools() {
        let t = DenseBoolTensor::from_bools(&[true, false, true, false], vec![4], Device::Cpu)
            .expect("create bool tensor");
        assert_eq!(t.meta().dtype(), DType::Bool);
        assert_eq!(t.meta().shape(), &[4]);
        assert_eq!(t.contiguous_values().unwrap(), &[1u8, 0, 1, 0]);
        assert_eq!(
            t.contiguous_bools().unwrap(),
            vec![true, false, true, false]
        );
    }

    #[test]
    fn dense_bool_tensor_2d() {
        let t = DenseBoolTensor::from_bools(
            &[true, true, false, false, true, false],
            vec![2, 3],
            Device::Cpu,
        )
        .expect("create 2d bool tensor");
        assert_eq!(t.meta().shape(), &[2, 3]);
        assert_eq!(t.meta().numel(), 6);
        assert_eq!(t.contiguous_values().unwrap(), &[1u8, 1, 0, 0, 1, 0]);
    }

    #[test]
    fn dense_bool_tensor_rejects_wrong_dtype() {
        let meta = TensorMeta::from_shape(vec![2], DType::F64, Device::Cpu);
        let err =
            DenseBoolTensor::from_storage(meta, vec![0, 1]).expect_err("wrong dtype should fail");
        assert!(matches!(
            err,
            DenseTensorError::UnsupportedDType(DType::F64)
        ));
    }

    #[test]
    fn dense_bool_tensor_rejects_insufficient_storage() {
        let meta = TensorMeta::from_shape(vec![5], DType::Bool, Device::Cpu);
        let err = DenseBoolTensor::from_storage(meta, vec![0, 1])
            .expect_err("insufficient storage should fail");
        assert!(matches!(
            err,
            DenseTensorError::InsufficientStorage {
                needed: 5,
                actual: 2
            }
        ));
    }

    #[test]
    fn dense_bool_tensor_rejects_storage_span_overflow() {
        let meta = TensorMeta::from_shape(vec![1], DType::Bool, Device::Cpu)
            .with_storage_offset(usize::MAX);
        let err =
            DenseBoolTensor::from_storage(meta, vec![1]).expect_err("overflowing span must fail");
        assert!(matches!(
            err,
            DenseTensorError::StorageSpanOverflow {
                storage_offset,
                numel: 1
            } if storage_offset == usize::MAX
        ));
    }

    #[test]
    fn dense_i64_tensor_contiguous_values_rejects_storage_span_overflow() {
        let tensor = DenseI64Tensor {
            id: 1,
            storage_id: 1,
            meta: TensorMeta::from_shape(vec![1], DType::I64, Device::Cpu)
                .with_storage_offset(usize::MAX),
            storage: vec![1],
            version: 0,
        };

        let err = tensor
            .contiguous_values()
            .expect_err("overflowing span must fail");
        assert!(matches!(
            err,
            DenseTensorError::StorageSpanOverflow {
                storage_offset,
                numel: 1
            } if storage_offset == usize::MAX
        ));
    }

    #[test]
    fn dense_i32_tensor_contiguous_values_rejects_storage_span_overflow() {
        let tensor = DenseI32Tensor {
            id: 1,
            storage_id: 1,
            meta: TensorMeta::from_shape(vec![1], DType::I32, Device::Cpu)
                .with_storage_offset(usize::MAX),
            storage: vec![1],
            version: 0,
        };

        let err = tensor
            .contiguous_values()
            .expect_err("overflowing span must fail");
        assert!(matches!(
            err,
            DenseTensorError::StorageSpanOverflow {
                storage_offset,
                numel: 1
            } if storage_offset == usize::MAX
        ));
    }

    #[test]
    fn dense_bool_tensor_contiguous_values_rejects_storage_span_overflow() {
        let tensor = DenseBoolTensor {
            id: 1,
            storage_id: 1,
            meta: TensorMeta::from_shape(vec![1], DType::Bool, Device::Cpu)
                .with_storage_offset(usize::MAX),
            storage: vec![1],
            version: 0,
        };

        let err = tensor
            .contiguous_values()
            .expect_err("overflowing span must fail");
        assert!(matches!(
            err,
            DenseTensorError::StorageSpanOverflow {
                storage_offset,
                numel: 1
            } if storage_offset == usize::MAX
        ));
    }

    #[test]
    fn dense_bool_tensor_all_true() {
        let t = DenseBoolTensor::from_bools(&[true, true, true], vec![3], Device::Cpu)
            .expect("all-true tensor");
        assert!(t.contiguous_bools().unwrap().iter().all(|&b| b));
    }

    #[test]
    fn dense_bool_tensor_all_false() {
        let t = DenseBoolTensor::from_bools(&[false, false, false], vec![3], Device::Cpu)
            .expect("all-false tensor");
        assert!(t.contiguous_bools().unwrap().iter().all(|&b| !b));
    }

    #[test]
    fn dense_bool_tensor_empty() {
        let t = DenseBoolTensor::from_bools(&[], vec![0], Device::Cpu).expect("empty bool tensor");
        assert_eq!(t.meta().numel(), 0);
        assert_eq!(t.contiguous_values().unwrap(), &[] as &[u8]);
    }

    #[test]
    fn dense_bool_tensor_scalar() {
        let t =
            DenseBoolTensor::from_bools(&[true], vec![], Device::Cpu).expect("scalar bool tensor");
        assert_eq!(t.meta().numel(), 1);
        assert_eq!(t.contiguous_bools().unwrap(), vec![true]);
    }

    #[test]
    fn dense_bool_tensor_storage_accessor() {
        let t = DenseBoolTensor::from_bools(&[false, true], vec![2], Device::Cpu)
            .expect("create bool tensor");
        assert_eq!(t.storage(), &[0u8, 1]);
    }

    #[test]
    fn dense_bool_tensor_has_unique_ids() {
        let t1 = DenseBoolTensor::from_bools(&[true], vec![1], Device::Cpu).expect("t1");
        let t2 = DenseBoolTensor::from_bools(&[false], vec![1], Device::Cpu).expect("t2");
        assert_ne!(t1.id(), t2.id());
        assert_ne!(t1.storage_id(), t2.storage_id());
    }

    #[test]
    fn dense_bool_tensor_version_starts_at_zero() {
        let t =
            DenseBoolTensor::from_bools(&[true, false], vec![2], Device::Cpu).expect("bool tensor");
        assert_eq!(t.version(), 0);
    }

    // ── bd-2do9.3: TensorStorage and F32 DenseTensor tests ──────────────

    #[test]
    fn tensor_storage_f32_basic_ops() {
        let s = TensorStorage::F32(Arc::new(vec![1.0f32, 2.0, 3.0]));
        assert_eq!(s.len(), 3);
        assert!(!s.is_empty());
        assert_eq!(s.dtype(), DType::F32);
        assert!(s.as_f32().is_some());
        assert!(s.as_f64().is_none());
        assert_eq!(s.as_f32().unwrap(), &[1.0f32, 2.0, 3.0]);
    }

    #[test]
    fn tensor_storage_f64_basic_ops() {
        let s = TensorStorage::F64(Arc::new(vec![1.0, 2.0]));
        assert_eq!(s.len(), 2);
        assert_eq!(s.dtype(), DType::F64);
        assert!(s.as_f64().is_some());
        assert!(s.as_f32().is_none());
    }

    #[test]
    fn tensor_storage_f64_inline4_basic_ops() {
        let s = TensorStorage::F64Inline4([1.0, 2.0, 3.0, 4.0]);
        assert_eq!(s.len(), 4);
        assert_eq!(s.dtype(), DType::F64);
        assert_eq!(s.as_f64().unwrap(), &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(s.to_f64_vec(), vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn tensor_storage_empty() {
        let s = TensorStorage::F32(Arc::new(Vec::new()));
        assert!(s.is_empty());
        assert_eq!(s.len(), 0);
    }

    #[test]
    fn tensor_storage_to_f64_vec_from_f32() {
        let s = TensorStorage::F32(Arc::new(vec![1.5f32, 2.5]));
        let v = s.to_f64_vec();
        assert_eq!(v, vec![1.5f64, 2.5]);
    }

    #[test]
    fn tensor_storage_to_f32_vec_from_f64() {
        let s = TensorStorage::F64(Arc::new(vec![1.5, 2.5]));
        let v = s.to_f32_vec();
        assert_eq!(v, vec![1.5f32, 2.5]);
    }

    #[test]
    fn dense_tensor_f32_creation() {
        let dt =
            DenseTensor::from_contiguous_values_f32(vec![1.0f32, 2.0, 3.0], vec![3], Device::Cpu)
                .expect("create f32 dense tensor");
        assert_eq!(dt.meta().dtype(), DType::F32);
        assert_eq!(dt.contiguous_values_f32().unwrap(), &[1.0f32, 2.0, 3.0]);
        assert!(dt.contiguous_values().is_err()); // f64 access on f32 tensor fails
    }

    #[test]
    fn dense_tensor_f32_contiguous_values_as_f64() {
        let dt =
            DenseTensor::from_contiguous_values_f32(vec![1.5f32, 2.5, 3.5], vec![3], Device::Cpu)
                .expect("create f32 dense tensor");
        let f64_vals = dt.contiguous_values_as_f64().unwrap();
        assert_eq!(f64_vals, vec![1.5f64, 2.5, 3.5]);
    }

    #[test]
    fn dense_tensor_f64_contiguous_values_as_f64() {
        let dt = DenseTensor::from_contiguous_values(vec![1.0, 2.0], vec![2], Device::Cpu)
            .expect("create f64 dense tensor");
        let f64_vals = dt.contiguous_values_as_f64().unwrap();
        assert_eq!(f64_vals, vec![1.0, 2.0]);
    }

    #[test]
    fn dense_tensor_f64_inline4_storage_access_and_update() {
        let meta = TensorMeta::from_shape(vec![4], DType::F64, Device::Cpu);
        let tensor = DenseTensor::from_storage_f64_inline4(meta, [1.0, 2.0, 3.0, 4.0])
            .expect("create inline f64 tensor");
        assert_eq!(tensor.storage().unwrap(), &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(
            tensor.typed_storage().as_f64().unwrap(),
            &[1.0, 2.0, 3.0, 4.0]
        );

        let mut updated = tensor.clone();
        updated
            .update_contiguous_values(&[5.0, 6.0, 7.0, 8.0])
            .expect("inline update should work");
        assert_eq!(tensor.contiguous_values().unwrap(), &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(updated.contiguous_values().unwrap(), &[5.0, 6.0, 7.0, 8.0]);
    }

    #[test]
    fn dense_tensor_to_dtype_f64_to_f32() {
        let dt = DenseTensor::from_contiguous_values(vec![1.5, 2.5], vec![2], Device::Cpu)
            .expect("create f64 tensor");
        let f32_dt = dt.to_dtype(DType::F32).expect("cast to f32");
        assert_eq!(f32_dt.meta().dtype(), DType::F32);
        assert_eq!(f32_dt.contiguous_values_f32().unwrap(), &[1.5f32, 2.5]);
    }

    #[test]
    fn dense_tensor_to_dtype_f32_to_f64() {
        let dt = DenseTensor::from_contiguous_values_f32(vec![1.5f32, 2.5], vec![2], Device::Cpu)
            .expect("create f32 tensor");
        let f64_dt = dt.to_dtype(DType::F64).expect("cast to f64");
        assert_eq!(f64_dt.meta().dtype(), DType::F64);
        assert_eq!(f64_dt.contiguous_values().unwrap(), &[1.5, 2.5]);
    }

    #[test]
    fn dense_tensor_to_dtype_compacts_offset_quantized_view() {
        let meta = TensorMeta::quantized_from_shape_and_strides(
            vec![2],
            vec![1],
            1,
            DType::QInt8,
            Device::Cpu,
            0.5,
            -2,
        )
        .expect("offset quantized meta");
        let tensor =
            DenseTensor::from_storage_qint8(meta, vec![99, 0, 2]).expect("offset quantized tensor");

        let cast = tensor.to_dtype(DType::F64).expect("cast offset qint8");

        assert_eq!(cast.meta().dtype(), DType::F64);
        assert_eq!(cast.meta().storage_offset(), 0);
        assert_eq!(cast.typed_storage().as_f64().unwrap(), &[1.0, 2.0]);
        assert_eq!(cast.contiguous_values().unwrap(), &[1.0, 2.0]);
    }

    #[test]
    fn dense_tensor_to_dtype_compacts_offset_quint8_view() {
        let meta = TensorMeta::quantized_from_shape_and_strides(
            vec![2],
            vec![1],
            2,
            DType::QUInt8,
            Device::Cpu,
            0.25,
            10,
        )
        .expect("offset quantized meta");
        let tensor = DenseTensor::from_storage_quint8(meta, vec![1, 3, 10, 14])
            .expect("offset quantized tensor");

        let cast = tensor.to_dtype(DType::F32).expect("cast offset quint8");

        assert_eq!(cast.meta().dtype(), DType::F32);
        assert_eq!(cast.meta().storage_offset(), 0);
        assert_eq!(cast.typed_storage().as_f32().unwrap(), &[0.0, 1.0]);
        assert_eq!(cast.contiguous_values_f32().unwrap(), &[0.0, 1.0]);
    }

    #[test]
    fn dense_tensor_to_dtype_compacts_offset_float_view() {
        let meta = TensorMeta::from_shape(vec![2], DType::F32, Device::Cpu).with_storage_offset(2);
        let tensor = DenseTensor::from_storage_f32(meta, vec![99.0, 98.0, 1.5, 2.5])
            .expect("offset f32 tensor");

        let cast = tensor.to_dtype(DType::F64).expect("cast offset f32");

        assert_eq!(cast.meta().dtype(), DType::F64);
        assert_eq!(cast.meta().storage_offset(), 0);
        assert_eq!(cast.typed_storage().as_f64().unwrap(), &[1.5, 2.5]);
        assert_eq!(cast.contiguous_values().unwrap(), &[1.5, 2.5]);
    }

    #[test]
    fn dense_tensor_to_dtype_compacts_offset_complex_view() {
        let meta = TensorMeta::from_shape(vec![2], DType::F64, Device::Cpu).with_storage_offset(1);
        let storage = TensorStorage::F64(Arc::new(vec![9.0, 1.5, 2.5, 8.0]));
        let tensor = DenseTensor::from_typed_storage(meta, storage).expect("offset f64 tensor");

        let cast = tensor.to_dtype(DType::Complex128).expect("cast offset f64");

        assert_eq!(cast.meta().dtype(), DType::Complex128);
        assert_eq!(cast.meta().storage_offset(), 0);
        match cast.typed_storage() {
            TensorStorage::Complex128(values) => {
                let values: Vec<(f64, f64)> =
                    values.iter().map(|value| (value.re, value.im)).collect();
                assert_eq!(values, vec![(1.5, 0.0), (2.5, 0.0)]);
            }
            other => panic!("expected Complex128 storage, got {other:?}"),
        }
    }

    #[test]
    fn dense_tensor_to_dtype_preserves_complex64_imaginary_parts() {
        let meta =
            TensorMeta::from_shape(vec![2], DType::Complex64, Device::Cpu).with_storage_offset(1);
        let storage = TensorStorage::Complex64(Arc::new(vec![
            Complex64::new(9.0, 9.0),
            Complex64::new(1.25, -2.5),
            Complex64::new(-3.5, 4.75),
        ]));
        let tensor = DenseTensor::from_typed_storage(meta, storage).expect("offset c64 tensor");

        let cast = tensor
            .to_dtype(DType::Complex128)
            .expect("cast c64 to c128");

        assert_eq!(cast.meta().dtype(), DType::Complex128);
        assert_eq!(cast.meta().storage_offset(), 0);
        match cast.typed_storage() {
            TensorStorage::Complex128(values) => {
                let values: Vec<(f64, f64)> =
                    values.iter().map(|value| (value.re, value.im)).collect();
                assert_eq!(values, vec![(1.25, -2.5), (-3.5, 4.75)]);
            }
            other => panic!("expected Complex128 storage, got {other:?}"),
        }
    }

    #[test]
    fn dense_tensor_to_dtype_preserves_complex128_imaginary_parts() {
        let meta =
            TensorMeta::from_shape(vec![2], DType::Complex128, Device::Cpu).with_storage_offset(1);
        let storage = TensorStorage::Complex128(Arc::new(vec![
            Complex128::new(9.0, 9.0),
            Complex128::new(1.25, -2.5),
            Complex128::new(-3.5, 4.75),
        ]));
        let tensor = DenseTensor::from_typed_storage(meta, storage).expect("offset c128 tensor");

        let cast = tensor.to_dtype(DType::Complex64).expect("cast c128 to c64");

        assert_eq!(cast.meta().dtype(), DType::Complex64);
        assert_eq!(cast.meta().storage_offset(), 0);
        match cast.typed_storage() {
            TensorStorage::Complex64(values) => {
                let values: Vec<(f32, f32)> =
                    values.iter().map(|value| (value.re, value.im)).collect();
                assert_eq!(values, vec![(1.25, -2.5), (-3.5, 4.75)]);
            }
            other => panic!("expected Complex64 storage, got {other:?}"),
        }
    }

    #[test]
    fn dense_tensor_casts_strided_complex_and_quantized_views_in_logical_order() {
        let device = Device::Cpu;
        let meta = TensorMeta::from_shape_and_strides(
            vec![2, 2],
            vec![1, 3],
            1,
            DType::Complex128,
            device,
        )
        .unwrap();
        let values = (0..6)
            .map(|i| Complex128::new(f64::from(i), -f64::from(i)))
            .collect();
        let view = DenseTensor::from_storage_complex128(meta, values).unwrap();
        let complex = view.to_dtype(DType::Complex64).unwrap();
        assert_eq!(complex.meta().shape(), &[2, 2]);
        assert_eq!(complex.meta().storage_offset(), 0);
        assert_eq!(
            complex.contiguous_values_complex64().unwrap(),
            &[1.0, 4.0, 2.0, 5.0].map(|x| Complex64::new(x, -x))
        );
        let real = view.to_dtype(DType::F16).unwrap();
        assert_eq!(
            real.contiguous_values_as_f64().unwrap(),
            [1.0, 4.0, 2.0, 5.0]
        );

        let meta = TensorMeta::quantized_per_channel_from_shape_and_strides(
            vec![2, 2],
            vec![1, 3],
            1,
            DType::QInt8,
            device,
            vec![0.5, 2.0],
            vec![1, 2],
            1,
        )
        .unwrap();
        let quantized = DenseTensor::from_storage_qint8(meta, vec![99, 3, 5, 99, 6, 8]).unwrap();
        let cast = quantized.to_dtype(DType::F32).unwrap();
        assert_eq!(
            cast.contiguous_values_f32().unwrap(),
            &[1.0, 8.0, 2.0, 12.0]
        );
    }

    #[test]
    fn dense_tensor_to_dtype_same_is_clone() {
        let dt = DenseTensor::from_contiguous_values(vec![1.0, 2.0], vec![2], Device::Cpu)
            .expect("create tensor");
        let same = dt.to_dtype(DType::F64).expect("same dtype");
        assert_eq!(same.contiguous_values().unwrap(), &[1.0, 2.0]);
    }

    #[test]
    fn dense_tensor_to_dtype_discrete_and_rejects_quantized() {
        let dt = DenseTensor::from_contiguous_values(
            vec![0.0, -0.0, 1.9, -2.7, f64::NAN],
            vec![5],
            Device::Cpu,
        )
        .expect("create tensor");
        let as_i32 = dt.to_dtype(DType::I32).expect("cast to i32");
        assert_eq!(
            as_i32.contiguous_values_i32().unwrap(),
            &[0, 0, 1, -2, i32::MIN]
        );
        let as_i64 = dt.to_dtype(DType::I64).expect("cast to i64");
        assert_eq!(
            as_i64.contiguous_values_i64().unwrap(),
            &[0, 0, 1, -2, i64::MIN]
        );
        let as_bool = dt.to_dtype(DType::Bool).expect("cast to bool");
        assert_eq!(
            as_bool.contiguous_values_bool().unwrap(),
            &[false, false, true, true, true]
        );
        // Quantized targets remain rejected by bare to_dtype (require scale/zero_point).
        assert!(matches!(
            dt.to_dtype(DType::QInt8),
            Err(DenseTensorError::UnsupportedDType(DType::QInt8))
        ));
        assert!(matches!(
            dt.to_dtype(DType::QUInt8),
            Err(DenseTensorError::UnsupportedDType(DType::QUInt8))
        ));
    }

    #[test]
    fn dtype_promote_f32_f32() {
        assert_eq!(DType::F32.promote(DType::F32), Some(DType::F32));
    }

    #[test]
    fn dtype_promote_f64_f64() {
        assert_eq!(DType::F64.promote(DType::F64), Some(DType::F64));
    }

    #[test]
    fn dtype_promote_mixed() {
        assert_eq!(DType::F32.promote(DType::F64), Some(DType::F64));
        assert_eq!(DType::F64.promote(DType::F32), Some(DType::F64));
    }

    #[test]
    fn dtype_promote_non_float_returns_none() {
        assert_eq!(DType::F32.promote(DType::I64), None);
        assert_eq!(DType::I64.promote(DType::F64), None);
    }

    #[test]
    fn tensor_meta_with_dtype() {
        let meta = TensorMeta::from_shape(vec![2, 3], DType::F64, Device::Cpu);
        let meta_f32 = meta.clone().with_dtype(DType::F32);
        assert_eq!(meta_f32.dtype(), DType::F32);
        assert_eq!(meta_f32.shape(), meta.shape());
        assert_eq!(meta_f32.strides(), meta.strides());
    }

    #[test]
    fn dense_tensor_typed_storage_accessor() {
        let dt = DenseTensor::from_contiguous_values_f32(vec![1.0f32, 2.0], vec![2], Device::Cpu)
            .expect("create f32 tensor");
        assert_eq!(dt.typed_storage().dtype(), DType::F32);
        assert_eq!(dt.typed_storage().as_f32().unwrap(), &[1.0f32, 2.0]);
    }

    #[test]
    fn dense_tensor_f32_update_contiguous_values() {
        let mut dt =
            DenseTensor::from_contiguous_values_f32(vec![1.0f32, 2.0, 3.0], vec![3], Device::Cpu)
                .expect("create f32 tensor");
        dt.update_contiguous_values_f32(&[4.0f32, 5.0, 6.0])
            .expect("update should succeed");
        assert_eq!(dt.version(), 1);
        assert_eq!(dt.contiguous_values_f32().unwrap(), &[4.0f32, 5.0, 6.0]);
    }

    #[test]
    fn dense_tensor_from_typed_storage_f32() {
        let meta = TensorMeta::from_shape(vec![2], DType::F32, Device::Cpu);
        let storage = TensorStorage::F32(Arc::new(vec![1.0f32, 2.0]));
        let dt = DenseTensor::from_typed_storage(meta, storage).expect("create from typed storage");
        assert_eq!(dt.meta().dtype(), DType::F32);
    }

    #[test]
    fn dense_tensor_from_typed_storage_rejects_non_float() {
        let meta = TensorMeta::from_shape(vec![2], DType::I64, Device::Cpu);
        let storage = TensorStorage::F64(Arc::new(vec![1.0, 2.0]));
        let err = DenseTensor::from_typed_storage(meta, storage)
            .expect_err("non-float dtype should be rejected");
        assert!(matches!(
            err,
            DenseTensorError::UnsupportedDType(DType::I64)
        ));
    }

    // ── promote_types tests ───────────────────────────────────────────

    #[test]
    fn promote_types_same_dtype_is_identity() {
        for dtype in [
            DType::Bool,
            DType::I32,
            DType::I64,
            DType::F16,
            DType::BF16,
            DType::F32,
            DType::F64,
        ] {
            assert_eq!(dtype.promote_types(dtype), dtype);
        }
    }

    #[test]
    fn promote_types_is_symmetric() {
        let dtypes = [
            DType::Bool,
            DType::I32,
            DType::I64,
            DType::F16,
            DType::BF16,
            DType::F32,
            DType::F64,
        ];
        for &a in &dtypes {
            for &b in &dtypes {
                assert_eq!(
                    a.promote_types(b),
                    b.promote_types(a),
                    "promote_types({a:?}, {b:?}) != promote_types({b:?}, {a:?})"
                );
            }
        }
    }

    #[test]
    fn promote_types_bool_with_integers() {
        assert_eq!(DType::Bool.promote_types(DType::I32), DType::I32);
        assert_eq!(DType::Bool.promote_types(DType::I64), DType::I64);
    }

    #[test]
    fn promote_types_bool_with_floats() {
        assert_eq!(DType::Bool.promote_types(DType::F32), DType::F32);
        assert_eq!(DType::Bool.promote_types(DType::F64), DType::F64);
    }

    #[test]
    fn promote_types_int_with_int() {
        assert_eq!(DType::I32.promote_types(DType::I64), DType::I64);
    }

    #[test]
    fn promote_types_int_with_float() {
        // Int + Float → Float (matching PyTorch: int64 + float32 → float32)
        assert_eq!(DType::I32.promote_types(DType::F32), DType::F32);
        assert_eq!(DType::I32.promote_types(DType::F64), DType::F64);
        assert_eq!(DType::I64.promote_types(DType::F32), DType::F32);
        assert_eq!(DType::I64.promote_types(DType::F64), DType::F64);
    }

    #[test]
    fn promote_types_float_with_float() {
        assert_eq!(DType::F32.promote_types(DType::F64), DType::F64);
    }

    #[test]
    fn promote_types_full_table() {
        // Exhaustive: every pair produces expected result
        let expected: &[(DType, DType, DType)] = &[
            (DType::Bool, DType::Bool, DType::Bool),
            (DType::Bool, DType::I32, DType::I32),
            (DType::Bool, DType::I64, DType::I64),
            (DType::Bool, DType::F16, DType::F16),
            (DType::Bool, DType::BF16, DType::BF16),
            (DType::Bool, DType::F32, DType::F32),
            (DType::Bool, DType::F64, DType::F64),
            (DType::I32, DType::I32, DType::I32),
            (DType::I32, DType::I64, DType::I64),
            (DType::I32, DType::F16, DType::F16),
            (DType::I32, DType::BF16, DType::BF16),
            (DType::I32, DType::F32, DType::F32),
            (DType::I32, DType::F64, DType::F64),
            (DType::I64, DType::I64, DType::I64),
            (DType::I64, DType::F16, DType::F16),
            (DType::I64, DType::BF16, DType::BF16),
            (DType::I64, DType::F32, DType::F32),
            (DType::I64, DType::F64, DType::F64),
            (DType::F16, DType::F16, DType::F16),
            (DType::F16, DType::BF16, DType::F32), // mixed half → F32
            (DType::F16, DType::F32, DType::F32),
            (DType::F16, DType::F64, DType::F64),
            (DType::BF16, DType::BF16, DType::BF16),
            (DType::BF16, DType::F32, DType::F32),
            (DType::BF16, DType::F64, DType::F64),
            (DType::F32, DType::F32, DType::F32),
            (DType::F32, DType::F64, DType::F64),
            (DType::F64, DType::F64, DType::F64),
        ];
        for &(a, b, result) in expected {
            assert_eq!(
                a.promote_types(b),
                result,
                "promote_types({a:?}, {b:?}) should be {result:?}"
            );
            assert_eq!(
                b.promote_types(a),
                result,
                "promote_types({b:?}, {a:?}) should be {result:?} (symmetry)"
            );
        }
    }

    // ── F16 / BF16 tests ─────────────────────────────────────────────

    #[test]
    fn dtype_f16_properties() {
        assert_eq!(DType::F16.element_size(), 2);
        assert!(DType::F16.is_floating_point());
        assert!(DType::F16.is_half());
        assert!(!DType::F16.is_integer());
        assert!(!DType::F16.is_bool());
    }

    #[test]
    fn dtype_bf16_properties() {
        assert_eq!(DType::BF16.element_size(), 2);
        assert!(DType::BF16.is_floating_point());
        assert!(DType::BF16.is_half());
        assert!(!DType::BF16.is_integer());
        assert!(!DType::BF16.is_bool());
    }

    #[test]
    fn f16_roundtrip_preserves_value() {
        let original: Vec<f32> = vec![1.0, 0.5, -3.25, 0.0, 100.0];
        let f16_vals: Vec<Float16> = original.iter().map(|&x| Float16::from_f32(x)).collect();
        let roundtrip: Vec<f32> = f16_vals.iter().map(|&x| x.to_f32()).collect();
        for (orig, rt) in original.iter().zip(roundtrip.iter()) {
            assert!(
                (orig - rt).abs() < 0.01,
                "f16 roundtrip failed: {orig} -> {rt}"
            );
        }
    }

    #[test]
    fn bf16_roundtrip_preserves_value() {
        let original: Vec<f32> = vec![1.0, 0.5, -3.25, 0.0, 100.0];
        let bf16_vals: Vec<BFloat16> = original.iter().map(|&x| BFloat16::from_f32(x)).collect();
        let roundtrip: Vec<f32> = bf16_vals.iter().map(|&x| x.to_f32()).collect();
        for (orig, rt) in original.iter().zip(roundtrip.iter()) {
            assert!(
                (orig - rt).abs() < 1.0,
                "bf16 roundtrip failed: {orig} -> {rt}"
            );
        }
    }

    #[test]
    fn f16_overflow_above_65504() {
        let big = Float16::from_f32(70000.0);
        assert!(
            big.to_f32().is_infinite(),
            "f16 should overflow to inf for values > 65504"
        );
    }

    #[test]
    fn f16_inf_neg_inf() {
        let pos_inf = Float16::from_f32(f32::INFINITY);
        let neg_inf = Float16::from_f32(f32::NEG_INFINITY);
        assert!(pos_inf.to_f32().is_infinite() && pos_inf.to_f32() > 0.0);
        assert!(neg_inf.to_f32().is_infinite() && neg_inf.to_f32() < 0.0);
    }

    #[test]
    fn f16_zero_and_neg_zero() {
        let zero = Float16::from_f32(0.0);
        let neg_zero = Float16::from_f32(-0.0);
        assert_eq!(zero.to_f32(), 0.0);
        assert_eq!(neg_zero.to_f32(), -0.0);
        // Both should compare equal as floats
        assert_eq!(zero.to_f32(), neg_zero.to_f32());
    }

    #[test]
    fn bf16_same_exponent_range_as_f32() {
        // BF16 has same 8-bit exponent as f32, so same max magnitude
        let big = BFloat16::from_f32(1e38);
        assert!(
            big.to_f32().is_finite(),
            "bf16 should handle 1e38 (within f32 range)"
        );
    }

    #[test]
    fn tensor_storage_f16_basic() {
        let vals: Vec<Float16> = vec![1.0f32, 2.0, 3.0]
            .into_iter()
            .map(Float16::from_f32)
            .collect();
        let s = TensorStorage::F16(Arc::new(vals));
        assert_eq!(s.len(), 3);
        assert_eq!(s.dtype(), DType::F16);
        assert!(!s.is_empty());
        // Conversion to f32
        let f32_vals = s.to_f32_vec();
        assert!((f32_vals[0] - 1.0).abs() < 0.01);
        assert!((f32_vals[1] - 2.0).abs() < 0.01);
        assert!((f32_vals[2] - 3.0).abs() < 0.01);
        // Conversion to f64
        let f64_vals = s.to_f64_vec();
        assert!((f64_vals[0] - 1.0).abs() < 0.01);
    }

    #[test]
    fn tensor_storage_bf16_basic() {
        let vals: Vec<BFloat16> = vec![1.0f32, 2.0, 3.0]
            .into_iter()
            .map(BFloat16::from_f32)
            .collect();
        let s = TensorStorage::BF16(Arc::new(vals));
        assert_eq!(s.len(), 3);
        assert_eq!(s.dtype(), DType::BF16);
        let f32_vals = s.to_f32_vec();
        assert!((f32_vals[0] - 1.0).abs() < 0.01);
        assert!((f32_vals[1] - 2.0).abs() < 0.01);
    }

    #[test]
    fn dense_tensor_f16_create_and_read() {
        let vals: Vec<Float16> = vec![1.0f32, 2.0, 3.0, 4.0]
            .into_iter()
            .map(Float16::from_f32)
            .collect();
        let dt = DenseTensor::from_contiguous_values_f16(vals, vec![2, 2], Device::Cpu).unwrap();
        assert_eq!(dt.meta().dtype(), DType::F16);
        assert_eq!(dt.meta().shape(), &[2, 2]);
        // contiguous_values_as_f64 should work
        let f64_vals = dt.contiguous_values_as_f64().unwrap();
        assert!((f64_vals[0] - 1.0).abs() < 0.01);
        assert!((f64_vals[3] - 4.0).abs() < 0.01);
    }

    #[test]
    fn dense_tensor_bf16_create_and_read() {
        let vals: Vec<BFloat16> = vec![1.0f32, 2.0, 3.0]
            .into_iter()
            .map(BFloat16::from_f32)
            .collect();
        let dt = DenseTensor::from_contiguous_values_bf16(vals, vec![3], Device::Cpu).unwrap();
        assert_eq!(dt.meta().dtype(), DType::BF16);
        let f64_vals = dt.contiguous_values_as_f64().unwrap();
        assert!((f64_vals[0] - 1.0).abs() < 0.01);
    }

    #[test]
    fn to_dtype_f32_to_f16() {
        let dt =
            DenseTensor::from_contiguous_values_f32(vec![1.0f32, 2.5, -3.0], vec![3], Device::Cpu)
                .unwrap();
        let f16_dt = dt.to_dtype(DType::F16).unwrap();
        assert_eq!(f16_dt.meta().dtype(), DType::F16);
        let vals = f16_dt.contiguous_values_as_f64().unwrap();
        assert!((vals[0] - 1.0).abs() < 0.01);
        assert!((vals[1] - 2.5).abs() < 0.01);
        assert!((vals[2] + 3.0).abs() < 0.01);
    }

    #[test]
    fn to_dtype_f16_to_f32() {
        let vals: Vec<Float16> = vec![1.0f32, 2.5, -3.0]
            .into_iter()
            .map(Float16::from_f32)
            .collect();
        let dt = DenseTensor::from_contiguous_values_f16(vals, vec![3], Device::Cpu).unwrap();
        let f32_dt = dt.to_dtype(DType::F32).unwrap();
        assert_eq!(f32_dt.meta().dtype(), DType::F32);
        let vals = f32_dt.contiguous_values_f32().unwrap();
        assert!((vals[0] - 1.0).abs() < 0.01);
        assert!((vals[1] - 2.5).abs() < 0.01);
    }

    #[test]
    fn to_dtype_f16_to_f64() {
        let vals: Vec<Float16> = vec![1.0f32, 2.0]
            .into_iter()
            .map(Float16::from_f32)
            .collect();
        let dt = DenseTensor::from_contiguous_values_f16(vals, vec![2], Device::Cpu).unwrap();
        let f64_dt = dt.to_dtype(DType::F64).unwrap();
        assert_eq!(f64_dt.meta().dtype(), DType::F64);
        let vals = f64_dt.contiguous_values().unwrap();
        assert!((vals[0] - 1.0).abs() < 0.01);
    }

    #[test]
    fn to_dtype_bf16_roundtrip() {
        let dt =
            DenseTensor::from_contiguous_values_f32(vec![1.0f32, 0.5, -2.0], vec![3], Device::Cpu)
                .unwrap();
        let bf16_dt = dt.to_dtype(DType::BF16).unwrap();
        assert_eq!(bf16_dt.meta().dtype(), DType::BF16);
        let back_to_f32 = bf16_dt.to_dtype(DType::F32).unwrap();
        let vals = back_to_f32.contiguous_values_f32().unwrap();
        assert!((vals[0] - 1.0).abs() < 0.1);
        assert!((vals[1] - 0.5).abs() < 0.1);
        assert!((vals[2] + 2.0).abs() < 0.1);
    }

    #[test]
    fn promote_f16_with_f32() {
        assert_eq!(DType::F16.promote(DType::F32), Some(DType::F32));
        assert_eq!(DType::F32.promote(DType::F16), Some(DType::F32));
    }

    #[test]
    fn promote_f16_with_f64() {
        assert_eq!(DType::F16.promote(DType::F64), Some(DType::F64));
        assert_eq!(DType::F64.promote(DType::F16), Some(DType::F64));
    }

    #[test]
    fn promote_f16_with_bf16() {
        assert_eq!(DType::F16.promote(DType::BF16), Some(DType::F32));
        assert_eq!(DType::BF16.promote(DType::F16), Some(DType::F32));
    }

    #[test]
    fn promote_bf16_with_f32() {
        assert_eq!(DType::BF16.promote(DType::F32), Some(DType::F32));
        assert_eq!(DType::F32.promote(DType::BF16), Some(DType::F32));
    }

    #[test]
    fn f16_dispatch_values_returns_error() {
        let vals: Vec<Float16> = vec![1.0f32, 2.0]
            .into_iter()
            .map(Float16::from_f32)
            .collect();
        let dt = DenseTensor::from_contiguous_values_f16(vals, vec![2], Device::Cpu).unwrap();
        assert!(dt.dispatch_values().is_err());
        assert!(dt.contiguous_values().is_err());
    }

    #[test]
    fn f16_subnormal_handling() {
        // Smallest positive f16 subnormal: ~5.96e-8
        let tiny = Float16::from_f32(5.96e-8);
        let rt = tiny.to_f32();
        assert!(
            (0.0..1e-5).contains(&rt),
            "f16 subnormal should be small positive or zero"
        );
    }

    // ── Complex dtype tests ─────────────────────────────────────────

    #[test]
    fn complex_dtype_element_sizes() {
        assert_eq!(DType::Complex64.element_size(), 8);
        assert_eq!(DType::Complex128.element_size(), 16);
    }

    #[test]
    fn complex_dtype_predicates() {
        assert!(DType::Complex64.is_complex());
        assert!(DType::Complex128.is_complex());
        assert!(!DType::F64.is_complex());
        assert!(!DType::Complex64.is_floating_point());
        assert!(!DType::Complex128.is_integer());
        assert!(!DType::Complex64.is_bool());
    }

    #[test]
    fn complex_promote_types_hierarchy() {
        // Complex128 is the widest type
        assert_eq!(
            DType::Complex128.promote_types(DType::Complex64),
            DType::Complex128
        );
        assert_eq!(
            DType::Complex128.promote_types(DType::F64),
            DType::Complex128
        );
        assert_eq!(
            DType::Complex128.promote_types(DType::F32),
            DType::Complex128
        );

        // Complex64 + F64 widens to Complex128 (f64 component)
        assert_eq!(
            DType::Complex64.promote_types(DType::F64),
            DType::Complex128
        );
        assert_eq!(
            DType::F64.promote_types(DType::Complex64),
            DType::Complex128
        );

        // Complex64 + F32 stays Complex64
        assert_eq!(DType::Complex64.promote_types(DType::F32), DType::Complex64);

        // Complex64 + integer → Complex64
        assert_eq!(DType::Complex64.promote_types(DType::I32), DType::Complex64);
        assert_eq!(
            DType::Complex64.promote_types(DType::Bool),
            DType::Complex64
        );
    }

    #[test]
    fn complex_promote_float_function() {
        // promote() handles complex types
        assert_eq!(
            DType::Complex128.promote(DType::Complex64),
            Some(DType::Complex128)
        );
        assert_eq!(
            DType::Complex64.promote(DType::F64),
            Some(DType::Complex128)
        );
        assert_eq!(DType::Complex64.promote(DType::F32), Some(DType::Complex64));
        assert_eq!(
            DType::Complex128.promote(DType::F64),
            Some(DType::Complex128)
        );
    }

    #[test]
    fn complex_storage_basic() {
        use super::Complex128;

        let vals = vec![Complex128::new(1.0, 2.0), Complex128::new(3.0, 4.0)];
        let storage = TensorStorage::Complex128(Arc::new(vals));
        assert_eq!(storage.len(), 2);
        assert_eq!(storage.dtype(), DType::Complex128);

        let slice = storage.as_complex128().unwrap();
        assert_eq!(slice[0].re, 1.0);
        assert_eq!(slice[0].im, 2.0);

        // to_f64_vec extracts real parts
        let f64s = storage.to_f64_vec();
        assert_eq!(f64s, vec![1.0, 3.0]);
    }

    #[test]
    fn complex64_storage_basic() {
        use super::Complex64;

        let vals = vec![Complex64::new(1.0, -1.0), Complex64::new(0.0, 5.0)];
        let storage = TensorStorage::Complex64(Arc::new(vals));
        assert_eq!(storage.len(), 2);
        assert_eq!(storage.dtype(), DType::Complex64);

        let slice = storage.as_complex64().unwrap();
        assert_eq!(slice[1].im, 5.0);
    }

    #[test]
    fn complex_dense_tensor_creation() {
        use super::Complex128;

        let vals = vec![
            Complex128::new(1.0, 0.0),
            Complex128::new(0.0, 1.0),
            Complex128::new(-1.0, 0.0),
        ];
        let meta = TensorMeta::from_shape(vec![3], DType::Complex128, Device::Cpu);
        let storage = TensorStorage::Complex128(Arc::new(vals));
        let dt = DenseTensor::from_typed_storage(meta, storage);
        assert!(dt.is_ok(), "complex tensor creation should succeed");

        let t = dt.unwrap();
        assert_eq!(t.meta().dtype(), DType::Complex128);
        assert_eq!(t.meta().shape(), &[3]);
    }

    #[test]
    fn complex_to_dtype_from_real() {
        // Create an f64 tensor, cast to Complex128
        let meta = TensorMeta::from_shape(vec![2], DType::F64, Device::Cpu);
        let storage = TensorStorage::F64(Arc::new(vec![3.0, 4.0]));
        let dt = DenseTensor::from_typed_storage(meta, storage).unwrap();

        let complex = dt.to_dtype(DType::Complex128).unwrap();
        assert_eq!(complex.meta().dtype(), DType::Complex128);

        let c_slice = complex.typed_storage().as_complex128().unwrap();
        assert_eq!(c_slice[0].re, 3.0);
        assert_eq!(c_slice[0].im, 0.0);
        assert_eq!(c_slice[1].re, 4.0);
        assert_eq!(c_slice[1].im, 0.0);
    }

    fn native_storage_lane_bits(storage: &TensorStorage) -> Vec<u128> {
        match storage {
            TensorStorage::F64(values) => values.iter().map(|v| u128::from(v.to_bits())).collect(),
            TensorStorage::F64Inline4(values) => {
                values.iter().map(|v| u128::from(v.to_bits())).collect()
            }
            TensorStorage::F32(values) => values.iter().map(|v| u128::from(v.to_bits())).collect(),
            TensorStorage::F16(values) => values.iter().map(|v| u128::from(v.to_bits())).collect(),
            TensorStorage::BF16(values) => values.iter().map(|v| u128::from(v.to_bits())).collect(),
            TensorStorage::QInt8(values) => values.iter().map(|&v| u128::from(v as u8)).collect(),
            TensorStorage::QUInt8(values) => values.iter().map(|&v| u128::from(v)).collect(),
            TensorStorage::I32(values) => values
                .iter()
                .map(|&v| u128::from(v.cast_unsigned()))
                .collect(),
            TensorStorage::I64(values) => values
                .iter()
                .map(|&v| u128::from(v.cast_unsigned()))
                .collect(),
            TensorStorage::Bool(values) => values.iter().map(|&v| u128::from(v)).collect(),
            TensorStorage::Complex64(values) => values
                .iter()
                .map(|v| u128::from(v.re.to_bits()) | (u128::from(v.im.to_bits()) << 32))
                .collect(),
            TensorStorage::Complex128(values) => values
                .iter()
                .map(|v| u128::from(v.re.to_bits()) | (u128::from(v.im.to_bits()) << 64))
                .collect(),
        }
    }

    #[test]
    fn to_contiguous_preserves_typed_view_bits_and_quantization() {
        let nan = f64::from_bits(0x7ff8_0000_0000_0042);
        for dtype in [
            DType::F64,
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::Complex64,
            DType::Complex128,
            DType::QInt8,
            DType::QUInt8,
            DType::I32,
            DType::I64,
            DType::Bool,
        ] {
            let storage = match dtype {
                DType::QInt8 => {
                    TensorStorage::QInt8(Arc::new(vec![99, -2, 7, 99, 10, 20, 99, 30, 40]))
                }
                DType::QUInt8 => {
                    TensorStorage::QUInt8(Arc::new(vec![99, 2, 7, 99, 10, 20, 99, 30, 40]))
                }
                DType::I32 => TensorStorage::I32(Arc::new(vec![
                    99,
                    i32::MIN,
                    -7,
                    99,
                    10,
                    20,
                    99,
                    30,
                    i32::MAX,
                ])),
                DType::I64 => TensorStorage::I64(Arc::new(vec![
                    99,
                    i64::MIN,
                    (1_i64 << 53) + 1,
                    99,
                    (1_i64 << 53) + 3,
                    -20,
                    99,
                    i64::MAX - 1,
                    i64::MAX,
                ])),
                DType::Bool => TensorStorage::Bool(Arc::new(vec![
                    true, false, true, true, true, false, false, false, true,
                ])),
                _ => DenseTensor::from_contiguous_values_complex128(
                    [99.0, -0.0, nan, 99.0, 1.0, 2.0, 99.0, 3.0, 4.0]
                        .into_iter()
                        .map(|value| Complex128::new(value, -value))
                        .collect(),
                    vec![9],
                    Device::Metal,
                )
                .unwrap()
                .to_dtype(dtype)
                .unwrap()
                .typed_storage()
                .clone(),
            };
            // Quantized metadata must be constructed with its parameters before validation.
            let meta = if dtype.is_quantized() {
                TensorMeta::quantized_per_channel_from_shape_and_strides(
                    vec![2, 3],
                    vec![1, 3],
                    1,
                    dtype,
                    Device::Metal,
                    vec![0.125, 0.25, 0.5],
                    vec![2, 3, 4],
                    1,
                )
                .unwrap()
            } else {
                TensorMeta::from_shape_and_strides(vec![2, 3], vec![1, 3], 1, dtype, Device::Metal)
                    .unwrap()
            };
            let original_bits = native_storage_lane_bits(&storage);
            let expected: Vec<_> = [1, 4, 7, 2, 5, 8]
                .into_iter()
                .map(|index| original_bits[index])
                .collect();
            let view = DenseTensor::from_typed_storage(meta, storage).unwrap();
            let output = view.to_contiguous().unwrap();
            assert_eq!(
                native_storage_lane_bits(output.typed_storage()),
                expected,
                "{dtype:?}"
            );
            assert_eq!(output.meta().shape(), &[2, 3]);
            assert_eq!(output.meta().strides(), &[3, 1]);
            assert_eq!(output.meta().storage_offset(), 0);
            assert_eq!(output.meta().dtype(), dtype);
            assert_eq!(output.meta().device(), Device::Metal);
            assert_eq!(output.meta().quantization(), view.meta().quantization());
            assert_eq!(
                native_storage_lane_bits(view.typed_storage()),
                original_bits
            );
        }
    }

    #[test]
    fn to_contiguous_handles_broadcast_empty_scalar_and_offset_views() {
        let broadcast = DenseTensor::from_storage_f32(
            TensorMeta::from_shape_and_strides(vec![3, 2], vec![0, 1], 1, DType::F32, Device::Cpu)
                .unwrap(),
            vec![99.0, 2.0, -3.0, 99.0],
        )
        .unwrap();
        let output = broadcast.to_contiguous().unwrap();
        assert_eq!(
            output.contiguous_values_f32().unwrap(),
            &[2.0, -3.0, 2.0, -3.0, 2.0, -3.0]
        );
        let offset = DenseTensor::from_storage_f32(
            TensorMeta::from_shape(vec![2], DType::F32, Device::Cpu).with_storage_offset(1),
            vec![99.0, 2.0, -3.0, 99.0],
        )
        .unwrap();
        let packed = offset.to_contiguous().unwrap();
        assert_eq!(packed.meta().storage_offset(), 0);
        assert_eq!(packed.typed_storage().len(), 2);
        assert_eq!(packed.contiguous_values_f32().unwrap(), &[2.0, -3.0]);

        let scalar = DenseTensor::from_contiguous_values(vec![2.5], vec![], Device::Cpu).unwrap();
        let mut copy = scalar.to_contiguous().unwrap();
        assert!(copy.shares_storage_with(&scalar));
        copy.update_contiguous_values(&[7.0]).unwrap();
        assert_eq!(scalar.contiguous_values().unwrap(), &[2.5]);
        assert_eq!(copy.contiguous_values().unwrap(), &[7.0]);

        let empty = DenseTensor::from_storage_f32(
            TensorMeta::from_shape_and_strides(
                vec![2, 0, 3],
                vec![1, 7, 2],
                0,
                DType::F32,
                Device::Cpu,
            )
            .unwrap(),
            vec![],
        )
        .unwrap();
        let empty = empty.to_contiguous().unwrap();
        assert_eq!(empty.meta().shape(), &[2, 0, 3]);
        assert_eq!(empty.meta().storage_offset(), 0);
        assert!(empty.meta().is_contiguous());
        assert!(empty.typed_storage().is_empty());
        let empty_meta = TensorMeta::from_shape_and_strides(
            vec![0, 3],
            vec![71, 19],
            0,
            DType::F32,
            Device::Cpu,
        )
        .unwrap();
        assert!(empty_meta.is_contiguous());
        assert!(
            TensorMeta::from_shape_and_strides(vec![0, 3], vec![1], 0, DType::F32, Device::Cpu,)
                .is_err()
        );
    }

    #[test]
    fn to_contiguous_rejects_byte_capacity_overflow_in_broadcast_views() {
        for dtype in [
            DType::F64,
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::Complex64,
            DType::Complex128,
            DType::QInt8,
            DType::QUInt8,
        ] {
            let storage = match dtype {
                DType::QInt8 => TensorStorage::QInt8(Arc::new(vec![1])),
                DType::QUInt8 => TensorStorage::QUInt8(Arc::new(vec![1])),
                _ => DenseTensor::from_contiguous_values(vec![1.0], vec![1], Device::Cpu)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
                    .typed_storage()
                    .clone(),
            };
            for count in [isize::MAX as usize / dtype.element_size() + 1, usize::MAX] {
                let meta = if dtype.is_quantized() {
                    TensorMeta::quantized_from_shape_and_strides(
                        vec![count],
                        vec![0],
                        0,
                        dtype,
                        Device::Cpu,
                        1.0,
                        0,
                    )
                    .unwrap()
                } else {
                    TensorMeta::from_shape_and_strides(vec![count], vec![0], 0, dtype, Device::Cpu)
                        .unwrap()
                };
                let broadcast = DenseTensor::from_typed_storage(meta, storage.clone()).unwrap();
                assert_eq!(broadcast.typed_storage().len(), 1);
                assert!(matches!(
                    broadcast.to_contiguous(),
                    Err(DenseTensorError::ShapeOverflow { shape }) if shape == vec![count]
                ));
            }
        }
        // An empty logical view allocates no elements even when a prefix of
        // its dimensions would overflow. Padding forces the gather path.
        let empty = DenseTensor::from_storage_f32(
            TensorMeta::from_shape_and_strides(
                vec![usize::MAX, usize::MAX, 0],
                vec![0, 0, 0],
                1,
                DType::F32,
                Device::Cpu,
            )
            .unwrap(),
            vec![99.0],
        )
        .unwrap();
        let packed = empty.to_contiguous().unwrap();
        assert_eq!(packed.meta().shape(), empty.meta().shape());
        assert!(packed.typed_storage().is_empty());
    }

    // ── Sparse Tensor Tests ────────────────────────────────────────────────

    #[test]
    fn sparse_coo_from_dense_preserves_typed_strided_values() {
        for dtype in [
            DType::F64,
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::Complex64,
            DType::Complex128,
        ] {
            let typed = |values: &[f64], shape: Vec<usize>| {
                DenseTensor::from_contiguous_values_complex128(
                    values
                        .iter()
                        .map(|&v| Complex128::new(v, 2.0 * v))
                        .collect(),
                    shape,
                    Device::Cpu,
                )
                .unwrap()
                .to_dtype(dtype)
                .unwrap()
            };
            // An offset transpose of a padded backing store. Neither padding
            // nor the physical storage order may appear in the COO tensor.
            let backing = typed(&[99.0, 1.0, 0.0, 99.0, 0.0, 2.0, 99.0, -3.0, 4.0], vec![9]);
            let meta =
                TensorMeta::from_shape_and_strides(vec![2, 3], vec![1, 3], 1, dtype, Device::Cpu)
                    .unwrap();
            let view =
                DenseTensor::from_typed_storage(meta, backing.typed_storage().clone()).unwrap();
            let sparse = SparseCOOTensor::from_dense(&view).unwrap();
            assert_eq!(sparse.dtype(), dtype);
            assert_eq!(sparse.dense_shape(), &[2, 3]);
            assert!(sparse.is_coalesced());
            assert_eq!(
                sparse.indices().contiguous_values().unwrap(),
                &[0, 0, 1, 1, 0, 2, 1, 2]
            );
            assert_eq!(
                sparse.values().typed_storage(),
                typed(&[1.0, -3.0, 2.0, 4.0], vec![4]).typed_storage(),
            );
            assert_eq!(
                sparse.to_dense().unwrap().typed_storage(),
                typed(&[1.0, 0.0, -3.0, 0.0, 2.0, 4.0], vec![2, 3]).typed_storage(),
            );
        }
    }

    #[test]
    fn sparse_coo_from_dense_retains_imaginary_and_nonfinite_values() {
        let nan = f64::from_bits(0x7ff8_0000_0000_0042);
        let tensor = DenseTensor::from_contiguous_values_complex128(
            vec![
                Complex128::new(0.0, 2.0),
                Complex128::new(-0.0, -0.0),
                Complex128::new(nan, 3.0),
                Complex128::new(4.0, f64::INFINITY),
                Complex128::new(0.0, 0.0),
            ],
            vec![5],
            Device::Cpu,
        )
        .unwrap();
        let sparse = SparseCOOTensor::from_dense(&tensor).unwrap();
        assert_eq!(sparse.indices().contiguous_values().unwrap(), &[0, 2, 3]);
        let values = sparse.values().contiguous_values_complex128().unwrap();
        assert_eq!(values[0], Complex128::new(0.0, 2.0));
        assert_eq!(values[1].re.to_bits(), nan.to_bits());
        assert_eq!(values[1].im, 3.0);
        assert_eq!(values[2], Complex128::new(4.0, f64::INFINITY));
    }

    #[test]
    fn sparse_coo_from_dense_handles_scalars_empty_and_broadcast_views() {
        for value in [0.0f32, 2.5] {
            let tensor =
                DenseTensor::from_contiguous_values_f32(vec![value], vec![], Device::Cpu).unwrap();
            let sparse = SparseCOOTensor::from_dense(&tensor).unwrap();
            let nnz = usize::from(value != 0.0);
            assert_eq!(sparse.indices().meta().shape(), &[0, nnz]);
            assert_eq!(sparse.values().meta().shape(), &[nnz]);
            assert_eq!(sparse.dense_shape(), &[]);
            assert!(sparse.is_coalesced());
            assert_eq!(
                sparse.to_dense().unwrap().contiguous_values_f32().unwrap(),
                &[value]
            );
        }
        let empty =
            DenseTensor::from_contiguous_values_f32(vec![], vec![2, 0, 3], Device::Cpu).unwrap();
        let sparse = SparseCOOTensor::from_dense(&empty).unwrap();
        assert_eq!(sparse.indices().meta().shape(), &[3, 0]);
        assert_eq!(sparse.dense_shape(), &[2, 0, 3]);
        assert_eq!(sparse.dtype(), DType::F32);

        let meta =
            TensorMeta::from_shape_and_strides(vec![2, 3], vec![0, 0], 1, DType::F32, Device::Cpu)
                .unwrap();
        let view = DenseTensor::from_storage_f32(meta, vec![99.0, 2.5]).unwrap();
        let sparse = SparseCOOTensor::from_dense(&view).unwrap();
        assert_eq!(sparse.nnz(), 6);
        assert!(sparse.is_coalesced());
        assert_eq!(
            sparse.to_dense().unwrap().contiguous_values_f32().unwrap(),
            &[2.5; 6]
        );
    }

    #[test]
    fn sparse_coo_creation() {
        // Create a 3x4 sparse matrix with 2 non-zero elements
        // indices: [[0, 2], [1, 3]] (row 0 col 1, row 2 col 3)
        // values: [1.0, 2.0]
        let indices =
            DenseI64Tensor::from_contiguous_values(vec![0, 2, 1, 3], vec![2, 2], Device::Cpu)
                .unwrap();

        let values =
            DenseTensor::from_contiguous_values(vec![1.0, 2.0], vec![2], Device::Cpu).unwrap();

        let sparse = SparseCOOTensor::new(indices, values, vec![3, 4], true).unwrap();

        assert_eq!(sparse.dense_shape(), &[3, 4]);
        assert_eq!(sparse.sparse_dim(), 2);
        assert_eq!(sparse.nnz(), 2);
        assert!(sparse.is_coalesced());
        assert_eq!(sparse.dtype(), DType::F64);
    }

    #[test]
    fn sparse_coo_to_dense_roundtrip() {
        // Create a 2x3 sparse matrix
        // [[1, 0, 2],
        //  [0, 3, 0]]
        let coords = vec![vec![0, 0], vec![0, 2], vec![1, 1]];
        let values = vec![1.0, 2.0, 3.0];

        let sparse =
            SparseCOOTensor::from_coords(&coords, values, vec![2, 3], DType::F64, Device::Cpu)
                .unwrap();

        let dense = sparse.to_dense().unwrap();

        let expected = vec![1.0, 0.0, 2.0, 0.0, 3.0, 0.0];
        let actual = dense.contiguous_values().unwrap();
        assert_eq!(actual, expected.as_slice());
    }

    #[test]
    fn sparse_coo_respects_index_tensor_storage_offset() {
        let indices_meta =
            TensorMeta::from_shape(vec![2, 1], DType::I64, Device::Cpu).with_storage_offset(2);
        let indices = DenseI64Tensor::from_storage(indices_meta, vec![99, 99, 1, 2]).unwrap();
        let values = DenseTensor::from_contiguous_values(vec![7.0], vec![1], Device::Cpu).unwrap();

        let sparse = SparseCOOTensor::new(indices, values, vec![3, 4], false).unwrap();
        let dense = sparse.to_dense().unwrap();

        let mut expected = vec![0.0; 12];
        expected[6] = 7.0;
        assert_eq!(dense.contiguous_values().unwrap(), expected.as_slice());
    }

    #[test]
    fn sparse_coo_to_dense_sums_duplicate_indices() {
        // Duplicate entry at (0, 1) should accumulate.
        let coords = vec![vec![0, 1], vec![0, 1]];
        let values = vec![1.0, 2.5];

        let sparse =
            SparseCOOTensor::from_coords(&coords, values, vec![2, 2], DType::F64, Device::Cpu)
                .unwrap();

        let dense = sparse.to_dense().unwrap();
        let expected = vec![0.0, 3.5, 0.0, 0.0];
        let actual = dense.contiguous_values().unwrap();
        assert_eq!(actual, expected.as_slice());
    }

    #[test]
    fn sparse_coo_to_dense_accumulates_strided_blocks_in_storage_dtype() {
        for (dtype, large) in [
            (DType::F64, 9_007_199_254_740_992.0),
            (DType::F32, 16_777_216.0),
            (DType::F16, 2048.0),
            (DType::BF16, 256.0),
            (DType::Complex64, 16_777_216.0),
            (DType::Complex128, 9_007_199_254_740_992.0),
        ] {
            let backing = DenseTensor::from_contiguous_values_complex128(
                [99.0, large, 1.0, -large, 99.0, 1.0, 2.0, 3.0]
                    .into_iter()
                    .map(|value| Complex128::new(value, value * 2.0))
                    .collect(),
                vec![8],
                Device::Cpu,
            )
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
            let meta =
                TensorMeta::from_shape_and_strides(vec![3, 2], vec![1, 4], 1, dtype, Device::Cpu)
                    .unwrap();
            let values =
                DenseTensor::from_typed_storage(meta, backing.typed_storage().clone()).unwrap();
            let sparse = SparseCOOTensor::new(
                DenseI64Tensor::from_contiguous_values(vec![1, 1, 1], vec![1, 3], Device::Cpu)
                    .unwrap(),
                values,
                vec![2, 2],
                false,
            )
            .unwrap();
            // Native accumulation discards +1 (and +2i) at the precision limit
            // before cancellation. Accumulating widened values would yield 1.
            let expected = DenseTensor::from_contiguous_values_complex128(
                vec![Complex128::new(0.0, 0.0); 3]
                    .into_iter()
                    .chain([Complex128::new(6.0, 12.0)])
                    .collect(),
                vec![2, 2],
                Device::Cpu,
            )
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
            let actual = sparse.to_dense().unwrap();
            assert_eq!(actual.meta().dtype(), dtype);
            assert_eq!(
                actual.typed_storage(),
                expected.typed_storage(),
                "{dtype:?}"
            );
        }
    }

    #[test]
    fn sparse_coo_to_dense_preserves_complex_imaginary_values() {
        let indices =
            DenseI64Tensor::from_contiguous_values(vec![0, 0, 1, 1, 1, 0], vec![2, 3], Device::Cpu)
                .unwrap();
        let values_meta = TensorMeta::from_shape(vec![3], DType::Complex64, Device::Cpu);
        let values_storage = TensorStorage::Complex64(Arc::new(vec![
            Complex64::new(1.0, 2.0),
            Complex64::new(3.0, -0.5),
            Complex64::new(-4.0, 5.0),
        ]));
        let values = DenseTensor::from_typed_storage(values_meta, values_storage).unwrap();
        let sparse = SparseCOOTensor::new(indices, values, vec![2, 2], false).unwrap();

        let dense = sparse.to_dense().unwrap();

        assert_eq!(dense.meta().dtype(), DType::Complex64);
        match dense.typed_storage() {
            TensorStorage::Complex64(values) => {
                let values: Vec<(f32, f32)> =
                    values.iter().map(|value| (value.re, value.im)).collect();
                assert_eq!(
                    values,
                    vec![(0.0, 0.0), (4.0, 1.5), (-4.0, 5.0), (0.0, 0.0)]
                );
            }
            other => panic!("expected Complex64 dense storage, got {other:?}"),
        }
    }

    #[test]
    fn sparse_coo_coalesced_rejects_duplicate_indices() {
        let indices =
            DenseI64Tensor::from_contiguous_values(vec![0, 0, 1, 1], vec![2, 2], Device::Cpu)
                .unwrap();
        let values =
            DenseTensor::from_contiguous_values(vec![1.0, 2.5], vec![2], Device::Cpu).unwrap();

        let result = SparseCOOTensor::new(indices, values, vec![2, 2], true);

        assert!(matches!(
            result,
            Err(SparseTensorError::DuplicateCooIndex { position: 1, .. })
        ));
    }

    #[test]
    fn sparse_coo_coalesced_rejects_unsorted_indices() {
        // Coordinates are (1, 0), then (0, 1), which is decreasing in
        // lexicographic COO order and therefore cannot be marked coalesced.
        let indices =
            DenseI64Tensor::from_contiguous_values(vec![1, 0, 0, 1], vec![2, 2], Device::Cpu)
                .unwrap();
        let values =
            DenseTensor::from_contiguous_values(vec![1.0, 2.5], vec![2], Device::Cpu).unwrap();

        let result = SparseCOOTensor::new(indices, values, vec![2, 2], true);

        assert!(matches!(
            result,
            Err(SparseTensorError::UnsortedCooIndex { position: 1, .. })
        ));
    }

    #[test]
    fn sparse_coo_to_dense_sums_duplicate_dense_blocks() {
        // Duplicate entry at (0, 1, :) should accumulate elementwise.
        let indices =
            DenseI64Tensor::from_contiguous_values(vec![0, 0, 1, 1], vec![2, 2], Device::Cpu)
                .unwrap();
        let values =
            DenseTensor::from_contiguous_values(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2], Device::Cpu)
                .unwrap();

        let sparse = SparseCOOTensor::new(indices, values, vec![2, 2, 2], false).unwrap();
        let dense = sparse.to_dense().unwrap();

        let expected = vec![0.0, 0.0, 4.0, 6.0, 0.0, 0.0, 0.0, 0.0];
        let actual = dense.contiguous_values().unwrap();
        assert_eq!(actual, expected.as_slice());
    }

    #[test]
    fn sparse_coo_from_coords_supports_dense_value_blocks() {
        let coords = vec![vec![0, 1], vec![1, 0]];
        let values = vec![1.0, 2.0, 3.0, 4.0];

        let sparse =
            SparseCOOTensor::from_coords(&coords, values, vec![2, 2, 2], DType::F64, Device::Cpu)
                .unwrap();

        assert_eq!(sparse.sparse_dim(), 2);
        assert_eq!(sparse.values().meta().shape(), &[2, 2]);

        let dense = sparse.to_dense().unwrap();
        let expected = vec![0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 0.0];
        assert_eq!(dense.contiguous_values().unwrap(), expected.as_slice());
    }

    #[test]
    fn sparse_coo_to_dense_preserves_complex_dense_value_blocks() {
        let indices =
            DenseI64Tensor::from_contiguous_values(vec![0, 1, 1, 0], vec![2, 2], Device::Cpu)
                .unwrap();
        let values_meta = TensorMeta::from_shape(vec![2, 2], DType::Complex128, Device::Cpu);
        let values_storage = TensorStorage::Complex128(Arc::new(vec![
            Complex128::new(1.0, 2.0),
            Complex128::new(3.0, 4.0),
            Complex128::new(-5.0, 6.0),
            Complex128::new(7.0, -8.0),
        ]));
        let values = DenseTensor::from_typed_storage(values_meta, values_storage).unwrap();
        let sparse = SparseCOOTensor::new(indices, values, vec![2, 2, 2], false).unwrap();

        let dense = sparse.to_dense().unwrap();

        assert_eq!(dense.meta().dtype(), DType::Complex128);
        match dense.typed_storage() {
            TensorStorage::Complex128(values) => {
                let values: Vec<(f64, f64)> =
                    values.iter().map(|value| (value.re, value.im)).collect();
                assert_eq!(
                    values,
                    vec![
                        (0.0, 0.0),
                        (0.0, 0.0),
                        (1.0, 2.0),
                        (3.0, 4.0),
                        (-5.0, 6.0),
                        (7.0, -8.0),
                        (0.0, 0.0),
                        (0.0, 0.0),
                    ]
                );
            }
            other => panic!("expected Complex128 dense storage, got {other:?}"),
        }
    }

    #[test]
    fn sparse_coo_from_coords_supports_rank2_dense_blocks() {
        let coords = vec![vec![0, 1], vec![1, 0]];
        let values = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

        let sparse = SparseCOOTensor::from_coords(
            &coords,
            values,
            vec![2, 2, 2, 2],
            DType::F64,
            Device::Cpu,
        )
        .unwrap();

        assert_eq!(sparse.sparse_dim(), 2);
        assert_eq!(sparse.values().meta().shape(), &[2, 2, 2]);

        let dense = sparse.to_dense().unwrap();
        let expected = vec![
            0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 0.0, 0.0, 0.0, 0.0,
        ];
        assert_eq!(dense.contiguous_values().unwrap(), expected.as_slice());
    }

    #[test]
    fn sparse_coo_from_coords_nonempty_preserves_requested_f32_dtype() {
        let coords = vec![vec![0, 1], vec![1, 0]];
        let sparse = SparseCOOTensor::from_coords(
            &coords,
            vec![1.5, 2.5],
            vec![2, 2],
            DType::F32,
            Device::Cpu,
        )
        .unwrap();

        assert_eq!(sparse.dtype(), DType::F32);
        match sparse.values().typed_storage() {
            TensorStorage::F32(values) => assert_eq!(values.as_slice(), &[1.5f32, 2.5]),
            other => panic!("expected F32 values storage, got {other:?}"),
        }

        let dense = sparse.to_dense().unwrap();
        assert_eq!(dense.meta().dtype(), DType::F32);
        assert_eq!(
            dense.contiguous_values_f32().unwrap(),
            &[0.0, 1.5, 2.5, 0.0]
        );
    }

    #[test]
    fn sparse_coo_from_coords_nonempty_preserves_requested_bf16_dtype() {
        let coords = vec![vec![0, 1], vec![1, 0]];
        let sparse = SparseCOOTensor::from_coords(
            &coords,
            vec![1.5, 2.5],
            vec![2, 2],
            DType::BF16,
            Device::Cpu,
        )
        .unwrap();

        assert_eq!(sparse.dtype(), DType::BF16);
        match sparse.values().typed_storage() {
            TensorStorage::BF16(values) => {
                let vals: Vec<f32> = values.iter().map(|value| value.to_f32()).collect();
                assert_eq!(vals, vec![1.5, 2.5]);
            }
            other => panic!("expected BF16 values storage, got {other:?}"),
        }

        let dense = sparse.to_dense().unwrap();
        assert_eq!(dense.meta().dtype(), DType::BF16);
        assert_eq!(
            dense.contiguous_values_as_f64().unwrap(),
            &[0.0, 1.5, 2.5, 0.0]
        );
    }

    #[test]
    fn sparse_coo_from_coords_nonempty_preserves_requested_f16_dtype() {
        let coords = vec![vec![0, 1], vec![1, 0]];
        let sparse = SparseCOOTensor::from_coords(
            &coords,
            vec![1.5, 2.5],
            vec![2, 2],
            DType::F16,
            Device::Cpu,
        )
        .unwrap();

        assert_eq!(sparse.dtype(), DType::F16);
        match sparse.values().typed_storage() {
            TensorStorage::F16(values) => {
                let vals: Vec<f32> = values.iter().map(|value| value.to_f32()).collect();
                assert_eq!(vals, vec![1.5, 2.5]);
            }
            other => panic!("expected F16 values storage, got {other:?}"),
        }

        let dense = sparse.to_dense().unwrap();
        assert_eq!(dense.meta().dtype(), DType::F16);
        assert_eq!(
            dense.contiguous_values_as_f64().unwrap(),
            &[0.0, 1.5, 2.5, 0.0]
        );
    }

    #[test]
    fn sparse_coo_from_coords_nonempty_preserves_requested_complex64_dtype() {
        let coords = vec![vec![0, 1], vec![1, 0]];
        let sparse = SparseCOOTensor::from_coords(
            &coords,
            vec![1.5, 2.5],
            vec![2, 2],
            DType::Complex64,
            Device::Cpu,
        )
        .unwrap();

        assert_eq!(sparse.dtype(), DType::Complex64);
        match sparse.values().typed_storage() {
            TensorStorage::Complex64(values) => {
                let vals: Vec<(f32, f32)> =
                    values.iter().map(|value| (value.re, value.im)).collect();
                assert_eq!(vals, vec![(1.5, 0.0), (2.5, 0.0)]);
            }
            other => panic!("expected Complex64 values storage, got {other:?}"),
        }

        let dense = sparse.to_dense().unwrap();
        assert_eq!(dense.meta().dtype(), DType::Complex64);
        assert_eq!(
            dense.contiguous_values_as_f64().unwrap(),
            &[0.0, 1.5, 2.5, 0.0]
        );
    }

    #[test]
    fn sparse_coo_from_coords_nonempty_preserves_requested_complex128_dtype() {
        let coords = vec![vec![0, 1], vec![1, 0]];
        let sparse = SparseCOOTensor::from_coords(
            &coords,
            vec![1.5, 2.5],
            vec![2, 2],
            DType::Complex128,
            Device::Cpu,
        )
        .unwrap();

        assert_eq!(sparse.dtype(), DType::Complex128);
        match sparse.values().typed_storage() {
            TensorStorage::Complex128(values) => {
                let vals: Vec<(f64, f64)> =
                    values.iter().map(|value| (value.re, value.im)).collect();
                assert_eq!(vals, vec![(1.5, 0.0), (2.5, 0.0)]);
            }
            other => panic!("expected Complex128 values storage, got {other:?}"),
        }

        let dense = sparse.to_dense().unwrap();
        assert_eq!(dense.meta().dtype(), DType::Complex128);
        assert_eq!(
            dense.contiguous_values_as_f64().unwrap(),
            &[0.0, 1.5, 2.5, 0.0]
        );
    }

    #[test]
    fn sparse_coo_empty() {
        let sparse =
            SparseCOOTensor::from_coords(&[], vec![], vec![5, 5], DType::F64, Device::Cpu).unwrap();

        assert_eq!(sparse.nnz(), 0);
        assert_eq!(sparse.dense_shape(), &[5, 5]);

        let dense = sparse.to_dense().unwrap();
        let values = dense.contiguous_values().unwrap();
        assert!(values.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn sparse_coo_empty_preserves_requested_dtype() {
        let sparse =
            SparseCOOTensor::from_coords(&[], vec![], vec![2, 3], DType::F32, Device::Cpu).unwrap();

        assert_eq!(sparse.dtype(), DType::F32);
        assert!(matches!(
            sparse.values().typed_storage(),
            TensorStorage::F32(values) if values.is_empty()
        ));

        let dense = sparse.to_dense().unwrap();
        assert_eq!(dense.meta().dtype(), DType::F32);
        assert_eq!(dense.contiguous_values_f32().unwrap(), &[0.0; 6]);
    }

    #[test]
    fn sparse_coo_empty_preserves_requested_bf16_dtype() {
        let sparse =
            SparseCOOTensor::from_coords(&[], vec![], vec![2, 2], DType::BF16, Device::Cpu)
                .unwrap();

        assert_eq!(sparse.dtype(), DType::BF16);
        assert!(matches!(
            sparse.values().typed_storage(),
            TensorStorage::BF16(values) if values.is_empty()
        ));

        let dense = sparse.to_dense().unwrap();
        assert_eq!(dense.meta().dtype(), DType::BF16);
        assert_eq!(dense.contiguous_values_as_f64().unwrap(), &[0.0; 4]);
    }

    #[test]
    fn sparse_coo_empty_preserves_requested_f16_dtype() {
        let sparse =
            SparseCOOTensor::from_coords(&[], vec![], vec![2, 2], DType::F16, Device::Cpu).unwrap();

        assert_eq!(sparse.dtype(), DType::F16);
        assert!(matches!(
            sparse.values().typed_storage(),
            TensorStorage::F16(values) if values.is_empty()
        ));

        let dense = sparse.to_dense().unwrap();
        assert_eq!(dense.meta().dtype(), DType::F16);
        assert_eq!(dense.contiguous_values_as_f64().unwrap(), &[0.0; 4]);
    }

    #[test]
    fn sparse_coo_empty_preserves_requested_complex64_dtype() {
        let sparse =
            SparseCOOTensor::from_coords(&[], vec![], vec![2, 2], DType::Complex64, Device::Cpu)
                .unwrap();

        assert_eq!(sparse.dtype(), DType::Complex64);
        assert!(matches!(
            sparse.values().typed_storage(),
            TensorStorage::Complex64(values) if values.is_empty()
        ));

        let dense = sparse.to_dense().unwrap();
        assert_eq!(dense.meta().dtype(), DType::Complex64);
        assert_eq!(dense.contiguous_values_as_f64().unwrap(), &[0.0; 4]);
    }

    #[test]
    fn sparse_coo_empty_preserves_requested_complex128_dtype() {
        let sparse =
            SparseCOOTensor::from_coords(&[], vec![], vec![2, 2], DType::Complex128, Device::Cpu)
                .unwrap();

        assert_eq!(sparse.dtype(), DType::Complex128);
        assert!(matches!(
            sparse.values().typed_storage(),
            TensorStorage::Complex128(values) if values.is_empty()
        ));

        let dense = sparse.to_dense().unwrap();
        assert_eq!(dense.meta().dtype(), DType::Complex128);
        assert_eq!(dense.contiguous_values_as_f64().unwrap(), &[0.0; 4]);
    }

    #[test]
    fn sparse_coo_index_out_of_bounds() {
        // Index [5, 0] is out of bounds for shape [3, 4] (row 5 >= 3)
        // indices shape [2, 1]: 2 sparse dims, 1 non-zero
        let indices =
            DenseI64Tensor::from_contiguous_values(vec![5, 0], vec![2, 1], Device::Cpu).unwrap();
        let values = DenseTensor::from_contiguous_values(vec![1.0], vec![1], Device::Cpu).unwrap();

        let result = SparseCOOTensor::new(indices, values, vec![3, 4], true);
        assert!(matches!(
            result,
            Err(SparseTensorError::IndexOutOfBounds { .. })
        ));
    }

    #[test]
    fn sparse_coo_uncoalesced_out_of_bounds_rejected() {
        let indices =
            DenseI64Tensor::from_contiguous_values(vec![5, 0], vec![2, 1], Device::Cpu).unwrap();
        let values = DenseTensor::from_contiguous_values(vec![1.0], vec![1], Device::Cpu).unwrap();

        let result = SparseCOOTensor::new(indices, values, vec![3, 4], false);
        assert!(matches!(
            result,
            Err(SparseTensorError::IndexOutOfBounds { .. })
        ));
    }

    #[test]
    fn sparse_coo_device_mismatch() {
        let indices =
            DenseI64Tensor::from_contiguous_values(vec![0, 1], vec![2, 1], Device::Cpu).unwrap();
        let values = DenseTensor::from_contiguous_values(vec![1.0], vec![1], Device::Cuda).unwrap();

        let result = SparseCOOTensor::new(indices, values, vec![2, 2], true);
        assert!(matches!(
            result,
            Err(SparseTensorError::DeviceMismatch { .. })
        ));
    }

    #[test]
    fn sparse_coo_to_dense_uses_native_accumulation_on_strided_blocks() {
        for (dtype, large) in [
            (DType::F64, 9_007_199_254_740_992.0),
            (DType::F32, 16_777_216.0),
            (DType::F16, 2048.0),
            (DType::BF16, 256.0),
        ] {
            let backing = DenseTensor::from_contiguous_values(
                vec![99.0, large, 2.0, 99.0, 1.0, 3.0, 99.0, -large, 4.0],
                vec![9],
                Device::Cpu,
            )
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
            let values = DenseTensor::from_typed_storage(
                TensorMeta::from_shape_and_strides(vec![3, 2], vec![3, 1], 1, dtype, Device::Cpu)
                    .unwrap(),
                backing.typed_storage().clone(),
            )
            .unwrap();
            let sparse = SparseCOOTensor::new(
                DenseI64Tensor::from_contiguous_values(
                    vec![0, 0, 0, 1, 1, 1],
                    vec![2, 3],
                    Device::Cpu,
                )
                .unwrap(),
                values,
                vec![2, 2, 2],
                false,
            )
            .unwrap();
            let dense = sparse.to_dense().unwrap();
            assert_eq!(dense.meta().dtype(), dtype);
            // The unit contribution is lost in native precision before the
            // large terms cancel. Widening lower-precision storage returns 1.
            assert_eq!(
                dense.contiguous_values_as_f64().unwrap(),
                vec![0.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0, 0.0],
            );
        }

        let values = DenseTensor::from_storage_complex64(
            TensorMeta::from_shape_and_strides(vec![3], vec![2], 1, DType::Complex64, Device::Cpu)
                .unwrap(),
            vec![
                Complex64::new(99.0, 99.0),
                Complex64::new(16_777_216.0, 2.0),
                Complex64::new(99.0, 99.0),
                Complex64::new(1.0, 3.0),
                Complex64::new(99.0, 99.0),
                Complex64::new(-16_777_216.0, 4.0),
            ],
        )
        .unwrap();
        let sparse = SparseCOOTensor::new(
            DenseI64Tensor::from_contiguous_values(vec![0, 0, 0], vec![1, 3], Device::Cpu).unwrap(),
            values,
            vec![1],
            false,
        )
        .unwrap();
        assert_eq!(
            sparse
                .to_dense()
                .unwrap()
                .contiguous_values_complex64()
                .unwrap(),
            &[Complex64::new(0.0, 9.0)],
        );
    }

    #[test]
    fn sparse_to_dense_handles_broadcast_values_and_empty_blocks() {
        let values = DenseTensor::from_storage_f32(
            TensorMeta::from_shape_and_strides(vec![2, 2], vec![0, 0], 1, DType::F32, Device::Cpu)
                .unwrap(),
            vec![99.0, 3.0],
        )
        .unwrap();
        let sparse = SparseCOOTensor::new(
            DenseI64Tensor::from_contiguous_values(vec![1, 1], vec![1, 2], Device::Cpu).unwrap(),
            values,
            vec![3, 2],
            false,
        )
        .unwrap();
        assert_eq!(
            sparse.to_dense().unwrap().contiguous_values_f32().unwrap(),
            &[0.0, 0.0, 6.0, 6.0, 0.0, 0.0],
        );

        let scalar = SparseCOOTensor::new(
            DenseI64Tensor::from_contiguous_values(vec![], vec![0, 2], Device::Cpu).unwrap(),
            DenseTensor::from_contiguous_values_f32(vec![2.0, 3.0], vec![2], Device::Cpu).unwrap(),
            vec![],
            false,
        )
        .unwrap();
        assert_eq!(
            scalar.to_dense().unwrap().contiguous_values_f32().unwrap(),
            &[5.0],
        );

        let empty = SparseCOOTensor::new(
            DenseI64Tensor::from_contiguous_values(vec![0, 1], vec![1, 2], Device::Cpu).unwrap(),
            DenseTensor::from_contiguous_values_f32(vec![], vec![2, 0], Device::Cpu).unwrap(),
            vec![2, 0],
            true,
        )
        .unwrap();
        let dense = empty.to_dense().unwrap();
        assert_eq!(dense.meta().shape(), &[2, 0]);
        assert!(dense.contiguous_values_f32().unwrap().is_empty());
    }

    #[test]
    fn sparse_csr_to_dense_uses_native_strided_values() {
        let nan = f32::from_bits(0x7fc0_0042);
        let values = DenseTensor::from_storage_f32(
            TensorMeta::from_shape_and_strides(vec![2], vec![2], 1, DType::F32, Device::Cpu)
                .unwrap(),
            vec![99.0, nan, 99.0, -0.0],
        )
        .unwrap();
        let sparse = SparseCSRTensor::new(
            DenseI64Tensor::from_contiguous_values(vec![0, 2], vec![2], Device::Cpu).unwrap(),
            DenseI64Tensor::from_contiguous_values(vec![2, 0], vec![2], Device::Cpu).unwrap(),
            values,
            [1, 3],
        )
        .unwrap();
        let dense = sparse.to_dense().unwrap();
        let output = dense.contiguous_values_f32().unwrap();
        assert_eq!(output[0].to_bits(), 0.0f32.to_bits());
        assert_eq!(output[1].to_bits(), 0.0f32.to_bits());
        assert!(output[2].is_nan());
    }

    #[test]
    fn sparse_csr_from_dense_preserves_typed_logical_values() {
        for dtype in [
            DType::F64,
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::Complex64,
            DType::Complex128,
        ] {
            let backing = DenseTensor::from_contiguous_values_complex128(
                vec![
                    Complex128::new(99.0, 99.0),
                    Complex128::new(1.0, 2.0),
                    Complex128::new(0.0, 0.0),
                    Complex128::new(99.0, 99.0),
                    Complex128::new(0.0, 0.0),
                    Complex128::new(-3.0, 4.0),
                ],
                vec![6],
                Device::Cpu,
            )
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
            let view = DenseTensor::from_typed_storage(
                TensorMeta::from_shape_and_strides(vec![2, 2], vec![1, 3], 1, dtype, Device::Cpu)
                    .unwrap(),
                backing.typed_storage().clone(),
            )
            .unwrap();
            let csr = SparseCSRTensor::from_dense(&view).unwrap();
            assert_eq!(csr.shape(), [2, 2]);
            assert_eq!(csr.dtype(), dtype);
            assert_eq!(csr.crow_indices().contiguous_values().unwrap(), &[0, 1, 2]);
            assert_eq!(csr.col_indices().contiguous_values().unwrap(), &[0, 1]);
            let expected = DenseTensor::from_contiguous_values_complex128(
                vec![Complex128::new(1.0, 2.0), Complex128::new(-3.0, 4.0)],
                vec![2],
                Device::Cpu,
            )
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
            assert_eq!(csr.values().typed_storage(), expected.typed_storage());
            let coo = csr.to_coo().unwrap();
            assert!(coo.is_coalesced());
            assert_eq!(coo.indices().contiguous_values().unwrap(), &[0, 1, 0, 1]);
            assert_eq!(coo.values().storage_id(), csr.values().storage_id());
        }
    }

    #[test]
    fn sparse_csr_to_coo_preserves_unsorted_rows_and_value_views() {
        let values = DenseTensor::from_storage_f32(
            TensorMeta::from_shape_and_strides(vec![3], vec![2], 1, DType::F32, Device::Cpu)
                .unwrap(),
            vec![99.0, 5.0, 99.0, 6.0, 99.0, 7.0],
        )
        .unwrap();
        let csr = SparseCSRTensor::new(
            DenseI64Tensor::from_contiguous_values(vec![0, 2, 2, 3], vec![4], Device::Cpu).unwrap(),
            DenseI64Tensor::from_contiguous_values(vec![2, 0, 1], vec![3], Device::Cpu).unwrap(),
            values,
            [3, 3],
        )
        .unwrap();
        let coo = csr.to_coo().unwrap();
        assert!(!coo.is_coalesced());
        assert_eq!(
            coo.indices().contiguous_values().unwrap(),
            &[0, 0, 2, 2, 0, 1]
        );
        assert_eq!(coo.values().meta(), csr.values().meta());
        assert_eq!(coo.values().storage_id(), csr.values().storage_id());
        assert_eq!(
            coo.to_dense().unwrap().contiguous_values_f32().unwrap(),
            &[6.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 7.0, 0.0],
        );
    }

    #[test]
    fn sparse_csr_from_dense_handles_empty_axes_and_rejects_nonmatrices() {
        for shape in [vec![0, 3], vec![3, 0], vec![0, 0]] {
            let dense = DenseTensor::from_contiguous_values_f32(vec![], shape.clone(), Device::Cpu)
                .unwrap();
            let csr = SparseCSRTensor::from_dense(&dense).unwrap();
            assert_eq!(csr.nnz(), 0);
            assert_eq!(
                csr.crow_indices().contiguous_values().unwrap(),
                vec![0; shape[0] + 1]
            );
            assert_eq!(csr.to_dense().unwrap().meta().shape(), shape.as_slice());
            let coo = csr.to_coo().unwrap();
            assert!(coo.is_coalesced());
            assert_eq!(coo.indices().meta().shape(), &[2, 0]);
            assert_eq!(coo.dtype(), DType::F32);
        }
        let vector =
            DenseTensor::from_contiguous_values_f32(vec![1.0], vec![1], Device::Cpu).unwrap();
        assert!(matches!(
            SparseCSRTensor::from_dense(&vector),
            Err(SparseTensorError::UnsupportedRank { rank: 1 })
        ));
    }

    #[test]
    fn sparse_csr_creation() {
        // Create a 3x4 sparse matrix:
        // [[1, 0, 2, 0],
        //  [0, 0, 0, 3],
        //  [4, 0, 0, 0]]
        // crow_indices: [0, 2, 3, 4] (row 0 has 2 elems, row 1 has 1, row 2 has 1)
        // col_indices: [0, 2, 3, 0]
        // values: [1, 2, 3, 4]
        let crow =
            DenseI64Tensor::from_contiguous_values(vec![0, 2, 3, 4], vec![4], Device::Cpu).unwrap();
        let col =
            DenseI64Tensor::from_contiguous_values(vec![0, 2, 3, 0], vec![4], Device::Cpu).unwrap();
        let values =
            DenseTensor::from_contiguous_values(vec![1.0, 2.0, 3.0, 4.0], vec![4], Device::Cpu)
                .unwrap();

        let csr = SparseCSRTensor::new(crow, col, values, [3, 4]).unwrap();

        assert_eq!(csr.shape(), [3, 4]);
        assert_eq!(csr.nrows(), 3);
        assert_eq!(csr.ncols(), 4);
        assert_eq!(csr.nnz(), 4);
    }

    #[test]
    fn sparse_csr_to_dense() {
        // Same matrix as above
        let crow =
            DenseI64Tensor::from_contiguous_values(vec![0, 2, 3, 4], vec![4], Device::Cpu).unwrap();
        let col =
            DenseI64Tensor::from_contiguous_values(vec![0, 2, 3, 0], vec![4], Device::Cpu).unwrap();
        let values =
            DenseTensor::from_contiguous_values(vec![1.0, 2.0, 3.0, 4.0], vec![4], Device::Cpu)
                .unwrap();

        let csr = SparseCSRTensor::new(crow, col, values, [3, 4]).unwrap();
        let dense = csr.to_dense().unwrap();

        let expected = vec![1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0, 0.0];
        let actual = dense.contiguous_values().unwrap();
        assert_eq!(actual, expected.as_slice());
    }

    #[test]
    fn sparse_csr_to_dense_preserves_complex_imaginary_values() {
        let crow =
            DenseI64Tensor::from_contiguous_values(vec![0, 2, 3], vec![3], Device::Cpu).unwrap();
        let col =
            DenseI64Tensor::from_contiguous_values(vec![0, 2, 1], vec![3], Device::Cpu).unwrap();
        let values_meta = TensorMeta::from_shape(vec![3], DType::Complex128, Device::Cpu);
        let values_storage = TensorStorage::Complex128(Arc::new(vec![
            Complex128::new(1.0, 2.0),
            Complex128::new(3.0, -4.0),
            Complex128::new(-5.0, 6.0),
        ]));
        let values = DenseTensor::from_typed_storage(values_meta, values_storage).unwrap();
        let csr = SparseCSRTensor::new(crow, col, values, [2, 3]).unwrap();

        let dense = csr.to_dense().unwrap();

        assert_eq!(dense.meta().dtype(), DType::Complex128);
        match dense.typed_storage() {
            TensorStorage::Complex128(values) => {
                let values: Vec<(f64, f64)> =
                    values.iter().map(|value| (value.re, value.im)).collect();
                assert_eq!(
                    values,
                    vec![
                        (1.0, 2.0),
                        (0.0, 0.0),
                        (3.0, -4.0),
                        (0.0, 0.0),
                        (-5.0, 6.0),
                        (0.0, 0.0),
                    ]
                );
            }
            other => panic!("expected Complex128 dense storage, got {other:?}"),
        }
    }

    #[test]
    fn sparse_csr_respects_index_tensor_storage_offsets() {
        let crow_meta =
            TensorMeta::from_shape(vec![3], DType::I64, Device::Cpu).with_storage_offset(1);
        let crow = DenseI64Tensor::from_storage(crow_meta, vec![99, 0, 1, 1]).unwrap();
        let col_meta =
            TensorMeta::from_shape(vec![1], DType::I64, Device::Cpu).with_storage_offset(1);
        let col = DenseI64Tensor::from_storage(col_meta, vec![99, 2]).unwrap();
        let values = DenseTensor::from_contiguous_values(vec![7.0], vec![1], Device::Cpu).unwrap();

        let csr = SparseCSRTensor::new(crow, col, values, [2, 4]).unwrap();
        let dense = csr.to_dense().unwrap();

        let mut expected = vec![0.0; 8];
        expected[2] = 7.0;
        assert_eq!(dense.contiguous_values().unwrap(), expected.as_slice());
    }

    #[test]
    fn sparse_csr_col_out_of_bounds() {
        // Column index 5 is out of bounds for 4 columns
        let crow =
            DenseI64Tensor::from_contiguous_values(vec![0, 1], vec![2], Device::Cpu).unwrap();
        let col = DenseI64Tensor::from_contiguous_values(vec![5], vec![1], Device::Cpu).unwrap();
        let values = DenseTensor::from_contiguous_values(vec![1.0], vec![1], Device::Cpu).unwrap();

        let result = SparseCSRTensor::new(crow, col, values, [1, 4]);
        assert!(matches!(
            result,
            Err(SparseTensorError::ColIndexOutOfBounds { .. })
        ));
    }

    #[test]
    fn sparse_csr_rejects_duplicate_row_columns() {
        let crow =
            DenseI64Tensor::from_contiguous_values(vec![0, 2], vec![2], Device::Cpu).unwrap();
        let col = DenseI64Tensor::from_contiguous_values(vec![0, 0], vec![2], Device::Cpu).unwrap();
        let values =
            DenseTensor::from_contiguous_values(vec![2.0, 3.0], vec![2], Device::Cpu).unwrap();

        let result = SparseCSRTensor::new(crow, col, values, [1, 2]);
        assert!(matches!(
            result,
            Err(SparseTensorError::DuplicateCsrColumn { row: 0, col: 0 })
        ));
    }

    #[test]
    fn sparse_csr_device_mismatch() {
        let crow =
            DenseI64Tensor::from_contiguous_values(vec![0, 1], vec![2], Device::Cuda).unwrap();
        let col = DenseI64Tensor::from_contiguous_values(vec![0], vec![1], Device::Cpu).unwrap();
        let values = DenseTensor::from_contiguous_values(vec![1.0], vec![1], Device::Cpu).unwrap();

        let result = SparseCSRTensor::new(crow, col, values, [1, 2]);
        assert!(matches!(
            result,
            Err(SparseTensorError::DeviceMismatch { .. })
        ));
    }

    #[test]
    fn sparse_csr_non_monotonic_crow() {
        // crow_indices [0, 2, 1] is not monotonic at row 1: 2 > 1
        // nnz = crow[nrows] = crow[2] = 1, so col and values need 1 element
        let crow =
            DenseI64Tensor::from_contiguous_values(vec![0, 2, 1], vec![3], Device::Cpu).unwrap();
        let col = DenseI64Tensor::from_contiguous_values(vec![0], vec![1], Device::Cpu).unwrap();
        let values = DenseTensor::from_contiguous_values(vec![1.0], vec![1], Device::Cpu).unwrap();

        let result = SparseCSRTensor::new(crow, col, values, [2, 3]);
        assert!(matches!(
            result,
            Err(SparseTensorError::NonMonotonicCrowIndices { .. })
        ));
    }

    #[test]
    fn sparse_csr_rejects_nonzero_crow_start() {
        let crow =
            DenseI64Tensor::from_contiguous_values(vec![1, 1], vec![2], Device::Cpu).unwrap();
        let col = DenseI64Tensor::from_contiguous_values(vec![0], vec![1], Device::Cpu).unwrap();
        let values = DenseTensor::from_contiguous_values(vec![1.0], vec![1], Device::Cpu).unwrap();

        let result = SparseCSRTensor::new(crow, col, values, [1, 3]);
        assert!(matches!(
            result,
            Err(SparseTensorError::InvalidCrowIndexValue { .. })
        ));
    }

    #[test]
    fn sparse_csr_rejects_negative_crow_tail() {
        let crow =
            DenseI64Tensor::from_contiguous_values(vec![0, -1], vec![2], Device::Cpu).unwrap();
        let col = DenseI64Tensor::from_contiguous_values(vec![], vec![0], Device::Cpu).unwrap();
        let values = DenseTensor::from_contiguous_values(vec![], vec![0], Device::Cpu).unwrap();

        let result = SparseCSRTensor::new(crow, col, values, [1, 3]);
        assert!(matches!(
            result,
            Err(SparseTensorError::InvalidCrowIndexValue { .. })
        ));
    }
}
