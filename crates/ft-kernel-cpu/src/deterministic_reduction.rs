//! Batch- and page-invariant deterministic matrix and attention reductions
//! for FrankenOS UCR-38 (`frankentorch-fos-ucr-38-yi6`).
//!
//! Every reduction in this module pins:
//! - Logical tile boundaries (`k_tile_size`, `q_tile_size`, `kv_tile_size`),
//! - Accumulator precision (`F32` or `F64`),
//! - IEEE-754 round-to-nearest-even arithmetic (no FMA contraction),
//! - Fixed left-to-right logical tile reduction order, and
//! - Portable `libm::exp` / `libm::expf` softmax exponentials (immune to global
//!   polynomial approximation toggles).
//!
//! Because logical tile boundaries never depend on physical KV page sizes,
//! physical page ordering, batch size, or batch neighbors, contiguous and paged
//! attention (and isolated vs batched matmul/attention) execute the exact same
//! sequence of IEEE floating-point operations per `(head, q, d)` and therefore
//! agree bit-for-bit (`0` ULP difference).

#![forbid(unsafe_code)]

use std::fmt;

use ft_core::DType;
use ft_core::shared_inference::{
    AccumulatorPrecision, CancellationToken, ExpImplementation, ImmutableAttentionPage,
    NumericRouteSpec, PrivateContinuationState, ReductionOrder, RoundingMode, SharedStorageError,
    SharingAuthority,
};

/// Masking policy for deterministic scaled dot-product attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionMaskMode {
    /// G4 encoder: every query position attends to every logical KV token `0..seq_k`.
    Bidirectional,
    /// G5 decoder / causal encoder: query index `q` represents logical position
    /// `query_offset + q` and attends to logical KV positions `0..=(query_offset + q)`.
    Causal { query_offset: usize },
}

/// First bit-level divergence between expected and observed parity vectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BitDivergence {
    pub index: usize,
    pub expected_bits: u64,
    pub observed_bits: u64,
}

impl fmt::Display for BitDivergence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "index={} expected_bits=0x{:016x} observed_bits=0x{:016x}",
            self.index, self.expected_bits, self.observed_bits
        )
    }
}

/// Find the first bit-level difference between two `f32` slices (checking exact
/// `to_bits()`, including `-0.0` vs `+0.0` and NaN payloads).
#[must_use]
pub fn first_bit_divergence_f32(expected: &[f32], observed: &[f32]) -> Option<BitDivergence> {
    let min_len = expected.len().min(observed.len());
    for i in 0..min_len {
        let eb = expected[i].to_bits();
        let ob = observed[i].to_bits();
        if eb != ob {
            return Some(BitDivergence {
                index: i,
                expected_bits: u64::from(eb),
                observed_bits: u64::from(ob),
            });
        }
    }
    if expected.len() != observed.len() {
        return Some(BitDivergence {
            index: min_len,
            expected_bits: expected.len() as u64,
            observed_bits: observed.len() as u64,
        });
    }
    None
}

/// Find the first bit-level difference between two `f64` slices (checking exact
/// `to_bits()`, including `-0.0` vs `+0.0` and NaN payloads).
#[must_use]
pub fn first_bit_divergence_f64(expected: &[f64], observed: &[f64]) -> Option<BitDivergence> {
    let min_len = expected.len().min(observed.len());
    for i in 0..min_len {
        let eb = expected[i].to_bits();
        let ob = observed[i].to_bits();
        if eb != ob {
            return Some(BitDivergence {
                index: i,
                expected_bits: eb,
                observed_bits: ob,
            });
        }
    }
    if expected.len() != observed.len() {
        return Some(BitDivergence {
            index: min_len,
            expected_bits: expected.len() as u64,
            observed_bits: observed.len() as u64,
        });
    }
    None
}

/// Structured error for deterministic reduction kernels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeterministicReductionError {
    InvalidRoute(SharedStorageError),
    DTypeMismatch {
        expected: DType,
        actual: DType,
    },
    ShapeMismatch {
        reason: &'static str,
    },
    AuthorityViolation {
        reason: String,
    },
    PageCoverageMismatch {
        expected_start: usize,
        actual_start: usize,
    },
    Storage(SharedStorageError),
    Cancelled,
}

impl From<SharedStorageError> for DeterministicReductionError {
    fn from(err: SharedStorageError) -> Self {
        match err {
            SharedStorageError::Cancelled => Self::Cancelled,
            SharedStorageError::InvalidRoute { .. } => Self::InvalidRoute(err),
            other => Self::Storage(other),
        }
    }
}

impl fmt::Display for DeterministicReductionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRoute(err) => write!(f, "{err}"),
            Self::DTypeMismatch { expected, actual } => {
                write!(
                    f,
                    "deterministic reduction dtype mismatch: expected {expected:?}, got {actual:?}"
                )
            }
            Self::ShapeMismatch { reason } => {
                write!(f, "deterministic reduction shape mismatch: {reason}")
            }
            Self::AuthorityViolation { reason } => {
                write!(f, "deterministic reduction authority violation: {reason}")
            }
            Self::PageCoverageMismatch {
                expected_start,
                actual_start,
            } => write!(
                f,
                "paged KV prefix discontinuity: expected token offset {expected_start}, got {actual_start}"
            ),
            Self::Storage(err) => write!(f, "{err}"),
            Self::Cancelled => write!(f, "deterministic reduction cancelled cooperatively"),
        }
    }
}

impl std::error::Error for DeterministicReductionError {}

/// One batch item's paged KV view (immutable shared prefix pages plus optional
/// caller-private continuation suffix) with explicit caller identity.
pub struct PagedAttentionBatchItem<'a> {
    pub pages: &'a [&'a ImmutableAttentionPage],
    pub private_continuation: Option<&'a PrivateContinuationState>,
    pub caller_authority: &'a SharingAuthority,
    pub caller_session_id: u64,
}

fn validate_route_for_dtype(
    route: &NumericRouteSpec,
    expected_dtype: DType,
) -> Result<(), DeterministicReductionError> {
    route.validate()?;
    if route.input_dtype != expected_dtype {
        return Err(DeterministicReductionError::DTypeMismatch {
            expected: expected_dtype,
            actual: route.input_dtype,
        });
    }
    // Exhaustive checks keep future enum extensions explicit.
    match route.rounding_mode {
        RoundingMode::NearestTiesToEven => {}
    }
    match route.reduction_order {
        ReductionOrder::FixedLogicalTileLeftToRight => {}
    }
    match route.exp_impl {
        ExpImplementation::LibmExact => {}
    }
    Ok(())
}

fn check_cancelled(cancel: Option<&CancellationToken>) -> Result<(), DeterministicReductionError> {
    if let Some(tok) = cancel
        && tok.is_cancelled()
    {
        return Err(DeterministicReductionError::Cancelled);
    }
    Ok(())
}

#[inline]
fn dot_tiled_f32(a: &[f32], b: &[f32], k_tile: usize, precision: AccumulatorPrecision) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let k = a.len();
    match precision {
        AccumulatorPrecision::F64 => {
            let mut total = 0.0_f64;
            let mut t0 = 0usize;
            while t0 < k {
                let t1 = (t0 + k_tile).min(k);
                let mut tile_acc = 0.0_f64;
                for idx in t0..t1 {
                    let prod = f64::from(a[idx]) * f64::from(b[idx]);
                    tile_acc += prod;
                }
                total += tile_acc;
                t0 = t1;
            }
            total
        }
        AccumulatorPrecision::F32 => {
            let mut total = 0.0_f32;
            let mut t0 = 0usize;
            while t0 < k {
                let t1 = (t0 + k_tile).min(k);
                let mut tile_acc = 0.0_f32;
                for idx in t0..t1 {
                    let prod = a[idx] * b[idx];
                    tile_acc += prod;
                }
                total += tile_acc;
                t0 = t1;
            }
            f64::from(total)
        }
    }
}

#[inline]
fn dot_tiled_f64(a: &[f64], b: &[f64], k_tile: usize) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let k = a.len();
    let mut total = 0.0_f64;
    let mut t0 = 0usize;
    while t0 < k {
        let t1 = (t0 + k_tile).min(k);
        let mut tile_acc = 0.0_f64;
        for idx in t0..t1 {
            let prod = a[idx] * b[idx];
            tile_acc += prod;
        }
        total += tile_acc;
        t0 = t1;
    }
    total
}

/// Deterministic, batch-invariant 2-D `f32` matrix multiplication `C = A @ B`.
///
/// Reduces each `(i, j)` inner product along `0..k` in pinned logical tiles of
/// width `route.k_tile_size` using `route.accumulator_precision`.
pub fn deterministic_matmul_f32(
    lhs: &[f32],
    rhs: &[f32],
    m: usize,
    k: usize,
    n: usize,
    route: &NumericRouteSpec,
    cancel: Option<&CancellationToken>,
) -> Result<Vec<f32>, DeterministicReductionError> {
    deterministic_batched_matmul_f32(lhs, rhs, 1, m, k, n, route, cancel)
}

/// Deterministic, batch-invariant 2-D `f64` matrix multiplication `C = A @ B`.
pub fn deterministic_matmul_f64(
    lhs: &[f64],
    rhs: &[f64],
    m: usize,
    k: usize,
    n: usize,
    route: &NumericRouteSpec,
    cancel: Option<&CancellationToken>,
) -> Result<Vec<f64>, DeterministicReductionError> {
    deterministic_batched_matmul_f64(lhs, rhs, 1, m, k, n, route, cancel)
}

/// Deterministic, batch-invariant 3-D `f32` batched matrix multiplication
/// `[B, M, K] @ [B, K, N] -> [B, M, N]`.
///
/// Each batch slice `b` executes the exact same floating-point instruction
/// sequence as an isolated `B = 1` call, regardless of `batch` size or values
/// in neighboring batch items.
#[allow(clippy::too_many_arguments)]
pub fn deterministic_batched_matmul_f32(
    lhs: &[f32],
    rhs: &[f32],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    route: &NumericRouteSpec,
    cancel: Option<&CancellationToken>,
) -> Result<Vec<f32>, DeterministicReductionError> {
    validate_route_for_dtype(route, DType::F32)?;
    let lhs_expected = batch.checked_mul(m).and_then(|v| v.checked_mul(k)).ok_or(
        DeterministicReductionError::ShapeMismatch {
            reason: "lhs shape overflow",
        },
    )?;
    let rhs_expected = batch.checked_mul(k).and_then(|v| v.checked_mul(n)).ok_or(
        DeterministicReductionError::ShapeMismatch {
            reason: "rhs shape overflow",
        },
    )?;
    if lhs.len() != lhs_expected || rhs.len() != rhs_expected {
        return Err(DeterministicReductionError::ShapeMismatch {
            reason: "batched matmul buffer length does not match [B, M, K] / [B, K, N]",
        });
    }
    let out_len = batch.checked_mul(m).and_then(|v| v.checked_mul(n)).ok_or(
        DeterministicReductionError::ShapeMismatch {
            reason: "output shape overflow",
        },
    )?;
    let mut out = vec![0.0_f32; out_len];
    let k_tile = route.k_tile_size;
    let prec = route.accumulator_precision;

    for b in 0..batch {
        check_cancelled(cancel)?;
        let a_base = b * m * k;
        let b_base = b * k * n;
        let c_base = b * m * n;
        for i in 0..m {
            check_cancelled(cancel)?;
            let row = &lhs[a_base + i * k..a_base + (i + 1) * k];
            for j in 0..n {
                let acc = match prec {
                    AccumulatorPrecision::F64 => {
                        let mut total = 0.0_f64;
                        let mut t0 = 0usize;
                        while t0 < k {
                            let t1 = (t0 + k_tile).min(k);
                            let mut tile_acc = 0.0_f64;
                            for kk in t0..t1 {
                                let prod = f64::from(row[kk]) * f64::from(rhs[b_base + kk * n + j]);
                                tile_acc += prod;
                            }
                            total += tile_acc;
                            t0 = t1;
                        }
                        #[allow(clippy::cast_possible_truncation)]
                        let rounded = total as f32;
                        rounded
                    }
                    AccumulatorPrecision::F32 => {
                        let mut total = 0.0_f32;
                        let mut t0 = 0usize;
                        while t0 < k {
                            let t1 = (t0 + k_tile).min(k);
                            let mut tile_acc = 0.0_f32;
                            for kk in t0..t1 {
                                let prod = row[kk] * rhs[b_base + kk * n + j];
                                tile_acc += prod;
                            }
                            total += tile_acc;
                            t0 = t1;
                        }
                        total
                    }
                };
                out[c_base + i * n + j] = acc;
            }
        }
    }
    Ok(out)
}

/// Deterministic, batch-invariant 3-D `f64` batched matrix multiplication
/// `[B, M, K] @ [B, K, N] -> [B, M, N]`.
#[allow(clippy::too_many_arguments)]
pub fn deterministic_batched_matmul_f64(
    lhs: &[f64],
    rhs: &[f64],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    route: &NumericRouteSpec,
    cancel: Option<&CancellationToken>,
) -> Result<Vec<f64>, DeterministicReductionError> {
    validate_route_for_dtype(route, DType::F64)?;
    let lhs_expected = batch.checked_mul(m).and_then(|v| v.checked_mul(k)).ok_or(
        DeterministicReductionError::ShapeMismatch {
            reason: "lhs shape overflow",
        },
    )?;
    let rhs_expected = batch.checked_mul(k).and_then(|v| v.checked_mul(n)).ok_or(
        DeterministicReductionError::ShapeMismatch {
            reason: "rhs shape overflow",
        },
    )?;
    if lhs.len() != lhs_expected || rhs.len() != rhs_expected {
        return Err(DeterministicReductionError::ShapeMismatch {
            reason: "batched matmul buffer length does not match [B, M, K] / [B, K, N]",
        });
    }
    let out_len = batch.checked_mul(m).and_then(|v| v.checked_mul(n)).ok_or(
        DeterministicReductionError::ShapeMismatch {
            reason: "output shape overflow",
        },
    )?;
    let mut out = vec![0.0_f64; out_len];
    let k_tile = route.k_tile_size;

    for b in 0..batch {
        check_cancelled(cancel)?;
        let a_base = b * m * k;
        let b_base = b * k * n;
        let c_base = b * m * n;
        for i in 0..m {
            check_cancelled(cancel)?;
            let row = &lhs[a_base + i * k..a_base + (i + 1) * k];
            for j in 0..n {
                let mut total = 0.0_f64;
                let mut t0 = 0usize;
                while t0 < k {
                    let t1 = (t0 + k_tile).min(k);
                    let mut tile_acc = 0.0_f64;
                    for kk in t0..t1 {
                        let prod = row[kk] * rhs[b_base + kk * n + j];
                        tile_acc += prod;
                    }
                    total += tile_acc;
                    t0 = t1;
                }
                out[c_base + i * n + j] = total;
            }
        }
    }
    Ok(out)
}

#[inline]
fn query_kv_limit(mask_mode: AttentionMaskMode, q_idx: usize, total_seq_k: usize) -> usize {
    match mask_mode {
        AttentionMaskMode::Bidirectional => total_seq_k,
        AttentionMaskMode::Causal { query_offset } => query_offset
            .saturating_add(q_idx)
            .saturating_add(1)
            .min(total_seq_k),
    }
}

/// Core single-head deterministic `f32` attention row evaluator parameterized by
/// logical KV slice resolvers (`k_row(j)` and `v_row(j)`).
///
/// Both contiguous and paged attention call this EXACT function, guaranteeing
/// bit-for-bit parity across physical page boundaries, page sizes, and batches.
#[allow(clippy::too_many_arguments)]
fn eval_attention_head_f32<'a, FK, FV>(
    q_head: &[f32],
    seq_q: usize,
    total_seq_k: usize,
    d_k: usize,
    d_v: usize,
    scale: f64,
    mask_mode: AttentionMaskMode,
    route: &NumericRouteSpec,
    cancel: Option<&CancellationToken>,
    k_row: FK,
    v_row: FV,
    out_head: &mut [f32],
) -> Result<(), DeterministicReductionError>
where
    FK: Fn(usize) -> &'a [f32],
    FV: Fn(usize) -> &'a [f32],
{
    let k_tile = route.k_tile_size;
    let kv_tile = route.kv_tile_size;
    let prec = route.accumulator_precision;

    let mut scores_f64 = vec![0.0_f64; total_seq_k];
    let mut scores_f32 = if prec == AccumulatorPrecision::F32 {
        vec![0.0_f32; total_seq_k]
    } else {
        Vec::new()
    };
    #[allow(clippy::cast_possible_truncation)]
    let scale_f32 = scale as f32;

    let mut q_tile_start = 0usize;
    while q_tile_start < seq_q {
        check_cancelled(cancel)?;
        let q_tile_end = (q_tile_start + route.q_tile_size).min(seq_q);
        for q_idx in q_tile_start..q_tile_end {
            let q_vec = &q_head[q_idx * d_k..(q_idx + 1) * d_k];
            let out_row = &mut out_head[q_idx * d_v..(q_idx + 1) * d_v];
            let limit = query_kv_limit(mask_mode, q_idx, total_seq_k);
            if limit == 0 {
                out_row.fill(0.0);
                continue;
            }

            match prec {
                AccumulatorPrecision::F64 => {
                    let mut max_score = f64::NEG_INFINITY;
                    for (j, slot) in scores_f64.iter_mut().enumerate().take(limit) {
                        let dot = dot_tiled_f32(q_vec, k_row(j), k_tile, AccumulatorPrecision::F64);
                        let s = dot * scale;
                        *slot = s;
                        if s > max_score {
                            max_score = s;
                        }
                    }

                    // Pinned logical KV-tile softmax denominator reduction.
                    let mut total_sum = 0.0_f64;
                    let mut t0 = 0usize;
                    while t0 < limit {
                        let t1 = (t0 + kv_tile).min(limit);
                        let mut tile_sum = 0.0_f64;
                        for s in &mut scores_f64[t0..t1] {
                            let w = libm::exp(*s - max_score);
                            *s = w;
                            tile_sum += w;
                        }
                        total_sum += tile_sum;
                        t0 = t1;
                    }
                    for s in &mut scores_f64[..limit] {
                        *s /= total_sum;
                    }

                    // Pinned logical KV-tile P @ V reduction per output feature `d`.
                    for (d, out_val) in out_row.iter_mut().enumerate() {
                        let mut total = 0.0_f64;
                        let mut t0 = 0usize;
                        while t0 < limit {
                            let t1 = (t0 + kv_tile).min(limit);
                            let mut tile_acc = 0.0_f64;
                            for (j, &prob) in scores_f64[t0..t1].iter().enumerate() {
                                let v_slice = v_row(t0 + j);
                                let prod = prob * f64::from(v_slice[d]);
                                tile_acc += prod;
                            }
                            total += tile_acc;
                            t0 = t1;
                        }
                        #[allow(clippy::cast_possible_truncation)]
                        let rounded = total as f32;
                        *out_val = rounded;
                    }
                }
                AccumulatorPrecision::F32 => {
                    let mut max_score = f32::NEG_INFINITY;
                    for (j, slot) in scores_f32.iter_mut().enumerate().take(limit) {
                        #[allow(clippy::cast_possible_truncation)]
                        let dot = dot_tiled_f32(q_vec, k_row(j), k_tile, AccumulatorPrecision::F32)
                            as f32;
                        let s = dot * scale_f32;
                        *slot = s;
                        if s > max_score {
                            max_score = s;
                        }
                    }

                    let mut total_sum = 0.0_f32;
                    let mut t0 = 0usize;
                    while t0 < limit {
                        let t1 = (t0 + kv_tile).min(limit);
                        let mut tile_sum = 0.0_f32;
                        for s in &mut scores_f32[t0..t1] {
                            let w = libm::expf(*s - max_score);
                            *s = w;
                            tile_sum += w;
                        }
                        total_sum += tile_sum;
                        t0 = t1;
                    }
                    for s in &mut scores_f32[..limit] {
                        *s /= total_sum;
                    }

                    for (d, out_val) in out_row.iter_mut().enumerate() {
                        let mut total = 0.0_f32;
                        let mut t0 = 0usize;
                        while t0 < limit {
                            let t1 = (t0 + kv_tile).min(limit);
                            let mut tile_acc = 0.0_f32;
                            for (j, &prob) in scores_f32[t0..t1].iter().enumerate() {
                                let v_slice = v_row(t0 + j);
                                let prod = prob * v_slice[d];
                                tile_acc += prod;
                            }
                            total += tile_acc;
                            t0 = t1;
                        }
                        *out_val = total;
                    }
                }
            }
        }
        q_tile_start = q_tile_end;
    }
    Ok(())
}

/// Core single-head deterministic `f64` attention row evaluator parameterized by
/// logical KV slice resolvers (`k_row(j)` and `v_row(j)`).
#[allow(clippy::too_many_arguments)]
fn eval_attention_head_f64<'a, FK, FV>(
    q_head: &[f64],
    seq_q: usize,
    total_seq_k: usize,
    d_k: usize,
    d_v: usize,
    scale: f64,
    mask_mode: AttentionMaskMode,
    route: &NumericRouteSpec,
    cancel: Option<&CancellationToken>,
    k_row: FK,
    v_row: FV,
    out_head: &mut [f64],
) -> Result<(), DeterministicReductionError>
where
    FK: Fn(usize) -> &'a [f64],
    FV: Fn(usize) -> &'a [f64],
{
    let k_tile = route.k_tile_size;
    let kv_tile = route.kv_tile_size;
    let mut scores = vec![0.0_f64; total_seq_k];

    let mut q_tile_start = 0usize;
    while q_tile_start < seq_q {
        check_cancelled(cancel)?;
        let q_tile_end = (q_tile_start + route.q_tile_size).min(seq_q);
        for q_idx in q_tile_start..q_tile_end {
            let q_vec = &q_head[q_idx * d_k..(q_idx + 1) * d_k];
            let out_row = &mut out_head[q_idx * d_v..(q_idx + 1) * d_v];
            let limit = query_kv_limit(mask_mode, q_idx, total_seq_k);
            if limit == 0 {
                out_row.fill(0.0);
                continue;
            }

            let mut max_score = f64::NEG_INFINITY;
            for (j, slot) in scores.iter_mut().enumerate().take(limit) {
                let dot = dot_tiled_f64(q_vec, k_row(j), k_tile);
                let s = dot * scale;
                *slot = s;
                if s > max_score {
                    max_score = s;
                }
            }

            let mut total_sum = 0.0_f64;
            let mut t0 = 0usize;
            while t0 < limit {
                let t1 = (t0 + kv_tile).min(limit);
                let mut tile_sum = 0.0_f64;
                for s in &mut scores[t0..t1] {
                    let w = libm::exp(*s - max_score);
                    *s = w;
                    tile_sum += w;
                }
                total_sum += tile_sum;
                t0 = t1;
            }
            for s in &mut scores[..limit] {
                *s /= total_sum;
            }

            for (d, out_val) in out_row.iter_mut().enumerate() {
                let mut total = 0.0_f64;
                let mut t0 = 0usize;
                while t0 < limit {
                    let t1 = (t0 + kv_tile).min(limit);
                    let mut tile_acc = 0.0_f64;
                    for (j, &prob) in scores[t0..t1].iter().enumerate() {
                        let v_slice = v_row(t0 + j);
                        let prod = prob * v_slice[d];
                        tile_acc += prod;
                    }
                    total += tile_acc;
                    t0 = t1;
                }
                *out_val = total;
            }
        }
        q_tile_start = q_tile_end;
    }
    Ok(())
}

/// Deterministic, batch-invariant contiguous `f32` scaled dot-product attention
/// over `[B, H, seq_q, d_k]`, `[B, H, seq_k, d_k]`, `[B, H, seq_k, d_v]`.
#[allow(clippy::too_many_arguments)]
pub fn deterministic_attention_contiguous_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    batch: usize,
    num_heads: usize,
    seq_q: usize,
    seq_k: usize,
    d_k: usize,
    d_v: usize,
    scale: f64,
    mask_mode: AttentionMaskMode,
    route: &NumericRouteSpec,
    cancel: Option<&CancellationToken>,
) -> Result<Vec<f32>, DeterministicReductionError> {
    validate_route_for_dtype(route, DType::F32)?;
    let bh = batch
        .checked_mul(num_heads)
        .ok_or(DeterministicReductionError::ShapeMismatch {
            reason: "batch * num_heads overflow",
        })?;
    let q_head_len = seq_q * d_k;
    let k_head_len = seq_k * d_k;
    let v_head_len = seq_k * d_v;
    let o_head_len = seq_q * d_v;
    if q.len() != bh * q_head_len || k.len() != bh * k_head_len || v.len() != bh * v_head_len {
        return Err(DeterministicReductionError::ShapeMismatch {
            reason: "contiguous attention buffer lengths do not match [B, H, seq, dim]",
        });
    }
    let mut out = vec![0.0_f32; bh * o_head_len];
    for idx in 0..bh {
        let qh = &q[idx * q_head_len..(idx + 1) * q_head_len];
        let kh = &k[idx * k_head_len..(idx + 1) * k_head_len];
        let vh = &v[idx * v_head_len..(idx + 1) * v_head_len];
        let oh = &mut out[idx * o_head_len..(idx + 1) * o_head_len];
        eval_attention_head_f32(
            qh,
            seq_q,
            seq_k,
            d_k,
            d_v,
            scale,
            mask_mode,
            route,
            cancel,
            |j| &kh[j * d_k..(j + 1) * d_k],
            |j| &vh[j * d_v..(j + 1) * d_v],
            oh,
        )?;
    }
    Ok(out)
}

/// Deterministic, batch-invariant contiguous `f64` scaled dot-product attention
/// over `[B, H, seq_q, d_k]`, `[B, H, seq_k, d_k]`, `[B, H, seq_k, d_v]`.
#[allow(clippy::too_many_arguments)]
pub fn deterministic_attention_contiguous_f64(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    batch: usize,
    num_heads: usize,
    seq_q: usize,
    seq_k: usize,
    d_k: usize,
    d_v: usize,
    scale: f64,
    mask_mode: AttentionMaskMode,
    route: &NumericRouteSpec,
    cancel: Option<&CancellationToken>,
) -> Result<Vec<f64>, DeterministicReductionError> {
    validate_route_for_dtype(route, DType::F64)?;
    let bh = batch
        .checked_mul(num_heads)
        .ok_or(DeterministicReductionError::ShapeMismatch {
            reason: "batch * num_heads overflow",
        })?;
    let q_head_len = seq_q * d_k;
    let k_head_len = seq_k * d_k;
    let v_head_len = seq_k * d_v;
    let o_head_len = seq_q * d_v;
    if q.len() != bh * q_head_len || k.len() != bh * k_head_len || v.len() != bh * v_head_len {
        return Err(DeterministicReductionError::ShapeMismatch {
            reason: "contiguous attention buffer lengths do not match [B, H, seq, dim]",
        });
    }
    let mut out = vec![0.0_f64; bh * o_head_len];
    for idx in 0..bh {
        let qh = &q[idx * q_head_len..(idx + 1) * q_head_len];
        let kh = &k[idx * k_head_len..(idx + 1) * k_head_len];
        let vh = &v[idx * v_head_len..(idx + 1) * v_head_len];
        let oh = &mut out[idx * o_head_len..(idx + 1) * o_head_len];
        eval_attention_head_f64(
            qh,
            seq_q,
            seq_k,
            d_k,
            d_v,
            scale,
            mask_mode,
            route,
            cancel,
            |j| &kh[j * d_k..(j + 1) * d_k],
            |j| &vh[j * d_v..(j + 1) * d_v],
            oh,
        )?;
    }
    Ok(out)
}

#[derive(Clone, Copy)]
enum LogicalTokenLoc {
    SharedPage { page_idx: usize, local_tok: usize },
    PrivateContinuation { local_tok: usize },
}

fn build_paged_token_map(
    item: &PagedAttentionBatchItem<'_>,
    expected_dtype: DType,
    num_heads: usize,
    d_k: usize,
    d_v: usize,
    route: &NumericRouteSpec,
) -> Result<Vec<LogicalTokenLoc>, DeterministicReductionError> {
    let route_digest = route.route_digest();
    let mut token_map = Vec::new();
    let mut expected_start = 0usize;

    for (page_idx, &page) in item.pages.iter().enumerate() {
        let key = page.key();
        if &key.sharing_authority != item.caller_authority {
            return Err(DeterministicReductionError::AuthorityViolation {
                reason: format!(
                    "page {page_idx} belongs to tenant '{}' but caller is '{}'",
                    key.sharing_authority.tenant, item.caller_authority.tenant
                ),
            });
        }
        if key.numeric_route_digest != route_digest {
            return Err(DeterministicReductionError::InvalidRoute(
                SharedStorageError::InvalidRoute {
                    reason: "shared attention page numeric route digest does not match execution route",
                },
            ));
        }
        if page.dtype() != expected_dtype {
            return Err(DeterministicReductionError::DTypeMismatch {
                expected: expected_dtype,
                actual: page.dtype(),
            });
        }
        if page.num_heads() != num_heads || page.d_k() != d_k || page.d_v() != d_v {
            return Err(DeterministicReductionError::ShapeMismatch {
                reason: "shared attention page head/feature dimensions do not match query",
            });
        }
        if key.prefix_token_start != expected_start {
            return Err(DeterministicReductionError::PageCoverageMismatch {
                expected_start,
                actual_start: key.prefix_token_start,
            });
        }
        for local_tok in 0..page.page_tokens() {
            token_map.push(LogicalTokenLoc::SharedPage {
                page_idx,
                local_tok,
            });
        }
        expected_start = key.prefix_token_end;
    }

    if let Some(priv_state) = item.private_continuation {
        priv_state.authorize(item.caller_authority, item.caller_session_id)?;
        if priv_state.dtype() != expected_dtype {
            return Err(DeterministicReductionError::DTypeMismatch {
                expected: expected_dtype,
                actual: priv_state.dtype(),
            });
        }
        if priv_state.num_heads() != num_heads || priv_state.d_k() != d_k || priv_state.d_v() != d_v
        {
            return Err(DeterministicReductionError::ShapeMismatch {
                reason: "private continuation head/feature dimensions do not match query",
            });
        }
        if priv_state.shared_prefix_tokens() != expected_start {
            return Err(DeterministicReductionError::PageCoverageMismatch {
                expected_start,
                actual_start: priv_state.shared_prefix_tokens(),
            });
        }
        for local_tok in 0..priv_state.continuation_tokens() {
            token_map.push(LogicalTokenLoc::PrivateContinuation { local_tok });
        }
    }

    Ok(token_map)
}

/// Deterministic, page- and batch-invariant `f32` paged attention over a single
/// caller's immutable shared prefix pages + optional caller-private continuation.
#[allow(clippy::too_many_arguments)]
pub fn deterministic_attention_paged_f32(
    q: &[f32],
    item: &PagedAttentionBatchItem<'_>,
    num_heads: usize,
    seq_q: usize,
    d_k: usize,
    d_v: usize,
    scale: f64,
    mask_mode: AttentionMaskMode,
    route: &NumericRouteSpec,
    cancel: Option<&CancellationToken>,
) -> Result<Vec<f32>, DeterministicReductionError> {
    deterministic_batched_attention_paged_f32(
        q,
        std::slice::from_ref(item),
        num_heads,
        seq_q,
        d_k,
        d_v,
        scale,
        mask_mode,
        route,
        cancel,
    )
}

/// Deterministic, page- and batch-invariant `f64` paged attention over a single
/// caller's immutable shared prefix pages + optional caller-private continuation.
#[allow(clippy::too_many_arguments)]
pub fn deterministic_attention_paged_f64(
    q: &[f64],
    item: &PagedAttentionBatchItem<'_>,
    num_heads: usize,
    seq_q: usize,
    d_k: usize,
    d_v: usize,
    scale: f64,
    mask_mode: AttentionMaskMode,
    route: &NumericRouteSpec,
    cancel: Option<&CancellationToken>,
) -> Result<Vec<f64>, DeterministicReductionError> {
    deterministic_batched_attention_paged_f64(
        q,
        std::slice::from_ref(item),
        num_heads,
        seq_q,
        d_k,
        d_v,
        scale,
        mask_mode,
        route,
        cancel,
    )
}

/// Deterministic, page- and batch-invariant batched `f32` paged attention where
/// each batch slot may reference distinct page sizes, page tables, and private
/// continuation states, yet produces bit-exact outputs identical to isolated
/// contiguous attention.
#[allow(clippy::too_many_arguments)]
pub fn deterministic_batched_attention_paged_f32(
    batch_q: &[f32],
    items: &[PagedAttentionBatchItem<'_>],
    num_heads: usize,
    seq_q: usize,
    d_k: usize,
    d_v: usize,
    scale: f64,
    mask_mode: AttentionMaskMode,
    route: &NumericRouteSpec,
    cancel: Option<&CancellationToken>,
) -> Result<Vec<f32>, DeterministicReductionError> {
    validate_route_for_dtype(route, DType::F32)?;
    let batch = items.len();
    let q_item_len = num_heads * seq_q * d_k;
    let o_item_len = num_heads * seq_q * d_v;
    if batch_q.len() != batch * q_item_len {
        return Err(DeterministicReductionError::ShapeMismatch {
            reason: "batched paged attention query length does not match [B, H, seq_q, d_k]",
        });
    }
    let mut out = vec![0.0_f32; batch * o_item_len];

    for (b, item) in items.iter().enumerate() {
        check_cancelled(cancel)?;
        let token_map = build_paged_token_map(item, DType::F32, num_heads, d_k, d_v, route)?;
        let total_seq_k = token_map.len();

        let mut page_k_slices: Vec<&[f32]> = Vec::with_capacity(item.pages.len());
        let mut page_v_slices: Vec<&[f32]> = Vec::with_capacity(item.pages.len());
        for &page in item.pages {
            page_k_slices.push(
                page.keys()
                    .contiguous_values_f32()
                    .map_err(SharedStorageError::from)?,
            );
            page_v_slices.push(
                page.values()
                    .contiguous_values_f32()
                    .map_err(SharedStorageError::from)?,
            );
        }
        let priv_k: Option<&[f32]> = match item.private_continuation {
            Some(p) => Some(
                p.keys()
                    .contiguous_values_f32()
                    .map_err(SharedStorageError::from)?,
            ),
            None => None,
        };
        let priv_v: Option<&[f32]> = match item.private_continuation {
            Some(p) => Some(
                p.values()
                    .contiguous_values_f32()
                    .map_err(SharedStorageError::from)?,
            ),
            None => None,
        };
        let priv_tokens = item
            .private_continuation
            .map_or(0, PrivateContinuationState::continuation_tokens);

        let q_item = &batch_q[b * q_item_len..(b + 1) * q_item_len];
        let o_item = &mut out[b * o_item_len..(b + 1) * o_item_len];

        for h in 0..num_heads {
            let qh = &q_item[h * seq_q * d_k..(h + 1) * seq_q * d_k];
            let oh = &mut o_item[h * seq_q * d_v..(h + 1) * seq_q * d_v];
            eval_attention_head_f32(
                qh,
                seq_q,
                total_seq_k,
                d_k,
                d_v,
                scale,
                mask_mode,
                route,
                cancel,
                |j| match token_map[j] {
                    LogicalTokenLoc::SharedPage {
                        page_idx,
                        local_tok,
                    } => {
                        let pt = item.pages[page_idx].page_tokens();
                        let base = (h * pt + local_tok) * d_k;
                        &page_k_slices[page_idx][base..base + d_k]
                    }
                    LogicalTokenLoc::PrivateContinuation { local_tok } => {
                        let base = (h * priv_tokens + local_tok) * d_k;
                        &priv_k.expect("private k validated")[base..base + d_k]
                    }
                },
                |j| match token_map[j] {
                    LogicalTokenLoc::SharedPage {
                        page_idx,
                        local_tok,
                    } => {
                        let pt = item.pages[page_idx].page_tokens();
                        let base = (h * pt + local_tok) * d_v;
                        &page_v_slices[page_idx][base..base + d_v]
                    }
                    LogicalTokenLoc::PrivateContinuation { local_tok } => {
                        let base = (h * priv_tokens + local_tok) * d_v;
                        &priv_v.expect("private v validated")[base..base + d_v]
                    }
                },
                oh,
            )?;
        }
    }
    Ok(out)
}

/// Deterministic, page- and batch-invariant batched `f64` paged attention.
#[allow(clippy::too_many_arguments)]
pub fn deterministic_batched_attention_paged_f64(
    batch_q: &[f64],
    items: &[PagedAttentionBatchItem<'_>],
    num_heads: usize,
    seq_q: usize,
    d_k: usize,
    d_v: usize,
    scale: f64,
    mask_mode: AttentionMaskMode,
    route: &NumericRouteSpec,
    cancel: Option<&CancellationToken>,
) -> Result<Vec<f64>, DeterministicReductionError> {
    validate_route_for_dtype(route, DType::F64)?;
    let batch = items.len();
    let q_item_len = num_heads * seq_q * d_k;
    let o_item_len = num_heads * seq_q * d_v;
    if batch_q.len() != batch * q_item_len {
        return Err(DeterministicReductionError::ShapeMismatch {
            reason: "batched paged attention query length does not match [B, H, seq_q, d_k]",
        });
    }
    let mut out = vec![0.0_f64; batch * o_item_len];

    for (b, item) in items.iter().enumerate() {
        check_cancelled(cancel)?;
        let token_map = build_paged_token_map(item, DType::F64, num_heads, d_k, d_v, route)?;
        let total_seq_k = token_map.len();

        let mut page_k_slices: Vec<&[f64]> = Vec::with_capacity(item.pages.len());
        let mut page_v_slices: Vec<&[f64]> = Vec::with_capacity(item.pages.len());
        for &page in item.pages {
            page_k_slices.push(
                page.keys()
                    .contiguous_values()
                    .map_err(SharedStorageError::from)?,
            );
            page_v_slices.push(
                page.values()
                    .contiguous_values()
                    .map_err(SharedStorageError::from)?,
            );
        }
        let priv_k: Option<&[f64]> = match item.private_continuation {
            Some(p) => Some(
                p.keys()
                    .contiguous_values()
                    .map_err(SharedStorageError::from)?,
            ),
            None => None,
        };
        let priv_v: Option<&[f64]> = match item.private_continuation {
            Some(p) => Some(
                p.values()
                    .contiguous_values()
                    .map_err(SharedStorageError::from)?,
            ),
            None => None,
        };
        let priv_tokens = item
            .private_continuation
            .map_or(0, PrivateContinuationState::continuation_tokens);

        let q_item = &batch_q[b * q_item_len..(b + 1) * q_item_len];
        let o_item = &mut out[b * o_item_len..(b + 1) * o_item_len];

        for h in 0..num_heads {
            let qh = &q_item[h * seq_q * d_k..(h + 1) * seq_q * d_k];
            let oh = &mut o_item[h * seq_q * d_v..(h + 1) * seq_q * d_v];
            eval_attention_head_f64(
                qh,
                seq_q,
                total_seq_k,
                d_k,
                d_v,
                scale,
                mask_mode,
                route,
                cancel,
                |j| match token_map[j] {
                    LogicalTokenLoc::SharedPage {
                        page_idx,
                        local_tok,
                    } => {
                        let pt = item.pages[page_idx].page_tokens();
                        let base = (h * pt + local_tok) * d_k;
                        &page_k_slices[page_idx][base..base + d_k]
                    }
                    LogicalTokenLoc::PrivateContinuation { local_tok } => {
                        let base = (h * priv_tokens + local_tok) * d_k;
                        &priv_k.expect("private k validated")[base..base + d_k]
                    }
                },
                |j| match token_map[j] {
                    LogicalTokenLoc::SharedPage {
                        page_idx,
                        local_tok,
                    } => {
                        let pt = item.pages[page_idx].page_tokens();
                        let base = (h * pt + local_tok) * d_v;
                        &page_v_slices[page_idx][base..base + d_v]
                    }
                    LogicalTokenLoc::PrivateContinuation { local_tok } => {
                        let base = (h * priv_tokens + local_tok) * d_v;
                        &priv_v.expect("private v validated")[base..base + d_v]
                    }
                },
                oh,
            )?;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ft_core::shared_inference::{
        GenerationId, ModelId, PoolBudget, SharedInferencePool, SharedPrefixKey, sha256_bytes,
    };
    use ft_core::{DenseTensor, Device};

    fn det_f32_vec(len: usize, seed: u64) -> Vec<f32> {
        let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        (0..len)
            .map(|_| {
                x ^= x >> 12;
                x ^= x << 25;
                x ^= x >> 27;
                let v = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
                // Non-power-of-two fractional values that expose any reduction-order drift.
                #[allow(clippy::cast_precision_loss)]
                let f = ((v >> 40) as i32 as f32) / 4_000_000.0_f32 - 2.0_f32;
                f
            })
            .collect()
    }

    #[test]
    fn matmul_f32_is_bit_exact_between_isolated_and_adversarial_batch() {
        let route = NumericRouteSpec::f32_accum_f64(7, 4, 5);
        let (m, k, n) = (6, 19, 8);
        let a0 = det_f32_vec(m * k, 11);
        let b0 = det_f32_vec(k * n, 22);
        let iso = deterministic_matmul_f32(&a0, &b0, m, k, n, &route, None).unwrap();

        // Batch of 4 where item 2 is our target and neighbors hold extreme / NaN / alternating magnitudes.
        let mut batch_a = Vec::with_capacity(4 * m * k);
        let mut batch_b = Vec::with_capacity(4 * k * n);
        batch_a.extend(vec![1e12_f32; m * k]);
        batch_b.extend(vec![-1e12_f32; k * n]);
        batch_a.extend(vec![f32::NAN; m * k]);
        batch_b.extend(vec![f32::INFINITY; k * n]);
        batch_a.extend_from_slice(&a0);
        batch_b.extend_from_slice(&b0);
        batch_a.extend(det_f32_vec(m * k, 99));
        batch_b.extend(det_f32_vec(k * n, 100));

        let batched =
            deterministic_batched_matmul_f32(&batch_a, &batch_b, 4, m, k, n, &route, None).unwrap();
        let target_slice = &batched[2 * m * n..3 * m * n];
        assert_eq!(first_bit_divergence_f32(&iso, target_slice), None);
    }

    #[test]
    fn contiguous_and_ragged_paged_attention_are_bit_exact_across_page_sizes() {
        let route = NumericRouteSpec::f32_accum_f64(5, 3, 6);
        let (num_heads, seq_q, seq_k, d_k, d_v) = (2, 5, 17, 11, 9);
        let q = det_f32_vec(num_heads * seq_q * d_k, 101);
        let k = det_f32_vec(num_heads * seq_k * d_k, 202);
        let v = det_f32_vec(num_heads * seq_k * d_v, 303);
        let scale = 1.0_f64 / (d_k as f64).sqrt();

        let contiguous = deterministic_attention_contiguous_f32(
            &q,
            &k,
            &v,
            1,
            num_heads,
            seq_q,
            seq_k,
            d_k,
            d_v,
            scale,
            AttentionMaskMode::Bidirectional,
            &route,
            None,
        )
        .unwrap();

        let auth = SharingAuthority::new("tenant-u", "infer", "cap-a");
        let model = ModelId::new("g4-enc", sha256_bytes(b"w"));

        // Compare against uniform page sizes AND a ragged partition that intentionally
        // misaligns with `kv_tile_size = 6`.
        let partitions: &[&[usize]] = &[
            &[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            &[4, 4, 4, 4, 1],
            &[3, 5, 2, 7],
            &[17],
        ];
        for partition in partitions {
            let pool = SharedInferencePool::new(PoolBudget::new(1 << 20, 64));
            let mut leases = Vec::new();
            let mut offset = 0usize;
            for (pidx, &ptoks) in partition.iter().enumerate() {
                let mut pk = Vec::with_capacity(num_heads * ptoks * d_k);
                let mut pv = Vec::with_capacity(num_heads * ptoks * d_v);
                for h in 0..num_heads {
                    for t in 0..ptoks {
                        let g = offset + t;
                        let kbase = (h * seq_k + g) * d_k;
                        let vbase = (h * seq_k + g) * d_v;
                        pk.extend_from_slice(&k[kbase..kbase + d_k]);
                        pv.extend_from_slice(&v[vbase..vbase + d_v]);
                    }
                }
                let key = SharedPrefixKey::for_attention_page(
                    sha256_bytes(format!("p-{pidx}-{ptoks}").as_bytes()),
                    model.clone(),
                    auth.clone(),
                    GenerationId(1),
                    &route,
                    pidx as u32,
                    offset,
                    offset + ptoks,
                );
                let lease = pool
                    .publish_attention_page(
                        key,
                        DenseTensor::from_contiguous_values_f32(
                            pk,
                            vec![num_heads, ptoks, d_k],
                            Device::Cpu,
                        )
                        .unwrap(),
                        DenseTensor::from_contiguous_values_f32(
                            pv,
                            vec![num_heads, ptoks, d_v],
                            Device::Cpu,
                        )
                        .unwrap(),
                        None,
                    )
                    .unwrap();
                leases.push(lease);
                offset += ptoks;
            }
            let page_refs: Vec<&ImmutableAttentionPage> = leases
                .iter()
                .map(|l| l.as_attention_page().unwrap())
                .collect();
            let item = PagedAttentionBatchItem {
                pages: &page_refs,
                private_continuation: None,
                caller_authority: &auth,
                caller_session_id: 7,
            };
            let paged = deterministic_attention_paged_f32(
                &q,
                &item,
                num_heads,
                seq_q,
                d_k,
                d_v,
                scale,
                AttentionMaskMode::Bidirectional,
                &route,
                None,
            )
            .unwrap();
            assert_eq!(
                first_bit_divergence_f32(&contiguous, &paged),
                None,
                "partition {partition:?} diverged from contiguous"
            );
        }
    }
}
