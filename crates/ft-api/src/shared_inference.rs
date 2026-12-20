//! Public FrankenTorch UCR-38 surface: deterministic batch- and page-invariant
//! reductions, versioned immutable encoder-state / attention-page storage,
//! typed prefix keys, private continuation isolation, explicit allocation
//! accounting, cooperative cancellation, and completion fences.

#![forbid(unsafe_code)]

use ft_autograd::{AutogradError, TensorNodeId};
use ft_core::{DType, DenseTensor, DenseTensorError, Device};
use ft_dispatch::{DispatchError, DispatchKeyError};

pub use ft_core::shared_inference::{
    AccumulatorPrecision, CancellationToken, ContentDigest, ExpImplementation, FenceId,
    FenceResolution, GenerationId, ImmutableAttentionPage, ImmutableEncoderState, LookupMissReason,
    ModelId, NumericRouteSpec, PhysicalSlotId, PoolAccounting, PoolBudget, PoolTraceEvent,
    PrivateContinuationState, ReductionOrder, ResetSummary, RoundingMode,
    SHARED_INFERENCE_INTERFACE_VERSION, Sha256Hasher, SharedInferencePool, SharedPrefixKey,
    SharedStateKind, SharedStateLease, SharedStatePayload, SharedStorageError, SharingAuthority,
    SlotLifecycleState, SlotSnapshot, sha256_bytes, sha256_dense_tensor, sha256_f32_bits,
    sha256_f64_bits,
};
pub use ft_kernel_cpu::deterministic_reduction::{
    AttentionMaskMode, BitDivergence, DeterministicReductionError, PagedAttentionBatchItem,
    deterministic_attention_contiguous_f32, deterministic_attention_contiguous_f64,
    deterministic_attention_paged_f32, deterministic_attention_paged_f64,
    deterministic_batched_attention_paged_f32, deterministic_batched_attention_paged_f64,
    deterministic_batched_matmul_f32, deterministic_batched_matmul_f64, deterministic_matmul_f32,
    deterministic_matmul_f64, first_bit_divergence_f32, first_bit_divergence_f64,
};

use crate::FrankenTorchSession;

/// Result of looking up or computing-and-publishing a shared G4 encoder state.
#[derive(Debug)]
pub struct SharedEncoderLookupResult {
    /// Active RAII lease pinning the immutable shared encoder state in the pool.
    pub lease: SharedStateLease,
    /// `true` iff served from an existing live entry without recomputing.
    pub cache_hit: bool,
    /// If `cache_hit == false`, the exact miss reason observed prior to publish.
    pub prior_miss_reason: Option<LookupMissReason>,
}

fn map_det_err(err: DeterministicReductionError) -> AutogradError {
    match err {
        DeterministicReductionError::DTypeMismatch { actual, .. } => {
            AutogradError::DenseTensor(DenseTensorError::UnsupportedDType(actual))
        }
        DeterministicReductionError::Storage(SharedStorageError::DenseTensor(e)) => {
            AutogradError::DenseTensor(e)
        }
        DeterministicReductionError::Cancelled => {
            AutogradError::Dispatch(DispatchError::Key(DispatchKeyError::IncompatibleSet {
                reason: "deterministic reduction cancelled cooperatively",
            }))
        }
        DeterministicReductionError::InvalidRoute(_) => {
            AutogradError::Dispatch(DispatchError::Key(DispatchKeyError::IncompatibleSet {
                reason: "invalid deterministic numeric route",
            }))
        }
        DeterministicReductionError::ShapeMismatch { reason } => {
            AutogradError::Dispatch(DispatchError::Key(DispatchKeyError::IncompatibleSet {
                reason,
            }))
        }
        DeterministicReductionError::AuthorityViolation { .. } => {
            AutogradError::Dispatch(DispatchError::Key(DispatchKeyError::IncompatibleSet {
                reason: "shared inference authority or private continuation isolation violation",
            }))
        }
        DeterministicReductionError::PageCoverageMismatch { .. } => {
            AutogradError::Dispatch(DispatchError::Key(DispatchKeyError::IncompatibleSet {
                reason: "paged attention prefix token coverage discontinuity",
            }))
        }
        DeterministicReductionError::Storage(_) => {
            AutogradError::Dispatch(DispatchError::Key(DispatchKeyError::IncompatibleSet {
                reason: "shared inference storage constraint violation",
            }))
        }
    }
}

impl FrankenTorchSession {
    /// Batch-invariant deterministic 2-D or 3-D batched matrix multiplication
    /// pinned to `route`'s logical `k_tile_size`, accumulator precision, and
    /// IEEE rounding order.
    ///
    /// Output is a detached inference leaf (`requires_grad = false`) sharing
    /// the input dtype (`F32` or `F64`).
    pub fn tensor_deterministic_matmul(
        &mut self,
        lhs: TensorNodeId,
        rhs: TensorNodeId,
        route: &NumericRouteSpec,
        cancel: Option<&CancellationToken>,
    ) -> Result<TensorNodeId, AutogradError> {
        let lhs_t = self.tensor_tape.compact_tensor(lhs)?;
        let rhs_t = self.tensor_tape.compact_tensor(rhs)?;
        let dtype = lhs_t.meta().dtype();
        if rhs_t.meta().dtype() != dtype {
            return Err(AutogradError::DenseTensor(
                DenseTensorError::UnsupportedDType(rhs_t.meta().dtype()),
            ));
        }
        let ls = lhs_t.meta().shape();
        let rs = rhs_t.meta().shape();
        let (batch, m, k, n, out_shape) = match (ls, rs) {
            ([m, k], [rk, n]) if k == rk => (1usize, *m, *k, *n, vec![*m, *n]),
            ([b, m, k], [rb, rk, n]) if b == rb && k == rk => (*b, *m, *k, *n, vec![*b, *m, *n]),
            _ => {
                return Err(AutogradError::Dispatch(DispatchError::Key(
                    DispatchKeyError::IncompatibleSet {
                        reason: "deterministic_matmul expects [M, K] @ [K, N] or [B, M, K] @ [B, K, N]",
                    },
                )));
            }
        };

        match dtype {
            DType::F32 => {
                let out = deterministic_batched_matmul_f32(
                    lhs_t.contiguous_values_f32()?,
                    rhs_t.contiguous_values_f32()?,
                    batch,
                    m,
                    k,
                    n,
                    route,
                    cancel,
                )
                .map_err(map_det_err)?;
                self.tensor_variable_f32(out, out_shape, false)
            }
            DType::F64 => {
                let out = deterministic_batched_matmul_f64(
                    lhs_t.contiguous_values()?,
                    rhs_t.contiguous_values()?,
                    batch,
                    m,
                    k,
                    n,
                    route,
                    cancel,
                )
                .map_err(map_det_err)?;
                self.tensor_variable(out, out_shape, false)
            }
            other => Err(AutogradError::DenseTensor(
                DenseTensorError::UnsupportedDType(other),
            )),
        }
    }

    /// Batch- and page-invariant deterministic contiguous scaled dot-product
    /// attention over 4-D `[B, H, seq, dim]` tensors pinned to `route`.
    #[allow(clippy::too_many_arguments)]
    pub fn tensor_deterministic_attention_contiguous(
        &mut self,
        q: TensorNodeId,
        k: TensorNodeId,
        v: TensorNodeId,
        scale: f64,
        mask_mode: AttentionMaskMode,
        route: &NumericRouteSpec,
        cancel: Option<&CancellationToken>,
    ) -> Result<TensorNodeId, AutogradError> {
        let qt = self.tensor_tape.compact_tensor(q)?;
        let kt = self.tensor_tape.compact_tensor(k)?;
        let vt = self.tensor_tape.compact_tensor(v)?;
        let dtype = qt.meta().dtype();
        if kt.meta().dtype() != dtype || vt.meta().dtype() != dtype {
            return Err(AutogradError::DenseTensor(
                DenseTensorError::UnsupportedDType(kt.meta().dtype()),
            ));
        }
        let qs = qt.meta().shape();
        let ks = kt.meta().shape();
        let vs = vt.meta().shape();
        let ([b, h, seq_q, d_k], [kb, kh, seq_k, kd_k], [vb, vh, vseq_k, d_v]) = (qs, ks, vs)
        else {
            return Err(AutogradError::Dispatch(DispatchError::Key(
                DispatchKeyError::IncompatibleSet {
                    reason: "deterministic_attention_contiguous expects 4-D [B, H, seq, dim] tensors",
                },
            )));
        };
        if b != kb || b != vb || h != kh || h != vh || seq_k != vseq_k || d_k != kd_k {
            return Err(AutogradError::Dispatch(DispatchError::Key(
                DispatchKeyError::IncompatibleSet {
                    reason: "deterministic_attention_contiguous Q/K/V shape mismatch",
                },
            )));
        }
        let out_shape = vec![*b, *h, *seq_q, *d_v];
        match dtype {
            DType::F32 => {
                let out = deterministic_attention_contiguous_f32(
                    qt.contiguous_values_f32()?,
                    kt.contiguous_values_f32()?,
                    vt.contiguous_values_f32()?,
                    *b,
                    *h,
                    *seq_q,
                    *seq_k,
                    *d_k,
                    *d_v,
                    scale,
                    mask_mode,
                    route,
                    cancel,
                )
                .map_err(map_det_err)?;
                self.tensor_variable_f32(out, out_shape, false)
            }
            DType::F64 => {
                let out = deterministic_attention_contiguous_f64(
                    qt.contiguous_values()?,
                    kt.contiguous_values()?,
                    vt.contiguous_values()?,
                    *b,
                    *h,
                    *seq_q,
                    *seq_k,
                    *d_k,
                    *d_v,
                    scale,
                    mask_mode,
                    route,
                    cancel,
                )
                .map_err(map_det_err)?;
                self.tensor_variable(out, out_shape, false)
            }
            other => Err(AutogradError::DenseTensor(
                DenseTensorError::UnsupportedDType(other),
            )),
        }
    }

    /// Batch- and page-invariant deterministic paged attention over 4-D query
    /// `[B, H, seq_q, d_k]` and per-batch immutable shared KV pages plus
    /// optional caller-private continuations.
    #[allow(clippy::too_many_arguments)]
    pub fn tensor_deterministic_attention_paged(
        &mut self,
        q: TensorNodeId,
        items: &[PagedAttentionBatchItem<'_>],
        d_v: usize,
        scale: f64,
        mask_mode: AttentionMaskMode,
        route: &NumericRouteSpec,
        cancel: Option<&CancellationToken>,
    ) -> Result<TensorNodeId, AutogradError> {
        let qt = self.tensor_tape.compact_tensor(q)?;
        let dtype = qt.meta().dtype();
        let [b, h, seq_q, d_k] = qt.meta().shape() else {
            return Err(AutogradError::Dispatch(DispatchError::Key(
                DispatchKeyError::IncompatibleSet {
                    reason: "deterministic_attention_paged expects 4-D query [B, H, seq_q, d_k]",
                },
            )));
        };
        if *b != items.len() {
            return Err(AutogradError::Dispatch(DispatchError::Key(
                DispatchKeyError::IncompatibleSet {
                    reason: "deterministic_attention_paged batch size must match items.len()",
                },
            )));
        }
        let out_shape = vec![*b, *h, *seq_q, d_v];
        match dtype {
            DType::F32 => {
                let out = deterministic_batched_attention_paged_f32(
                    qt.contiguous_values_f32()?,
                    items,
                    *h,
                    *seq_q,
                    *d_k,
                    d_v,
                    scale,
                    mask_mode,
                    route,
                    cancel,
                )
                .map_err(map_det_err)?;
                self.tensor_variable_f32(out, out_shape, false)
            }
            DType::F64 => {
                let out = deterministic_batched_attention_paged_f64(
                    qt.contiguous_values()?,
                    items,
                    *h,
                    *seq_q,
                    *d_k,
                    d_v,
                    scale,
                    mask_mode,
                    route,
                    cancel,
                )
                .map_err(map_det_err)?;
                self.tensor_variable(out, out_shape, false)
            }
            other => Err(AutogradError::DenseTensor(
                DenseTensorError::UnsupportedDType(other),
            )),
        }
    }

    /// G4 shared encoder helper: look up an immutable encoder hidden state in
    /// `pool` by `key`; on miss, compute deterministic tiled projection
    /// `input @ weights` under `route` and publish the immutable result into
    /// `pool` with full budget and cooperative cancellation enforcement.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_or_reuse_shared_state(
        &mut self,
        pool: &SharedInferencePool,
        key: SharedPrefixKey,
        input: TensorNodeId,
        weights: TensorNodeId,
        route: &NumericRouteSpec,
        cancel: Option<&CancellationToken>,
    ) -> Result<SharedEncoderLookupResult, SharedStorageError> {
        match pool.lookup(&key) {
            Ok(lease) => Ok(SharedEncoderLookupResult {
                lease,
                cache_hit: true,
                prior_miss_reason: None,
            }),
            Err(miss_reason) => {
                if let Some(tok) = cancel {
                    tok.check()?;
                }
                let out_node = self
                    .tensor_deterministic_matmul(input, weights, route, cancel)
                    .map_err(|_| {
                        if cancel.is_some_and(CancellationToken::is_cancelled) {
                            SharedStorageError::Cancelled
                        } else {
                            SharedStorageError::InvalidPayload {
                                reason: "encoder deterministic projection failed",
                            }
                        }
                    })?;
                let snapshot = self.tensor_snapshot(out_node).map_err(|_| {
                    SharedStorageError::InvalidPayload {
                        reason: "failed to snapshot computed encoder hidden state",
                    }
                })?;
                let lease = pool.publish_encoder_state(key, snapshot, cancel)?;
                Ok(SharedEncoderLookupResult {
                    lease,
                    cache_hit: false,
                    prior_miss_reason: Some(miss_reason),
                })
            }
        }
    }
}

/// Helper to construct a compact contiguous `DenseTensor` from an `f32` slice
/// for publishing into [`SharedInferencePool`] or [`PrivateContinuationState`].
pub fn dense_tensor_from_f32(
    values: Vec<f32>,
    shape: Vec<usize>,
) -> Result<DenseTensor, DenseTensorError> {
    DenseTensor::from_contiguous_values_f32(values, shape, Device::Cpu)
}

/// Helper to construct a compact contiguous `DenseTensor` from an `f64` slice
/// for publishing into [`SharedInferencePool`] or [`PrivateContinuationState`].
pub fn dense_tensor_from_f64(
    values: Vec<f64>,
    shape: Vec<usize>,
) -> Result<DenseTensor, DenseTensorError> {
    DenseTensor::from_contiguous_values(values, shape, Device::Cpu)
}
