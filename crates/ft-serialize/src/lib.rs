#![forbid(unsafe_code)]

use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::fmt;
use std::hash::Hasher;

use asupersync::raptorq::decoder::{InactivationDecoder, ReceivedSymbol};
use asupersync::raptorq::systematic::SystematicEncoder;
use asupersync::types::ObjectId;
use asupersync::util::DetHasher;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const CHECKPOINT_SCHEMA_VERSION: u32 = 1;
pub const RAPTORQ_SIDECAR_SCHEMA_VERSION: u32 = 1;
const MAX_CHECKPOINT_PAYLOAD_BYTES: usize = 1_048_576;

/// Cap on the user-supplied `repair_symbols` input to
/// `generate_raptorq_sidecar`. asupersync's `emit_repair`
/// preallocates `Vec::with_capacity(count)` and uses
/// `u32::try_from(i).expect(...)` inside its loop, so an unbounded
/// `usize` (e.g. via `--repair-symbols 4294967296` on the CLI) can
/// trigger an OOM allocation or a `repair count exceeds u32` panic.
/// 1024 is well above realistic usage (the CLI default is 4 and
/// existing fallback budgets only reach 128).
pub const MAX_RAPTORQ_REPAIR_SYMBOLS: usize = 1024;

/// Hard cap on the *computed* repair count actually passed to
/// asupersync. The user-supplied value may be combined with the
/// k_prime padding (`min_repair_symbols`) and an 8-symbol headroom
/// before reaching the encoder; the hard cap catches pathological
/// payloads where `min_repair_symbols` alone is enormous (the RFC
/// 6330 maximum k_prime is 56403). 65 536 is comfortably below any
/// memory or u32 boundary while still leaving room for realistic
/// padding.
const RAPTORQ_REPAIR_COUNT_HARD_CAP: usize = 65_536;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnapshotEntry {
    pub node_id: usize,
    pub value: f64,
    pub grad: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckpointMode {
    Strict,
    Hardened,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeMode {
    Strict,
    Hardened,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointEnvelope {
    pub schema_version: u32,
    pub mode: CheckpointMode,
    pub entries: Vec<SnapshotEntry>,
    pub source_hash: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RepairSymbolRecord {
    pub esi: u32,
    pub degree: usize,
    pub bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RaptorQSidecar {
    pub schema_version: u32,
    pub source_hash: String,
    pub symbol_size: usize,
    pub source_symbol_count: usize,
    pub repair_symbol_count: usize,
    pub constraints_symbol_count: usize,
    pub seed: u64,
    pub object_id_high: u64,
    pub object_id_low: u64,
    pub repair_manifest: Vec<RepairSymbolRecord>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecodeProofArtifact {
    pub schema_version: u8,
    pub source_hash: String,
    pub proof_hash: u64,
    pub proof_hash_hex: String,
    pub received_symbol_count: usize,
    pub recovered_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SerializeError {
    InvalidJson { diagnostic: String },
    UnknownField { field: String },
    VersionMismatch { expected: u32, found: u32 },
    ChecksumMismatch { expected: String, found: String },
    IncompatiblePayload { reason: String },
    RaptorQFailure { reason: String },
}

impl fmt::Display for SerializeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidJson { diagnostic } => write!(f, "invalid json: {diagnostic}"),
            Self::UnknownField { field } => write!(f, "unknown field '{field}'"),
            Self::VersionMismatch { expected, found } => {
                write!(
                    f,
                    "schema version mismatch: expected={expected} found={found}"
                )
            }
            Self::ChecksumMismatch { expected, found } => {
                write!(f, "checksum mismatch: expected={expected} found={found}")
            }
            Self::IncompatiblePayload { reason } => write!(f, "incompatible payload: {reason}"),
            Self::RaptorQFailure { reason } => write!(f, "raptorq failure: {reason}"),
        }
    }
}

impl std::error::Error for SerializeError {}

pub fn encode_checkpoint(
    entries: &[SnapshotEntry],
    mode: CheckpointMode,
) -> Result<String, SerializeError> {
    validate_checkpoint_entries_representable(entries)?;
    let normalized_entries = normalize_entries(entries);
    let source_hash = checkpoint_hash(CHECKPOINT_SCHEMA_VERSION, mode, &normalized_entries);

    let envelope = CheckpointEnvelope {
        schema_version: CHECKPOINT_SCHEMA_VERSION,
        mode,
        entries: normalized_entries,
        source_hash,
    };

    serde_json::to_string(&envelope).map_err(|error| SerializeError::IncompatiblePayload {
        reason: format!("checkpoint encoding failed: {error}"),
    })
}

pub fn decode_checkpoint(
    input: &str,
    mode: DecodeMode,
) -> Result<CheckpointEnvelope, SerializeError> {
    validate_payload_size(input)?;
    match mode {
        DecodeMode::Strict => decode_checkpoint_strict(input),
        DecodeMode::Hardened => decode_checkpoint_hardened(input),
    }
}

pub fn encode_snapshot(entries: &[SnapshotEntry]) -> Result<String, SerializeError> {
    encode_checkpoint(entries, CheckpointMode::Strict)
}

pub fn decode_snapshot(input: &str) -> Result<Vec<SnapshotEntry>, SerializeError> {
    let envelope = decode_checkpoint(input, DecodeMode::Strict)?;
    Ok(envelope.entries)
}

pub fn generate_raptorq_sidecar(
    payload: &str,
    repair_symbols: usize,
) -> Result<(RaptorQSidecar, DecodeProofArtifact), SerializeError> {
    // Reject excessive `repair_symbols` up-front. asupersync's
    // emit_repair preallocates a Vec::with_capacity(count) and uses
    // u32::try_from(i).expect(...) inside its loop, so values above
    // u32::MAX panic and values just below cause unbounded
    // allocation. Cap at MAX_RAPTORQ_REPAIR_SYMBOLS — well above
    // realistic usage (CLI default is 4, existing fallback budgets
    // reach 128) and far below any failure boundary.
    if repair_symbols > MAX_RAPTORQ_REPAIR_SYMBOLS {
        return Err(SerializeError::IncompatiblePayload {
            reason: format!(
                "repair_symbols={repair_symbols} exceeds max of {MAX_RAPTORQ_REPAIR_SYMBOLS}"
            ),
        });
    }

    let payload_bytes = payload.as_bytes();
    let symbol_size = recommended_symbol_size(payload_bytes.len());
    let source_symbols = split_source_symbols(payload_bytes, symbol_size);
    let source_symbol_count = source_symbols.len();
    let seed = 0x4654_5f52_4150_5451;

    let decoder = InactivationDecoder::new(source_symbol_count, symbol_size, seed);
    let params = decoder.params();
    let min_repair_symbols = params.k_prime.saturating_sub(source_symbol_count);
    // Keep a small deterministic headroom so decode can try alternative symbol mixes
    // when the first linear system is singular.
    let repair_count = repair_symbols
        .max(1)
        .max(min_repair_symbols)
        .saturating_add(8);
    if repair_count > RAPTORQ_REPAIR_COUNT_HARD_CAP {
        // Even a small user-supplied repair_symbols can compute to a
        // huge repair_count if min_repair_symbols (k_prime padding)
        // is large enough on its own. Refuse loudly rather than
        // silently capping below the count the encoder needs.
        return Err(SerializeError::IncompatiblePayload {
            reason: format!(
                "computed repair_count={repair_count} exceeds hard cap of {RAPTORQ_REPAIR_COUNT_HARD_CAP} \
                 (min_repair_symbols={min_repair_symbols} from k_prime={} - source_symbol_count={source_symbol_count})",
                params.k_prime
            ),
        });
    }

    let mut encoder =
        SystematicEncoder::new(&source_symbols, symbol_size, seed).ok_or_else(|| {
            SerializeError::RaptorQFailure {
                reason: "failed to initialize systematic encoder".to_string(),
            }
        })?;

    let systematic = encoder.emit_systematic();
    let repair = encoder.emit_repair(repair_count);
    let constraints = decoder.constraint_symbols();
    let source_received: Vec<ReceivedSymbol> = systematic
        .iter()
        .map(|symbol| ReceivedSymbol::source(symbol.esi, symbol.data.clone()))
        .collect();
    let mut repair_received = Vec::with_capacity(repair.len());
    for symbol in &repair {
        let (columns, coefficients) = decoder.repair_equation(symbol.esi).map_err(|error| {
            SerializeError::RaptorQFailure {
                reason: format!(
                    "failed to derive repair equation for repair esi {}: {error:?}",
                    symbol.esi
                ),
            }
        })?;
        repair_received.push(ReceivedSymbol::repair(
            symbol.esi,
            columns,
            coefficients,
            symbol.data.clone(),
        ));
    }

    let payload_hash = hash_bytes(payload_bytes);
    let object_id = ObjectId::new(0x4654_5f43_4b50_545f, 0x4455_5241_4249_4c45);
    let min_required = decoder.params().l;

    let mut candidates: Vec<Vec<ReceivedSymbol>> = Vec::new();

    let mut min_required_candidate = constraints.clone();
    min_required_candidate.extend(source_received.clone());
    min_required_candidate.extend(repair_received.iter().take(min_repair_symbols).cloned());
    candidates.push(min_required_candidate);

    let max_swaps = source_received
        .len()
        .min(repair_received.len().saturating_sub(min_repair_symbols))
        .min(16);
    for swap in 1..=max_swaps {
        let mut swapped = constraints.clone();
        swapped.extend(source_received.iter().skip(swap).cloned());
        swapped.extend(
            repair_received
                .iter()
                .take(min_repair_symbols + swap)
                .cloned(),
        );
        candidates.push(swapped);
    }

    if repair_received.len() > min_repair_symbols {
        let mut tail_repairs = constraints.clone();
        tail_repairs.extend(source_received.iter().cloned());
        tail_repairs.extend(
            repair_received
                .iter()
                .rev()
                .take(min_repair_symbols)
                .cloned(),
        );
        candidates.push(tail_repairs);
    }

    let mut all_symbols = constraints.clone();
    all_symbols.extend(source_received);
    all_symbols.extend(repair_received);
    candidates.push(all_symbols);

    let mut selected_received = None;
    let mut selected_decoded = None;
    let mut last_error = String::from("no decode candidates attempted");

    for candidate in candidates {
        if candidate.len() < min_required {
            continue;
        }
        match decoder.decode_with_proof(candidate.as_slice(), object_id, 0) {
            Ok(decoded) => {
                selected_received = Some(candidate);
                selected_decoded = Some(decoded);
                break;
            }
            Err((error, _proof)) => {
                last_error = format!("{error:?}");
            }
        }
    }

    let received = selected_received.ok_or_else(|| SerializeError::RaptorQFailure {
        reason: format!("decode_with_proof failed for all candidates: {last_error}"),
    })?;
    let decoded = selected_decoded.ok_or_else(|| SerializeError::RaptorQFailure {
        reason: "decode_with_proof returned no decoded proof".to_string(),
    })?;

    let mut recovered = Vec::new();
    for source_symbol in &decoded.result.source {
        recovered.extend_from_slice(source_symbol);
    }
    recovered.truncate(payload_bytes.len());

    if recovered != payload_bytes {
        return Err(SerializeError::RaptorQFailure {
            reason: "decoded payload failed deterministic recovery check".to_string(),
        });
    }

    let proof_hash_full = decoded.proof.content_hash();
    let [b0, b1, b2, b3, b4, b5, b6, b7, ..] = *proof_hash_full.as_bytes();
    let proof_hash = u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]);

    let sidecar = RaptorQSidecar {
        schema_version: RAPTORQ_SIDECAR_SCHEMA_VERSION,
        source_hash: payload_hash.clone(),
        symbol_size,
        source_symbol_count,
        repair_symbol_count: repair.len(),
        constraints_symbol_count: constraints.len(),
        seed,
        object_id_high: object_id.high(),
        object_id_low: object_id.low(),
        repair_manifest: repair
            .iter()
            .map(|symbol| RepairSymbolRecord {
                esi: symbol.esi,
                degree: symbol.degree,
                bytes: symbol.data.len(),
            })
            .collect(),
    };

    let proof = DecodeProofArtifact {
        schema_version: 1,
        source_hash: payload_hash,
        proof_hash,
        proof_hash_hex: format!("det64:{proof_hash:016x}"),
        received_symbol_count: received.len(),
        recovered_bytes: recovered.len(),
    };

    Ok((sidecar, proof))
}

fn decode_checkpoint_strict(input: &str) -> Result<CheckpointEnvelope, SerializeError> {
    let mut envelope: CheckpointEnvelope = serde_json::from_str(input).map_err(|error| {
        if let Some(field) = extract_unknown_field(error.to_string().as_str()) {
            SerializeError::UnknownField { field }
        } else {
            SerializeError::InvalidJson {
                diagnostic: bounded(error.to_string().as_str(), 200),
            }
        }
    })?;
    validate_checkpoint(&envelope)?;
    envelope.entries = normalize_entries(envelope.entries.as_slice());
    Ok(envelope)
}

fn decode_checkpoint_hardened(input: &str) -> Result<CheckpointEnvelope, SerializeError> {
    let raw: Value = serde_json::from_str(input).map_err(|error| SerializeError::InvalidJson {
        diagnostic: bounded(
            format!(
                "{error}; payload_prefix={} ",
                bounded(input.replace('\n', " ").as_str(), 96)
            )
            .as_str(),
            220,
        ),
    })?;

    let obj = raw
        .as_object()
        .ok_or_else(|| SerializeError::IncompatiblePayload {
            reason: "top-level checkpoint payload must be a JSON object".to_string(),
        })?;

    let allowed: BTreeSet<&str> =
        BTreeSet::from(["schema_version", "mode", "entries", "source_hash"]);
    for key in obj.keys() {
        if !allowed.contains(key.as_str()) {
            return Err(SerializeError::UnknownField { field: key.clone() });
        }
    }

    let mut envelope: CheckpointEnvelope =
        serde_json::from_value(raw).map_err(|error| SerializeError::IncompatiblePayload {
            reason: bounded(error.to_string().as_str(), 200),
        })?;

    validate_checkpoint(&envelope)?;
    envelope.entries = normalize_entries(envelope.entries.as_slice());
    Ok(envelope)
}

fn validate_payload_size(input: &str) -> Result<(), SerializeError> {
    let actual = input.len();
    if actual > MAX_CHECKPOINT_PAYLOAD_BYTES {
        return Err(SerializeError::IncompatiblePayload {
            reason: format!(
                "checkpoint payload exceeds max bytes: actual={actual} max={MAX_CHECKPOINT_PAYLOAD_BYTES}"
            ),
        });
    }
    Ok(())
}

fn validate_checkpoint(envelope: &CheckpointEnvelope) -> Result<(), SerializeError> {
    if envelope.schema_version != CHECKPOINT_SCHEMA_VERSION {
        return Err(SerializeError::VersionMismatch {
            expected: CHECKPOINT_SCHEMA_VERSION,
            found: envelope.schema_version,
        });
    }

    let normalized_entries = normalize_entries(&envelope.entries);
    let expected = checkpoint_hash(
        envelope.schema_version,
        envelope.mode,
        normalized_entries.as_slice(),
    );
    if envelope.source_hash != expected {
        return Err(SerializeError::ChecksumMismatch {
            expected,
            found: envelope.source_hash.clone(),
        });
    }

    Ok(())
}

fn validate_checkpoint_entries_representable(
    entries: &[SnapshotEntry],
) -> Result<(), SerializeError> {
    for entry in entries {
        if !entry.value.is_finite() {
            return Err(SerializeError::IncompatiblePayload {
                reason: format!(
                    "checkpoint entry contains non-finite value: node_id={} field=value",
                    entry.node_id
                ),
            });
        }
        if let Some(grad) = entry.grad
            && !grad.is_finite()
        {
            return Err(SerializeError::IncompatiblePayload {
                reason: format!(
                    "checkpoint entry contains non-finite value: node_id={} field=grad",
                    entry.node_id
                ),
            });
        }
    }
    Ok(())
}

fn normalize_entries(entries: &[SnapshotEntry]) -> Vec<SnapshotEntry> {
    let mut normalized = entries.to_vec();
    normalized.sort_by(|left, right| {
        left.node_id
            .cmp(&right.node_id)
            .then_with(|| left.value.to_bits().cmp(&right.value.to_bits()))
            .then_with(|| match (left.grad, right.grad) {
                (None, None) => Ordering::Equal,
                (None, Some(_)) => Ordering::Less,
                (Some(_), None) => Ordering::Greater,
                (Some(left_grad), Some(right_grad)) => {
                    left_grad.to_bits().cmp(&right_grad.to_bits())
                }
            })
    });
    normalized
}

fn checkpoint_hash(schema_version: u32, mode: CheckpointMode, entries: &[SnapshotEntry]) -> String {
    // `for_lab()` (fixed seed), NOT `default()`: this hash is written into the
    // serialized checkpoint envelope and must be reproducible across processes and
    // builds. `DetHasher::default()` is randomly seeded unless the `test-internals`
    // security gate is on, which we deliberately do not enable.
    let mut hasher = DetHasher::for_lab();
    hasher.write_u32(schema_version);
    hasher.write_u8(match mode {
        CheckpointMode::Strict => 1,
        CheckpointMode::Hardened => 2,
    });
    for entry in entries {
        hasher.write_u64(entry.node_id as u64);
        hasher.write_u64(entry.value.to_bits());
        match entry.grad {
            Some(grad) => {
                hasher.write_u8(1);
                hasher.write_u64(grad.to_bits());
            }
            None => hasher.write_u8(0),
        }
    }
    format!("det64:{:016x}", hasher.finish())
}

fn hash_bytes(bytes: &[u8]) -> String {
    // `for_lab()` (fixed seed) — see `checkpoint_hash`: this value is part of the
    // on-disk sidecar contract, so it must not depend on per-process random seeding.
    let mut hasher = DetHasher::for_lab();
    hasher.write(bytes);
    format!("det64:{:016x}", hasher.finish())
}

fn split_source_symbols(bytes: &[u8], symbol_size: usize) -> Vec<Vec<u8>> {
    if bytes.is_empty() {
        return vec![vec![0u8; symbol_size]];
    }

    let mut symbols = Vec::new();
    for chunk in bytes.chunks(symbol_size) {
        let mut symbol = vec![0u8; symbol_size];
        symbol[..chunk.len()].copy_from_slice(chunk);
        symbols.push(symbol);
    }
    symbols
}

fn recommended_symbol_size(payload_len: usize) -> usize {
    match payload_len {
        0..=64 => 32,
        65..=512 => 64,
        513..=4096 => 128,
        _ => 256,
    }
}

fn extract_unknown_field(message: &str) -> Option<String> {
    // serde_json message shape: "unknown field `x`, expected ..."
    let marker = "unknown field `";
    let start = message.find(marker)? + marker.len();
    let tail = &message[start..];
    let end = tail.find('`')?;
    Some(tail[..end].to_string())
}

fn bounded(input: &str, max_len: usize) -> String {
    if input.len() <= max_len {
        input.to_string()
    } else {
        let mut boundary = max_len.min(input.len());
        while boundary > 0 && !input.is_char_boundary(boundary) {
            boundary -= 1;
        }
        format!("{}...", &input[..boundary])
    }
}

// ── Tensor State Dict Save/Load ─────────────────────────────────────────

use std::collections::{BTreeMap, btree_map::Entry};
use std::io::{BufWriter, Write};
use std::path::Path;

use ft_core::{
    BFloat16, Complex64, Complex128, DType, DenseBoolTensor, DenseI32Tensor, DenseI64Tensor,
    DenseTensor, DenseTensorError, Device, Float16, TensorMeta, TensorStorage,
};

/// Magic bytes identifying a FrankenTorch state dict file.
const FT_MAGIC: &[u8; 4] = b"FTSV";
/// Current format version.
const FT_STATE_FORMAT_VERSION: u32 = 1;
const FT_DTYPE_TAG_F64: u8 = 0;
const FT_DTYPE_TAG_F32: u8 = 1;
const FT_DTYPE_TAG_F16: u8 = 2;
const FT_DTYPE_TAG_BF16: u8 = 3;
const FT_DTYPE_TAG_COMPLEX64: u8 = 4;
const FT_DTYPE_TAG_COMPLEX128: u8 = 5;
const FT_DTYPE_TAG_QINT8: u8 = 6;
const FT_DTYPE_TAG_QUINT8: u8 = 7;
const FT_DTYPE_TAG_I64: u8 = 8;
const FT_DTYPE_TAG_I32: u8 = 9;
const FT_DTYPE_TAG_BOOL: u8 = 10;
const FT_QSCHEME_PER_TENSOR: u8 = 0;
const FT_QSCHEME_PER_CHANNEL: u8 = 1;
const FT_MIN_NATIVE_TENSOR_HEADER_BYTES: usize = 8 + 8 + 1; // key_len + ndim + dtype tag
const FT_NATIVE_SAVE_BUFFER_BYTES: usize = 1024 * 1024;
#[cfg(not(target_endian = "little"))]
const FT_NATIVE_HALF_VALUE_CHUNK_BYTES: usize = 64 * 1024;

/// A multi-dtype state dict entry capable of holding any FrankenTorch tensor
/// type (`DenseTensor` for float/complex/quantized, plus `DenseI64Tensor`,
/// `DenseI32Tensor`, and `DenseBoolTensor`).
#[derive(Debug, Clone, PartialEq)]
pub enum TypedStateEntry {
    Dense(DenseTensor),
    I64(DenseI64Tensor),
    I32(DenseI32Tensor),
    Bool(DenseBoolTensor),
}

impl TypedStateEntry {
    #[must_use]
    pub fn meta(&self) -> &TensorMeta {
        match self {
            Self::Dense(t) => t.meta(),
            Self::I64(t) => t.meta(),
            Self::I32(t) => t.meta(),
            Self::Bool(t) => t.meta(),
        }
    }

    #[must_use]
    pub fn dtype(&self) -> DType {
        self.meta().dtype()
    }

    #[must_use]
    pub const fn as_dense(&self) -> Option<&DenseTensor> {
        match self {
            Self::Dense(t) => Some(t),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_i64(&self) -> Option<&DenseI64Tensor> {
        match self {
            Self::I64(t) => Some(t),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_i32(&self) -> Option<&DenseI32Tensor> {
        match self {
            Self::I32(t) => Some(t),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_bool(&self) -> Option<&DenseBoolTensor> {
        match self {
            Self::Bool(t) => Some(t),
            _ => None,
        }
    }
}

impl From<DenseTensor> for TypedStateEntry {
    fn from(value: DenseTensor) -> Self {
        Self::Dense(value)
    }
}

impl From<DenseI64Tensor> for TypedStateEntry {
    fn from(value: DenseI64Tensor) -> Self {
        Self::I64(value)
    }
}

impl From<DenseI32Tensor> for TypedStateEntry {
    fn from(value: DenseI32Tensor) -> Self {
        Self::I32(value)
    }
}

impl From<DenseBoolTensor> for TypedStateEntry {
    fn from(value: DenseBoolTensor) -> Self {
        Self::Bool(value)
    }
}

/// Errors from tensor state dict save/load operations.
#[derive(Debug, Clone, PartialEq)]
pub enum TensorIOError {
    /// I/O failure (path, message).
    Io { path: String, message: String },
    /// Bad magic bytes in file header.
    InvalidMagic,
    /// Unsupported format version.
    UnsupportedVersion { found: u32, max: u32 },
    /// File is truncated or corrupt.
    Corrupt { reason: String },
    /// Tensor construction error.
    TensorError(DenseTensorError),
}

impl fmt::Display for TensorIOError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, message } => write!(f, "I/O error at '{path}': {message}"),
            Self::InvalidMagic => write!(f, "invalid magic bytes: not a FrankenTorch state file"),
            Self::UnsupportedVersion { found, max } => {
                write!(
                    f,
                    "unsupported format version {found} (max supported: {max})"
                )
            }
            Self::Corrupt { reason } => write!(f, "corrupt state file: {reason}"),
            Self::TensorError(e) => write!(f, "tensor error: {e}"),
        }
    }
}

impl std::error::Error for TensorIOError {}

impl From<DenseTensorError> for TensorIOError {
    fn from(e: DenseTensorError) -> Self {
        Self::TensorError(e)
    }
}

fn io_err(path: &str, e: std::io::Error) -> TensorIOError {
    TensorIOError::Io {
        path: path.to_string(),
        message: e.to_string(),
    }
}

fn dtype_to_tag(dtype: DType) -> Option<u8> {
    match dtype {
        DType::F64 => Some(FT_DTYPE_TAG_F64),
        DType::F32 => Some(FT_DTYPE_TAG_F32),
        DType::F16 => Some(FT_DTYPE_TAG_F16),
        DType::BF16 => Some(FT_DTYPE_TAG_BF16),
        DType::Complex64 => Some(FT_DTYPE_TAG_COMPLEX64),
        DType::Complex128 => Some(FT_DTYPE_TAG_COMPLEX128),
        DType::QInt8 => Some(FT_DTYPE_TAG_QINT8),
        DType::QUInt8 => Some(FT_DTYPE_TAG_QUINT8),
        DType::I64 => Some(FT_DTYPE_TAG_I64),
        DType::I32 => Some(FT_DTYPE_TAG_I32),
        DType::Bool => Some(FT_DTYPE_TAG_BOOL),
    }
}

fn tag_to_dtype(tag: u8) -> Result<DType, TensorIOError> {
    match tag {
        FT_DTYPE_TAG_F64 => Ok(DType::F64),
        FT_DTYPE_TAG_F32 => Ok(DType::F32),
        FT_DTYPE_TAG_F16 => Ok(DType::F16),
        FT_DTYPE_TAG_BF16 => Ok(DType::BF16),
        FT_DTYPE_TAG_COMPLEX64 => Ok(DType::Complex64),
        FT_DTYPE_TAG_COMPLEX128 => Ok(DType::Complex128),
        FT_DTYPE_TAG_QINT8 => Ok(DType::QInt8),
        FT_DTYPE_TAG_QUINT8 => Ok(DType::QUInt8),
        FT_DTYPE_TAG_I64 => Ok(DType::I64),
        FT_DTYPE_TAG_I32 => Ok(DType::I32),
        FT_DTYPE_TAG_BOOL => Ok(DType::Bool),
        _ => Err(TensorIOError::Corrupt {
            reason: format!("unknown dtype tag: {tag}"),
        }),
    }
}

fn contiguous_native_storage_bounds(
    tensor: &DenseTensor,
    key: &str,
) -> Result<(usize, usize), TensorIOError> {
    let meta = tensor.meta();
    if !meta.is_contiguous() {
        return Err(TensorIOError::TensorError(
            DenseTensorError::UnsupportedLayout,
        ));
    }

    let numel = meta.numel();
    if numel == usize::MAX {
        return Err(TensorIOError::Corrupt {
            reason: format!("shape overflow in native state dict tensor '{key}'"),
        });
    }

    let start = meta.storage_offset();
    let end = start
        .checked_add(numel)
        .ok_or_else(|| TensorIOError::Corrupt {
            reason: format!("storage span overflow in native state dict tensor '{key}'"),
        })?;
    let storage_len = tensor.typed_storage().len();
    if end > storage_len {
        return Err(TensorIOError::Corrupt {
            reason: format!(
                "storage span out of range for native state dict tensor '{key}': end={end} len={storage_len}"
            ),
        });
    }

    Ok((start, end))
}

/// Save a state dict (map of named tensors) to a file in FrankenTorch native format.
///
/// Format: `FTSV` magic + version(u32) + num_tensors(u64) + per-tensor data.
/// Each tensor: key_len(u64) + key_bytes + ndim(u64) + shape(ndim * u64) + dtype(u8) + values.
pub fn save_state_dict<P: AsRef<Path>>(
    state_dict: &BTreeMap<String, DenseTensor>,
    path: P,
) -> Result<(), TensorIOError> {
    let path_str = path.as_ref().to_string_lossy().to_string();
    validate_state_dict_native_save(state_dict)?;
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(&path)
        .map_err(|e| io_err(&path_str, e))?;
    let mut writer = BufWriter::with_capacity(FT_NATIVE_SAVE_BUFFER_BYTES, file);
    write_state_dict_to_writer(state_dict, &mut writer, &path_str)?;
    writer.flush().map_err(|e| io_err(&path_str, e))?;
    let mut file = writer
        .into_inner()
        .map_err(|e| io_err(&path_str, e.into_error()))?;
    let pos = std::io::Seek::stream_position(&mut file).map_err(|e| io_err(&path_str, e))?;
    if let Ok(meta) = file.metadata()
        && meta.len() > pos
    {
        file.set_len(pos).map_err(|e| io_err(&path_str, e))?;
    }
    Ok(())
}

/// Save a multi-dtype `TypedStateEntry` state dict (supporting `DenseTensor` plus
/// `I64`, `I32`, and `Bool` tensors) to a file in FrankenTorch native `FTSV` format.
pub fn save_typed_state_dict<P: AsRef<Path>>(
    state_dict: &BTreeMap<String, TypedStateEntry>,
    path: P,
) -> Result<(), TensorIOError> {
    let path_str = path.as_ref().to_string_lossy().to_string();
    let encoded = encode_typed_state_dict_to_bytes(state_dict)?;
    std::fs::write(&path, encoded).map_err(|e| io_err(&path_str, e))?;
    Ok(())
}

/// Encode a multi-dtype `TypedStateEntry` state dict to `FTSV` bytes in memory.
pub fn encode_typed_state_dict_to_bytes(
    state_dict: &BTreeMap<String, TypedStateEntry>,
) -> Result<Vec<u8>, TensorIOError> {
    let io_path = "typed native state dict buffer";
    let mut writer = Vec::new();
    write_native_bytes(&mut writer, FT_MAGIC, io_path)?;
    write_native_bytes(&mut writer, &FT_STATE_FORMAT_VERSION.to_le_bytes(), io_path)?;
    let num_tensors = state_dict.len() as u64;
    write_native_bytes(&mut writer, &num_tensors.to_le_bytes(), io_path)?;

    for (key, entry) in state_dict {
        match entry {
            TypedStateEntry::Dense(tensor) => {
                validate_single_dense_native_save(key, tensor)?;
                write_single_dense_tensor_to_writer(key, tensor, &mut writer, io_path)?;
            }
            TypedStateEntry::I64(tensor) => {
                let values = tensor
                    .contiguous_values()
                    .map_err(TensorIOError::TensorError)?;
                write_native_tensor_header(
                    &mut writer,
                    key,
                    tensor.meta().shape(),
                    FT_DTYPE_TAG_I64,
                    io_path,
                )?;
                for &v in values {
                    write_native_bytes(&mut writer, &v.to_le_bytes(), io_path)?;
                }
            }
            TypedStateEntry::I32(tensor) => {
                let values = tensor
                    .contiguous_values()
                    .map_err(TensorIOError::TensorError)?;
                write_native_tensor_header(
                    &mut writer,
                    key,
                    tensor.meta().shape(),
                    FT_DTYPE_TAG_I32,
                    io_path,
                )?;
                for &v in values {
                    write_native_bytes(&mut writer, &v.to_le_bytes(), io_path)?;
                }
            }
            TypedStateEntry::Bool(tensor) => {
                let values = tensor
                    .contiguous_values()
                    .map_err(TensorIOError::TensorError)?;
                write_native_tensor_header(
                    &mut writer,
                    key,
                    tensor.meta().shape(),
                    FT_DTYPE_TAG_BOOL,
                    io_path,
                )?;
                write_native_bytes(&mut writer, values, io_path)?;
            }
        }
    }
    Ok(writer)
}

#[cfg(test)]
fn encode_state_dict_to_bytes(
    state_dict: &BTreeMap<String, DenseTensor>,
) -> Result<Vec<u8>, TensorIOError> {
    let mut encoded =
        Vec::with_capacity(native_state_dict_encoded_capacity(state_dict).unwrap_or(0));
    write_state_dict_to_writer(state_dict, &mut encoded, "native state dict buffer")?;
    Ok(encoded)
}

fn validate_single_dense_native_save(key: &str, tensor: &DenseTensor) -> Result<(), TensorIOError> {
    let meta = tensor.meta();
    let dtype = meta.dtype();
    dtype_to_tag(dtype).ok_or_else(|| TensorIOError::Corrupt {
        reason: format!("unsupported dtype for save: {dtype:?}"),
    })?;
    match dtype {
        DType::F64 => {
            tensor
                .contiguous_values()
                .map_err(TensorIOError::TensorError)?;
        }
        DType::F32 => {
            tensor
                .contiguous_values_f32()
                .map_err(TensorIOError::TensorError)?;
        }
        DType::F16 => {
            let (start, end) = contiguous_native_storage_bounds(tensor, key)?;
            let TensorStorage::F16(values) = tensor.typed_storage() else {
                return Err(TensorIOError::Corrupt {
                    reason: format!("tensor storage does not match dtype for '{key}'"),
                });
            };
            let _ = &values[start..end];
        }
        DType::BF16 => {
            let (start, end) = contiguous_native_storage_bounds(tensor, key)?;
            let TensorStorage::BF16(values) = tensor.typed_storage() else {
                return Err(TensorIOError::Corrupt {
                    reason: format!("tensor storage does not match dtype for '{key}'"),
                });
            };
            let _ = &values[start..end];
        }
        DType::Complex64 => {
            let (start, end) = contiguous_native_storage_bounds(tensor, key)?;
            let TensorStorage::Complex64(values) = tensor.typed_storage() else {
                return Err(TensorIOError::Corrupt {
                    reason: format!("tensor storage does not match dtype for '{key}'"),
                });
            };
            let _ = &values[start..end];
        }
        DType::Complex128 => {
            let (start, end) = contiguous_native_storage_bounds(tensor, key)?;
            let TensorStorage::Complex128(values) = tensor.typed_storage() else {
                return Err(TensorIOError::Corrupt {
                    reason: format!("tensor storage does not match dtype for '{key}'"),
                });
            };
            let _ = &values[start..end];
        }
        DType::QInt8 => {
            if meta.quantization().is_none() {
                return Err(TensorIOError::Corrupt {
                    reason: format!("quantized tensor '{key}' missing quantization metadata"),
                });
            }
            tensor
                .contiguous_values_qint8()
                .map_err(TensorIOError::TensorError)?;
        }
        DType::QUInt8 => {
            if meta.quantization().is_none() {
                return Err(TensorIOError::Corrupt {
                    reason: format!("quantized tensor '{key}' missing quantization metadata"),
                });
            }
            tensor
                .contiguous_values_quint8()
                .map_err(TensorIOError::TensorError)?;
        }
        other => {
            return Err(TensorIOError::Corrupt {
                reason: format!("unsupported dtype for save: {other:?}"),
            });
        }
    }
    Ok(())
}

fn validate_state_dict_native_save(
    state_dict: &BTreeMap<String, DenseTensor>,
) -> Result<(), TensorIOError> {
    for (key, tensor) in state_dict {
        validate_single_dense_native_save(key, tensor)?;
    }
    Ok(())
}

fn write_native_tensor_header<W: Write>(
    writer: &mut W,
    key: &str,
    shape: &[usize],
    dtype_tag: u8,
    io_path: &str,
) -> Result<(), TensorIOError> {
    let key_bytes = key.as_bytes();
    write_native_bytes(writer, &(key_bytes.len() as u64).to_le_bytes(), io_path)?;
    write_native_bytes(writer, key_bytes, io_path)?;
    write_native_bytes(writer, &(shape.len() as u64).to_le_bytes(), io_path)?;
    for &dim in shape {
        write_native_bytes(writer, &(dim as u64).to_le_bytes(), io_path)?;
    }
    write_native_bytes(writer, &[dtype_tag], io_path)
}

fn write_native_quantization_header<W: Write>(
    writer: &mut W,
    meta: &TensorMeta,
    key: &str,
    io_path: &str,
) -> Result<(), TensorIOError> {
    let qparams = meta.quantization().ok_or_else(|| TensorIOError::Corrupt {
        reason: format!("quantized tensor '{key}' missing quantization metadata"),
    })?;
    if let Some(axis) = qparams.axis() {
        write_native_bytes(writer, &[FT_QSCHEME_PER_CHANNEL], io_path)?;
        write_native_bytes(writer, &(axis as u64).to_le_bytes(), io_path)?;
        let scales = qparams.scales();
        let zero_points = qparams.zero_points();
        write_native_bytes(writer, &(scales.len() as u64).to_le_bytes(), io_path)?;
        write_native_f64_values(writer, &scales, io_path)?;
        for &zp in zero_points {
            write_native_bytes(writer, &zp.to_le_bytes(), io_path)?;
        }
    } else {
        write_native_bytes(writer, &[FT_QSCHEME_PER_TENSOR], io_path)?;
        write_native_bytes(writer, &qparams.scale().to_le_bytes(), io_path)?;
        write_native_bytes(writer, &qparams.zero_point().to_le_bytes(), io_path)?;
    }
    Ok(())
}

fn write_single_dense_tensor_to_writer<W: Write>(
    key: &str,
    tensor: &DenseTensor,
    writer: &mut W,
    io_path: &str,
) -> Result<(), TensorIOError> {
    let meta = tensor.meta();
    let dtype_tag = dtype_to_tag(meta.dtype()).ok_or_else(|| TensorIOError::Corrupt {
        reason: format!("unsupported dtype for save: {:?}", meta.dtype()),
    })?;

    write_native_tensor_header(writer, key, meta.shape(), dtype_tag, io_path)?;

    match meta.dtype() {
        DType::F64 => {
            let values = tensor
                .contiguous_values()
                .map_err(TensorIOError::TensorError)?;
            write_native_f64_values(writer, values, io_path)?;
        }
        DType::F32 => {
            let values = tensor
                .contiguous_values_f32()
                .map_err(TensorIOError::TensorError)?;
            write_native_f32_values(writer, values, io_path)?;
        }
        DType::F16 => {
            let (start, end) = contiguous_native_storage_bounds(tensor, key)?;
            let TensorStorage::F16(values) = tensor.typed_storage() else {
                return Err(TensorIOError::Corrupt {
                    reason: format!("tensor storage does not match dtype for '{key}'"),
                });
            };
            write_native_f16_values(writer, &values[start..end], io_path)?;
        }
        DType::BF16 => {
            let (start, end) = contiguous_native_storage_bounds(tensor, key)?;
            let TensorStorage::BF16(values) = tensor.typed_storage() else {
                return Err(TensorIOError::Corrupt {
                    reason: format!("tensor storage does not match dtype for '{key}'"),
                });
            };
            write_native_bf16_values(writer, &values[start..end], io_path)?;
        }
        DType::Complex64 => {
            let (start, end) = contiguous_native_storage_bounds(tensor, key)?;
            let TensorStorage::Complex64(values) = tensor.typed_storage() else {
                return Err(TensorIOError::Corrupt {
                    reason: format!("tensor storage does not match dtype for '{key}'"),
                });
            };
            for z in &values[start..end] {
                write_native_bytes(writer, &z.re.to_le_bytes(), io_path)?;
                write_native_bytes(writer, &z.im.to_le_bytes(), io_path)?;
            }
        }
        DType::Complex128 => {
            let (start, end) = contiguous_native_storage_bounds(tensor, key)?;
            let TensorStorage::Complex128(values) = tensor.typed_storage() else {
                return Err(TensorIOError::Corrupt {
                    reason: format!("tensor storage does not match dtype for '{key}'"),
                });
            };
            for z in &values[start..end] {
                write_native_bytes(writer, &z.re.to_le_bytes(), io_path)?;
                write_native_bytes(writer, &z.im.to_le_bytes(), io_path)?;
            }
        }
        DType::QInt8 => {
            write_native_quantization_header(writer, meta, key, io_path)?;
            let values = tensor
                .contiguous_values_qint8()
                .map_err(TensorIOError::TensorError)?;
            write_native_bytes(writer, bytemuck::cast_slice(values), io_path)?;
        }
        DType::QUInt8 => {
            write_native_quantization_header(writer, meta, key, io_path)?;
            let values = tensor
                .contiguous_values_quint8()
                .map_err(TensorIOError::TensorError)?;
            write_native_bytes(writer, values, io_path)?;
        }
        other => {
            return Err(TensorIOError::Corrupt {
                reason: format!("unsupported dtype for save: {other:?}"),
            });
        }
    }
    Ok(())
}

fn write_state_dict_to_writer<W: Write>(
    state_dict: &BTreeMap<String, DenseTensor>,
    writer: &mut W,
    io_path: &str,
) -> Result<(), TensorIOError> {
    // Magic
    write_native_bytes(writer, FT_MAGIC, io_path)?;
    // Version
    write_native_bytes(writer, &FT_STATE_FORMAT_VERSION.to_le_bytes(), io_path)?;
    // Number of tensors
    let num_tensors = state_dict.len() as u64;
    write_native_bytes(writer, &num_tensors.to_le_bytes(), io_path)?;

    for (key, tensor) in state_dict {
        write_single_dense_tensor_to_writer(key, tensor, writer, io_path)?;
    }

    Ok(())
}

fn write_native_bytes<W: Write>(
    writer: &mut W,
    bytes: &[u8],
    io_path: &str,
) -> Result<(), TensorIOError> {
    writer.write_all(bytes).map_err(|e| io_err(io_path, e))
}

fn write_native_f64_values<W: Write>(
    writer: &mut W,
    values: &[f64],
    io_path: &str,
) -> Result<(), TensorIOError> {
    #[cfg(target_endian = "little")]
    {
        write_native_bytes(writer, bytemuck::cast_slice(values), io_path)
    }

    #[cfg(not(target_endian = "little"))]
    {
        for &value in values {
            write_native_bytes(writer, &value.to_le_bytes(), io_path)?;
        }
        Ok(())
    }
}

fn write_native_f32_values<W: Write>(
    writer: &mut W,
    values: &[f32],
    io_path: &str,
) -> Result<(), TensorIOError> {
    #[cfg(target_endian = "little")]
    {
        write_native_bytes(writer, bytemuck::cast_slice(values), io_path)
    }

    #[cfg(not(target_endian = "little"))]
    {
        for &value in values {
            write_native_bytes(writer, &value.to_le_bytes(), io_path)?;
        }
        Ok(())
    }
}

fn write_native_f16_values<W: Write>(
    writer: &mut W,
    values: &[Float16],
    io_path: &str,
) -> Result<(), TensorIOError> {
    #[cfg(target_endian = "little")]
    {
        write_native_bytes(writer, bytemuck::cast_slice(values), io_path)
    }

    #[cfg(not(target_endian = "little"))]
    {
        write_native_u16_payload_values(writer, values, io_path, Float16::to_bits)
    }
}

fn write_native_bf16_values<W: Write>(
    writer: &mut W,
    values: &[BFloat16],
    io_path: &str,
) -> Result<(), TensorIOError> {
    #[cfg(target_endian = "little")]
    {
        write_native_bytes(writer, bytemuck::cast_slice(values), io_path)
    }

    #[cfg(not(target_endian = "little"))]
    {
        write_native_u16_payload_values(writer, values, io_path, BFloat16::to_bits)
    }
}

#[cfg(not(target_endian = "little"))]
fn write_native_u16_payload_values<W, T, F>(
    writer: &mut W,
    values: &[T],
    io_path: &str,
    bits_of: F,
) -> Result<(), TensorIOError>
where
    W: Write,
    T: Copy,
    F: Fn(T) -> u16,
{
    let values_per_chunk = FT_NATIVE_HALF_VALUE_CHUNK_BYTES / std::mem::size_of::<u16>();
    let mut bytes = Vec::with_capacity(FT_NATIVE_HALF_VALUE_CHUNK_BYTES);
    for chunk in values.chunks(values_per_chunk) {
        bytes.clear();
        let mut lanes = chunk.chunks_exact(4);
        for lane in &mut lanes {
            let packed = u64::from(bits_of(lane[0]))
                | (u64::from(bits_of(lane[1])) << 16)
                | (u64::from(bits_of(lane[2])) << 32)
                | (u64::from(bits_of(lane[3])) << 48);
            bytes.extend_from_slice(&packed.to_le_bytes());
        }
        for &value in lanes.remainder() {
            bytes.extend_from_slice(&bits_of(value).to_le_bytes());
        }
        write_native_bytes(writer, &bytes, io_path)?;
    }
    Ok(())
}

#[cfg(test)]
fn native_state_dict_encoded_capacity(state_dict: &BTreeMap<String, DenseTensor>) -> Option<usize> {
    let mut capacity = FT_MAGIC.len().checked_add(4)?.checked_add(8)?;
    for (key, tensor) in state_dict {
        let meta = tensor.meta();
        dtype_to_tag(meta.dtype())?;
        let numel = meta.numel();
        if numel == usize::MAX {
            return None;
        }
        let value_bytes = numel.checked_mul(meta.dtype().element_size())?;
        capacity = capacity
            .checked_add(8)?
            .checked_add(key.len())?
            .checked_add(8)?
            .checked_add(meta.shape().len().checked_mul(8)?)?
            .checked_add(1)?
            .checked_add(value_bytes)?;
    }
    Some(capacity)
}

/// Load a state dict from a FrankenTorch native format file.
pub fn load_state_dict<P: AsRef<Path>>(
    path: P,
) -> Result<BTreeMap<String, DenseTensor>, TensorIOError> {
    let path_str = path.as_ref().to_string_lossy().to_string();
    let data = std::fs::read(&path).map_err(|e| io_err(&path_str, e))?;
    load_state_dict_from_bytes(&data)
}

/// Load a multi-dtype `TypedStateEntry` state dict from a FrankenTorch native `FTSV` file.
pub fn load_typed_state_dict<P: AsRef<Path>>(
    path: P,
) -> Result<BTreeMap<String, TypedStateEntry>, TensorIOError> {
    let path_str = path.as_ref().to_string_lossy().to_string();
    let data = std::fs::read(&path).map_err(|e| io_err(&path_str, e))?;
    load_typed_state_dict_from_bytes(&data)
}

/// Load a state dict from raw bytes.
pub fn load_state_dict_from_bytes(
    data: &[u8],
) -> Result<BTreeMap<String, DenseTensor>, TensorIOError> {
    let mut pos = 0;

    // Magic
    if data.len() < 4 || &data[0..4] != FT_MAGIC {
        return Err(TensorIOError::InvalidMagic);
    }
    pos += 4;

    // Version
    let version = read_u32(data, &mut pos)?;
    if version > FT_STATE_FORMAT_VERSION {
        return Err(TensorIOError::UnsupportedVersion {
            found: version,
            max: FT_STATE_FORMAT_VERSION,
        });
    }

    // Number of tensors — bound by the smallest possible per-tensor header.
    let num_tensors = read_usize(data, &mut pos, "tensor count")?;
    let remaining = data.len().saturating_sub(pos);
    let min_tensor_bytes = FT_MIN_NATIVE_TENSOR_HEADER_BYTES;
    let max_possible = remaining / min_tensor_bytes;
    if num_tensors > max_possible {
        return Err(TensorIOError::Corrupt {
            reason: format!(
                "claimed {num_tensors} tensors but only {remaining} bytes remain (min {min_tensor_bytes} per tensor)"
            ),
        });
    }

    if let Some(result) = try_load_rank1_width4_f64_native(data, pos, num_tensors)? {
        return Ok(result);
    }

    let typed = load_typed_state_dict_entries(data, pos, num_tensors, false)?;
    let mut result = BTreeMap::new();
    for (key, entry) in typed {
        let TypedStateEntry::Dense(tensor) = entry else {
            return Err(TensorIOError::Corrupt {
                reason: format!(
                    "unsupported dtype in DenseTensor state dict for '{key}': {:?}",
                    entry.dtype()
                ),
            });
        };
        result.insert(key, tensor);
    }
    Ok(result)
}

/// Load a multi-dtype `TypedStateEntry` state dict from raw `FTSV` bytes.
pub fn load_typed_state_dict_from_bytes(
    data: &[u8],
) -> Result<BTreeMap<String, TypedStateEntry>, TensorIOError> {
    let mut pos = 0;

    if data.len() < 4 || &data[0..4] != FT_MAGIC {
        return Err(TensorIOError::InvalidMagic);
    }
    pos += 4;

    let version = read_u32(data, &mut pos)?;
    if version > FT_STATE_FORMAT_VERSION {
        return Err(TensorIOError::UnsupportedVersion {
            found: version,
            max: FT_STATE_FORMAT_VERSION,
        });
    }

    let num_tensors = read_usize(data, &mut pos, "tensor count")?;
    let remaining = data.len().saturating_sub(pos);
    let min_tensor_bytes = FT_MIN_NATIVE_TENSOR_HEADER_BYTES;
    let max_possible = remaining / min_tensor_bytes;
    if num_tensors > max_possible {
        return Err(TensorIOError::Corrupt {
            reason: format!(
                "claimed {num_tensors} tensors but only {remaining} bytes remain (min {min_tensor_bytes} per tensor)"
            ),
        });
    }

    load_typed_state_dict_entries(data, pos, num_tensors, true)
}

fn load_typed_state_dict_entries(
    data: &[u8],
    mut pos: usize,
    num_tensors: usize,
    allow_non_dense: bool,
) -> Result<BTreeMap<String, TypedStateEntry>, TensorIOError> {
    let mut result = BTreeMap::new();
    for _ in 0..num_tensors {
        // Key
        let key_len = read_usize(data, &mut pos, "key length")?;
        let key_end = pos
            .checked_add(key_len)
            .ok_or_else(|| TensorIOError::Corrupt {
                reason: "key length overflow".to_string(),
            })?;
        if key_end > data.len() {
            return Err(TensorIOError::Corrupt {
                reason: "truncated key data".to_string(),
            });
        }
        let key =
            String::from_utf8(data[pos..key_end].to_vec()).map_err(|_| TensorIOError::Corrupt {
                reason: "invalid UTF-8 in key".to_string(),
            })?;
        pos = key_end;
        let entry = match result.entry(key) {
            Entry::Vacant(entry) => entry,
            Entry::Occupied(entry) => {
                return Err(TensorIOError::Corrupt {
                    reason: format!(
                        "duplicate tensor key in native state dict: '{}'",
                        entry.key()
                    ),
                });
            }
        };
        let key = entry.key();

        // Shape
        let ndim = read_usize(data, &mut pos, "ndim")?;
        let remaining = data.len().saturating_sub(pos);
        let max_ndim = remaining / 8;
        if ndim > max_ndim {
            return Err(TensorIOError::Corrupt {
                reason: format!("truncated shape data for tensor '{key}'"),
            });
        }
        let mut shape = Vec::with_capacity(ndim);
        let mut numel = 1usize;
        let mut shape_overflow = false;
        for _ in 0..ndim {
            let dim = read_u64(data, &mut pos)?;
            let dim = usize::try_from(dim).map_err(|_| TensorIOError::Corrupt {
                reason: format!("shape dimension exceeds usize for tensor '{key}'"),
            })?;
            if !shape_overflow {
                if let Some(next) = numel.checked_mul(dim) {
                    numel = next;
                } else {
                    shape_overflow = true;
                }
            }
            shape.push(dim);
        }

        // DType
        if pos >= data.len() {
            return Err(TensorIOError::Corrupt {
                reason: "truncated dtype".to_string(),
            });
        }
        let dtype = tag_to_dtype(data[pos])?;
        pos += 1;

        if shape_overflow {
            return Err(TensorIOError::Corrupt {
                reason: format!("shape overflow in native state dict tensor '{key}'"),
            });
        }

        let state_entry = match dtype {
            DType::F64 => {
                let meta = TensorMeta::from_shape(shape, dtype, Device::Cpu);
                let tensor = if numel == 4 {
                    let values = read_f64_payload4(data, &mut pos, key)?;
                    DenseTensor::from_storage_f64_inline4(meta, values)?
                } else {
                    let values = read_f64_payload(data, &mut pos, numel, key)?;
                    DenseTensor::from_storage(meta, values)?
                };
                TypedStateEntry::Dense(tensor)
            }
            DType::F32 => {
                let meta = TensorMeta::from_shape(shape, dtype, Device::Cpu);
                let values = read_f32_payload(data, &mut pos, numel, key)?;
                TypedStateEntry::Dense(DenseTensor::from_storage_f32(meta, values)?)
            }
            DType::F16 => {
                let meta = TensorMeta::from_shape(shape, dtype, Device::Cpu);
                let values = read_f16_payload(data, &mut pos, numel, key)?;
                TypedStateEntry::Dense(DenseTensor::from_storage_f16(meta, values)?)
            }
            DType::BF16 => {
                let meta = TensorMeta::from_shape(shape, dtype, Device::Cpu);
                let values = read_bf16_payload(data, &mut pos, numel, key)?;
                TypedStateEntry::Dense(DenseTensor::from_storage_bf16(meta, values)?)
            }
            DType::Complex64 => {
                let meta = TensorMeta::from_shape(shape, dtype, Device::Cpu);
                let values = read_complex64_payload(data, &mut pos, numel, key)?;
                TypedStateEntry::Dense(DenseTensor::from_storage_complex64(meta, values)?)
            }
            DType::Complex128 => {
                let meta = TensorMeta::from_shape(shape, dtype, Device::Cpu);
                let values = read_complex128_payload(data, &mut pos, numel, key)?;
                TypedStateEntry::Dense(DenseTensor::from_storage_complex128(meta, values)?)
            }
            DType::QInt8 => {
                let meta = read_quantized_meta(data, &mut pos, shape, DType::QInt8, key)?;
                let payload = native_payload(
                    data,
                    &mut pos,
                    numel,
                    1,
                    "qint8",
                    key,
                    "truncated qint8 data",
                )?;
                let values: Vec<i8> = payload.iter().map(|&b| b as i8).collect();
                TypedStateEntry::Dense(DenseTensor::from_storage_qint8(meta, values)?)
            }
            DType::QUInt8 => {
                let meta = read_quantized_meta(data, &mut pos, shape, DType::QUInt8, key)?;
                let payload = native_payload(
                    data,
                    &mut pos,
                    numel,
                    1,
                    "quint8",
                    key,
                    "truncated quint8 data",
                )?;
                TypedStateEntry::Dense(DenseTensor::from_storage_quint8(meta, payload.to_vec())?)
            }
            DType::I64 if allow_non_dense => {
                let meta = TensorMeta::from_shape(shape, dtype, Device::Cpu);
                let payload =
                    native_payload(data, &mut pos, numel, 8, "i64", key, "truncated i64 data")?;
                let mut values = Vec::with_capacity(numel);
                for chunk in payload.as_chunks::<8>().0 {
                    values.push(i64::from_le_bytes(*chunk));
                }
                TypedStateEntry::I64(DenseI64Tensor::from_storage(meta, values)?)
            }
            DType::I32 if allow_non_dense => {
                let meta = TensorMeta::from_shape(shape, dtype, Device::Cpu);
                let payload =
                    native_payload(data, &mut pos, numel, 4, "i32", key, "truncated i32 data")?;
                let mut values = Vec::with_capacity(numel);
                for chunk in payload.as_chunks::<4>().0 {
                    values.push(i32::from_le_bytes(*chunk));
                }
                TypedStateEntry::I32(DenseI32Tensor::from_storage(meta, values)?)
            }
            DType::Bool if allow_non_dense => {
                let meta = TensorMeta::from_shape(shape, dtype, Device::Cpu);
                let payload =
                    native_payload(data, &mut pos, numel, 1, "bool", key, "truncated bool data")?;
                let values: Vec<u8> = payload.iter().map(|&b| u8::from(b != 0)).collect();
                TypedStateEntry::Bool(DenseBoolTensor::from_storage(meta, values)?)
            }
            _ => {
                return Err(TensorIOError::Corrupt {
                    reason: format!("unsupported dtype in file: {dtype:?}"),
                });
            }
        };

        entry.insert(state_entry);
    }

    if pos != data.len() {
        return Err(TensorIOError::Corrupt {
            reason: format!(
                "trailing bytes after state dict payload: remaining={}",
                data.len() - pos
            ),
        });
    }

    Ok(result)
}

fn read_quantized_meta(
    data: &[u8],
    pos: &mut usize,
    shape: Vec<usize>,
    dtype: DType,
    key: &str,
) -> Result<TensorMeta, TensorIOError> {
    if *pos >= data.len() {
        return Err(TensorIOError::Corrupt {
            reason: format!("truncated quantization scheme for tensor '{key}'"),
        });
    }
    let scheme = data[*pos];
    *pos += 1;
    match scheme {
        FT_QSCHEME_PER_TENSOR => {
            let scale_bytes = read_fixed_bytes::<8>(data, pos, "truncated quantization scale")?;
            let zp_bytes = read_fixed_bytes::<8>(data, pos, "truncated quantization zero_point")?;
            let scale = f64::from_le_bytes(scale_bytes);
            let zero_point = i64::from_le_bytes(zp_bytes);
            TensorMeta::quantized_from_shape(shape, dtype, Device::Cpu, scale, zero_point)
                .map_err(|e| TensorIOError::TensorError(DenseTensorError::Meta(e)))
        }
        FT_QSCHEME_PER_CHANNEL => {
            let axis = read_usize(data, pos, "quantization axis")?;
            let channels = read_usize(data, pos, "quantization channel count")?;
            let scales = read_f64_payload(data, pos, channels, key)?;
            let zp_payload = native_payload(
                data,
                pos,
                channels,
                8,
                "quantization zero_points",
                key,
                "truncated quantization zero_points",
            )?;
            let mut zero_points = Vec::with_capacity(channels);
            for chunk in zp_payload.as_chunks::<8>().0 {
                zero_points.push(i64::from_le_bytes(*chunk));
            }
            TensorMeta::quantized_per_channel_from_shape(
                shape,
                dtype,
                Device::Cpu,
                scales,
                zero_points,
                axis,
            )
            .map_err(|e| TensorIOError::TensorError(DenseTensorError::Meta(e)))
        }
        other => Err(TensorIOError::Corrupt {
            reason: format!("unknown quantization scheme tag {other} for tensor '{key}'"),
        }),
    }
}

fn try_load_rank1_width4_f64_native(
    data: &[u8],
    start_pos: usize,
    num_tensors: usize,
) -> Result<Option<BTreeMap<String, DenseTensor>>, TensorIOError> {
    let mut pos = start_pos;
    let mut result = BTreeMap::new();

    for _ in 0..num_tensors {
        let Some(key_len) = fast_read_usize(data, &mut pos) else {
            return Ok(None);
        };
        let Some(key_end) = pos.checked_add(key_len) else {
            return Ok(None);
        };
        let Some(key_bytes) = data.get(pos..key_end) else {
            return Ok(None);
        };
        let Ok(key) = std::str::from_utf8(key_bytes) else {
            return Ok(None);
        };
        pos = key_end;

        let Some(ndim) = fast_read_usize(data, &mut pos) else {
            return Ok(None);
        };
        if ndim != 1 {
            return Ok(None);
        }

        let Some(dim) = fast_read_usize(data, &mut pos) else {
            return Ok(None);
        };
        if dim != 4 {
            return Ok(None);
        }

        let Some(&dtype_tag) = data.get(pos) else {
            return Ok(None);
        };
        if dtype_tag != FT_DTYPE_TAG_F64 {
            return Ok(None);
        }
        pos += 1;

        let Some(payload_end) = pos.checked_add(32) else {
            return Ok(None);
        };
        let Some(payload) = data.get(pos..payload_end) else {
            return Ok(None);
        };
        pos = payload_end;

        let values = [
            f64::from_le_bytes([
                payload[0], payload[1], payload[2], payload[3], payload[4], payload[5], payload[6],
                payload[7],
            ]),
            f64::from_le_bytes([
                payload[8],
                payload[9],
                payload[10],
                payload[11],
                payload[12],
                payload[13],
                payload[14],
                payload[15],
            ]),
            f64::from_le_bytes([
                payload[16],
                payload[17],
                payload[18],
                payload[19],
                payload[20],
                payload[21],
                payload[22],
                payload[23],
            ]),
            f64::from_le_bytes([
                payload[24],
                payload[25],
                payload[26],
                payload[27],
                payload[28],
                payload[29],
                payload[30],
                payload[31],
            ]),
        ];

        let meta = TensorMeta::from_shape(vec![4], DType::F64, Device::Cpu);
        let tensor = DenseTensor::from_storage_f64_inline4(meta, values)?;
        if result.insert(key.to_owned(), tensor).is_some() {
            return Ok(None);
        }
    }

    if pos != data.len() {
        return Ok(None);
    }

    Ok(Some(result))
}

fn fast_read_usize(data: &[u8], pos: &mut usize) -> Option<usize> {
    let value = fast_read_u64(data, pos)?;
    usize::try_from(value).ok()
}

fn fast_read_u64(data: &[u8], pos: &mut usize) -> Option<u64> {
    let end = pos.checked_add(8)?;
    let bytes = data.get(*pos..end)?;
    *pos = end;
    Some(u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]))
}

fn native_payload_end(
    pos: usize,
    numel: usize,
    bytes_per_value: usize,
    dtype: &str,
    key: &str,
) -> Result<usize, TensorIOError> {
    let needed = numel
        .checked_mul(bytes_per_value)
        .ok_or_else(|| TensorIOError::Corrupt {
            reason: format!("byte count overflow for {dtype} tensor '{key}'"),
        })?;
    pos.checked_add(needed)
        .ok_or_else(|| TensorIOError::Corrupt {
            reason: format!("byte count overflow for {dtype} tensor '{key}'"),
        })
}

fn native_payload<'a>(
    data: &'a [u8],
    pos: &mut usize,
    numel: usize,
    bytes_per_value: usize,
    dtype: &str,
    key: &str,
    truncated_reason: &'static str,
) -> Result<&'a [u8], TensorIOError> {
    let end = native_payload_end(*pos, numel, bytes_per_value, dtype, key)?;
    if end > data.len() {
        return Err(TensorIOError::Corrupt {
            reason: truncated_reason.to_string(),
        });
    }
    let payload = &data[*pos..end];
    *pos = end;
    Ok(payload)
}

fn read_f64_payload(
    data: &[u8],
    pos: &mut usize,
    numel: usize,
    key: &str,
) -> Result<Vec<f64>, TensorIOError> {
    let payload = native_payload(data, pos, numel, 8, "f64", key, "truncated f64 data")?;
    if numel == 4 {
        return Ok(vec![
            f64::from_le_bytes([
                payload[0], payload[1], payload[2], payload[3], payload[4], payload[5], payload[6],
                payload[7],
            ]),
            f64::from_le_bytes([
                payload[8],
                payload[9],
                payload[10],
                payload[11],
                payload[12],
                payload[13],
                payload[14],
                payload[15],
            ]),
            f64::from_le_bytes([
                payload[16],
                payload[17],
                payload[18],
                payload[19],
                payload[20],
                payload[21],
                payload[22],
                payload[23],
            ]),
            f64::from_le_bytes([
                payload[24],
                payload[25],
                payload[26],
                payload[27],
                payload[28],
                payload[29],
                payload[30],
                payload[31],
            ]),
        ]);
    }
    #[cfg(target_endian = "little")]
    {
        let mut values = vec![0.0_f64; numel];
        bytemuck::cast_slice_mut::<f64, u8>(&mut values).copy_from_slice(payload);
        Ok(values)
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut values = Vec::with_capacity(numel);
        for chunk in payload.as_chunks::<8>().0 {
            values.push(f64::from_le_bytes(*chunk));
        }
        Ok(values)
    }
}

fn read_f64_payload4(data: &[u8], pos: &mut usize, key: &str) -> Result<[f64; 4], TensorIOError> {
    let payload = native_payload(data, pos, 4, 8, "f64", key, "truncated f64 data")?;
    Ok([
        f64::from_le_bytes([
            payload[0], payload[1], payload[2], payload[3], payload[4], payload[5], payload[6],
            payload[7],
        ]),
        f64::from_le_bytes([
            payload[8],
            payload[9],
            payload[10],
            payload[11],
            payload[12],
            payload[13],
            payload[14],
            payload[15],
        ]),
        f64::from_le_bytes([
            payload[16],
            payload[17],
            payload[18],
            payload[19],
            payload[20],
            payload[21],
            payload[22],
            payload[23],
        ]),
        f64::from_le_bytes([
            payload[24],
            payload[25],
            payload[26],
            payload[27],
            payload[28],
            payload[29],
            payload[30],
            payload[31],
        ]),
    ])
}

fn read_f32_payload(
    data: &[u8],
    pos: &mut usize,
    numel: usize,
    key: &str,
) -> Result<Vec<f32>, TensorIOError> {
    let payload = native_payload(data, pos, numel, 4, "f32", key, "truncated f32 data")?;
    #[cfg(target_endian = "little")]
    {
        let mut values = vec![0.0_f32; numel];
        bytemuck::cast_slice_mut::<f32, u8>(&mut values).copy_from_slice(payload);
        Ok(values)
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut values = Vec::with_capacity(numel);
        for chunk in payload.as_chunks::<4>().0 {
            values.push(f32::from_le_bytes(*chunk));
        }
        Ok(values)
    }
}

fn read_f16_payload(
    data: &[u8],
    pos: &mut usize,
    numel: usize,
    key: &str,
) -> Result<Vec<Float16>, TensorIOError> {
    let payload = native_payload(data, pos, numel, 2, "f16", key, "truncated f16 data")?;
    let mut values = Vec::with_capacity(numel);
    for chunk in payload.as_chunks::<2>().0 {
        values.push(Float16::from_le_bytes(*chunk));
    }
    Ok(values)
}

fn read_bf16_payload(
    data: &[u8],
    pos: &mut usize,
    numel: usize,
    key: &str,
) -> Result<Vec<BFloat16>, TensorIOError> {
    let payload = native_payload(data, pos, numel, 2, "bf16", key, "truncated bf16 data")?;
    let mut values = Vec::with_capacity(numel);
    for chunk in payload.as_chunks::<2>().0 {
        values.push(BFloat16::from_le_bytes(*chunk));
    }
    Ok(values)
}

fn read_complex64_payload(
    data: &[u8],
    pos: &mut usize,
    numel: usize,
    key: &str,
) -> Result<Vec<Complex64>, TensorIOError> {
    let payload = native_payload(
        data,
        pos,
        numel,
        8,
        "complex64",
        key,
        "truncated complex64 data",
    )?;
    Ok(decode_complex64_values(payload))
}

fn decode_complex64_values(payload: &[u8]) -> Vec<Complex64> {
    let (chunks, remainder) = payload.as_chunks::<8>();
    debug_assert!(remainder.is_empty());
    chunks
        .iter()
        .map(|chunk| {
            let re = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let im = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            Complex64::new(re, im)
        })
        .collect()
}

fn read_complex128_payload(
    data: &[u8],
    pos: &mut usize,
    numel: usize,
    key: &str,
) -> Result<Vec<Complex128>, TensorIOError> {
    let payload = native_payload(
        data,
        pos,
        numel,
        16,
        "complex128",
        key,
        "truncated complex128 data",
    )?;
    let mut values = Vec::with_capacity(numel);
    for chunk in payload.as_chunks::<16>().0 {
        let re = f64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let im = f64::from_le_bytes([
            chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14], chunk[15],
        ]);
        values.push(Complex128::new(re, im));
    }
    Ok(values)
}

fn read_u32(data: &[u8], pos: &mut usize) -> Result<u32, TensorIOError> {
    let bytes = read_fixed_bytes::<4>(data, pos, "truncated u32")?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64(data: &[u8], pos: &mut usize) -> Result<u64, TensorIOError> {
    let bytes = read_fixed_bytes::<8>(data, pos, "truncated u64")?;
    Ok(u64::from_le_bytes(bytes))
}

fn read_usize(data: &[u8], pos: &mut usize, context: &str) -> Result<usize, TensorIOError> {
    let value = read_u64(data, pos)?;
    usize::try_from(value).map_err(|_| TensorIOError::Corrupt {
        reason: format!("{context} exceeds usize"),
    })
}

fn read_fixed_bytes<const N: usize>(
    data: &[u8],
    pos: &mut usize,
    truncated_reason: &'static str,
) -> Result<[u8; N], TensorIOError> {
    let end = pos.checked_add(N).ok_or_else(|| TensorIOError::Corrupt {
        reason: truncated_reason.to_string(),
    })?;
    if end > data.len() {
        return Err(TensorIOError::Corrupt {
            reason: truncated_reason.to_string(),
        });
    }
    let bytes = bytes_to_array::<N>(&data[*pos..end], truncated_reason)?;
    *pos = end;
    Ok(bytes)
}

fn bytes_to_array<const N: usize>(data: &[u8], reason: &str) -> Result<[u8; N], TensorIOError> {
    data.try_into().map_err(|_| TensorIOError::Corrupt {
        reason: reason.to_string(),
    })
}

// ── ONNX Export Support ────────────────────────────────────────────────

pub const ONNX_IR_VERSION: i64 = 8;
pub const ONNX_DEFAULT_OPSET_VERSION: i64 = 17;

const ONNX_PROTOBUF_WIRE_VARINT: u64 = 0;
const ONNX_PROTOBUF_WIRE_FIXED64: u64 = 1;
const ONNX_PROTOBUF_WIRE_LENGTH_DELIMITED: u64 = 2;
const ONNX_PROTOBUF_WIRE_FIXED32: u64 = 5;

const ONNX_TENSOR_PROTO_FLOAT: i32 = 1;
const ONNX_TENSOR_PROTO_DOUBLE: i32 = 11;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnnxLinearExportConfig {
    pub graph_name: String,
    pub input_name: String,
    pub output_name: String,
    pub weight_name: String,
    pub bias_name: Option<String>,
    pub batch_size: Option<usize>,
    pub opset_version: i64,
}

impl OnnxLinearExportConfig {
    pub fn new(
        graph_name: impl Into<String>,
        input_name: impl Into<String>,
        output_name: impl Into<String>,
        weight_name: impl Into<String>,
    ) -> Self {
        Self {
            graph_name: graph_name.into(),
            input_name: input_name.into(),
            output_name: output_name.into(),
            weight_name: weight_name.into(),
            bias_name: Some("bias".to_string()),
            batch_size: None,
            opset_version: ONNX_DEFAULT_OPSET_VERSION,
        }
    }
}

pub fn save_linear_onnx<P: AsRef<Path>>(
    config: &OnnxLinearExportConfig,
    weight: &DenseTensor,
    bias: Option<&DenseTensor>,
    path: P,
) -> Result<(), TensorIOError> {
    let path_str = path.as_ref().to_string_lossy().to_string();
    let encoded = export_linear_onnx_to_bytes(config, weight, bias)?;
    std::fs::write(&path, encoded).map_err(|e| io_err(&path_str, e))?;
    Ok(())
}

pub fn export_linear_onnx_to_bytes(
    config: &OnnxLinearExportConfig,
    weight: &DenseTensor,
    bias: Option<&DenseTensor>,
) -> Result<Vec<u8>, TensorIOError> {
    validate_onnx_name("graph_name", &config.graph_name)?;
    validate_onnx_name("input_name", &config.input_name)?;
    validate_onnx_name("output_name", &config.output_name)?;
    validate_onnx_name("weight_name", &config.weight_name)?;
    if let Some(name) = &config.bias_name {
        validate_onnx_name("bias_name", name)?;
    }
    if config.opset_version <= 0 {
        return Err(TensorIOError::Corrupt {
            reason: "ONNX opset_version must be positive".to_string(),
        });
    }

    let weight_shape = validate_onnx_linear_weight(weight)?;
    let out_features = weight_shape[0];
    let in_features = weight_shape[1];
    let dtype = weight.meta().dtype();
    let elem_type = onnx_tensor_elem_type(dtype)?;

    let transposed_weight = transposed_linear_weight_values(weight, in_features, out_features)?;
    let bias_values = match bias {
        Some(tensor) => Some(validate_onnx_linear_bias(tensor, dtype, out_features)?),
        None => None,
    };
    let bias_name = match (&config.bias_name, &bias_values) {
        (Some(name), Some(_)) => Some(name.as_str()),
        (None, Some(_)) => {
            return Err(TensorIOError::Corrupt {
                reason: "ONNX Linear export received bias tensor without bias_name".to_string(),
            });
        }
        _ => None,
    };

    let weight_initializer = encode_onnx_tensor(
        &config.weight_name,
        &[in_features, out_features],
        dtype,
        &transposed_weight,
    )?;
    let bias_initializer = match (bias_name, bias_values) {
        (Some(name), Some(values)) => {
            Some(encode_onnx_tensor(name, &[out_features], dtype, &values)?)
        }
        _ => None,
    };

    let mut graph = Vec::new();
    let matmul_output = format!("{}_matmul", config.output_name);
    let matmul_node = encode_onnx_node(
        "frankentorch_linear_matmul",
        "MatMul",
        &[config.input_name.as_str(), config.weight_name.as_str()],
        &[matmul_output.as_str()],
    );
    push_message_field(&mut graph, 1, &matmul_node);

    if let Some(name) = bias_name {
        let add_node = encode_onnx_node(
            "frankentorch_linear_bias",
            "Add",
            &[matmul_output.as_str(), name],
            &[config.output_name.as_str()],
        );
        push_message_field(&mut graph, 1, &add_node);
    } else {
        let identity_node = encode_onnx_node(
            "frankentorch_linear_output",
            "Identity",
            &[matmul_output.as_str()],
            &[config.output_name.as_str()],
        );
        push_message_field(&mut graph, 1, &identity_node);
    }

    push_string_field(&mut graph, 2, &config.graph_name);
    push_message_field(&mut graph, 5, &weight_initializer);
    if let Some(initializer) = &bias_initializer {
        push_message_field(&mut graph, 5, initializer);
    }

    let input_shape = onnx_linear_io_shape(config.batch_size, in_features)?;
    let output_shape = onnx_linear_io_shape(config.batch_size, out_features)?;
    let input_value = encode_onnx_value_info(&config.input_name, elem_type, &input_shape);
    let output_value = encode_onnx_value_info(&config.output_name, elem_type, &output_shape);
    push_message_field(&mut graph, 11, &input_value);
    push_message_field(&mut graph, 12, &output_value);

    let opset = encode_onnx_opset_import(config.opset_version);
    let mut model = Vec::new();
    push_i64_field(&mut model, 1, ONNX_IR_VERSION)?;
    push_string_field(&mut model, 2, "frankentorch");
    push_message_field(&mut model, 7, &graph);
    push_message_field(&mut model, 8, &opset);
    Ok(model)
}

/// Activation op types supported by multi-layer ONNX sequential export.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OnnxActivation {
    Relu,
    Sigmoid,
    Tanh,
    Gelu,
    Silu,
    Identity,
}

impl OnnxActivation {
    #[must_use]
    pub const fn onnx_op_type(self) -> &'static str {
        match self {
            Self::Relu => "Relu",
            Self::Sigmoid => "Sigmoid",
            Self::Tanh => "Tanh",
            Self::Gelu => "Gelu",
            Self::Silu => "Silu",
            Self::Identity => "Identity",
        }
    }
}

/// Layer specification for multi-layer sequential ONNX graph export.
#[derive(Debug, Clone, PartialEq)]
pub enum OnnxLayerSpec {
    Linear {
        name: String,
        weight: DenseTensor,
        bias: Option<DenseTensor>,
    },
    Activation {
        name: String,
        kind: OnnxActivation,
    },
    LayerNorm {
        name: String,
        weight: DenseTensor,
        bias: Option<DenseTensor>,
        eps: f32,
    },
}

/// Configuration for exporting a multi-layer sequential model to ONNX format.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnnxSequentialExportConfig {
    pub graph_name: String,
    pub input_name: String,
    pub output_name: String,
    pub batch_size: Option<usize>,
    pub opset_version: i64,
}

impl OnnxSequentialExportConfig {
    pub fn new(
        graph_name: impl Into<String>,
        input_name: impl Into<String>,
        output_name: impl Into<String>,
    ) -> Self {
        Self {
            graph_name: graph_name.into(),
            input_name: input_name.into(),
            output_name: output_name.into(),
            batch_size: None,
            opset_version: ONNX_DEFAULT_OPSET_VERSION,
        }
    }
}

pub fn save_sequential_onnx<P: AsRef<Path>>(
    config: &OnnxSequentialExportConfig,
    layers: &[OnnxLayerSpec],
    path: P,
) -> Result<(), TensorIOError> {
    let path_str = path.as_ref().to_string_lossy().to_string();
    let encoded = export_sequential_onnx_to_bytes(config, layers)?;
    std::fs::write(&path, encoded).map_err(|e| io_err(&path_str, e))?;
    Ok(())
}

pub fn export_sequential_onnx_to_bytes(
    config: &OnnxSequentialExportConfig,
    layers: &[OnnxLayerSpec],
) -> Result<Vec<u8>, TensorIOError> {
    validate_onnx_name("graph_name", &config.graph_name)?;
    validate_onnx_name("input_name", &config.input_name)?;
    validate_onnx_name("output_name", &config.output_name)?;
    if config.opset_version <= 0 {
        return Err(TensorIOError::Corrupt {
            reason: "ONNX opset_version must be positive".to_string(),
        });
    }
    if layers.is_empty() {
        return Err(TensorIOError::Corrupt {
            reason: "ONNX sequential export requires at least one layer".to_string(),
        });
    }

    // Activations can precede the first parameterized layer. Their scalar
    // initializers must already have the graph's element type.
    let graph_dtype = layers.iter().find_map(|layer| match layer {
        OnnxLayerSpec::Linear { weight, .. } | OnnxLayerSpec::LayerNorm { weight, .. } => {
            Some(weight.meta().dtype())
        }
        OnnxLayerSpec::Activation { .. } => None,
    }).ok_or_else(|| TensorIOError::Corrupt {
        reason: "ONNX sequential export requires at least one parameterized layer (Linear or LayerNorm) to infer dtype and shapes".to_string(),
    })?;
    let mut first_in_features: Option<usize> = None;
    let mut current_features: Option<usize> = None;
    let mut nodes: Vec<Vec<u8>> = Vec::new();
    let mut initializers: Vec<Vec<u8>> = Vec::new();
    let mut current_tensor_name = config.input_name.clone();
    let mut gelu_scope = None;

    for (idx, layer) in layers.iter().enumerate() {
        let is_last = idx + 1 == layers.len();
        let layer_output = if is_last {
            config.output_name.clone()
        } else {
            format!("{}_layer_{idx}_out", config.graph_name)
        };

        match layer {
            OnnxLayerSpec::Linear { name, weight, bias } => {
                validate_onnx_name("layer_name", name)?;
                let [out_features, in_features] = validate_onnx_linear_weight(weight)?;
                let dtype = weight.meta().dtype();
                if dtype != graph_dtype {
                    return Err(TensorIOError::Corrupt {
                        reason: format!(
                            "ONNX sequential layer '{name}' dtype {dtype:?} does not match graph dtype {graph_dtype:?}"
                        ),
                    });
                }

                if let Some(prev_out) = current_features {
                    if prev_out != in_features {
                        return Err(TensorIOError::Corrupt {
                            reason: format!(
                                "ONNX sequential layer '{name}' in_features={in_features} does not match previous out_features={prev_out}"
                            ),
                        });
                    }
                } else {
                    first_in_features = Some(in_features);
                }
                current_features = Some(out_features);

                let transposed_weight =
                    transposed_linear_weight_values(weight, in_features, out_features)?;
                let weight_name = format!("{name}.weight");
                initializers.push(encode_onnx_tensor(
                    &weight_name,
                    &[in_features, out_features],
                    dtype,
                    &transposed_weight,
                )?);

                if let Some(bias_tensor) = bias {
                    let bias_values = validate_onnx_linear_bias(bias_tensor, dtype, out_features)?;
                    let bias_name = format!("{name}.bias");
                    initializers.push(encode_onnx_tensor(
                        &bias_name,
                        &[out_features],
                        dtype,
                        &bias_values,
                    )?);
                    let matmul_out = format!("{name}_matmul");
                    nodes.push(encode_onnx_node(
                        &format!("{name}_matmul_node"),
                        "MatMul",
                        &[current_tensor_name.as_str(), weight_name.as_str()],
                        &[matmul_out.as_str()],
                    ));
                    nodes.push(encode_onnx_node(
                        &format!("{name}_add_node"),
                        "Add",
                        &[matmul_out.as_str(), bias_name.as_str()],
                        &[layer_output.as_str()],
                    ));
                } else {
                    nodes.push(encode_onnx_node(
                        &format!("{name}_matmul_node"),
                        "MatMul",
                        &[current_tensor_name.as_str(), weight_name.as_str()],
                        &[layer_output.as_str()],
                    ));
                }
            }
            OnnxLayerSpec::Activation { name, kind } => {
                validate_onnx_name("layer_name", name)?;
                match kind {
                    OnnxActivation::Gelu if config.opset_version < 20 => {
                        if config.opset_version < 9 {
                            return Err(TensorIOError::Corrupt {
                                reason: format!(
                                    "ONNX GELU '{name}' requires opset 9 or later for Erf"
                                ),
                            });
                        }
                        let scope = match &gelu_scope {
                            Some(scope) => scope,
                            None => {
                                let scope = onnx_gelu_scope(config, layers);
                                for (suffix, value) in [
                                    ("sqrt_two", std::f64::consts::SQRT_2),
                                    ("one", 1.0),
                                    ("half", 0.5),
                                ] {
                                    initializers.push(encode_onnx_tensor(
                                        &format!("{scope}/{suffix}"),
                                        &[],
                                        graph_dtype,
                                        &[value],
                                    )?);
                                }
                                gelu_scope.insert(scope)
                            }
                        };
                        let value = |suffix| format!("{scope}/{idx}/{suffix}");
                        let scaled = value("scaled");
                        let erf = value("erf");
                        let shifted = value("shifted");
                        let half_input = value("half_input");
                        let input = current_tensor_name.as_str();
                        let sqrt_two = format!("{scope}/sqrt_two");
                        let one = format!("{scope}/one");
                        let half = format!("{scope}/half");
                        for (op, operands, result) in [
                            ("Div", &[input, sqrt_two.as_str()][..], scaled.as_str()),
                            ("Erf", &[scaled.as_str()], erf.as_str()),
                            ("Add", &[erf.as_str(), one.as_str()], shifted.as_str()),
                            ("Mul", &[input, half.as_str()], half_input.as_str()),
                            (
                                "Mul",
                                &[half_input.as_str(), shifted.as_str()],
                                layer_output.as_str(),
                            ),
                        ] {
                            nodes.push(encode_onnx_node("", op, operands, &[result]));
                        }
                    }
                    OnnxActivation::Silu => {
                        let sig_out = format!("{name}_sigmoid");
                        nodes.push(encode_onnx_node(
                            &format!("{name}_sigmoid_node"),
                            "Sigmoid",
                            &[current_tensor_name.as_str()],
                            &[sig_out.as_str()],
                        ));
                        nodes.push(encode_onnx_node(
                            &format!("{name}_mul_node"),
                            "Mul",
                            &[current_tensor_name.as_str(), sig_out.as_str()],
                            &[layer_output.as_str()],
                        ));
                    }
                    other => {
                        nodes.push(encode_onnx_node(
                            name,
                            other.onnx_op_type(),
                            &[current_tensor_name.as_str()],
                            &[layer_output.as_str()],
                        ));
                    }
                }
            }
            OnnxLayerSpec::LayerNorm {
                name,
                weight,
                bias,
                eps,
            } => {
                validate_onnx_name("layer_name", name)?;
                if config.opset_version < 17 {
                    return Err(TensorIOError::Corrupt {
                        reason: format!("ONNX LayerNorm '{name}' requires opset 17 or later"),
                    });
                }
                if !eps.is_finite() || *eps <= 0.0 {
                    return Err(TensorIOError::Corrupt {
                        reason: format!("ONNX LayerNorm '{name}' eps must be finite and > 0"),
                    });
                }
                let dtype = weight.meta().dtype();
                if !matches!(dtype, DType::F64 | DType::F32) {
                    return Err(TensorIOError::Corrupt {
                        reason: format!(
                            "ONNX LayerNorm '{name}' supports F64/F32 weight, got {dtype:?}"
                        ),
                    });
                }
                if dtype != graph_dtype {
                    return Err(TensorIOError::Corrupt {
                        reason: format!(
                            "ONNX LayerNorm '{name}' dtype {dtype:?} does not match graph dtype {graph_dtype:?}"
                        ),
                    });
                }

                let shape = weight.meta().shape();
                if shape.len() != 1 || shape[0] == 0 {
                    return Err(TensorIOError::Corrupt {
                        reason: format!(
                            "ONNX LayerNorm '{name}' weight must be rank 1 non-empty, got {shape:?}"
                        ),
                    });
                }
                let norm_features = shape[0];
                if let Some(prev_out) = current_features {
                    if prev_out != norm_features {
                        return Err(TensorIOError::Corrupt {
                            reason: format!(
                                "ONNX LayerNorm '{name}' features={norm_features} does not match previous features={prev_out}"
                            ),
                        });
                    }
                } else {
                    first_in_features = Some(norm_features);
                }
                current_features = Some(norm_features);

                let scale_name = format!("{name}.weight");
                let scale_values = contiguous_tensor_values_as_f64(weight)?;
                initializers.push(encode_onnx_tensor(
                    &scale_name,
                    &[norm_features],
                    dtype,
                    &scale_values,
                )?);

                let mut ln_inputs = vec![current_tensor_name.clone(), scale_name];
                if let Some(bias_tensor) = bias {
                    let bias_values = validate_onnx_linear_bias(bias_tensor, dtype, norm_features)?;
                    let bias_name = format!("{name}.bias");
                    initializers.push(encode_onnx_tensor(
                        &bias_name,
                        &[norm_features],
                        dtype,
                        &bias_values,
                    )?);
                    ln_inputs.push(bias_name);
                }

                let input_refs: Vec<&str> = ln_inputs.iter().map(String::as_str).collect();
                let mut node = encode_onnx_node(
                    name,
                    "LayerNormalization",
                    &input_refs,
                    &[layer_output.as_str()],
                );
                let mut attr = Vec::new();
                push_string_field(&mut attr, 1, "epsilon");
                push_f32_field(&mut attr, 2, *eps);
                push_i32_field(&mut attr, 20, 1)?; // AttributeProto::FLOAT = 1
                push_message_field(&mut node, 5, &attr);
                nodes.push(node);
            }
        }
        current_tensor_name = layer_output;
    }

    let in_features = first_in_features.ok_or_else(|| TensorIOError::Corrupt {
        reason: "ONNX sequential export could not infer input feature dimension".to_string(),
    })?;
    let out_features = current_features.ok_or_else(|| TensorIOError::Corrupt {
        reason: "ONNX sequential export could not infer output feature dimension".to_string(),
    })?;
    let elem_type = onnx_tensor_elem_type(graph_dtype)?;

    let mut graph = Vec::new();
    for node in &nodes {
        push_message_field(&mut graph, 1, node);
    }
    push_string_field(&mut graph, 2, &config.graph_name);
    for init in &initializers {
        push_message_field(&mut graph, 5, init);
    }

    let input_shape = onnx_linear_io_shape(config.batch_size, in_features)?;
    let output_shape = onnx_linear_io_shape(config.batch_size, out_features)?;
    let input_value = encode_onnx_value_info(&config.input_name, elem_type, &input_shape);
    let output_value = encode_onnx_value_info(&config.output_name, elem_type, &output_shape);
    push_message_field(&mut graph, 11, &input_value);
    push_message_field(&mut graph, 12, &output_value);

    let opset = encode_onnx_opset_import(config.opset_version);
    let mut model = Vec::new();
    push_i64_field(&mut model, 1, ONNX_IR_VERSION)?;
    push_string_field(&mut model, 2, "frankentorch");
    push_message_field(&mut model, 7, &graph);
    push_message_field(&mut model, 8, &opset);
    Ok(model)
}

// All existing generated names append dot/underscore suffixes to a caller's
// name. Pick a fresh slash-delimited root to keep GELU values in ONNX SSA form.
fn onnx_gelu_scope(config: &OnnxSequentialExportConfig, layers: &[OnnxLayerSpec]) -> String {
    let roots: std::collections::BTreeSet<_> =
        [&config.graph_name, &config.input_name, &config.output_name]
            .into_iter()
            .chain(layers.iter().map(|layer| match layer {
                OnnxLayerSpec::Linear { name, .. }
                | OnnxLayerSpec::LayerNorm { name, .. }
                | OnnxLayerSpec::Activation { name, .. } => name,
            }))
            .filter_map(|name| name.split_once('/').map(|(root, _)| root))
            .collect();
    let mut root = String::from("__ft_gelu");
    while roots.contains(root.as_str()) {
        root.push('_');
    }
    root
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum OnnxDim {
    Value(usize),
    Param(String),
}

fn onnx_linear_io_shape(
    batch_size: Option<usize>,
    features: usize,
) -> Result<Vec<OnnxDim>, TensorIOError> {
    let mut shape = Vec::with_capacity(2);
    match batch_size {
        Some(batch) => {
            usize_to_i64(batch, "ONNX batch dimension")?;
            shape.push(OnnxDim::Value(batch));
        }
        None => shape.push(OnnxDim::Param("batch".to_string())),
    }
    usize_to_i64(features, "ONNX feature dimension")?;
    shape.push(OnnxDim::Value(features));
    Ok(shape)
}

fn validate_onnx_name(field: &str, value: &str) -> Result<(), TensorIOError> {
    if value.is_empty() {
        return Err(TensorIOError::Corrupt {
            reason: format!("ONNX {field} must be non-empty"),
        });
    }
    Ok(())
}

fn validate_onnx_linear_weight(weight: &DenseTensor) -> Result<[usize; 2], TensorIOError> {
    if !matches!(weight.meta().dtype(), DType::F64 | DType::F32) {
        return Err(TensorIOError::Corrupt {
            reason: format!(
                "ONNX Linear export supports F64/F32 weights, got {:?}",
                weight.meta().dtype()
            ),
        });
    }
    let shape = weight.meta().shape();
    if shape.len() != 2 {
        return Err(TensorIOError::Corrupt {
            reason: format!(
                "ONNX Linear weight must be rank 2 [out_features, in_features], got {shape:?}"
            ),
        });
    }
    if shape[0] == 0 || shape[1] == 0 {
        return Err(TensorIOError::Corrupt {
            reason: "ONNX Linear weight dimensions must be non-zero".to_string(),
        });
    }
    usize_to_i64(shape[0], "ONNX Linear out_features")?;
    usize_to_i64(shape[1], "ONNX Linear in_features")?;
    Ok([shape[0], shape[1]])
}

fn validate_onnx_linear_bias(
    bias: &DenseTensor,
    dtype: DType,
    out_features: usize,
) -> Result<Vec<f64>, TensorIOError> {
    if bias.meta().dtype() != dtype {
        return Err(TensorIOError::Corrupt {
            reason: format!(
                "ONNX Linear bias dtype {:?} does not match weight dtype {dtype:?}",
                bias.meta().dtype()
            ),
        });
    }
    let shape = bias.meta().shape();
    if shape != [out_features] {
        return Err(TensorIOError::Corrupt {
            reason: format!("ONNX Linear bias shape must be [{out_features}], got {shape:?}"),
        });
    }
    contiguous_tensor_values_as_f64(bias)
}

fn transposed_linear_weight_values(
    weight: &DenseTensor,
    in_features: usize,
    out_features: usize,
) -> Result<Vec<f64>, TensorIOError> {
    let values = contiguous_tensor_values_as_f64(weight)?;
    let mut transposed = Vec::with_capacity(values.len());
    for in_idx in 0..in_features {
        for out_idx in 0..out_features {
            transposed.push(values[out_idx * in_features + in_idx]);
        }
    }
    Ok(transposed)
}

fn contiguous_tensor_values_as_f64(tensor: &DenseTensor) -> Result<Vec<f64>, TensorIOError> {
    match tensor.meta().dtype() {
        DType::F64 => Ok(tensor
            .contiguous_values()
            .map_err(TensorIOError::TensorError)?
            .to_vec()),
        DType::F32 => Ok(tensor
            .contiguous_values_f32()
            .map_err(TensorIOError::TensorError)?
            .iter()
            .map(|&value| f64::from(value))
            .collect()),
        dtype => Err(TensorIOError::Corrupt {
            reason: format!("ONNX tensor dtype {dtype:?} cannot be exported as float data"),
        }),
    }
}

fn onnx_tensor_elem_type(dtype: DType) -> Result<i32, TensorIOError> {
    match dtype {
        DType::F64 => Ok(ONNX_TENSOR_PROTO_DOUBLE),
        DType::F32 => Ok(ONNX_TENSOR_PROTO_FLOAT),
        other => Err(TensorIOError::Corrupt {
            reason: format!("ONNX tensor dtype {other:?} is unsupported"),
        }),
    }
}

fn encode_onnx_opset_import(version: i64) -> Vec<u8> {
    let mut message = Vec::new();
    push_i64_field(&mut message, 2, version).expect("positive opset version encodes");
    message
}

fn encode_onnx_node(name: &str, op_type: &str, inputs: &[&str], outputs: &[&str]) -> Vec<u8> {
    let mut message = Vec::new();
    for input in inputs {
        push_string_field(&mut message, 1, input);
    }
    for output in outputs {
        push_string_field(&mut message, 2, output);
    }
    push_string_field(&mut message, 3, name);
    push_string_field(&mut message, 4, op_type);
    message
}

fn encode_onnx_tensor(
    name: &str,
    dims: &[usize],
    dtype: DType,
    values: &[f64],
) -> Result<Vec<u8>, TensorIOError> {
    let expected_len = dims.iter().try_fold(1usize, |acc, &dim| {
        acc.checked_mul(dim).ok_or_else(|| TensorIOError::Corrupt {
            reason: format!("ONNX tensor '{name}' shape overflow"),
        })
    })?;
    if values.len() != expected_len {
        return Err(TensorIOError::Corrupt {
            reason: format!(
                "ONNX tensor '{name}' value length {} does not match shape product {expected_len}",
                values.len()
            ),
        });
    }

    let mut message = Vec::new();
    for &dim in dims {
        push_i64_field(&mut message, 1, usize_to_i64(dim, "ONNX tensor dim")?)?;
    }
    push_i32_field(&mut message, 2, onnx_tensor_elem_type(dtype)?)?;
    match dtype {
        DType::F64 => {
            for &value in values {
                push_f64_field(&mut message, 10, value);
            }
        }
        DType::F32 => {
            for &value in values {
                #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
                push_f32_field(&mut message, 4, value as f32);
            }
        }
        other => {
            return Err(TensorIOError::Corrupt {
                reason: format!("ONNX tensor dtype {other:?} is unsupported"),
            });
        }
    }
    push_string_field(&mut message, 8, name);
    Ok(message)
}

fn encode_onnx_value_info(name: &str, elem_type: i32, shape: &[OnnxDim]) -> Vec<u8> {
    let mut tensor_shape = Vec::new();
    for dim in shape {
        let mut dim_message = Vec::new();
        match dim {
            OnnxDim::Value(value) => {
                push_i64_field(
                    &mut dim_message,
                    1,
                    i64::try_from(*value).expect("validated dim"),
                )
                .expect("non-negative dim encodes");
            }
            OnnxDim::Param(param) => push_string_field(&mut dim_message, 2, param),
        }
        push_message_field(&mut tensor_shape, 1, &dim_message);
    }

    let mut tensor_type = Vec::new();
    push_i32_field(&mut tensor_type, 1, elem_type).expect("positive elem_type encodes");
    push_message_field(&mut tensor_type, 2, &tensor_shape);

    let mut type_proto = Vec::new();
    push_message_field(&mut type_proto, 1, &tensor_type);

    let mut value_info = Vec::new();
    push_string_field(&mut value_info, 1, name);
    push_message_field(&mut value_info, 2, &type_proto);
    value_info
}

fn usize_to_i64(value: usize, context: &str) -> Result<i64, TensorIOError> {
    i64::try_from(value).map_err(|_| TensorIOError::Corrupt {
        reason: format!("{context} exceeds ONNX int64 range"),
    })
}

fn push_key(out: &mut Vec<u8>, field_number: u32, wire_type: u64) {
    push_varint(out, (u64::from(field_number) << 3) | wire_type);
}

fn push_varint(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        #[allow(clippy::cast_possible_truncation)]
        out.push(((value & 0x7f) as u8) | 0x80);
        value >>= 7;
    }
    #[allow(clippy::cast_possible_truncation)]
    out.push(value as u8);
}

fn push_i64_field(out: &mut Vec<u8>, field_number: u32, value: i64) -> Result<(), TensorIOError> {
    let encoded = u64::try_from(value).map_err(|_| TensorIOError::Corrupt {
        reason: format!("ONNX field {field_number} cannot encode negative int64 {value}"),
    })?;
    push_key(out, field_number, ONNX_PROTOBUF_WIRE_VARINT);
    push_varint(out, encoded);
    Ok(())
}

fn push_i32_field(out: &mut Vec<u8>, field_number: u32, value: i32) -> Result<(), TensorIOError> {
    let encoded = u64::try_from(value).map_err(|_| TensorIOError::Corrupt {
        reason: format!("ONNX field {field_number} cannot encode negative int32 {value}"),
    })?;
    push_key(out, field_number, ONNX_PROTOBUF_WIRE_VARINT);
    push_varint(out, encoded);
    Ok(())
}

fn push_string_field(out: &mut Vec<u8>, field_number: u32, value: &str) {
    push_bytes_field(out, field_number, value.as_bytes());
}

fn push_message_field(out: &mut Vec<u8>, field_number: u32, message: &[u8]) {
    push_bytes_field(out, field_number, message);
}

fn push_bytes_field(out: &mut Vec<u8>, field_number: u32, bytes: &[u8]) {
    push_key(out, field_number, ONNX_PROTOBUF_WIRE_LENGTH_DELIMITED);
    push_varint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

fn push_f64_field(out: &mut Vec<u8>, field_number: u32, value: f64) {
    push_key(out, field_number, ONNX_PROTOBUF_WIRE_FIXED64);
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_f32_field(out: &mut Vec<u8>, field_number: u32, value: f32) {
    push_key(out, field_number, ONNX_PROTOBUF_WIRE_FIXED32);
    out.extend_from_slice(&value.to_le_bytes());
}

// ── SafeTensors Format Support ──────────────────────────────────────────

use std::borrow::Cow;

use safetensors::tensor::{self as st_tensor, Dtype as StDtype, SafeTensors};

/// Convert FrankenTorch DType to SafeTensors Dtype.
fn ft_dtype_to_st(dtype: DType) -> Result<StDtype, TensorIOError> {
    match dtype {
        DType::F64 => Ok(StDtype::F64),
        DType::F32 => Ok(StDtype::F32),
        DType::F16 => Ok(StDtype::F16),
        DType::BF16 => Ok(StDtype::BF16),
        DType::I64 | DType::I32 | DType::Bool | DType::QInt8 | DType::QUInt8 => {
            Err(TensorIOError::Corrupt {
                reason: format!(
                    "integer/bool/quantized dtypes ({dtype:?}) are not supported by the DenseTensor SafeTensors bridge"
                ),
            })
        }
        DType::Complex64 => Ok(StDtype::C64),
        DType::Complex128 => Err(TensorIOError::Corrupt {
            reason: "SafeTensors has no Complex128 dtype".to_string(),
        }),
    }
}

/// Convert SafeTensors Dtype to FrankenTorch DType.
fn st_dtype_to_ft(dtype: StDtype) -> Result<DType, TensorIOError> {
    match dtype {
        StDtype::F64 => Ok(DType::F64),
        StDtype::F32 => Ok(DType::F32),
        StDtype::F16 => Ok(DType::F16),
        StDtype::BF16 => Ok(DType::BF16),
        StDtype::C64 => Ok(DType::Complex64),
        StDtype::I64 | StDtype::I32 | StDtype::BOOL => Err(TensorIOError::Corrupt {
            reason: format!(
                "integer/bool SafeTensors dtype ({dtype:?}) is unsupported by the DenseTensor loader"
            ),
        }),
        other => Err(TensorIOError::Corrupt {
            reason: format!("unsupported SafeTensors dtype: {other:?}"),
        }),
    }
}

/// Wrapper to implement `safetensors::View` for a `DenseTensor`.
struct TensorViewAdapter<'a> {
    tensor: &'a DenseTensor,
    st_dtype: StDtype,
    storage_start: usize,
    storage_end: usize,
    data_len: usize,
}

impl st_tensor::View for TensorViewAdapter<'_> {
    fn dtype(&self) -> StDtype {
        self.st_dtype
    }

    fn shape(&self) -> &[usize] {
        self.tensor.meta().shape()
    }

    fn data(&self) -> Cow<'_, [u8]> {
        match self.tensor.typed_storage() {
            TensorStorage::F64(v) => {
                let slice = &v[self.storage_start..self.storage_end];
                let mut bytes = Vec::with_capacity(self.data_len);
                for value in slice {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                Cow::Owned(bytes)
            }
            TensorStorage::F64Inline4(v) => {
                let slice = &v[self.storage_start..self.storage_end];
                let mut bytes = Vec::with_capacity(self.data_len);
                for value in slice {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                Cow::Owned(bytes)
            }
            TensorStorage::F32(v) => {
                let slice = &v[self.storage_start..self.storage_end];
                let mut bytes = Vec::with_capacity(self.data_len);
                for value in slice {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                Cow::Owned(bytes)
            }
            TensorStorage::F16(v) => {
                let slice = &v[self.storage_start..self.storage_end];
                let mut bytes = Vec::with_capacity(self.data_len);
                for value in slice {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                Cow::Owned(bytes)
            }
            TensorStorage::BF16(v) => {
                let slice = &v[self.storage_start..self.storage_end];
                let mut bytes = Vec::with_capacity(self.data_len);
                for value in slice {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                Cow::Owned(bytes)
            }
            TensorStorage::Complex64(v) => {
                let slice = &v[self.storage_start..self.storage_end];
                let mut bytes = Vec::with_capacity(self.data_len);
                for value in slice {
                    bytes.extend_from_slice(&value.re.to_le_bytes());
                    bytes.extend_from_slice(&value.im.to_le_bytes());
                }
                Cow::Owned(bytes)
            }
            TensorStorage::Complex128(v) => {
                let slice = &v[self.storage_start..self.storage_end];
                let mut bytes = Vec::with_capacity(self.data_len);
                for value in slice {
                    bytes.extend_from_slice(&value.re.to_le_bytes());
                    bytes.extend_from_slice(&value.im.to_le_bytes());
                }
                Cow::Owned(bytes)
            }
            TensorStorage::QInt8(v) => {
                let slice = &v[self.storage_start..self.storage_end];
                let mut bytes = Vec::with_capacity(self.data_len);
                for value in slice {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                Cow::Owned(bytes)
            }
            TensorStorage::QUInt8(v) => {
                let slice = &v[self.storage_start..self.storage_end];
                Cow::Owned(slice.to_vec())
            }
            TensorStorage::I32(v) => {
                let slice = &v[self.storage_start..self.storage_end];
                let mut bytes = Vec::with_capacity(self.data_len);
                for value in slice {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                Cow::Owned(bytes)
            }
            TensorStorage::I64(v) => {
                let slice = &v[self.storage_start..self.storage_end];
                let mut bytes = Vec::with_capacity(self.data_len);
                for value in slice {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                Cow::Owned(bytes)
            }
            TensorStorage::Bool(v) => {
                let slice = &v[self.storage_start..self.storage_end];
                Cow::Owned(slice.iter().map(|&b| u8::from(b)).collect())
            }
        }
    }

    fn data_len(&self) -> usize {
        self.data_len
    }
}

impl<'a> TensorViewAdapter<'a> {
    fn try_new(
        tensor: &'a DenseTensor,
        st_dtype: StDtype,
        name: &str,
    ) -> Result<Self, TensorIOError> {
        let meta = tensor.meta();
        if !meta.is_contiguous() {
            return Err(TensorIOError::Corrupt {
                reason: format!("safetensors requires contiguous tensor '{name}'"),
            });
        }

        let numel = meta.numel();
        if numel == usize::MAX {
            return Err(TensorIOError::Corrupt {
                reason: format!("safetensors shape overflow for tensor '{name}'"),
            });
        }

        let storage_start = meta.storage_offset();
        let storage_end =
            storage_start
                .checked_add(numel)
                .ok_or_else(|| TensorIOError::Corrupt {
                    reason: format!("safetensors storage span overflow for tensor '{name}'"),
                })?;

        let storage_len = tensor.typed_storage().len();
        if storage_end > storage_len {
            return Err(TensorIOError::Corrupt {
                reason: format!(
                    "safetensors storage span out of range for tensor '{name}': end={storage_end} len={storage_len}"
                ),
            });
        }

        let element_size = meta.dtype().element_size();
        let data_len = numel
            .checked_mul(element_size)
            .ok_or_else(|| TensorIOError::Corrupt {
                reason: format!("safetensors byte length overflow for tensor '{name}'"),
            })?;

        Ok(Self {
            tensor,
            st_dtype,
            storage_start,
            storage_end,
            data_len,
        })
    }
}

enum TypedSafeTensorData<'a> {
    Dense(TensorViewAdapter<'a>),
    I64(&'a [i64]),
    I32(&'a [i32]),
    Bool(&'a [u8]),
}

/// A validated view over an entry's logical storage span. Integer payloads are
/// emitted directly from their native values, never through a floating cast.
struct TypedTensorViewAdapter<'a> {
    shape: &'a [usize],
    st_dtype: StDtype,
    data: TypedSafeTensorData<'a>,
    data_len: usize,
}

impl<'a> TypedTensorViewAdapter<'a> {
    fn try_new(entry: &'a TypedStateEntry, name: &str) -> Result<Self, TensorIOError> {
        let (st_dtype, data, numel, width) = match entry {
            TypedStateEntry::Dense(tensor) => {
                let dtype = ft_dtype_to_st(tensor.meta().dtype())?;
                let view = TensorViewAdapter::try_new(tensor, dtype, name)?;
                (
                    dtype,
                    TypedSafeTensorData::Dense(view),
                    entry.meta().numel(),
                    entry.dtype().element_size(),
                )
            }
            TypedStateEntry::I64(tensor) => {
                let values = tensor.contiguous_values()?;
                (
                    StDtype::I64,
                    TypedSafeTensorData::I64(values),
                    values.len(),
                    8,
                )
            }
            TypedStateEntry::I32(tensor) => {
                let values = tensor.contiguous_values()?;
                (
                    StDtype::I32,
                    TypedSafeTensorData::I32(values),
                    values.len(),
                    4,
                )
            }
            TypedStateEntry::Bool(tensor) => {
                let values = tensor.contiguous_values()?;
                (
                    StDtype::BOOL,
                    TypedSafeTensorData::Bool(values),
                    values.len(),
                    1,
                )
            }
        };
        let data_len = numel
            .checked_mul(width)
            .ok_or_else(|| TensorIOError::Corrupt {
                reason: format!("safetensors byte length overflow for tensor '{name}'"),
            })?;
        Ok(Self {
            shape: entry.meta().shape(),
            st_dtype,
            data,
            data_len,
        })
    }
}

impl st_tensor::View for TypedTensorViewAdapter<'_> {
    fn dtype(&self) -> StDtype {
        self.st_dtype
    }

    fn shape(&self) -> &[usize] {
        self.shape
    }

    fn data(&self) -> Cow<'_, [u8]> {
        match &self.data {
            TypedSafeTensorData::Dense(view) => st_tensor::View::data(view),
            TypedSafeTensorData::I64(values) => {
                let mut bytes = Vec::with_capacity(self.data_len);
                for value in *values {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                Cow::Owned(bytes)
            }
            TypedSafeTensorData::I32(values) => {
                let mut bytes = Vec::with_capacity(self.data_len);
                for value in *values {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                Cow::Owned(bytes)
            }
            TypedSafeTensorData::Bool(values) => Cow::Borrowed(values),
        }
    }

    fn data_len(&self) -> usize {
        self.data_len
    }
}

/// Save a state dict to a file in SafeTensors format.
///
/// SafeTensors is the Hugging Face standard for safe, zero-copy tensor storage.
/// Uses a JSON header with tensor metadata followed by raw binary data.
pub fn save_safetensors<P: AsRef<Path>>(
    state_dict: &BTreeMap<String, DenseTensor>,
    path: P,
    metadata: Option<&std::collections::HashMap<String, String>>,
) -> Result<(), TensorIOError> {
    let path_str = path.as_ref().to_string_lossy().to_string();
    let data = save_safetensors_to_bytes(state_dict, metadata)?;
    std::fs::write(&path, data).map_err(|e| io_err(&path_str, e))?;
    Ok(())
}

/// Serialize a state dict to SafeTensors bytes (no file I/O).
/// Companion to `load_safetensors_from_bytes`; used by fuzz
/// targets and tests that need the round-trip without touching
/// disk. frankentorch-mwl7.
pub fn save_safetensors_to_bytes(
    state_dict: &BTreeMap<String, DenseTensor>,
    metadata: Option<&std::collections::HashMap<String, String>>,
) -> Result<Vec<u8>, TensorIOError> {
    let views: Vec<(String, TensorViewAdapter<'_>)> = state_dict
        .iter()
        .map(|(name, tensor)| {
            let st_dtype = ft_dtype_to_st(tensor.meta().dtype())?;
            let view = TensorViewAdapter::try_new(tensor, st_dtype, name)?;
            Ok((name.clone(), view))
        })
        .collect::<Result<Vec<_>, TensorIOError>>()?;

    st_tensor::serialize(views, metadata.cloned()).map_err(|e| TensorIOError::Corrupt {
        reason: format!("safetensors serialization failed: {e}"),
    })
}

/// Save floating, Complex64, I64, I32, and Boolean tensors together in SafeTensors format.
///
/// All entries are validated and encoded before opening the destination, so an
/// unsupported dtype or invalid layout leaves an existing checkpoint untouched.
/// Complex128 and quantized tensors have no lossless mapping in this bridge.
pub fn save_typed_safetensors<P: AsRef<Path>>(
    state_dict: &BTreeMap<String, TypedStateEntry>,
    path: P,
    metadata: Option<&std::collections::HashMap<String, String>>,
) -> Result<(), TensorIOError> {
    let path_str = path.as_ref().to_string_lossy().to_string();
    let data = save_typed_safetensors_to_bytes(state_dict, metadata)?;
    std::fs::write(&path, data).map_err(|e| io_err(&path_str, e))
}

/// Encode a mixed-dtype SafeTensors state dict without file I/O.
///
/// Floating-point bit patterns and signed integer values are preserved exactly.
/// Only the logical tensor span is saved when storage has a nonzero offset.
pub fn save_typed_safetensors_to_bytes(
    state_dict: &BTreeMap<String, TypedStateEntry>,
    metadata: Option<&std::collections::HashMap<String, String>>,
) -> Result<Vec<u8>, TensorIOError> {
    let views = state_dict
        .iter()
        .map(|(name, entry)| {
            if name == "__metadata__" {
                return Err(TensorIOError::Corrupt {
                    reason: "'__metadata__' is reserved for SafeTensors metadata".to_string(),
                });
            }
            TypedTensorViewAdapter::try_new(entry, name).map(|view| (name.as_str(), view))
        })
        .collect::<Result<Vec<_>, TensorIOError>>()?;
    st_tensor::serialize(views, metadata.cloned()).map_err(|e| TensorIOError::Corrupt {
        reason: format!("safetensors serialization failed: {e}"),
    })
}

/// Load a state dict from a SafeTensors format file.
pub fn load_safetensors<P: AsRef<Path>>(
    path: P,
) -> Result<BTreeMap<String, DenseTensor>, TensorIOError> {
    let path_str = path.as_ref().to_string_lossy().to_string();
    let data = std::fs::read(&path).map_err(|e| io_err(&path_str, e))?;
    load_safetensors_from_bytes(&data)
}

/// Load a state dict from SafeTensors-formatted bytes.
pub fn load_safetensors_from_bytes(
    data: &[u8],
) -> Result<BTreeMap<String, DenseTensor>, TensorIOError> {
    let tensors = SafeTensors::deserialize(data).map_err(|e| TensorIOError::Corrupt {
        reason: format!("safetensors deserialization failed: {e}"),
    })?;

    let mut result = BTreeMap::new();

    for (name, view) in tensors.tensors() {
        let tensor = load_dense_safetensors_view(&name, &view)?;
        result.insert(name, tensor);
    }

    Ok(result)
}

/// Load a mixed floating, Complex64, integer, or Boolean SafeTensors state dict onto the CPU.
pub fn load_typed_safetensors<P: AsRef<Path>>(
    path: P,
) -> Result<BTreeMap<String, TypedStateEntry>, TensorIOError> {
    let path_str = path.as_ref().to_string_lossy().to_string();
    let data = std::fs::read(&path).map_err(|e| io_err(&path_str, e))?;
    load_typed_safetensors_from_bytes(&data)
}

/// Decode a mixed-dtype SafeTensors file without converting integer or Boolean
/// entries into floating tensors. Unsupported dtypes fail the entire load.
pub fn load_typed_safetensors_from_bytes(
    data: &[u8],
) -> Result<BTreeMap<String, TypedStateEntry>, TensorIOError> {
    let tensors = SafeTensors::deserialize(data).map_err(|e| TensorIOError::Corrupt {
        reason: format!("safetensors deserialization failed: {e}"),
    })?;
    let mut result = BTreeMap::new();
    for (name, view) in tensors.tensors() {
        let shape = view.shape();
        let raw_data = view.data();
        let entry = match view.dtype() {
            StDtype::I64 => {
                let numel = validate_safetensors_byte_width(&name, shape, raw_data, 8)?;
                let mut values = Vec::with_capacity(numel);
                for chunk in raw_data.as_chunks::<8>().0 {
                    values.push(i64::from_le_bytes(*chunk));
                }
                TypedStateEntry::I64(DenseI64Tensor::from_contiguous_values(
                    values,
                    shape.to_vec(),
                    Device::Cpu,
                )?)
            }
            StDtype::I32 => {
                let numel = validate_safetensors_byte_width(&name, shape, raw_data, 4)?;
                let mut values = Vec::with_capacity(numel);
                for chunk in raw_data.as_chunks::<4>().0 {
                    values.push(i32::from_le_bytes(*chunk));
                }
                TypedStateEntry::I32(DenseI32Tensor::from_contiguous_values(
                    values,
                    shape.to_vec(),
                    Device::Cpu,
                )?)
            }
            StDtype::BOOL => {
                validate_safetensors_byte_width(&name, shape, raw_data, 1)?;
                let meta = TensorMeta::from_shape(shape.to_vec(), DType::Bool, Device::Cpu);
                TypedStateEntry::Bool(DenseBoolTensor::from_storage(meta, raw_data.to_vec())?)
            }
            _ => TypedStateEntry::Dense(load_dense_safetensors_view(&name, &view)?),
        };
        result.insert(name, entry);
    }
    Ok(result)
}

fn load_dense_safetensors_view(
    name: &str,
    view: &st_tensor::TensorView<'_>,
) -> Result<DenseTensor, TensorIOError> {
    let dtype = st_dtype_to_ft(view.dtype())?;
    let shape = view.shape().to_vec();
    let raw_data = view.data();
    let numel = validate_safetensors_byte_width(name, &shape, raw_data, dtype.element_size())?;
    let meta = TensorMeta::from_shape(shape, dtype, Device::Cpu);
    let tensor = match dtype {
        DType::F64 => {
            let mut values = Vec::with_capacity(numel);
            for chunk in raw_data.as_chunks::<8>().0 {
                values.push(f64::from_le_bytes(*chunk));
            }
            DenseTensor::from_storage(meta, values)?
        }
        DType::F32 => {
            let mut values = Vec::with_capacity(numel);
            for chunk in raw_data.as_chunks::<4>().0 {
                values.push(f32::from_le_bytes(*chunk));
            }
            DenseTensor::from_storage_f32(meta, values)?
        }
        DType::F16 => {
            let mut values = Vec::with_capacity(numel);
            for chunk in raw_data.as_chunks::<2>().0 {
                values.push(Float16::from_le_bytes(*chunk));
            }
            DenseTensor::from_storage_f16(meta, values)?
        }
        DType::BF16 => {
            let mut values = Vec::with_capacity(numel);
            for chunk in raw_data.as_chunks::<2>().0 {
                values.push(BFloat16::from_le_bytes(*chunk));
            }
            DenseTensor::from_storage_bf16(meta, values)?
        }
        DType::Complex64 => {
            DenseTensor::from_storage_complex64(meta, decode_complex64_values(raw_data))?
        }
        _ => {
            return Err(TensorIOError::Corrupt {
                reason: format!("unsupported dtype in SafeTensors file: {dtype:?}"),
            });
        }
    };
    Ok(tensor)
}

fn validate_safetensors_byte_width(
    name: &str,
    shape: &[usize],
    raw_data: &[u8],
    element_width: usize,
) -> Result<usize, TensorIOError> {
    let numel = shape.iter().try_fold(1usize, |acc, &dim| {
        acc.checked_mul(dim).ok_or_else(|| TensorIOError::Corrupt {
            reason: format!("shape overflow in SafeTensors tensor '{name}'"),
        })
    })?;
    let expected_bytes =
        numel
            .checked_mul(element_width)
            .ok_or_else(|| TensorIOError::Corrupt {
                reason: format!("byte width overflow in SafeTensors tensor '{name}'"),
            })?;

    if raw_data.len() != expected_bytes {
        return Err(TensorIOError::Corrupt {
            reason: format!(
                "invalid payload width in SafeTensors tensor '{name}': expected={expected_bytes} actual={}",
                raw_data.len()
            ),
        });
    }

    Ok(numel)
}

/// Load SafeTensors metadata (the string-to-string map) from a file.
pub fn load_safetensors_metadata<P: AsRef<Path>>(
    path: P,
) -> Result<Option<std::collections::HashMap<String, String>>, TensorIOError> {
    let path_str = path.as_ref().to_string_lossy().to_string();
    let data = std::fs::read(&path).map_err(|e| io_err(&path_str, e))?;
    let (_header_size, metadata) =
        SafeTensors::read_metadata(&data).map_err(|e| TensorIOError::Corrupt {
            reason: format!("safetensors metadata read failed: {e}"),
        })?;

    Ok(metadata.metadata().clone())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use proptest::prelude::*;
    use serde_json::json;

    use super::{
        CheckpointMode, DecodeMode, SerializeError, SnapshotEntry, decode_checkpoint,
        decode_snapshot, encode_checkpoint, encode_snapshot, generate_raptorq_sidecar,
        normalize_entries,
    };

    fn det_seed(parts: &[u64]) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for value in parts {
            for byte in value.to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        hash
    }

    fn snapshot_digest(entries: &[SnapshotEntry]) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for entry in entries {
            for byte in (entry.node_id as u64).to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
            for byte in entry.value.to_bits().to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
            if let Some(grad) = entry.grad {
                hash ^= 1;
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
                for byte in grad.to_bits().to_le_bytes() {
                    hash ^= u64::from(byte);
                    hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
                }
            } else {
                hash ^= 0;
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
        log.insert("ts_utc".to_string(), "1970-01-01T00:00:00Z".to_string());
        log.insert("suite_id".to_string(), "ft_serialize_property".to_string());
        log.insert("test_id".to_string(), test_id.to_string());
        log.insert("packet_id".to_string(), "FT-P2C-006".to_string());
        log.insert(
            "fixture_id".to_string(),
            "serialization_property_generated".to_string(),
        );
        log.insert(
            "scenario_id".to_string(),
            format!("serialization_property/{mode}:{test_id}"),
        );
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
            "det64:ft-serialize-test".to_string(),
        );
        log.insert(
            "artifact_refs".to_string(),
            "artifacts/phase2c/FT-P2C-006/unit_property_quality_report_v1.json".to_string(),
        );
        log.insert(
            "replay_command".to_string(),
            "cargo test -p ft-serialize -- --nocapture".to_string(),
        );
        log.insert("duration_ms".to_string(), "0".to_string());
        log.insert("outcome".to_string(), "pass".to_string());
        log.insert("contract_id".to_string(), reason_code.to_string());
        log.insert("shrink_trace".to_string(), "none".to_string());
        log.insert("reason_code".to_string(), reason_code.to_string());
        log
    }

    #[test]
    fn bytes_to_array_reports_corrupt_for_short_slice() {
        let err = super::bytes_to_array::<4>(&[1, 2, 3], "short slice")
            .expect_err("short slice should be rejected");
        assert_eq!(
            err,
            super::TensorIOError::Corrupt {
                reason: "short slice".to_string(),
            }
        );
    }

    #[test]
    fn read_fixed_bytes_reports_corrupt_for_truncated_input() {
        let mut pos = 0;
        let err = super::read_fixed_bytes::<8>(&[1, 2, 3, 4], &mut pos, "truncated bytes")
            .expect_err("truncated bytes should be rejected");
        assert_eq!(
            err,
            super::TensorIOError::Corrupt {
                reason: "truncated bytes".to_string(),
            }
        );
        assert_eq!(pos, 0);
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

    fn snapshot_entry_strategy() -> impl Strategy<Value = SnapshotEntry> {
        (
            0usize..128usize,
            -1_000.0f64..1_000.0f64,
            proptest::option::of(-1_000.0f64..1_000.0f64),
        )
            .prop_map(|(node_id, value, grad)| SnapshotEntry {
                node_id,
                value,
                grad,
            })
    }

    fn generate_sidecar_with_retry(
        payload: &str,
        repair_symbols: usize,
    ) -> Result<(super::RaptorQSidecar, super::DecodeProofArtifact), SerializeError> {
        let mut budgets = Vec::with_capacity(7);
        budgets.push(repair_symbols.max(1));
        for fallback in [4usize, 8, 16, 32, 64, 128] {
            if !budgets.contains(&fallback) {
                budgets.push(fallback);
            }
        }

        let mut last_error = None;
        for budget in budgets {
            match generate_raptorq_sidecar(payload, budget) {
                Ok(result) => return Ok(result),
                Err(err) => last_error = Some(err),
            }
        }

        Err(
            last_error.unwrap_or_else(|| SerializeError::RaptorQFailure {
                reason: "sidecar generation attempts exhausted".to_string(),
            }),
        )
    }

    #[test]
    fn checkpoint_round_trip_strict_works() {
        let entries = vec![
            SnapshotEntry {
                node_id: 1,
                value: 3.0,
                grad: Some(2.0),
            },
            SnapshotEntry {
                node_id: 0,
                value: 2.0,
                grad: None,
            },
        ];

        let encoded =
            encode_checkpoint(&entries, CheckpointMode::Strict).expect("strict encode should work");
        let decoded = decode_checkpoint(&encoded, DecodeMode::Strict).expect("strict decode");

        assert_eq!(decoded.entries[0].node_id, 0);
        assert_eq!(decoded.entries[0].value, 2.0);
        assert_eq!(decoded.entries[0].grad, None);
        assert_eq!(decoded.entries[1].node_id, 1);
        assert_eq!(decoded.entries[1].value, 3.0);
        assert_eq!(decoded.entries[1].grad, Some(2.0));
    }

    #[test]
    fn checkpoint_strict_json_contract_snapshot() {
        let entries = vec![
            SnapshotEntry {
                node_id: 7,
                value: -0.5,
                grad: Some(1.25),
            },
            SnapshotEntry {
                node_id: 3,
                value: 1.0,
                grad: None,
            },
            SnapshotEntry {
                node_id: 7,
                value: 2.0,
                grad: Some(-3.5),
            },
        ];

        let encoded =
            encode_checkpoint(&entries, CheckpointMode::Strict).expect("strict encode should work");
        let pretty = serde_json::to_string_pretty(
            &serde_json::from_str::<serde_json::Value>(&encoded)
                .expect("strict checkpoint JSON must parse"),
        )
        .expect("pretty checkpoint JSON should serialize");

        insta::assert_snapshot!("strict_checkpoint_json_contract", pretty);
    }

    #[test]
    fn checkpoint_hardened_json_contract_snapshot() {
        // Golden snapshot for the Hardened-mode checkpoint envelope.
        // The Strict counterpart freezes the JSON contract for
        // schema_version, entry canonicalization, and the det64
        // source_hash; this companion locks the Hardened mode wire
        // format so a future schema change to either mode is forced
        // through a snapshot review. Reuses the same input fixture
        // as the strict test so any divergence is purely
        // mode-attributable (mode tag + a distinct det64 hash via
        // the schema_version=2 path).
        let entries = vec![
            SnapshotEntry {
                node_id: 7,
                value: -0.5,
                grad: Some(1.25),
            },
            SnapshotEntry {
                node_id: 3,
                value: 1.0,
                grad: None,
            },
            SnapshotEntry {
                node_id: 7,
                value: 2.0,
                grad: Some(-3.5),
            },
        ];

        let encoded = encode_checkpoint(&entries, CheckpointMode::Hardened)
            .expect("hardened encode should work");
        let pretty = serde_json::to_string_pretty(
            &serde_json::from_str::<serde_json::Value>(&encoded)
                .expect("hardened checkpoint JSON must parse"),
        )
        .expect("pretty checkpoint JSON should serialize");

        insta::assert_snapshot!("hardened_checkpoint_json_contract", pretty);
    }

    #[test]
    fn decode_proof_artifact_json_contract_snapshot() {
        // Companion to raptorq_sidecar_json_contract_snapshot (uptn).
        // DecodeProofArtifact is the deterministic proof half of the
        // pair returned by generate_raptorq_sidecar — same fixture,
        // different struct. The existing raptorq fuzz target asserts
        // proof == proof_repeat across re-invocations, so this
        // snapshot is stable. Pins schema_version, source_hash,
        // proof_hash, proof_hash_hex, received_symbol_count,
        // recovered_bytes. Tracked under frankentorch-6jfc.
        let (_sidecar, proof) = generate_raptorq_sidecar("hello frankentorch", 4)
            .expect("raptorq sidecar generation should succeed");
        // proof_hash / proof_hash_hex come from asupersync::raptorq's
        // proof.content_hash(), an implementation detail that is NOT stable across
        // asupersync versions (it drifted with the 0.3.4 upgrade and differs
        // across build environments), so it must not be pinned as a cross-version
        // golden. Pin the payload-derived schema contract here and redact the
        // version-dependent hash; in-process determinism + non-zero are asserted
        // below (and in decode_proof_hash_is_deterministic). frankentorch-fgw0u.
        assert_ne!(proof.proof_hash, 0, "proof_hash must be populated");
        let (_sidecar_repeat, proof_repeat) = generate_raptorq_sidecar("hello frankentorch", 4)
            .expect("raptorq sidecar regeneration should succeed");
        assert_eq!(
            proof.proof_hash, proof_repeat.proof_hash,
            "proof_hash must be deterministic within a build"
        );
        let mut value = serde_json::to_value(&proof).expect("proof serializes to Value");
        value["proof_hash"] = json!("<asupersync-version-dependent>");
        value["proof_hash_hex"] = json!("<asupersync-version-dependent>");
        let pretty =
            serde_json::to_string_pretty(&value).expect("pretty proof JSON should serialize");
        insta::assert_snapshot!("decode_proof_artifact_json_contract", pretty);
    }

    #[test]
    fn raptorq_sidecar_json_contract_snapshot() {
        // Golden snapshot of the RaptorQSidecar wire-format contract
        // for a fixed payload + repair_symbols. generate_raptorq_sidecar
        // is deterministic (the existing raptorq fuzz target asserts
        // sidecar == sidecar_repeat across re-invocations) so this
        // snapshot is stable. Companion to the strict/hardened
        // checkpoint envelope snapshots (mkgv/it5r/cn68v).
        // Tracked under frankentorch-uptn.
        let (sidecar, _proof) = generate_raptorq_sidecar("hello frankentorch", 4)
            .expect("raptorq sidecar generation should succeed");
        let pretty = serde_json::to_string_pretty(
            &serde_json::to_value(&sidecar).expect("sidecar serializes to Value"),
        )
        .expect("pretty sidecar JSON should serialize");
        insta::assert_snapshot!("raptorq_sidecar_json_contract", pretty);
    }

    #[test]
    fn strict_decode_canonicalizes_entry_order() {
        let entries = vec![
            SnapshotEntry {
                node_id: 2,
                value: 20.0,
                grad: None,
            },
            SnapshotEntry {
                node_id: 0,
                value: 0.0,
                grad: Some(1.0),
            },
            SnapshotEntry {
                node_id: 1,
                value: 10.0,
                grad: None,
            },
        ];
        let encoded =
            encode_checkpoint(&entries, CheckpointMode::Strict).expect("strict encode should work");
        let mut payload: serde_json::Value =
            serde_json::from_str(&encoded).expect("valid encoded checkpoint");
        let mut reversed_entries = payload["entries"]
            .as_array()
            .expect("entries must be an array")
            .clone();
        reversed_entries.reverse();
        payload["entries"] = serde_json::Value::Array(reversed_entries);

        let decoded = decode_checkpoint(payload.to_string().as_str(), DecodeMode::Strict)
            .expect("strict decode should canonicalize entry order");
        let node_ids: Vec<usize> = decoded.entries.iter().map(|entry| entry.node_id).collect();
        assert_eq!(node_ids, vec![0, 1, 2]);
    }

    #[test]
    fn hardened_decode_canonicalizes_entry_order() {
        let entries = vec![
            SnapshotEntry {
                node_id: 4,
                value: 4.0,
                grad: None,
            },
            SnapshotEntry {
                node_id: 3,
                value: 3.0,
                grad: Some(0.5),
            },
        ];
        let encoded = encode_checkpoint(&entries, CheckpointMode::Hardened)
            .expect("hardened encode should work");
        let mut payload: serde_json::Value =
            serde_json::from_str(&encoded).expect("valid encoded checkpoint");
        let mut reversed_entries = payload["entries"]
            .as_array()
            .expect("entries must be an array")
            .clone();
        reversed_entries.reverse();
        payload["entries"] = serde_json::Value::Array(reversed_entries);

        let decoded = decode_checkpoint(payload.to_string().as_str(), DecodeMode::Hardened)
            .expect("hardened decode should canonicalize entry order");
        let node_ids: Vec<usize> = decoded.entries.iter().map(|entry| entry.node_id).collect();
        assert_eq!(node_ids, vec![3, 4]);
    }

    #[test]
    fn strict_unknown_field_fail_closed() {
        let payload = json!({
            "schema_version": 1,
            "mode": "strict",
            "entries": [],
            "source_hash": "det64:0000000000000000",
            "extra": "boom"
        })
        .to_string();

        let err = decode_checkpoint(&payload, DecodeMode::Strict).expect_err("must fail");
        assert!(err.to_string().contains("unknown field"));
    }

    #[test]
    fn strict_unknown_field_diagnostic_snapshot() {
        // Companion to hardened_malformed_payload_diagnostic_snapshot:
        // pin the EXACT strict-mode unknown-field diagnostic for the
        // same {extra: "boom"} fixture used by
        // strict_unknown_field_fail_closed. Strict mode flows the
        // payload through serde with deny_unknown_fields, so the
        // wording is determined by serde — a serde upgrade or
        // deserializer swap could reword the diagnostic without
        // breaking the contains() substring check upstream.
        // Tracked under frankentorch-it5r.
        let payload = json!({
            "schema_version": 1,
            "mode": "strict",
            "entries": [],
            "source_hash": "det64:0000000000000000",
            "extra": "boom"
        })
        .to_string();
        let err = decode_checkpoint(&payload, DecodeMode::Strict).expect_err("must fail");
        insta::assert_snapshot!("strict_unknown_field_diagnostic", err.to_string());
    }

    #[test]
    fn hardened_malformed_payload_returns_bounded_diagnostic() {
        let err = decode_checkpoint("{ not json", DecodeMode::Hardened).expect_err("must fail");
        let msg = err.to_string();
        assert!(msg.contains("invalid json"));
        assert!(msg.len() < 320);
    }

    #[test]
    fn hardened_malformed_payload_diagnostic_snapshot() {
        // Golden snapshot of the EXACT diagnostic for a fixed
        // malformed input. The companion bounded-length contract
        // (hardened_malformed_payload_returns_bounded_diagnostic)
        // pins the < 320-char budget; this snapshot pins the
        // wording. Downstream UIs and log scrapers may pattern-match
        // on this diagnostic, so any change must go through snapshot
        // review. Tracked under frankentorch-mkgv.
        let err = decode_checkpoint("{ not json", DecodeMode::Hardened).expect_err("must fail");
        insta::assert_snapshot!("hardened_malformed_payload_diagnostic", err.to_string());
    }

    #[test]
    fn version_mismatch_is_fail_closed() {
        let entries = vec![SnapshotEntry {
            node_id: 0,
            value: 2.0,
            grad: Some(1.0),
        }];
        let encoded =
            encode_checkpoint(&entries, CheckpointMode::Strict).expect("strict encode should work");
        let mut payload: serde_json::Value =
            serde_json::from_str(&encoded).expect("valid encoded checkpoint");
        payload["schema_version"] = json!(2);

        let err = decode_checkpoint(payload.to_string().as_str(), DecodeMode::Strict)
            .expect_err("version mismatch should fail");
        assert!(err.to_string().contains("schema version mismatch"));
    }

    #[test]
    fn version_mismatch_diagnostic_snapshot() {
        // Companion to the existing version_mismatch_is_fail_closed
        // substring test. Pin the EXACT diagnostic — downstream
        // loaders may pattern-match on the wording (offering
        // 'upgrade to schema vN' guidance), and a wording change
        // would ship silently if only the contains() check were
        // present. Tracked under frankentorch-yfpo.
        let entries = vec![SnapshotEntry {
            node_id: 0,
            value: 2.0,
            grad: Some(1.0),
        }];
        let encoded =
            encode_checkpoint(&entries, CheckpointMode::Strict).expect("strict encode should work");
        let mut payload: serde_json::Value =
            serde_json::from_str(&encoded).expect("valid encoded checkpoint");
        payload["schema_version"] = json!(2);
        let err = decode_checkpoint(payload.to_string().as_str(), DecodeMode::Strict)
            .expect_err("version mismatch should fail");
        insta::assert_snapshot!("version_mismatch_diagnostic", err.to_string());
    }

    #[test]
    fn checksum_mismatch_is_fail_closed() {
        let entries = vec![SnapshotEntry {
            node_id: 0,
            value: 2.0,
            grad: Some(1.0),
        }];
        let encoded =
            encode_checkpoint(&entries, CheckpointMode::Strict).expect("strict encode should work");
        let mut payload: serde_json::Value =
            serde_json::from_str(&encoded).expect("valid encoded checkpoint");
        payload["source_hash"] = json!("det64:deadbeefdeadbeef");

        let err = decode_checkpoint(payload.to_string().as_str(), DecodeMode::Strict)
            .expect_err("checksum mismatch should fail");
        assert!(err.to_string().contains("checksum mismatch"));
    }

    #[test]
    fn encode_checkpoint_rejects_non_finite_value() {
        let entries = vec![SnapshotEntry {
            node_id: 9,
            value: f64::NAN,
            grad: Some(1.0),
        }];

        let err = encode_checkpoint(&entries, CheckpointMode::Strict)
            .expect_err("non-finite checkpoint value must fail before JSON encoding");

        assert!(matches!(err, SerializeError::IncompatiblePayload { .. }));
        assert!(err.to_string().contains("field=value"));
        assert!(err.to_string().contains("node_id=9"));
    }

    #[test]
    fn encode_checkpoint_rejects_non_finite_grad() {
        let entries = vec![SnapshotEntry {
            node_id: 10,
            value: 1.0,
            grad: Some(f64::INFINITY),
        }];

        let err = encode_checkpoint(&entries, CheckpointMode::Hardened)
            .expect_err("non-finite checkpoint grad must fail before JSON encoding");

        assert!(matches!(err, SerializeError::IncompatiblePayload { .. }));
        assert!(err.to_string().contains("field=grad"));
        assert!(err.to_string().contains("node_id=10"));
    }

    #[test]
    fn strict_oversized_payload_is_fail_closed() {
        let payload = "x".repeat(super::MAX_CHECKPOINT_PAYLOAD_BYTES + 1);
        let err = decode_checkpoint(payload.as_str(), DecodeMode::Strict)
            .expect_err("oversized payload must fail");
        assert!(matches!(err, SerializeError::IncompatiblePayload { .. }));
        assert!(err.to_string().contains("exceeds max bytes"));
    }

    #[test]
    fn hardened_oversized_payload_is_fail_closed() {
        let payload = "x".repeat(super::MAX_CHECKPOINT_PAYLOAD_BYTES + 1);
        let err = decode_checkpoint(payload.as_str(), DecodeMode::Hardened)
            .expect_err("oversized payload must fail");
        assert!(matches!(err, SerializeError::IncompatiblePayload { .. }));
        assert!(err.to_string().contains("exceeds max bytes"));
    }

    #[test]
    fn raptorq_sidecar_rejects_repair_symbols_above_max() {
        // Closes bead frankentorch-6q4m: passing usize::MAX or any
        // value above MAX_RAPTORQ_REPAIR_SYMBOLS used to flow into
        // asupersync's emit_repair which preallocates
        // Vec::with_capacity(count) (potential OOM) and uses
        // u32::try_from(i).expect(...) inside the loop (panic for
        // i > u32::MAX). Now generate_raptorq_sidecar fails closed
        // with IncompatiblePayload before any allocation happens.
        let entries = vec![SnapshotEntry {
            node_id: 0,
            value: 1.0,
            grad: None,
        }];
        let payload = encode_checkpoint(&entries, CheckpointMode::Strict).expect("strict encode");

        // Just above the bound.
        let err = super::generate_raptorq_sidecar(&payload, super::MAX_RAPTORQ_REPAIR_SYMBOLS + 1)
            .expect_err("repair_symbols just above max must be rejected");
        assert!(
            matches!(err, super::SerializeError::IncompatiblePayload { .. }),
            "expected IncompatiblePayload, got {err:?}"
        );

        // u32::MAX + 1 (the symbolic asupersync u32::try_from boundary).
        let u32_overflow: usize = (u32::MAX as usize).saturating_add(1);
        if u32_overflow > super::MAX_RAPTORQ_REPAIR_SYMBOLS {
            let err = super::generate_raptorq_sidecar(&payload, u32_overflow)
                .expect_err("u32::MAX + 1 must be rejected");
            assert!(matches!(
                err,
                super::SerializeError::IncompatiblePayload { .. }
            ));
        }

        // usize::MAX — the worst-case OOM trigger.
        let err = super::generate_raptorq_sidecar(&payload, usize::MAX)
            .expect_err("usize::MAX must be rejected");
        let msg = format!("{err:?}");
        assert!(
            msg.contains(&format!("{}", super::MAX_RAPTORQ_REPAIR_SYMBOLS)),
            "rejection message should mention the cap, got {msg}"
        );

        // Boundary: exactly MAX is accepted (sanity that we didn't
        // tighten beyond what existing callers can use).
        let _result = super::generate_raptorq_sidecar(&payload, super::MAX_RAPTORQ_REPAIR_SYMBOLS);
        // We don't assert success because the encoder might still
        // refuse for unrelated reasons on tiny payloads, but it
        // must not be an IncompatiblePayload(over-cap) error.
        if let Err(super::SerializeError::IncompatiblePayload { reason }) = &_result {
            assert!(
                !reason.contains("exceeds max"),
                "MAX value should not be rejected by the cap itself, got: {reason}"
            );
        }
    }

    #[test]
    fn sidecar_generation_and_decode_proof_are_available() {
        let entries = vec![
            SnapshotEntry {
                node_id: 0,
                value: 2.0,
                grad: Some(1.0),
            },
            SnapshotEntry {
                node_id: 1,
                value: 3.0,
                grad: Some(2.0),
            },
        ];
        let payload =
            encode_checkpoint(&entries, CheckpointMode::Strict).expect("strict encode should work");

        let (sidecar, proof) =
            generate_sidecar_with_retry(&payload, 4).expect("sidecar generation should succeed");

        assert!(sidecar.repair_symbol_count >= 1);
        assert!(sidecar.constraints_symbol_count >= 1);
        assert!(proof.proof_hash > 0);
        assert_eq!(proof.recovered_bytes, payload.len());
    }

    #[test]
    fn decode_proof_hash_is_deterministic() {
        let entries = vec![
            SnapshotEntry {
                node_id: 0,
                value: 2.0,
                grad: Some(1.0),
            },
            SnapshotEntry {
                node_id: 1,
                value: 3.0,
                grad: Some(2.0),
            },
        ];
        let payload =
            encode_checkpoint(&entries, CheckpointMode::Strict).expect("strict encode should work");

        let (_, proof_a) =
            generate_sidecar_with_retry(&payload, 4).expect("first sidecar generation should work");
        let (_, proof_b) = generate_sidecar_with_retry(&payload, 4)
            .expect("second sidecar generation should work");

        assert_eq!(proof_a.proof_hash, proof_b.proof_hash);
    }

    #[derive(Debug)]
    struct TestProtoField {
        number: u32,
        value: TestProtoValue,
    }

    #[derive(Debug)]
    enum TestProtoValue {
        Varint(u64),
        Fixed32(u32),
        Fixed64(u64),
        Bytes(Vec<u8>),
    }

    fn read_test_varint(data: &[u8], pos: &mut usize) -> u64 {
        let mut result = 0_u64;
        let mut shift = 0_u32;
        loop {
            let byte = *data.get(*pos).expect("truncated varint");
            *pos += 1;
            result |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return result;
            }
            shift += 7;
            assert!(shift < 64, "varint overflow");
        }
    }

    fn read_test_bytes<const N: usize>(data: &[u8], pos: &mut usize) -> [u8; N] {
        let end = pos.checked_add(N).expect("test fixed-width overflow");
        let bytes: [u8; N] = data
            .get(*pos..end)
            .expect("truncated fixed-width field")
            .try_into()
            .expect("fixed-width slice length");
        *pos = end;
        bytes
    }

    fn parse_test_proto(data: &[u8]) -> Vec<TestProtoField> {
        parse_test_proto_result(data).expect("test protobuf should parse")
    }

    fn parse_test_proto_result(data: &[u8]) -> Result<Vec<TestProtoField>, String> {
        let mut pos = 0_usize;
        let mut fields = Vec::new();
        while pos < data.len() {
            let key = read_test_varint(data, &mut pos);
            let number = u32::try_from(key >> 3).expect("field number fits u32");
            let wire_type = key & 0x07;
            let value = match wire_type {
                0 => TestProtoValue::Varint(read_test_varint(data, &mut pos)),
                1 => TestProtoValue::Fixed64(u64::from_le_bytes(read_test_bytes(data, &mut pos))),
                2 => {
                    let len = usize::try_from(read_test_varint(data, &mut pos))
                        .expect("length fits usize");
                    let end = pos.checked_add(len).expect("length overflow");
                    let bytes = data.get(pos..end).expect("truncated bytes field").to_vec();
                    pos = end;
                    TestProtoValue::Bytes(bytes)
                }
                5 => TestProtoValue::Fixed32(u32::from_le_bytes(read_test_bytes(data, &mut pos))),
                other => return Err(format!("unsupported wire type {other}")),
            };
            fields.push(TestProtoField { number, value });
        }
        Ok(fields)
    }

    fn proto_varints(fields: &[TestProtoField], number: u32) -> Vec<u64> {
        fields
            .iter()
            .filter_map(|field| match (&field.value, field.number == number) {
                (TestProtoValue::Varint(value), true) => Some(*value),
                _ => None,
            })
            .collect()
    }

    fn proto_strings(fields: &[TestProtoField], number: u32) -> Vec<String> {
        fields
            .iter()
            .filter_map(|field| match (&field.value, field.number == number) {
                (TestProtoValue::Bytes(value), true) => {
                    Some(String::from_utf8(value.clone()).expect("utf8 string field"))
                }
                _ => None,
            })
            .collect()
    }

    fn proto_messages(fields: &[TestProtoField], number: u32) -> Vec<Vec<u8>> {
        fields
            .iter()
            .filter_map(|field| match (&field.value, field.number == number) {
                (TestProtoValue::Bytes(value), true) => Some(value.clone()),
                _ => None,
            })
            .collect()
    }

    fn proto_f64s(fields: &[TestProtoField], number: u32) -> Vec<f64> {
        fields
            .iter()
            .filter_map(|field| match (&field.value, field.number == number) {
                (TestProtoValue::Fixed64(value), true) => {
                    Some(f64::from_le_bytes(value.to_le_bytes()))
                }
                _ => None,
            })
            .collect()
    }

    fn proto_f32s(fields: &[TestProtoField], number: u32) -> Vec<f32> {
        fields
            .iter()
            .filter_map(|field| match (&field.value, field.number == number) {
                (TestProtoValue::Fixed32(value), true) => {
                    Some(f32::from_le_bytes(value.to_le_bytes()))
                }
                _ => None,
            })
            .collect()
    }

    fn value_info_shape(value_info: &[u8]) -> (String, u64, Vec<String>) {
        let value_fields = parse_test_proto(value_info);
        let name = proto_strings(&value_fields, 1)
            .into_iter()
            .next()
            .expect("value info name");
        let type_proto = proto_messages(&value_fields, 2)
            .into_iter()
            .next()
            .expect("value info type");
        let type_fields = parse_test_proto(&type_proto);
        let tensor_type = proto_messages(&type_fields, 1)
            .into_iter()
            .next()
            .expect("tensor type");
        let tensor_fields = parse_test_proto(&tensor_type);
        let elem_type = proto_varints(&tensor_fields, 1)
            .into_iter()
            .next()
            .expect("elem type");
        let shape = proto_messages(&tensor_fields, 2)
            .into_iter()
            .next()
            .expect("tensor shape");
        let shape_fields = parse_test_proto(&shape);
        let dims = proto_messages(&shape_fields, 1)
            .into_iter()
            .map(|dim| {
                let fields = parse_test_proto(&dim);
                if let Some(value) = proto_varints(&fields, 1).into_iter().next() {
                    value.to_string()
                } else {
                    proto_strings(&fields, 2)
                        .into_iter()
                        .next()
                        .expect("dim value or param")
                }
            })
            .collect();
        (name, elem_type, dims)
    }

    #[test]
    fn sequential_onnx_gelu_lowering_uses_graph_dtype_and_opset() {
        use super::{OnnxActivation, OnnxLayerSpec, OnnxSequentialExportConfig};
        use ft_core::{DenseTensor, Device};
        use std::collections::BTreeSet;

        for weight in [
            DenseTensor::from_contiguous_values_f32(vec![1.0], vec![1, 1], Device::Cpu).unwrap(),
            DenseTensor::from_contiguous_values(vec![1.0], vec![1, 1], Device::Cpu).unwrap(),
        ] {
            let is_f32 = weight.meta().dtype() == super::DType::F32;
            let gelu = OnnxLayerSpec::Activation {
                name: "activation".into(),
                kind: OnnxActivation::Gelu,
            };
            let layers = [
                gelu,
                OnnxLayerSpec::Linear {
                    name: "w".into(),
                    weight,
                    bias: None,
                },
                OnnxLayerSpec::Activation {
                    name: "output_activation".into(),
                    kind: OnnxActivation::Gelu,
                },
            ];
            let mut config = OnnxSequentialExportConfig::new("net", "__ft_gelu/one", "y");
            for opset in [8, 9, 17, 19, 20] {
                config.opset_version = opset;
                let result = super::export_sequential_onnx_to_bytes(&config, &layers);
                if opset == 8 {
                    assert!(result.unwrap_err().to_string().contains("opset 9"));
                    continue;
                }
                let model = parse_test_proto(&result.unwrap());
                let graph = parse_test_proto(&proto_messages(&model, 7)[0]);
                let mut defined = BTreeSet::from([config.input_name.clone()]);
                let mut constants = Vec::new();
                for initializer in proto_messages(&graph, 5) {
                    let tensor = parse_test_proto(&initializer);
                    assert!(defined.insert(proto_strings(&tensor, 8).remove(0)));
                    if proto_varints(&tensor, 1).is_empty() {
                        assert_eq!(proto_varints(&tensor, 2), [if is_f32 { 1 } else { 11 }]);
                        if is_f32 {
                            constants.extend(proto_f32s(&tensor, 4).into_iter().map(f64::from));
                        } else {
                            constants.extend(proto_f64s(&tensor, 10));
                        }
                    }
                }
                let mut ops = Vec::new();
                for bytes in proto_messages(&graph, 1) {
                    let node = parse_test_proto(&bytes);
                    for input in proto_strings(&node, 1) {
                        assert!(defined.contains(&input), "undefined ONNX value {input}");
                    }
                    for output in proto_strings(&node, 2) {
                        assert!(
                            defined.insert(output.clone()),
                            "duplicate ONNX value {output}"
                        );
                    }
                    ops.extend(proto_strings(&node, 4));
                }
                assert!(defined.contains("y"));
                if opset < 20 {
                    assert_eq!(
                        ops,
                        [
                            "Div", "Erf", "Add", "Mul", "Mul", "MatMul", "Div", "Erf", "Add",
                            "Mul", "Mul"
                        ]
                    );
                    let sqrt_two = if is_f32 {
                        f64::from(std::f32::consts::SQRT_2)
                    } else {
                        std::f64::consts::SQRT_2
                    };
                    assert_eq!(constants, [sqrt_two, 1.0, 0.5]);
                } else {
                    assert_eq!(ops, ["Gelu", "MatMul", "Gelu"]);
                    assert!(constants.is_empty());
                }
            }
        }
    }

    #[test]
    fn sequential_onnx_layer_norm_requires_opset_17() {
        use super::{OnnxLayerSpec, OnnxSequentialExportConfig};
        use ft_core::{DenseTensor, Device};

        let layers = [OnnxLayerSpec::LayerNorm {
            name: "norm".into(),
            weight: DenseTensor::from_contiguous_values(vec![1.0], vec![1], Device::Cpu).unwrap(),
            bias: None,
            eps: 1e-5,
        }];
        let mut config = OnnxSequentialExportConfig::new("net", "x", "y");
        config.opset_version = 16;
        let err = super::export_sequential_onnx_to_bytes(&config, &layers).unwrap_err();
        assert!(err.to_string().contains("opset 17"));
        config.opset_version = 17;
        super::export_sequential_onnx_to_bytes(&config, &layers).unwrap();
    }

    #[test]
    fn linear_onnx_export_encodes_valid_graph_proto() {
        use ft_core::{DenseTensor, Device};

        let weight = DenseTensor::from_contiguous_values(
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            vec![2, 3],
            Device::Cpu,
        )
        .expect("weight tensor");
        let bias = DenseTensor::from_contiguous_values(vec![0.5, -0.25], vec![2], Device::Cpu)
            .expect("bias tensor");
        let config =
            super::OnnxLinearExportConfig::new("linear_graph", "input", "output", "linear.weight");
        let encoded = super::export_linear_onnx_to_bytes(&config, &weight, Some(&bias))
            .expect("linear ONNX export should succeed");

        let model = parse_test_proto(&encoded);
        assert_eq!(
            proto_varints(&model, 1),
            vec![super::ONNX_IR_VERSION as u64]
        );
        assert_eq!(proto_strings(&model, 2), vec!["frankentorch".to_string()]);

        let opset = proto_messages(&model, 8)
            .into_iter()
            .next()
            .expect("opset import");
        assert_eq!(
            proto_varints(&parse_test_proto(&opset), 2),
            vec![super::ONNX_DEFAULT_OPSET_VERSION as u64]
        );

        let graph = proto_messages(&model, 7).into_iter().next().expect("graph");
        let graph_fields = parse_test_proto(&graph);
        assert_eq!(
            proto_strings(&graph_fields, 2),
            vec!["linear_graph".to_string()]
        );

        let node_ops: Vec<String> = proto_messages(&graph_fields, 1)
            .iter()
            .map(|node| {
                proto_strings(&parse_test_proto(node), 4)
                    .into_iter()
                    .next()
                    .expect("node op_type")
            })
            .collect();
        assert_eq!(node_ops, vec!["MatMul".to_string(), "Add".to_string()]);

        let initializers = proto_messages(&graph_fields, 5);
        assert_eq!(initializers.len(), 2);
        let weight_fields = parse_test_proto(&initializers[0]);
        assert_eq!(
            proto_strings(&weight_fields, 8),
            vec!["linear.weight".to_string()]
        );
        assert_eq!(proto_varints(&weight_fields, 1), vec![3, 2]);
        assert_eq!(proto_varints(&weight_fields, 2), vec![11]);
        assert_eq!(
            proto_f64s(&weight_fields, 10),
            vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        );

        let bias_fields = parse_test_proto(&initializers[1]);
        assert_eq!(proto_strings(&bias_fields, 8), vec!["bias".to_string()]);
        assert_eq!(proto_varints(&bias_fields, 1), vec![2]);
        assert_eq!(proto_f64s(&bias_fields, 10), vec![0.5, -0.25]);

        let inputs = proto_messages(&graph_fields, 11);
        let outputs = proto_messages(&graph_fields, 12);
        assert_eq!(inputs.len(), 1);
        assert_eq!(outputs.len(), 1);
        assert_eq!(
            value_info_shape(&inputs[0]),
            (
                "input".to_string(),
                11,
                vec!["batch".to_string(), "3".to_string()]
            )
        );
        assert_eq!(
            value_info_shape(&outputs[0]),
            (
                "output".to_string(),
                11,
                vec!["batch".to_string(), "2".to_string()]
            )
        );
    }

    #[test]
    fn linear_onnx_export_supports_f32_fixed_batch_without_bias() {
        use ft_core::{DenseTensor, Device, TensorMeta};

        let meta = TensorMeta::from_shape(vec![1, 2], super::DType::F32, Device::Cpu);
        let weight = DenseTensor::from_storage_f32(meta, vec![0.25, -0.5]).expect("weight tensor");
        let mut config = super::OnnxLinearExportConfig::new("linear_no_bias", "x", "y", "w");
        config.bias_name = None;
        config.batch_size = Some(4);

        let encoded = super::export_linear_onnx_to_bytes(&config, &weight, None)
            .expect("linear ONNX export should succeed");
        let model = parse_test_proto(&encoded);
        let graph = proto_messages(&model, 7).into_iter().next().expect("graph");
        let graph_fields = parse_test_proto(&graph);
        let node_ops: Vec<String> = proto_messages(&graph_fields, 1)
            .iter()
            .map(|node| {
                proto_strings(&parse_test_proto(node), 4)
                    .into_iter()
                    .next()
                    .expect("node op_type")
            })
            .collect();
        assert_eq!(node_ops, vec!["MatMul".to_string(), "Identity".to_string()]);

        let weight_fields = parse_test_proto(&proto_messages(&graph_fields, 5)[0]);
        assert_eq!(proto_varints(&weight_fields, 1), vec![2, 1]);
        assert_eq!(proto_varints(&weight_fields, 2), vec![1]);
        assert_eq!(proto_f32s(&weight_fields, 4), vec![0.25, -0.5]);

        let input = proto_messages(&graph_fields, 11)
            .into_iter()
            .next()
            .expect("input value info");
        assert_eq!(
            value_info_shape(&input),
            ("x".to_string(), 1, vec!["4".to_string(), "2".to_string()])
        );
    }

    #[test]
    fn linear_onnx_export_rejects_bad_bias_shape() {
        use ft_core::{DenseTensor, Device};

        let weight = DenseTensor::from_contiguous_values(vec![1.0, 2.0], vec![1, 2], Device::Cpu)
            .expect("weight tensor");
        let bias = DenseTensor::from_contiguous_values(vec![0.0, 1.0], vec![2], Device::Cpu)
            .expect("bias tensor");
        let config = super::OnnxLinearExportConfig::new("linear", "x", "y", "w");
        let err = super::export_linear_onnx_to_bytes(&config, &weight, Some(&bias))
            .expect_err("bias shape must be rejected");
        assert!(err.to_string().contains("bias shape"));
    }

    #[test]
    fn legacy_snapshot_wrappers_round_trip() {
        let entries = vec![SnapshotEntry {
            node_id: 0,
            value: 2.0,
            grad: Some(1.0),
        }];

        let encoded = encode_snapshot(&entries).expect("strict encode should work");
        let decoded = decode_snapshot(&encoded).expect("legacy wrapper decode should work");
        assert_eq!(decoded, entries);
    }

    #[test]
    fn checkpoint_hash_is_order_invariant_with_duplicate_node_ids() {
        let entries_a = vec![
            SnapshotEntry {
                node_id: 1,
                value: 2.0,
                grad: Some(1.0),
            },
            SnapshotEntry {
                node_id: 1,
                value: -3.0,
                grad: None,
            },
            SnapshotEntry {
                node_id: 2,
                value: 4.0,
                grad: Some(0.0),
            },
        ];
        let entries_b = vec![
            entries_a[1].clone(),
            entries_a[0].clone(),
            entries_a[2].clone(),
        ];

        let encoded_a = encode_checkpoint(entries_a.as_slice(), CheckpointMode::Strict)
            .expect("strict encode should work");
        let encoded_b = encode_checkpoint(entries_b.as_slice(), CheckpointMode::Strict)
            .expect("strict encode should work");

        assert_eq!(encoded_a, encoded_b);
    }

    proptest! {
        #[test]
        fn prop_checkpoint_roundtrip_preserves_sorted_entries(
            entries in prop::collection::vec(snapshot_entry_strategy(), 1..16),
        ) {
            let encoded = encode_checkpoint(entries.as_slice(), CheckpointMode::Strict)
                .expect("strict encode should work");
            let decoded =
                decode_checkpoint(encoded.as_str(), DecodeMode::Strict).expect("decode must succeed");
            let expected = normalize_entries(entries.as_slice());

            prop_assert_eq!(&decoded.entries, &expected);

            let seed = det_seed(&[
                entries.len() as u64,
                snapshot_digest(entries.as_slice()),
            ]);
            let log = build_property_log(
                "prop_checkpoint_roundtrip_preserves_sorted_entries",
                "strict",
                seed,
                snapshot_digest(entries.as_slice()),
                snapshot_digest(decoded.entries.as_slice()),
                "checkpoint_roundtrip_sorted_contract_ok",
            );
            assert_log_contract(&log);
        }

        #[test]
        fn prop_checkpoint_hash_is_order_invariant_for_unique_node_ids(
            rows in prop::collection::btree_map(
                0usize..128usize,
                (-1_000.0f64..1_000.0f64, proptest::option::of(-1_000.0f64..1_000.0f64)),
                1..16
            )
        ) {
            let sorted_entries = rows
                .iter()
                .map(|(node_id, (value, grad))| SnapshotEntry {
                    node_id: *node_id,
                    value: *value,
                    grad: *grad,
                })
                .collect::<Vec<_>>();
            let mut reversed_entries = sorted_entries.clone();
            reversed_entries.reverse();

            let encoded_a = encode_checkpoint(sorted_entries.as_slice(), CheckpointMode::Strict)
                .expect("strict encode should work");
            let encoded_b = encode_checkpoint(reversed_entries.as_slice(), CheckpointMode::Strict)
                .expect("strict encode should work");

            prop_assert_eq!(encoded_a, encoded_b);

            let seed = det_seed(&[
                sorted_entries.len() as u64,
                snapshot_digest(sorted_entries.as_slice()),
            ]);
            let log = build_property_log(
                "prop_checkpoint_hash_is_order_invariant_for_unique_node_ids",
                "strict",
                seed,
                snapshot_digest(sorted_entries.as_slice()),
                snapshot_digest(reversed_entries.as_slice()),
                "checkpoint_hash_order_invariant_ok",
            );
            assert_log_contract(&log);
        }

        #[test]
        fn prop_strict_unknown_field_remains_fail_closed(
            unknown_field in "[a-z][a-z0-9_]{2,12}",
            value in 0u64..10_000u64,
        ) {
            prop_assume!(
                unknown_field != "schema_version"
                    && unknown_field != "mode"
                    && unknown_field != "entries"
                    && unknown_field != "source_hash"
            );

            let entries = vec![
                SnapshotEntry {
                    node_id: 0,
                    value: value as f64,
                    grad: Some(1.0),
                },
                SnapshotEntry {
                    node_id: 1,
                    value: 2.0,
                    grad: None,
                },
            ];
            let encoded = encode_checkpoint(entries.as_slice(), CheckpointMode::Strict)
                .expect("strict encode should work");
            let mut payload: serde_json::Value =
                serde_json::from_str(encoded.as_str()).expect("checkpoint payload should parse");
            payload[unknown_field.as_str()] = json!(value);

            let result = decode_checkpoint(payload.to_string().as_str(), DecodeMode::Strict);
            prop_assert!(result.is_err());
            let msg = result.expect_err("strict decode should fail").to_string();
            prop_assert!(msg.contains("unknown field"));

            let seed = det_seed(&[value, unknown_field.len() as u64]);
            let log = build_property_log(
                "prop_strict_unknown_field_remains_fail_closed",
                "strict",
                seed,
                value,
                value,
                "strict_unknown_field_fail_closed",
            );
            assert_log_contract(&log);
        }

        #[test]
        fn prop_hardened_malformed_diagnostics_are_bounded(
            payload_suffix in ".{0,128}"
        ) {
            let malformed = format!("{{ malformed {}", payload_suffix);
            let err = decode_checkpoint(malformed.as_str(), DecodeMode::Hardened)
                .expect_err("malformed payload must fail");
            let msg = err.to_string();
            prop_assert!(msg.contains("invalid json"));
            prop_assert!(msg.len() < 320);

            let seed = det_seed(&[payload_suffix.len() as u64]);
            let log = build_property_log(
                "prop_hardened_malformed_diagnostics_are_bounded",
                "hardened",
                seed,
                payload_suffix.len() as u64,
                msg.len() as u64,
                "hardened_malformed_diagnostic_bounded",
            );
            assert_log_contract(&log);
        }

        #[test]
        fn prop_raptorq_decode_proof_hash_stays_deterministic(
            rows in prop::collection::btree_map(
                0usize..64usize,
                (-500.0f64..500.0f64, proptest::option::of(-500.0f64..500.0f64)),
                1..8
            ),
            repair_symbols in 1usize..8usize,
        ) {
            let entries = rows
                .iter()
                .map(|(node_id, (value, grad))| SnapshotEntry {
                    node_id: *node_id,
                    value: *value,
                    grad: *grad,
                })
                .collect::<Vec<_>>();
            let payload = encode_checkpoint(entries.as_slice(), CheckpointMode::Strict)
                .expect("strict encode should work");

            let first = generate_sidecar_with_retry(payload.as_str(), repair_symbols);
            let second = generate_sidecar_with_retry(payload.as_str(), repair_symbols);

            let (output_digest, reason_code) = match (&first, &second) {
                (Ok((sidecar_a, proof_a)), Ok((_sidecar_b, proof_b))) => {
                    prop_assert_eq!(proof_a.proof_hash, proof_b.proof_hash);
                    prop_assert_eq!(&proof_a.source_hash, &proof_b.source_hash);
                    prop_assert!(sidecar_a.repair_symbol_count >= 1);
                    prop_assert_eq!(proof_a.recovered_bytes, payload.len());
                    (proof_a.proof_hash, "raptorq_decode_proof_deterministic")
                }
                (Err(err_a), Err(err_b)) => {
                    let a = err_a.to_string();
                    let b = err_b.to_string();
                    prop_assert_eq!(&a, &b);
                    (
                        det_seed(&[a.len() as u64, payload.len() as u64]),
                        "raptorq_failure_deterministic",
                    )
                }
                _ => {
                    prop_assert!(
                        false,
                        "sidecar generation outcome must be deterministic for identical inputs"
                    );
                    (0, "raptorq_outcome_nondeterministic")
                }
            };

            let seed = det_seed(&[
                rows.len() as u64,
                repair_symbols as u64,
                snapshot_digest(entries.as_slice()),
            ]);
            let log = build_property_log(
                "prop_raptorq_decode_proof_hash_stays_deterministic",
                "strict",
                seed,
                snapshot_digest(entries.as_slice()),
                output_digest,
                reason_code,
            );
            assert_log_contract(&log);
        }
    }

    proptest! {
        // No-mock safetensors round-trip over ARBITRARY bit patterns
        // (frankentorch-s7mwc). Reinterpreting random u64/u32 as f64/f32 reaches
        // NaN payloads, +/-inf, -0.0, subnormals, and MIN/MAX — bit patterns the
        // fixed per-dtype round-trip tests never hit — and the two-entry state dict
        // exercises multi-tensor ordering/offsets. Round-trip must be bit-exact.
        #[test]
        fn prop_safetensors_f64_roundtrip_preserves_all_bit_patterns(
            raw in prop::collection::vec(any::<u64>(), 1..=24),
        ) {
            let n = raw.len();
            let values: Vec<f64> = raw.iter().map(|&b| f64::from_bits(b)).collect();
            let mut sd = BTreeMap::new();
            sd.insert("a".to_string(), make_f64_tensor(values.clone(), vec![n]));
            sd.insert("b.weight".to_string(), make_f64_tensor(values.clone(), vec![n, 1]));
            let bytes = super::save_safetensors_to_bytes(&sd, None).expect("save f64");
            let loaded = load_safetensors_from_bytes(&bytes).expect("load f64");
            prop_assert_eq!(loaded.len(), 2);
            for (key, shape) in [("a", vec![n]), ("b.weight", vec![n, 1])] {
                let t = &loaded[key];
                prop_assert_eq!(t.meta().shape(), shape.as_slice());
                prop_assert_eq!(t.meta().dtype(), DType::F64);
                let got = t.contiguous_values().expect("f64 vals");
                for i in 0..n {
                    prop_assert_eq!(got[i].to_bits(), values[i].to_bits());
                }
            }
            let seed = det_seed(&[n as u64]);
            let log = build_property_log(
                "prop_safetensors_f64_roundtrip_preserves_all_bit_patterns",
                "strict",
                seed,
                seed,
                det_seed(&[bytes.len() as u64]),
                "safetensors_f64_bitexact_roundtrip_ok",
            );
            assert_log_contract(&log);
        }

        #[test]
        fn prop_safetensors_f32_roundtrip_preserves_all_bit_patterns(
            raw in prop::collection::vec(any::<u32>(), 1..=24),
        ) {
            let n = raw.len();
            let values: Vec<f32> = raw.iter().map(|&b| f32::from_bits(b)).collect();
            let meta = TensorMeta::from_shape(vec![n], DType::F32, Device::Cpu);
            let t = DenseTensor::from_storage_f32(meta, values.clone()).expect("f32 tensor");
            let mut sd = BTreeMap::new();
            sd.insert("w".to_string(), t);
            let bytes = super::save_safetensors_to_bytes(&sd, None).expect("save f32");
            let loaded = load_safetensors_from_bytes(&bytes).expect("load f32");
            let lt = &loaded["w"];
            let expected_shape = vec![n];
            prop_assert_eq!(lt.meta().shape(), expected_shape.as_slice());
            prop_assert_eq!(lt.meta().dtype(), DType::F32);
            let got = lt.contiguous_values_f32().expect("f32 vals");
            for i in 0..n {
                prop_assert_eq!(got[i].to_bits(), values[i].to_bits());
            }
            let seed = det_seed(&[n as u64]);
            let log = build_property_log(
                "prop_safetensors_f32_roundtrip_preserves_all_bit_patterns",
                "strict",
                seed,
                seed,
                det_seed(&[bytes.len() as u64]),
                "safetensors_f32_bitexact_roundtrip_ok",
            );
            assert_log_contract(&log);
        }
    }

    proptest! {
        // No-mock native (FTSV) state-dict round-trip over ARBITRARY bit patterns
        // (frankentorch-2ln64). The save path was heavily perf-churned (SWAR-pack
        // f32/half, zero-copy saves, inline width-4 f64 decode), so reinterpret
        // random u64/u32/u16 as f64/f32/f16/bf16 — reaching NaN payloads, +/-inf,
        // -0.0, subnormals — and assert bit-exact (to_bits) recovery through
        // encode_state_dict_to_bytes -> load_state_dict_from_bytes.
        #[test]
        fn prop_native_f64_roundtrip_preserves_all_bit_patterns(
            bits in prop::collection::vec(any::<u64>(), 1..=20),
            w4 in prop::collection::vec(any::<u64>(), 4..=4),
        ) {
            let vals: Vec<f64> = bits.iter().map(|&b| f64::from_bits(b)).collect();
            let w4v: Vec<f64> = w4.iter().map(|&b| f64::from_bits(b)).collect();
            let mut sd = BTreeMap::new();
            sd.insert("a".to_string(), make_f64_tensor(vals.clone(), vec![vals.len()]));
            // shape [4] exercises the rank-1 width-4 f64 fast decode path.
            sd.insert("w4".to_string(), make_f64_tensor(w4v.clone(), vec![4]));
            let bytes = super::encode_state_dict_to_bytes(&sd).expect("encode");
            let loaded = load_state_dict_from_bytes(&bytes).expect("load");
            prop_assert_eq!(loaded.len(), 2);
            prop_assert_eq!(loaded["a"].meta().dtype(), DType::F64);
            let ga = loaded["a"].contiguous_values().expect("a vals");
            for i in 0..vals.len() {
                prop_assert_eq!(ga[i].to_bits(), vals[i].to_bits());
            }
            let gw = loaded["w4"].contiguous_values().expect("w4 vals");
            for i in 0..4 {
                prop_assert_eq!(gw[i].to_bits(), w4v[i].to_bits());
            }
            let seed = det_seed(&[vals.len() as u64]);
            let log = build_property_log(
                "prop_native_f64_roundtrip_preserves_all_bit_patterns",
                "strict",
                seed,
                seed,
                det_seed(&[bytes.len() as u64]),
                "native_f64_bitexact_roundtrip_ok",
            );
            assert_log_contract(&log);
        }

        #[test]
        fn prop_native_f32_roundtrip_preserves_all_bit_patterns(
            bits in prop::collection::vec(any::<u32>(), 1..=20),
        ) {
            let vals: Vec<f32> = bits.iter().map(|&b| f32::from_bits(b)).collect();
            let meta = TensorMeta::from_shape(vec![vals.len()], DType::F32, Device::Cpu);
            let t = DenseTensor::from_storage_f32(meta, vals.clone()).expect("f32 tensor");
            let mut sd = BTreeMap::new();
            sd.insert("w".to_string(), t);
            let bytes = super::encode_state_dict_to_bytes(&sd).expect("encode");
            let loaded = load_state_dict_from_bytes(&bytes).expect("load");
            prop_assert_eq!(loaded["w"].meta().dtype(), DType::F32);
            let got = loaded["w"].contiguous_values_f32().expect("f32 vals");
            for i in 0..vals.len() {
                prop_assert_eq!(got[i].to_bits(), vals[i].to_bits());
            }
            let seed = det_seed(&[vals.len() as u64]);
            let log = build_property_log(
                "prop_native_f32_roundtrip_preserves_all_bit_patterns",
                "strict",
                seed,
                seed,
                det_seed(&[bytes.len() as u64]),
                "native_f32_bitexact_roundtrip_ok",
            );
            assert_log_contract(&log);
        }

        #[test]
        fn prop_native_f16_bf16_roundtrip_preserves_all_bit_patterns(
            bits in prop::collection::vec(any::<u16>(), 1..=20),
        ) {
            let n = bits.len();
            let f16v: Vec<Float16> = bits.iter().map(|&b| Float16::from_bits(b)).collect();
            let bf16v: Vec<BFloat16> = bits.iter().map(|&b| BFloat16::from_bits(b)).collect();
            let f16_meta = TensorMeta::from_shape(vec![n], DType::F16, Device::Cpu);
            let bf16_meta = TensorMeta::from_shape(vec![n], DType::BF16, Device::Cpu);
            let mut sd = BTreeMap::new();
            sd.insert(
                "h".to_string(),
                DenseTensor::from_storage_f16(f16_meta, f16v.clone()).expect("f16 tensor"),
            );
            sd.insert(
                "bf".to_string(),
                DenseTensor::from_storage_bf16(bf16_meta, bf16v.clone()).expect("bf16 tensor"),
            );
            let bytes = super::encode_state_dict_to_bytes(&sd).expect("encode");
            let loaded = load_state_dict_from_bytes(&bytes).expect("load");
            prop_assert_eq!(loaded["h"].meta().dtype(), DType::F16);
            prop_assert_eq!(loaded["bf"].meta().dtype(), DType::BF16);
            let gh = loaded["h"].typed_storage().as_f16().expect("f16 storage");
            let gbf = loaded["bf"].typed_storage().as_bf16().expect("bf16 storage");
            for i in 0..n {
                prop_assert_eq!(gh[i].to_bits(), f16v[i].to_bits());
                prop_assert_eq!(gbf[i].to_bits(), bf16v[i].to_bits());
            }
            let seed = det_seed(&[n as u64]);
            let log = build_property_log(
                "prop_native_f16_bf16_roundtrip_preserves_all_bit_patterns",
                "strict",
                seed,
                seed,
                det_seed(&[bytes.len() as u64]),
                "native_half_bitexact_roundtrip_ok",
            );
            assert_log_contract(&log);
        }
    }

    // ── bd-437p: hardened encode/decode and boundary cases ──

    #[test]
    fn encode_checkpoint_hardened_mode() {
        let entries = vec![
            SnapshotEntry {
                node_id: 0,
                value: 1.0,
                grad: Some(0.5),
            },
            SnapshotEntry {
                node_id: 1,
                value: 2.0,
                grad: None,
            },
        ];
        let encoded =
            encode_checkpoint(&entries, CheckpointMode::Hardened).expect("hardened encode");
        assert!(encoded.contains("\"mode\":\"hardened\""));
    }

    #[test]
    fn decode_hardened_encoded_checkpoint_in_hardened_mode() {
        let entries = vec![SnapshotEntry {
            node_id: 0,
            value: 42.0,
            grad: Some(1.0),
        }];
        let encoded =
            encode_checkpoint(&entries, CheckpointMode::Hardened).expect("hardened encode");
        let decoded = decode_checkpoint(&encoded, DecodeMode::Hardened).expect("hardened decode");
        assert_eq!(decoded.mode, CheckpointMode::Hardened);
        assert_eq!(decoded.entries.len(), 1);
        assert!((decoded.entries[0].value - 42.0).abs() < 1e-12);
    }

    #[test]
    fn hardened_decode_rejects_non_object_payload() {
        let err = decode_checkpoint("[1, 2, 3]", DecodeMode::Hardened)
            .expect_err("JSON array should fail hardened decode");
        assert!(
            matches!(err, SerializeError::IncompatiblePayload { .. }),
            "expected IncompatiblePayload, got {err:?}"
        );
    }

    #[test]
    fn hardened_non_object_payload_diagnostic_snapshot() {
        // Companion to hardened_malformed_payload_diagnostic_snapshot
        // (frankentorch-mkgv) and strict_unknown_field_diagnostic_snapshot
        // (frankentorch-it5r): pin the EXACT hardened diagnostic for
        // a structurally-wrong payload (JSON array instead of an
        // object). The existing matches!() check guarantees the error
        // VARIANT but not the wording — a refactor of the hardened
        // decoder's payload-shape check could silently reword without
        // breaking the variant assertion. Tracked under frankentorch-cn68v.
        let err = decode_checkpoint("[1, 2, 3]", DecodeMode::Hardened)
            .expect_err("JSON array should fail hardened decode");
        insta::assert_snapshot!("hardened_non_object_payload_diagnostic", err.to_string());
    }

    #[test]
    fn hardened_decode_rejects_unknown_field() {
        let payload = r#"{"schema_version":1,"mode":"strict","entries":[],"source_hash":"det64:0000000000000000","extra":1}"#;
        let err = decode_checkpoint(payload, DecodeMode::Hardened)
            .expect_err("unknown field should fail hardened decode");
        let expected_fields = ["extra"];
        assert!(
            matches!(err, SerializeError::UnknownField { ref field } if expected_fields.contains(&field.as_str())),
            "expected UnknownField 'extra', got {err:?}"
        );
    }

    #[test]
    fn hardened_decode_provides_bounded_diagnostic_for_malformed_json() {
        let err = decode_checkpoint("{not valid json!!!", DecodeMode::Hardened)
            .expect_err("malformed JSON should fail");
        assert!(
            matches!(err, SerializeError::InvalidJson { .. }),
            "expected InvalidJson, got {err:?}"
        );
    }

    #[test]
    fn serialize_error_display_coverage() {
        let cases: Vec<SerializeError> = vec![
            SerializeError::InvalidJson {
                diagnostic: "bad input".to_string(),
            },
            SerializeError::UnknownField {
                field: "foo".to_string(),
            },
            SerializeError::VersionMismatch {
                expected: 1,
                found: 2,
            },
            SerializeError::ChecksumMismatch {
                expected: "abc".to_string(),
                found: "def".to_string(),
            },
            SerializeError::IncompatiblePayload {
                reason: "test reason".to_string(),
            },
            SerializeError::RaptorQFailure {
                reason: "test failure".to_string(),
            },
        ];
        for err in &cases {
            let msg = format!("{err}");
            assert!(!msg.is_empty(), "Display should produce non-empty output");
        }
    }

    // ── Tensor State Dict Save/Load Tests ──────────────────────────────

    use super::{TensorIOError, load_state_dict, load_state_dict_from_bytes, save_state_dict};
    use ft_core::{BFloat16, DType, DenseTensor, Device, Float16, TensorMeta};

    fn make_f64_tensor(values: Vec<f64>, shape: Vec<usize>) -> DenseTensor {
        DenseTensor::from_contiguous_values(values, shape, Device::Cpu).unwrap()
    }

    fn native_many_small_f64_payload(tensors: usize, width: usize) -> Vec<u8> {
        let key_bytes = "layer.0000.weight".len();
        let per_tensor_bytes = 8 + key_bytes + 8 + 8 + 1 + width * 8;
        let mut data = Vec::with_capacity(4 + 4 + 8 + tensors * per_tensor_bytes);
        data.extend_from_slice(b"FTSV");
        data.extend_from_slice(&1_u32.to_le_bytes());
        data.extend_from_slice(&(tensors as u64).to_le_bytes());

        for tensor_idx in 0..tensors {
            let key = format!("layer.{tensor_idx:04}.weight");
            data.extend_from_slice(&(key.len() as u64).to_le_bytes());
            data.extend_from_slice(key.as_bytes());
            data.extend_from_slice(&1_u64.to_le_bytes());
            data.extend_from_slice(&(width as u64).to_le_bytes());
            data.push(super::FT_DTYPE_TAG_F64);

            for value_idx in 0..width {
                let value = (tensor_idx * width + value_idx) as f64;
                data.extend_from_slice(&value.to_le_bytes());
            }
        }

        data
    }

    fn native_decode_summary(state_dict: &BTreeMap<String, DenseTensor>) -> String {
        use std::fmt::Write as _;

        let mut summary = String::new();
        writeln!(&mut summary, "native_state_dict=ft_serialize_decode_pass19").unwrap();
        writeln!(&mut summary, "tensor_count={}", state_dict.len()).unwrap();
        for (key, tensor) in state_dict {
            let values = tensor.contiguous_values().unwrap();
            writeln!(
                &mut summary,
                "key={key} dtype={:?} shape={:?} values={values:?}",
                tensor.meta().dtype(),
                tensor.meta().shape()
            )
            .unwrap();
        }
        summary
    }

    fn hex_lower(bytes: &[u8]) -> String {
        use std::fmt::Write as _;

        let mut out = String::with_capacity(bytes.len() * 2);
        for byte in bytes {
            write!(&mut out, "{byte:02x}").unwrap();
        }
        out
    }

    fn f32_tensor_from_bits(bits: &[u32], shape: Vec<usize>) -> DenseTensor {
        let values = bits
            .iter()
            .map(|bits| f32::from_bits(*bits))
            .collect::<Vec<_>>();
        DenseTensor::from_contiguous_values_f32(values, shape, Device::Cpu).unwrap()
    }

    fn f64_tensor_from_bits(bits: &[u64], shape: Vec<usize>) -> DenseTensor {
        let values = bits
            .iter()
            .map(|bits| f64::from_bits(*bits))
            .collect::<Vec<_>>();
        DenseTensor::from_contiguous_values(values, shape, Device::Cpu).unwrap()
    }

    fn native_f32_save_bulk_summary(state_dict: &BTreeMap<String, DenseTensor>) -> String {
        use std::fmt::Write as _;

        let encoded = super::encode_state_dict_to_bytes(state_dict).unwrap();
        let mut summary = String::new();
        writeln!(
            &mut summary,
            "native_state_dict=ft_serialize_f32_save_bulk_pass26"
        )
        .unwrap();
        writeln!(&mut summary, "total_len={}", encoded.len()).unwrap();
        writeln!(&mut summary, "encoded_hex={}", hex_lower(&encoded)).unwrap();
        for (key, tensor) in state_dict {
            let values = tensor.contiguous_values_f32().unwrap();
            let bits = values
                .iter()
                .map(|value| format!("{:08x}", value.to_bits()))
                .collect::<Vec<_>>()
                .join(",");
            writeln!(
                &mut summary,
                "key={key} dtype={:?} shape={:?} bits={bits}",
                tensor.meta().dtype(),
                tensor.meta().shape()
            )
            .unwrap();
        }
        summary
    }

    fn native_f64_save_bulk_summary(state_dict: &BTreeMap<String, DenseTensor>) -> String {
        use std::fmt::Write as _;

        let encoded = super::encode_state_dict_to_bytes(state_dict).unwrap();
        let mut summary = String::new();
        writeln!(
            &mut summary,
            "native_state_dict=ft_serialize_f64_save_bulk_frankentorch-kgs4-37"
        )
        .unwrap();
        writeln!(&mut summary, "total_len={}", encoded.len()).unwrap();
        writeln!(&mut summary, "encoded_hex={}", hex_lower(&encoded)).unwrap();
        for (key, tensor) in state_dict {
            let values = tensor.contiguous_values().unwrap();
            let bits = values
                .iter()
                .map(|value| format!("{:016x}", value.to_bits()))
                .collect::<Vec<_>>()
                .join(",");
            writeln!(
                &mut summary,
                "key={key} dtype={:?} shape={:?} bits={bits}",
                tensor.meta().dtype(),
                tensor.meta().shape()
            )
            .unwrap();
        }
        summary
    }

    fn native_f16_bf16_save_bulk_summary(state_dict: &BTreeMap<String, DenseTensor>) -> String {
        use std::fmt::Write as _;

        let encoded = super::encode_state_dict_to_bytes(state_dict).unwrap();
        let mut summary = String::new();
        writeln!(
            &mut summary,
            "native_state_dict=ft_serialize_f16_bf16_save_chunk_buffer_frankentorch-kgs4-43"
        )
        .unwrap();
        writeln!(&mut summary, "total_len={}", encoded.len()).unwrap();
        writeln!(&mut summary, "encoded_hex={}", hex_lower(&encoded)).unwrap();
        for (key, tensor) in state_dict {
            let bits = match tensor.meta().dtype() {
                DType::F16 => tensor
                    .typed_storage()
                    .as_f16()
                    .unwrap()
                    .iter()
                    .map(|value| format!("{:04x}", value.to_bits()))
                    .collect::<Vec<_>>()
                    .join(","),
                DType::BF16 => tensor
                    .typed_storage()
                    .as_bf16()
                    .unwrap()
                    .iter()
                    .map(|value| format!("{:04x}", value.to_bits()))
                    .collect::<Vec<_>>()
                    .join(","),
                other => format!("unexpected-{other:?}"),
            };
            writeln!(
                &mut summary,
                "key={key} dtype={:?} shape={:?} bits={bits}",
                tensor.meta().dtype(),
                tensor.meta().shape()
            )
            .unwrap();
        }
        summary
    }

    fn test_temp_path(basename: &str) -> std::path::PathBuf {
        let thread_id = format!("{:?}", std::thread::current().id());
        let thread_id_sanitized: String = thread_id
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        std::env::temp_dir().join(format!(
            "{}_{}_{}",
            basename,
            std::process::id(),
            thread_id_sanitized,
        ))
    }

    #[test]
    fn temp_file_helper_scopes_paths_by_thread() {
        let main_path = test_temp_path("ft_test_save_single");
        let worker_path = std::thread::spawn(|| test_temp_path("ft_test_save_single"))
            .join()
            .expect("worker should return path");

        assert_ne!(
            main_path, worker_path,
            "same-basename temp paths must not collide across test threads"
        );
    }

    #[test]
    fn save_load_single_tensor() {
        let dir = test_temp_path("ft_test_save_single");
        let _ = std::fs::remove_file(&dir);
        let mut sd = BTreeMap::new();
        sd.insert(
            "weight".to_string(),
            make_f64_tensor(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]),
        );

        save_state_dict(&sd, &dir).unwrap();
        let loaded = load_state_dict(&dir).unwrap();
        let _ = std::fs::remove_file(&dir);

        assert_eq!(loaded.len(), 1);
        assert!(loaded.contains_key("weight"));
        let t = &loaded["weight"];
        assert_eq!(t.meta().shape(), &[2, 2]);
        assert_eq!(t.meta().dtype(), DType::F64);
        assert_eq!(t.contiguous_values().unwrap(), &[1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn save_load_multiple_tensors() {
        let dir = test_temp_path("ft_test_save_multi");
        let _ = std::fs::remove_file(&dir);
        let mut sd = BTreeMap::new();
        sd.insert(
            "layer1.weight".to_string(),
            make_f64_tensor(vec![1.0, 2.0], vec![2]),
        );
        sd.insert(
            "layer1.bias".to_string(),
            make_f64_tensor(vec![0.5], vec![1]),
        );
        sd.insert(
            "layer2.weight".to_string(),
            make_f64_tensor(vec![3.0, 4.0, 5.0, 6.0], vec![2, 2]),
        );

        save_state_dict(&sd, &dir).unwrap();
        let loaded = load_state_dict(&dir).unwrap();
        let _ = std::fs::remove_file(&dir);

        assert_eq!(loaded.len(), 3);
        assert_eq!(
            loaded["layer1.weight"].contiguous_values().unwrap(),
            &[1.0, 2.0]
        );
        assert_eq!(loaded["layer1.bias"].contiguous_values().unwrap(), &[0.5]);
        assert_eq!(
            loaded["layer2.weight"].contiguous_values().unwrap(),
            &[3.0, 4.0, 5.0, 6.0]
        );
        assert_eq!(loaded["layer2.weight"].meta().shape(), &[2, 2]);
    }

    #[test]
    fn save_load_empty_state_dict() {
        let dir = test_temp_path("ft_test_save_empty");
        let _ = std::fs::remove_file(&dir);
        let sd = BTreeMap::new();

        save_state_dict(&sd, &dir).unwrap();
        let loaded = load_state_dict(&dir).unwrap();
        let _ = std::fs::remove_file(&dir);

        assert!(loaded.is_empty());
    }

    #[test]
    fn save_load_scalar_tensor() {
        let dir = test_temp_path("ft_test_save_scalar");
        let _ = std::fs::remove_file(&dir);
        let mut sd = BTreeMap::new();
        sd.insert("lr".to_string(), make_f64_tensor(vec![0.001], vec![1]));

        save_state_dict(&sd, &dir).unwrap();
        let loaded = load_state_dict(&dir).unwrap();
        let _ = std::fs::remove_file(&dir);

        assert_eq!(loaded["lr"].contiguous_values().unwrap(), &[0.001]);
    }

    #[test]
    fn save_load_f32_tensor() {
        let dir = test_temp_path("ft_test_save_f32");
        let _ = std::fs::remove_file(&dir);
        let mut sd = BTreeMap::new();
        let meta = TensorMeta::from_shape(vec![3], DType::F32, Device::Cpu);
        let t = DenseTensor::from_storage_f32(meta, vec![1.0f32, 2.0, 3.0]).unwrap();
        sd.insert("w".to_string(), t);

        save_state_dict(&sd, &dir).unwrap();
        let loaded = load_state_dict(&dir).unwrap();
        let _ = std::fs::remove_file(&dir);

        assert_eq!(loaded["w"].meta().dtype(), DType::F32);
        assert_eq!(
            loaded["w"].contiguous_values_f32().unwrap(),
            &[1.0f32, 2.0, 3.0]
        );
    }

    #[test]
    fn save_load_f16_tensor() {
        let mut sd = BTreeMap::new();
        let vals: Vec<Float16> = vec![1.5f32, -2.0, 0.25]
            .into_iter()
            .map(Float16::from_f32)
            .collect();
        let meta = TensorMeta::from_shape(vec![3], DType::F16, Device::Cpu);
        let tensor = DenseTensor::from_storage_f16(meta, vals.clone()).unwrap();
        sd.insert("half".to_string(), tensor);

        let bytes = super::encode_state_dict_to_bytes(&sd).unwrap();
        let loaded = load_state_dict_from_bytes(&bytes).unwrap();

        assert_eq!(loaded["half"].meta().dtype(), DType::F16);
        assert_eq!(loaded["half"].meta().shape(), &[3]);
        assert_eq!(
            loaded["half"].typed_storage().as_f16().unwrap(),
            vals.as_slice()
        );
    }

    #[test]
    fn native_format_round_trips_f16_scalar_with_empty_key() {
        let mut sd = BTreeMap::new();
        let value = Float16::from_f32(1.5);
        let meta = TensorMeta::from_shape(vec![], DType::F16, Device::Cpu);
        let tensor = DenseTensor::from_storage_f16(meta, vec![value]).unwrap();
        sd.insert(String::new(), tensor);

        let bytes = super::encode_state_dict_to_bytes(&sd).unwrap();
        assert_eq!(
            bytes.len() - 16,
            19,
            "regression input must stay below the old 21-byte tensor lower bound"
        );

        let loaded = load_state_dict_from_bytes(&bytes).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[""].meta().dtype(), DType::F16);
        assert!(loaded[""].meta().shape().is_empty());
        assert_eq!(loaded[""].typed_storage().as_f16().unwrap(), &[value]);
    }

    #[test]
    fn native_decode_many_small_f64_golden_summary_matches_fixture() {
        let payload = native_many_small_f64_payload(4, 4);
        let loaded = load_state_dict_from_bytes(&payload).unwrap();
        let summary = native_decode_summary(&loaded);
        assert_eq!(
            summary,
            include_str!(
                "../../../artifacts/optimization/golden_outputs/ft_serialize_decode_pass19.txt"
            )
        );
    }

    #[test]
    fn native_format_width4_f64_preserves_raw_bits() {
        let tensors = [
            (
                "bits_a",
                [
                    0x0000_0000_0000_0000_u64,
                    0x8000_0000_0000_0000,
                    0x0000_0000_0000_0001,
                    0x7ff0_0000_0000_0000,
                ],
            ),
            (
                "bits_b",
                [
                    0xfff0_0000_0000_0000_u64,
                    0x7ff8_0000_0000_0001,
                    0x7ff0_0000_0000_0001,
                    0x3ff0_0000_0000_0000,
                ],
            ),
        ];
        let mut data = Vec::new();
        data.extend_from_slice(b"FTSV");
        data.extend_from_slice(&1_u32.to_le_bytes());
        data.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        for (key, bits) in tensors {
            data.extend_from_slice(&(key.len() as u64).to_le_bytes());
            data.extend_from_slice(key.as_bytes());
            data.extend_from_slice(&1_u64.to_le_bytes());
            data.extend_from_slice(&4_u64.to_le_bytes());
            data.push(super::FT_DTYPE_TAG_F64);
            for value in bits {
                data.extend_from_slice(&value.to_le_bytes());
            }
        }

        let loaded = load_state_dict_from_bytes(&data).unwrap();
        for (key, bits) in tensors {
            let values = loaded[key].contiguous_values().unwrap();
            let decoded_bits = values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>();
            assert_eq!(decoded_bits, bits.to_vec());
        }
    }

    #[test]
    fn native_format_width4_f64_uses_tensor_local_inline_storage() {
        let payload = native_many_small_f64_payload(1, 4);
        let loaded = load_state_dict_from_bytes(&payload).unwrap();
        let tensor = &loaded["layer.0000.weight"];
        assert_eq!(tensor.storage().unwrap(), &[0.0, 1.0, 2.0, 3.0]);
        assert_eq!(
            tensor.typed_storage().as_f64().unwrap(),
            &[0.0, 1.0, 2.0, 3.0]
        );

        let mut updated = tensor.clone();
        updated
            .update_contiguous_values(&[4.0, 5.0, 6.0, 7.0])
            .unwrap();
        assert_eq!(tensor.contiguous_values().unwrap(), &[0.0, 1.0, 2.0, 3.0]);
        assert_eq!(updated.contiguous_values().unwrap(), &[4.0, 5.0, 6.0, 7.0]);
    }

    #[test]
    fn native_format_rank1_width4_f64_fast_path_matches_golden_summary() {
        let payload = native_many_small_f64_payload(4, 4);
        let loaded = super::try_load_rank1_width4_f64_native(&payload, 16, 4)
            .unwrap()
            .expect("canonical rank1 width4 f64 payload should use fast path");
        let summary = native_decode_summary(&loaded);
        assert_eq!(
            summary,
            include_str!(
                "../../../artifacts/optimization/golden_outputs/ft_serialize_decode_pass19.txt"
            )
        );
    }

    #[test]
    fn native_format_rank1_width4_f64_fast_path_declines_other_shapes() {
        let mut data = Vec::new();
        data.extend_from_slice(b"FTSV");
        data.extend_from_slice(&1_u32.to_le_bytes());
        data.extend_from_slice(&1_u64.to_le_bytes());
        data.extend_from_slice(&1_u64.to_le_bytes());
        data.push(b'w');
        data.extend_from_slice(&2_u64.to_le_bytes());
        data.extend_from_slice(&2_u64.to_le_bytes());
        data.extend_from_slice(&2_u64.to_le_bytes());
        data.push(super::FT_DTYPE_TAG_F64);
        for value in [1.0_f64, 2.0, 3.0, 4.0] {
            data.extend_from_slice(&value.to_le_bytes());
        }

        assert!(
            super::try_load_rank1_width4_f64_native(&data, 16, 1)
                .unwrap()
                .is_none()
        );
        let loaded = load_state_dict_from_bytes(&data).unwrap();
        assert_eq!(loaded["w"].meta().shape(), &[2, 2]);
    }

    #[test]
    fn native_format_rejects_truncated_width4_f64_data() {
        let mut data = Vec::new();
        data.extend_from_slice(b"FTSV");
        data.extend_from_slice(&1_u32.to_le_bytes());
        data.extend_from_slice(&1_u64.to_le_bytes());
        data.extend_from_slice(&1_u64.to_le_bytes());
        data.push(b'w');
        data.extend_from_slice(&1_u64.to_le_bytes());
        data.extend_from_slice(&4_u64.to_le_bytes());
        data.push(super::FT_DTYPE_TAG_F64);
        data.extend_from_slice(&[0_u8; 31]);

        let err = load_state_dict_from_bytes(&data).expect_err("truncated f64 payload must fail");
        assert!(matches!(err, TensorIOError::Corrupt { .. }));
        assert!(err.to_string().contains("truncated f64 data"));
    }

    #[test]
    fn save_load_bf16_tensor() {
        let mut sd = BTreeMap::new();
        let vals: Vec<BFloat16> = vec![1.5f32, -2.0, 0.25]
            .into_iter()
            .map(BFloat16::from_f32)
            .collect();
        let meta = TensorMeta::from_shape(vec![3], DType::BF16, Device::Cpu);
        let tensor = DenseTensor::from_storage_bf16(meta, vals.clone()).unwrap();
        sd.insert("bfloat".to_string(), tensor);

        let bytes = super::encode_state_dict_to_bytes(&sd).unwrap();
        let loaded = load_state_dict_from_bytes(&bytes).unwrap();

        assert_eq!(loaded["bfloat"].meta().dtype(), DType::BF16);
        assert_eq!(loaded["bfloat"].meta().shape(), &[3]);
        assert_eq!(
            loaded["bfloat"].typed_storage().as_bf16().unwrap(),
            vals.as_slice()
        );
    }

    #[test]
    fn native_format_bulk_decode_preserves_exact_f32_bytes() {
        let mut expected = Vec::new();
        expected.extend_from_slice(b"FTSV");
        expected.extend_from_slice(&1_u32.to_le_bytes());
        expected.extend_from_slice(&1_u64.to_le_bytes());
        expected.extend_from_slice(&1_u64.to_le_bytes());
        expected.push(b'w');
        expected.extend_from_slice(&1_u64.to_le_bytes());
        expected.extend_from_slice(&2_u64.to_le_bytes());
        expected.push(super::FT_DTYPE_TAG_F32);
        expected.extend_from_slice(&1.0_f32.to_le_bytes());
        expected.extend_from_slice(&(-2.5_f32).to_le_bytes());

        let loaded = load_state_dict_from_bytes(&expected).unwrap();
        assert_eq!(
            super::native_state_dict_encoded_capacity(&loaded),
            Some(expected.len())
        );
        let values = loaded["w"].contiguous_values_f32().unwrap();
        assert_eq!(values, &[1.0, -2.5]);

        let roundtrip = super::encode_state_dict_to_bytes(&loaded).unwrap();
        assert_eq!(roundtrip, expected);
    }

    #[test]
    fn native_format_f32_save_bulk_golden_summary_matches_fixture() {
        let mut sd = BTreeMap::new();
        sd.insert(
            "z.edge".to_string(),
            f32_tensor_from_bits(
                &[
                    0x0000_0000,
                    0x8000_0000,
                    0x0000_0001,
                    0x7f80_0000,
                    0xff80_0000,
                    0x7fc0_0001,
                    0x7f80_0001,
                    0x3f80_0000,
                ],
                vec![8],
            ),
        );
        sd.insert(
            "a.norm".to_string(),
            f32_tensor_from_bits(&[0xc020_0000, 0x3fa0_0000], vec![2]),
        );

        assert_eq!(
            native_f32_save_bulk_summary(&sd),
            include_str!(
                "../../../artifacts/optimization/golden_outputs/ft_serialize_f32_save_bulk_pass26.txt"
            )
        );
    }

    #[test]
    fn native_format_f64_save_bulk_golden_summary_matches_fixture() {
        let mut sd = BTreeMap::new();
        sd.insert(
            "z.edge".to_string(),
            f64_tensor_from_bits(
                &[
                    0x0000_0000_0000_0000,
                    0x8000_0000_0000_0000,
                    0x0000_0000_0000_0001,
                    0x7ff0_0000_0000_0000,
                    0xfff0_0000_0000_0000,
                    0x7ff8_0000_0000_0001,
                    0x7ff0_0000_0000_0001,
                    0x3ff0_0000_0000_0000,
                ],
                vec![8],
            ),
        );
        sd.insert(
            "a.norm".to_string(),
            f64_tensor_from_bits(&[0xc004_0000_0000_0000, 0x3ff4_0000_0000_0000], vec![2]),
        );

        assert_eq!(
            native_f64_save_bulk_summary(&sd),
            include_str!(
                "../../../artifacts/optimization/golden_outputs/ft_serialize_f64_save_bulk_frankentorch-kgs4-37.txt"
            )
        );
    }

    #[test]
    fn native_format_f16_bf16_save_bulk_golden_summary_matches_fixture() {
        let mut sd = BTreeMap::new();
        sd.insert(
            "z.f16".to_string(),
            DenseTensor::from_contiguous_values_f16(
                vec![
                    Float16::from_bits(0x0000),
                    Float16::from_bits(0x8000),
                    Float16::from_bits(0x0001),
                    Float16::from_bits(0x7c00),
                ],
                vec![4],
                Device::Cpu,
            )
            .unwrap(),
        );
        sd.insert(
            "a.bf16".to_string(),
            DenseTensor::from_contiguous_values_bf16(
                vec![
                    BFloat16::from_bits(0x0000),
                    BFloat16::from_bits(0x8000),
                    BFloat16::from_bits(0x0001),
                    BFloat16::from_bits(0x7f80),
                ],
                vec![4],
                Device::Cpu,
            )
            .unwrap(),
        );

        assert_eq!(
            native_f16_bf16_save_bulk_summary(&sd),
            include_str!(
                "../../../artifacts/optimization/golden_outputs/ft_serialize_f16_bf16_save_chunk_buffer_frankentorch-kgs4-43.txt"
            )
        );

        let path = test_temp_path("ft_test_f16_bf16_chunked_native_save");
        let _ = std::fs::remove_file(&path);
        save_state_dict(&sd, &path).unwrap();
        let saved = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(saved, super::encode_state_dict_to_bytes(&sd).unwrap());
    }

    #[test]
    fn streaming_native_save_matches_encoder_bytes() {
        let mut sd = BTreeMap::new();
        let z =
            DenseTensor::from_contiguous_values_f32(vec![1.0, -2.5], vec![2], Device::Cpu).unwrap();
        let a =
            DenseTensor::from_contiguous_values(vec![3.0, 4.0, 5.0], vec![3], Device::Cpu).unwrap();
        sd.insert("z".to_string(), z);
        sd.insert("a".to_string(), a);

        let expected = super::encode_state_dict_to_bytes(&sd).unwrap();
        let path = test_temp_path("ft_test_streaming_native_save_matches_encoder_bytes");
        let _ = std::fs::remove_file(&path);
        save_state_dict(&sd, &path).unwrap();
        let persisted = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(persisted, expected);
    }

    #[test]
    fn load_invalid_magic() {
        let data = b"NOPE0000";
        let result = load_state_dict_from_bytes(data);
        assert!(matches!(result, Err(TensorIOError::InvalidMagic)));
    }

    #[test]
    fn load_truncated_file() {
        let data = b"FTSV";
        let result = load_state_dict_from_bytes(data);
        assert!(matches!(result, Err(TensorIOError::Corrupt { .. })));
    }

    #[test]
    fn native_format_rejects_truncated_shape_dims() {
        let mut data = Vec::new();
        data.extend_from_slice(b"FTSV");
        data.extend_from_slice(&1u32.to_le_bytes()); // version
        data.extend_from_slice(&1u64.to_le_bytes()); // num_tensors = 1
        data.extend_from_slice(&5u64.to_le_bytes()); // key_len = 5
        data.extend_from_slice(b"abcde"); // key
        data.extend_from_slice(&2u64.to_le_bytes()); // ndim = 2 (but no dims follow)

        let err = load_state_dict_from_bytes(&data).expect_err("truncated shape dims must fail");
        assert!(matches!(err, TensorIOError::Corrupt { .. }));
        assert!(err.to_string().contains("truncated shape data"));
    }

    #[test]
    fn load_unsupported_version() {
        let mut data = Vec::new();
        data.extend_from_slice(b"FTSV");
        data.extend_from_slice(&99u32.to_le_bytes()); // future version
        let result = load_state_dict_from_bytes(&data);
        assert!(matches!(
            result,
            Err(TensorIOError::UnsupportedVersion { .. })
        ));
    }

    // Pin the exact diagnostic strings for the FT-native state-file
    // error variants. These messages are the contract that downstream
    // tooling (log scrapers, corruption-recovery scripts, alerting)
    // relies on to discriminate failure modes — silently reformatting
    // them is a contract break. Tracked under frankentorch-1s57.

    #[test]
    fn invalid_magic_diagnostic_snapshot() {
        let err =
            load_state_dict_from_bytes(b"NOPE0000").expect_err("invalid magic bytes must fail");
        assert!(matches!(err, TensorIOError::InvalidMagic));
        insta::assert_snapshot!("invalid_magic_diagnostic", err.to_string());
    }

    #[test]
    fn unsupported_version_diagnostic_snapshot() {
        let mut data = Vec::new();
        data.extend_from_slice(b"FTSV");
        data.extend_from_slice(&99u32.to_le_bytes());
        let err = load_state_dict_from_bytes(&data).expect_err("future version must fail");
        assert!(matches!(err, TensorIOError::UnsupportedVersion { .. }));
        insta::assert_snapshot!("unsupported_version_diagnostic", err.to_string());
    }

    #[test]
    fn truncated_shape_dims_diagnostic_snapshot() {
        let mut data = Vec::new();
        data.extend_from_slice(b"FTSV");
        data.extend_from_slice(&1u32.to_le_bytes());
        data.extend_from_slice(&1u64.to_le_bytes());
        data.extend_from_slice(&5u64.to_le_bytes());
        data.extend_from_slice(b"abcde");
        data.extend_from_slice(&2u64.to_le_bytes());
        let err = load_state_dict_from_bytes(&data).expect_err("truncated shape dims must fail");
        assert!(matches!(err, TensorIOError::Corrupt { .. }));
        insta::assert_snapshot!("truncated_shape_dims_diagnostic", err.to_string());
    }

    #[test]
    fn io_error_diagnostic_snapshot() {
        // Pin the Io variant wrapper format. Log scrapers and
        // corruption-recovery scripts parse this exact format —
        // dropping the path or message context is a contract
        // break. Tracked under frankentorch-1okq.
        let err = TensorIOError::Io {
            path: "/tmp/ft_missing.ftsv".to_string(),
            message: "No such file or directory (os error 2)".to_string(),
        };
        insta::assert_snapshot!("io_error_diagnostic", err.to_string());
    }

    #[test]
    fn tensor_error_wrapper_diagnostic_snapshot() {
        // Pin the TensorError wrapper format that prepends
        // "tensor error: " to the underlying DenseTensorError.
        // Use UnsupportedLayout as a deterministic wrappee.
        // Tracked under frankentorch-1okq.
        let err: TensorIOError = ft_core::DenseTensorError::UnsupportedLayout.into();
        insta::assert_snapshot!("tensor_error_wrapper_diagnostic", err.to_string());
    }

    #[test]
    fn load_state_dict_rejects_trailing_bytes() {
        let mut sd = BTreeMap::new();
        sd.insert("w".to_string(), make_f64_tensor(vec![1.0, 2.0], vec![2]));

        let mut bytes = super::encode_state_dict_to_bytes(&sd).unwrap();
        bytes.extend_from_slice(b"junk");

        let err = load_state_dict_from_bytes(&bytes).expect_err("trailing bytes must fail");
        assert!(matches!(err, TensorIOError::Corrupt { .. }));
        assert!(err.to_string().contains("trailing bytes"));
    }

    #[test]
    fn load_state_dict_rejects_impossible_tensor_count() {
        let mut data = Vec::new();
        data.extend_from_slice(b"FTSV");
        data.extend_from_slice(&1u32.to_le_bytes()); // version
        data.extend_from_slice(&2u64.to_le_bytes()); // num_tensors = 2
        data.extend_from_slice(&[0u8; 20]); // fewer than 2 * 21 bytes remaining

        let err = load_state_dict_from_bytes(&data).expect_err("impossible tensor count must fail");
        assert!(matches!(err, TensorIOError::Corrupt { .. }));
        assert!(err.to_string().contains("claimed 2 tensors"));
    }

    #[test]
    fn load_state_dict_rejects_duplicate_tensor_keys() {
        let mut data = Vec::new();
        data.extend_from_slice(b"FTSV");
        data.extend_from_slice(&1u32.to_le_bytes()); // version
        data.extend_from_slice(&2u64.to_le_bytes()); // num_tensors = 2

        for value in [1.0_f64, 2.0_f64] {
            data.extend_from_slice(&1u64.to_le_bytes()); // key length
            data.push(b'w');
            data.extend_from_slice(&1u64.to_le_bytes()); // ndim
            data.extend_from_slice(&1u64.to_le_bytes()); // shape[0]
            data.push(0); // F64 dtype tag
            data.extend_from_slice(&value.to_le_bytes());
        }

        let err = load_state_dict_from_bytes(&data).expect_err("duplicate keys must fail closed");
        assert!(matches!(err, TensorIOError::Corrupt { .. }));
        assert!(err.to_string().contains("duplicate tensor key"));
    }

    #[test]
    fn save_state_dict_unsupported_dtype_leaves_existing_file_untouched() {
        let path = test_temp_path("ft_test_save_unsupported_dtype");
        let original = b"sentinel-state";
        std::fs::write(&path, original).unwrap();

        let meta =
            TensorMeta::from_shape_and_strides(vec![2, 2], vec![3, 1], 0, DType::F64, Device::Cpu)
                .unwrap();
        let tensor = DenseTensor::from_storage(meta, vec![1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        let mut sd = BTreeMap::new();
        sd.insert("noncontiguous".to_string(), tensor);

        let err = save_state_dict(&sd, &path).expect_err("noncontiguous layout must fail");
        let persisted = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert!(matches!(err, TensorIOError::TensorError(_)));
        assert_eq!(persisted, original);
    }

    #[test]
    fn magic_bytes_present() {
        let dir = test_temp_path("ft_test_magic");
        let _ = std::fs::remove_file(&dir);
        let sd = BTreeMap::new();
        save_state_dict(&sd, &dir).unwrap();
        let data = std::fs::read(&dir).unwrap();
        let _ = std::fs::remove_file(&dir);
        assert_eq!(&data[0..4], b"FTSV");
    }

    #[test]
    fn save_load_large_tensor() {
        let dir = test_temp_path("ft_test_save_large");
        let _ = std::fs::remove_file(&dir);
        let n = 10_000;
        let values: Vec<f64> = (0..n).map(|i| i as f64 * 0.001).collect();
        let mut sd = BTreeMap::new();
        sd.insert(
            "big".to_string(),
            make_f64_tensor(values.clone(), vec![100, 100]),
        );

        save_state_dict(&sd, &dir).unwrap();
        let loaded = load_state_dict(&dir).unwrap();
        let _ = std::fs::remove_file(&dir);

        let loaded_vals = loaded["big"].contiguous_values().unwrap();
        assert_eq!(loaded_vals.len(), n);
        for i in 0..n {
            assert!(
                (loaded_vals[i] - values[i]).abs() < f64::EPSILON,
                "mismatch at {i}"
            );
        }
    }

    #[test]
    fn tensor_io_error_display() {
        let cases = vec![
            TensorIOError::InvalidMagic,
            TensorIOError::UnsupportedVersion { found: 99, max: 1 },
            TensorIOError::Corrupt {
                reason: "test".to_string(),
            },
            TensorIOError::Io {
                path: "/tmp/test".to_string(),
                message: "not found".to_string(),
            },
        ];
        for err in &cases {
            let msg = format!("{err}");
            assert!(!msg.is_empty());
        }
    }

    #[test]
    fn overwrite_existing_file() {
        let dir = test_temp_path("ft_test_overwrite");
        let _ = std::fs::remove_file(&dir);

        // Write first version
        let mut sd1 = BTreeMap::new();
        sd1.insert("a".to_string(), make_f64_tensor(vec![1.0], vec![1]));
        save_state_dict(&sd1, &dir).unwrap();

        // Overwrite with different data
        let mut sd2 = BTreeMap::new();
        sd2.insert("b".to_string(), make_f64_tensor(vec![2.0, 3.0], vec![2]));
        save_state_dict(&sd2, &dir).unwrap();

        let loaded = load_state_dict(&dir).unwrap();
        let _ = std::fs::remove_file(&dir);

        // Should only contain the second version
        assert_eq!(loaded.len(), 1);
        assert!(loaded.contains_key("b"));
        assert_eq!(loaded["b"].contiguous_values().unwrap(), &[2.0, 3.0]);
    }

    // ── SafeTensors Format Tests ────────────────────────────────────────

    use super::{
        load_safetensors, load_safetensors_from_bytes, load_safetensors_metadata, save_safetensors,
    };

    fn external_typed_safetensors_fixture() -> Vec<u8> {
        // Written from the public wire format, independently of either encoder.
        let header = br#"{"counter":{"dtype":"I64","shape":[],"data_offsets":[0,8]},"ids":{"dtype":"I32","shape":[2],"data_offsets":[8,16]},"mask":{"dtype":"BOOL","shape":[2,2],"data_offsets":[16,20]},"weight":{"dtype":"F32","shape":[2],"data_offsets":[20,28]},"empty":{"dtype":"I64","shape":[2,0,3],"data_offsets":[28,28]},"spectrum":{"dtype":"C64","shape":[],"data_offsets":[28,36]},"__metadata__":{"format":"pt","purpose":"mixed checkpoint"}}"#;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&9_007_199_254_740_993_i64.to_le_bytes());
        bytes.extend_from_slice(&i32::MIN.to_le_bytes());
        bytes.extend_from_slice(&i32::MAX.to_le_bytes());
        bytes.extend_from_slice(&[0, 1, 1, 0]);
        bytes.extend_from_slice(&0x8000_0000_u32.to_le_bytes());
        bytes.extend_from_slice(&0x7fc0_1234_u32.to_le_bytes());
        // One C64 scalar, real -0.0 followed by an imaginary NaN with payload 0x1234.
        bytes.extend_from_slice(&[0x00, 0x00, 0x00, 0x80, 0x34, 0x12, 0xc0, 0x7f]);
        bytes
    }

    #[test]
    fn typed_safetensors_loads_external_mixed_dtype_fixture_exactly() {
        let state = super::load_typed_safetensors_from_bytes(&external_typed_safetensors_fixture())
            .unwrap();
        assert_eq!(state.len(), 6);
        let spectrum = state["spectrum"].as_dense().unwrap();
        assert!(spectrum.meta().shape().is_empty());
        let z = spectrum.contiguous_values_complex64().unwrap()[0];
        assert_eq!((z.re.to_bits(), z.im.to_bits()), (0x8000_0000, 0x7fc0_1234));
        assert_eq!(state["counter"].dtype(), DType::I64);
        assert!(state["counter"].meta().shape().is_empty());
        assert_eq!(
            state["counter"]
                .as_i64()
                .unwrap()
                .contiguous_values()
                .unwrap(),
            &[9_007_199_254_740_993_i64]
        );
        assert_eq!(state["ids"].dtype(), DType::I32);
        assert_eq!(
            state["ids"].as_i32().unwrap().contiguous_values().unwrap(),
            &[i32::MIN, i32::MAX]
        );
        assert_eq!(state["mask"].meta().shape(), &[2, 2]);
        assert_eq!(
            state["mask"]
                .as_bool()
                .unwrap()
                .contiguous_values()
                .unwrap(),
            &[0, 1, 1, 0]
        );
        assert_eq!(
            state["weight"]
                .as_dense()
                .unwrap()
                .contiguous_values_f32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            [0x8000_0000, 0x7fc0_1234]
        );
        assert_eq!(state["empty"].meta().shape(), &[2, 0, 3]);
        assert!(
            state["empty"]
                .as_i64()
                .unwrap()
                .contiguous_values()
                .unwrap()
                .is_empty()
        );
        assert!(
            state
                .values()
                .all(|entry| entry.meta().device() == Device::Cpu)
        );
        // The narrower API must continue rejecting files it cannot represent.
        assert!(super::load_safetensors_from_bytes(&external_typed_safetensors_fixture()).is_err());
    }

    #[test]
    fn typed_safetensors_exports_exact_wire_payloads_and_metadata() {
        let state = super::load_typed_safetensors_from_bytes(&external_typed_safetensors_fixture())
            .unwrap();
        let metadata = std::collections::HashMap::from([
            ("format".to_string(), "pt".to_string()),
            ("purpose".to_string(), "mixed checkpoint".to_string()),
        ]);
        let bytes = super::save_typed_safetensors_to_bytes(&state, Some(&metadata)).unwrap();
        let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + header_len]).unwrap();
        let payload = &bytes[8 + header_len..];
        let expected = [
            (
                "counter",
                "I64",
                json!([]),
                9_007_199_254_740_993_i64.to_le_bytes().to_vec(),
            ),
            (
                "ids",
                "I32",
                json!([2]),
                [i32::MIN.to_le_bytes(), i32::MAX.to_le_bytes()].concat(),
            ),
            ("mask", "BOOL", json!([2, 2]), vec![0, 1, 1, 0]),
            (
                "weight",
                "F32",
                json!([2]),
                [0x8000_0000_u32.to_le_bytes(), 0x7fc0_1234_u32.to_le_bytes()].concat(),
            ),
            ("empty", "I64", json!([2, 0, 3]), Vec::new()),
            (
                "spectrum",
                "C64",
                json!([]),
                vec![0x00, 0x00, 0x00, 0x80, 0x34, 0x12, 0xc0, 0x7f],
            ),
        ];
        for (name, dtype, shape, raw) in expected {
            assert_eq!(header[name]["dtype"], dtype);
            assert_eq!(header[name]["shape"], shape);
            let start = header[name]["data_offsets"][0].as_u64().unwrap() as usize;
            let end = header[name]["data_offsets"][1].as_u64().unwrap() as usize;
            assert_eq!(&payload[start..end], raw.as_slice(), "payload for {name}");
        }
        assert_eq!(
            header["__metadata__"],
            serde_json::to_value(&metadata).unwrap()
        );

        let path = test_temp_path("typed_safetensors_mixed_checkpoint.safetensors");
        super::save_typed_safetensors(&state, &path, Some(&metadata)).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        assert_eq!(
            super::load_safetensors_metadata(&path).unwrap(),
            Some(metadata)
        );
        let loaded = super::load_typed_safetensors(&path).unwrap();
        assert_eq!(
            loaded["counter"]
                .as_i64()
                .unwrap()
                .contiguous_values()
                .unwrap(),
            &[9_007_199_254_740_993_i64]
        );
        assert_eq!(loaded.len(), state.len());
    }

    #[test]
    fn typed_safetensors_preserves_offsets_integer_extremes_and_float_bits() {
        use super::TypedStateEntry;
        use ft_core::{DenseBoolTensor, DenseI32Tensor, DenseI64Tensor};

        let mut state = BTreeMap::new();
        state.insert(
            "i64".to_string(),
            TypedStateEntry::I64(
                DenseI64Tensor::from_storage(
                    TensorMeta::from_shape(vec![3], DType::I64, Device::Cpu).with_storage_offset(1),
                    vec![17, i64::MIN, 9_007_199_254_740_993, i64::MAX, 18],
                )
                .unwrap(),
            ),
        );
        state.insert(
            "i32".to_string(),
            TypedStateEntry::I32(
                DenseI32Tensor::from_storage(
                    TensorMeta::from_shape(vec![2], DType::I32, Device::Cpu).with_storage_offset(2),
                    vec![17, 18, i32::MIN, i32::MAX, 19],
                )
                .unwrap(),
            ),
        );
        state.insert(
            "bool".to_string(),
            TypedStateEntry::Bool(
                DenseBoolTensor::from_storage(
                    TensorMeta::from_shape(vec![1, 3], DType::Bool, Device::Cpu)
                        .with_storage_offset(1),
                    vec![0, 1, 0, 1, 0],
                )
                .unwrap(),
            ),
        );
        let f64_bits = [0x8000_0000_0000_0000_u64, 0x7ff8_0000_0000_0042];
        state.insert(
            "f64".to_string(),
            TypedStateEntry::Dense(
                DenseTensor::from_storage(
                    TensorMeta::from_shape(vec![2], DType::F64, Device::Cpu).with_storage_offset(1),
                    vec![
                        17.0,
                        f64::from_bits(f64_bits[0]),
                        f64::from_bits(f64_bits[1]),
                        18.0,
                    ],
                )
                .unwrap(),
            ),
        );
        let half_bits = [0x8000_u16, 1, 0x7c00, 0x7e35];
        state.insert(
            "f16".to_string(),
            TypedStateEntry::Dense(
                DenseTensor::from_storage_f16(
                    TensorMeta::from_shape(vec![4], DType::F16, Device::Cpu).with_storage_offset(1),
                    [0_u16]
                        .into_iter()
                        .chain(half_bits)
                        .chain([0])
                        .map(Float16::from_bits)
                        .collect(),
                )
                .unwrap(),
            ),
        );
        let bfloat_bits = [0x8000_u16, 1, 0x7f80, 0x7fc5];
        state.insert(
            "bf16".to_string(),
            TypedStateEntry::Dense(
                DenseTensor::from_storage_bf16(
                    TensorMeta::from_shape(vec![4], DType::BF16, Device::Cpu)
                        .with_storage_offset(1),
                    [0_u16]
                        .into_iter()
                        .chain(bfloat_bits)
                        .chain([0])
                        .map(BFloat16::from_bits)
                        .collect(),
                )
                .unwrap(),
            ),
        );

        let bytes = super::save_typed_safetensors_to_bytes(&state, None).unwrap();
        let loaded = super::load_typed_safetensors_from_bytes(&bytes).unwrap();
        assert_eq!(loaded.len(), state.len());
        for (name, original) in &state {
            assert_eq!(loaded[name].dtype(), original.dtype());
            assert_eq!(loaded[name].meta().shape(), original.meta().shape());
            assert_eq!(loaded[name].meta().storage_offset(), 0);
        }
        assert_eq!(
            loaded["i64"].as_i64().unwrap().contiguous_values().unwrap(),
            &[i64::MIN, 9_007_199_254_740_993, i64::MAX]
        );
        assert_eq!(
            loaded["i32"].as_i32().unwrap().contiguous_values().unwrap(),
            &[i32::MIN, i32::MAX]
        );
        assert_eq!(
            loaded["bool"]
                .as_bool()
                .unwrap()
                .contiguous_values()
                .unwrap(),
            &[1, 0, 1]
        );
        assert_eq!(
            loaded["f64"]
                .as_dense()
                .unwrap()
                .contiguous_values()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            f64_bits
        );
        let super::TensorStorage::F16(values) = loaded["f16"].as_dense().unwrap().typed_storage()
        else {
            unreachable!("F16 dtype must retain F16 storage")
        };
        assert_eq!(
            values.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            half_bits
        );
        let super::TensorStorage::BF16(values) = loaded["bf16"].as_dense().unwrap().typed_storage()
        else {
            unreachable!("BF16 dtype must retain BF16 storage")
        };
        assert_eq!(
            values.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            bfloat_bits
        );

        let empty = super::save_typed_safetensors_to_bytes(&BTreeMap::new(), None).unwrap();
        assert!(
            super::load_typed_safetensors_from_bytes(&empty)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn typed_safetensors_rejects_invalid_or_unsupported_files() {
        let unsupported = malformed_safetensors_bytes("U8", &[2], &[1, 2]);
        let wrong_width = malformed_safetensors_bytes("I64", &[1], &[0; 7]);
        let wrong_bool_shape = malformed_safetensors_bytes("BOOL", &[2], &[1]);
        let overflowing_shape = malformed_safetensors_bytes("I32", &[usize::MAX, 2], &[]);
        for bytes in [
            unsupported,
            wrong_width,
            wrong_bool_shape,
            overflowing_shape,
            b"not a safetensors file".to_vec(),
        ] {
            assert!(matches!(
                super::load_typed_safetensors_from_bytes(&bytes),
                Err(TensorIOError::Corrupt { .. })
            ));
        }
        let valid = external_typed_safetensors_fixture();
        for end in [0, 7, 8, valid.len() - 1] {
            assert!(super::load_typed_safetensors_from_bytes(&valid[..end]).is_err());
        }
        let header = br#"{"first":{"dtype":"I64","shape":[1],"data_offsets":[0,8]},"second":{"dtype":"I64","shape":[1],"data_offsets":[0,8]}}"#;
        let mut overlap = (header.len() as u64).to_le_bytes().to_vec();
        overlap.extend_from_slice(header);
        overlap.extend_from_slice(&42_i64.to_le_bytes());
        assert!(super::load_typed_safetensors_from_bytes(&overlap).is_err());
    }

    #[test]
    fn typed_safetensors_validation_preserves_existing_checkpoint() {
        use super::TypedStateEntry;

        let path = test_temp_path("typed_safetensors_preserve_existing.safetensors");
        let original = external_typed_safetensors_fixture();
        std::fs::write(&path, &original).unwrap();
        let complex = DenseTensor::from_storage_complex128(
            TensorMeta::from_shape(vec![1], DType::Complex128, Device::Cpu),
            vec![ft_core::Complex128::new(1.0, 2.0)],
        )
        .unwrap();
        let strided = DenseTensor::from_storage(
            TensorMeta::from_shape_and_strides(vec![2, 2], vec![3, 1], 0, DType::F64, Device::Cpu)
                .unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
        )
        .unwrap();
        for (name, invalid) in [
            ("z_complex", complex),
            ("z_noncontiguous", strided),
            ("__metadata__", make_f64_tensor(vec![1.0], vec![])),
        ] {
            let state = BTreeMap::from([
                (
                    "a_valid".to_string(),
                    TypedStateEntry::Dense(make_f64_tensor(vec![3.0], vec![])),
                ),
                (name.to_string(), TypedStateEntry::Dense(invalid)),
            ]);
            assert!(super::save_typed_safetensors(&state, &path, None).is_err());
            assert_eq!(std::fs::read(&path).unwrap(), original);
        }
    }

    #[test]
    fn safetensors_round_trip_f64() {
        let path = test_temp_path("ft_test_st_f64.safetensors");
        let _ = std::fs::remove_file(&path);
        let mut sd = BTreeMap::new();
        sd.insert(
            "weight".to_string(),
            make_f64_tensor(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]),
        );

        save_safetensors(&sd, &path, None).unwrap();
        let loaded = load_safetensors(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(loaded.len(), 1);
        let t = &loaded["weight"];
        assert_eq!(t.meta().shape(), &[2, 2]);
        assert_eq!(t.meta().dtype(), DType::F64);
        assert_eq!(t.contiguous_values().unwrap(), &[1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn safetensors_round_trip_f32() {
        let path = test_temp_path("ft_test_st_f32.safetensors");
        let _ = std::fs::remove_file(&path);
        let mut sd = BTreeMap::new();
        let meta = TensorMeta::from_shape(vec![3], DType::F32, Device::Cpu);
        let t = DenseTensor::from_storage_f32(meta, vec![1.0f32, 2.0, 3.0]).unwrap();
        sd.insert("w".to_string(), t);

        save_safetensors(&sd, &path, None).unwrap();
        let loaded = load_safetensors(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(loaded["w"].meta().dtype(), DType::F32);
        assert_eq!(
            loaded["w"].contiguous_values_f32().unwrap(),
            &[1.0f32, 2.0, 3.0]
        );
    }

    #[test]
    fn safetensors_respects_storage_offset() {
        let path = test_temp_path("ft_test_st_offset.safetensors");
        let _ = std::fs::remove_file(&path);
        let mut sd = BTreeMap::new();
        let meta = TensorMeta::from_shape(vec![2], DType::F32, Device::Cpu).with_storage_offset(1);
        let t = DenseTensor::from_storage_f32(meta, vec![0.5f32, 1.25, 2.5]).unwrap();
        sd.insert("x".to_string(), t);

        save_safetensors(&sd, &path, None).unwrap();
        let loaded = load_safetensors(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(
            loaded["x"].contiguous_values_f32().unwrap(),
            &[1.25f32, 2.5]
        );
    }

    #[test]
    fn safetensors_rejects_noncontiguous_tensor() {
        let path = test_temp_path("ft_test_st_noncontig.safetensors");
        let _ = std::fs::remove_file(&path);
        let mut sd = BTreeMap::new();
        let meta =
            TensorMeta::from_shape_and_strides(vec![2, 2], vec![3, 1], 0, DType::F64, Device::Cpu)
                .unwrap();
        let t = DenseTensor::from_storage(meta, vec![1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        sd.insert("x".to_string(), t);

        let err = save_safetensors(&sd, &path, None).expect_err("noncontiguous must fail");
        let msg = err.to_string();
        let _ = std::fs::remove_file(&path);

        assert!(
            msg.contains("contiguous"),
            "unexpected error message: {msg}"
        );
    }

    #[test]
    fn safetensors_round_trip_f16() {
        let path = test_temp_path("ft_test_st_f16.safetensors");
        let _ = std::fs::remove_file(&path);
        let mut sd = BTreeMap::new();
        let vals: Vec<ft_core::Float16> = vec![1.0f32, 2.0, 3.0]
            .into_iter()
            .map(ft_core::Float16::from_f32)
            .collect();
        let meta = TensorMeta::from_shape(vec![3], DType::F16, Device::Cpu);
        let t = DenseTensor::from_storage_f16(meta, vals.clone()).unwrap();
        sd.insert("h".to_string(), t);

        save_safetensors(&sd, &path, None).unwrap();
        let loaded = load_safetensors(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(loaded["h"].meta().dtype(), DType::F16);
        let loaded_f32: Vec<f32> = loaded["h"].typed_storage().to_f32_vec();
        assert_eq!(loaded_f32, vec![1.0f32, 2.0, 3.0]);
    }

    #[test]
    fn safetensors_round_trip_bf16() {
        let path = test_temp_path("ft_test_st_bf16.safetensors");
        let _ = std::fs::remove_file(&path);
        let mut sd = BTreeMap::new();
        let vals: Vec<ft_core::BFloat16> = vec![1.0f32, 2.0, 3.0]
            .into_iter()
            .map(ft_core::BFloat16::from_f32)
            .collect();
        let meta = TensorMeta::from_shape(vec![3], DType::BF16, Device::Cpu);
        let t = DenseTensor::from_storage_bf16(meta, vals).unwrap();
        sd.insert("b".to_string(), t);

        save_safetensors(&sd, &path, None).unwrap();
        let loaded = load_safetensors(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(loaded["b"].meta().dtype(), DType::BF16);
        let loaded_f32: Vec<f32> = loaded["b"].typed_storage().to_f32_vec();
        assert_eq!(loaded_f32, vec![1.0f32, 2.0, 3.0]);
    }

    #[test]
    fn safetensors_empty_state_dict() {
        let path = test_temp_path("ft_test_st_empty.safetensors");
        let _ = std::fs::remove_file(&path);
        let sd: BTreeMap<String, DenseTensor> = BTreeMap::new();

        save_safetensors(&sd, &path, None).unwrap();
        let loaded = load_safetensors(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert!(loaded.is_empty());
    }

    #[test]
    fn fuzz_corpus_safetensors_does_not_panic() {
        // The /fuzz/corpus/ft_serialize_safetensors/ directory ships a set of
        // hand-built seed inputs that the cargo-fuzz target uses to bootstrap
        // coverage. Verify here (in the unit-test harness) that every seed
        // either parses cleanly or returns a graceful Err — never panics —
        // so a future change that introduces a panic on a corpus input is
        // caught at `cargo test` time long before the fuzzer runs.
        let mut corpus_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        corpus_dir.pop(); // crates/
        corpus_dir.pop(); // workspace root
        corpus_dir.push("fuzz");
        corpus_dir.push("corpus");
        corpus_dir.push("ft_serialize_safetensors");
        if !corpus_dir.exists() {
            // Workspace layout could change; skip rather than fail the suite
            // when running outside a checkout that includes the fuzz corpus.
            return;
        }
        let mut entries: Vec<_> = std::fs::read_dir(&corpus_dir)
            .expect("read corpus dir")
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.is_file())
            .collect();
        entries.sort();
        assert!(
            !entries.is_empty(),
            "safetensors fuzz corpus must contain at least one seed"
        );
        for path in &entries {
            let bytes = std::fs::read(path).expect("read corpus seed");
            // Discard the result; we only care that the call returns and
            // doesn't unwind. Both Ok and Err are acceptable outcomes.
            let _ = super::load_safetensors_from_bytes(&bytes);
        }
    }

    #[test]
    fn fuzz_corpus_state_dict_does_not_panic() {
        // Companion guard for the native FTSV state-dict fuzz corpus.
        let mut corpus_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        corpus_dir.pop(); // crates/
        corpus_dir.pop(); // workspace root
        corpus_dir.push("fuzz");
        corpus_dir.push("corpus");
        corpus_dir.push("ft_serialize_state_dict");
        if !corpus_dir.exists() {
            return;
        }
        let mut entries: Vec<_> = std::fs::read_dir(&corpus_dir)
            .expect("read corpus dir")
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.is_file())
            .collect();
        entries.sort();
        assert!(
            !entries.is_empty(),
            "state-dict fuzz corpus must contain at least one seed"
        );
        for path in &entries {
            let bytes = std::fs::read(path).expect("read corpus seed");
            let _ = super::load_state_dict_from_bytes(&bytes);
        }
    }

    #[test]
    fn safetensors_multiple_tensors() {
        let path = test_temp_path("ft_test_st_multi.safetensors");
        let _ = std::fs::remove_file(&path);
        let mut sd = BTreeMap::new();
        sd.insert(
            "layer1.weight".to_string(),
            make_f64_tensor(vec![1.0, 2.0], vec![2]),
        );
        sd.insert(
            "layer1.bias".to_string(),
            make_f64_tensor(vec![0.5], vec![1]),
        );
        sd.insert(
            "layer2.weight".to_string(),
            make_f64_tensor(vec![3.0, 4.0, 5.0, 6.0], vec![2, 2]),
        );

        save_safetensors(&sd, &path, None).unwrap();
        let loaded = load_safetensors(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(loaded.len(), 3);
        assert_eq!(
            loaded["layer1.weight"].contiguous_values().unwrap(),
            &[1.0, 2.0]
        );
        assert_eq!(loaded["layer1.bias"].contiguous_values().unwrap(), &[0.5]);
        assert_eq!(
            loaded["layer2.weight"].contiguous_values().unwrap(),
            &[3.0, 4.0, 5.0, 6.0]
        );
        assert_eq!(loaded["layer2.weight"].meta().shape(), &[2, 2]);
    }

    #[test]
    fn safetensors_with_metadata() {
        let path = test_temp_path("ft_test_st_meta.safetensors");
        let _ = std::fs::remove_file(&path);
        let mut sd = BTreeMap::new();
        sd.insert("x".to_string(), make_f64_tensor(vec![1.0], vec![1]));

        let mut meta = std::collections::HashMap::new();
        meta.insert("format".to_string(), "ft".to_string());
        meta.insert("version".to_string(), "1".to_string());

        save_safetensors(&sd, &path, Some(&meta)).unwrap();
        let loaded_meta = load_safetensors_metadata(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        let loaded_meta = loaded_meta.expect("metadata should be present");
        assert_eq!(loaded_meta.get("format").unwrap(), "ft");
        assert_eq!(loaded_meta.get("version").unwrap(), "1");
    }

    #[test]
    fn safetensors_no_metadata() {
        let path = test_temp_path("ft_test_st_nometa.safetensors");
        let _ = std::fs::remove_file(&path);
        let sd: BTreeMap<String, DenseTensor> = BTreeMap::new();

        save_safetensors(&sd, &path, None).unwrap();
        let loaded_meta = load_safetensors_metadata(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert!(loaded_meta.is_none());
    }

    #[test]
    fn safetensors_from_bytes_round_trip() {
        let mut sd = BTreeMap::new();
        sd.insert("a".to_string(), make_f64_tensor(vec![1.0, 2.0], vec![2]));

        let path = test_temp_path("ft_test_st_bytes.safetensors");
        let _ = std::fs::remove_file(&path);
        save_safetensors(&sd, &path, None).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        let loaded = load_safetensors_from_bytes(&bytes).unwrap();
        assert_eq!(loaded["a"].contiguous_values().unwrap(), &[1.0, 2.0]);
    }

    #[test]
    fn safetensors_corrupt_bytes() {
        let result = load_safetensors_from_bytes(b"not a safetensors file");
        assert!(result.is_err());
    }

    fn malformed_safetensors_bytes(dtype: &str, shape: &[usize], raw_payload: &[u8]) -> Vec<u8> {
        let header = json!({
            "bad": {
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [0, raw_payload.len()],
            }
        });
        let header_bytes = serde_json::to_vec(&header).expect("header must encode");
        let mut bytes = Vec::with_capacity(8 + header_bytes.len() + raw_payload.len());
        bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header_bytes);
        bytes.extend_from_slice(raw_payload);
        bytes
    }

    #[test]
    fn safetensors_complex64_preserves_view_offsets_empty_shapes_and_component_bits() {
        use ft_core::Complex64;

        let sentinel = Complex64::new(99.0, -99.0);
        let view = DenseTensor::from_storage_complex64(
            TensorMeta::from_shape(vec![2], DType::Complex64, Device::Cpu).with_storage_offset(1),
            vec![
                sentinel,
                Complex64::new(-0.0, f32::from_bits(0x7fc0_0055)),
                Complex64::new(f32::NEG_INFINITY, f32::from_bits(1)),
                sentinel,
            ],
        )
        .unwrap();
        let empty =
            DenseTensor::from_contiguous_values_complex64(vec![], vec![2, 0], Device::Cpu).unwrap();
        let state = BTreeMap::from([("phase".to_string(), view), ("empty".to_string(), empty)]);
        let path = test_temp_path("ft_complex64.safetensors");
        super::save_safetensors(&state, &path, None).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let file = super::SafeTensors::deserialize(&bytes).unwrap();
        let phase = file.tensor("phase").unwrap();
        assert_eq!(phase.dtype(), super::StDtype::C64);
        assert_eq!(phase.shape(), &[2]);
        assert_eq!(
            phase.data(),
            &[
                0, 0, 0, 0x80, 0x55, 0, 0xc0, 0x7f, 0, 0, 0x80, 0xff, 1, 0, 0, 0,
            ]
        );
        let restored = super::load_safetensors(&path).unwrap();
        assert_eq!(restored["empty"].meta().shape(), &[2, 0]);
        let values = restored["phase"].contiguous_values_complex64().unwrap();
        let bits: Vec<_> = values
            .iter()
            .map(|z| (z.re.to_bits(), z.im.to_bits()))
            .collect();
        assert_eq!(bits, [(0x8000_0000, 0x7fc0_0055), (0xff80_0000, 1)]);
        let truncated = malformed_safetensors_bytes("C64", &[1], &[0; 7]);
        assert!(super::load_safetensors_from_bytes(&truncated).is_err());
        assert!(super::load_typed_safetensors_from_bytes(&truncated).is_err());
    }

    #[test]
    fn safetensors_rejects_f32_payload_with_extra_trailing_byte() {
        let bytes = malformed_safetensors_bytes("F32", &[1], &[0, 0, 128, 63, 255]);

        let err = load_safetensors_from_bytes(&bytes).expect_err("invalid width must fail");
        let msg = err.to_string();

        assert!(matches!(err, TensorIOError::Corrupt { .. }));
        assert!(
            msg.contains("invalid payload width") || msg.contains("safetensors"),
            "unexpected error: {msg}"
        );
    }

    #[test]
    fn safetensors_rejects_f16_payload_with_odd_byte_count() {
        let bytes = malformed_safetensors_bytes("F16", &[1], &[0, 60, 1]);

        let err = load_safetensors_from_bytes(&bytes).expect_err("invalid width must fail");
        let msg = err.to_string();

        assert!(matches!(err, TensorIOError::Corrupt { .. }));
        assert!(
            msg.contains("invalid payload width") || msg.contains("safetensors"),
            "unexpected error: {msg}"
        );
    }

    #[test]
    fn safetensors_rejects_i64_dtype_for_dense_tensor_loader() {
        let bytes = malformed_safetensors_bytes("I64", &[1], &42_i64.to_le_bytes());

        let err = load_safetensors_from_bytes(&bytes).expect_err("i64 dtype must fail");
        let msg = err.to_string();

        assert!(matches!(err, TensorIOError::Corrupt { .. }));
        assert!(
            msg.contains("integer/bool SafeTensors dtype") || msg.contains("unsupported"),
            "unexpected error: {msg}"
        );
    }

    #[test]
    fn safetensors_rejects_bool_dtype_for_dense_tensor_loader() {
        let bytes = malformed_safetensors_bytes("BOOL", &[1], &[1]);

        let err = load_safetensors_from_bytes(&bytes).expect_err("bool dtype must fail");
        let msg = err.to_string();

        assert!(matches!(err, TensorIOError::Corrupt { .. }));
        assert!(
            msg.contains("integer/bool SafeTensors dtype") || msg.contains("unsupported"),
            "unexpected error: {msg}"
        );
    }

    // ── frankentorch-u0p: Audit edge cases ───────────────────────��─────

    #[test]
    fn native_format_rejects_shape_overflow() {
        // Craft a file with shape dimensions that overflow when multiplied:
        // shape = [usize::MAX, 2] => product overflows
        let mut data = Vec::new();
        data.extend_from_slice(b"FTSV");
        data.extend_from_slice(&1u32.to_le_bytes()); // version
        data.extend_from_slice(&1u64.to_le_bytes()); // num_tensors = 1
        // key: "x"
        data.extend_from_slice(&1u64.to_le_bytes());
        data.push(b'x');
        // ndim = 2
        data.extend_from_slice(&2u64.to_le_bytes());
        // shape[0] = usize::MAX, shape[1] = 2
        data.extend_from_slice(&(usize::MAX as u64).to_le_bytes());
        data.extend_from_slice(&2u64.to_le_bytes());
        // dtype tag = 0 (F64)
        data.push(0);

        let err = load_state_dict_from_bytes(&data).expect_err("shape overflow must fail");
        assert!(matches!(err, TensorIOError::Corrupt { .. }));
        assert!(err.to_string().contains("shape overflow"));
    }

    #[test]
    fn native_format_rejects_excessive_tensor_count() {
        // Craft a file claiming billions of tensors with only a few bytes remaining
        let mut data = Vec::new();
        data.extend_from_slice(b"FTSV");
        data.extend_from_slice(&1u32.to_le_bytes()); // version
        data.extend_from_slice(&u64::MAX.to_le_bytes()); // absurd num_tensors

        let err = load_state_dict_from_bytes(&data).expect_err("excessive count must fail");
        assert!(matches!(err, TensorIOError::Corrupt { .. }));
        assert!(err.to_string().contains("tensors but only"));
    }

    #[test]
    fn native_format_rejects_byte_count_overflow_f64() {
        // Craft a shape that doesn't overflow itself but numel * 8 does
        // shape = [usize::MAX / 4] => numel = usize::MAX/4, numel * 8 overflows
        let mut data = Vec::new();
        data.extend_from_slice(b"FTSV");
        data.extend_from_slice(&1u32.to_le_bytes()); // version
        data.extend_from_slice(&1u64.to_le_bytes()); // num_tensors = 1
        // key: "y"
        data.extend_from_slice(&1u64.to_le_bytes());
        data.push(b'y');
        // ndim = 1
        data.extend_from_slice(&1u64.to_le_bytes());
        // shape[0] = usize::MAX / 4 (won't overflow in shape product but numel*8 will)
        let big_dim = usize::MAX / 4;
        data.extend_from_slice(&(big_dim as u64).to_le_bytes());
        // dtype tag = 0 (F64)
        data.push(0);

        let err = load_state_dict_from_bytes(&data).expect_err("byte overflow must fail");
        assert!(matches!(err, TensorIOError::Corrupt { .. }));
        assert!(err.to_string().contains("overflow"));
    }

    #[test]
    fn native_format_round_trips_mixed_dtype_state_dict() {
        // A single state_dict mixing f64/f32/f16/bf16 must round-trip each tensor's
        // dtype, shape, and bit-exact values through one save/load. frankentorch-unwe6.
        let mut sd = BTreeMap::new();
        sd.insert(
            "f64".to_string(),
            make_f64_tensor(vec![1.5, -2.25, 3.0], vec![3]),
        );
        let f32_meta = TensorMeta::from_shape(vec![2], DType::F32, Device::Cpu);
        sd.insert(
            "f32".to_string(),
            DenseTensor::from_storage_f32(f32_meta, vec![0.5f32, -1.25]).unwrap(),
        );
        let f16_meta = TensorMeta::from_shape(vec![2], DType::F16, Device::Cpu);
        let f16_vals = vec![Float16::from_f32(1.0), Float16::from_f32(-0.5)];
        sd.insert(
            "f16".to_string(),
            DenseTensor::from_storage_f16(f16_meta, f16_vals.clone()).unwrap(),
        );
        let bf16_meta = TensorMeta::from_shape(vec![2], DType::BF16, Device::Cpu);
        let bf16_vals = vec![BFloat16::from_f32(2.0), BFloat16::from_f32(-3.5)];
        sd.insert(
            "bf16".to_string(),
            DenseTensor::from_storage_bf16(bf16_meta, bf16_vals.clone()).unwrap(),
        );

        let bytes = super::encode_state_dict_to_bytes(&sd).unwrap();
        let loaded = load_state_dict_from_bytes(&bytes).unwrap();
        assert_eq!(loaded.len(), 4);
        assert_eq!(loaded["f64"].meta().dtype(), DType::F64);
        assert_eq!(
            loaded["f64"].contiguous_values().unwrap(),
            &[1.5, -2.25, 3.0]
        );
        assert_eq!(loaded["f32"].meta().dtype(), DType::F32);
        assert_eq!(
            loaded["f32"].contiguous_values_f32().unwrap(),
            &[0.5f32, -1.25]
        );
        assert_eq!(loaded["f16"].meta().dtype(), DType::F16);
        assert_eq!(
            loaded["f16"].typed_storage().as_f16().unwrap(),
            f16_vals.as_slice()
        );
        assert_eq!(loaded["bf16"].meta().dtype(), DType::BF16);
        assert_eq!(
            loaded["bf16"].typed_storage().as_bf16().unwrap(),
            bf16_vals.as_slice()
        );
    }

    #[test]
    fn native_format_round_trip_zero_element_tensor() {
        let dir = test_temp_path("ft_test_zero_elem");
        let _ = std::fs::remove_file(&dir);
        let mut sd = BTreeMap::new();
        sd.insert("empty".to_string(), make_f64_tensor(vec![], vec![0]));

        save_state_dict(&sd, &dir).unwrap();
        let loaded = load_state_dict(&dir).unwrap();
        let _ = std::fs::remove_file(&dir);

        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded["empty"].meta().shape(), &[0]);
        assert!(loaded["empty"].contiguous_values().unwrap().is_empty());
    }

    #[test]
    fn native_format_round_trip_high_dimensional_tensor() {
        let dir = test_temp_path("ft_test_high_dim");
        let _ = std::fs::remove_file(&dir);
        let mut sd = BTreeMap::new();
        // 5D tensor: [1, 1, 1, 1, 2]
        sd.insert(
            "deep".to_string(),
            make_f64_tensor(vec![7.0, 8.0], vec![1, 1, 1, 1, 2]),
        );

        save_state_dict(&sd, &dir).unwrap();
        let loaded = load_state_dict(&dir).unwrap();
        let _ = std::fs::remove_file(&dir);

        assert_eq!(loaded["deep"].meta().shape(), &[1, 1, 1, 1, 2]);
        assert_eq!(loaded["deep"].contiguous_values().unwrap(), &[7.0, 8.0]);
    }

    /// Replay every fuzz-corpus seed for the checkpoint decoder and
    /// require that none of them panic. The fuzz target itself
    /// (`fuzz/fuzz_targets/ft_serialize_checkpoint.rs`) makes the same
    /// guarantee for libFuzzer-generated mutations, but those binaries
    /// only build under `cargo fuzz` (nightly + libfuzzer-sys runtime).
    /// Running the same seeds through a plain `cargo test` keeps the
    /// corpus from silently rotting and gives non-fuzz CI lanes a
    /// regression net for any future panic introduced into
    /// `decode_checkpoint` / `decode_snapshot`.
    #[test]
    fn checkpoint_decoder_corpus_seeds_do_not_panic() {
        let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let corpus_dir = manifest_dir
            .join("..")
            .join("..")
            .join("fuzz")
            .join("corpus")
            .join("ft_serialize_checkpoint");

        let entries = match std::fs::read_dir(&corpus_dir) {
            Ok(entries) => entries,
            Err(error) => {
                // Corpus directory absent (e.g. published-crates build that
                // ships only `crates/`). Skip rather than fail.
                eprintln!(
                    "checkpoint_decoder_corpus_seeds_do_not_panic: corpus dir not found at {} ({error}); skipping",
                    corpus_dir.display()
                );
                return;
            }
        };

        let mut seeds_seen = 0usize;
        for entry in entries {
            let entry = entry.expect("corpus dir read_dir entry");
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let bytes = std::fs::read(&path).expect("corpus seed read");
            let Ok(text) = std::str::from_utf8(&bytes) else {
                // Corpus seeds are JSON text; non-UTF-8 means the file
                // was truncated by an editor or a binary blob slipped
                // in. Either way the fuzz target itself short-circuits
                // on non-UTF-8, so we mirror that here.
                continue;
            };
            // Both decoder modes plus the snapshot wrapper — same
            // surface as the fuzz target.
            let _ = super::decode_checkpoint(text, super::DecodeMode::Strict);
            let _ = super::decode_checkpoint(text, super::DecodeMode::Hardened);
            let _ = super::decode_snapshot(text);
            seeds_seen += 1;
        }

        assert!(
            seeds_seen >= 21,
            "expected at least 21 corpus seeds, walked {seeds_seen} in {}",
            corpus_dir.display()
        );
    }

    #[test]
    fn native_format_round_trips_all_dense_dtypes_and_quantization() {
        use ft_core::{Complex64, Complex128};

        let mut sd = BTreeMap::new();
        sd.insert(
            "f64".to_string(),
            make_f64_tensor(vec![1.5, -2.25, 3.0], vec![3]),
        );
        sd.insert(
            "f32".to_string(),
            DenseTensor::from_contiguous_values_f32(vec![0.5_f32, -1.25], vec![2], Device::Cpu)
                .unwrap(),
        );
        sd.insert(
            "f16".to_string(),
            DenseTensor::from_contiguous_values_f16(
                vec![Float16::from_f32(1.0), Float16::from_f32(-0.5)],
                vec![2],
                Device::Cpu,
            )
            .unwrap(),
        );
        sd.insert(
            "bf16".to_string(),
            DenseTensor::from_contiguous_values_bf16(
                vec![BFloat16::from_f32(2.0), BFloat16::from_f32(-3.5)],
                vec![2],
                Device::Cpu,
            )
            .unwrap(),
        );
        let c64_vals = vec![Complex64::new(1.25, -0.5), Complex64::new(-3.0, 4.5)];
        sd.insert(
            "c64".to_string(),
            DenseTensor::from_contiguous_values_complex64(c64_vals.clone(), vec![2], Device::Cpu)
                .unwrap(),
        );
        let c128_vals = vec![
            Complex128::new(1.125, -2.5),
            Complex128::new(0.0, 9.75),
            Complex128::new(-4.25, 1.0),
        ];
        sd.insert(
            "c128".to_string(),
            DenseTensor::from_contiguous_values_complex128(c128_vals.clone(), vec![3], Device::Cpu)
                .unwrap(),
        );
        sd.insert(
            "qint8_tensor".to_string(),
            DenseTensor::from_contiguous_values_qint8(
                vec![-12_i8, 0, 7, 42],
                vec![2, 2],
                Device::Cpu,
                0.125,
                -3,
            )
            .unwrap(),
        );
        sd.insert(
            "qint8_channel".to_string(),
            DenseTensor::from_contiguous_values_qint8_per_channel(
                vec![-5_i8, 10, -20, 30],
                vec![2, 2],
                Device::Cpu,
                vec![0.25, 0.5],
                vec![-1, 2],
                0,
            )
            .unwrap(),
        );
        sd.insert(
            "quint8_tensor".to_string(),
            DenseTensor::from_contiguous_values_quint8(
                vec![10_u8, 128, 250],
                vec![3],
                Device::Cpu,
                0.5,
                128,
            )
            .unwrap(),
        );
        sd.insert(
            "quint8_channel".to_string(),
            DenseTensor::from_contiguous_values_quint8_per_channel(
                vec![1_u8, 2, 3, 4],
                vec![2, 2],
                Device::Cpu,
                vec![0.1, 0.2],
                vec![10, 20],
                1,
            )
            .unwrap(),
        );

        let encoded = super::encode_state_dict_to_bytes(&sd).unwrap();
        let path = test_temp_path("ft_test_all_dense_dtypes_native.ftsv");
        let _ = std::fs::remove_file(&path);
        save_state_dict(&sd, &path).unwrap();
        let persisted = std::fs::read(&path).unwrap();
        let loaded = load_state_dict(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(persisted, encoded);
        assert_eq!(loaded.len(), sd.len());
        assert_eq!(
            loaded["c64"].contiguous_values_complex64().unwrap(),
            c64_vals
        );
        assert_eq!(
            loaded["c128"].contiguous_values_complex128().unwrap(),
            c128_vals
        );
        assert_eq!(
            loaded["qint8_tensor"].typed_storage().as_qint8().unwrap(),
            &[-12_i8, 0, 7, 42]
        );
        assert_eq!(
            loaded["qint8_tensor"].meta().quantization(),
            sd["qint8_tensor"].meta().quantization()
        );
        assert_eq!(
            loaded["qint8_channel"].typed_storage().as_qint8().unwrap(),
            &[-5_i8, 10, -20, 30]
        );
        assert_eq!(
            loaded["qint8_channel"].meta().quantization(),
            sd["qint8_channel"].meta().quantization()
        );
        assert_eq!(
            loaded["quint8_tensor"].typed_storage().as_quint8().unwrap(),
            &[10_u8, 128, 250]
        );
        assert_eq!(
            loaded["quint8_tensor"].meta().quantization(),
            sd["quint8_tensor"].meta().quantization()
        );
        assert_eq!(
            loaded["quint8_channel"]
                .typed_storage()
                .as_quint8()
                .unwrap(),
            &[1_u8, 2, 3, 4]
        );
        assert_eq!(
            loaded["quint8_channel"].meta().quantization(),
            sd["quint8_channel"].meta().quantization()
        );
    }

    #[test]
    fn native_format_round_trips_typed_state_dict_i64_i32_bool() {
        use super::{
            TypedStateEntry, encode_typed_state_dict_to_bytes, load_typed_state_dict,
            save_typed_state_dict,
        };
        use ft_core::{DenseBoolTensor, DenseI32Tensor, DenseI64Tensor};

        let mut sd = BTreeMap::new();
        sd.insert(
            "dense_f32".to_string(),
            TypedStateEntry::Dense(
                DenseTensor::from_contiguous_values_f32(vec![1.0_f32, 2.0], vec![2], Device::Cpu)
                    .unwrap(),
            ),
        );
        sd.insert(
            "indices_i64".to_string(),
            TypedStateEntry::I64(
                DenseI64Tensor::from_contiguous_values(
                    vec![-100_i64, 0, 42, 9_000_000_000],
                    vec![2, 2],
                    Device::Cpu,
                )
                .unwrap(),
            ),
        );
        sd.insert(
            "counts_i32".to_string(),
            TypedStateEntry::I32(
                DenseI32Tensor::from_contiguous_values(vec![-7_i32, 14, 28], vec![3], Device::Cpu)
                    .unwrap(),
            ),
        );
        sd.insert(
            "mask_bool".to_string(),
            TypedStateEntry::Bool(
                DenseBoolTensor::from_bools(&[true, false, true, true], vec![2, 2], Device::Cpu)
                    .unwrap(),
            ),
        );

        let bytes = encode_typed_state_dict_to_bytes(&sd).unwrap();
        let path = test_temp_path("ft_test_typed_state_dict.ftsv");
        let _ = std::fs::remove_file(&path);
        save_typed_state_dict(&sd, &path).unwrap();
        let persisted = std::fs::read(&path).unwrap();
        let loaded = load_typed_state_dict(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(persisted, bytes);
        assert_eq!(loaded.len(), 4);
        assert_eq!(
            loaded["dense_f32"]
                .as_dense()
                .unwrap()
                .contiguous_values_f32()
                .unwrap(),
            &[1.0_f32, 2.0]
        );
        assert_eq!(
            loaded["indices_i64"]
                .as_i64()
                .unwrap()
                .contiguous_values()
                .unwrap(),
            vec![-100_i64, 0, 42, 9_000_000_000]
        );
        assert_eq!(
            loaded["counts_i32"]
                .as_i32()
                .unwrap()
                .contiguous_values()
                .unwrap(),
            vec![-7_i32, 14, 28]
        );
        assert_eq!(
            loaded["mask_bool"]
                .as_bool()
                .unwrap()
                .contiguous_values()
                .unwrap(),
            &[1_u8, 0, 1, 1]
        );
    }

    #[test]
    fn onnx_sequential_export_multi_layer_linear_activation_layernorm() {
        use super::{
            OnnxActivation, OnnxLayerSpec, OnnxSequentialExportConfig,
            export_sequential_onnx_to_bytes, save_sequential_onnx,
        };

        let mut config = OnnxSequentialExportConfig::new("ft_sequential_mlp", "input", "logits");
        config.batch_size = Some(4);

        let layers = vec![
            OnnxLayerSpec::Linear {
                name: "fc1".to_string(),
                weight: DenseTensor::from_contiguous_values_f32(
                    vec![0.1_f32, 0.2, 0.3, 0.4, 0.5, 0.6],
                    vec![3, 2],
                    Device::Cpu,
                )
                .unwrap(),
                bias: Some(
                    DenseTensor::from_contiguous_values_f32(
                        vec![0.01_f32, 0.02, 0.03],
                        vec![3],
                        Device::Cpu,
                    )
                    .unwrap(),
                ),
            },
            OnnxLayerSpec::Activation {
                name: "act1".to_string(),
                kind: OnnxActivation::Relu,
            },
            OnnxLayerSpec::LayerNorm {
                name: "ln1".to_string(),
                weight: DenseTensor::from_contiguous_values_f32(
                    vec![1.0_f32, 1.0, 1.0],
                    vec![3],
                    Device::Cpu,
                )
                .unwrap(),
                bias: Some(
                    DenseTensor::from_contiguous_values_f32(
                        vec![0.0_f32, 0.0, 0.0],
                        vec![3],
                        Device::Cpu,
                    )
                    .unwrap(),
                ),
                eps: 1e-5,
            },
            OnnxLayerSpec::Activation {
                name: "act2".to_string(),
                kind: OnnxActivation::Silu,
            },
            OnnxLayerSpec::Linear {
                name: "fc2".to_string(),
                weight: DenseTensor::from_contiguous_values_f32(
                    vec![0.7_f32, -0.4, 0.9],
                    vec![1, 3],
                    Device::Cpu,
                )
                .unwrap(),
                bias: None,
            },
        ];

        let bytes = export_sequential_onnx_to_bytes(&config, &layers).unwrap();
        let path = test_temp_path("ft_test_sequential_mlp.onnx");
        let _ = std::fs::remove_file(&path);
        save_sequential_onnx(&config, &layers, &path).unwrap();
        let persisted = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(persisted, bytes);
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.contains("ft_sequential_mlp"));
        assert!(text.contains("MatMul"));
        assert!(text.contains("Relu"));
        assert!(text.contains("LayerNormalization"));
        assert!(text.contains("Sigmoid"));
        assert!(text.contains("Mul"));
    }
}
