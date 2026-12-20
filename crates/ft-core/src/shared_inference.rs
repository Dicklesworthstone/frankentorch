//! Versioned immutable shared inference state, attention-page storage, typed
//! prefix keys, explicit allocation accounting, cooperative cancellation, and
//! completion fences for FrankenOS UCR-38 (`frankentorch-fos-ucr-38-yi6`).
//!
//! # Contract Summary
//! - **Immutability**: Once published into [`SharedInferencePool`], encoder
//!   states (G4) and KV attention pages (G5) are strictly immutable and
//!   identified by a typed [`SharedPrefixKey`] binding interface version, state
//!   kind, exact input digest, model identity, sharing authority, generation,
//!   numeric route digest, and logical page range.
//! - **Authority & Route Isolation**: Changing any field of [`SharedPrefixKey`]
//!   (e.g., sharing authority, generation, numeric route, model, or input
//!   digest) forces a cache miss and records the exact mismatch cause.
//! - **Private Continuation**: Caller-private decoder continuation buffers live
//!   exclusively in [`PrivateContinuationState`] outside the shared pool and
//!   require matching `(SharingAuthority, caller_session_id)` to read.
//! - **Fence-Gated Physical Reuse**: Retiring or resetting a key performs a
//!   *logical release* only (`LogicalRelease`). Physical backing memory cannot
//!   be scrubbed or handed to another allocation (`PhysicalReuse`) until every
//!   active [`SharedStateLease`] drops **and** every attached [`FenceId`]
//!   resolves (`PhysicalReclaimReady`).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::{DType, DenseTensor, DenseTensorError, TensorStorage};

/// Public interface version for UCR-38 shared inference states and pages.
pub const SHARED_INFERENCE_INTERFACE_VERSION: u32 = 1;

/// Cryptographic 256-bit digest (FIPS 180-4 SHA-256) used to pin exact inputs,
/// model weights, numeric routes, and bit-exact parity vectors.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContentDigest(pub [u8; 32]);

impl ContentDigest {
    /// Construct a digest from raw SHA-256 bytes.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Return the underlying 32 bytes.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Lowercase hexadecimal representation (64 hex chars).
    #[must_use]
    pub fn to_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(64);
        for &byte in &self.0 {
            out.push(HEX[(byte >> 4) as usize] as char);
            out.push(HEX[(byte & 0x0f) as usize] as char);
        }
        out
    }
}

impl fmt::Debug for ContentDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ContentDigest({})", self.to_hex())
    }
}

impl fmt::Display for ContentDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// Pure-Rust, zero-`unsafe` FIPS 180-4 SHA-256 incremental hasher so `ft-core`
/// needs no extra external dependencies to produce canonical content digests.
#[derive(Clone)]
pub struct Sha256Hasher {
    state: [u32; 8],
    block: [u8; 64],
    block_len: usize,
    total_bytes: u64,
}

impl Default for Sha256Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256Hasher {
    const INIT: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    /// Create a fresh SHA-256 hasher.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: Self::INIT,
            block: [0u8; 64],
            block_len: 0,
            total_bytes: 0,
        }
    }

    /// Feed bytes into the hash state.
    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.block_len > 0 {
            let need = 64 - self.block_len;
            if data.len() < need {
                self.block[self.block_len..self.block_len + data.len()].copy_from_slice(data);
                self.block_len += data.len();
                return;
            }
            self.block[self.block_len..64].copy_from_slice(&data[..need]);
            let block_copy = self.block;
            Self::compress(&mut self.state, &block_copy);
            self.block_len = 0;
            data = &data[need..];
        }
        while data.len() >= 64 {
            let mut chunk = [0u8; 64];
            chunk.copy_from_slice(&data[..64]);
            Self::compress(&mut self.state, &chunk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.block[..data.len()].copy_from_slice(data);
            self.block_len = data.len();
        }
    }

    /// Feed a length-prefixed UTF-8 string to prevent canonical boundary ambiguity.
    pub fn update_len_prefixed_str(&mut self, s: &str) {
        self.update(&(s.len() as u64).to_le_bytes());
        self.update(s.as_bytes());
    }

    /// Feed a `u64` in little-endian order.
    pub fn update_u64(&mut self, v: u64) {
        self.update(&v.to_le_bytes());
    }

    /// Feed a `u32` in little-endian order.
    pub fn update_u32(&mut self, v: u32) {
        self.update(&v.to_le_bytes());
    }

    /// Finalize and return the 32-byte SHA-256 digest.
    #[must_use]
    pub fn finalize(mut self) -> ContentDigest {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.block[self.block_len] = 0x80;
        self.block_len += 1;
        if self.block_len > 56 {
            self.block[self.block_len..64].fill(0);
            let block_copy = self.block;
            Self::compress(&mut self.state, &block_copy);
            self.block.fill(0);
        } else {
            self.block[self.block_len..56].fill(0);
        }
        self.block[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block_copy = self.block;
        Self::compress(&mut self.state, &block_copy);

        let mut out = [0u8; 32];
        for (i, &word) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }
        ContentDigest(out)
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for (&k_i, &w_i) in Self::K.iter().zip(w.iter()) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k_i)
                .wrapping_add(w_i);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }
}

/// Compute SHA-256 of raw bytes.
#[must_use]
pub fn sha256_bytes(data: &[u8]) -> ContentDigest {
    let mut h = Sha256Hasher::new();
    h.update(data);
    h.finalize()
}

/// Compute SHA-256 of exact IEEE-754 little-endian `f32` bit patterns.
#[must_use]
pub fn sha256_f32_bits(values: &[f32]) -> ContentDigest {
    let mut h = Sha256Hasher::new();
    h.update(b"ft:f32:");
    h.update_u64(values.len() as u64);
    for &v in values {
        h.update(&v.to_bits().to_le_bytes());
    }
    h.finalize()
}

/// Compute SHA-256 of exact IEEE-754 little-endian `f64` bit patterns.
#[must_use]
pub fn sha256_f64_bits(values: &[f64]) -> ContentDigest {
    let mut h = Sha256Hasher::new();
    h.update(b"ft:f64:");
    h.update_u64(values.len() as u64);
    for &v in values {
        h.update(&v.to_bits().to_le_bytes());
    }
    h.finalize()
}

/// Compute a canonical exact input digest over a `DenseTensor`'s dtype, shape,
/// and logical element bit patterns (independent of physical strides/offset).
pub fn sha256_dense_tensor(tensor: &DenseTensor) -> Result<ContentDigest, DenseTensorError> {
    let compact = tensor.to_contiguous()?;
    let meta = compact.meta();
    let mut h = Sha256Hasher::new();
    h.update(b"ft:dense_tensor:v1:");
    h.update_len_prefixed_str(&format!("{:?}", meta.dtype()));
    h.update_u64(meta.shape().len() as u64);
    for &dim in meta.shape() {
        h.update_u64(dim as u64);
    }
    match compact.typed_storage() {
        TensorStorage::F64(v) => {
            for &x in v.iter() {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        TensorStorage::F64Inline4(v) => {
            for &x in v.as_slice() {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        TensorStorage::F32(v) => {
            for &x in v.iter() {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        TensorStorage::F16(v) => {
            for &x in v.iter() {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        TensorStorage::BF16(v) => {
            for &x in v.iter() {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        TensorStorage::I32(v) => {
            for &x in v.iter() {
                h.update(&x.to_le_bytes());
            }
        }
        TensorStorage::I64(v) => {
            for &x in v.iter() {
                h.update(&x.to_le_bytes());
            }
        }
        TensorStorage::Bool(v) => {
            for &x in v.iter() {
                h.update(&[u8::from(x)]);
            }
        }
        TensorStorage::QInt8(v) => {
            for &x in v.iter() {
                h.update(&x.to_le_bytes());
            }
        }
        TensorStorage::QUInt8(v) => {
            h.update(v.as_slice());
        }
        TensorStorage::Complex64(v) => {
            for &z in v.iter() {
                h.update(&z.re.to_bits().to_le_bytes());
                h.update(&z.im.to_bits().to_le_bytes());
            }
        }
        TensorStorage::Complex128(v) => {
            for &z in v.iter() {
                h.update(&z.re.to_bits().to_le_bytes());
                h.update(&z.im.to_bits().to_le_bytes());
            }
        }
    }
    Ok(h.finalize())
}

/// Pinned accumulator precision for deterministic tiled reductions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AccumulatorPrecision {
    /// Accumulate products and tile sums in IEEE-754 `f32`.
    F32,
    /// Accumulate products and tile sums in IEEE-754 `f64` before final rounding.
    F64,
}

/// Pinned IEEE rounding mode for deterministic reductions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RoundingMode {
    /// IEEE-754 round-to-nearest, ties-to-even (no FMA contraction).
    NearestTiesToEven,
}

/// Pinned logical reduction order, independent of physical memory layout,
/// page boundaries, batch size, and worker thread scheduling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReductionOrder {
    /// Partition logical coordinates into fixed tiles `[0..T, T..2T, ...]`, sum
    /// left-to-right within each tile, then fold tile subtotals left-to-right.
    FixedLogicalTileLeftToRight,
}

/// Pinned exponential implementation for attention softmax weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExpImplementation {
    /// Portable pure-Rust `libm::exp` / `libm::expf` (immune to global polynomial toggles).
    LibmExact,
}

/// Pinned, versioned specification of the numeric route used to compute shared
/// encoder states and attention outputs.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct NumericRouteSpec {
    pub route_version: u32,
    pub route_id: String,
    pub input_dtype: DType,
    pub accumulator_precision: AccumulatorPrecision,
    pub rounding_mode: RoundingMode,
    pub reduction_order: ReductionOrder,
    pub exp_impl: ExpImplementation,
    /// Logical reduction tile size along matrix `K` / attention head dim `d_k`.
    pub k_tile_size: usize,
    /// Logical query tile size along `seq_q`.
    pub q_tile_size: usize,
    /// Logical KV reduction tile size along `seq_k` (independent of physical page size).
    pub kv_tile_size: usize,
}

impl NumericRouteSpec {
    /// Canonical `f32` I/O route with `f64` accumulation and explicit logical tiles.
    #[must_use]
    pub fn f32_accum_f64(k_tile_size: usize, q_tile_size: usize, kv_tile_size: usize) -> Self {
        Self {
            route_version: SHARED_INFERENCE_INTERFACE_VERSION,
            route_id: format!(
                "cpu-f32-accf64-kt{k_tile_size}-qt{q_tile_size}-kvt{kv_tile_size}-ieee-libm-v1"
            ),
            input_dtype: DType::F32,
            accumulator_precision: AccumulatorPrecision::F64,
            rounding_mode: RoundingMode::NearestTiesToEven,
            reduction_order: ReductionOrder::FixedLogicalTileLeftToRight,
            exp_impl: ExpImplementation::LibmExact,
            k_tile_size,
            q_tile_size,
            kv_tile_size,
        }
    }

    /// Canonical `f32` I/O route with `f32` accumulation and explicit logical tiles.
    #[must_use]
    pub fn f32_accum_f32(k_tile_size: usize, q_tile_size: usize, kv_tile_size: usize) -> Self {
        Self {
            route_version: SHARED_INFERENCE_INTERFACE_VERSION,
            route_id: format!(
                "cpu-f32-accf32-kt{k_tile_size}-qt{q_tile_size}-kvt{kv_tile_size}-ieee-libm-v1"
            ),
            input_dtype: DType::F32,
            accumulator_precision: AccumulatorPrecision::F32,
            rounding_mode: RoundingMode::NearestTiesToEven,
            reduction_order: ReductionOrder::FixedLogicalTileLeftToRight,
            exp_impl: ExpImplementation::LibmExact,
            k_tile_size,
            q_tile_size,
            kv_tile_size,
        }
    }

    /// Canonical `f64` I/O route with `f64` accumulation and explicit logical tiles.
    #[must_use]
    pub fn f64_accum_f64(k_tile_size: usize, q_tile_size: usize, kv_tile_size: usize) -> Self {
        Self {
            route_version: SHARED_INFERENCE_INTERFACE_VERSION,
            route_id: format!(
                "cpu-f64-accf64-kt{k_tile_size}-qt{q_tile_size}-kvt{kv_tile_size}-ieee-libm-v1"
            ),
            input_dtype: DType::F64,
            accumulator_precision: AccumulatorPrecision::F64,
            rounding_mode: RoundingMode::NearestTiesToEven,
            reduction_order: ReductionOrder::FixedLogicalTileLeftToRight,
            exp_impl: ExpImplementation::LibmExact,
            k_tile_size,
            q_tile_size,
            kv_tile_size,
        }
    }

    /// Validate that tile sizes and precision combination are legal.
    pub fn validate(&self) -> Result<(), SharedStorageError> {
        if self.route_version == 0 {
            return Err(SharedStorageError::InvalidRoute {
                reason: "route_version must be >= 1",
            });
        }
        if !matches!(self.input_dtype, DType::F32 | DType::F64) {
            return Err(SharedStorageError::InvalidRoute {
                reason: "deterministic route input_dtype must be F32 or F64",
            });
        }
        if self.input_dtype == DType::F64 && self.accumulator_precision == AccumulatorPrecision::F32
        {
            return Err(SharedStorageError::InvalidRoute {
                reason: "F64 input route cannot narrow accumulator precision to F32",
            });
        }
        if self.k_tile_size == 0 || self.q_tile_size == 0 || self.kv_tile_size == 0 {
            return Err(SharedStorageError::InvalidRoute {
                reason: "all logical tile sizes (k_tile_size, q_tile_size, kv_tile_size) must be >= 1",
            });
        }
        Ok(())
    }

    /// Compute the canonical SHA-256 digest of this route specification.
    #[must_use]
    pub fn route_digest(&self) -> ContentDigest {
        let mut h = Sha256Hasher::new();
        h.update(b"ft:numeric_route:v1:");
        h.update_u32(self.route_version);
        h.update_len_prefixed_str(&self.route_id);
        h.update_len_prefixed_str(&format!("{:?}", self.input_dtype));
        h.update_len_prefixed_str(&format!("{:?}", self.accumulator_precision));
        h.update_len_prefixed_str(&format!("{:?}", self.rounding_mode));
        h.update_len_prefixed_str(&format!("{:?}", self.reduction_order));
        h.update_len_prefixed_str(&format!("{:?}", self.exp_impl));
        h.update_u64(self.k_tile_size as u64);
        h.update_u64(self.q_tile_size as u64);
        h.update_u64(self.kv_tile_size as u64);
        h.finalize()
    }
}

/// Kind of immutable shared inference artifact stored in [`SharedInferencePool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SharedStateKind {
    /// G4 immutable encoder hidden-state representation.
    EncoderState,
    /// G5 immutable text-decoder KV attention page.
    AttentionKvPage,
}

/// Typed model identity binding model name and exact weights revision digest.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModelId {
    pub name: String,
    pub weights_digest: ContentDigest,
}

impl ModelId {
    #[must_use]
    pub fn new(name: impl Into<String>, weights_digest: ContentDigest) -> Self {
        Self {
            name: name.into(),
            weights_digest,
        }
    }
}

/// Explicit sharing authority domain (tenant / security principal / capability).
/// Two callers with different [`SharingAuthority`] values can never hit each
/// other's cached states or pages.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SharingAuthority {
    pub tenant: String,
    pub scope: String,
    pub capability_id: String,
}

impl SharingAuthority {
    #[must_use]
    pub fn new(
        tenant: impl Into<String>,
        scope: impl Into<String>,
        capability_id: impl Into<String>,
    ) -> Self {
        Self {
            tenant: tenant.into(),
            scope: scope.into(),
            capability_id: capability_id.into(),
        }
    }
}

/// Monotonic cache generation / epoch identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GenerationId(pub u64);

/// Typed prefix key binding exact input, model, sharing authority, generation,
/// numeric route, and logical page coordinates.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SharedPrefixKey {
    pub interface_version: u32,
    pub kind: SharedStateKind,
    pub exact_input_digest: ContentDigest,
    pub model: ModelId,
    pub sharing_authority: SharingAuthority,
    pub generation: GenerationId,
    pub numeric_route_digest: ContentDigest,
    pub page_index: u32,
    pub prefix_token_start: usize,
    pub prefix_token_end: usize,
}

impl SharedPrefixKey {
    /// Construct a versioned prefix key for a G4 immutable encoder state.
    #[must_use]
    pub fn for_encoder_state(
        exact_input_digest: ContentDigest,
        model: ModelId,
        sharing_authority: SharingAuthority,
        generation: GenerationId,
        route: &NumericRouteSpec,
        token_count: usize,
    ) -> Self {
        Self {
            interface_version: SHARED_INFERENCE_INTERFACE_VERSION,
            kind: SharedStateKind::EncoderState,
            exact_input_digest,
            model,
            sharing_authority,
            generation,
            numeric_route_digest: route.route_digest(),
            page_index: 0,
            prefix_token_start: 0,
            prefix_token_end: token_count,
        }
    }

    /// Construct a versioned prefix key for a G5 immutable KV attention page.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn for_attention_page(
        exact_input_digest: ContentDigest,
        model: ModelId,
        sharing_authority: SharingAuthority,
        generation: GenerationId,
        route: &NumericRouteSpec,
        page_index: u32,
        prefix_token_start: usize,
        prefix_token_end: usize,
    ) -> Self {
        Self {
            interface_version: SHARED_INFERENCE_INTERFACE_VERSION,
            kind: SharedStateKind::AttentionKvPage,
            exact_input_digest,
            model,
            sharing_authority,
            generation,
            numeric_route_digest: route.route_digest(),
            page_index,
            prefix_token_start,
            prefix_token_end,
        }
    }

    /// Canonical SHA-256 digest of the entire typed prefix key.
    #[must_use]
    pub fn key_digest(&self) -> ContentDigest {
        let mut h = Sha256Hasher::new();
        h.update(b"ft:shared_prefix_key:v1:");
        h.update_u32(self.interface_version);
        h.update_len_prefixed_str(&format!("{:?}", self.kind));
        h.update(self.exact_input_digest.as_bytes());
        h.update_len_prefixed_str(&self.model.name);
        h.update(self.model.weights_digest.as_bytes());
        h.update_len_prefixed_str(&self.sharing_authority.tenant);
        h.update_len_prefixed_str(&self.sharing_authority.scope);
        h.update_len_prefixed_str(&self.sharing_authority.capability_id);
        h.update_u64(self.generation.0);
        h.update(self.numeric_route_digest.as_bytes());
        h.update_u32(self.page_index);
        h.update_u64(self.prefix_token_start as u64);
        h.update_u64(self.prefix_token_end as u64);
        h.finalize()
    }
}

/// Cooperative cancellation token shared across deterministic reduction loops
/// and pool publication calls.
#[derive(Debug, Clone, Default)]
pub struct CancellationToken {
    cancelled: Arc<AtomicBool>,
}

impl CancellationToken {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Signal cooperative cancellation.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// Query whether cancellation has been signalled.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Return `Err(SharedStorageError::Cancelled)` if cancelled.
    pub fn check(&self) -> Result<(), SharedStorageError> {
        if self.is_cancelled() {
            Err(SharedStorageError::Cancelled)
        } else {
            Ok(())
        }
    }
}

/// Physical slot identifier in [`SharedInferencePool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PhysicalSlotId(pub usize);

/// Unique identifier for an attached completion fence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FenceId(pub u64);

/// Explicit resource ceiling for [`SharedInferencePool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolBudget {
    /// Maximum total bytes across `live + retired_pending + free_pooled` slots.
    pub max_total_bytes: usize,
    /// Maximum number of concurrently allocated physical slots.
    pub max_slots: usize,
}

impl PoolBudget {
    #[must_use]
    pub const fn new(max_total_bytes: usize, max_slots: usize) -> Self {
        Self {
            max_total_bytes,
            max_slots,
        }
    }
}

/// Lifecycle state of a physical slot in [`SharedInferencePool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotLifecycleState {
    /// Published and reachable via its [`SharedPrefixKey`].
    Live,
    /// Logically released (unreachable by new lookups), but physically pinned
    /// by at least one active reader lease or unresolved completion fence.
    RetiredPendingFence,
    /// Physically reclaimed (payload scrubbed) and available for physical reuse.
    FreeReusable,
}

/// Point-in-time snapshot of a physical slot's lifecycle and fence state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotSnapshot {
    pub slot_id: PhysicalSlotId,
    pub state: SlotLifecycleState,
    pub reuse_epoch: u64,
    pub byte_capacity: usize,
    pub active_readers: usize,
    pub pending_fences: Vec<FenceId>,
}

/// Explicit memory and reuse accounting snapshot for [`SharedInferencePool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PoolAccounting {
    pub max_total_bytes: usize,
    pub max_slots: usize,
    pub live_slots: usize,
    pub retired_pending_slots: usize,
    pub free_reusable_slots: usize,
    pub live_bytes: usize,
    pub retired_pending_bytes: usize,
    pub free_reusable_bytes: usize,
    pub peak_allocated_bytes: usize,
    pub total_physical_allocations: u64,
    pub total_physical_reuses: u64,
    pub total_logical_releases: u64,
    pub total_physical_reclaims: u64,
    pub lookup_hits: u64,
    pub lookup_misses: u64,
    pub authority_mismatch_misses: u64,
    pub generation_mismatch_misses: u64,
    pub route_mismatch_misses: u64,
    pub budget_refusals: u64,
    pub cancelled_operations: u64,
}

impl PoolAccounting {
    /// Total bytes currently held by live and fence-pinned retired slots.
    #[must_use]
    pub const fn occupied_bytes(&self) -> usize {
        self.live_bytes + self.retired_pending_bytes
    }

    /// Total bytes committed across all physical slots (live + retired + free).
    #[must_use]
    pub const fn total_committed_bytes(&self) -> usize {
        self.live_bytes + self.retired_pending_bytes + self.free_reusable_bytes
    }
}

/// Structured reason why a pool lookup missed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LookupMissReason {
    /// A live entry matched input/model/page/route/generation, but differed in `sharing_authority`.
    AuthorityMismatch,
    /// A live entry matched input/model/page/route/authority, but differed in `generation`.
    GenerationMismatch,
    /// A live entry matched input/model/page/authority/generation, but differed in `numeric_route_digest`.
    RouteMismatch,
    /// A live entry matched input/page/authority/generation/route, but differed in `model`.
    ModelMismatch,
    /// A live entry matched model/page/authority/generation/route, but differed in `exact_input_digest`.
    InputDigestMismatch,
    /// No matching live entry exists (or it was logically retired/reset).
    NotFound,
}

/// Result returned when resolving a completion fence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FenceResolution {
    pub slot_id: PhysicalSlotId,
    pub fence_id: FenceId,
    pub remaining_fences: usize,
    pub active_readers: usize,
    /// `true` iff resolving this fence caused a `RetiredPendingFence` slot to
    /// scrub its payload and become `FreeReusable`.
    pub physically_reclaimed: bool,
}

/// Summary returned by [`SharedInferencePool::cancel_and_reset`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResetSummary {
    pub logically_released_slots: usize,
    pub immediately_reclaimed_slots: usize,
    pub still_pinned_by_readers_or_fences: usize,
}

/// Structured lifecycle audit event distinguishing logical release from
/// fence resolution and physical reuse.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PoolTraceEvent {
    AllocatePhysical {
        seq: u64,
        slot_id: PhysicalSlotId,
        reuse_epoch: u64,
        bytes: usize,
    },
    PhysicalReuse {
        seq: u64,
        slot_id: PhysicalSlotId,
        prev_epoch: u64,
        new_epoch: u64,
        bytes: usize,
    },
    Publish {
        seq: u64,
        key_digest: ContentDigest,
        slot_id: PhysicalSlotId,
        bytes: usize,
    },
    LookupHit {
        seq: u64,
        key_digest: ContentDigest,
        slot_id: PhysicalSlotId,
    },
    LookupMiss {
        seq: u64,
        key_digest: ContentDigest,
        reason: LookupMissReason,
    },
    LeaseAcquired {
        seq: u64,
        slot_id: PhysicalSlotId,
        active_readers: usize,
    },
    LeaseReleased {
        seq: u64,
        slot_id: PhysicalSlotId,
        active_readers: usize,
    },
    FenceAttached {
        seq: u64,
        slot_id: PhysicalSlotId,
        fence_id: FenceId,
        tag: String,
        pending_fences: usize,
    },
    FenceResolved {
        seq: u64,
        slot_id: PhysicalSlotId,
        fence_id: FenceId,
        pending_fences: usize,
    },
    LogicalRelease {
        seq: u64,
        key_digest: ContentDigest,
        slot_id: PhysicalSlotId,
        active_readers: usize,
        pending_fences: usize,
    },
    PhysicalReclaimReady {
        seq: u64,
        slot_id: PhysicalSlotId,
        bytes: usize,
    },
    BudgetRefused {
        seq: u64,
        requested_bytes: usize,
        available_bytes: usize,
        max_total_bytes: usize,
    },
    Cancelled {
        seq: u64,
        operation: String,
    },
    PoolReset {
        seq: u64,
        reason: String,
        logically_released_slots: usize,
        still_pinned_slots: usize,
    },
}

/// Structured error returned by shared inference pool and fenced storage ops.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SharedStorageError {
    InvalidRoute {
        reason: &'static str,
    },
    InvalidPayload {
        reason: &'static str,
    },
    KeyKindMismatch {
        expected: SharedStateKind,
        actual: SharedStateKind,
    },
    UnsupportedInterfaceVersion {
        expected: u32,
        actual: u32,
    },
    BudgetExceeded {
        requested_bytes: usize,
        available_bytes: usize,
        max_total_bytes: usize,
    },
    SlotLimitExceeded {
        max_slots: usize,
    },
    UnknownSlot(PhysicalSlotId),
    SlotNotFenceable {
        slot_id: PhysicalSlotId,
        state: SlotLifecycleState,
    },
    UnknownFence(FenceId),
    KeyNotFound(ContentDigest),
    AuthorityMismatch {
        expected_tenant: String,
        actual_tenant: String,
    },
    SessionMismatch {
        expected_session: u64,
        actual_session: u64,
    },
    Cancelled,
    DenseTensor(DenseTensorError),
}

impl From<DenseTensorError> for SharedStorageError {
    fn from(err: DenseTensorError) -> Self {
        Self::DenseTensor(err)
    }
}

impl fmt::Display for SharedStorageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRoute { reason } => write!(f, "invalid numeric route: {reason}"),
            Self::InvalidPayload { reason } => write!(f, "invalid shared payload: {reason}"),
            Self::KeyKindMismatch { expected, actual } => {
                write!(
                    f,
                    "prefix key kind mismatch: expected {expected:?}, got {actual:?}"
                )
            }
            Self::UnsupportedInterfaceVersion { expected, actual } => write!(
                f,
                "unsupported shared inference interface version: expected {expected}, got {actual}"
            ),
            Self::BudgetExceeded {
                requested_bytes,
                available_bytes,
                max_total_bytes,
            } => write!(
                f,
                "shared inference pool budget exceeded: requested={requested_bytes}B, available={available_bytes}B, max={max_total_bytes}B"
            ),
            Self::SlotLimitExceeded { max_slots } => {
                write!(
                    f,
                    "shared inference pool slot limit exceeded: max_slots={max_slots}"
                )
            }
            Self::UnknownSlot(id) => write!(f, "unknown physical slot {}", id.0),
            Self::SlotNotFenceable { slot_id, state } => {
                write!(
                    f,
                    "slot {} in state {state:?} cannot accept new fences",
                    slot_id.0
                )
            }
            Self::UnknownFence(id) => write!(f, "unknown or already-resolved fence {}", id.0),
            Self::KeyNotFound(digest) => write!(f, "shared prefix key {digest} not found"),
            Self::AuthorityMismatch {
                expected_tenant,
                actual_tenant,
            } => write!(
                f,
                "private continuation authority mismatch: expected tenant '{expected_tenant}', got '{actual_tenant}'"
            ),
            Self::SessionMismatch {
                expected_session,
                actual_session,
            } => write!(
                f,
                "private continuation caller session mismatch: expected {expected_session}, got {actual_session}"
            ),
            Self::Cancelled => write!(f, "operation cancelled cooperatively"),
            Self::DenseTensor(err) => write!(f, "dense tensor error: {err}"),
        }
    }
}

impl std::error::Error for SharedStorageError {}

/// Immutable G4 encoder hidden-state artifact stored in a fenced physical slot.
#[derive(Debug, Clone)]
pub struct ImmutableEncoderState {
    interface_version: u32,
    key: SharedPrefixKey,
    slot_id: PhysicalSlotId,
    reuse_epoch: u64,
    byte_size: usize,
    hidden_states: DenseTensor,
}

impl ImmutableEncoderState {
    #[must_use]
    pub const fn interface_version(&self) -> u32 {
        self.interface_version
    }

    #[must_use]
    pub const fn key(&self) -> &SharedPrefixKey {
        &self.key
    }

    #[must_use]
    pub const fn slot_id(&self) -> PhysicalSlotId {
        self.slot_id
    }

    #[must_use]
    pub const fn reuse_epoch(&self) -> u64 {
        self.reuse_epoch
    }

    #[must_use]
    pub const fn byte_size(&self) -> usize {
        self.byte_size
    }

    #[must_use]
    pub const fn hidden_states(&self) -> &DenseTensor {
        &self.hidden_states
    }
}

/// Immutable G5 KV attention page stored in a fenced physical slot.
///
/// Both `keys` (`[num_heads, page_tokens, d_k]`) and `values`
/// (`[num_heads, page_tokens, d_v]`) are compact contiguous tensors sharing
/// `F32` or `F64` dtype.
#[derive(Debug, Clone)]
pub struct ImmutableAttentionPage {
    interface_version: u32,
    key: SharedPrefixKey,
    slot_id: PhysicalSlotId,
    reuse_epoch: u64,
    byte_size: usize,
    num_heads: usize,
    page_tokens: usize,
    d_k: usize,
    d_v: usize,
    keys: DenseTensor,
    values: DenseTensor,
}

impl ImmutableAttentionPage {
    #[must_use]
    pub const fn interface_version(&self) -> u32 {
        self.interface_version
    }

    #[must_use]
    pub const fn key(&self) -> &SharedPrefixKey {
        &self.key
    }

    #[must_use]
    pub const fn slot_id(&self) -> PhysicalSlotId {
        self.slot_id
    }

    #[must_use]
    pub const fn reuse_epoch(&self) -> u64 {
        self.reuse_epoch
    }

    #[must_use]
    pub const fn byte_size(&self) -> usize {
        self.byte_size
    }

    #[must_use]
    pub const fn num_heads(&self) -> usize {
        self.num_heads
    }

    #[must_use]
    pub const fn page_tokens(&self) -> usize {
        self.page_tokens
    }

    #[must_use]
    pub const fn d_k(&self) -> usize {
        self.d_k
    }

    #[must_use]
    pub const fn d_v(&self) -> usize {
        self.d_v
    }

    #[must_use]
    pub fn dtype(&self) -> DType {
        self.keys.meta().dtype()
    }

    #[must_use]
    pub const fn keys(&self) -> &DenseTensor {
        &self.keys
    }

    #[must_use]
    pub const fn values(&self) -> &DenseTensor {
        &self.values
    }
}

/// Immutable payload carried by a [`SharedStateLease`].
#[derive(Debug, Clone)]
pub enum SharedStatePayload {
    Encoder(Arc<ImmutableEncoderState>),
    AttentionPage(Arc<ImmutableAttentionPage>),
}

impl SharedStatePayload {
    #[must_use]
    pub fn slot_id(&self) -> PhysicalSlotId {
        match self {
            Self::Encoder(state) => state.slot_id(),
            Self::AttentionPage(page) => page.slot_id(),
        }
    }

    #[must_use]
    pub fn reuse_epoch(&self) -> u64 {
        match self {
            Self::Encoder(state) => state.reuse_epoch(),
            Self::AttentionPage(page) => page.reuse_epoch(),
        }
    }

    #[must_use]
    pub fn byte_size(&self) -> usize {
        match self {
            Self::Encoder(state) => state.byte_size(),
            Self::AttentionPage(page) => page.byte_size(),
        }
    }

    #[must_use]
    pub fn key(&self) -> &SharedPrefixKey {
        match self {
            Self::Encoder(state) => state.key(),
            Self::AttentionPage(page) => page.key(),
        }
    }

    #[must_use]
    pub fn as_encoder(&self) -> Option<&ImmutableEncoderState> {
        match self {
            Self::Encoder(state) => Some(state),
            Self::AttentionPage(_) => None,
        }
    }

    #[must_use]
    pub fn as_attention_page(&self) -> Option<&ImmutableAttentionPage> {
        match self {
            Self::AttentionPage(page) => Some(page),
            Self::Encoder(_) => None,
        }
    }
}

/// Caller-private continuation state for G5 text decoding (suffix KV tokens
/// after the immutable shared prefix). Never enters [`SharedInferencePool`].
#[derive(Debug, Clone)]
pub struct PrivateContinuationState {
    owner_authority: SharingAuthority,
    caller_session_id: u64,
    shared_prefix_tokens: usize,
    num_heads: usize,
    continuation_tokens: usize,
    d_k: usize,
    d_v: usize,
    keys: DenseTensor,
    values: DenseTensor,
}

impl PrivateContinuationState {
    /// Construct a caller-private continuation suffix over `keys`
    /// (`[num_heads, continuation_tokens, d_k]`) and `values`
    /// (`[num_heads, continuation_tokens, d_v]`).
    pub fn new(
        owner_authority: SharingAuthority,
        caller_session_id: u64,
        shared_prefix_tokens: usize,
        keys: DenseTensor,
        values: DenseTensor,
    ) -> Result<Self, SharedStorageError> {
        let k_compact = keys.to_contiguous()?;
        let v_compact = values.to_contiguous()?;
        let (num_heads, continuation_tokens, d_k, d_v) = validate_kv_pair(&k_compact, &v_compact)?;
        Ok(Self {
            owner_authority,
            caller_session_id,
            shared_prefix_tokens,
            num_heads,
            continuation_tokens,
            d_k,
            d_v,
            keys: k_compact,
            values: v_compact,
        })
    }

    /// Enforce caller-private ownership before attaching to any reduction.
    pub fn authorize(
        &self,
        caller_authority: &SharingAuthority,
        caller_session_id: u64,
    ) -> Result<(), SharedStorageError> {
        if &self.owner_authority != caller_authority {
            return Err(SharedStorageError::AuthorityMismatch {
                expected_tenant: self.owner_authority.tenant.clone(),
                actual_tenant: caller_authority.tenant.clone(),
            });
        }
        if self.caller_session_id != caller_session_id {
            return Err(SharedStorageError::SessionMismatch {
                expected_session: self.caller_session_id,
                actual_session: caller_session_id,
            });
        }
        Ok(())
    }

    #[must_use]
    pub const fn owner_authority(&self) -> &SharingAuthority {
        &self.owner_authority
    }

    #[must_use]
    pub const fn caller_session_id(&self) -> u64 {
        self.caller_session_id
    }

    #[must_use]
    pub const fn shared_prefix_tokens(&self) -> usize {
        self.shared_prefix_tokens
    }

    #[must_use]
    pub const fn num_heads(&self) -> usize {
        self.num_heads
    }

    #[must_use]
    pub const fn continuation_tokens(&self) -> usize {
        self.continuation_tokens
    }

    #[must_use]
    pub const fn d_k(&self) -> usize {
        self.d_k
    }

    #[must_use]
    pub const fn d_v(&self) -> usize {
        self.d_v
    }

    #[must_use]
    pub fn dtype(&self) -> DType {
        self.keys.meta().dtype()
    }

    #[must_use]
    pub const fn keys(&self) -> &DenseTensor {
        &self.keys
    }

    #[must_use]
    pub const fn values(&self) -> &DenseTensor {
        &self.values
    }
}

struct PhysicalSlot {
    slot_id: PhysicalSlotId,
    state: SlotLifecycleState,
    reuse_epoch: u64,
    byte_capacity: usize,
    active_readers: usize,
    pending_fences: BTreeSet<FenceId>,
    key: Option<SharedPrefixKey>,
    payload: Option<SharedStatePayload>,
}

struct PoolInner {
    budget: PoolBudget,
    slots: Vec<PhysicalSlot>,
    live_index: BTreeMap<SharedPrefixKey, PhysicalSlotId>,
    fence_to_slot: BTreeMap<FenceId, PhysicalSlotId>,
    next_fence_id: u64,
    next_seq: u64,
    accounting: PoolAccounting,
    trace: Vec<PoolTraceEvent>,
}

impl PoolInner {
    fn next_seq(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        seq
    }

    fn record(&mut self, event: PoolTraceEvent) {
        self.trace.push(event);
    }

    fn maybe_reclaim_slot(&mut self, slot_idx: usize) -> bool {
        let can_reclaim = {
            let slot = &self.slots[slot_idx];
            slot.state == SlotLifecycleState::RetiredPendingFence
                && slot.active_readers == 0
                && slot.pending_fences.is_empty()
        };
        if !can_reclaim {
            return false;
        }
        let slot = &mut self.slots[slot_idx];
        let slot_id = slot.slot_id;
        let bytes = slot.byte_capacity;
        // Drop immutable payload reference and clear key so no stale state survives reuse.
        slot.payload = None;
        slot.key = None;
        slot.state = SlotLifecycleState::FreeReusable;

        self.accounting.retired_pending_slots -= 1;
        self.accounting.retired_pending_bytes -= bytes;
        self.accounting.free_reusable_slots += 1;
        self.accounting.free_reusable_bytes += bytes;
        self.accounting.total_physical_reclaims += 1;

        let seq = self.next_seq();
        self.record(PoolTraceEvent::PhysicalReclaimReady {
            seq,
            slot_id,
            bytes,
        });
        true
    }

    fn diagnose_miss(&self, query: &SharedPrefixKey) -> LookupMissReason {
        let mut saw_authority = false;
        let mut saw_generation = false;
        let mut saw_route = false;
        let mut saw_model = false;
        let mut saw_input = false;
        for existing in self.live_index.keys() {
            if existing.kind != query.kind
                || existing.page_index != query.page_index
                || existing.prefix_token_start != query.prefix_token_start
                || existing.prefix_token_end != query.prefix_token_end
            {
                continue;
            }
            let same_input = existing.exact_input_digest == query.exact_input_digest;
            let same_model = existing.model == query.model;
            let same_auth = existing.sharing_authority == query.sharing_authority;
            let same_gen = existing.generation == query.generation;
            let same_route = existing.numeric_route_digest == query.numeric_route_digest;

            if same_input && same_model && same_gen && same_route && !same_auth {
                saw_authority = true;
            } else if same_input && same_model && same_auth && same_route && !same_gen {
                saw_generation = true;
            } else if same_input && same_model && same_auth && same_gen && !same_route {
                saw_route = true;
            } else if same_input && same_auth && same_gen && same_route && !same_model {
                saw_model = true;
            } else if same_model && same_auth && same_gen && same_route && !same_input {
                saw_input = true;
            }
        }
        if saw_authority {
            LookupMissReason::AuthorityMismatch
        } else if saw_generation {
            LookupMissReason::GenerationMismatch
        } else if saw_route {
            LookupMissReason::RouteMismatch
        } else if saw_model {
            LookupMissReason::ModelMismatch
        } else if saw_input {
            LookupMissReason::InputDigestMismatch
        } else {
            LookupMissReason::NotFound
        }
    }

    fn allocate_or_reuse_slot(
        &mut self,
        requested_bytes: usize,
    ) -> Result<(PhysicalSlotId, u64), SharedStorageError> {
        // First try to reuse an existing `FreeReusable` slot with sufficient capacity
        // (best-fit smallest sufficient free slot; NEVER touches `RetiredPendingFence`).
        let reusable_idx = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                s.state == SlotLifecycleState::FreeReusable
                    && s.active_readers == 0
                    && s.pending_fences.is_empty()
                    && s.byte_capacity >= requested_bytes
            })
            .min_by_key(|(_, s)| (s.byte_capacity, s.slot_id.0))
            .map(|(idx, _)| idx);

        if let Some(idx) = reusable_idx {
            let slot = &mut self.slots[idx];
            let slot_id = slot.slot_id;
            let prev_epoch = slot.reuse_epoch;
            let new_epoch = prev_epoch + 1;
            let bytes = slot.byte_capacity;
            slot.reuse_epoch = new_epoch;
            slot.state = SlotLifecycleState::Live;

            self.accounting.free_reusable_slots -= 1;
            self.accounting.free_reusable_bytes -= bytes;
            self.accounting.live_slots += 1;
            self.accounting.live_bytes += bytes;
            self.accounting.total_physical_reuses += 1;

            let seq = self.next_seq();
            self.record(PoolTraceEvent::PhysicalReuse {
                seq,
                slot_id,
                prev_epoch,
                new_epoch,
                bytes,
            });
            return Ok((slot_id, new_epoch));
        }

        // If a smaller `FreeReusable` slot exists and reclaiming its committed bytes
        // makes room for a fresh slot within budget, grow that free slot's backing
        // (only if completely unfenced & zero readers).
        let growable_idx = self
            .slots
            .iter()
            .enumerate()
            .find(|(_, s)| {
                s.state == SlotLifecycleState::FreeReusable
                    && s.active_readers == 0
                    && s.pending_fences.is_empty()
            })
            .map(|(idx, _)| idx);

        if let Some(idx) = growable_idx {
            let old_bytes = self.slots[idx].byte_capacity;
            let delta = requested_bytes.saturating_sub(old_bytes);
            let committed = self.accounting.total_committed_bytes();
            let available = self.budget.max_total_bytes.saturating_sub(committed);
            if delta > available {
                self.accounting.budget_refusals += 1;
                let seq = self.next_seq();
                self.record(PoolTraceEvent::BudgetRefused {
                    seq,
                    requested_bytes,
                    available_bytes: available + old_bytes,
                    max_total_bytes: self.budget.max_total_bytes,
                });
                return Err(SharedStorageError::BudgetExceeded {
                    requested_bytes,
                    available_bytes: available + old_bytes,
                    max_total_bytes: self.budget.max_total_bytes,
                });
            }
            let slot = &mut self.slots[idx];
            let slot_id = slot.slot_id;
            let prev_epoch = slot.reuse_epoch;
            let new_epoch = prev_epoch + 1;
            slot.reuse_epoch = new_epoch;
            slot.byte_capacity = requested_bytes;
            slot.state = SlotLifecycleState::Live;

            self.accounting.free_reusable_slots -= 1;
            self.accounting.free_reusable_bytes -= old_bytes;
            self.accounting.live_slots += 1;
            self.accounting.live_bytes += requested_bytes;
            self.accounting.total_physical_reuses += 1;
            let committed_now = self.accounting.total_committed_bytes();
            if committed_now > self.accounting.peak_allocated_bytes {
                self.accounting.peak_allocated_bytes = committed_now;
            }

            let seq = self.next_seq();
            self.record(PoolTraceEvent::PhysicalReuse {
                seq,
                slot_id,
                prev_epoch,
                new_epoch,
                bytes: requested_bytes,
            });
            return Ok((slot_id, new_epoch));
        }

        // Otherwise allocate a brand-new physical slot if budget and slot limit allow.
        if self.slots.len() >= self.budget.max_slots {
            self.accounting.budget_refusals += 1;
            let available = self
                .budget
                .max_total_bytes
                .saturating_sub(self.accounting.total_committed_bytes());
            let seq = self.next_seq();
            self.record(PoolTraceEvent::BudgetRefused {
                seq,
                requested_bytes,
                available_bytes: available,
                max_total_bytes: self.budget.max_total_bytes,
            });
            return Err(SharedStorageError::SlotLimitExceeded {
                max_slots: self.budget.max_slots,
            });
        }
        let committed = self.accounting.total_committed_bytes();
        let available = self.budget.max_total_bytes.saturating_sub(committed);
        if requested_bytes > available {
            self.accounting.budget_refusals += 1;
            let seq = self.next_seq();
            self.record(PoolTraceEvent::BudgetRefused {
                seq,
                requested_bytes,
                available_bytes: available,
                max_total_bytes: self.budget.max_total_bytes,
            });
            return Err(SharedStorageError::BudgetExceeded {
                requested_bytes,
                available_bytes: available,
                max_total_bytes: self.budget.max_total_bytes,
            });
        }

        let slot_id = PhysicalSlotId(self.slots.len());
        let reuse_epoch = 1;
        self.slots.push(PhysicalSlot {
            slot_id,
            state: SlotLifecycleState::Live,
            reuse_epoch,
            byte_capacity: requested_bytes,
            active_readers: 0,
            pending_fences: BTreeSet::new(),
            key: None,
            payload: None,
        });
        self.accounting.live_slots += 1;
        self.accounting.live_bytes += requested_bytes;
        self.accounting.total_physical_allocations += 1;
        let committed_now = self.accounting.total_committed_bytes();
        if committed_now > self.accounting.peak_allocated_bytes {
            self.accounting.peak_allocated_bytes = committed_now;
        }
        let seq = self.next_seq();
        self.record(PoolTraceEvent::AllocatePhysical {
            seq,
            slot_id,
            reuse_epoch,
            bytes: requested_bytes,
        });
        Ok((slot_id, reuse_epoch))
    }

    fn acquire_lease_for_slot(&mut self, slot_id: PhysicalSlotId) -> SharedStatePayload {
        let slot = &mut self.slots[slot_id.0];
        slot.active_readers += 1;
        let active_readers = slot.active_readers;
        let payload = slot
            .payload
            .clone()
            .expect("live slot must hold immutable payload");
        let seq = self.next_seq();
        self.record(PoolTraceEvent::LeaseAcquired {
            seq,
            slot_id,
            active_readers,
        });
        payload
    }

    fn logically_retire_slot(&mut self, key: &SharedPrefixKey, slot_id: PhysicalSlotId) -> bool {
        let key_digest = key.key_digest();
        let (active_readers, pending_fences, bytes) = {
            let slot = &mut self.slots[slot_id.0];
            slot.state = SlotLifecycleState::RetiredPendingFence;
            (
                slot.active_readers,
                slot.pending_fences.len(),
                slot.byte_capacity,
            )
        };
        self.accounting.live_slots -= 1;
        self.accounting.live_bytes -= bytes;
        self.accounting.retired_pending_slots += 1;
        self.accounting.retired_pending_bytes += bytes;
        self.accounting.total_logical_releases += 1;

        let seq = self.next_seq();
        self.record(PoolTraceEvent::LogicalRelease {
            seq,
            key_digest,
            slot_id,
            active_readers,
            pending_fences,
        });
        self.maybe_reclaim_slot(slot_id.0)
    }
}

/// RAII reader lease for an immutable shared state or attention page.
///
/// While at least one [`SharedStateLease`] is alive, the backing physical slot
/// cannot be physically reused even after logical retirement or pool reset.
pub struct SharedStateLease {
    pool: Arc<Mutex<PoolInner>>,
    slot_id: PhysicalSlotId,
    payload: SharedStatePayload,
}

impl fmt::Debug for SharedStateLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedStateLease")
            .field("slot_id", &self.slot_id)
            .field("reuse_epoch", &self.payload.reuse_epoch())
            .field("byte_size", &self.payload.byte_size())
            .finish()
    }
}

impl SharedStateLease {
    /// Physical slot backing this immutable state/page.
    #[must_use]
    pub const fn slot_id(&self) -> PhysicalSlotId {
        self.slot_id
    }

    /// Physical reuse epoch of this slot allocation.
    #[must_use]
    pub fn reuse_epoch(&self) -> u64 {
        self.payload.reuse_epoch()
    }

    /// Accounted byte footprint of this immutable state/page.
    #[must_use]
    pub fn byte_size(&self) -> usize {
        self.payload.byte_size()
    }

    /// Typed prefix key under which this artifact was published.
    #[must_use]
    pub fn key(&self) -> &SharedPrefixKey {
        self.payload.key()
    }

    /// Immutable payload reference.
    #[must_use]
    pub const fn payload(&self) -> &SharedStatePayload {
        &self.payload
    }

    /// Borrow as an immutable G4 encoder state if this lease holds one.
    #[must_use]
    pub fn as_encoder_state(&self) -> Option<&ImmutableEncoderState> {
        self.payload.as_encoder()
    }

    /// Borrow as an immutable G5 attention KV page if this lease holds one.
    #[must_use]
    pub fn as_attention_page(&self) -> Option<&ImmutableAttentionPage> {
        self.payload.as_attention_page()
    }
}

impl Drop for SharedStateLease {
    fn drop(&mut self) {
        if let Ok(mut inner) = self.pool.lock()
            && let Some(slot) = inner.slots.get_mut(self.slot_id.0)
            && slot.active_readers > 0
        {
            slot.active_readers -= 1;
            let active_readers = slot.active_readers;
            let seq = inner.next_seq();
            inner.record(PoolTraceEvent::LeaseReleased {
                seq,
                slot_id: self.slot_id,
                active_readers,
            });
            inner.maybe_reclaim_slot(self.slot_id.0);
        }
    }
}

/// Fenced, budget-accounted pool for immutable G4 encoder states and G5 KV
/// attention pages.
#[derive(Clone)]
pub struct SharedInferencePool {
    inner: Arc<Mutex<PoolInner>>,
}

impl fmt::Debug for SharedInferencePool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedInferencePool")
            .field("accounting", &self.accounting())
            .finish()
    }
}

impl SharedInferencePool {
    /// Create a new pool bounded by `budget`.
    #[must_use]
    pub fn new(budget: PoolBudget) -> Self {
        let accounting = PoolAccounting {
            max_total_bytes: budget.max_total_bytes,
            max_slots: budget.max_slots,
            ..PoolAccounting::default()
        };
        Self {
            inner: Arc::new(Mutex::new(PoolInner {
                budget,
                slots: Vec::new(),
                live_index: BTreeMap::new(),
                fence_to_slot: BTreeMap::new(),
                next_fence_id: 1,
                next_seq: 1,
                accounting,
                trace: Vec::new(),
            })),
        }
    }

    /// Look up an immutable state/page by exact typed [`SharedPrefixKey`].
    ///
    /// On miss, records the exact miss reason (distinguishing authority,
    /// generation, route, model, and input digest mismatches).
    pub fn lookup(&self, key: &SharedPrefixKey) -> Result<SharedStateLease, LookupMissReason> {
        let mut inner = self
            .inner
            .lock()
            .expect("shared inference pool lock poisoned");
        let key_digest = key.key_digest();
        if let Some(&slot_id) = inner.live_index.get(key) {
            inner.accounting.lookup_hits += 1;
            let seq = inner.next_seq();
            inner.record(PoolTraceEvent::LookupHit {
                seq,
                key_digest,
                slot_id,
            });
            let payload = inner.acquire_lease_for_slot(slot_id);
            return Ok(SharedStateLease {
                pool: Arc::clone(&self.inner),
                slot_id,
                payload,
            });
        }
        let reason = inner.diagnose_miss(key);
        inner.accounting.lookup_misses += 1;
        match reason {
            LookupMissReason::AuthorityMismatch => inner.accounting.authority_mismatch_misses += 1,
            LookupMissReason::GenerationMismatch => {
                inner.accounting.generation_mismatch_misses += 1
            }
            LookupMissReason::RouteMismatch => inner.accounting.route_mismatch_misses += 1,
            LookupMissReason::ModelMismatch
            | LookupMissReason::InputDigestMismatch
            | LookupMissReason::NotFound => {}
        }
        let seq = inner.next_seq();
        inner.record(PoolTraceEvent::LookupMiss {
            seq,
            key_digest,
            reason,
        });
        Err(reason)
    }

    /// Publish an immutable G4 encoder state under `key` (idempotent if already live).
    pub fn publish_encoder_state(
        &self,
        key: SharedPrefixKey,
        hidden_states: DenseTensor,
        cancel: Option<&CancellationToken>,
    ) -> Result<SharedStateLease, SharedStorageError> {
        if key.interface_version != SHARED_INFERENCE_INTERFACE_VERSION {
            return Err(SharedStorageError::UnsupportedInterfaceVersion {
                expected: SHARED_INFERENCE_INTERFACE_VERSION,
                actual: key.interface_version,
            });
        }
        if key.kind != SharedStateKind::EncoderState {
            return Err(SharedStorageError::KeyKindMismatch {
                expected: SharedStateKind::EncoderState,
                actual: key.kind,
            });
        }
        if let Some(tok) = cancel
            && tok.is_cancelled()
        {
            let mut inner = self
                .inner
                .lock()
                .expect("shared inference pool lock poisoned");
            inner.accounting.cancelled_operations += 1;
            let seq = inner.next_seq();
            inner.record(PoolTraceEvent::Cancelled {
                seq,
                operation: "publish_encoder_state".to_string(),
            });
            return Err(SharedStorageError::Cancelled);
        }

        let compact = hidden_states.to_contiguous()?;
        if !matches!(compact.meta().dtype(), DType::F32 | DType::F64) {
            return Err(SharedStorageError::InvalidPayload {
                reason: "shared encoder state must be F32 or F64",
            });
        }
        let byte_size = tensor_byte_size(&compact);

        let mut inner = self
            .inner
            .lock()
            .expect("shared inference pool lock poisoned");
        if let Some(&existing_slot) = inner.live_index.get(&key) {
            let payload = inner.acquire_lease_for_slot(existing_slot);
            return Ok(SharedStateLease {
                pool: Arc::clone(&self.inner),
                slot_id: existing_slot,
                payload,
            });
        }

        let (slot_id, reuse_epoch) = inner.allocate_or_reuse_slot(byte_size)?;
        let key_digest = key.key_digest();
        let state = Arc::new(ImmutableEncoderState {
            interface_version: key.interface_version,
            key: key.clone(),
            slot_id,
            reuse_epoch,
            byte_size,
            hidden_states: compact,
        });
        let payload = SharedStatePayload::Encoder(state);
        {
            let slot = &mut inner.slots[slot_id.0];
            slot.key = Some(key.clone());
            slot.payload = Some(payload);
        }
        inner.live_index.insert(key, slot_id);
        let seq = inner.next_seq();
        inner.record(PoolTraceEvent::Publish {
            seq,
            key_digest,
            slot_id,
            bytes: byte_size,
        });
        let leased_payload = inner.acquire_lease_for_slot(slot_id);
        Ok(SharedStateLease {
            pool: Arc::clone(&self.inner),
            slot_id,
            payload: leased_payload,
        })
    }

    /// Publish an immutable G5 attention KV page (`keys: [H, P, d_k]`,
    /// `values: [H, P, d_v]`) under `key` (idempotent if already live).
    pub fn publish_attention_page(
        &self,
        key: SharedPrefixKey,
        keys: DenseTensor,
        values: DenseTensor,
        cancel: Option<&CancellationToken>,
    ) -> Result<SharedStateLease, SharedStorageError> {
        if key.interface_version != SHARED_INFERENCE_INTERFACE_VERSION {
            return Err(SharedStorageError::UnsupportedInterfaceVersion {
                expected: SHARED_INFERENCE_INTERFACE_VERSION,
                actual: key.interface_version,
            });
        }
        if key.kind != SharedStateKind::AttentionKvPage {
            return Err(SharedStorageError::KeyKindMismatch {
                expected: SharedStateKind::AttentionKvPage,
                actual: key.kind,
            });
        }
        if let Some(tok) = cancel
            && tok.is_cancelled()
        {
            let mut inner = self
                .inner
                .lock()
                .expect("shared inference pool lock poisoned");
            inner.accounting.cancelled_operations += 1;
            let seq = inner.next_seq();
            inner.record(PoolTraceEvent::Cancelled {
                seq,
                operation: "publish_attention_page".to_string(),
            });
            return Err(SharedStorageError::Cancelled);
        }

        let k_compact = keys.to_contiguous()?;
        let v_compact = values.to_contiguous()?;
        let (num_heads, page_tokens, d_k, d_v) = validate_kv_pair(&k_compact, &v_compact)?;
        if key.prefix_token_end.saturating_sub(key.prefix_token_start) != page_tokens {
            return Err(SharedStorageError::InvalidPayload {
                reason: "prefix_token_end - prefix_token_start must equal page_tokens",
            });
        }
        let byte_size = tensor_byte_size(&k_compact) + tensor_byte_size(&v_compact);

        let mut inner = self
            .inner
            .lock()
            .expect("shared inference pool lock poisoned");
        if let Some(&existing_slot) = inner.live_index.get(&key) {
            let payload = inner.acquire_lease_for_slot(existing_slot);
            return Ok(SharedStateLease {
                pool: Arc::clone(&self.inner),
                slot_id: existing_slot,
                payload,
            });
        }

        let (slot_id, reuse_epoch) = inner.allocate_or_reuse_slot(byte_size)?;
        let key_digest = key.key_digest();
        let page = Arc::new(ImmutableAttentionPage {
            interface_version: key.interface_version,
            key: key.clone(),
            slot_id,
            reuse_epoch,
            byte_size,
            num_heads,
            page_tokens,
            d_k,
            d_v,
            keys: k_compact,
            values: v_compact,
        });
        let payload = SharedStatePayload::AttentionPage(page);
        {
            let slot = &mut inner.slots[slot_id.0];
            slot.key = Some(key.clone());
            slot.payload = Some(payload);
        }
        inner.live_index.insert(key, slot_id);
        let seq = inner.next_seq();
        inner.record(PoolTraceEvent::Publish {
            seq,
            key_digest,
            slot_id,
            bytes: byte_size,
        });
        let leased_payload = inner.acquire_lease_for_slot(slot_id);
        Ok(SharedStateLease {
            pool: Arc::clone(&self.inner),
            slot_id,
            payload: leased_payload,
        })
    }

    /// Attach a completion fence to a `Live` or `RetiredPendingFence` slot.
    ///
    /// Physical reuse of `slot_id` is strictly forbidden until this fence (and
    /// every other attached fence and active reader lease) completes.
    pub fn attach_fence(
        &self,
        slot_id: PhysicalSlotId,
        tag: impl Into<String>,
    ) -> Result<FenceId, SharedStorageError> {
        let mut inner = self
            .inner
            .lock()
            .expect("shared inference pool lock poisoned");
        let slot = inner
            .slots
            .get_mut(slot_id.0)
            .ok_or(SharedStorageError::UnknownSlot(slot_id))?;
        if slot.state == SlotLifecycleState::FreeReusable {
            return Err(SharedStorageError::SlotNotFenceable {
                slot_id,
                state: slot.state,
            });
        }
        let fence_id = FenceId(inner.next_fence_id);
        inner.next_fence_id += 1;
        let slot = &mut inner.slots[slot_id.0];
        slot.pending_fences.insert(fence_id);
        let pending_fences = slot.pending_fences.len();
        inner.fence_to_slot.insert(fence_id, slot_id);
        let seq = inner.next_seq();
        inner.record(PoolTraceEvent::FenceAttached {
            seq,
            slot_id,
            fence_id,
            tag: tag.into(),
            pending_fences,
        });
        Ok(fence_id)
    }

    /// Resolve a previously attached completion fence.
    ///
    /// If the slot was logically retired and this was the final unresolved
    /// fence with zero active readers, the slot scrubs its payload and becomes
    /// `FreeReusable` immediately (`physically_reclaimed == true`).
    pub fn resolve_fence(&self, fence_id: FenceId) -> Result<FenceResolution, SharedStorageError> {
        let mut inner = self
            .inner
            .lock()
            .expect("shared inference pool lock poisoned");
        let slot_id = inner
            .fence_to_slot
            .remove(&fence_id)
            .ok_or(SharedStorageError::UnknownFence(fence_id))?;
        let (remaining_fences, active_readers) = {
            let slot = &mut inner.slots[slot_id.0];
            slot.pending_fences.remove(&fence_id);
            (slot.pending_fences.len(), slot.active_readers)
        };
        let seq = inner.next_seq();
        inner.record(PoolTraceEvent::FenceResolved {
            seq,
            slot_id,
            fence_id,
            pending_fences: remaining_fences,
        });
        let physically_reclaimed = inner.maybe_reclaim_slot(slot_id.0);
        Ok(FenceResolution {
            slot_id,
            fence_id,
            remaining_fences,
            active_readers,
            physically_reclaimed,
        })
    }

    /// Logically retire a live key.
    ///
    /// Returns the retired [`PhysicalSlotId`]. If readers or completion fences
    /// remain attached, the slot enters `RetiredPendingFence` and cannot be
    /// physically reused until they drain.
    pub fn retire_key(&self, key: &SharedPrefixKey) -> Result<PhysicalSlotId, SharedStorageError> {
        let mut inner = self
            .inner
            .lock()
            .expect("shared inference pool lock poisoned");
        let slot_id = inner
            .live_index
            .remove(key)
            .ok_or_else(|| SharedStorageError::KeyNotFound(key.key_digest()))?;
        inner.logically_retire_slot(key, slot_id);
        Ok(slot_id)
    }

    /// Logically retire all live entries belonging to `generation`.
    #[must_use]
    pub fn retire_generation(&self, generation: GenerationId) -> usize {
        let mut inner = self
            .inner
            .lock()
            .expect("shared inference pool lock poisoned");
        let matching: Vec<(SharedPrefixKey, PhysicalSlotId)> = inner
            .live_index
            .iter()
            .filter(|(k, _)| k.generation == generation)
            .map(|(k, &id)| (k.clone(), id))
            .collect();
        for (k, id) in &matching {
            inner.live_index.remove(k);
            inner.logically_retire_slot(k, *id);
        }
        matching.len()
    }

    /// Cancel/reset the pool by logically releasing all live keys.
    ///
    /// Entries with zero active readers and zero pending fences are immediately
    /// scrubbed and reclaimed (`FreeReusable`); entries still referenced by any
    /// reader lease or unresolved completion fence remain physically pinned in
    /// `RetiredPendingFence` until the final reader drops and final fence
    /// resolves.
    #[must_use]
    pub fn cancel_and_reset(&self, reason: impl Into<String>) -> ResetSummary {
        let mut inner = self
            .inner
            .lock()
            .expect("shared inference pool lock poisoned");
        let live: Vec<(SharedPrefixKey, PhysicalSlotId)> = inner
            .live_index
            .iter()
            .map(|(k, &id)| (k.clone(), id))
            .collect();
        inner.live_index.clear();
        let mut immediately_reclaimed_slots = 0usize;
        let mut still_pinned = 0usize;
        for (k, id) in &live {
            if inner.logically_retire_slot(k, *id) {
                immediately_reclaimed_slots += 1;
            } else {
                still_pinned += 1;
            }
        }
        let summary = ResetSummary {
            logically_released_slots: live.len(),
            immediately_reclaimed_slots,
            still_pinned_by_readers_or_fences: still_pinned,
        };
        let seq = inner.next_seq();
        inner.record(PoolTraceEvent::PoolReset {
            seq,
            reason: reason.into(),
            logically_released_slots: summary.logically_released_slots,
            still_pinned_slots: summary.still_pinned_by_readers_or_fences,
        });
        summary
    }

    /// Snapshot current explicit memory and hit/miss/reuse accounting.
    #[must_use]
    pub fn accounting(&self) -> PoolAccounting {
        self.inner
            .lock()
            .expect("shared inference pool lock poisoned")
            .accounting
    }

    /// Snapshot a specific physical slot's lifecycle and pending fences.
    #[must_use]
    pub fn slot_snapshot(&self, slot_id: PhysicalSlotId) -> Option<SlotSnapshot> {
        let inner = self
            .inner
            .lock()
            .expect("shared inference pool lock poisoned");
        inner.slots.get(slot_id.0).map(|s| SlotSnapshot {
            slot_id: s.slot_id,
            state: s.state,
            reuse_epoch: s.reuse_epoch,
            byte_capacity: s.byte_capacity,
            active_readers: s.active_readers,
            pending_fences: s.pending_fences.iter().copied().collect(),
        })
    }

    /// Return the full ordered lifecycle trace for audit and verification.
    #[must_use]
    pub fn trace(&self) -> Vec<PoolTraceEvent> {
        self.inner
            .lock()
            .expect("shared inference pool lock poisoned")
            .trace
            .clone()
    }
}

fn tensor_byte_size(tensor: &DenseTensor) -> usize {
    tensor.meta().numel() * tensor.meta().dtype().element_size()
}

fn validate_kv_pair(
    keys: &DenseTensor,
    values: &DenseTensor,
) -> Result<(usize, usize, usize, usize), SharedStorageError> {
    let k_meta = keys.meta();
    let v_meta = values.meta();
    if !matches!(k_meta.dtype(), DType::F32 | DType::F64) || k_meta.dtype() != v_meta.dtype() {
        return Err(SharedStorageError::InvalidPayload {
            reason: "attention KV tensors must share F32 or F64 dtype",
        });
    }
    let ks = k_meta.shape();
    let vs = v_meta.shape();
    if ks.len() != 3 || vs.len() != 3 {
        return Err(SharedStorageError::InvalidPayload {
            reason: "attention KV tensors must have rank 3: [num_heads, tokens, dim]",
        });
    }
    if ks[0] != vs[0] || ks[1] != vs[1] || ks[0] == 0 || ks[2] == 0 || vs[2] == 0 {
        return Err(SharedStorageError::InvalidPayload {
            reason: "attention KV tensors must agree on num_heads and token count with non-zero head/feature dims",
        });
    }
    Ok((ks[0], ks[1], ks[2], vs[2]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;

    fn sample_model() -> ModelId {
        ModelId::new("g4-encoder-v1", sha256_bytes(b"weights-v1"))
    }

    fn sample_route() -> NumericRouteSpec {
        NumericRouteSpec::f32_accum_f64(16, 8, 16)
    }

    #[test]
    fn sha256_matches_nist_fips_180_4_vectors() {
        assert_eq!(
            sha256_bytes(b"").to_hex(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_bytes(b"abc").to_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_bytes(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq").to_hex(),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn key_isolation_reports_exact_miss_reason_for_authority_generation_and_route() {
        let pool = SharedInferencePool::new(PoolBudget::new(4096, 8));
        let route = sample_route();
        let auth_a = SharingAuthority::new("tenant-a", "infer", "cap-1");
        let auth_b = SharingAuthority::new("tenant-b", "infer", "cap-1");
        let key = SharedPrefixKey::for_encoder_state(
            sha256_bytes(b"prompt-prefix"),
            sample_model(),
            auth_a.clone(),
            GenerationId(1),
            &route,
            4,
        );
        let tensor =
            DenseTensor::from_contiguous_values_f32(vec![1.0; 16], vec![4, 4], Device::Cpu)
                .unwrap();
        let _lease = pool
            .publish_encoder_state(key.clone(), tensor, None)
            .unwrap();

        // Exact key hits.
        assert!(pool.lookup(&key).is_ok());

        // Mutating sharing authority misses with AuthorityMismatch.
        let mut wrong_auth = key.clone();
        wrong_auth.sharing_authority = auth_b;
        assert_eq!(
            pool.lookup(&wrong_auth).unwrap_err(),
            LookupMissReason::AuthorityMismatch
        );

        // Mutating generation misses with GenerationMismatch.
        let mut wrong_gen = key.clone();
        wrong_gen.generation = GenerationId(2);
        assert_eq!(
            pool.lookup(&wrong_gen).unwrap_err(),
            LookupMissReason::GenerationMismatch
        );

        // Mutating numeric route tile size misses with RouteMismatch.
        let other_route = NumericRouteSpec::f32_accum_f64(32, 8, 16);
        let mut wrong_route = key.clone();
        wrong_route.numeric_route_digest = other_route.route_digest();
        assert_eq!(
            pool.lookup(&wrong_route).unwrap_err(),
            LookupMissReason::RouteMismatch
        );

        // Mutating input digest misses with InputDigestMismatch.
        let mut wrong_input = key.clone();
        wrong_input.exact_input_digest = sha256_bytes(b"different-prefix");
        assert_eq!(
            pool.lookup(&wrong_input).unwrap_err(),
            LookupMissReason::InputDigestMismatch
        );

        let acct = pool.accounting();
        assert_eq!(acct.lookup_hits, 1);
        assert_eq!(acct.lookup_misses, 4);
        assert_eq!(acct.authority_mismatch_misses, 1);
        assert_eq!(acct.generation_mismatch_misses, 1);
        assert_eq!(acct.route_mismatch_misses, 1);
    }

    #[test]
    fn retired_page_cannot_be_physically_reused_until_readers_and_last_fence_resolve() {
        // Exact budget for ONE page of 64 bytes (2 * [1, 2, 4] f32 = 2 * 8 * 4 = 64 bytes).
        let pool = SharedInferencePool::new(PoolBudget::new(64, 1));
        let route = sample_route();
        let auth = SharingAuthority::new("tenant-a", "decode", "cap-kv");
        let key1 = SharedPrefixKey::for_attention_page(
            sha256_bytes(b"page-0"),
            sample_model(),
            auth.clone(),
            GenerationId(1),
            &route,
            0,
            0,
            2,
        );
        let k1 = DenseTensor::from_contiguous_values_f32(vec![1.0; 8], vec![1, 2, 4], Device::Cpu)
            .unwrap();
        let v1 = DenseTensor::from_contiguous_values_f32(vec![2.0; 8], vec![1, 2, 4], Device::Cpu)
            .unwrap();

        let lease1 = pool
            .publish_attention_page(key1.clone(), k1, v1, None)
            .unwrap();
        let slot_id = lease1.slot_id();
        assert_eq!(lease1.byte_size(), 64);
        assert_eq!(lease1.reuse_epoch(), 1);

        // Attach two delayed completion fences while reader lease is held.
        let fence_a = pool.attach_fence(slot_id, "async-stage-1").unwrap();
        let fence_b = pool.attach_fence(slot_id, "async-stage-2").unwrap();

        // Logically retire/reset the pool. Slot is logically released, NOT physically reusable!
        let reset = pool.cancel_and_reset("generation-rollover");
        assert_eq!(reset.logically_released_slots, 1);
        assert_eq!(reset.immediately_reclaimed_slots, 0);
        assert_eq!(reset.still_pinned_by_readers_or_fences, 1);
        assert_eq!(pool.lookup(&key1).unwrap_err(), LookupMissReason::NotFound);
        assert_eq!(pool.accounting().live_bytes, 0);
        assert_eq!(pool.accounting().retired_pending_bytes, 64);
        assert_eq!(pool.accounting().free_reusable_bytes, 0);

        let key2 = SharedPrefixKey::for_attention_page(
            sha256_bytes(b"page-1"),
            sample_model(),
            auth,
            GenerationId(2),
            &route,
            0,
            0,
            2,
        );
        let mk_kv = || {
            (
                DenseTensor::from_contiguous_values_f32(vec![3.0; 8], vec![1, 2, 4], Device::Cpu)
                    .unwrap(),
                DenseTensor::from_contiguous_values_f32(vec![4.0; 8], vec![1, 2, 4], Device::Cpu)
                    .unwrap(),
            )
        };

        // Attempt 1: reader + 2 fences still active -> MUST refuse reuse!
        let (k2, v2) = mk_kv();
        assert!(matches!(
            pool.publish_attention_page(key2.clone(), k2, v2, None),
            Err(SharedStorageError::SlotLimitExceeded { .. }
                | SharedStorageError::BudgetExceeded { .. })
        ));

        // Drop reader lease -> 2 fences still unresolved -> STILL refuses reuse!
        drop(lease1);
        assert_eq!(
            pool.slot_snapshot(slot_id).unwrap().state,
            SlotLifecycleState::RetiredPendingFence
        );
        let (k2, v2) = mk_kv();
        assert!(
            pool.publish_attention_page(key2.clone(), k2, v2, None)
                .is_err()
        );

        // Resolve fence A -> fence B still unresolved -> STILL refuses reuse!
        let res_a = pool.resolve_fence(fence_a).unwrap();
        assert!(!res_a.physically_reclaimed);
        assert_eq!(res_a.remaining_fences, 1);
        let (k2, v2) = mk_kv();
        assert!(
            pool.publish_attention_page(key2.clone(), k2, v2, None)
                .is_err()
        );

        // Resolve final fence B -> slot physically reclaims!
        let res_b = pool.resolve_fence(fence_b).unwrap();
        assert!(res_b.physically_reclaimed);
        assert_eq!(res_b.remaining_fences, 0);
        assert_eq!(pool.accounting().retired_pending_bytes, 0);
        assert_eq!(pool.accounting().free_reusable_bytes, 64);

        // Next publish succeeds by physically reusing the EXACT slot with incremented epoch.
        let (k2, v2) = mk_kv();
        let lease2 = pool.publish_attention_page(key2, k2, v2, None).unwrap();
        assert_eq!(lease2.slot_id(), slot_id);
        assert_eq!(lease2.reuse_epoch(), 2);
        let acct = pool.accounting();
        assert_eq!(acct.total_physical_allocations, 1);
        assert_eq!(acct.total_physical_reuses, 1);
        assert_eq!(acct.peak_allocated_bytes, 64);
        assert_eq!(acct.budget_refusals, 3);
    }

    #[test]
    fn private_continuation_enforces_authority_and_session_isolation() {
        let auth_a = SharingAuthority::new("tenant-a", "decode", "cap-1");
        let auth_b = SharingAuthority::new("tenant-b", "decode", "cap-1");
        let k = DenseTensor::from_contiguous_values_f32(vec![1.0; 4], vec![1, 1, 4], Device::Cpu)
            .unwrap();
        let v = DenseTensor::from_contiguous_values_f32(vec![2.0; 4], vec![1, 1, 4], Device::Cpu)
            .unwrap();
        let priv_state = PrivateContinuationState::new(auth_a.clone(), 101, 4, k, v).unwrap();

        assert!(priv_state.authorize(&auth_a, 101).is_ok());
        assert!(matches!(
            priv_state.authorize(&auth_b, 101),
            Err(SharedStorageError::AuthorityMismatch { .. })
        ));
        assert!(matches!(
            priv_state.authorize(&auth_a, 202),
            Err(SharedStorageError::SessionMismatch { .. })
        ));
    }
}
