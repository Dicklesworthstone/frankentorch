//! Caller-owned-parallelism CPU kernel profile with explicit scratch buffers,
//! caller-partitioned work ranges, architecture dependency inventory, verifiable
//! SIMD route dispatch telemetry, and consumer-invocable CPU self-tests
//! (FrankenOS AGT.13 / `Dicklesworthstone/frankentorch#12`).
//!
//! # Key Guarantees
//! - **Zero `unsafe` code (`#![forbid(unsafe_code)]`)**: Portable SIMD uses
//!   safe `wide::{f32x4, f32x8, i32x4, i32x8}` lanes with explicit scalar tails.
//! - **Zero hidden global thread pools**: Under `--no-default-features`
//!   (`global-pool` disabled), `rayon` and `matrixmultiply` are not linked into
//!   `frankentorch-kernel-cpu` at all. Even when `global-pool` is enabled,
//!   every function in this module executes strictly on the caller's thread
//!   over the caller-supplied [`WorkRange`] and never touches Rayon.
//! - **Explicit bounded scratch**: Callers supply a reusable [`CallerScratch`]
//!   with a hard byte ceiling; exceeding the ceiling returns
//!   [`CpuKernelError::ScratchBudgetExceeded`] instead of silently allocating.
//! - **Verifiable SIMD dispatch**: Every kernel returns a [`DispatchReceipt`]
//!   recording the preferred route, the route that actually executed, the
//!   explicit [`FallbackReason`], scratch usage, and whether CPU self-test
//!   verification succeeded.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt;

use ft_core::shared_inference::CancellationToken;
use ft_core::{BFloat16, Float16};
use wide::{f32x4, f32x8, i32x4, i32x8};

/// Compile-time and runtime inventory of the CPU kernel profile and its
/// architecture-specific dependencies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuProfileInventory {
    pub target_arch: &'static str,
    pub target_os: &'static str,
    pub global_pool_compiled: bool,
    pub rayon_linked: bool,
    pub matrixmultiply_linked: bool,
    pub wide_simd_enabled: bool,
    pub libm_enabled: bool,
    pub unsafe_code_forbidden_in_profile: bool,
    pub arch_specific_dependencies: &'static [&'static str],
}

/// Inspect the compiled CPU kernel profile and actual architecture-specific
/// dependencies linked into this build.
#[must_use]
pub const fn cpu_profile_inventory() -> CpuProfileInventory {
    #[cfg(all(target_arch = "x86_64", feature = "global-pool"))]
    const ARCH_DEPS: &[&str] = &[
        "wide (portable SIMD: SSE2/AVX2)",
        "std::arch::x86_64 runtime feature detection",
        "dynamic_int8_x86 (AVX-512F/BW/VNNI, global-pool feature only)",
        "rayon (global-pool feature only)",
        "matrixmultiply (global-pool feature only)",
    ];
    #[cfg(all(target_arch = "x86_64", not(feature = "global-pool")))]
    const ARCH_DEPS: &[&str] = &[
        "wide (portable SIMD: SSE2/AVX2, zero unsafe)",
        "std::arch::x86_64 runtime feature detection",
    ];
    #[cfg(all(target_arch = "aarch64", feature = "global-pool"))]
    const ARCH_DEPS: &[&str] = &[
        "wide (portable SIMD: NEON)",
        "std::arch::aarch64 runtime feature detection",
        "rayon (global-pool feature only)",
        "matrixmultiply (global-pool feature only)",
    ];
    #[cfg(all(target_arch = "aarch64", not(feature = "global-pool")))]
    const ARCH_DEPS: &[&str] = &[
        "wide (portable SIMD: NEON, zero unsafe)",
        "std::arch::aarch64 runtime feature detection",
    ];
    #[cfg(all(
        not(target_arch = "x86_64"),
        not(target_arch = "aarch64"),
        feature = "global-pool"
    ))]
    const ARCH_DEPS: &[&str] = &[
        "wide (portable scalar/SIMD fallback)",
        "rayon (global-pool feature only)",
        "matrixmultiply (global-pool feature only)",
    ];
    #[cfg(all(
        not(target_arch = "x86_64"),
        not(target_arch = "aarch64"),
        not(feature = "global-pool")
    ))]
    const ARCH_DEPS: &[&str] = &["wide (portable scalar/SIMD fallback, zero unsafe)"];

    CpuProfileInventory {
        target_arch: std::env::consts::ARCH,
        target_os: std::env::consts::OS,
        global_pool_compiled: cfg!(feature = "global-pool"),
        rayon_linked: cfg!(feature = "global-pool"),
        matrixmultiply_linked: cfg!(feature = "global-pool"),
        wide_simd_enabled: true,
        libm_enabled: true,
        unsafe_code_forbidden_in_profile: true,
        arch_specific_dependencies: ARCH_DEPS,
    }
}

/// Read the current process's OS thread count from `/proc/self/status` on Linux.
///
/// Returns `None` on platforms without `/proc/self/status`.
#[must_use]
pub fn current_process_thread_count() -> Option<usize> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("Threads:") {
            return rest.trim().parse::<usize>().ok();
        }
    }
    None
}

/// Snapshot of process resident and peak resident memory in KiB from `/proc/self/status`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProcessMemorySnapshot {
    pub vm_rss_kib: usize,
    pub vm_hwm_kib: usize,
}

/// Read the current process's `VmRSS` and peak `VmHWM` (in KiB) from
/// `/proc/self/status` on Linux. Returns `None` on platforms without `/proc/self/status`.
#[must_use]
pub fn current_process_memory_kib() -> Option<ProcessMemorySnapshot> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let mut vm_rss_kib = None;
    let mut vm_hwm_kib = None;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            vm_rss_kib = rest.split_whitespace().next()?.parse::<usize>().ok();
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            vm_hwm_kib = rest.split_whitespace().next()?.parse::<usize>().ok();
        }
    }
    Some(ProcessMemorySnapshot {
        vm_rss_kib: vm_rss_kib?,
        vm_hwm_kib: vm_hwm_kib?,
    })
}

/// CPU ISA features checked by runtime dispatch and configurable in test fixtures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CpuFeature {
    Sse2,
    Avx2,
    Fma,
    Avx512F,
    Avx512Vnni,
    Neon,
    NeonDotProd,
}

/// Runtime-detected (and policy-maskable) host CPU feature set.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CpuFeatureSet {
    sse2: bool,
    avx2: bool,
    fma: bool,
    avx512f: bool,
    avx512vnni: bool,
    neon: bool,
    neon_dotprod: bool,
}

impl CpuFeatureSet {
    /// Detect available CPU features on the running host.
    #[must_use]
    pub fn detect_host() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                sse2: std::arch::is_x86_feature_detected!("sse2"),
                avx2: std::arch::is_x86_feature_detected!("avx2"),
                fma: std::arch::is_x86_feature_detected!("fma"),
                avx512f: std::arch::is_x86_feature_detected!("avx512f"),
                avx512vnni: std::arch::is_x86_feature_detected!("avx512vnni"),
                neon: false,
                neon_dotprod: false,
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            Self {
                sse2: false,
                avx2: false,
                fma: false,
                avx512f: false,
                avx512vnni: false,
                neon: std::arch::is_aarch64_feature_detected!("neon"),
                neon_dotprod: std::arch::is_aarch64_feature_detected!("dotprod"),
            }
        }
        #[cfg(all(not(target_arch = "x86_64"), not(target_arch = "aarch64")))]
        {
            Self::default()
        }
    }

    /// Empty feature set (forces scalar unless features are enabled).
    #[must_use]
    pub const fn none() -> Self {
        Self {
            sse2: false,
            avx2: false,
            fma: false,
            avx512f: false,
            avx512vnni: false,
            neon: false,
            neon_dotprod: false,
        }
    }

    /// Return whether `feature` is enabled in this feature set.
    #[must_use]
    pub const fn has(&self, feature: CpuFeature) -> bool {
        match feature {
            CpuFeature::Sse2 => self.sse2,
            CpuFeature::Avx2 => self.avx2,
            CpuFeature::Fma => self.fma,
            CpuFeature::Avx512F => self.avx512f,
            CpuFeature::Avx512Vnni => self.avx512vnni,
            CpuFeature::Neon => self.neon,
            CpuFeature::NeonDotProd => self.neon_dotprod,
        }
    }

    /// Disable a specific CPU feature (e.g., to test policy-controlled fallback).
    pub fn disable(&mut self, feature: CpuFeature) {
        match feature {
            CpuFeature::Sse2 => self.sse2 = false,
            CpuFeature::Avx2 => self.avx2 = false,
            CpuFeature::Fma => self.fma = false,
            CpuFeature::Avx512F => self.avx512f = false,
            CpuFeature::Avx512Vnni => self.avx512vnni = false,
            CpuFeature::Neon => self.neon = false,
            CpuFeature::NeonDotProd => self.neon_dotprod = false,
        }
    }

    /// Builder-style helper to disable a feature.
    #[must_use]
    pub fn with_disabled(mut self, feature: CpuFeature) -> Self {
        self.disable(feature);
        self
    }

    /// Builder-style helper to enable a feature (for portable cross-arch testing).
    #[must_use]
    pub fn with_enabled(mut self, feature: CpuFeature) -> Self {
        match feature {
            CpuFeature::Sse2 => self.sse2 = true,
            CpuFeature::Avx2 => self.avx2 = true,
            CpuFeature::Fma => self.fma = true,
            CpuFeature::Avx512F => self.avx512f = true,
            CpuFeature::Avx512Vnni => self.avx512vnni = true,
            CpuFeature::Neon => self.neon = true,
            CpuFeature::NeonDotProd => self.neon_dotprod = true,
        }
        self
    }

    /// Which primary CPU feature gates 256-bit portable SIMD on this architecture.
    #[must_use]
    pub const fn wide_256_gate_feature() -> CpuFeature {
        #[cfg(target_arch = "aarch64")]
        {
            CpuFeature::Neon
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            CpuFeature::Avx2
        }
    }

    /// Which primary CPU feature gates 128-bit portable SIMD on this architecture.
    #[must_use]
    pub const fn wide_128_gate_feature() -> CpuFeature {
        #[cfg(target_arch = "aarch64")]
        {
            CpuFeature::Neon
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            CpuFeature::Sse2
        }
    }
}

/// Concrete SIMD execution route reported in [`DispatchReceipt`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SimdRoute {
    /// Pure scalar loop (always available).
    Scalar,
    /// 4-lane (`128`-bit) portable `wide::f32x4` SIMD path with scalar odd tail.
    PortableSimdF32x4,
    /// 8-lane (`256`-bit) portable `wide::f32x8` SIMD path with scalar odd tail.
    PortableSimdF32x8,
    /// 4-lane (`128`-bit) portable `wide::i32x4` exact integer SIMD path with scalar odd tail.
    PortableSimdI32x4,
    /// 8-lane (`256`-bit) portable `wide::i32x8` exact integer SIMD path with scalar odd tail.
    PortableSimdI32x8,
}

impl SimdRoute {
    /// Minimum inner dimension `k` to execute at least one SIMD vector step.
    #[must_use]
    pub const fn min_lanes(self) -> usize {
        match self {
            Self::Scalar => 1,
            Self::PortableSimdF32x4 | Self::PortableSimdI32x4 => 4,
            Self::PortableSimdF32x8 | Self::PortableSimdI32x8 => 8,
        }
    }

    /// Required host CPU feature to dispatch this route, or `None` for scalar.
    #[must_use]
    pub const fn required_feature(self) -> Option<CpuFeature> {
        match self {
            Self::Scalar => None,
            Self::PortableSimdF32x4 | Self::PortableSimdI32x4 => {
                Some(CpuFeatureSet::wide_128_gate_feature())
            }
            Self::PortableSimdF32x8 | Self::PortableSimdI32x8 => {
                Some(CpuFeatureSet::wide_256_gate_feature())
            }
        }
    }
}

/// Leaf operation family reported in [`DispatchReceipt`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelOp {
    MatVec,
    MatMul,
}

/// Numeric family executed by a leaf kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelDType {
    Int8,
    Int4,
    F16,
    Bf16,
    F32,
}

/// Consumer policy when the preferred SIMD route cannot execute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackPolicy {
    /// Fall back cleanly to a verified lower tier or `SimdRoute::Scalar`,
    /// recording the exact [`FallbackReason`] in the returned [`DispatchReceipt`].
    FallbackToScalar,
    /// Fail closed with [`CpuKernelError::RouteRefused`] whenever the preferred
    /// SIMD route is disabled, unverified, or excluded by self-test.
    RefuseOnFallback,
}

/// Structured, observable explanation for why a kernel did not execute its
/// preferred SIMD route.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FallbackReason {
    /// Preferred route executed with no fallback.
    None,
    /// Caller explicitly forced scalar execution.
    PolicyForcedScalar,
    /// Required CPU feature was absent on host or disabled by policy.
    FeatureDisabled(CpuFeature),
    /// Consumer self-test failed on this route and permanently excluded it.
    SelfTestFailed { route: SimdRoute, detail: String },
    /// Context requires self-test verification prior to SIMD execution.
    SelfTestNotRun,
    /// Inner dimension `k` was shorter than the SIMD lane width.
    LayoutTooSmallForSimd { k: usize, min_lanes: usize },
}

/// Deterministic fault-injection hook for verifying self-test exclusion logic
/// in test fixtures without global mutable state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SelfTestFaultInjection {
    #[default]
    None,
    /// XOR a single element of `route`'s self-test output with `bit_xor`,
    /// forcing a reproducible self-test mismatch on that exact route.
    CorruptRouteOutput { route: SimdRoute, bit_xor: u32 },
}

/// Outcome of self-testing one candidate [`SimdRoute`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RouteSelfTestStatus {
    Passed,
    SkippedFeatureUnavailable(CpuFeature),
    Failed { detail: String },
}

/// Full report returned by [`CpuDispatchContext::run_self_test`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuSelfTestReport {
    pub inventory: CpuProfileInventory,
    pub features: CpuFeatureSet,
    pub route_results: Vec<(SimdRoute, RouteSelfTestStatus)>,
    pub excluded_routes: Vec<SimdRoute>,
    pub all_enabled_routes_passed: bool,
}

/// Caller-owned row work partition `[row_start, row_end)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkRange {
    pub row_start: usize,
    pub row_end: usize,
}

impl WorkRange {
    /// Full range covering `[0, rows)`.
    #[must_use]
    pub const fn all(rows: usize) -> Self {
        Self {
            row_start: 0,
            row_end: rows,
        }
    }

    /// Explicit half-open row slice `[row_start, row_end)`.
    #[must_use]
    pub const fn new(row_start: usize, row_end: usize) -> Self {
        Self { row_start, row_end }
    }

    /// Number of rows covered by this range.
    #[must_use]
    pub const fn len(self) -> usize {
        self.row_end.saturating_sub(self.row_start)
    }

    /// Returns `true` if the range covers zero rows.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.row_start >= self.row_end
    }

    /// Partition `total_rows` evenly across `worker_grant` caller-owned workers.
    #[must_use]
    pub fn partition(total_rows: usize, worker_grant: usize) -> Vec<Self> {
        let workers = worker_grant.max(1);
        let base = total_rows / workers;
        let rem = total_rows % workers;
        let mut ranges = Vec::with_capacity(workers);
        let mut start = 0usize;
        for idx in 0..workers {
            let count = base + usize::from(idx < rem);
            let end = start + count;
            ranges.push(Self {
                row_start: start,
                row_end: end,
            });
            start = end;
        }
        ranges
    }
}

/// Caller-owned, bounded reusable scratch buffer with peak byte tracking.
///
/// Once allocated up to `max_bytes`, leaf kernels reuse this buffer without
/// hidden heap allocations and refuse operations that would exceed `max_bytes`.
#[derive(Debug, Clone)]
pub struct CallerScratch {
    max_bytes: usize,
    words: Vec<u32>,
    current_bytes: usize,
    peak_bytes: usize,
}

impl CallerScratch {
    /// Allocate a bounded caller scratch buffer capped at `max_bytes`.
    #[must_use]
    pub fn new(max_bytes: usize) -> Self {
        let word_cap = max_bytes / std::mem::size_of::<u32>();
        Self {
            max_bytes,
            words: Vec::with_capacity(word_cap),
            current_bytes: 0,
            peak_bytes: 0,
        }
    }

    /// Configured hard byte ceiling.
    #[must_use]
    pub const fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Bytes reserved by the most recent kernel call.
    #[must_use]
    pub const fn current_bytes(&self) -> usize {
        self.current_bytes
    }

    /// Peak bytes reserved across the lifetime of this scratch buffer.
    #[must_use]
    pub const fn peak_bytes(&self) -> usize {
        self.peak_bytes
    }

    /// Reset current byte mark (retaining peak watermark and backing capacity).
    pub fn reset(&mut self) {
        self.current_bytes = 0;
    }

    fn reserve_words(&mut self, word_count: usize) -> Result<usize, CpuKernelError> {
        let required_bytes = word_count.checked_mul(std::mem::size_of::<u32>()).ok_or(
            CpuKernelError::ScratchBudgetExceeded {
                required_bytes: usize::MAX,
                capacity_bytes: self.max_bytes,
            },
        )?;
        if required_bytes > self.max_bytes {
            return Err(CpuKernelError::ScratchBudgetExceeded {
                required_bytes,
                capacity_bytes: self.max_bytes,
            });
        }
        if self.words.len() < word_count {
            self.words.resize(word_count, 0);
        }
        self.current_bytes = required_bytes;
        if required_bytes > self.peak_bytes {
            self.peak_bytes = required_bytes;
        }
        Ok(required_bytes)
    }

    fn reserve_f32_pair(
        &mut self,
        len_a: usize,
        len_b: usize,
    ) -> Result<(&mut [u32], usize), CpuKernelError> {
        let total = len_a
            .checked_add(len_b)
            .ok_or(CpuKernelError::ScratchBudgetExceeded {
                required_bytes: usize::MAX,
                capacity_bytes: self.max_bytes,
            })?;
        let bytes = self.reserve_words(total)?;
        Ok((&mut self.words[..total], bytes))
    }

    fn reserve_i32_pair(
        &mut self,
        len_a: usize,
        len_b: usize,
    ) -> Result<(&mut [u32], usize), CpuKernelError> {
        self.reserve_f32_pair(len_a, len_b)
    }
}

/// Dispatch receipt returned by every leaf kernel call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DispatchReceipt {
    pub op: KernelOp,
    pub dtype: KernelDType,
    pub preferred_route: SimdRoute,
    pub executed_route: SimdRoute,
    pub fallback_reason: FallbackReason,
    pub work_range: WorkRange,
    pub rows_completed: usize,
    pub scratch_bytes_used: usize,
    pub scratch_peak_bytes: usize,
    pub self_test_verified: bool,
}

/// Structured error returned by caller-profile CPU kernels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CpuKernelError {
    InvalidLayout {
        reason: &'static str,
    },
    InvalidWorkRange {
        row_start: usize,
        row_end: usize,
        total_rows: usize,
    },
    ShapeMismatch {
        reason: &'static str,
    },
    InvalidInt4Value {
        index: usize,
        value: i8,
    },
    ScratchBudgetExceeded {
        required_bytes: usize,
        capacity_bytes: usize,
    },
    RouteRefused {
        requested: SimdRoute,
        reason: FallbackReason,
    },
    Cancelled {
        rows_completed: usize,
    },
}

impl fmt::Display for CpuKernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLayout { reason } => write!(f, "invalid matrix/vector layout: {reason}"),
            Self::InvalidWorkRange {
                row_start,
                row_end,
                total_rows,
            } => write!(
                f,
                "invalid work range [{row_start}, {row_end}) for total_rows={total_rows}"
            ),
            Self::ShapeMismatch { reason } => write!(f, "shape mismatch: {reason}"),
            Self::InvalidInt4Value { index, value } => {
                write!(
                    f,
                    "int4 value out of signed [-8, 7] range at index {index}: {value}"
                )
            }
            Self::ScratchBudgetExceeded {
                required_bytes,
                capacity_bytes,
            } => write!(
                f,
                "caller scratch budget exceeded: required={required_bytes}B, capacity={capacity_bytes}B"
            ),
            Self::RouteRefused { requested, reason } => {
                write!(f, "SIMD route {requested:?} refused: {reason:?}")
            }
            Self::Cancelled { rows_completed } => {
                write!(
                    f,
                    "kernel cancelled cooperatively after {rows_completed} rows"
                )
            }
        }
    }
}

impl std::error::Error for CpuKernelError {}

/// Strided 2-D matrix view supporting contiguous, row-padded, transposed, and
/// arbitrary positive-stride layouts without copying or `unsafe`.
#[derive(Debug, Clone, Copy)]
pub struct StridedMatrixRef<'a, T> {
    data: &'a [T],
    rows: usize,
    cols: usize,
    row_stride: usize,
    col_stride: usize,
    offset: usize,
}

impl<'a, T: Copy> StridedMatrixRef<'a, T> {
    /// Construct a contiguous row-major `[rows, cols]` view.
    pub fn contiguous(data: &'a [T], rows: usize, cols: usize) -> Result<Self, CpuKernelError> {
        Self::strided(data, rows, cols, cols, 1, 0)
    }

    /// Construct an explicitly strided `[rows, cols]` view with bounds validation.
    pub fn strided(
        data: &'a [T],
        rows: usize,
        cols: usize,
        row_stride: usize,
        col_stride: usize,
        offset: usize,
    ) -> Result<Self, CpuKernelError> {
        if rows > 0 && cols > 0 {
            let max_row =
                (rows - 1)
                    .checked_mul(row_stride)
                    .ok_or(CpuKernelError::InvalidLayout {
                        reason: "row_stride overflow",
                    })?;
            let max_col =
                (cols - 1)
                    .checked_mul(col_stride)
                    .ok_or(CpuKernelError::InvalidLayout {
                        reason: "col_stride overflow",
                    })?;
            let max_idx = offset
                .checked_add(max_row)
                .and_then(|v| v.checked_add(max_col))
                .ok_or(CpuKernelError::InvalidLayout {
                    reason: "strided matrix index overflow",
                })?;
            if max_idx >= data.len() {
                return Err(CpuKernelError::InvalidLayout {
                    reason: "strided matrix bounds exceed backing slice",
                });
            }
        } else if offset > data.len() {
            return Err(CpuKernelError::InvalidLayout {
                reason: "matrix offset exceeds backing slice",
            });
        }
        Ok(Self {
            data,
            rows,
            cols,
            row_stride,
            col_stride,
            offset,
        })
    }

    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    #[inline]
    #[must_use]
    pub fn get(&self, r: usize, c: usize) -> T {
        self.data[self.offset + r * self.row_stride + c * self.col_stride]
    }

    #[inline]
    #[must_use]
    pub fn contiguous_row(&self, r: usize) -> Option<&'a [T]> {
        if self.col_stride == 1 {
            let start = self.offset + r * self.row_stride;
            Some(&self.data[start..start + self.cols])
        } else {
            None
        }
    }
}

/// Strided 1-D vector view supporting arbitrary positive element strides.
#[derive(Debug, Clone, Copy)]
pub struct StridedVectorRef<'a, T> {
    data: &'a [T],
    len: usize,
    stride: usize,
    offset: usize,
}

impl<'a, T: Copy> StridedVectorRef<'a, T> {
    /// Construct a contiguous `[len]` vector view.
    #[must_use]
    pub const fn contiguous(data: &'a [T]) -> Self {
        Self {
            data,
            len: data.len(),
            stride: 1,
            offset: 0,
        }
    }

    /// Construct an explicitly strided vector view with bounds validation.
    pub fn strided(
        data: &'a [T],
        len: usize,
        stride: usize,
        offset: usize,
    ) -> Result<Self, CpuKernelError> {
        if len > 0 {
            let max_idx = (len - 1)
                .checked_mul(stride)
                .and_then(|v| v.checked_add(offset))
                .ok_or(CpuKernelError::InvalidLayout {
                    reason: "strided vector index overflow",
                })?;
            if max_idx >= data.len() {
                return Err(CpuKernelError::InvalidLayout {
                    reason: "strided vector bounds exceed backing slice",
                });
            }
        } else if offset > data.len() {
            return Err(CpuKernelError::InvalidLayout {
                reason: "vector offset exceeds backing slice",
            });
        }
        Ok(Self {
            data,
            len,
            stride,
            offset,
        })
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    #[must_use]
    pub fn get(&self, i: usize) -> T {
        self.data[self.offset + i * self.stride]
    }

    #[inline]
    #[must_use]
    pub fn contiguous_slice(&self) -> Option<&'a [T]> {
        if self.stride == 1 {
            Some(&self.data[self.offset..self.offset + self.len])
        } else {
            None
        }
    }
}

/// Decode one signed 4-bit two's-complement nibble (`[-8, 7]`) from a packed byte.
#[inline]
#[must_use]
pub const fn decode_i4_nibble(byte: u8, high: bool) -> i8 {
    let raw = if high {
        (byte >> 4) & 0x0f
    } else {
        byte & 0x0f
    };
    // Sign-extend bit 3 into bits 4..7 via arithmetic shift.
    ((raw << 4) as i8) >> 4
}

/// Pack row-major signed `i4` values (`-8..=7`) two nibbles per byte (low nibble =
/// even column, high nibble = odd column), supporting odd column counts.
pub fn pack_int4_signed(
    values: &[i8],
    rows: usize,
    cols: usize,
) -> Result<Vec<u8>, CpuKernelError> {
    pack_int4_signed_strided(values, rows, cols, cols.div_ceil(2), 0)
}

/// Pack row-major signed `i4` values (`-8..=7`) into a strided/padded byte buffer
/// with explicit `row_byte_stride >= cols.div_ceil(2)` and leading `offset`.
pub fn pack_int4_signed_strided(
    values: &[i8],
    rows: usize,
    cols: usize,
    row_byte_stride: usize,
    offset: usize,
) -> Result<Vec<u8>, CpuKernelError> {
    let min_row_bytes = cols.div_ceil(2);
    if row_byte_stride < min_row_bytes {
        return Err(CpuKernelError::InvalidLayout {
            reason: "int4 row_byte_stride must be >= ceil(cols / 2)",
        });
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or(CpuKernelError::ShapeMismatch {
            reason: "int4 matrix shape overflow",
        })?;
    if values.len() != expected {
        return Err(CpuKernelError::ShapeMismatch {
            reason: "int4 input values length does not match rows * cols",
        });
    }
    let total_bytes = offset
        .checked_add(
            rows.checked_mul(row_byte_stride)
                .ok_or(CpuKernelError::InvalidLayout {
                    reason: "int4 byte buffer overflow",
                })?,
        )
        .ok_or(CpuKernelError::InvalidLayout {
            reason: "int4 byte buffer overflow",
        })?;
    let mut out = vec![0u8; total_bytes];
    for r in 0..rows {
        let row_base = offset + r * row_byte_stride;
        for c in 0..cols {
            let idx = r * cols + c;
            let v = values[idx];
            if !(-8..=7).contains(&v) {
                return Err(CpuKernelError::InvalidInt4Value {
                    index: idx,
                    value: v,
                });
            }
            let nibble = (v as u8) & 0x0f;
            let byte_slot = row_base + (c / 2);
            if c % 2 == 0 {
                out[byte_slot] |= nibble;
            } else {
                out[byte_slot] |= nibble << 4;
            }
        }
    }
    Ok(out)
}

/// Packed signed 4-bit (`[-8, 7]`, 2 nibbles/byte) 2-D matrix view supporting
/// odd column counts and padded/strided `row_byte_stride`.
#[derive(Debug, Clone, Copy)]
pub struct PackedInt4MatrixRef<'a> {
    data: &'a [u8],
    rows: usize,
    cols: usize,
    row_byte_stride: usize,
    offset: usize,
}

impl<'a> PackedInt4MatrixRef<'a> {
    /// Construct a contiguous packed `int4` `[rows, cols]` matrix view.
    pub fn contiguous(data: &'a [u8], rows: usize, cols: usize) -> Result<Self, CpuKernelError> {
        Self::strided(data, rows, cols, cols.div_ceil(2), 0)
    }

    /// Construct a strided packed `int4` `[rows, cols]` matrix view.
    pub fn strided(
        data: &'a [u8],
        rows: usize,
        cols: usize,
        row_byte_stride: usize,
        offset: usize,
    ) -> Result<Self, CpuKernelError> {
        let row_bytes = cols.div_ceil(2);
        if row_byte_stride < row_bytes {
            return Err(CpuKernelError::InvalidLayout {
                reason: "packed int4 row_byte_stride < ceil(cols / 2)",
            });
        }
        if rows > 0 && row_bytes > 0 {
            let max_end = offset
                .checked_add((rows - 1).checked_mul(row_byte_stride).ok_or(
                    CpuKernelError::InvalidLayout {
                        reason: "packed int4 stride overflow",
                    },
                )?)
                .and_then(|v| v.checked_add(row_bytes))
                .ok_or(CpuKernelError::InvalidLayout {
                    reason: "packed int4 bounds overflow",
                })?;
            if max_end > data.len() {
                return Err(CpuKernelError::InvalidLayout {
                    reason: "packed int4 matrix exceeds backing slice",
                });
            }
        } else if offset > data.len() {
            return Err(CpuKernelError::InvalidLayout {
                reason: "packed int4 offset exceeds backing slice",
            });
        }
        Ok(Self {
            data,
            rows,
            cols,
            row_byte_stride,
            offset,
        })
    }

    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    #[inline]
    #[must_use]
    pub fn get(&self, r: usize, c: usize) -> i8 {
        let byte = self.data[self.offset + r * self.row_byte_stride + (c / 2)];
        decode_i4_nibble(byte, c % 2 == 1)
    }
}

/// Consumer-owned SIMD dispatch policy, feature mask, and self-test state.
///
/// Holds zero global state so competing models or test fixtures can independently
/// disable CPU features, force self-test faults, or require strict refusal.
#[derive(Debug, Clone)]
pub struct CpuDispatchContext {
    features: CpuFeatureSet,
    policy: FallbackPolicy,
    force_scalar: bool,
    require_self_test: bool,
    self_test_completed: bool,
    excluded_routes: BTreeMap<SimdRoute, String>,
}

impl CpuDispatchContext {
    /// Construct a context initialized from live host CPU feature detection.
    #[must_use]
    pub fn detect_host(policy: FallbackPolicy) -> Self {
        Self::with_features(CpuFeatureSet::detect_host(), policy)
    }

    /// Construct a context with an explicit [`CpuFeatureSet`] and [`FallbackPolicy`].
    #[must_use]
    pub fn with_features(features: CpuFeatureSet, policy: FallbackPolicy) -> Self {
        Self {
            features,
            policy,
            force_scalar: false,
            require_self_test: false,
            self_test_completed: false,
            excluded_routes: BTreeMap::new(),
        }
    }

    /// Force scalar execution on all calls through this context.
    #[must_use]
    pub const fn force_scalar(mut self) -> Self {
        self.force_scalar = true;
        self
    }

    /// Require [`Self::run_self_test`] before dispatching any SIMD route.
    #[must_use]
    pub const fn require_self_test(mut self, required: bool) -> Self {
        self.require_self_test = required;
        self
    }

    /// Current feature set seen by this context.
    #[must_use]
    pub const fn features(&self) -> &CpuFeatureSet {
        &self.features
    }

    /// Current fallback policy.
    #[must_use]
    pub const fn policy(&self) -> FallbackPolicy {
        self.policy
    }

    /// Whether `route` was excluded by self-test.
    #[must_use]
    pub fn is_route_excluded(&self, route: SimdRoute) -> bool {
        self.excluded_routes.contains_key(&route)
    }

    /// Diagnostic failure detail if `route` was excluded by self-test.
    #[must_use]
    pub fn exclusion_reason(&self, route: SimdRoute) -> Option<&str> {
        self.excluded_routes.get(&route).map(String::as_str)
    }

    /// Run lightweight deterministic CPU self-tests on all enabled SIMD routes
    /// against the scalar oracle across `int8`, `int4`, `f16`, `bf16`, and `f32`
    /// (including odd tails and strided layouts). Failing routes are excluded.
    pub fn run_self_test(&mut self) -> CpuSelfTestReport {
        self.run_self_test_with_fault(SelfTestFaultInjection::None)
    }

    /// Run CPU self-tests with an optional deterministic fault injection hook.
    pub fn run_self_test_with_fault(&mut self, fault: SelfTestFaultInjection) -> CpuSelfTestReport {
        self.excluded_routes.clear();
        let candidates = [
            SimdRoute::PortableSimdF32x8,
            SimdRoute::PortableSimdF32x4,
            SimdRoute::PortableSimdI32x8,
            SimdRoute::PortableSimdI32x4,
        ];
        let mut route_results = Vec::with_capacity(candidates.len());
        let mut excluded = Vec::new();
        let mut all_passed = true;

        for route in candidates {
            if let Some(req) = route.required_feature()
                && !self.features.has(req)
            {
                route_results.push((route, RouteSelfTestStatus::SkippedFeatureUnavailable(req)));
                continue;
            }
            match self_test_single_route(route, fault) {
                Ok(()) => route_results.push((route, RouteSelfTestStatus::Passed)),
                Err(detail) => {
                    all_passed = false;
                    self.excluded_routes.insert(route, detail.clone());
                    excluded.push(route);
                    route_results.push((route, RouteSelfTestStatus::Failed { detail }));
                }
            }
        }
        self.self_test_completed = true;
        CpuSelfTestReport {
            inventory: cpu_profile_inventory(),
            features: self.features.clone(),
            route_results,
            excluded_routes: excluded,
            all_enabled_routes_passed: all_passed,
        }
    }

    fn select_route(
        &self,
        k: usize,
        wide_route: SimdRoute,
        narrow_route: SimdRoute,
    ) -> Result<(SimdRoute, SimdRoute, FallbackReason), CpuKernelError> {
        if self.force_scalar {
            return Ok((
                SimdRoute::Scalar,
                SimdRoute::Scalar,
                FallbackReason::PolicyForcedScalar,
            ));
        }
        if self.require_self_test && !self.self_test_completed {
            let reason = FallbackReason::SelfTestNotRun;
            return match self.policy {
                FallbackPolicy::FallbackToScalar => Ok((wide_route, SimdRoute::Scalar, reason)),
                FallbackPolicy::RefuseOnFallback => Err(CpuKernelError::RouteRefused {
                    requested: wide_route,
                    reason,
                }),
            };
        }

        // Check primary wide (256-bit) route first.
        let wide_issue: Option<FallbackReason> =
            if let Some(detail) = self.excluded_routes.get(&wide_route) {
                Some(FallbackReason::SelfTestFailed {
                    route: wide_route,
                    detail: detail.clone(),
                })
            } else if let Some(req) = wide_route.required_feature()
                && !self.features.has(req)
            {
                Some(FallbackReason::FeatureDisabled(req))
            } else if k < wide_route.min_lanes() {
                Some(FallbackReason::LayoutTooSmallForSimd {
                    k,
                    min_lanes: wide_route.min_lanes(),
                })
            } else {
                None
            };

        let Some(first_reason) = wide_issue else {
            return Ok((wide_route, wide_route, FallbackReason::None));
        };

        // If the primary route failed self-test, fail closed to Scalar (or Refuse)
        // rather than silently switching to another SIMD lane on a suspect unit.
        if matches!(first_reason, FallbackReason::SelfTestFailed { .. }) {
            return match self.policy {
                FallbackPolicy::FallbackToScalar => {
                    Ok((wide_route, SimdRoute::Scalar, first_reason))
                }
                FallbackPolicy::RefuseOnFallback => Err(CpuKernelError::RouteRefused {
                    requested: wide_route,
                    reason: first_reason,
                }),
            };
        }

        // Under strict RefuseOnFallback, a disabled feature on the preferred route
        // produces a typed refusal instead of silently stepping down.
        if self.policy == FallbackPolicy::RefuseOnFallback
            && matches!(first_reason, FallbackReason::FeatureDisabled(_))
        {
            return Err(CpuKernelError::RouteRefused {
                requested: wide_route,
                reason: first_reason,
            });
        }

        // Otherwise check whether the 128-bit portable SIMD route is eligible
        // (and report the reason the preferred 256-bit route could not run).
        let narrow_ok = !self.excluded_routes.contains_key(&narrow_route)
            && narrow_route
                .required_feature()
                .is_none_or(|f| self.features.has(f))
            && k >= narrow_route.min_lanes();
        if narrow_ok {
            return Ok((wide_route, narrow_route, first_reason));
        }

        // If narrow was explicitly excluded by self-test, surface that specific reason.
        let final_reason = if let Some(detail) = self.excluded_routes.get(&narrow_route) {
            FallbackReason::SelfTestFailed {
                route: narrow_route,
                detail: detail.clone(),
            }
        } else {
            first_reason
        };

        Ok((wide_route, SimdRoute::Scalar, final_reason))
    }
}

#[inline]
fn validate_work_range(range: WorkRange, total_rows: usize) -> Result<(), CpuKernelError> {
    if range.row_start > range.row_end || range.row_end > total_rows {
        return Err(CpuKernelError::InvalidWorkRange {
            row_start: range.row_start,
            row_end: range.row_end,
            total_rows,
        });
    }
    Ok(())
}

#[inline]
fn dot_f32_by_route(a: &[f32], b: &[f32], route: SimdRoute) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let k = a.len();
    match route {
        SimdRoute::PortableSimdF32x8 => {
            let mut acc = f32x8::ZERO;
            let mut i = 0usize;
            while i + 8 <= k {
                let va = f32x8::new([
                    a[i],
                    a[i + 1],
                    a[i + 2],
                    a[i + 3],
                    a[i + 4],
                    a[i + 5],
                    a[i + 6],
                    a[i + 7],
                ]);
                let vb = f32x8::new([
                    b[i],
                    b[i + 1],
                    b[i + 2],
                    b[i + 3],
                    b[i + 4],
                    b[i + 5],
                    b[i + 6],
                    b[i + 7],
                ]);
                acc += va * vb;
                i += 8;
            }
            let lanes = acc.to_array();
            let mut sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
                + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
            while i < k {
                sum += a[i] * b[i];
                i += 1;
            }
            sum
        }
        SimdRoute::PortableSimdF32x4 => {
            let mut acc = f32x4::ZERO;
            let mut i = 0usize;
            while i + 4 <= k {
                let va = f32x4::new([a[i], a[i + 1], a[i + 2], a[i + 3]]);
                let vb = f32x4::new([b[i], b[i + 1], b[i + 2], b[i + 3]]);
                acc += va * vb;
                i += 4;
            }
            let lanes = acc.to_array();
            let mut sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
            while i < k {
                sum += a[i] * b[i];
                i += 1;
            }
            sum
        }
        SimdRoute::Scalar | SimdRoute::PortableSimdI32x4 | SimdRoute::PortableSimdI32x8 => a
            .iter()
            .zip(b.iter())
            .fold(0.0_f32, |acc, (&x, &y)| acc + x * y),
    }
}

#[inline]
fn dot_i32_by_route(a: &[i32], b: &[i32], route: SimdRoute) -> i32 {
    debug_assert_eq!(a.len(), b.len());
    let k = a.len();
    match route {
        SimdRoute::PortableSimdI32x8 => {
            let mut acc = i32x8::ZERO;
            let mut i = 0usize;
            while i + 8 <= k {
                let va = i32x8::new([
                    a[i],
                    a[i + 1],
                    a[i + 2],
                    a[i + 3],
                    a[i + 4],
                    a[i + 5],
                    a[i + 6],
                    a[i + 7],
                ]);
                let vb = i32x8::new([
                    b[i],
                    b[i + 1],
                    b[i + 2],
                    b[i + 3],
                    b[i + 4],
                    b[i + 5],
                    b[i + 6],
                    b[i + 7],
                ]);
                acc += va * vb;
                i += 8;
            }
            let lanes = acc.to_array();
            let mut sum: i32 = lanes.iter().copied().fold(0i32, i32::wrapping_add);
            while i < k {
                sum = sum.wrapping_add(a[i].wrapping_mul(b[i]));
                i += 1;
            }
            sum
        }
        SimdRoute::PortableSimdI32x4 => {
            let mut acc = i32x4::ZERO;
            let mut i = 0usize;
            while i + 4 <= k {
                let va = i32x4::new([a[i], a[i + 1], a[i + 2], a[i + 3]]);
                let vb = i32x4::new([b[i], b[i + 1], b[i + 2], b[i + 3]]);
                acc += va * vb;
                i += 4;
            }
            let lanes = acc.to_array();
            let mut sum: i32 = lanes.iter().copied().fold(0i32, i32::wrapping_add);
            while i < k {
                sum = sum.wrapping_add(a[i].wrapping_mul(b[i]));
                i += 1;
            }
            sum
        }
        SimdRoute::Scalar | SimdRoute::PortableSimdF32x4 | SimdRoute::PortableSimdF32x8 => a
            .iter()
            .zip(b.iter())
            .fold(0i32, |acc, (&x, &y)| acc.wrapping_add(x.wrapping_mul(y))),
    }
}

#[inline]
fn words_as_f32_pair(words: &[u32], k: usize) -> (Vec<f32>, Vec<f32>) {
    let a: Vec<f32> = words[..k].iter().map(|&w| f32::from_bits(w)).collect();
    let b: Vec<f32> = words[k..2 * k].iter().map(|&w| f32::from_bits(w)).collect();
    (a, b)
}

#[inline]
fn dot_f32_from_words(words: &[u32], k: usize, route: SimdRoute) -> f32 {
    match route {
        SimdRoute::PortableSimdF32x8 => {
            let mut acc = f32x8::ZERO;
            let mut i = 0usize;
            while i + 8 <= k {
                let va = f32x8::new([
                    f32::from_bits(words[i]),
                    f32::from_bits(words[i + 1]),
                    f32::from_bits(words[i + 2]),
                    f32::from_bits(words[i + 3]),
                    f32::from_bits(words[i + 4]),
                    f32::from_bits(words[i + 5]),
                    f32::from_bits(words[i + 6]),
                    f32::from_bits(words[i + 7]),
                ]);
                let vb = f32x8::new([
                    f32::from_bits(words[k + i]),
                    f32::from_bits(words[k + i + 1]),
                    f32::from_bits(words[k + i + 2]),
                    f32::from_bits(words[k + i + 3]),
                    f32::from_bits(words[k + i + 4]),
                    f32::from_bits(words[k + i + 5]),
                    f32::from_bits(words[k + i + 6]),
                    f32::from_bits(words[k + i + 7]),
                ]);
                acc += va * vb;
                i += 8;
            }
            let lanes = acc.to_array();
            let mut sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
                + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
            while i < k {
                sum += f32::from_bits(words[i]) * f32::from_bits(words[k + i]);
                i += 1;
            }
            sum
        }
        SimdRoute::PortableSimdF32x4 => {
            let mut acc = f32x4::ZERO;
            let mut i = 0usize;
            while i + 4 <= k {
                let va = f32x4::new([
                    f32::from_bits(words[i]),
                    f32::from_bits(words[i + 1]),
                    f32::from_bits(words[i + 2]),
                    f32::from_bits(words[i + 3]),
                ]);
                let vb = f32x4::new([
                    f32::from_bits(words[k + i]),
                    f32::from_bits(words[k + i + 1]),
                    f32::from_bits(words[k + i + 2]),
                    f32::from_bits(words[k + i + 3]),
                ]);
                acc += va * vb;
                i += 4;
            }
            let lanes = acc.to_array();
            let mut sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
            while i < k {
                sum += f32::from_bits(words[i]) * f32::from_bits(words[k + i]);
                i += 1;
            }
            sum
        }
        SimdRoute::Scalar | SimdRoute::PortableSimdI32x4 | SimdRoute::PortableSimdI32x8 => {
            let mut sum = 0.0_f32;
            for (wa, wb) in words[..k].iter().zip(&words[k..2 * k]) {
                sum += f32::from_bits(*wa) * f32::from_bits(*wb);
            }
            sum
        }
    }
}

#[inline]
fn dot_i32_from_words(words: &[u32], k: usize, route: SimdRoute) -> i32 {
    match route {
        SimdRoute::PortableSimdI32x8 => {
            let mut acc = i32x8::ZERO;
            let mut i = 0usize;
            while i + 8 <= k {
                let va = i32x8::new([
                    words[i].cast_signed(),
                    words[i + 1].cast_signed(),
                    words[i + 2].cast_signed(),
                    words[i + 3].cast_signed(),
                    words[i + 4].cast_signed(),
                    words[i + 5].cast_signed(),
                    words[i + 6].cast_signed(),
                    words[i + 7].cast_signed(),
                ]);
                let vb = i32x8::new([
                    words[k + i].cast_signed(),
                    words[k + i + 1].cast_signed(),
                    words[k + i + 2].cast_signed(),
                    words[k + i + 3].cast_signed(),
                    words[k + i + 4].cast_signed(),
                    words[k + i + 5].cast_signed(),
                    words[k + i + 6].cast_signed(),
                    words[k + i + 7].cast_signed(),
                ]);
                acc += va * vb;
                i += 8;
            }
            let lanes = acc.to_array();
            let mut sum = lanes.iter().copied().fold(0i32, i32::wrapping_add);
            while i < k {
                sum = sum.wrapping_add(
                    words[i]
                        .cast_signed()
                        .wrapping_mul(words[k + i].cast_signed()),
                );
                i += 1;
            }
            sum
        }
        SimdRoute::PortableSimdI32x4 => {
            let mut acc = i32x4::ZERO;
            let mut i = 0usize;
            while i + 4 <= k {
                let va = i32x4::new([
                    words[i].cast_signed(),
                    words[i + 1].cast_signed(),
                    words[i + 2].cast_signed(),
                    words[i + 3].cast_signed(),
                ]);
                let vb = i32x4::new([
                    words[k + i].cast_signed(),
                    words[k + i + 1].cast_signed(),
                    words[k + i + 2].cast_signed(),
                    words[k + i + 3].cast_signed(),
                ]);
                acc += va * vb;
                i += 4;
            }
            let lanes = acc.to_array();
            let mut sum = lanes.iter().copied().fold(0i32, i32::wrapping_add);
            while i < k {
                sum = sum.wrapping_add(
                    words[i]
                        .cast_signed()
                        .wrapping_mul(words[k + i].cast_signed()),
                );
                i += 1;
            }
            sum
        }
        SimdRoute::Scalar | SimdRoute::PortableSimdF32x4 | SimdRoute::PortableSimdF32x8 => {
            let mut sum = 0i32;
            for (wa, wb) in words[..k].iter().zip(&words[k..2 * k]) {
                sum = sum.wrapping_add(wa.cast_signed().wrapping_mul(wb.cast_signed()));
            }
            sum
        }
    }
}

fn self_test_single_route(route: SimdRoute, fault: SelfTestFaultInjection) -> Result<(), String> {
    let inject = |val: u32| -> u32 {
        match fault {
            SelfTestFaultInjection::CorruptRouteOutput {
                route: target,
                bit_xor,
            } if target == route => val ^ bit_xor,
            _ => val,
        }
    };

    match route {
        SimdRoute::PortableSimdF32x8 | SimdRoute::PortableSimdF32x4 => {
            // Odd-tail length k = 19 with exact binary-representable values so
            // SIMD lane reduction and scalar oracle are exact to 0 ULP.
            let k = 19usize;
            let a: Vec<f32> = (0..k).map(|i| ((i as i32) - 9) as f32 * 0.25).collect();
            let b: Vec<f32> = (0..k).map(|i| ((i as i32 % 5) - 2) as f32 * 0.5).collect();
            let expected = dot_f32_by_route(&a, &b, SimdRoute::Scalar);
            let observed = f32::from_bits(inject(dot_f32_by_route(&a, &b, route).to_bits()));
            if (expected - observed).abs() > 1e-5 || expected.to_bits() != observed.to_bits() {
                return Err(format!(
                    "float self-test mismatch on {route:?}: expected={expected} (0x{:08x}) observed={observed} (0x{:08x})",
                    expected.to_bits(),
                    observed.to_bits()
                ));
            }
            // Verify F16 & BF16 round-trip through scratch unpack matches scalar oracle.
            let mut words = vec![0u32; 2 * k];
            for i in 0..k {
                words[i] = Float16::from_f32(a[i]).to_f32().to_bits();
                words[k + i] = Float16::from_f32(b[i]).to_f32().to_bits();
            }
            let (fa, fb) = words_as_f32_pair(&words, k);
            let exp_f16 = Float16::from_f32(dot_f32_by_route(&fa, &fb, SimdRoute::Scalar));
            let obs_f16 = Float16::from_f32(f32::from_bits(inject(
                dot_f32_from_words(&words, k, route).to_bits(),
            )));
            if exp_f16.to_bits() != obs_f16.to_bits() {
                return Err(format!(
                    "f16 self-test mismatch on {route:?}: expected=0x{:04x} observed=0x{:04x}",
                    exp_f16.to_bits(),
                    obs_f16.to_bits()
                ));
            }
            for i in 0..k {
                words[i] = BFloat16::from_f32(a[i]).to_f32().to_bits();
                words[k + i] = BFloat16::from_f32(b[i]).to_f32().to_bits();
            }
            let (ba, bb) = words_as_f32_pair(&words, k);
            let exp_bf16 = BFloat16::from_f32(dot_f32_by_route(&ba, &bb, SimdRoute::Scalar));
            let obs_bf16 = BFloat16::from_f32(f32::from_bits(inject(
                dot_f32_from_words(&words, k, route).to_bits(),
            )));
            if exp_bf16.to_bits() != obs_bf16.to_bits() {
                return Err(format!(
                    "bf16 self-test mismatch on {route:?}: expected=0x{:04x} observed=0x{:04x}",
                    exp_bf16.to_bits(),
                    obs_bf16.to_bits()
                ));
            }
            Ok(())
        }
        SimdRoute::PortableSimdI32x8 | SimdRoute::PortableSimdI32x4 => {
            // Odd-tail k = 19 exact integer dot covering int8 extremes and packed signed int4 [-8, 7].
            let k = 19usize;
            let a8: Vec<i32> = (0..k).map(|i| ((i as i32 * 13) % 251) - 125).collect();
            let b8: Vec<i32> = (0..k).map(|i| ((i as i32 * 7) % 15) - 7).collect();
            let expected = dot_i32_by_route(&a8, &b8, SimdRoute::Scalar);
            let observed = inject(dot_i32_by_route(&a8, &b8, route).cast_unsigned()).cast_signed();
            if expected != observed {
                return Err(format!(
                    "int8 self-test mismatch on {route:?}: expected={expected} observed={observed}"
                ));
            }
            let i4_vals: Vec<i8> = (0..k).map(|i| ((i as i8 * 5) % 15) - 8).collect();
            let packed = pack_int4_signed(&i4_vals, 1, k)
                .map_err(|e| format!("int4 pack failed during self-test: {e}"))?;
            let view = PackedInt4MatrixRef::contiguous(&packed, 1, k)
                .map_err(|e| format!("int4 view failed during self-test: {e}"))?;
            let mut words = vec![0u32; 2 * k];
            for c in 0..k {
                words[c] = i32::from(view.get(0, c)).cast_unsigned();
                words[k + c] = b8[c].cast_unsigned();
            }
            let exp_i4 = dot_i32_from_words(&words, k, SimdRoute::Scalar);
            let obs_i4 = inject(dot_i32_from_words(&words, k, route).cast_unsigned()).cast_signed();
            if exp_i4 != obs_i4 {
                return Err(format!(
                    "int4 self-test mismatch on {route:?}: expected={exp_i4} observed={obs_i4}"
                ));
            }
            Ok(())
        }
        SimdRoute::Scalar => Ok(()),
    }
}

// ============================================================================
// Exact Scalar Oracles (reference ground truth for all 5 numeric families)
// ============================================================================

/// Scalar oracle for `int8` matrix-vector product `y[r] = sum_k A[r,k] * x[k]` (exact `i32`).
#[must_use]
pub fn scalar_oracle_matvec_i8(
    a: StridedMatrixRef<'_, i8>,
    x: StridedVectorRef<'_, i8>,
) -> Vec<i32> {
    let mut out = vec![0i32; a.rows()];
    for (r, slot) in out.iter_mut().enumerate() {
        let mut sum = 0i32;
        for c in 0..a.cols() {
            sum = sum.wrapping_add(i32::from(a.get(r, c)) * i32::from(x.get(c)));
        }
        *slot = sum;
    }
    out
}

/// Scalar oracle for `int8` matrix-matrix product `C = A @ B` (exact `i32`).
#[must_use]
pub fn scalar_oracle_matmul_i8(
    a: StridedMatrixRef<'_, i8>,
    b: StridedMatrixRef<'_, i8>,
) -> Vec<i32> {
    let n = b.cols();
    let mut out = vec![0i32; a.rows() * n];
    for r in 0..a.rows() {
        for j in 0..n {
            let mut sum = 0i32;
            for c in 0..a.cols() {
                sum = sum.wrapping_add(i32::from(a.get(r, c)) * i32::from(b.get(c, j)));
            }
            out[r * n + j] = sum;
        }
    }
    out
}

/// Scalar oracle for packed signed `int4` x `int8` matrix-vector product (exact `i32`).
#[must_use]
pub fn scalar_oracle_matvec_i4(
    a: PackedInt4MatrixRef<'_>,
    x: StridedVectorRef<'_, i8>,
) -> Vec<i32> {
    let mut out = vec![0i32; a.rows()];
    for (r, slot) in out.iter_mut().enumerate() {
        let mut sum = 0i32;
        for c in 0..a.cols() {
            sum = sum.wrapping_add(i32::from(a.get(r, c)) * i32::from(x.get(c)));
        }
        *slot = sum;
    }
    out
}

/// Scalar oracle for packed signed `int4` x `int8` matrix-matrix product (exact `i32`).
#[must_use]
pub fn scalar_oracle_matmul_i4(
    a: PackedInt4MatrixRef<'_>,
    b: StridedMatrixRef<'_, i8>,
) -> Vec<i32> {
    let n = b.cols();
    let mut out = vec![0i32; a.rows() * n];
    for r in 0..a.rows() {
        for j in 0..n {
            let mut sum = 0i32;
            for c in 0..a.cols() {
                sum = sum.wrapping_add(i32::from(a.get(r, c)) * i32::from(b.get(c, j)));
            }
            out[r * n + j] = sum;
        }
    }
    out
}

/// Scalar oracle for `f16` matrix-vector product (accumulated in `f32`, rounded to `Float16`).
#[must_use]
pub fn scalar_oracle_matvec_f16(
    a: StridedMatrixRef<'_, Float16>,
    x: StridedVectorRef<'_, Float16>,
) -> Vec<Float16> {
    let mut out = vec![Float16::ZERO; a.rows()];
    for (r, slot) in out.iter_mut().enumerate() {
        let mut sum = 0.0_f32;
        for c in 0..a.cols() {
            sum += a.get(r, c).to_f32() * x.get(c).to_f32();
        }
        *slot = Float16::from_f32(sum);
    }
    out
}

/// Scalar oracle for `f16` matrix-matrix product (accumulated in `f32`, rounded to `Float16`).
#[must_use]
pub fn scalar_oracle_matmul_f16(
    a: StridedMatrixRef<'_, Float16>,
    b: StridedMatrixRef<'_, Float16>,
) -> Vec<Float16> {
    let n = b.cols();
    let mut out = vec![Float16::ZERO; a.rows() * n];
    for r in 0..a.rows() {
        for j in 0..n {
            let mut sum = 0.0_f32;
            for c in 0..a.cols() {
                sum += a.get(r, c).to_f32() * b.get(c, j).to_f32();
            }
            out[r * n + j] = Float16::from_f32(sum);
        }
    }
    out
}

/// Scalar oracle for `bf16` matrix-vector product (accumulated in `f32`, rounded to `BFloat16`).
#[must_use]
pub fn scalar_oracle_matvec_bf16(
    a: StridedMatrixRef<'_, BFloat16>,
    x: StridedVectorRef<'_, BFloat16>,
) -> Vec<BFloat16> {
    let mut out = vec![BFloat16::ZERO; a.rows()];
    for (r, slot) in out.iter_mut().enumerate() {
        let mut sum = 0.0_f32;
        for c in 0..a.cols() {
            sum += a.get(r, c).to_f32() * x.get(c).to_f32();
        }
        *slot = BFloat16::from_f32(sum);
    }
    out
}

/// Scalar oracle for `bf16` matrix-matrix product (accumulated in `f32`, rounded to `BFloat16`).
#[must_use]
pub fn scalar_oracle_matmul_bf16(
    a: StridedMatrixRef<'_, BFloat16>,
    b: StridedMatrixRef<'_, BFloat16>,
) -> Vec<BFloat16> {
    let n = b.cols();
    let mut out = vec![BFloat16::ZERO; a.rows() * n];
    for r in 0..a.rows() {
        for j in 0..n {
            let mut sum = 0.0_f32;
            for c in 0..a.cols() {
                sum += a.get(r, c).to_f32() * b.get(c, j).to_f32();
            }
            out[r * n + j] = BFloat16::from_f32(sum);
        }
    }
    out
}

/// Scalar oracle for `f32` matrix-vector product.
#[must_use]
pub fn scalar_oracle_matvec_f32(
    a: StridedMatrixRef<'_, f32>,
    x: StridedVectorRef<'_, f32>,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; a.rows()];
    for (r, slot) in out.iter_mut().enumerate() {
        let mut sum = 0.0_f32;
        for c in 0..a.cols() {
            sum += a.get(r, c) * x.get(c);
        }
        *slot = sum;
    }
    out
}

/// Scalar oracle for `f32` matrix-matrix product.
#[must_use]
pub fn scalar_oracle_matmul_f32(
    a: StridedMatrixRef<'_, f32>,
    b: StridedMatrixRef<'_, f32>,
) -> Vec<f32> {
    let n = b.cols();
    let mut out = vec![0.0_f32; a.rows() * n];
    for r in 0..a.rows() {
        for j in 0..n {
            let mut sum = 0.0_f32;
            for c in 0..a.cols() {
                sum += a.get(r, c) * b.get(c, j);
            }
            out[r * n + j] = sum;
        }
    }
    out
}

// ============================================================================
// Caller-Partitioned Leaf Kernels (Zero Hidden Pools, Bounded Caller Scratch)
// ============================================================================

/// Caller-partitioned `int8` matrix-vector leaf (`A[range, :] @ x -> out[0..range.len()]`).
pub fn leaf_matvec_i8(
    ctx: &CpuDispatchContext,
    a: StridedMatrixRef<'_, i8>,
    x: StridedVectorRef<'_, i8>,
    out: &mut [i32],
    range: WorkRange,
    scratch: &mut CallerScratch,
    cancel: Option<&CancellationToken>,
) -> Result<DispatchReceipt, CpuKernelError> {
    if a.cols() != x.len() {
        return Err(CpuKernelError::ShapeMismatch {
            reason: "matvec_i8: a.cols() != x.len()",
        });
    }
    validate_work_range(range, a.rows())?;
    if out.len() < range.len() {
        return Err(CpuKernelError::ShapeMismatch {
            reason: "matvec_i8: out slice smaller than work range",
        });
    }
    let k = a.cols();
    let (preferred, executed, fallback_reason) = ctx.select_route(
        k,
        SimdRoute::PortableSimdI32x8,
        SimdRoute::PortableSimdI32x4,
    )?;
    let (words, scratch_used) = if executed == SimdRoute::Scalar {
        scratch.reset();
        (&mut [][..], 0usize)
    } else {
        let (w, used) = scratch.reserve_i32_pair(k, k)?;
        for c in 0..k {
            w[k + c] = i32::from(x.get(c)).cast_unsigned();
        }
        (w, used)
    };

    let mut completed = 0usize;
    for (local_r, r) in (range.row_start..range.row_end).enumerate() {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(CpuKernelError::Cancelled {
                rows_completed: completed,
            });
        }
        out[local_r] = if executed == SimdRoute::Scalar {
            let mut sum = 0i32;
            for c in 0..k {
                sum = sum.wrapping_add(i32::from(a.get(r, c)) * i32::from(x.get(c)));
            }
            sum
        } else {
            for (c, slot) in words[..k].iter_mut().enumerate() {
                *slot = i32::from(a.get(r, c)).cast_unsigned();
            }
            dot_i32_from_words(words, k, executed)
        };
        completed += 1;
    }

    Ok(DispatchReceipt {
        op: KernelOp::MatVec,
        dtype: KernelDType::Int8,
        preferred_route: preferred,
        executed_route: executed,
        fallback_reason,
        work_range: range,
        rows_completed: completed,
        scratch_bytes_used: scratch_used,
        scratch_peak_bytes: scratch.peak_bytes(),
        self_test_verified: ctx.self_test_completed,
    })
}

/// Caller-partitioned `int8` matrix-matrix leaf (`A[range, :] @ B -> out`).
#[allow(clippy::too_many_arguments)]
pub fn leaf_matmul_i8(
    ctx: &CpuDispatchContext,
    a: StridedMatrixRef<'_, i8>,
    b: StridedMatrixRef<'_, i8>,
    out: &mut [i32],
    out_row_stride: usize,
    range: WorkRange,
    scratch: &mut CallerScratch,
    cancel: Option<&CancellationToken>,
) -> Result<DispatchReceipt, CpuKernelError> {
    if a.cols() != b.rows() {
        return Err(CpuKernelError::ShapeMismatch {
            reason: "matmul_i8: a.cols() != b.rows()",
        });
    }
    let n = b.cols();
    if out_row_stride < n {
        return Err(CpuKernelError::InvalidLayout {
            reason: "matmul_i8: out_row_stride < b.cols()",
        });
    }
    validate_work_range(range, a.rows())?;
    let needed = range.len().saturating_mul(out_row_stride);
    if out.len() < needed {
        return Err(CpuKernelError::ShapeMismatch {
            reason: "matmul_i8: out slice smaller than work range * out_row_stride",
        });
    }
    let k = a.cols();
    let (preferred, executed, fallback_reason) = ctx.select_route(
        k,
        SimdRoute::PortableSimdI32x8,
        SimdRoute::PortableSimdI32x4,
    )?;
    let (words, scratch_used) = if executed == SimdRoute::Scalar {
        scratch.reset();
        (&mut [][..], 0usize)
    } else {
        scratch.reserve_i32_pair(k, k)?
    };

    let mut completed = 0usize;
    for (local_r, r) in (range.row_start..range.row_end).enumerate() {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(CpuKernelError::Cancelled {
                rows_completed: completed,
            });
        }
        let out_row = &mut out[local_r * out_row_stride..local_r * out_row_stride + n];
        if executed == SimdRoute::Scalar {
            for (j, slot) in out_row.iter_mut().enumerate() {
                let mut sum = 0i32;
                for c in 0..k {
                    sum = sum.wrapping_add(i32::from(a.get(r, c)) * i32::from(b.get(c, j)));
                }
                *slot = sum;
            }
        } else {
            for (c, slot) in words[..k].iter_mut().enumerate() {
                *slot = i32::from(a.get(r, c)).cast_unsigned();
            }
            for (j, slot) in out_row.iter_mut().enumerate() {
                for c in 0..k {
                    words[k + c] = i32::from(b.get(c, j)).cast_unsigned();
                }
                *slot = dot_i32_from_words(words, k, executed);
            }
        }
        completed += 1;
    }

    Ok(DispatchReceipt {
        op: KernelOp::MatMul,
        dtype: KernelDType::Int8,
        preferred_route: preferred,
        executed_route: executed,
        fallback_reason,
        work_range: range,
        rows_completed: completed,
        scratch_bytes_used: scratch_used,
        scratch_peak_bytes: scratch.peak_bytes(),
        self_test_verified: ctx.self_test_completed,
    })
}

/// Caller-partitioned packed signed `int4` x `int8` matrix-vector leaf (exact `i32`).
pub fn leaf_matvec_i4(
    ctx: &CpuDispatchContext,
    a: PackedInt4MatrixRef<'_>,
    x: StridedVectorRef<'_, i8>,
    out: &mut [i32],
    range: WorkRange,
    scratch: &mut CallerScratch,
    cancel: Option<&CancellationToken>,
) -> Result<DispatchReceipt, CpuKernelError> {
    if a.cols() != x.len() {
        return Err(CpuKernelError::ShapeMismatch {
            reason: "matvec_i4: a.cols() != x.len()",
        });
    }
    validate_work_range(range, a.rows())?;
    if out.len() < range.len() {
        return Err(CpuKernelError::ShapeMismatch {
            reason: "matvec_i4: out slice smaller than work range",
        });
    }
    let k = a.cols();
    let (preferred, executed, fallback_reason) = ctx.select_route(
        k,
        SimdRoute::PortableSimdI32x8,
        SimdRoute::PortableSimdI32x4,
    )?;
    let (words, scratch_used) = if executed == SimdRoute::Scalar {
        scratch.reset();
        (&mut [][..], 0usize)
    } else {
        let (w, used) = scratch.reserve_i32_pair(k, k)?;
        for c in 0..k {
            w[k + c] = i32::from(x.get(c)).cast_unsigned();
        }
        (w, used)
    };

    let mut completed = 0usize;
    for (local_r, r) in (range.row_start..range.row_end).enumerate() {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(CpuKernelError::Cancelled {
                rows_completed: completed,
            });
        }
        out[local_r] = if executed == SimdRoute::Scalar {
            let mut sum = 0i32;
            for c in 0..k {
                sum = sum.wrapping_add(i32::from(a.get(r, c)) * i32::from(x.get(c)));
            }
            sum
        } else {
            for (c, slot) in words[..k].iter_mut().enumerate() {
                *slot = i32::from(a.get(r, c)).cast_unsigned();
            }
            dot_i32_from_words(words, k, executed)
        };
        completed += 1;
    }

    Ok(DispatchReceipt {
        op: KernelOp::MatVec,
        dtype: KernelDType::Int4,
        preferred_route: preferred,
        executed_route: executed,
        fallback_reason,
        work_range: range,
        rows_completed: completed,
        scratch_bytes_used: scratch_used,
        scratch_peak_bytes: scratch.peak_bytes(),
        self_test_verified: ctx.self_test_completed,
    })
}

/// Caller-partitioned packed signed `int4` x `int8` matrix-matrix leaf (exact `i32`).
#[allow(clippy::too_many_arguments)]
pub fn leaf_matmul_i4(
    ctx: &CpuDispatchContext,
    a: PackedInt4MatrixRef<'_>,
    b: StridedMatrixRef<'_, i8>,
    out: &mut [i32],
    out_row_stride: usize,
    range: WorkRange,
    scratch: &mut CallerScratch,
    cancel: Option<&CancellationToken>,
) -> Result<DispatchReceipt, CpuKernelError> {
    if a.cols() != b.rows() {
        return Err(CpuKernelError::ShapeMismatch {
            reason: "matmul_i4: a.cols() != b.rows()",
        });
    }
    let n = b.cols();
    if out_row_stride < n {
        return Err(CpuKernelError::InvalidLayout {
            reason: "matmul_i4: out_row_stride < b.cols()",
        });
    }
    validate_work_range(range, a.rows())?;
    let needed = range.len().saturating_mul(out_row_stride);
    if out.len() < needed {
        return Err(CpuKernelError::ShapeMismatch {
            reason: "matmul_i4: out slice smaller than work range * out_row_stride",
        });
    }
    let k = a.cols();
    let (preferred, executed, fallback_reason) = ctx.select_route(
        k,
        SimdRoute::PortableSimdI32x8,
        SimdRoute::PortableSimdI32x4,
    )?;
    let (words, scratch_used) = if executed == SimdRoute::Scalar {
        scratch.reset();
        (&mut [][..], 0usize)
    } else {
        scratch.reserve_i32_pair(k, k)?
    };

    let mut completed = 0usize;
    for (local_r, r) in (range.row_start..range.row_end).enumerate() {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(CpuKernelError::Cancelled {
                rows_completed: completed,
            });
        }
        let out_row = &mut out[local_r * out_row_stride..local_r * out_row_stride + n];
        if executed == SimdRoute::Scalar {
            for (j, slot) in out_row.iter_mut().enumerate() {
                let mut sum = 0i32;
                for c in 0..k {
                    sum = sum.wrapping_add(i32::from(a.get(r, c)) * i32::from(b.get(c, j)));
                }
                *slot = sum;
            }
        } else {
            for (c, slot) in words[..k].iter_mut().enumerate() {
                *slot = i32::from(a.get(r, c)).cast_unsigned();
            }
            for (j, slot) in out_row.iter_mut().enumerate() {
                for c in 0..k {
                    words[k + c] = i32::from(b.get(c, j)).cast_unsigned();
                }
                *slot = dot_i32_from_words(words, k, executed);
            }
        }
        completed += 1;
    }

    Ok(DispatchReceipt {
        op: KernelOp::MatMul,
        dtype: KernelDType::Int4,
        preferred_route: preferred,
        executed_route: executed,
        fallback_reason,
        work_range: range,
        rows_completed: completed,
        scratch_bytes_used: scratch_used,
        scratch_peak_bytes: scratch.peak_bytes(),
        self_test_verified: ctx.self_test_completed,
    })
}

/// Caller-partitioned `f16` matrix-vector leaf.
pub fn leaf_matvec_f16(
    ctx: &CpuDispatchContext,
    a: StridedMatrixRef<'_, Float16>,
    x: StridedVectorRef<'_, Float16>,
    out: &mut [Float16],
    range: WorkRange,
    scratch: &mut CallerScratch,
    cancel: Option<&CancellationToken>,
) -> Result<DispatchReceipt, CpuKernelError> {
    if a.cols() != x.len() {
        return Err(CpuKernelError::ShapeMismatch {
            reason: "matvec_f16: a.cols() != x.len()",
        });
    }
    validate_work_range(range, a.rows())?;
    if out.len() < range.len() {
        return Err(CpuKernelError::ShapeMismatch {
            reason: "matvec_f16: out slice smaller than work range",
        });
    }
    let k = a.cols();
    let (preferred, executed, fallback_reason) = ctx.select_route(
        k,
        SimdRoute::PortableSimdF32x8,
        SimdRoute::PortableSimdF32x4,
    )?;
    let (words, scratch_used) = if executed == SimdRoute::Scalar {
        scratch.reset();
        (&mut [][..], 0usize)
    } else {
        let (w, used) = scratch.reserve_f32_pair(k, k)?;
        for c in 0..k {
            w[k + c] = x.get(c).to_f32().to_bits();
        }
        (w, used)
    };

    let mut completed = 0usize;
    for (local_r, r) in (range.row_start..range.row_end).enumerate() {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(CpuKernelError::Cancelled {
                rows_completed: completed,
            });
        }
        let acc = if executed == SimdRoute::Scalar {
            let mut sum = 0.0_f32;
            for c in 0..k {
                sum += a.get(r, c).to_f32() * x.get(c).to_f32();
            }
            sum
        } else {
            for (c, slot) in words[..k].iter_mut().enumerate() {
                *slot = a.get(r, c).to_f32().to_bits();
            }
            dot_f32_from_words(words, k, executed)
        };
        out[local_r] = Float16::from_f32(acc);
        completed += 1;
    }

    Ok(DispatchReceipt {
        op: KernelOp::MatVec,
        dtype: KernelDType::F16,
        preferred_route: preferred,
        executed_route: executed,
        fallback_reason,
        work_range: range,
        rows_completed: completed,
        scratch_bytes_used: scratch_used,
        scratch_peak_bytes: scratch.peak_bytes(),
        self_test_verified: ctx.self_test_completed,
    })
}

/// Caller-partitioned `f16` matrix-matrix leaf.
#[allow(clippy::too_many_arguments)]
pub fn leaf_matmul_f16(
    ctx: &CpuDispatchContext,
    a: StridedMatrixRef<'_, Float16>,
    b: StridedMatrixRef<'_, Float16>,
    out: &mut [Float16],
    out_row_stride: usize,
    range: WorkRange,
    scratch: &mut CallerScratch,
    cancel: Option<&CancellationToken>,
) -> Result<DispatchReceipt, CpuKernelError> {
    if a.cols() != b.rows() {
        return Err(CpuKernelError::ShapeMismatch {
            reason: "matmul_f16: a.cols() != b.rows()",
        });
    }
    let n = b.cols();
    if out_row_stride < n {
        return Err(CpuKernelError::InvalidLayout {
            reason: "matmul_f16: out_row_stride < b.cols()",
        });
    }
    validate_work_range(range, a.rows())?;
    if out.len() < range.len().saturating_mul(out_row_stride) {
        return Err(CpuKernelError::ShapeMismatch {
            reason: "matmul_f16: out slice smaller than work range * out_row_stride",
        });
    }
    let k = a.cols();
    let (preferred, executed, fallback_reason) = ctx.select_route(
        k,
        SimdRoute::PortableSimdF32x8,
        SimdRoute::PortableSimdF32x4,
    )?;
    let (words, scratch_used) = if executed == SimdRoute::Scalar {
        scratch.reset();
        (&mut [][..], 0usize)
    } else {
        scratch.reserve_f32_pair(k, k)?
    };

    let mut completed = 0usize;
    for (local_r, r) in (range.row_start..range.row_end).enumerate() {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(CpuKernelError::Cancelled {
                rows_completed: completed,
            });
        }
        let out_row = &mut out[local_r * out_row_stride..local_r * out_row_stride + n];
        if executed == SimdRoute::Scalar {
            for (j, slot) in out_row.iter_mut().enumerate() {
                let mut sum = 0.0_f32;
                for c in 0..k {
                    sum += a.get(r, c).to_f32() * b.get(c, j).to_f32();
                }
                *slot = Float16::from_f32(sum);
            }
        } else {
            for (c, slot) in words[..k].iter_mut().enumerate() {
                *slot = a.get(r, c).to_f32().to_bits();
            }
            for (j, slot) in out_row.iter_mut().enumerate() {
                for c in 0..k {
                    words[k + c] = b.get(c, j).to_f32().to_bits();
                }
                *slot = Float16::from_f32(dot_f32_from_words(words, k, executed));
            }
        }
        completed += 1;
    }

    Ok(DispatchReceipt {
        op: KernelOp::MatMul,
        dtype: KernelDType::F16,
        preferred_route: preferred,
        executed_route: executed,
        fallback_reason,
        work_range: range,
        rows_completed: completed,
        scratch_bytes_used: scratch_used,
        scratch_peak_bytes: scratch.peak_bytes(),
        self_test_verified: ctx.self_test_completed,
    })
}

/// Caller-partitioned `bf16` matrix-vector leaf.
pub fn leaf_matvec_bf16(
    ctx: &CpuDispatchContext,
    a: StridedMatrixRef<'_, BFloat16>,
    x: StridedVectorRef<'_, BFloat16>,
    out: &mut [BFloat16],
    range: WorkRange,
    scratch: &mut CallerScratch,
    cancel: Option<&CancellationToken>,
) -> Result<DispatchReceipt, CpuKernelError> {
    if a.cols() != x.len() {
        return Err(CpuKernelError::ShapeMismatch {
            reason: "matvec_bf16: a.cols() != x.len()",
        });
    }
    validate_work_range(range, a.rows())?;
    if out.len() < range.len() {
        return Err(CpuKernelError::ShapeMismatch {
            reason: "matvec_bf16: out slice smaller than work range",
        });
    }
    let k = a.cols();
    let (preferred, executed, fallback_reason) = ctx.select_route(
        k,
        SimdRoute::PortableSimdF32x8,
        SimdRoute::PortableSimdF32x4,
    )?;
    let (words, scratch_used) = if executed == SimdRoute::Scalar {
        scratch.reset();
        (&mut [][..], 0usize)
    } else {
        let (w, used) = scratch.reserve_f32_pair(k, k)?;
        for c in 0..k {
            w[k + c] = x.get(c).to_f32().to_bits();
        }
        (w, used)
    };

    let mut completed = 0usize;
    for (local_r, r) in (range.row_start..range.row_end).enumerate() {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(CpuKernelError::Cancelled {
                rows_completed: completed,
            });
        }
        let acc = if executed == SimdRoute::Scalar {
            let mut sum = 0.0_f32;
            for c in 0..k {
                sum += a.get(r, c).to_f32() * x.get(c).to_f32();
            }
            sum
        } else {
            for (c, slot) in words[..k].iter_mut().enumerate() {
                *slot = a.get(r, c).to_f32().to_bits();
            }
            dot_f32_from_words(words, k, executed)
        };
        out[local_r] = BFloat16::from_f32(acc);
        completed += 1;
    }

    Ok(DispatchReceipt {
        op: KernelOp::MatVec,
        dtype: KernelDType::Bf16,
        preferred_route: preferred,
        executed_route: executed,
        fallback_reason,
        work_range: range,
        rows_completed: completed,
        scratch_bytes_used: scratch_used,
        scratch_peak_bytes: scratch.peak_bytes(),
        self_test_verified: ctx.self_test_completed,
    })
}

/// Caller-partitioned `bf16` matrix-matrix leaf.
#[allow(clippy::too_many_arguments)]
pub fn leaf_matmul_bf16(
    ctx: &CpuDispatchContext,
    a: StridedMatrixRef<'_, BFloat16>,
    b: StridedMatrixRef<'_, BFloat16>,
    out: &mut [BFloat16],
    out_row_stride: usize,
    range: WorkRange,
    scratch: &mut CallerScratch,
    cancel: Option<&CancellationToken>,
) -> Result<DispatchReceipt, CpuKernelError> {
    if a.cols() != b.rows() {
        return Err(CpuKernelError::ShapeMismatch {
            reason: "matmul_bf16: a.cols() != b.rows()",
        });
    }
    let n = b.cols();
    if out_row_stride < n {
        return Err(CpuKernelError::InvalidLayout {
            reason: "matmul_bf16: out_row_stride < b.cols()",
        });
    }
    validate_work_range(range, a.rows())?;
    if out.len() < range.len().saturating_mul(out_row_stride) {
        return Err(CpuKernelError::ShapeMismatch {
            reason: "matmul_bf16: out slice smaller than work range * out_row_stride",
        });
    }
    let k = a.cols();
    let (preferred, executed, fallback_reason) = ctx.select_route(
        k,
        SimdRoute::PortableSimdF32x8,
        SimdRoute::PortableSimdF32x4,
    )?;
    let (words, scratch_used) = if executed == SimdRoute::Scalar {
        scratch.reset();
        (&mut [][..], 0usize)
    } else {
        scratch.reserve_f32_pair(k, k)?
    };

    let mut completed = 0usize;
    for (local_r, r) in (range.row_start..range.row_end).enumerate() {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(CpuKernelError::Cancelled {
                rows_completed: completed,
            });
        }
        let out_row = &mut out[local_r * out_row_stride..local_r * out_row_stride + n];
        if executed == SimdRoute::Scalar {
            for (j, slot) in out_row.iter_mut().enumerate() {
                let mut sum = 0.0_f32;
                for c in 0..k {
                    sum += a.get(r, c).to_f32() * b.get(c, j).to_f32();
                }
                *slot = BFloat16::from_f32(sum);
            }
        } else {
            for (c, slot) in words[..k].iter_mut().enumerate() {
                *slot = a.get(r, c).to_f32().to_bits();
            }
            for (j, slot) in out_row.iter_mut().enumerate() {
                for c in 0..k {
                    words[k + c] = b.get(c, j).to_f32().to_bits();
                }
                *slot = BFloat16::from_f32(dot_f32_from_words(words, k, executed));
            }
        }
        completed += 1;
    }

    Ok(DispatchReceipt {
        op: KernelOp::MatMul,
        dtype: KernelDType::Bf16,
        preferred_route: preferred,
        executed_route: executed,
        fallback_reason,
        work_range: range,
        rows_completed: completed,
        scratch_bytes_used: scratch_used,
        scratch_peak_bytes: scratch.peak_bytes(),
        self_test_verified: ctx.self_test_completed,
    })
}

/// Caller-partitioned `f32` matrix-vector leaf (zero scratch for contiguous
/// inputs; bounded caller scratch for strided inputs).
pub fn leaf_matvec_f32(
    ctx: &CpuDispatchContext,
    a: StridedMatrixRef<'_, f32>,
    x: StridedVectorRef<'_, f32>,
    out: &mut [f32],
    range: WorkRange,
    scratch: &mut CallerScratch,
    cancel: Option<&CancellationToken>,
) -> Result<DispatchReceipt, CpuKernelError> {
    if a.cols() != x.len() {
        return Err(CpuKernelError::ShapeMismatch {
            reason: "matvec_f32: a.cols() != x.len()",
        });
    }
    validate_work_range(range, a.rows())?;
    if out.len() < range.len() {
        return Err(CpuKernelError::ShapeMismatch {
            reason: "matvec_f32: out slice smaller than work range",
        });
    }
    let k = a.cols();
    let (preferred, executed, fallback_reason) = ctx.select_route(
        k,
        SimdRoute::PortableSimdF32x8,
        SimdRoute::PortableSimdF32x4,
    )?;

    let fast_contiguous = a.col_stride == 1 && x.contiguous_slice().is_some();
    let (words, scratch_used) = if executed == SimdRoute::Scalar || fast_contiguous {
        scratch.reset();
        (&mut [][..], 0usize)
    } else {
        let (w, used) = scratch.reserve_f32_pair(k, k)?;
        for c in 0..k {
            w[k + c] = x.get(c).to_bits();
        }
        (w, used)
    };

    let mut completed = 0usize;
    for (local_r, r) in (range.row_start..range.row_end).enumerate() {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(CpuKernelError::Cancelled {
                rows_completed: completed,
            });
        }
        out[local_r] = if executed == SimdRoute::Scalar {
            let mut sum = 0.0_f32;
            for c in 0..k {
                sum += a.get(r, c) * x.get(c);
            }
            sum
        } else if fast_contiguous {
            let row = a.contiguous_row(r).expect("col_stride == 1");
            let xv = x.contiguous_slice().expect("x contiguous");
            dot_f32_by_route(row, xv, executed)
        } else {
            for (c, slot) in words[..k].iter_mut().enumerate() {
                *slot = a.get(r, c).to_bits();
            }
            dot_f32_from_words(words, k, executed)
        };
        completed += 1;
    }

    Ok(DispatchReceipt {
        op: KernelOp::MatVec,
        dtype: KernelDType::F32,
        preferred_route: preferred,
        executed_route: executed,
        fallback_reason,
        work_range: range,
        rows_completed: completed,
        scratch_bytes_used: scratch_used,
        scratch_peak_bytes: scratch.peak_bytes(),
        self_test_verified: ctx.self_test_completed,
    })
}

/// Caller-partitioned `f32` matrix-matrix leaf (packs columns into bounded
/// caller scratch for strided or row-major `B`).
#[allow(clippy::too_many_arguments)]
pub fn leaf_matmul_f32(
    ctx: &CpuDispatchContext,
    a: StridedMatrixRef<'_, f32>,
    b: StridedMatrixRef<'_, f32>,
    out: &mut [f32],
    out_row_stride: usize,
    range: WorkRange,
    scratch: &mut CallerScratch,
    cancel: Option<&CancellationToken>,
) -> Result<DispatchReceipt, CpuKernelError> {
    if a.cols() != b.rows() {
        return Err(CpuKernelError::ShapeMismatch {
            reason: "matmul_f32: a.cols() != b.rows()",
        });
    }
    let n = b.cols();
    if out_row_stride < n {
        return Err(CpuKernelError::InvalidLayout {
            reason: "matmul_f32: out_row_stride < b.cols()",
        });
    }
    validate_work_range(range, a.rows())?;
    if out.len() < range.len().saturating_mul(out_row_stride) {
        return Err(CpuKernelError::ShapeMismatch {
            reason: "matmul_f32: out slice smaller than work range * out_row_stride",
        });
    }
    let k = a.cols();
    let (preferred, executed, fallback_reason) = ctx.select_route(
        k,
        SimdRoute::PortableSimdF32x8,
        SimdRoute::PortableSimdF32x4,
    )?;
    let (words, scratch_used) = if executed == SimdRoute::Scalar {
        scratch.reset();
        (&mut [][..], 0usize)
    } else {
        scratch.reserve_f32_pair(k, k)?
    };

    let mut completed = 0usize;
    for (local_r, r) in (range.row_start..range.row_end).enumerate() {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(CpuKernelError::Cancelled {
                rows_completed: completed,
            });
        }
        let out_row = &mut out[local_r * out_row_stride..local_r * out_row_stride + n];
        if executed == SimdRoute::Scalar {
            for (j, slot) in out_row.iter_mut().enumerate() {
                let mut sum = 0.0_f32;
                for c in 0..k {
                    sum += a.get(r, c) * b.get(c, j);
                }
                *slot = sum;
            }
        } else {
            for (c, slot) in words[..k].iter_mut().enumerate() {
                *slot = a.get(r, c).to_bits();
            }
            for (j, slot) in out_row.iter_mut().enumerate() {
                for c in 0..k {
                    words[k + c] = b.get(c, j).to_bits();
                }
                *slot = dot_f32_from_words(words, k, executed);
            }
        }
        completed += 1;
    }

    Ok(DispatchReceipt {
        op: KernelOp::MatMul,
        dtype: KernelDType::F32,
        preferred_route: preferred,
        executed_route: executed,
        fallback_reason,
        work_range: range,
        rows_completed: completed,
        scratch_bytes_used: scratch_used,
        scratch_peak_bytes: scratch.peak_bytes(),
        self_test_verified: ctx.self_test_completed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_int4_signed_round_trips_all_values_and_odd_tails() {
        let vals: Vec<i8> = (-8..=7).cycle().take(19).collect();
        let packed = pack_int4_signed(&vals, 1, 19).unwrap();
        assert_eq!(packed.len(), 10);
        let view = PackedInt4MatrixRef::contiguous(&packed, 1, 19).unwrap();
        for (c, &expected) in vals.iter().enumerate() {
            assert_eq!(view.get(0, c), expected);
        }
        // Reject out-of-range int4 values cleanly.
        assert!(matches!(
            pack_int4_signed(&[8], 1, 1),
            Err(CpuKernelError::InvalidInt4Value { index: 0, value: 8 })
        ));
        assert!(matches!(
            pack_int4_signed(&[-9], 1, 1),
            Err(CpuKernelError::InvalidInt4Value {
                index: 0,
                value: -9
            })
        ));
    }

    #[test]
    fn self_test_passes_on_host_and_reports_inventory() {
        let inv = cpu_profile_inventory();
        assert!(inv.unsafe_code_forbidden_in_profile);
        assert!(inv.wide_simd_enabled);
        assert_eq!(inv.rayon_linked, cfg!(feature = "global-pool"));
        assert_eq!(inv.matrixmultiply_linked, cfg!(feature = "global-pool"));

        let mut ctx = CpuDispatchContext::detect_host(FallbackPolicy::FallbackToScalar);
        let report = ctx.run_self_test();
        assert!(report.all_enabled_routes_passed);
        assert!(report.excluded_routes.is_empty());
    }
}
