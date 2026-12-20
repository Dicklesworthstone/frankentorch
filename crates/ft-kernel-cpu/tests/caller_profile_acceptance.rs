#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

use ft_core::shared_inference::CancellationToken;
use ft_core::{BFloat16, Float16};
use ft_kernel_cpu::caller_profile::{
    CallerScratch, CpuDispatchContext, CpuFeature, CpuFeatureSet, CpuKernelError, DispatchReceipt,
    FallbackPolicy, FallbackReason, KernelDType, KernelOp, PackedInt4MatrixRef,
    RouteSelfTestStatus, SelfTestFaultInjection, SimdRoute, StridedMatrixRef, StridedVectorRef,
    WorkRange, cpu_profile_inventory, current_process_memory_kib, current_process_thread_count,
    leaf_matmul_bf16, leaf_matmul_f16, leaf_matmul_f32, leaf_matmul_i4, leaf_matmul_i8,
    leaf_matvec_bf16, leaf_matvec_f16, leaf_matvec_f32, leaf_matvec_i4, leaf_matvec_i8,
    pack_int4_signed, pack_int4_signed_strided, scalar_oracle_matmul_bf16,
    scalar_oracle_matmul_f16, scalar_oracle_matmul_f32, scalar_oracle_matmul_i4,
    scalar_oracle_matmul_i8, scalar_oracle_matvec_bf16, scalar_oracle_matvec_f16,
    scalar_oracle_matvec_f32, scalar_oracle_matvec_i4, scalar_oracle_matvec_i8,
};

fn build_strided_storage<T: Copy + Default>(
    logical: &[T],
    rows: usize,
    cols: usize,
    row_stride: usize,
    col_stride: usize,
    offset: usize,
    sentinel: T,
) -> Vec<T> {
    let total =
        offset + (rows.saturating_sub(1)) * row_stride + (cols.saturating_sub(1)) * col_stride + 1;
    let mut buf = vec![sentinel; total + 5];
    for r in 0..rows {
        for c in 0..cols {
            buf[offset + r * row_stride + c * col_stride] = logical[r * cols + c];
        }
    }
    buf
}

fn build_strided_vec<T: Copy + Default>(
    logical: &[T],
    stride: usize,
    offset: usize,
    sentinel: T,
) -> Vec<T> {
    let total = offset + logical.len().saturating_sub(1) * stride + 1;
    let mut buf = vec![sentinel; total + 3];
    for (i, &v) in logical.iter().enumerate() {
        buf[offset + i * stride] = v;
    }
    buf
}

fn synthetic_all_features() -> CpuFeatureSet {
    CpuFeatureSet::none()
        .with_enabled(CpuFeatureSet::wide_256_gate_feature())
        .with_enabled(CpuFeatureSet::wide_128_gate_feature())
}

fn assert_f32_close(label: &str, got: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        let diff = (g - e).abs();
        assert!(
            diff <= tol,
            "{label}[{i}]: got={g} expected={e} diff={diff} > tol={tol}"
        );
    }
}

fn assert_f16_close(label: &str, got: &[Float16], expected: &[Float16], tol: f32) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        let diff = (g.to_f32() - e.to_f32()).abs();
        assert!(
            diff <= tol,
            "{label}[{i}]: got={} expected={} diff={diff} > tol={tol}",
            g.to_f32(),
            e.to_f32()
        );
    }
}

fn assert_bf16_close(label: &str, got: &[BFloat16], expected: &[BFloat16], tol: f32) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        let diff = (g.to_f32() - e.to_f32()).abs();
        assert!(
            diff <= tol,
            "{label}[{i}]: got={} expected={} diff={diff} > tol={tol}",
            g.to_f32(),
            e.to_f32()
        );
    }
}

/// Acceptance criterion 1:
/// Exercise `int8`, `int4`, `f16`, `bf16`, and `f32` matrix-vector and
/// matrix-matrix operations (including odd tails and strided layouts) against
/// scalar oracles, requiring exact integer results and verifying floating-point
/// parity across wide SIMD, narrow SIMD, scalar, and caller-partitioned ranges.
#[test]
fn all_five_dtypes_matvec_and_matmul_odd_tails_and_strided_match_scalar_oracle() {
    // Odd dimensions across every axis: m=7, k=19 (2*8+3, 4*4+3), n=5.
    let m = 7usize;
    let k = 19usize;
    let n = 5usize;

    // 1. int8 logical inputs spanning full signed extremes (-128..=127).
    let a_i8_log: Vec<i8> = (0..m * k)
        .map(|i| (((i as i32 * 37 + 11) % 255) - 127) as i8)
        .collect();
    let x_i8_log: Vec<i8> = (0..k)
        .map(|i| (((i as i32 * 29 + 5) % 255) - 127) as i8)
        .collect();
    let b_i8_log: Vec<i8> = (0..k * n)
        .map(|i| (((i as i32 * 19 + 3) % 255) - 127) as i8)
        .collect();

    // 2. int4 logical inputs spanning full signed 4-bit range [-8, 7].
    let a_i4_log: Vec<i8> = (0..m * k)
        .map(|i| (((i as i32 * 5 + 3) % 16) - 8) as i8)
        .collect();

    // 3. f32 / f16 / bf16 logical inputs with fractional, negative, and odd-tail values.
    let a_f32_log: Vec<f32> = (0..m * k)
        .map(|i| (((i as i32 * 13 + 7) % 23) - 11) as f32 * 0.125)
        .collect();
    let x_f32_log: Vec<f32> = (0..k)
        .map(|i| (((i as i32 * 7 + 2) % 19) - 9) as f32 * 0.25)
        .collect();
    let b_f32_log: Vec<f32> = (0..k * n)
        .map(|i| (((i as i32 * 11 + 1) % 17) - 8) as f32 * 0.25)
        .collect();

    let a_f16_log: Vec<Float16> = a_f32_log.iter().map(|&v| Float16::from_f32(v)).collect();
    let x_f16_log: Vec<Float16> = x_f32_log.iter().map(|&v| Float16::from_f32(v)).collect();
    let b_f16_log: Vec<Float16> = b_f32_log.iter().map(|&v| Float16::from_f32(v)).collect();

    let a_bf16_log: Vec<BFloat16> = a_f32_log.iter().map(|&v| BFloat16::from_f32(v)).collect();
    let x_bf16_log: Vec<BFloat16> = x_f32_log.iter().map(|&v| BFloat16::from_f32(v)).collect();
    let b_bf16_log: Vec<BFloat16> = b_f32_log.iter().map(|&v| BFloat16::from_f32(v)).collect();

    // Build non-contiguous strided views (col_stride=2, padded row_stride, non-zero offset)
    // with poison sentinels in unused slots so any out-of-stride bug immediately fails!
    let a_i8_strided_buf = build_strided_storage(&a_i8_log, m, k, k * 2 + 5, 2, 3, i8::MIN);
    let x_i8_strided_buf = build_strided_vec(&x_i8_log, 3, 2, i8::MAX);
    let b_i8_strided_buf = build_strided_storage(&b_i8_log, k, n, n * 2 + 3, 2, 4, i8::MIN);

    let a_i4_contig_bytes = pack_int4_signed(&a_i4_log, m, k).unwrap();
    let a_i4_strided_bytes =
        pack_int4_signed_strided(&a_i4_log, m, k, k.div_ceil(2) + 5, 3).unwrap();

    let a_f16_strided_buf =
        build_strided_storage(&a_f16_log, m, k, k * 2 + 5, 2, 3, Float16::from_f32(999.0));
    let x_f16_strided_buf = build_strided_vec(&x_f16_log, 3, 2, Float16::from_f32(-999.0));
    let b_f16_strided_buf =
        build_strided_storage(&b_f16_log, k, n, n * 2 + 3, 2, 4, Float16::from_f32(777.0));

    let a_bf16_strided_buf = build_strided_storage(
        &a_bf16_log,
        m,
        k,
        k * 2 + 5,
        2,
        3,
        BFloat16::from_f32(999.0),
    );
    let x_bf16_strided_buf = build_strided_vec(&x_bf16_log, 3, 2, BFloat16::from_f32(-999.0));
    let b_bf16_strided_buf = build_strided_storage(
        &b_bf16_log,
        k,
        n,
        n * 2 + 3,
        2,
        4,
        BFloat16::from_f32(777.0),
    );

    let a_f32_strided_buf = build_strided_storage(&a_f32_log, m, k, k * 2 + 5, 2, 3, 9999.0);
    let x_f32_strided_buf = build_strided_vec(&x_f32_log, 3, 2, -9999.0);
    let b_f32_strided_buf = build_strided_storage(&b_f32_log, k, n, n * 2 + 3, 2, 4, 7777.0);

    // Scalar oracle ground truths (computed on contiguous views).
    let exp_mv_i8 = scalar_oracle_matvec_i8(
        StridedMatrixRef::contiguous(&a_i8_log, m, k).unwrap(),
        StridedVectorRef::contiguous(&x_i8_log),
    );
    let exp_mm_i8 = scalar_oracle_matmul_i8(
        StridedMatrixRef::contiguous(&a_i8_log, m, k).unwrap(),
        StridedMatrixRef::contiguous(&b_i8_log, k, n).unwrap(),
    );
    let exp_mv_i4 = scalar_oracle_matvec_i4(
        PackedInt4MatrixRef::contiguous(&a_i4_contig_bytes, m, k).unwrap(),
        StridedVectorRef::contiguous(&x_i8_log),
    );
    let exp_mm_i4 = scalar_oracle_matmul_i4(
        PackedInt4MatrixRef::contiguous(&a_i4_contig_bytes, m, k).unwrap(),
        StridedMatrixRef::contiguous(&b_i8_log, k, n).unwrap(),
    );
    let exp_mv_f16 = scalar_oracle_matvec_f16(
        StridedMatrixRef::contiguous(&a_f16_log, m, k).unwrap(),
        StridedVectorRef::contiguous(&x_f16_log),
    );
    let exp_mm_f16 = scalar_oracle_matmul_f16(
        StridedMatrixRef::contiguous(&a_f16_log, m, k).unwrap(),
        StridedMatrixRef::contiguous(&b_f16_log, k, n).unwrap(),
    );
    let exp_mv_bf16 = scalar_oracle_matvec_bf16(
        StridedMatrixRef::contiguous(&a_bf16_log, m, k).unwrap(),
        StridedVectorRef::contiguous(&x_bf16_log),
    );
    let exp_mm_bf16 = scalar_oracle_matmul_bf16(
        StridedMatrixRef::contiguous(&a_bf16_log, m, k).unwrap(),
        StridedMatrixRef::contiguous(&b_bf16_log, k, n).unwrap(),
    );
    let exp_mv_f32 = scalar_oracle_matvec_f32(
        StridedMatrixRef::contiguous(&a_f32_log, m, k).unwrap(),
        StridedVectorRef::contiguous(&x_f32_log),
    );
    let exp_mm_f32 = scalar_oracle_matmul_f32(
        StridedMatrixRef::contiguous(&a_f32_log, m, k).unwrap(),
        StridedMatrixRef::contiguous(&b_f32_log, k, n).unwrap(),
    );

    // Prepare 3 dispatch contexts: Wide (256-bit), Narrow (128-bit or scalar on aarch64), Scalar.
    let mut ctx_wide = CpuDispatchContext::with_features(
        synthetic_all_features(),
        FallbackPolicy::FallbackToScalar,
    )
    .require_self_test(true);
    let st_wide = ctx_wide.run_self_test();
    assert!(st_wide.all_enabled_routes_passed);

    let mut ctx_narrow = CpuDispatchContext::with_features(
        synthetic_all_features().with_disabled(CpuFeatureSet::wide_256_gate_feature()),
        FallbackPolicy::FallbackToScalar,
    )
    .require_self_test(true);
    let st_narrow = ctx_narrow.run_self_test();
    assert!(st_narrow.all_enabled_routes_passed);

    let mut ctx_scalar = CpuDispatchContext::with_features(
        synthetic_all_features(),
        FallbackPolicy::FallbackToScalar,
    )
    .force_scalar();
    let _ = ctx_scalar.run_self_test();

    let contexts: [(&str, &CpuDispatchContext, SimdRoute, SimdRoute); 3] = [
        (
            "wide",
            &ctx_wide,
            SimdRoute::PortableSimdI32x8,
            SimdRoute::PortableSimdF32x8,
        ),
        (
            "narrow",
            &ctx_narrow,
            if CpuFeatureSet::wide_256_gate_feature() == CpuFeatureSet::wide_128_gate_feature() {
                SimdRoute::Scalar
            } else {
                SimdRoute::PortableSimdI32x4
            },
            if CpuFeatureSet::wide_256_gate_feature() == CpuFeatureSet::wide_128_gate_feature() {
                SimdRoute::Scalar
            } else {
                SimdRoute::PortableSimdF32x4
            },
        ),
        ("scalar", &ctx_scalar, SimdRoute::Scalar, SimdRoute::Scalar),
    ];

    let mut scratch = CallerScratch::new(4096);
    let out_stride = n + 2; // Padded output row stride

    for (ctx_name, ctx, expected_i32_route, expected_f32_route) in contexts {
        for strided in [false, true] {
            let layout_name = if strided { "strided" } else { "contiguous" };

            // --- INT8 matvec & matmul (exact i32 equality) ---
            let a_i8 = if strided {
                StridedMatrixRef::strided(&a_i8_strided_buf, m, k, k * 2 + 5, 2, 3).unwrap()
            } else {
                StridedMatrixRef::contiguous(&a_i8_log, m, k).unwrap()
            };
            let x_i8 = if strided {
                StridedVectorRef::strided(&x_i8_strided_buf, k, 3, 2).unwrap()
            } else {
                StridedVectorRef::contiguous(&x_i8_log)
            };
            let b_i8 = if strided {
                StridedMatrixRef::strided(&b_i8_strided_buf, k, n, n * 2 + 3, 2, 4).unwrap()
            } else {
                StridedMatrixRef::contiguous(&b_i8_log, k, n).unwrap()
            };

            let mut out_mv_i8 = vec![0i32; m];
            let r_mv_i8 = leaf_matvec_i8(
                ctx,
                a_i8,
                x_i8,
                &mut out_mv_i8,
                WorkRange::all(m),
                &mut scratch,
                None,
            )
            .unwrap();
            assert_eq!(out_mv_i8, exp_mv_i8, "{ctx_name}/{layout_name} matvec_i8");
            assert_eq!(r_mv_i8.op, KernelOp::MatVec);
            assert_eq!(r_mv_i8.dtype, KernelDType::Int8);
            assert_eq!(r_mv_i8.executed_route, expected_i32_route);
            assert_eq!(r_mv_i8.rows_completed, m);
            assert!(r_mv_i8.self_test_verified);

            // Partition matmul across 3 uneven ranges (m=7 -> 3, 2, 2) with padded output stride.
            let mut out_mm_i8_padded = vec![i32::MIN; m * out_stride];
            for part in WorkRange::partition(m, 3) {
                let slice_start = part.row_start * out_stride;
                let slice_end = part.row_end * out_stride;
                let rec = leaf_matmul_i8(
                    ctx,
                    a_i8,
                    b_i8,
                    &mut out_mm_i8_padded[slice_start..slice_end],
                    out_stride,
                    part,
                    &mut scratch,
                    None,
                )
                .unwrap();
                assert_eq!(rec.executed_route, expected_i32_route);
                assert_eq!(rec.rows_completed, part.len());
            }
            for r in 0..m {
                assert_eq!(
                    &out_mm_i8_padded[r * out_stride..r * out_stride + n],
                    &exp_mm_i8[r * n..(r + 1) * n],
                    "{ctx_name}/{layout_name} matmul_i8 row {r}"
                );
            }

            // --- INT4 matvec & matmul (exact i32 equality, odd k=19 nibbles) ---
            let a_i4 = if strided {
                PackedInt4MatrixRef::strided(&a_i4_strided_bytes, m, k, k.div_ceil(2) + 5, 3)
                    .unwrap()
            } else {
                PackedInt4MatrixRef::contiguous(&a_i4_contig_bytes, m, k).unwrap()
            };
            let mut out_mv_i4 = vec![0i32; m];
            let r_mv_i4 = leaf_matvec_i4(
                ctx,
                a_i4,
                x_i8,
                &mut out_mv_i4,
                WorkRange::all(m),
                &mut scratch,
                None,
            )
            .unwrap();
            assert_eq!(out_mv_i4, exp_mv_i4, "{ctx_name}/{layout_name} matvec_i4");
            assert_eq!(r_mv_i4.dtype, KernelDType::Int4);
            assert_eq!(r_mv_i4.executed_route, expected_i32_route);

            let mut out_mm_i4 = vec![0i32; m * n];
            for part in WorkRange::partition(m, 3) {
                let rec = leaf_matmul_i4(
                    ctx,
                    a_i4,
                    b_i8,
                    &mut out_mm_i4[part.row_start * n..part.row_end * n],
                    n,
                    part,
                    &mut scratch,
                    None,
                )
                .unwrap();
                assert_eq!(rec.executed_route, expected_i32_route);
            }
            assert_eq!(out_mm_i4, exp_mm_i4, "{ctx_name}/{layout_name} matmul_i4");

            // --- F16 matvec & matmul ---
            let a_f16 = if strided {
                StridedMatrixRef::strided(&a_f16_strided_buf, m, k, k * 2 + 5, 2, 3).unwrap()
            } else {
                StridedMatrixRef::contiguous(&a_f16_log, m, k).unwrap()
            };
            let x_f16 = if strided {
                StridedVectorRef::strided(&x_f16_strided_buf, k, 3, 2).unwrap()
            } else {
                StridedVectorRef::contiguous(&x_f16_log)
            };
            let b_f16 = if strided {
                StridedMatrixRef::strided(&b_f16_strided_buf, k, n, n * 2 + 3, 2, 4).unwrap()
            } else {
                StridedMatrixRef::contiguous(&b_f16_log, k, n).unwrap()
            };
            let mut out_mv_f16 = vec![Float16::ZERO; m];
            let r_mv_f16 = leaf_matvec_f16(
                ctx,
                a_f16,
                x_f16,
                &mut out_mv_f16,
                WorkRange::all(m),
                &mut scratch,
                None,
            )
            .unwrap();
            assert_f16_close(
                &format!("{ctx_name}/{layout_name} matvec_f16"),
                &out_mv_f16,
                &exp_mv_f16,
                1e-3,
            );
            assert_eq!(r_mv_f16.dtype, KernelDType::F16);
            assert_eq!(r_mv_f16.executed_route, expected_f32_route);

            let mut out_mm_f16 = vec![Float16::ZERO; m * n];
            let r_mm_f16 = leaf_matmul_f16(
                ctx,
                a_f16,
                b_f16,
                &mut out_mm_f16,
                n,
                WorkRange::all(m),
                &mut scratch,
                None,
            )
            .unwrap();
            assert_f16_close(
                &format!("{ctx_name}/{layout_name} matmul_f16"),
                &out_mm_f16,
                &exp_mm_f16,
                1e-3,
            );
            assert_eq!(r_mm_f16.executed_route, expected_f32_route);

            // --- BF16 matvec & matmul ---
            let a_bf16 = if strided {
                StridedMatrixRef::strided(&a_bf16_strided_buf, m, k, k * 2 + 5, 2, 3).unwrap()
            } else {
                StridedMatrixRef::contiguous(&a_bf16_log, m, k).unwrap()
            };
            let x_bf16 = if strided {
                StridedVectorRef::strided(&x_bf16_strided_buf, k, 3, 2).unwrap()
            } else {
                StridedVectorRef::contiguous(&x_bf16_log)
            };
            let b_bf16 = if strided {
                StridedMatrixRef::strided(&b_bf16_strided_buf, k, n, n * 2 + 3, 2, 4).unwrap()
            } else {
                StridedMatrixRef::contiguous(&b_bf16_log, k, n).unwrap()
            };
            let mut out_mv_bf16 = vec![BFloat16::ZERO; m];
            let r_mv_bf16 = leaf_matvec_bf16(
                ctx,
                a_bf16,
                x_bf16,
                &mut out_mv_bf16,
                WorkRange::all(m),
                &mut scratch,
                None,
            )
            .unwrap();
            assert_bf16_close(
                &format!("{ctx_name}/{layout_name} matvec_bf16"),
                &out_mv_bf16,
                &exp_mv_bf16,
                1e-2,
            );
            assert_eq!(r_mv_bf16.dtype, KernelDType::Bf16);
            assert_eq!(r_mv_bf16.executed_route, expected_f32_route);

            let mut out_mm_bf16 = vec![BFloat16::ZERO; m * n];
            let r_mm_bf16 = leaf_matmul_bf16(
                ctx,
                a_bf16,
                b_bf16,
                &mut out_mm_bf16,
                n,
                WorkRange::all(m),
                &mut scratch,
                None,
            )
            .unwrap();
            assert_bf16_close(
                &format!("{ctx_name}/{layout_name} matmul_bf16"),
                &out_mm_bf16,
                &exp_mm_bf16,
                1e-2,
            );
            assert_eq!(r_mm_bf16.executed_route, expected_f32_route);

            // --- F32 matvec & matmul ---
            let a_f32 = if strided {
                StridedMatrixRef::strided(&a_f32_strided_buf, m, k, k * 2 + 5, 2, 3).unwrap()
            } else {
                StridedMatrixRef::contiguous(&a_f32_log, m, k).unwrap()
            };
            let x_f32 = if strided {
                StridedVectorRef::strided(&x_f32_strided_buf, k, 3, 2).unwrap()
            } else {
                StridedVectorRef::contiguous(&x_f32_log)
            };
            let b_f32 = if strided {
                StridedMatrixRef::strided(&b_f32_strided_buf, k, n, n * 2 + 3, 2, 4).unwrap()
            } else {
                StridedMatrixRef::contiguous(&b_f32_log, k, n).unwrap()
            };
            let mut out_mv_f32 = vec![0.0_f32; m];
            let r_mv_f32 = leaf_matvec_f32(
                ctx,
                a_f32,
                x_f32,
                &mut out_mv_f32,
                WorkRange::all(m),
                &mut scratch,
                None,
            )
            .unwrap();
            assert_f32_close(
                &format!("{ctx_name}/{layout_name} matvec_f32"),
                &out_mv_f32,
                &exp_mv_f32,
                1e-5,
            );
            assert_eq!(r_mv_f32.dtype, KernelDType::F32);
            assert_eq!(r_mv_f32.executed_route, expected_f32_route);
            if !strided && expected_f32_route != SimdRoute::Scalar {
                assert_eq!(r_mv_f32.scratch_bytes_used, 0);
            }

            let mut out_mm_f32 = vec![0.0_f32; m * n];
            let r_mm_f32 = leaf_matmul_f32(
                ctx,
                a_f32,
                b_f32,
                &mut out_mm_f32,
                n,
                WorkRange::all(m),
                &mut scratch,
                None,
            )
            .unwrap();
            assert_f32_close(
                &format!("{ctx_name}/{layout_name} matmul_f32"),
                &out_mm_f32,
                &exp_mm_f32,
                1e-5,
            );
            assert_eq!(r_mm_f32.executed_route, expected_f32_route);
        }
    }

    // Also test short odd k=3 (< 4 lanes): must transparently report LayoutTooSmallForSimd
    // and execute Scalar cleanly while matching the oracle.
    let a_small = [1.5_f32, -2.0, 0.5, 3.0, 1.0, -4.0];
    let x_small = [2.0_f32, -1.0, 4.0];
    let mut y_small = [0.0_f32; 2];
    let rec_small = leaf_matvec_f32(
        &ctx_wide,
        StridedMatrixRef::contiguous(&a_small, 2, 3).unwrap(),
        StridedVectorRef::contiguous(&x_small),
        &mut y_small,
        WorkRange::all(2),
        &mut scratch,
        None,
    )
    .unwrap();
    assert_eq!(rec_small.preferred_route, SimdRoute::PortableSimdF32x8);
    assert_eq!(rec_small.executed_route, SimdRoute::Scalar);
    assert_eq!(
        rec_small.fallback_reason,
        FallbackReason::LayoutTooSmallForSimd { k: 3, min_lanes: 8 }
    );
    assert_eq!(y_small, [7.0, -11.0]);
}

/// Acceptance criterion 2:
/// Disable a CPU feature and force a self-test mismatch in a test fixture;
/// verify that the failing/disabled route is excluded and that the scalar
/// fallback or typed refusal is explicitly observed in dispatch telemetry.
#[test]
fn disabled_cpu_feature_and_forced_self_test_mismatch_are_excluded_and_observable() {
    let m = 4usize;
    let k = 19usize;
    let a_f32: Vec<f32> = (0..m * k)
        .map(|i| ((i as i32 % 11) - 5) as f32 * 0.25)
        .collect();
    let x_f32: Vec<f32> = (0..k).map(|i| ((i as i32 % 7) - 3) as f32 * 0.5).collect();
    let exp_f32 = scalar_oracle_matvec_f32(
        StridedMatrixRef::contiguous(&a_f32, m, k).unwrap(),
        StridedVectorRef::contiguous(&x_f32),
    );

    let a_i8: Vec<i8> = (0..m * k)
        .map(|i| ((i as i32 * 17) % 121 - 60) as i8)
        .collect();
    let x_i8: Vec<i8> = (0..k).map(|i| ((i as i32 * 11) % 31 - 15) as i8).collect();
    let exp_i8 = scalar_oracle_matvec_i8(
        StridedMatrixRef::contiguous(&a_i8, m, k).unwrap(),
        StridedVectorRef::contiguous(&x_i8),
    );

    let mut scratch = CallerScratch::new(2048);

    // 2a. Require self-test before running it -> FallbackToScalar falls back with SelfTestNotRun;
    // RefuseOnFallback returns typed CpuKernelError::RouteRefused.
    let ctx_untested_fb = CpuDispatchContext::with_features(
        synthetic_all_features(),
        FallbackPolicy::FallbackToScalar,
    )
    .require_self_test(true);
    let mut out_f32 = vec![0.0_f32; m];
    let rec_untested = leaf_matvec_f32(
        &ctx_untested_fb,
        StridedMatrixRef::contiguous(&a_f32, m, k).unwrap(),
        StridedVectorRef::contiguous(&x_f32),
        &mut out_f32,
        WorkRange::all(m),
        &mut scratch,
        None,
    )
    .unwrap();
    assert_eq!(rec_untested.executed_route, SimdRoute::Scalar);
    assert_eq!(rec_untested.fallback_reason, FallbackReason::SelfTestNotRun);
    assert!(!rec_untested.self_test_verified);
    assert_eq!(out_f32, exp_f32);

    let ctx_untested_refuse = CpuDispatchContext::with_features(
        synthetic_all_features(),
        FallbackPolicy::RefuseOnFallback,
    )
    .require_self_test(true);
    let err_untested = leaf_matvec_f32(
        &ctx_untested_refuse,
        StridedMatrixRef::contiguous(&a_f32, m, k).unwrap(),
        StridedVectorRef::contiguous(&x_f32),
        &mut out_f32,
        WorkRange::all(m),
        &mut scratch,
        None,
    )
    .unwrap_err();
    assert_eq!(
        err_untested,
        CpuKernelError::RouteRefused {
            requested: SimdRoute::PortableSimdF32x8,
            reason: FallbackReason::SelfTestNotRun,
        }
    );

    // 2b. Disable the 256-bit CPU feature:
    // - FallbackToScalar reports FeatureDisabled(wide_256_gate_feature) and steps down.
    // - RefuseOnFallback returns typed RouteRefused.
    let disabled_feat: CpuFeature = CpuFeatureSet::wide_256_gate_feature();
    let features_no_256 = synthetic_all_features().with_disabled(disabled_feat);
    let mut ctx_no_256_fb = CpuDispatchContext::with_features(
        features_no_256.clone(),
        FallbackPolicy::FallbackToScalar,
    );
    let rep_no_256 = ctx_no_256_fb.run_self_test();
    assert!(rep_no_256.all_enabled_routes_passed);
    assert!(rep_no_256.route_results.iter().any(|(r, st)| {
        *r == SimdRoute::PortableSimdF32x8
            && *st == RouteSelfTestStatus::SkippedFeatureUnavailable(disabled_feat)
    }));

    let rec_no_256 = leaf_matvec_f32(
        &ctx_no_256_fb,
        StridedMatrixRef::contiguous(&a_f32, m, k).unwrap(),
        StridedVectorRef::contiguous(&x_f32),
        &mut out_f32,
        WorkRange::all(m),
        &mut scratch,
        None,
    )
    .unwrap();
    assert_eq!(rec_no_256.preferred_route, SimdRoute::PortableSimdF32x8);
    assert_ne!(rec_no_256.executed_route, SimdRoute::PortableSimdF32x8);
    assert_eq!(
        rec_no_256.fallback_reason,
        FallbackReason::FeatureDisabled(disabled_feat)
    );
    assert_f32_close("disabled_256", &out_f32, &exp_f32, 1e-5);

    let mut ctx_no_256_refuse =
        CpuDispatchContext::with_features(features_no_256, FallbackPolicy::RefuseOnFallback);
    let _ = ctx_no_256_refuse.run_self_test();
    let err_no_256 = leaf_matvec_f32(
        &ctx_no_256_refuse,
        StridedMatrixRef::contiguous(&a_f32, m, k).unwrap(),
        StridedVectorRef::contiguous(&x_f32),
        &mut out_f32,
        WorkRange::all(m),
        &mut scratch,
        None,
    )
    .unwrap_err();
    assert_eq!(
        err_no_256,
        CpuKernelError::RouteRefused {
            requested: SimdRoute::PortableSimdF32x8,
            reason: FallbackReason::FeatureDisabled(disabled_feat),
        }
    );

    // Disable ALL SIMD features -> explicit scalar fallback observed.
    let mut ctx_none =
        CpuDispatchContext::with_features(CpuFeatureSet::none(), FallbackPolicy::FallbackToScalar);
    let _ = ctx_none.run_self_test();
    let rec_none = leaf_matvec_f32(
        &ctx_none,
        StridedMatrixRef::contiguous(&a_f32, m, k).unwrap(),
        StridedVectorRef::contiguous(&x_f32),
        &mut out_f32,
        WorkRange::all(m),
        &mut scratch,
        None,
    )
    .unwrap();
    assert_eq!(rec_none.executed_route, SimdRoute::Scalar);
    assert_eq!(
        rec_none.fallback_reason,
        FallbackReason::FeatureDisabled(disabled_feat)
    );
    assert_eq!(out_f32, exp_f32);

    // 2c. Force a self-test mismatch on PortableSimdF32x8:
    // - Route is excluded from dispatch table.
    // - FallbackToScalar executes Scalar with FallbackReason::SelfTestFailed.
    // - RefuseOnFallback returns typed CpuKernelError::RouteRefused.
    let mut ctx_fault_f32_fb = CpuDispatchContext::with_features(
        synthetic_all_features(),
        FallbackPolicy::FallbackToScalar,
    );
    let rep_fault_f32 =
        ctx_fault_f32_fb.run_self_test_with_fault(SelfTestFaultInjection::CorruptRouteOutput {
            route: SimdRoute::PortableSimdF32x8,
            bit_xor: 1,
        });
    assert!(!rep_fault_f32.all_enabled_routes_passed);
    assert_eq!(
        rep_fault_f32.excluded_routes,
        vec![SimdRoute::PortableSimdF32x8]
    );
    assert!(ctx_fault_f32_fb.is_route_excluded(SimdRoute::PortableSimdF32x8));
    assert!(
        ctx_fault_f32_fb
            .exclusion_reason(SimdRoute::PortableSimdF32x8)
            .is_some_and(|s| s.contains("mismatch"))
    );

    let rec_fault_f32 = leaf_matvec_f32(
        &ctx_fault_f32_fb,
        StridedMatrixRef::contiguous(&a_f32, m, k).unwrap(),
        StridedVectorRef::contiguous(&x_f32),
        &mut out_f32,
        WorkRange::all(m),
        &mut scratch,
        None,
    )
    .unwrap();
    assert_eq!(rec_fault_f32.preferred_route, SimdRoute::PortableSimdF32x8);
    assert_eq!(rec_fault_f32.executed_route, SimdRoute::Scalar);
    assert!(matches!(
        rec_fault_f32.fallback_reason,
        FallbackReason::SelfTestFailed {
            route: SimdRoute::PortableSimdF32x8,
            ..
        }
    ));
    assert_eq!(out_f32, exp_f32);

    let mut ctx_fault_f32_refuse = CpuDispatchContext::with_features(
        synthetic_all_features(),
        FallbackPolicy::RefuseOnFallback,
    );
    let _ =
        ctx_fault_f32_refuse.run_self_test_with_fault(SelfTestFaultInjection::CorruptRouteOutput {
            route: SimdRoute::PortableSimdF32x8,
            bit_xor: 1,
        });
    let err_fault_f32 = leaf_matvec_f32(
        &ctx_fault_f32_refuse,
        StridedMatrixRef::contiguous(&a_f32, m, k).unwrap(),
        StridedVectorRef::contiguous(&x_f32),
        &mut out_f32,
        WorkRange::all(m),
        &mut scratch,
        None,
    )
    .unwrap_err();
    assert!(matches!(
        err_fault_f32,
        CpuKernelError::RouteRefused {
            requested: SimdRoute::PortableSimdF32x8,
            reason: FallbackReason::SelfTestFailed {
                route: SimdRoute::PortableSimdF32x8,
                ..
            }
        }
    ));

    // 2d. Force a self-test mismatch on PortableSimdI32x8 -> excluded for int8/int4 too!
    let mut ctx_fault_i32 = CpuDispatchContext::with_features(
        synthetic_all_features(),
        FallbackPolicy::FallbackToScalar,
    );
    let rep_fault_i32 =
        ctx_fault_i32.run_self_test_with_fault(SelfTestFaultInjection::CorruptRouteOutput {
            route: SimdRoute::PortableSimdI32x8,
            bit_xor: 1,
        });
    assert!(!rep_fault_i32.all_enabled_routes_passed);
    assert_eq!(
        rep_fault_i32.excluded_routes,
        vec![SimdRoute::PortableSimdI32x8]
    );
    assert!(ctx_fault_i32.is_route_excluded(SimdRoute::PortableSimdI32x8));

    let mut out_i8 = vec![0i32; m];
    let rec_fault_i8 = leaf_matvec_i8(
        &ctx_fault_i32,
        StridedMatrixRef::contiguous(&a_i8, m, k).unwrap(),
        StridedVectorRef::contiguous(&x_i8),
        &mut out_i8,
        WorkRange::all(m),
        &mut scratch,
        None,
    )
    .unwrap();
    assert_eq!(rec_fault_i8.preferred_route, SimdRoute::PortableSimdI32x8);
    assert_eq!(rec_fault_i8.executed_route, SimdRoute::Scalar);
    assert!(matches!(
        rec_fault_i8.fallback_reason,
        FallbackReason::SelfTestFailed {
            route: SimdRoute::PortableSimdI32x8,
            ..
        }
    ));
    assert_eq!(out_i8, exp_i8);
}

/// Acceptance criterion 3:
/// Run competing models with fixed caller-owned worker grants, cancellation at a
/// barrier, and bounded caller scratch; measure actual OS thread creation and
/// peak scratch bytes, proving the isolated profile spawns ZERO hidden global
/// pool threads.
#[test]
fn competing_models_fixed_workers_barrier_cancellation_bounded_scratch_zero_hidden_threads() {
    let inv = cpu_profile_inventory();
    assert!(inv.unsafe_code_forbidden_in_profile);
    assert!(!inv.arch_specific_dependencies.is_empty());
    #[cfg(not(feature = "global-pool"))]
    {
        assert!(!inv.global_pool_compiled);
        assert!(!inv.rayon_linked);
        assert!(!inv.matrixmultiply_linked);
    }

    // Measure OS threads and memory before running self-test & serial leaf kernels.
    let threads_before_serial = current_process_thread_count();
    let mem_before = current_process_memory_kib();

    let mut ctx =
        CpuDispatchContext::detect_host(FallbackPolicy::FallbackToScalar).require_self_test(true);
    let report = ctx.run_self_test();
    assert!(report.all_enabled_routes_passed);

    // Verify bounded scratch budget refusal when ceiling is too small.
    let k_budget = 32usize;
    let mut tiny_scratch = CallerScratch::new(16);
    let dummy_a = vec![1i8; 2 * k_budget];
    let dummy_b = vec![2i8; k_budget * 2];
    let mut dummy_out = vec![0i32; 4];
    let mut ctx_simd = CpuDispatchContext::with_features(
        synthetic_all_features(),
        FallbackPolicy::FallbackToScalar,
    );
    let _ = ctx_simd.run_self_test();
    let budget_err = leaf_matmul_i8(
        &ctx_simd,
        StridedMatrixRef::contiguous(&dummy_a, 2, k_budget).unwrap(),
        StridedMatrixRef::contiguous(&dummy_b, k_budget, 2).unwrap(),
        &mut dummy_out,
        2,
        WorkRange::all(2),
        &mut tiny_scratch,
        None,
    )
    .unwrap_err();
    assert_eq!(
        budget_err,
        CpuKernelError::ScratchBudgetExceeded {
            required_bytes: 2 * k_budget * std::mem::size_of::<u32>(),
            capacity_bytes: 16,
        }
    );
    assert_eq!(tiny_scratch.peak_bytes(), 0);

    // Run serial leaf kernels across all 5 dtypes and prove zero hidden threads were created.
    let mut serial_scratch = CallerScratch::new(1024);
    let serial_a_f32 = vec![0.5_f32; 4 * 16];
    let serial_x_f32 = vec![1.0_f32; 16];
    let mut serial_y_f32 = vec![0.0_f32; 4];
    let _ = leaf_matvec_f32(
        &ctx,
        StridedMatrixRef::contiguous(&serial_a_f32, 4, 16).unwrap(),
        StridedVectorRef::contiguous(&serial_x_f32),
        &mut serial_y_f32,
        WorkRange::all(4),
        &mut serial_scratch,
        None,
    )
    .unwrap();

    let threads_after_serial = current_process_thread_count();
    if let (Some(before), Some(after)) = (threads_before_serial, threads_after_serial) {
        assert_eq!(
            after, before,
            "serial caller-profile execution must spawn ZERO hidden threads (before={before}, after={after})"
        );
    }

    // Two competing models with fixed caller-owned worker grants:
    // - Model A (2 workers): f32 matmul (wave 1) + int8 matmul (wave 2) — runs to completion.
    // - Model B (2 workers): int4 matmul (wave 1) + f16 matmul (wave 2) — cancelled at barrier!
    let m_a = 12usize;
    let k_a = 27usize;
    let n_a = 6usize;
    let a_f32: Vec<f32> = (0..m_a * k_a)
        .map(|i| (((i as i32 * 13 + 3) % 19) - 9) as f32 * 0.25)
        .collect();
    let b_f32: Vec<f32> = (0..k_a * n_a)
        .map(|i| (((i as i32 * 7 + 5) % 15) - 7) as f32 * 0.25)
        .collect();
    let a_i8: Vec<i8> = (0..m_a * k_a)
        .map(|i| (((i as i32 * 23 + 1) % 127) - 63) as i8)
        .collect();
    let b_i8: Vec<i8> = (0..k_a * n_a)
        .map(|i| (((i as i32 * 11 + 2) % 63) - 31) as i8)
        .collect();

    let exp_a_f32 = scalar_oracle_matmul_f32(
        StridedMatrixRef::contiguous(&a_f32, m_a, k_a).unwrap(),
        StridedMatrixRef::contiguous(&b_f32, k_a, n_a).unwrap(),
    );
    let exp_a_i8 = scalar_oracle_matmul_i8(
        StridedMatrixRef::contiguous(&a_i8, m_a, k_a).unwrap(),
        StridedMatrixRef::contiguous(&b_i8, k_a, n_a).unwrap(),
    );

    let m_b = 10usize;
    let k_b = 25usize;
    let n_b = 5usize;
    let b_i4_vals: Vec<i8> = (0..m_b * k_b)
        .map(|i| (((i as i32 * 5 + 1) % 16) - 8) as i8)
        .collect();
    let b_i4_packed = pack_int4_signed(&b_i4_vals, m_b, k_b).unwrap();
    let b_i4_rhs: Vec<i8> = (0..k_b * n_b)
        .map(|i| (((i as i32 * 9 + 4) % 41) - 20) as i8)
        .collect();
    let exp_b_i4 = scalar_oracle_matmul_i4(
        PackedInt4MatrixRef::contiguous(&b_i4_packed, m_b, k_b).unwrap(),
        StridedMatrixRef::contiguous(&b_i4_rhs, k_b, n_b).unwrap(),
    );
    let b_f16_a: Vec<Float16> = (0..m_b * k_b)
        .map(|i| Float16::from_f32(((i as i32 % 11) - 5) as f32 * 0.25))
        .collect();
    let b_f16_b: Vec<Float16> = (0..k_b * n_b)
        .map(|i| Float16::from_f32(((i as i32 % 9) - 4) as f32 * 0.5))
        .collect();

    let model_a_workers = 2usize;
    let model_b_workers = 2usize;
    let scratch_cap_bytes = 2048usize;

    let parts_a = WorkRange::partition(m_a, model_a_workers);
    let parts_b = WorkRange::partition(m_b, model_b_workers);

    let cancel_a = CancellationToken::new();
    let cancel_b = CancellationToken::new();
    let mid_barrier = Arc::new(Barrier::new(model_a_workers + model_b_workers));
    let peak_threads_observed = Arc::new(AtomicUsize::new(threads_after_serial.unwrap_or(0)));
    let max_scratch_observed = Arc::new(AtomicUsize::new(0));

    let mut out_a_f32 = vec![0.0_f32; m_a * n_a];
    let mut out_a_i8 = vec![0i32; m_a * n_a];
    let mut out_b_i4 = vec![0i32; m_b * n_b];
    let mut out_b_f16 = vec![Float16::ZERO; m_b * n_b];

    type ModelAReceipts = Vec<(DispatchReceipt, DispatchReceipt)>;
    type ModelBResults = Vec<(DispatchReceipt, Result<DispatchReceipt, CpuKernelError>)>;
    let (a_receipts, b_results): (ModelAReceipts, ModelBResults) = std::thread::scope(|scope| {
        let mut a_handles = Vec::with_capacity(model_a_workers);
        let mut a_f32_rem = out_a_f32.as_mut_slice();
        let mut a_i8_rem = out_a_i8.as_mut_slice();

        for part in &parts_a {
            let chunk_elems = part.len() * n_a;
            let (f32_chunk, f32_rest) = a_f32_rem.split_at_mut(chunk_elems);
            a_f32_rem = f32_rest;
            let (i8_chunk, i8_rest) = a_i8_rem.split_at_mut(chunk_elems);
            a_i8_rem = i8_rest;

            let barrier = Arc::clone(&mid_barrier);
            let peak_t = Arc::clone(&peak_threads_observed);
            let peak_s = Arc::clone(&max_scratch_observed);
            let ctx_ref = &ctx;
            let a_f32_ref = &a_f32;
            let b_f32_ref = &b_f32;
            let a_i8_ref = &a_i8;
            let b_i8_ref = &b_i8;
            let cancel_a_ref = &cancel_a;
            let cancel_b_ref = &cancel_b;
            let range = *part;

            a_handles.push(scope.spawn(move || {
                let mut scratch = CallerScratch::new(scratch_cap_bytes);
                let rec1 = leaf_matmul_f32(
                    ctx_ref,
                    StridedMatrixRef::contiguous(a_f32_ref, m_a, k_a).unwrap(),
                    StridedMatrixRef::contiguous(b_f32_ref, k_a, n_a).unwrap(),
                    f32_chunk,
                    n_a,
                    range,
                    &mut scratch,
                    Some(cancel_a_ref),
                )
                .unwrap();

                if let Some(t) = current_process_thread_count() {
                    peak_t.fetch_max(t, Ordering::SeqCst);
                }
                // Synchronize all 4 competing workers at the barrier; leader cancels Model B.
                let wait_res = barrier.wait();
                if wait_res.is_leader() {
                    cancel_b_ref.cancel();
                }
                // Second barrier guarantees Model B sees cancellation before wave 2 starts.
                barrier.wait();

                let rec2 = leaf_matmul_i8(
                    ctx_ref,
                    StridedMatrixRef::contiguous(a_i8_ref, m_a, k_a).unwrap(),
                    StridedMatrixRef::contiguous(b_i8_ref, k_a, n_a).unwrap(),
                    i8_chunk,
                    n_a,
                    range,
                    &mut scratch,
                    Some(cancel_a_ref),
                )
                .unwrap();
                assert!(scratch.peak_bytes() <= scratch_cap_bytes);
                peak_s.fetch_max(scratch.peak_bytes(), Ordering::SeqCst);
                (rec1, rec2)
            }));
        }

        let mut b_handles = Vec::with_capacity(model_b_workers);
        let mut b_i4_rem = out_b_i4.as_mut_slice();
        let mut b_f16_rem = out_b_f16.as_mut_slice();

        for part in &parts_b {
            let chunk_elems = part.len() * n_b;
            let (i4_chunk, i4_rest) = b_i4_rem.split_at_mut(chunk_elems);
            b_i4_rem = i4_rest;
            let (f16_chunk, f16_rest) = b_f16_rem.split_at_mut(chunk_elems);
            b_f16_rem = f16_rest;

            let barrier = Arc::clone(&mid_barrier);
            let peak_t = Arc::clone(&peak_threads_observed);
            let peak_s = Arc::clone(&max_scratch_observed);
            let ctx_ref = &ctx;
            let b_i4_packed_ref = &b_i4_packed;
            let b_i4_rhs_ref = &b_i4_rhs;
            let b_f16_a_ref = &b_f16_a;
            let b_f16_b_ref = &b_f16_b;
            let cancel_b_ref = &cancel_b;
            let range = *part;

            b_handles.push(scope.spawn(move || {
                let mut scratch = CallerScratch::new(scratch_cap_bytes);
                let rec1 = leaf_matmul_i4(
                    ctx_ref,
                    PackedInt4MatrixRef::contiguous(b_i4_packed_ref, m_b, k_b).unwrap(),
                    StridedMatrixRef::contiguous(b_i4_rhs_ref, k_b, n_b).unwrap(),
                    i4_chunk,
                    n_b,
                    range,
                    &mut scratch,
                    Some(cancel_b_ref),
                )
                .unwrap();

                if let Some(t) = current_process_thread_count() {
                    peak_t.fetch_max(t, Ordering::SeqCst);
                }
                let wait_res = barrier.wait();
                if wait_res.is_leader() {
                    cancel_b_ref.cancel();
                }
                barrier.wait();

                // Wave 2 MUST be cancelled cleanly at row 0 without overwriting outputs.
                let res2 = leaf_matmul_f16(
                    ctx_ref,
                    StridedMatrixRef::contiguous(b_f16_a_ref, m_b, k_b).unwrap(),
                    StridedMatrixRef::contiguous(b_f16_b_ref, k_b, n_b).unwrap(),
                    f16_chunk,
                    n_b,
                    range,
                    &mut scratch,
                    Some(cancel_b_ref),
                );
                assert!(scratch.peak_bytes() <= scratch_cap_bytes);
                peak_s.fetch_max(scratch.peak_bytes(), Ordering::SeqCst);
                (rec1, res2)
            }));
        }

        let a_done = a_handles.into_iter().map(|h| h.join().unwrap()).collect();
        let b_done = b_handles.into_iter().map(|h| h.join().unwrap()).collect();
        (a_done, b_done)
    });

    let threads_after_join = current_process_thread_count();
    let mem_after = current_process_memory_kib();
    let peak_threads = peak_threads_observed.load(Ordering::SeqCst);
    let peak_scratch = max_scratch_observed.load(Ordering::SeqCst);

    // Model A ran to completion and matches scalar oracles exactly/within tolerance.
    assert_eq!(a_receipts.len(), model_a_workers);
    assert_f32_close("competing_model_a_f32", &out_a_f32, &exp_a_f32, 1e-5);
    assert_eq!(out_a_i8, exp_a_i8);

    // Model B completed wave 1 exactly and was cooperatively cancelled at barrier before wave 2.
    assert_eq!(b_results.len(), model_b_workers);
    assert_eq!(out_b_i4, exp_b_i4);
    for (rec1, res2) in &b_results {
        assert_eq!(rec1.dtype, KernelDType::Int4);
        assert_eq!(*res2, Err(CpuKernelError::Cancelled { rows_completed: 0 }));
    }
    assert!(
        out_b_f16
            .iter()
            .all(|v| v.to_bits() == Float16::ZERO.to_bits())
    );

    // Peak scratch strictly bounded by caller ceiling and non-zero (actually exercised SIMD scratch).
    assert!(peak_scratch <= scratch_cap_bytes);
    if a_receipts[0].0.executed_route != SimdRoute::Scalar {
        assert!(peak_scratch > 0);
    }

    // Prove ZERO hidden global-pool threads were created on Linux `/proc/self/status`.
    if let (Some(baseline), Some(after_join)) = (threads_before_serial, threads_after_join) {
        let max_expected = baseline + model_a_workers + model_b_workers;
        assert!(
            peak_threads <= max_expected,
            "hidden thread pool detected! baseline={baseline}, peak={peak_threads}, max_expected={max_expected}"
        );
        assert_eq!(
            after_join, baseline,
            "caller threads did not fully drain: baseline={baseline}, after_join={after_join}"
        );
    }

    eprintln!(
        "CPU_PROFILE_INVENTORY arch={} os={} global_pool={} rayon={} matrixmultiply={} forbid_unsafe={} deps={:?}",
        inv.target_arch,
        inv.target_os,
        inv.global_pool_compiled,
        inv.rayon_linked,
        inv.matrixmultiply_linked,
        inv.unsafe_code_forbidden_in_profile,
        inv.arch_specific_dependencies
    );
    eprintln!(
        "OS_THREAD_MEASUREMENT baseline={:?} after_serial={:?} peak_during_4_workers={} after_join={:?}",
        threads_before_serial, threads_after_serial, peak_threads, threads_after_join
    );
    if let (Some(mb), Some(ma)) = (mem_before, mem_after) {
        let hwm_delta_kib = ma.vm_hwm_kib.saturating_sub(mb.vm_hwm_kib);
        // Bounded caller-profile execution on small/medium tensors must not spike RSS by tens of MiB
        // (as initializing an implicit global thread pool would).
        assert!(
            hwm_delta_kib < 32 * 1024,
            "unexpected peak memory growth during bounded caller-profile test: before={mb:?}, after={ma:?}"
        );
        eprintln!(
            "OS_MEMORY_MEASUREMENT before_rss_kib={} before_hwm_kib={} after_rss_kib={} after_hwm_kib={} hwm_delta_kib={}",
            mb.vm_rss_kib, mb.vm_hwm_kib, ma.vm_rss_kib, ma.vm_hwm_kib, hwm_delta_kib
        );
    }
    eprintln!(
        "SCRATCH_BUDGET_MEASUREMENT cap_bytes={} peak_worker_bytes={} model_a_route={:?} model_b_wave1_route={:?}",
        scratch_cap_bytes,
        peak_scratch,
        a_receipts[0].0.executed_route,
        b_results[0].0.executed_route
    );
}

#[test]
fn layout_and_work_range_validation_errors_are_actionable() {
    let ctx = CpuDispatchContext::detect_host(FallbackPolicy::FallbackToScalar);
    let mut scratch = CallerScratch::new(1024);

    // Out-of-bounds strided matrix
    assert!(matches!(
        StridedMatrixRef::strided(&[1.0_f32; 4], 2, 3, 2, 1, 0),
        Err(CpuKernelError::InvalidLayout { .. })
    ));
    // Out-of-bounds strided vector
    assert!(matches!(
        StridedVectorRef::strided(&[1i8; 4], 3, 2, 0),
        Err(CpuKernelError::InvalidLayout { .. })
    ));
    // Packed int4 insufficient row_byte_stride
    assert!(matches!(
        PackedInt4MatrixRef::strided(&[0u8; 8], 2, 5, 2, 0),
        Err(CpuKernelError::InvalidLayout { .. })
    ));
    // Invalid WorkRange
    let a = [1.0_f32; 6];
    let x = [1.0_f32; 3];
    let mut out = [0.0_f32; 2];
    assert!(matches!(
        leaf_matvec_f32(
            &ctx,
            StridedMatrixRef::contiguous(&a, 2, 3).unwrap(),
            StridedVectorRef::contiguous(&x),
            &mut out,
            WorkRange::new(1, 3),
            &mut scratch,
            None,
        ),
        Err(CpuKernelError::InvalidWorkRange {
            row_start: 1,
            row_end: 3,
            total_rows: 2
        })
    ));
    // Shape mismatch
    assert!(matches!(
        leaf_matvec_f32(
            &ctx,
            StridedMatrixRef::contiguous(&a, 2, 3).unwrap(),
            StridedVectorRef::contiguous(&[1.0_f32; 2]),
            &mut out,
            WorkRange::all(2),
            &mut scratch,
            None,
        ),
        Err(CpuKernelError::ShapeMismatch { .. })
    ));
    // Output row stride < b.cols()
    let b = [1.0_f32; 6];
    let mut out_mm = [0.0_f32; 4];
    assert!(matches!(
        leaf_matmul_f32(
            &ctx,
            StridedMatrixRef::contiguous(&a, 2, 3).unwrap(),
            StridedMatrixRef::contiguous(&b, 3, 2).unwrap(),
            &mut out_mm,
            1,
            WorkRange::all(2),
            &mut scratch,
            None,
        ),
        Err(CpuKernelError::InvalidLayout { .. })
    ));
}
