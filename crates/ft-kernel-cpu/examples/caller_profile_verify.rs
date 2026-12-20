#![forbid(unsafe_code)]

//! Standalone consumer verification binary for the isolated caller-owned CPU
//! kernel profile (`Dicklesworthstone/frankentorch#12`, FrankenOS AGT.13).
//!
//! Run under the isolated no-global-pool profile:
//! `cargo run --locked -p frankentorch-kernel-cpu --no-default-features --example caller_profile_verify`
//!
//! Run the negative control (injects a self-test fault under `RefuseOnFallback`,
//! printing the typed `RouteRefused` failure and exiting non-zero):
//! `cargo run --locked -p frankentorch-kernel-cpu --no-default-features --example caller_profile_verify -- --inject-fault`

use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

use ft_core::shared_inference::CancellationToken;
use ft_core::{BFloat16, Float16};
use ft_kernel_cpu::caller_profile::{
    CallerScratch, CpuDispatchContext, CpuKernelError, FallbackPolicy, PackedInt4MatrixRef,
    SelfTestFaultInjection, SimdRoute, StridedMatrixRef, StridedVectorRef, WorkRange,
    cpu_profile_inventory, current_process_memory_kib, current_process_thread_count,
    leaf_matmul_bf16, leaf_matmul_f16, leaf_matmul_f32, leaf_matmul_i4, leaf_matmul_i8,
    leaf_matvec_f32, pack_int4_signed, scalar_oracle_matmul_bf16, scalar_oracle_matmul_f16,
    scalar_oracle_matmul_f32, scalar_oracle_matmul_i4, scalar_oracle_matmul_i8,
};

fn main() -> ExitCode {
    let inject_fault = std::env::args().any(|arg| arg == "--inject-fault");
    let inv = cpu_profile_inventory();
    let threads_start = current_process_thread_count();
    let mem_start = current_process_memory_kib();

    let mut ctx = CpuDispatchContext::detect_host(if inject_fault {
        FallbackPolicy::RefuseOnFallback
    } else {
        FallbackPolicy::FallbackToScalar
    })
    .require_self_test(true);

    let fault = if inject_fault {
        SelfTestFaultInjection::CorruptRouteOutput {
            route: SimdRoute::PortableSimdF32x8,
            bit_xor: 1,
        }
    } else {
        SelfTestFaultInjection::None
    };
    let st_report = ctx.run_self_test_with_fault(fault);

    let mut scratch = CallerScratch::new(2048);
    let m = 8usize;
    let k = 19usize;
    let n = 5usize;
    let a_f32: Vec<f32> = (0..m * k)
        .map(|i| (((i as i32 * 13 + 7) % 19) - 9) as f32 * 0.25)
        .collect();
    let b_f32: Vec<f32> = (0..k * n)
        .map(|i| (((i as i32 * 7 + 3) % 15) - 7) as f32 * 0.25)
        .collect();
    let x_f32: Vec<f32> = (0..k).map(|i| ((i as i32 % 7) - 3) as f32 * 0.5).collect();
    let mut y_f32 = vec![0.0_f32; m];

    let mv_res = leaf_matvec_f32(
        &ctx,
        StridedMatrixRef::contiguous(&a_f32, m, k).unwrap(),
        StridedVectorRef::contiguous(&x_f32),
        &mut y_f32,
        WorkRange::all(m),
        &mut scratch,
        None,
    );
    if inject_fault {
        match mv_res {
            Err(err @ CpuKernelError::RouteRefused { .. }) => {
                eprintln!(
                    "NEGATIVE_CONTROL_OBSERVED excluded={:?} error=\"{err}\"",
                    st_report.excluded_routes
                );
                return ExitCode::from(2);
            }
            other => {
                eprintln!("NEGATIVE_CONTROL_UNEXPECTED result={other:?}");
                return ExitCode::from(3);
            }
        }
    }
    let mv_rec = mv_res.expect("host matvec_f32 must succeed");

    // Verify all 5 numeric families in serial mode without spawning any OS thread.
    let a_i8: Vec<i8> = (0..m * k)
        .map(|i| (((i as i32 * 23 + 1) % 127) - 63) as i8)
        .collect();
    let b_i8: Vec<i8> = (0..k * n)
        .map(|i| (((i as i32 * 11 + 2) % 63) - 31) as i8)
        .collect();
    let a_i4_vals: Vec<i8> = (0..m * k)
        .map(|i| (((i as i32 * 5 + 1) % 16) - 8) as i8)
        .collect();
    let a_i4_packed = pack_int4_signed(&a_i4_vals, m, k).unwrap();
    let a_f16: Vec<Float16> = a_f32.iter().map(|&v| Float16::from_f32(v)).collect();
    let b_f16: Vec<Float16> = b_f32.iter().map(|&v| Float16::from_f32(v)).collect();
    let a_bf16: Vec<BFloat16> = a_f32.iter().map(|&v| BFloat16::from_f32(v)).collect();
    let b_bf16: Vec<BFloat16> = b_f32.iter().map(|&v| BFloat16::from_f32(v)).collect();

    let mut c_i8 = vec![0i32; m * n];
    let mut c_i4 = vec![0i32; m * n];
    let mut c_f16 = vec![Float16::ZERO; m * n];
    let mut c_bf16 = vec![BFloat16::ZERO; m * n];
    let mut c_f32 = vec![0.0_f32; m * n];

    let r_i8 = leaf_matmul_i8(
        &ctx,
        StridedMatrixRef::contiguous(&a_i8, m, k).unwrap(),
        StridedMatrixRef::contiguous(&b_i8, k, n).unwrap(),
        &mut c_i8,
        n,
        WorkRange::all(m),
        &mut scratch,
        None,
    )
    .unwrap();
    let r_i4 = leaf_matmul_i4(
        &ctx,
        PackedInt4MatrixRef::contiguous(&a_i4_packed, m, k).unwrap(),
        StridedMatrixRef::contiguous(&b_i8, k, n).unwrap(),
        &mut c_i4,
        n,
        WorkRange::all(m),
        &mut scratch,
        None,
    )
    .unwrap();
    let r_f16 = leaf_matmul_f16(
        &ctx,
        StridedMatrixRef::contiguous(&a_f16, m, k).unwrap(),
        StridedMatrixRef::contiguous(&b_f16, k, n).unwrap(),
        &mut c_f16,
        n,
        WorkRange::all(m),
        &mut scratch,
        None,
    )
    .unwrap();
    let r_bf16 = leaf_matmul_bf16(
        &ctx,
        StridedMatrixRef::contiguous(&a_bf16, m, k).unwrap(),
        StridedMatrixRef::contiguous(&b_bf16, k, n).unwrap(),
        &mut c_bf16,
        n,
        WorkRange::all(m),
        &mut scratch,
        None,
    )
    .unwrap();
    let r_f32 = leaf_matmul_f32(
        &ctx,
        StridedMatrixRef::contiguous(&a_f32, m, k).unwrap(),
        StridedMatrixRef::contiguous(&b_f32, k, n).unwrap(),
        &mut c_f32,
        n,
        WorkRange::all(m),
        &mut scratch,
        None,
    )
    .unwrap();

    assert_eq!(
        c_i8,
        scalar_oracle_matmul_i8(
            StridedMatrixRef::contiguous(&a_i8, m, k).unwrap(),
            StridedMatrixRef::contiguous(&b_i8, k, n).unwrap(),
        )
    );
    assert_eq!(
        c_i4,
        scalar_oracle_matmul_i4(
            PackedInt4MatrixRef::contiguous(&a_i4_packed, m, k).unwrap(),
            StridedMatrixRef::contiguous(&b_i8, k, n).unwrap(),
        )
    );
    let exp_f16 = scalar_oracle_matmul_f16(
        StridedMatrixRef::contiguous(&a_f16, m, k).unwrap(),
        StridedMatrixRef::contiguous(&b_f16, k, n).unwrap(),
    );
    for (g, e) in c_f16.iter().zip(&exp_f16) {
        assert!((g.to_f32() - e.to_f32()).abs() <= 1e-3);
    }
    let exp_bf16 = scalar_oracle_matmul_bf16(
        StridedMatrixRef::contiguous(&a_bf16, m, k).unwrap(),
        StridedMatrixRef::contiguous(&b_bf16, k, n).unwrap(),
    );
    for (g, e) in c_bf16.iter().zip(&exp_bf16) {
        assert!((g.to_f32() - e.to_f32()).abs() <= 1e-2);
    }
    let exp_f32 = scalar_oracle_matmul_f32(
        StridedMatrixRef::contiguous(&a_f32, m, k).unwrap(),
        StridedMatrixRef::contiguous(&b_f32, k, n).unwrap(),
    );
    for (g, e) in c_f32.iter().zip(&exp_f32) {
        assert!((g - e).abs() <= 1e-5);
    }

    let threads_after_serial = current_process_thread_count();

    // Competing 2+2 caller-owned worker scope with barrier cancellation of model B.
    let barrier = Arc::new(Barrier::new(4));
    let cancel_b = CancellationToken::new();
    let peak_threads = Arc::new(AtomicUsize::new(threads_after_serial.unwrap_or(0)));
    let parts = WorkRange::partition(m, 2);

    let mut parallel_out_a = vec![0i32; m * n];
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(4);
        let mut out_rem = parallel_out_a.as_mut_slice();
        for part in &parts {
            let (chunk, rest) = out_rem.split_at_mut(part.len() * n);
            out_rem = rest;
            let bar = Arc::clone(&barrier);
            let pt = Arc::clone(&peak_threads);
            let ctx_ref = &ctx;
            let a_ref = &a_i8;
            let b_ref = &b_i8;
            let cb_ref = &cancel_b;
            let r = *part;
            handles.push(scope.spawn(move || {
                let mut s = CallerScratch::new(1024);
                leaf_matmul_i8(
                    ctx_ref,
                    StridedMatrixRef::contiguous(a_ref, m, k).unwrap(),
                    StridedMatrixRef::contiguous(b_ref, k, n).unwrap(),
                    chunk,
                    n,
                    r,
                    &mut s,
                    None,
                )
                .unwrap();
                if let Some(t) = current_process_thread_count() {
                    pt.fetch_max(t, Ordering::SeqCst);
                }
                if bar.wait().is_leader() {
                    cb_ref.cancel();
                }
                bar.wait();
            }));
        }
        for part in &parts {
            let bar = Arc::clone(&barrier);
            let pt = Arc::clone(&peak_threads);
            let ctx_ref = &ctx;
            let a_ref = &a_f16;
            let b_ref = &b_f16;
            let cb_ref = &cancel_b;
            let r = *part;
            handles.push(scope.spawn(move || {
                let mut s = CallerScratch::new(1024);
                let mut out_b = vec![Float16::ZERO; r.len() * n];
                if let Some(t) = current_process_thread_count() {
                    pt.fetch_max(t, Ordering::SeqCst);
                }
                if bar.wait().is_leader() {
                    cb_ref.cancel();
                }
                bar.wait();
                let res = leaf_matmul_f16(
                    ctx_ref,
                    StridedMatrixRef::contiguous(a_ref, m, k).unwrap(),
                    StridedMatrixRef::contiguous(b_ref, k, n).unwrap(),
                    &mut out_b,
                    n,
                    r,
                    &mut s,
                    Some(cb_ref),
                );
                assert_eq!(res, Err(CpuKernelError::Cancelled { rows_completed: 0 }));
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
    });
    assert_eq!(parallel_out_a, c_i8);

    let threads_end = current_process_thread_count();
    let mem_end = current_process_memory_kib();

    println!(
        "CALLER_PROFILE_VERIFY_PASS arch={} os={} global_pool={} rayon={} matrixmultiply={} forbid_unsafe={} self_test_passed={}",
        inv.target_arch,
        inv.target_os,
        inv.global_pool_compiled,
        inv.rayon_linked,
        inv.matrixmultiply_linked,
        inv.unsafe_code_forbidden_in_profile,
        st_report.all_enabled_routes_passed
    );
    println!(
        "ROUTES matvec_f32={:?} matmul_i8={:?} matmul_i4={:?} matmul_f16={:?} matmul_bf16={:?} matmul_f32={:?}",
        mv_rec.executed_route,
        r_i8.executed_route,
        r_i4.executed_route,
        r_f16.executed_route,
        r_bf16.executed_route,
        r_f32.executed_route
    );
    println!(
        "THREADS start={:?} after_serial={:?} peak_during_4_workers={} after_join={:?}",
        threads_start,
        threads_after_serial,
        peak_threads.load(Ordering::SeqCst),
        threads_end
    );
    println!(
        "MEMORY start={:?} end={:?} scratch_peak_bytes={}",
        mem_start,
        mem_end,
        scratch.peak_bytes()
    );
    ExitCode::SUCCESS
}
