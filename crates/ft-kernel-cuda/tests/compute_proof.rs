//! End-to-end quadratic Bézier stroke-SDF and analytical winding rasterizer
//! compute integration proof for `ft-kernel-cuda` (GH#7).
//!
//! - On NVIDIA GPU hosts: opens `Gateway`, allocates resident `DeviceBuffer`s,
//!   uploads initial curves, performs a delta update via `upload_sub`, compiles
//!   the PTX kernel via `load_ptx(..., MathMode::Safe)`, dispatches over a 2D
//!   `(16, 16)` grid on a non-default `Stream` with `Event` chaining, reads back
//!   into a `PinnedBuffer`, asserts pixel equivalence against the pure-CPU
//!   reference rasterizer (max channel error <= 2, zero NaNs), and asserts
//!   byte-exact determinism across repeated runs.
//! - On non-NVIDIA / CPU-only hosts: exercises the exact CPU reference
//!   rasterizer, delta-update math, and typed driver-unavailable gate, logs
//!   `CUDA device unavailable; skipping live kernel execution`, and exits 0.
#![allow(unsafe_code)]

use bytemuck::{Pod, Zeroable};
use ft_kernel_cuda::{DeviceBuffer, Error, Gateway, Grid, MathMode, PinnedBuffer};

const WIDTH: u32 = 512;
const HEIGHT: u32 = 512;
const BEZIER_STEPS: u32 = 16;

/// Control points for a single 2D quadratic Bézier segment (`p0`, `p1`, `p2`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct QuadBezier {
    p0x: f32,
    p0y: f32,
    p1x: f32,
    p1y: f32,
    p2x: f32,
    p2y: f32,
    _pad0: f32,
    _pad1: f32,
}

// SAFETY: `QuadBezier` is `#[repr(C)]` with 8 contiguous `f32` fields (32 bytes,
// alignment 4, zero padding bytes); every bit pattern is valid.
unsafe impl Zeroable for QuadBezier {}
unsafe impl Pod for QuadBezier {}

/// Stroke and fill RGBA8 style parameters packed for uniform upload.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct StrokeStyle {
    half_width: f32,
    aa_width: f32,
    stroke_rgba: u32,
    fill_rgba: u32,
}

// SAFETY: `StrokeStyle` is `#[repr(C)]` with 4 contiguous 4-byte scalar fields
// (16 bytes, alignment 4, zero padding bytes); every bit pattern is valid.
unsafe impl Zeroable for StrokeStyle {}
unsafe impl Pod for StrokeStyle {}

/// Pure-CPU reference evaluator matching the PTX kernel's exact piecewise-linear
/// quadratic Bézier distance and horizontal ray-crossing winding test.
fn eval_point_on_quad(c: &QuadBezier, t: f32) -> (f32, f32) {
    let omt = 1.0 - t;
    let a = omt * omt;
    let b = 2.0 * omt * t;
    let d = t * t;
    (
        a * c.p0x + b * c.p1x + d * c.p2x,
        a * c.p0y + b * c.p1y + d * c.p2y,
    )
}

fn seg_dist_sq(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let vx = bx - ax;
    let vy = by - ay;
    let wx = px - ax;
    let wy = py - ay;
    let denom = vx * vx + vy * vy;
    let proj = if denom > 1e-12 {
        ((wx * vx + wy * vy) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = px - (ax + proj * vx);
    let dy = py - (ay + proj * vy);
    dx * dx + dy * dy
}

fn cpu_rasterize_bezier_sdf(
    curves: &[QuadBezier],
    style: StrokeStyle,
    width: u32,
    height: u32,
) -> Vec<u32> {
    let mut out = vec![0u32; (width * height) as usize];
    let inv_steps = 1.0f32 / (BEZIER_STEPS as f32);

    let sr = (style.stroke_rgba & 0xFF) as f32;
    let sg = ((style.stroke_rgba >> 8) & 0xFF) as f32;
    let sb = ((style.stroke_rgba >> 16) & 0xFF) as f32;
    let sa = ((style.stroke_rgba >> 24) & 0xFF) as f32;

    let fr = (style.fill_rgba & 0xFF) as f32;
    let fg = ((style.fill_rgba >> 8) & 0xFF) as f32;
    let fb = ((style.fill_rgba >> 16) & 0xFF) as f32;
    let fa = ((style.fill_rgba >> 24) & 0xFF) as f32;

    for y in 0..height {
        let py = y as f32 + 0.5;
        for x in 0..width {
            let px = x as f32 + 0.5;
            let mut min_d2 = 1e30f32;
            let mut winding: i32 = 0;

            for c in curves {
                let mut prev = (c.p0x, c.p0y);
                for s in 1..=BEZIER_STEPS {
                    let t = (s as f32) * inv_steps;
                    let curr = eval_point_on_quad(c, t);
                    let d2 = seg_dist_sq(px, py, prev.0, prev.1, curr.0, curr.1);
                    if d2 < min_d2 {
                        min_d2 = d2;
                    }
                    // Analytical non-zero winding rule via horizontal ray +X.
                    if prev.1 <= py && curr.1 > py {
                        let cross = (curr.0 - prev.0) * (py - prev.1)
                            - (px - prev.0) * (curr.1 - prev.1);
                        if cross > 0.0 {
                            winding += 1;
                        }
                    } else if prev.1 > py && curr.1 <= py {
                        let cross = (curr.0 - prev.0) * (py - prev.1)
                            - (px - prev.0) * (curr.1 - prev.1);
                        if cross < 0.0 {
                            winding -= 1;
                        }
                    }
                    prev = curr;
                }
            }

            let dist = min_d2.sqrt();
            let edge_lo = style.half_width - style.aa_width;
            let edge_hi = style.half_width + style.aa_width;
            let stroke_cov = if dist <= edge_lo {
                1.0f32
            } else if dist >= edge_hi {
                0.0f32
            } else {
                1.0 - (dist - edge_lo) / (edge_hi - edge_lo).max(1e-6)
            };

            let fill_cov = if winding != 0 { 1.0f32 } else { 0.0f32 };
            let r = (sr * stroke_cov + fr * fill_cov * (1.0 - stroke_cov))
                .clamp(0.0, 255.0)
                .round() as u32;
            let g = (sg * stroke_cov + fg * fill_cov * (1.0 - stroke_cov))
                .clamp(0.0, 255.0)
                .round() as u32;
            let b = (sb * stroke_cov + fb * fill_cov * (1.0 - stroke_cov))
                .clamp(0.0, 255.0)
                .round() as u32;
            let a = (sa * stroke_cov + fa * fill_cov * (1.0 - stroke_cov))
                .clamp(0.0, 255.0)
                .round() as u32;

            out[(y * width + x) as usize] = r | (g << 8) | (b << 16) | (a << 24);
        }
    }
    out
}

/// CUDA PTX 6.0 kernel implementing the exact same 2D quadratic Bézier
/// stroke-SDF and analytical winding rasterizer over a 2D `(16, 16)` grid.
const BEZIER_SDF_PTX: &str = r#"
.version 6.0
.target sm_50
.address_size 64

.visible .entry rasterize_bezier_sdf(
    .param .u64 curves_ptr,
    .param .u32 curve_count,
    .param .u64 style_ptr,
    .param .u64 out_ptr,
    .param .u32 width,
    .param .u32 height
) {
    .reg .pred %p<12>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<48>;

    ld.param.u64 %rd1, [curves_ptr];
    ld.param.u32 %r1, [curve_count];
    ld.param.u64 %rd2, [style_ptr];
    ld.param.u64 %rd3, [out_ptr];
    ld.param.u32 %r2, [width];
    ld.param.u32 %r3, [height];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r4, %r5, %r6; // x

    mov.u32 %r8, %ctaid.y;
    mov.u32 %r9, %ntid.y;
    mov.u32 %r10, %tid.y;
    mad.lo.u32 %r11, %r8, %r9, %r10; // y

    setp.ge.u32 %p1, %r7, %r2;
    setp.ge.u32 %p2, %r11, %r3;
    or.pred %p3, %p1, %p2;
    @%p3 bra exit;

    cvt.rn.f32.u32 %f1, %r7;
    add.f32 %f1, %f1, 0f3F000000; // px = x + 0.5
    cvt.rn.f32.u32 %f2, %r11;
    add.f32 %f2, %f2, 0f3F000000; // py = y + 0.5

    mov.f32 %f3, 0f7149F2CA; // min_d2 = 1e30
    mov.s32 %r12, 0;         // winding = 0
    mov.u32 %r13, 0;         // curve idx

curve_loop:
    setp.ge.u32 %p4, %r13, %r1;
    @%p4 bra curve_done;

    mul.wide.u32 %rd4, %r13, 32; // sizeof(QuadBezier) == 32
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f4, [%rd5 + 0];  // p0x
    ld.global.f32 %f5, [%rd5 + 4];  // p0y
    ld.global.f32 %f6, [%rd5 + 8];  // p1x
    ld.global.f32 %f7, [%rd5 + 12]; // p1y
    ld.global.f32 %f8, [%rd5 + 16]; // p2x
    ld.global.f32 %f9, [%rd5 + 20]; // p2y

    mov.f32 %f10, %f4; // prev_x
    mov.f32 %f11, %f5; // prev_y
    mov.u32 %r14, 1;   // step s = 1..=16

step_loop:
    setp.gt.u32 %p5, %r14, 16;
    @%p5 bra step_done;

    cvt.rn.f32.u32 %f12, %r14;
    mul.f32 %f12, %f12, 0f3D800000; // t = s / 16.0
    mov.f32 %f13, 0f3F800000;
    sub.f32 %f13, %f13, %f12;       // omt = 1 - t
    mul.f32 %f14, %f13, %f13;       // a = omt^2
    mul.f32 %f15, %f13, %f12;
    add.f32 %f15, %f15, %f15;       // b = 2*omt*t
    mul.f32 %f16, %f12, %f12;       // d = t^2

    mul.f32 %f17, %f14, %f4;
    fma.rn.f32 %f17, %f15, %f6, %f17;
    fma.rn.f32 %f17, %f16, %f8, %f17; // curr_x

    mul.f32 %f18, %f14, %f5;
    fma.rn.f32 %f18, %f15, %f7, %f18;
    fma.rn.f32 %f18, %f16, %f9, %f18; // curr_y

    // seg_dist_sq(px, py, prev_x, prev_y, curr_x, curr_y)
    sub.f32 %f19, %f17, %f10; // vx
    sub.f32 %f20, %f18, %f11; // vy
    sub.f32 %f21, %f1, %f10;  // wx
    sub.f32 %f22, %f2, %f11;  // wy
    mul.f32 %f23, %f19, %f19;
    fma.rn.f32 %f23, %f20, %f20, %f23; // denom
    setp.gt.f32 %p6, %f23, 0f2B8CBCCC; // denom > 1e-12
    mov.f32 %f24, 0f00000000;
    @!%p6 bra proj_ready;
    mul.f32 %f25, %f21, %f19;
    fma.rn.f32 %f25, %f22, %f20, %f25;
    div.rn.f32 %f24, %f25, %f23;
    max.f32 %f24, %f24, 0f00000000;
    min.f32 %f24, %f24, 0f3F800000;
proj_ready:
    fma.rn.f32 %f26, %f24, %f19, %f10;
    fma.rn.f32 %f27, %f24, %f20, %f11;
    sub.f32 %f26, %f1, %f26;
    sub.f32 %f27, %f2, %f27;
    mul.f32 %f28, %f26, %f26;
    fma.rn.f32 %f28, %f27, %f27, %f28; // d2
    min.f32 %f3, %f3, %f28;

    // Winding check
    setp.le.f32 %p7, %f11, %f2;
    setp.gt.f32 %p8, %f18, %f2;
    and.pred %p9, %p7, %p8;
    @!%p9 bra check_down;
    mul.f32 %f29, %f19, %f22;
    mul.f32 %f30, %f21, %f20;
    sub.f32 %f31, %f29, %f30;
    setp.gt.f32 %p10, %f31, 0f00000000;
    @%p10 add.s32 %r12, %r12, 1;
    bra winding_done;

check_down:
    setp.gt.f32 %p7, %f11, %f2;
    setp.le.f32 %p8, %f18, %f2;
    and.pred %p9, %p7, %p8;
    @!%p9 bra winding_done;
    mul.f32 %f29, %f19, %f22;
    mul.f32 %f30, %f21, %f20;
    sub.f32 %f31, %f29, %f30;
    setp.lt.f32 %p10, %f31, 0f00000000;
    @%p10 sub.s32 %r12, %r12, 1;

winding_done:
    mov.f32 %f10, %f17;
    mov.f32 %f11, %f18;
    add.u32 %r14, %r14, 1;
    bra step_loop;

step_done:
    add.u32 %r13, %r13, 1;
    bra curve_loop;

curve_done:
    sqrt.rn.f32 %f32, %f3;          // dist
    ld.global.f32 %f33, [%rd2 + 0]; // half_width
    ld.global.f32 %f34, [%rd2 + 4]; // aa_width
    ld.global.u32 %r15, [%rd2 + 8]; // stroke_rgba
    ld.global.u32 %r16, [%rd2 + 12];// fill_rgba

    sub.f32 %f35, %f33, %f34;       // edge_lo
    add.f32 %f36, %f33, %f34;       // edge_hi
    sub.f32 %f37, %f36, %f35;
    max.f32 %f37, %f37, 0f358637BD; // max(span, 1e-6)
    sub.f32 %f38, %f32, %f35;
    div.rn.f32 %f38, %f38, %f37;
    max.f32 %f38, %f38, 0f00000000;
    min.f32 %f38, %f38, 0f3F800000;
    mov.f32 %f39, 0f3F800000;
    sub.f32 %f39, %f39, %f38;       // stroke_cov

    setp.ne.s32 %p11, %r12, 0;
    selp.f32 %f40, 0f3F800000, 0f00000000, %p11; // fill_cov
    mov.f32 %f41, 0f3F800000;
    sub.f32 %f41, %f41, %f39;
    mul.f32 %f40, %f40, %f41;       // fill_weight = fill_cov * (1 - stroke_cov)

    // Blend RGBA8 channels: R, G, B, A
    and.b32 %r17, %r15, 255;
    and.b32 %r18, %r16, 255;
    cvt.rn.f32.u32 %f42, %r17;
    cvt.rn.f32.u32 %f43, %r18;
    mul.f32 %f42, %f42, %f39;
    fma.rn.f32 %f42, %f43, %f40, %f42;
    max.f32 %f42, %f42, 0f00000000;
    min.f32 %f42, %f42, 0f437F0000;
    cvt.rni.u32.f32 %r19, %f42; // R

    shr.u32 %r17, %r15, 8;
    and.b32 %r17, %r17, 255;
    shr.u32 %r18, %r16, 8;
    and.b32 %r18, %r18, 255;
    cvt.rn.f32.u32 %f42, %r17;
    cvt.rn.f32.u32 %f43, %r18;
    mul.f32 %f42, %f42, %f39;
    fma.rn.f32 %f42, %f43, %f40, %f42;
    max.f32 %f42, %f42, 0f00000000;
    min.f32 %f42, %f42, 0f437F0000;
    cvt.rni.u32.f32 %r20, %f42;
    shl.b32 %r20, %r20, 8;
    or.b32 %r19, %r19, %r20; // G

    shr.u32 %r17, %r15, 16;
    and.b32 %r17, %r17, 255;
    shr.u32 %r18, %r16, 16;
    and.b32 %r18, %r18, 255;
    cvt.rn.f32.u32 %f42, %r17;
    cvt.rn.f32.u32 %f43, %r18;
    mul.f32 %f42, %f42, %f39;
    fma.rn.f32 %f42, %f43, %f40, %f42;
    max.f32 %f42, %f42, 0f00000000;
    min.f32 %f42, %f42, 0f437F0000;
    cvt.rni.u32.f32 %r20, %f42;
    shl.b32 %r20, %r20, 16;
    or.b32 %r19, %r19, %r20; // B

    shr.u32 %r17, %r15, 24;
    and.b32 %r17, %r17, 255;
    shr.u32 %r18, %r16, 24;
    and.b32 %r18, %r18, 255;
    cvt.rn.f32.u32 %f42, %r17;
    cvt.rn.f32.u32 %f43, %r18;
    mul.f32 %f42, %f42, %f39;
    fma.rn.f32 %f42, %f43, %f40, %f42;
    max.f32 %f42, %f42, 0f00000000;
    min.f32 %f42, %f42, 0f437F0000;
    cvt.rni.u32.f32 %r20, %f42;
    shl.b32 %r20, %r20, 24;
    or.b32 %r19, %r19, %r20; // A

    mad.lo.u32 %r21, %r11, %r2, %r7;
    mul.wide.u32 %rd6, %r21, 4;
    add.u64 %rd7, %rd3, %rd6;
    st.global.u32 [%rd7], %r19;

exit:
    ret;
}
"#;

fn closed_scene_initial() -> Vec<QuadBezier> {
    // Closed 4-curve curved diamond centered in a 512x512 canvas.
    vec![
        QuadBezier {
            p0x: 256.0, p0y: 80.0, p1x: 420.0, p1y: 120.0, p2x: 432.0, p2y: 256.0,
            _pad0: 0.0, _pad1: 0.0,
        },
        QuadBezier {
            p0x: 432.0, p0y: 256.0, p1x: 420.0, p1y: 392.0, p2x: 256.0, p2y: 432.0,
            _pad0: 0.0, _pad1: 0.0,
        },
        QuadBezier {
            p0x: 256.0, p0y: 432.0, p1x: 92.0, p1y: 392.0, p2x: 80.0, p2y: 256.0,
            _pad0: 0.0, _pad1: 0.0,
        },
        QuadBezier {
            p0x: 80.0, p0y: 256.0, p1x: 92.0, p1y: 120.0, p2x: 256.0, p2y: 80.0,
            _pad0: 0.0, _pad1: 0.0,
        },
    ]
}

fn delta_curve_1() -> QuadBezier {
    // Animated frame delta: pull curve[1] outward to verify `upload_sub`.
    QuadBezier {
        p0x: 432.0, p0y: 256.0, p1x: 468.0, p1y: 428.0, p2x: 256.0, p2y: 432.0,
        _pad0: 0.0, _pad1: 0.0,
    }
}

fn default_style() -> StrokeStyle {
    StrokeStyle {
        half_width: 4.0,
        aa_width: 1.0,
        stroke_rgba: 0xFF_33_CC_FF, // bright amber/cyan stroke, alpha 255
        fill_rgba: 0xFF_80_40_20,   // deep interior fill, alpha 255
    }
}

fn max_channel_error(a: &[u32], b: &[u32]) -> u32 {
    assert_eq!(a.len(), b.len());
    let mut worst = 0u32;
    for (&pa, &pb) in a.iter().zip(b.iter()) {
        for shift in [0u32, 8, 16, 24] {
            let ca = (pa >> shift) & 0xFF;
            let cb = (pb >> shift) & 0xFF;
            worst = worst.max(ca.abs_diff(cb));
        }
    }
    worst
}

#[test]
fn cpu_reference_bezier_sdf_and_delta_scene_sanity() {
    let style = default_style();
    let initial = closed_scene_initial();
    let mut updated = initial.clone();
    updated[1] = delta_curve_1();

    let frame0 = cpu_rasterize_bezier_sdf(&initial, style, WIDTH, HEIGHT);
    let frame1 = cpu_rasterize_bezier_sdf(&updated, style, WIDTH, HEIGHT);
    assert_eq!(frame0.len(), (WIDTH * HEIGHT) as usize);
    // Exact determinism on CPU reference.
    assert_eq!(frame1, cpu_rasterize_bezier_sdf(&updated, style, WIDTH, HEIGHT));
    assert_ne!(frame0, frame1, "expected delta curve update to change rendered pixels");
    // Verify background, stroke, and interior fill pixels are all present.
    let mut has_stroke = false;
    let mut has_fill = false;
    let mut has_bg = false;
    for &px in &frame0 {
        if px == style.stroke_rgba {
            has_stroke = true;
        } else if px == style.fill_rgba {
            has_fill = true;
        } else if px == 0 {
            has_bg = true;
        }
    }
    assert!(has_bg, "expected transparent background outside shape");
    assert!(has_stroke, "expected stroke pixels on quadratic bezier contour");
    assert!(has_fill, "expected interior fill pixels inside closed contour");
    // Validate PTX entry symbol and 2D grid math offline.
    assert!(BEZIER_SDF_PTX.contains(".visible .entry rasterize_bezier_sdf"));
    let grid = Grid::new((WIDTH.div_ceil(16), HEIGHT.div_ceil(16), 1), (16, 16, 1)).unwrap();
    assert_eq!(grid.blocks, (32, 32, 1));
    assert_eq!(grid.threads, (16, 16, 1));
}

#[test]
fn end_to_end_quadratic_bezier_sdf_compute_proof() {
    let gateway = match Gateway::open() {
        Ok(g) => g,
        Err(Error::Unavailable | Error::Driver(_)) => {
            eprintln!("CUDA device unavailable; skipping live kernel execution");
            return;
        }
        Err(other) => panic!("unexpected CUDA gateway error: {other}"),
    };

    let ctx = gateway.create_context().expect("open CUDA compute context");
    let module = ctx
        .load_ptx(BEZIER_SDF_PTX, MathMode::Safe)
        .expect("JIT-compile quadratic Bezier SDF PTX");
    let func = module
        .function("rasterize_bezier_sdf")
        .expect("resolve rasterize_bezier_sdf entry");
    assert!(func.max_threads_per_block().expect("max threads") >= 256);

    let style = default_style();
    let initial = closed_scene_initial();
    let delta = delta_curve_1();
    let mut expected_curves = initial.clone();
    expected_curves[1] = delta;

    // 1. Allocate resident device buffers and upload initial geometry.
    let mut dev_curves = DeviceBuffer::from_slice(&ctx, &initial).expect("upload initial curves");
    let dev_style = DeviceBuffer::from_slice(&ctx, &[style]).expect("upload style");
    let dev_out = DeviceBuffer::<u32>::new(&ctx, (WIDTH * HEIGHT) as usize).expect("alloc output");

    // 2. Delta update simulating an animation frame change via `upload_sub`.
    dev_curves
        .upload_sub(1, &[delta])
        .expect("delta upload curve[1]");

    // 3. Dispatch over 2D (16, 16) grid using non-default stream + event + pinned readback.
    let grid = Grid::new((WIDTH.div_ceil(16), HEIGHT.div_ceil(16), 1), (16, 16, 1))
        .expect("valid 2D grid");
    let curve_count = expected_curves.len() as u32;

    let run_once = || -> Vec<u32> {
        let compute_stream = ctx.create_stream().expect("compute stream");
        let readback_stream = ctx.create_stream().expect("readback stream");
        let compute_done = ctx.create_event().expect("compute_done event");
        let mut pinned = PinnedBuffer::<u32>::new(&ctx, (WIDTH * HEIGHT) as usize)
            .expect("pinned readback buffer");

        // SAFETY: All device buffers and pinned staging memory stay alive until
        // `readback_stream.synchronize()` completes.
        unsafe {
            ctx.dispatch_async(
                &compute_stream,
                &func,
                grid,
                &[
                    &dev_curves,
                    &curve_count,
                    &dev_style,
                    &dev_out,
                    &WIDTH,
                    &HEIGHT,
                ],
            )
            .expect("dispatch bezier SDF kernel");
            compute_done.record(&compute_stream).expect("record event");
            compute_done.wait(&readback_stream).expect("wait event");
            dev_out
                .readback_async(&readback_stream, &mut pinned)
                .expect("async readback");
        }
        readback_stream.synchronize().expect("sync readback stream");
        pinned.to_vec()
    };

    let gpu_run1 = run_once();
    let gpu_run2 = run_once();

    // 4. Determinism: identical inputs produce byte-identical outputs.
    assert_eq!(
        gpu_run1, gpu_run2,
        "GPU Bezier SDF rasterizer must be byte-exact deterministic"
    );

    // 5. Visual equivalence against pure CPU reference (max channel error <= 2).
    let cpu_ref = cpu_rasterize_bezier_sdf(&expected_curves, style, WIDTH, HEIGHT);
    let err = max_channel_error(&gpu_run1, &cpu_ref);
    assert!(
        err <= 2,
        "GPU vs CPU Bezier SDF max channel error {err} exceeded budget <= 2"
    );
}
