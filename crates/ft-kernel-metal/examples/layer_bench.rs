//! Per-op attribution for the fused encoder at turbo shapes
//! (d_model=1280, n_heads=20, d_ff=5120; 1,500 positions unless given).
//!
//! Times one command buffer of eight layers through `EncoderGpu::forward` (the
//! production path), then each op of the layer body alone in a command buffer,
//! eight times, so the wall time attributes per op.
//!
//! Usage: cargo run --release -p ft-kernel-metal --example layer_bench [reps] [positions]
//! The `FT_METAL_*` kernel switches of `fused` select the arms.

#[cfg(target_os = "macos")]
use ft_kernel_metal::fused::{Batch, EncoderGpu, GpuTensor, GpuWeightF16, LN_EPS, LayerWeightsRef};

#[cfg(target_os = "macos")]
const D: usize = 1280;
#[cfg(target_os = "macos")]
const NH: usize = 20;
#[cfg(target_os = "macos")]
const DFF: usize = 5120;
/// Layers in one command buffer of the production path.
#[cfg(target_os = "macos")]
const LAYERS: usize = 8;

#[cfg(target_os = "macos")]
fn v(n: usize, s: f32, o: f32) -> Vec<f32> {
    (0..n).map(|i| ((i % 13) as f32) * s - o).collect()
}

/// Best and median wall time of `reps` runs of `f`, in milliseconds.
#[cfg(target_os = "macos")]
fn time(reps: usize, mut f: impl FnMut()) -> (f64, f64) {
    let mut ms: Vec<f64> = (0..reps.max(1))
        .map(|_| {
            let t = std::time::Instant::now();
            f();
            t.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    ms.sort_by(f64::total_cmp);
    (ms[0], ms[ms.len() / 2])
}

#[cfg(target_os = "macos")]
fn main() {
    let arg = |n: usize, default: usize| -> usize {
        std::env::args()
            .nth(n)
            .and_then(|a| a.parse().ok())
            .unwrap_or(default)
    };
    let (reps, seq) = (arg(1, 5), arg(2, 1500));
    if !ft_kernel_metal::fused::is_available() {
        eprintln!("fused Metal pipelines unavailable");
        std::process::exit(1);
    }

    let x = v(seq * D, 0.002, 0.9);
    let ln_g = v(D, 0.001, -0.9); // ~1.0 gamma
    let ln_b = v(D, 0.0005, 0.02);
    let wq = v(D * D, 0.0004, 0.02);
    let wk = v(D * D, 0.0003, 0.015);
    let wv = v(D * D, 0.00035, 0.018);
    let wo = v(D * D, 0.0003, 0.017);
    let bias = v(D, 0.001, 0.01);
    let w1 = v(D * DFF, 0.0002, 0.01);
    let b1 = v(DFF, 0.0005, 0.005);
    let w2 = v(DFF * D, 0.0002, 0.01);

    let layers: Vec<LayerWeightsRef> = (0..LAYERS)
        .map(|_| LayerWeightsRef {
            ln1_g: &ln_g,
            ln1_b: &ln_b,
            wq: &wq,
            bq: &bias,
            wk: &wk,
            wv: &wv,
            bv: &bias,
            wo: &wo,
            bo: &bias,
            ln2_g: &ln_g,
            ln2_b: &ln_b,
            w1: &w1,
            b1: &b1,
            w2: &w2,
            b2: &bias,
        })
        .collect();
    let started = std::time::Instant::now();
    let enc = EncoderGpu::new(D, NH, DFF, &layers).expect("upload the layers");
    println!(
        "{LAYERS} layers uploaded in {:8.2} ms",
        started.elapsed().as_secs_f64() * 1e3
    );
    let (best, median) = time(reps, || {
        enc.forward(&x, seq).expect("command buffer");
    });
    println!(
        "{LAYERS} layers, {seq} positions (1 command buffer): best {best:8.2} ms, median {median:8.2} ms -> x32 layers = {:.2} s",
        best * 32.0 / LAYERS as f64 / 1e3
    );

    let up = |data: &[f32], r: usize, c: usize| GpuTensor::upload(data, r, c).expect("upload");
    let up16 = |data: &[f32], r: usize, c: usize| GpuWeightF16::upload(data, r, c).expect("upload");
    let (x, ln_g, ln_b) = (up(&x, seq, D), up(&ln_g, 1, D), up(&ln_b, 1, D));
    let (wq, wk, wv) = (up16(&wq, D, D), up16(&wk, D, D), up16(&wv, D, D));
    let (w1, w2) = (up16(&w1, D, DFF), up16(&w2, DFF, D));
    let (bias, b1) = (up(&bias, 1, D), up(&b1, 1, DFF));

    // Resident inputs at real magnitudes for the per-op rows.
    let b = Batch::new().unwrap();
    let n1 = b.layernorm(&x, &ln_g, &ln_b, LN_EPS);
    let q = b.matmul_bias_w16(&n1, &wq, Some(&bias));
    let k = b.matmul_bias_w16(&n1, &wk, None);
    let vv = b.matmul_bias_w16(&n1, &wv, Some(&bias));
    let fc = b.matmul_bias_w16(&n1, &w1, Some(&b1));
    b.finish().expect("command buffer");

    // Each op fills one command buffer with runs into the same output, as the
    // layers of the production path share theirs.
    println!("per op (mean of {LAYERS} in one command buffer):");
    let mut sum = 0.0;
    let mut row = |label: &str, times: f64, f: &dyn Fn(&Batch) -> GpuTensor| {
        let (best, median) = time(reps, || {
            let b = Batch::new().unwrap();
            for _ in 0..LAYERS {
                b.recycle([f(&b)]);
            }
            b.finish().expect("command buffer");
        });
        let (best, median) = (best / LAYERS as f64, median / LAYERS as f64);
        println!("  {label:<28} best {best:8.2} ms, median {median:8.2} ms");
        sum += best * times;
    };
    row("layernorm (x2)", 2.0, &|b| {
        b.layernorm(&x, &ln_g, &ln_b, LN_EPS)
    });
    row("matmul q, v (x2)", 2.0, &|b| {
        b.matmul_bias_w16(&n1, &wq, Some(&bias))
    });
    row("matmul k, out (x2)", 2.0, &|b| {
        b.matmul_bias_w16(&n1, &wk, None)
    });
    row("attention (20 heads)", 1.0, &|b| b.mha(&q, &k, &vv, NH));
    row("residual add + bias (x2)", 2.0, &|b| {
        b.add(&x, &q, Some(&bias))
    });
    row("matmul fc [1280->5120]", 1.0, &|b| {
        b.matmul_bias_w16(&n1, &w1, None)
    });
    row("gelu + bias [5120]", 1.0, &|b| b.gelu(&fc, Some(&b1)));
    row("matmul proj [5120->1280]", 1.0, &|b| {
        b.matmul_bias_w16(&fc, &w2, None)
    });
    println!("  {:<28} sum  {sum:8.2} ms", "(one layer)");
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("layer_bench requires macOS and a Metal device");
}
