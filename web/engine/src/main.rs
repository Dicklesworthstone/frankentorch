#![forbid(unsafe_code)]
//! The website's engine: real FrankenTorch sessions behind a JSON pipe.
//!
//! Built as a WASI command. The page writes one request to stdin, runs the
//! module once, and reads one response from stdout:
//!
//! ```text
//! {"op":"tape"}      a two-layer network, one backward pass, its steps and evidence
//! {"op":"train"}     a small classifier trained from scratch, with snapshots
//! {"op":"inplace"}   the saved-tensor version guard, tripped and not tripped
//! {"op":"parity"}    the cases from the parity casebook, computed by the engine
//! {"op":"digits_train"}    a classifier on real handwritten digits, exported as safetensors and ONNX
//! {"op":"digits_predict"}  one drawn digit: class probabilities and the gradient at each pixel
//! {"op":"newton"}    gradient descent against Newton's method with exact Hessians
//! {"op":"race"}      every optimizer in ft-optim, racing from one start on one surface
//! {"op":"filter"}    a 3 × 3 convolution kernel learned from an image and its filtered copy
//! {"op":"schedules"} every learning-rate scheduler in ft-optim, stepped through a run
//! ```
//!
//! Floats that JSON cannot carry (NaN, ±inf) travel as the strings "NaN",
//! "Infinity" and "-Infinity" in both directions. A request can also write −0 as
//! "-0", since JavaScript's JSON.stringify writes it as 0; a response writes it as -0.0.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Display;
use std::io::{Read, Write};

use ft_api::FrankenTorchSession;
use ft_autograd::{AutogradError, TensorNodeId};
use ft_core::{DType, DenseI64Tensor, DenseTensor, Device, ExecutionMode, TensorMeta};
use ft_nn::{Linear, Module, ReLU, Sequential};
use ft_optim::{
    ASGD, Adadelta, Adafactor, Adagrad, Adam, AdamW, Adamax, ChainedScheduler, ConstantLR,
    CosineAnnealingLR, CosineAnnealingWarmRestarts, CyclicLR, CyclicLRMode, ExponentialLR, LBFGS,
    LRScheduler, LambdaLR, LinearLR, MultiStepLR, MultiplicativeLR, Muon, NAdam, OneCycleLR,
    Optimizer, PolynomialLR, RAdam, RMSprop, ReduceLROnPlateau, Rprop, SGD, SequentialLR,
    SparseAdam, StepLR,
};
use ft_serialize::{
    OnnxActivation, OnnxLayerSpec, OnnxSequentialExportConfig, export_sequential_onnx_to_bytes,
    save_safetensors_to_bytes,
};
use serde_json::{Value, json};

/// Any engine error, as the message the page shows.
struct Fail(String);
impl<E: Display> From<E> for Fail {
    fn from(e: E) -> Self {
        Self(e.to_string())
    }
}
type Out = Result<Value, Fail>;

fn main() {
    // WASI has no threads. Rayon falls back to running on the current thread only when it builds
    // the global pool itself, so it must do that before a session asks for a sized pool (which
    // would fail and leave no pool at all).
    let _ = rayon::current_num_threads();
    let mut input = String::new();
    let response = match std::io::stdin().read_to_string(&mut input) {
        Ok(_) => match serde_json::from_str::<Value>(&input) {
            Ok(request) => run(&request),
            Err(e) => Err(Fail(format!("bad request: {e}"))),
        },
        Err(e) => Err(Fail(format!("stdin: {e}"))),
    };
    let body = response.unwrap_or_else(|Fail(message)| json!({ "error": message }));
    let mut stdout = std::io::stdout().lock();
    let _ = stdout.write_all(body.to_string().as_bytes());
    let _ = stdout.flush();
}

fn run(request: &Value) -> Out {
    match request["op"].as_str().unwrap_or("") {
        "tape" => tape(request),
        "train" => train(request),
        "inplace" => inplace(),
        "parity" => parity(request),
        "digits_train" => digits_train(request),
        "digits_predict" => digits_predict(request),
        "newton" => newton(request),
        "race" => race(request),
        "filter" => filter(request),
        "schedules" => schedules(request),
        other => Err(Fail(format!("unknown op {other:?}"))),
    }
}

/* ---------- JSON helpers ---------- */

fn num(v: f64) -> Value {
    if v.is_nan() {
        json!("NaN")
    } else if v.is_infinite() {
        json!(if v > 0.0 { "Infinity" } else { "-Infinity" })
    } else {
        json!(v)
    }
}
fn nums(values: &[f64]) -> Value {
    Value::Array(values.iter().copied().map(num).collect())
}
/// A value to five significant figures: plenty to draw with, and a fraction of the size in JSON.
/// Used for what the page draws and for per-step readouts it rounds to two figures (the filter lab's
/// kernel and gap); counts, results and fingerprints use the exact values.
fn short(v: f64) -> Value {
    if !v.is_finite() {
        return num(v);
    }
    format!("{v:.4e}").parse::<f64>().map_or_else(|_| num(v), |r| json!(r))
}
fn shorts(values: &[f64]) -> Value {
    Value::Array(values.iter().copied().map(short).collect())
}
fn float(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => match s.as_str() {
            "NaN" => Some(f64::NAN),
            "Infinity" => Some(f64::INFINITY),
            "-Infinity" => Some(f64::NEG_INFINITY),
            "-0" => Some(-0.0),
            other => other.parse().ok(),
        },
        _ => None,
    }
}
// A missing key takes its default; a key that is present must hold a value of the right kind, or the
// request is refused rather than quietly reinterpreted.
fn floats(request: &Value, key: &str, fallback: &[f64]) -> Result<Vec<f64>, Fail> {
    match &request[key] {
        Value::Null => Ok(fallback.to_vec()),
        Value::Array(a) => a
            .iter()
            .map(|v| float(v).ok_or_else(|| Fail(format!("{key}: {v} is not a number"))))
            .collect(),
        other => Err(Fail(format!(
            "{key} must be a list of numbers, not {other}"
        ))),
    }
}
fn scalar(request: &Value, key: &str, fallback: f64) -> Result<f64, Fail> {
    match &request[key] {
        Value::Null => Ok(fallback),
        v => float(v).ok_or_else(|| Fail(format!("{key}: {v} is not a number"))),
    }
}
/// A whole number, capped at `max`.
fn count(request: &Value, key: &str, fallback: usize, max: usize) -> Result<usize, Fail> {
    match &request[key] {
        Value::Null => Ok(fallback),
        v => v
            .as_u64()
            .map(|n| usize::try_from(n).unwrap_or(max).min(max))
            .ok_or_else(|| Fail(format!("{key}: {v} is not a whole number"))),
    }
}
fn mode(request: &Value) -> Result<ExecutionMode, Fail> {
    match &request["mode"] {
        Value::Null => Ok(ExecutionMode::Strict),
        v => match v.as_str() {
            Some("strict") => Ok(ExecutionMode::Strict),
            Some("hardened") => Ok(ExecutionMode::Hardened),
            _ => Err(Fail(format!("mode: {v} is not \"strict\" or \"hardened\""))),
        },
    }
}
/// FNV-1a over the exact bits of every value, so two runs that differ in any bit get different
/// fingerprints (short of a 64-bit collision).
fn fingerprint(values: &[f64]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for v in values {
        for byte in v.to_bits().to_le_bytes() {
            h ^= u64::from(byte);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    format!("{h:016x}")
}
fn evidence(session: &FrankenTorchSession) -> Value {
    Value::Array(
        session
            .evidence()
            .iter()
            .map(|e| json!({ "kind": format!("{:?}", e.kind), "summary": e.summary }))
            .collect(),
    )
}

/* ---------- tape: one backward pass, every step on the record ---------- */

fn tape(request: &Value) -> Out {
    let mut s = FrankenTorchSession::new(mode(request)?);
    let mut ids: Vec<TensorNodeId> = Vec::new();
    let mut nodes: Vec<Value> = Vec::new();
    let mut note = |id: TensorNodeId, name: &str, op: &str, inputs: &[TensorNodeId]| {
        ids.push(id);
        nodes.push(json!({
            "id": id.0,
            "name": name,
            "op": op,
            "inputs": inputs.iter().map(|i| i.0).collect::<Vec<_>>(),
        }));
    };
    let x = s.tensor_variable(floats(request, "x", &[0.8, -0.4])?, vec![1, 2], false)?;
    note(x, "x", "input", &[]);
    let w1 = s.tensor_variable(
        floats(request, "w1", &[0.6, -0.3, 0.9, 0.2, 0.7, -0.5])?,
        vec![2, 3],
        true,
    )?;
    note(w1, "W1", "parameter", &[]);
    let b1 = s.tensor_variable(floats(request, "b1", &[0.1, 0.05, -0.2])?, vec![1, 3], true)?;
    note(b1, "b1", "parameter", &[]);
    let w2 = s.tensor_variable(floats(request, "w2", &[0.7, -0.6, 0.4])?, vec![3, 1], true)?;
    note(w2, "W2", "parameter", &[]);
    let b2 = s.tensor_variable(floats(request, "b2", &[0.05])?, vec![1, 1], true)?;
    note(b2, "b2", "parameter", &[]);
    let target = s.tensor_variable(floats(request, "target", &[1.0])?, vec![1, 1], false)?;
    note(target, "y", "target", &[]);

    let h0 = s.tensor_matmul(x, w1)?;
    note(h0, "x·W1", "matmul", &[x, w1]);
    let h1 = s.tensor_add(h0, b1)?;
    note(h1, "+ b1", "add", &[h0, b1]);
    let a = s.tensor_relu(h1)?;
    note(a, "relu", "relu", &[h1]);
    let p0 = s.tensor_matmul(a, w2)?;
    note(p0, "·W2", "matmul", &[a, w2]);
    let pred = s.tensor_add(p0, b2)?;
    note(pred, "+ b2", "add", &[p0, b2]);
    let diff = s.tensor_sub(pred, target)?;
    note(diff, "ŷ − y", "sub", &[pred, target]);
    let sq = s.tensor_mul(diff, diff)?;
    note(sq, "square", "mul", &[diff, diff]);
    let loss = s.tensor_mean(sq)?;
    note(loss, "loss", "mean", &[sq]);

    let report = s.tensor_backward(loss)?;
    let mut values = serde_json::Map::new();
    let mut grads = serde_json::Map::new();
    for &id in &ids {
        values.insert(id.0.to_string(), nums(&s.tensor_values(id)?));
        if let Some(g) = s.tensor_gradient(&report, id) {
            grads.insert(id.0.to_string(), nums(g));
        }
    }
    let t = &report.telemetry;
    Ok(json!({
        "nodes": nodes,
        "values": values,
        "grads": grads,
        "steps": report.steps.iter().map(|st| json!({
            "node": st.node.0,
            "rule": st.rule,
            "len": st.incoming_grad_len,
        })).collect::<Vec<_>>(),
        "order": t.execution_order.iter().map(|n| n.0).collect::<Vec<_>>(),
        "dependencies": t.dependency_snapshot,
        "queue": { "pushes": t.queue_pushes, "pops": t.queue_pops, "max": t.max_queue_len },
        "evidence": evidence(&s),
        "fingerprint": fingerprint(
            &[w1, b1, w2, b2]
                .iter()
                .filter_map(|id| s.tensor_gradient(&report, *id))
                .flatten()
                .copied()
                .collect::<Vec<_>>(),
        ),
    }))
}

/* ---------- train: a classifier from scratch, in the browser ---------- */

fn optimizer(name: &str, params: Vec<TensorNodeId>, lr: f64) -> Result<Box<dyn Optimizer>, Fail> {
    Ok(match name {
        "adam" => Box::new(Adam::new(params, lr)),
        "sgd" => Box::new(SGD::new(params, lr).momentum(0.9)),
        "adamw" => Box::new(AdamW::new(params, lr)),
        "rmsprop" => Box::new(RMSprop::new(params, lr)),
        "adagrad" => Box::new(Adagrad::new(params, lr)),
        other => {
            return Err(Fail(format!(
                "optimizer: {other:?} is not one of adam, sgd, adamw, rmsprop, adagrad"
            )));
        }
    })
}

fn train(request: &Value) -> Out {
    let xs = floats(request, "xs", &[])?;
    let ys = floats(request, "ys", &[])?;
    let n = ys.len();
    if n == 0 || xs.len() != 2 * n {
        return Err(Fail("train needs xs (2n values) and ys (n labels)".into()));
    }
    let hidden = count(request, "hidden", 16, 64)?.max(1);
    let steps = count(request, "steps", 300, 2000)?;
    let every = count(request, "every", 20, 2000)?.max(1);
    let grid = count(request, "grid", 40, 96)?.max(2);
    let extent = scalar(request, "extent", 1.6)?;
    let lr = scalar(request, "lr", 0.03)?;
    let seed = match &request["seed"] {
        Value::Null => 7,
        v => v
            .as_u64()
            .ok_or_else(|| Fail(format!("seed: {v} is not a whole number")))?,
    };
    let name = match &request["optimizer"] {
        Value::Null => "adam",
        v => v
            .as_str()
            .ok_or_else(|| Fail(format!("optimizer: {v} is not a name")))?,
    };

    let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
    s.manual_seed(seed);
    let l1 = Linear::new(&mut s, 2, hidden, true)?;
    let l2 = Linear::new(&mut s, hidden, hidden, true)?;
    let l3 = Linear::new(&mut s, hidden, 1, true)?;
    let mut params = l1.parameters();
    params.extend(l2.parameters());
    params.extend(l3.parameters());
    let x = s.tensor_variable(xs, vec![n, 2], false)?;
    let y = s.tensor_variable(ys.clone(), vec![n, 1], false)?;
    // The centres of a grid × grid field over [−extent, extent]², row by row from the top, so y falls
    // as the row number rises (the page draws row 0 at the top).
    let mut cells = Vec::with_capacity(grid * grid * 2);
    let span = |i: usize| -extent + 2.0 * extent * (i as f64 + 0.5) / grid as f64;
    for row in 0..grid {
        for col in 0..grid {
            cells.push(span(col));
            cells.push(-span(row));
        }
    }
    let g = s.tensor_variable(cells, vec![grid * grid, 2], false)?;
    let mut opt = optimizer(name, params.clone(), lr)?;
    let boundary = s.autograd_graph_node_count();

    let forward =
        |s: &mut FrankenTorchSession, input: TensorNodeId| -> Result<TensorNodeId, Fail> {
            let h = l1.forward(s, input)?;
            let h = s.tensor_tanh(h)?;
            let h = l2.forward(s, h)?;
            let h = s.tensor_tanh(h)?;
            Ok(l3.forward(s, h)?)
        };

    // Entry i of `losses` and of `accuracy` both describe the model after i updates: steps + 1 of each.
    let mut losses = Vec::with_capacity(steps + 1);
    let mut accuracy = Vec::with_capacity(steps + 1);
    let mut snaps = Vec::new();
    for step in 0..=steps {
        let logits = forward(&mut s, x)?;
        let z = s.tensor_values(logits)?;
        let right = z
            .iter()
            .zip(&ys)
            .filter(|(zi, yi)| (**zi > 0.0) == (**yi > 0.5))
            .count();
        let loss = s.bce_with_logits_loss(logits, y)?;
        losses.push(num(s.tensor_values(loss)?[0]));
        accuracy.push(right as f64 / n as f64);
        if step % every == 0 || step == steps {
            let field = s.with_no_grad(|s| -> Result<Vec<f64>, Fail> {
                let out = forward(s, g)?;
                Ok(s.tensor_values(out)?)
            })?;
            let shades: Vec<u8> = field
                .iter()
                .map(|v| {
                    let p = 1.0 / (1.0 + (-v).exp());
                    // Rounded to a byte: enough for a shade, and a small response.
                    (p * 255.0).round().clamp(0.0, 255.0) as u8
                })
                .collect();
            snaps.push(json!({ "step": step, "p": shades }));
        }
        if step == steps {
            s.truncate_autograd_graph(boundary);
            break;
        }
        opt.zero_grad(&mut s)?;
        let report = s.tensor_backward(loss)?;
        opt.step(&mut s, &report)?;
        drop(report);
        s.truncate_autograd_graph(boundary);
    }
    let mut weights = Vec::new();
    for p in &params {
        weights.extend(s.tensor_values(*p)?);
    }
    Ok(json!({
        "losses": losses,
        "accuracy": accuracy,
        "snaps": snaps,
        "grid": grid,
        "parameters": weights.len(),
        "fingerprint": fingerprint(&weights),
    }))
}

/* ---------- inplace: the saved-tensor version guard ---------- */

fn guarded(mutate_first: bool) -> Out {
    let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
    let a = s.tensor_variable(vec![2.0, 3.0], vec![2], true)?;
    let b = s.tensor_variable(vec![4.0, 5.0], vec![2], false)?;
    let c = s.tensor_mul(a, b)?;
    let loss = s.tensor_sum(c)?;
    let two = s.tensor_variable(vec![2.0, 2.0], vec![2], false)?;
    if mutate_first {
        s.tensor_mul_(b, two)?;
    }
    match s.tensor_backward(loss) {
        Ok(report) => {
            let grad = s
                .tensor_gradient(&report, a)
                .map(<[f64]>::to_vec)
                .unwrap_or_default();
            if !mutate_first {
                s.tensor_mul_(b, two)?;
            }
            Ok(json!({ "ok": true, "grad": nums(&grad), "b": nums(&s.tensor_values(b)?) }))
        }
        Err(e) => {
            Ok(json!({ "ok": false, "error": e.to_string(), "b": nums(&s.tensor_values(b)?) }))
        }
    }
}

fn inplace() -> Out {
    Ok(json!({ "before": guarded(true)?, "after": guarded(false)? }))
}

/* ---------- parity: the casebook, computed by the engine ---------- */

fn parity(request: &Value) -> Out {
    let mut s = FrankenTorchSession::new(ExecutionMode::Strict);

    // pow with a tensor exponent: powf, never exp(e·ln x).
    let base = floats(request, "pow_base", &[-2.0, -2.0, -8.0, 2.0, 3.0])?;
    let exps = floats(request, "pow_exp", &[3.0, 2.0, 1.0, 3.0, 2.0])?;
    let bn = base.len();
    let bt = s.tensor_variable(base, vec![bn], false)?;
    let et = s.tensor_variable(exps, vec![bn], false)?;
    let pow = s.tensor_pow_tensor(bt, et)?;

    // remainder: fmod-based, then shifted into the divisor's sign.
    let ra = floats(request, "rem_a", &[1e17, 0.7, 5.3, -7.5, 5.0])?;
    let rb = floats(request, "rem_b", &[3.0, 0.1, 0.2, 2.0, -3.0])?;
    let rn = ra.len();
    let at = s.tensor_variable(ra, vec![rn], false)?;
    let btt = s.tensor_variable(rb, vec![rn], false)?;
    let rem = s.tensor_remainder(at, btt)?;

    // addcdiv: input + (value·t1)/t2, scaled before dividing.
    let input = floats(request, "acd_in", &[])?;
    let t1 = floats(request, "acd_t1", &[])?;
    let t2 = floats(request, "acd_t2", &[])?;
    let value = scalar(request, "acd_value", 0.5)?;
    if input.len() != t1.len() || t1.len() != t2.len() {
        return Err(Fail(
            "acd_in, acd_t1 and acd_t2 must have the same length".into(),
        ));
    }
    let acd = if input.is_empty() {
        Vec::new()
    } else {
        let k = input.len();
        let i = s.tensor_variable(input, vec![k], false)?;
        let p = s.tensor_variable(t1, vec![k], false)?;
        let q = s.tensor_variable(t2, vec![k], false)?;
        let out = s.tensor_addcdiv(i, p, q, value)?;
        s.tensor_values(out)?
    };

    // max_pool1d over windows that hold NaN.
    let pool_in = floats(
        request,
        "pool",
        &[1.0, f64::NAN, 3.0, 4.0, f64::NAN, f64::NAN, 2.0, 0.5],
    )?;
    let pn = pool_in.len();
    let pt = s.tensor_variable(pool_in, vec![1, 1, pn], false)?;
    let pooled = s.tensor_max_pool1d(pt, 2, 2)?;

    // The sign of a zero gradient: d/dx sum(x · −0.0).
    let zx = s.tensor_variable(vec![1.0, 2.0], vec![2], true)?;
    let zc = s.tensor_variable(vec![-0.0, -0.0], vec![2], false)?;
    let zp = s.tensor_mul(zx, zc)?;
    let zl = s.tensor_sum(zp)?;
    let zr = s.tensor_backward(zl)?;
    let zero_grad = s
        .tensor_gradient(&zr, zx)
        .map(<[f64]>::to_vec)
        .unwrap_or_default();

    // cdist(x, x): a point's distance to itself.
    let rows = count(request, "cd_rows", 8, 64)?.max(1);
    let cols = count(request, "cd_cols", 16, 64)?.max(1);
    let cd_in = floats(request, "cd_x", &[])?;
    if !cd_in.is_empty() && cd_in.len() != rows * cols {
        return Err(Fail(format!(
            "cd_x must hold cd_rows × cd_cols = {} values",
            rows * cols
        )));
    }
    let diag = if !cd_in.is_empty() {
        let single: Vec<f32> = cd_in.iter().map(|v| *v as f32).collect();
        let xt = s.tensor_variable_f32(single, vec![rows, cols], false)?;
        let d = s.tensor_cdist(xt, xt, 2.0)?;
        let all = s.tensor_values_f32(d)?;
        (0..rows).map(|r| f64::from(all[r * rows + r])).collect()
    } else {
        Vec::new()
    };

    Ok(json!({
        "pow": nums(&s.tensor_values(pow)?),
        "remainder": nums(&s.tensor_values(rem)?),
        "addcdiv": nums(&acd),
        "maxpool": nums(&s.tensor_values(pooled)?),
        "zero_grad": nums(&zero_grad),
        "zero_grad_bits": zero_grad.iter().map(|g| format!("{:016x}", g.to_bits())).collect::<Vec<_>>(),
        "cdist_diag": nums(&diag),
    }))
}

/* ---------- digits: a classifier on real handwriting ---------- */

const PIXELS: usize = 64;
const CLASSES: usize = 10;

/// PyTorch's `nn.Sequential(nn.Linear(64, h), nn.ReLU(), nn.Linear(h, 10))`, with the same state-dict
/// keys: `0.weight`, `0.bias`, `2.weight` and `2.bias`.
fn digits_net(s: &mut FrankenTorchSession, hidden: usize) -> Result<Sequential, Fail> {
    let mut net = Sequential::new();
    net.push(Box::new(Linear::new(s, PIXELS, hidden, true)?));
    net.push(Box::new(ReLU));
    net.push(Box::new(Linear::new(s, hidden, CLASSES, true)?));
    Ok(net)
}

/// Rows of 64 pixel counts, 0 to 16 as the dataset gives them, scaled to 0 to 1.
fn pixels(request: &Value, key: &str) -> Result<(Vec<f64>, usize), Fail> {
    let raw = floats(request, key, &[])?;
    if raw.is_empty() || !raw.len().is_multiple_of(PIXELS) {
        return Err(Fail(format!("{key} must hold rows of {PIXELS} pixels")));
    }
    Ok((raw.iter().map(|v| v / 16.0).collect(), raw.len() / PIXELS))
}

fn digit_labels(request: &Value, key: &str, rows: usize) -> Result<Vec<usize>, Fail> {
    let raw = floats(request, key, &[])?;
    if raw.len() != rows {
        return Err(Fail(format!("{key} must hold one label per row")));
    }
    raw.iter()
        .map(|&v| {
            if v.fract() == 0.0 && (0.0..10.0).contains(&v) {
                Ok(v as usize)
            } else {
                Err(Fail(format!("{key}: {v} is not a digit")))
            }
        })
        .collect()
}

/// The predicted class of each row of ten logits.
fn argmax_rows(logits: &[f64]) -> Vec<usize> {
    logits
        .chunks(CLASSES)
        .map(|row| {
            let mut best = 0;
            for (i, v) in row.iter().enumerate() {
                if *v > row[best] {
                    best = i;
                }
            }
            best
        })
        .collect()
}

fn share(predicted: &[usize], truth: &[usize]) -> f64 {
    let right = predicted.iter().zip(truth).filter(|(p, t)| p == t).count();
    right as f64 / truth.len() as f64
}

fn digits_train(request: &Value) -> Out {
    let (xs, n) = pixels(request, "train_x")?;
    let ys = digit_labels(request, "train_y", n)?;
    let (txs, tn) = pixels(request, "test_x")?;
    let tys = digit_labels(request, "test_y", tn)?;
    let hidden = count(request, "hidden", 32, 128)?.max(1);
    let steps = count(request, "steps", 120, 1000)?;
    let every = count(request, "every", 10, 1000)?.max(1);
    let lr = scalar(request, "lr", 0.01)?;
    let seed = match &request["seed"] {
        Value::Null => 7,
        v => v
            .as_u64()
            .ok_or_else(|| Fail(format!("seed: {v} is not a whole number")))?,
    };

    let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
    s.manual_seed(seed);
    let net = digits_net(&mut s, hidden)?;
    let x = s.tensor_variable(xs, vec![n, PIXELS], false)?;
    let tx = s.tensor_variable(txs, vec![tn, PIXELS], false)?;
    let y = DenseI64Tensor::from_storage(
        TensorMeta::from_shape(vec![n], DType::I64, Device::Cpu),
        ys.iter().map(|&c| c as i64).collect(),
    )?;
    let mut opt = Adam::new(net.parameters(), lr);
    let boundary = s.autograd_graph_node_count();

    let mut losses = Vec::with_capacity(steps + 1);
    let mut curve = Vec::new();
    let mut test_pred = Vec::new();
    for step in 0..=steps {
        let logits = net.forward(&mut s, x)?;
        let loss = s.cross_entropy_loss(logits, &y)?;
        losses.push(num(s.tensor_values(loss)?[0]));
        if step % every == 0 || step == steps {
            let train = share(&argmax_rows(&s.tensor_values(logits)?), &ys);
            test_pred = s.with_no_grad(|s| -> Result<Vec<usize>, Fail> {
                let out = net.forward(s, tx)?;
                Ok(argmax_rows(&s.tensor_values(out)?))
            })?;
            curve.push(json!({ "step": step, "train": train, "test": share(&test_pred, &tys) }));
        }
        if step == steps {
            s.truncate_autograd_graph(boundary);
            break;
        }
        opt.zero_grad(&mut s)?;
        let report = s.tensor_backward(loss)?;
        opt.step(&mut s, &report)?;
        drop(report);
        s.truncate_autograd_graph(boundary);
    }

    // Rows are the true digit, columns the network's answer, over the held-out test set.
    let mut confusion = vec![[0_usize; CLASSES]; CLASSES];
    for (t, p) in tys.iter().zip(&test_pred) {
        confusion[*t][*p] += 1;
    }
    let state = net.state_dict(&s)?;
    let mut weights = Vec::new();
    let mut all = Vec::new();
    for (name, tensor) in &state {
        let values = tensor.contiguous_values()?;
        all.extend_from_slice(values);
        weights.push(json!({ "name": name, "shape": tensor.meta().shape(), "values": nums(values) }));
    }
    let (safetensors, onnx) = export(&state)?;
    Ok(json!({
        "losses": losses,
        "curve": curve,
        "confusion": confusion,
        "predicted": test_pred,
        "hidden": hidden,
        "parameters": all.len(),
        "weights": weights,
        "fingerprint": fingerprint(&all),
        "safetensors": safetensors,
        "onnx": onnx,
    }))
}

/// The trained network as files: safetensors with PyTorch's keys, and an ONNX graph of the same layers.
fn export(state: &BTreeMap<String, DenseTensor>) -> Result<(String, String), Fail> {
    let meta = HashMap::from([
        ("format".to_string(), "pt".to_string()),
        ("producer".to_string(), "FrankenTorch, compiled to WebAssembly".to_string()),
    ]);
    let safetensors = save_safetensors_to_bytes(state, Some(&meta))?;
    let get = |k: &str| {
        state
            .get(k)
            .cloned()
            .ok_or_else(|| Fail(format!("the state dict has no {k}")))
    };
    let layers = vec![
        OnnxLayerSpec::Linear {
            name: "fc1".into(),
            weight: get("0.weight")?,
            bias: Some(get("0.bias")?),
        },
        OnnxLayerSpec::Activation {
            name: "relu".into(),
            kind: OnnxActivation::Relu,
        },
        OnnxLayerSpec::Linear {
            name: "fc2".into(),
            weight: get("2.weight")?,
            bias: Some(get("2.bias")?),
        },
    ];
    let config = OnnxSequentialExportConfig::new("frankentorch_digits", "pixels", "logits");
    let onnx = export_sequential_onnx_to_bytes(&config, &layers)?;
    Ok((base64(&safetensors), base64(&onnx)))
}

/// Standard base64 with padding, so the page can turn the bytes back into a file.
fn base64(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            chunk.get(1).copied().unwrap_or(0),
            chunk.get(2).copied().unwrap_or(0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(char::from(T[((n >> (18 - 6 * i)) & 63) as usize]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

fn digits_predict(request: &Value) -> Out {
    let (image, rows) = pixels(request, "image")?;
    if rows != 1 {
        return Err(Fail("image must hold one row of 64 pixels".into()));
    }
    let mut state = BTreeMap::new();
    let list = request["weights"]
        .as_array()
        .ok_or_else(|| Fail("weights must be a list".into()))?;
    for w in list {
        let name = w["name"]
            .as_str()
            .ok_or_else(|| Fail("each weight needs a name".into()))?;
        let shape = w["shape"]
            .as_array()
            .ok_or_else(|| Fail(format!("{name} needs a shape")))?
            .iter()
            .map(|d| {
                d.as_u64()
                    .and_then(|d| usize::try_from(d).ok())
                    .ok_or_else(|| Fail(format!("{name}: bad shape")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let values = floats(w, "values", &[])?;
        let meta = TensorMeta::from_shape(shape, DType::F64, Device::Cpu);
        state.insert(name.to_string(), DenseTensor::from_storage(meta, values)?);
    }
    let hidden = state
        .get("0.weight")
        .and_then(|t| t.meta().shape().first().copied())
        .ok_or_else(|| Fail("weights need 0.weight".into()))?;

    let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
    let net = digits_net(&mut s, hidden)?;
    net.load_state_dict(&mut s, &state, true)?;
    let x = s.tensor_variable(image, vec![1, PIXELS], true)?;
    let logits = net.forward(&mut s, x)?;
    let probs = s.tensor_softmax(logits, 1)?;
    let p = s.tensor_values(probs)?;
    let top = argmax_rows(&s.tensor_values(logits)?)[0];
    // The gradient of the winning logit with respect to each pixel: where more ink would raise it.
    let mut pick = vec![0.0; CLASSES];
    pick[top] = 1.0;
    let mask = s.tensor_variable(pick, vec![1, CLASSES], false)?;
    let chosen = s.tensor_mul(logits, mask)?;
    let score = s.tensor_sum(chosen)?;
    let report = s.tensor_backward(score)?;
    let grad = s
        .tensor_gradient(&report, x)
        .map(<[f64]>::to_vec)
        .unwrap_or_default();
    Ok(json!({ "probs": nums(&p), "top": top, "saliency": nums(&grad) }))
}

/* ---------- newton: second derivatives, exactly ---------- */

/// The surfaces the lab draws, named as the page names them.
#[derive(Clone, Copy)]
enum Kind {
    Rosenbrock,
    Bowl,
    Himmelblau,
}

fn kind_of(name: &str) -> Result<Kind, Fail> {
    match name {
        "rosenbrock" => Ok(Kind::Rosenbrock),
        "bowl" => Ok(Kind::Bowl),
        "himmelblau" => Ok(Kind::Himmelblau),
        other => Err(Fail(format!(
            "surface: {other:?} is not \"rosenbrock\", \"bowl\" or \"himmelblau\""
        ))),
    }
}

/// The surface named in a request ("rosenbrock" when none is).
fn surface_name(request: &Value) -> Result<(&str, Kind), Fail> {
    let name = match &request["surface"] {
        Value::Null => "rosenbrock",
        v => v
            .as_str()
            .ok_or_else(|| Fail(format!("surface: {v} is not a name")))?,
    };
    Ok((name, kind_of(name)?))
}

/// The surface at (a, b), from session ops, so autograd can differentiate it twice. `a` and `b` can
/// be scalars or whole grids: every op here is elementwise.
fn surface_at(
    s: &mut FrankenTorchSession,
    kind: Kind,
    a: TensorNodeId,
    b: TensorNodeId,
) -> Result<TensorNodeId, AutogradError> {
    match kind {
        // Rosenbrock's valley, (1 − a)² + 100 (b − a²)², lowest at (1, 1).
        Kind::Rosenbrock => {
            let one = s.tensor_scalar(1.0, false)?;
            let d = s.tensor_sub(one, a)?;
            let t1 = s.tensor_square(d)?;
            let a2 = s.tensor_square(a)?;
            let e = s.tensor_sub(b, a2)?;
            let e2 = s.tensor_square(e)?;
            let t2 = s.tensor_mul_scalar(e2, 100.0)?;
            s.tensor_add(t1, t2)
        }
        // A narrow bowl, (a² + 25 b²) / 2, lowest at (0, 0) and 25 times steeper across than along.
        Kind::Bowl => {
            let a2 = s.tensor_square(a)?;
            let b2 = s.tensor_square(b)?;
            let b25 = s.tensor_mul_scalar(b2, 25.0)?;
            let sum = s.tensor_add(a2, b25)?;
            s.tensor_mul_scalar(sum, 0.5)
        }
        // Himmelblau's function, (a² + b − 11)² + (a + b² − 7)²: four valleys, each with f = 0 at its floor.
        Kind::Himmelblau => {
            let a2 = s.tensor_square(a)?;
            let u0 = s.tensor_add(a2, b)?;
            let eleven = s.tensor_scalar(11.0, false)?;
            let u = s.tensor_sub(u0, eleven)?;
            let u2 = s.tensor_square(u)?;
            let b2 = s.tensor_square(b)?;
            let v0 = s.tensor_add(a, b2)?;
            let seven = s.tensor_scalar(7.0, false)?;
            let v = s.tensor_sub(v0, seven)?;
            let v2 = s.tensor_square(v)?;
            s.tensor_add(u2, v2)
        }
    }
}

/// The surface at the point p = [a, b] (or a 1 × 2 matrix holding it), as a scalar node that depends on p.
fn surface(
    s: &mut FrankenTorchSession,
    kind: Kind,
    p: TensorNodeId,
) -> Result<TensorNodeId, AutogradError> {
    let ex = s.tensor_variable(vec![1.0, 0.0], vec![2], false)?;
    let ey = s.tensor_variable(vec![0.0, 1.0], vec![2], false)?;
    let pa = s.tensor_mul(p, ex)?;
    let a = s.tensor_sum(pa)?;
    let pb = s.tensor_mul(p, ey)?;
    let b = s.tensor_sum(pb)?;
    surface_at(s, kind, a, b)
}

/// The surface over a window, row by row from the top: one pass over every grid point at once.
fn surface_field(kind: Kind, grid: usize, window: [f64; 4]) -> Result<Vec<f64>, Fail> {
    let [x0, x1, y0, y1] = window;
    let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
    let (mut gx, mut gy) = (Vec::with_capacity(grid * grid), Vec::with_capacity(grid * grid));
    for row in 0..grid {
        for col in 0..grid {
            gx.push(x0 + (x1 - x0) * col as f64 / (grid - 1) as f64);
            gy.push(y1 - (y1 - y0) * row as f64 / (grid - 1) as f64);
        }
    }
    let a = s.tensor_variable(gx, vec![grid * grid], false)?;
    let b = s.tensor_variable(gy, vec![grid * grid], false)?;
    let field = surface_at(&mut s, kind, a, b)?;
    Ok(s.tensor_values(field)?)
}

fn window_of(request: &Value, fallback: &[f64]) -> Result<[f64; 4], Fail> {
    match floats(request, "window", fallback)?.as_slice() {
        [x0, x1, y0, y1] => Ok([*x0, *x1, *y0, *y1]),
        _ => Err(Fail("window must be [x0, x1, y0, y1]".into())),
    }
}

/// f and its gradient at q, from one backward pass.
fn gradient_at(
    s: &mut FrankenTorchSession,
    kind: Kind,
    q: [f64; 2],
) -> Result<(f64, [f64; 2]), Fail> {
    let p = s.tensor_variable(q.to_vec(), vec![2], true)?;
    let f = surface(s, kind, p)?;
    let value = s.tensor_values(f)?[0];
    let report = s.tensor_backward(f)?;
    let g = s
        .tensor_gradient(&report, p)
        .map(<[f64]>::to_vec)
        .unwrap_or_default();
    match g.as_slice() {
        [ga, gb] => Ok((value, [*ga, *gb])),
        _ => Err(Fail("the gradient did not reach the point".into())),
    }
}

fn newton(request: &Value) -> Out {
    let (name, kind) = surface_name(request)?;
    let start = floats(request, "start", &[-1.2, 1.0])?;
    let [a0, b0] = start.as_slice() else {
        return Err(Fail("start must be [a, b]".into()));
    };
    let (a0, b0) = (*a0, *b0);
    let fallback_lr = if name == "bowl" { 0.07 } else { 0.001 };
    let lr = scalar(request, "lr", fallback_lr)?;
    let gd_steps = count(request, "gd_steps", 2000, 20000)?;
    let newton_steps = count(request, "newton_steps", 20, 100)?;
    let grid = count(request, "grid", 96, 200)?.max(2);
    let window = window_of(request, &[-2.0, 2.0, -1.0, 3.0])?;
    let close = |f: f64| f.abs() < 1e-10;

    // Gradient descent: one backward pass per step. A fresh session every 500 steps keeps the
    // evidence ledger small.
    let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
    let mut q = [a0, b0];
    let mut gd = Vec::new();
    let mut gd_ran = 0;
    for k in 0..=gd_steps {
        if k % 500 == 0 {
            s = FrankenTorchSession::new(ExecutionMode::Strict);
        }
        let (f, g) = gradient_at(&mut s, kind, q)?;
        // Every step near the start, then every tenth, so the path stays a few hundred points.
        if k < 100 || k % 10 == 0 || k == gd_steps || close(f) {
            gd.push(json!([num(q[0]), num(q[1]), num(f)]));
        }
        gd_ran = k;
        if k == gd_steps || close(f) || !f.is_finite() {
            break;
        }
        q = [q[0] - lr * g[0], q[1] - lr * g[1]];
    }

    // Newton: the exact Hessian from a double backward pass, then a linear solve for the step.
    let mut q = [a0, b0];
    let mut path = Vec::new();
    let mut stopped = None;
    for _ in 0..=newton_steps {
        let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
        let (f, g) = gradient_at(&mut s, kind, q)?;
        let p = s.tensor_variable(q.to_vec(), vec![2], true)?;
        let fp = surface(&mut s, kind, p)?;
        let h = s.tensor_functional_hessian(fp, p)?;
        path.push(json!({ "at": [num(q[0]), num(q[1])], "f": num(f), "grad": [num(g[0]), num(g[1])], "hessian": nums(&h) }));
        if close(f) || g[0].hypot(g[1]) < 1e-12 {
            break;
        }
        let ht = s.tensor_variable(h, vec![2, 2], false)?;
        let gt = s.tensor_variable(g.to_vec(), vec![2], false)?;
        match s.tensor_linalg_solve(ht, gt).map_err(Fail::from).and_then(|d| Ok(s.tensor_values(d)?)) {
            Ok(d) if d.iter().all(|v| v.is_finite()) => q = [q[0] - d[0], q[1] - d[1]],
            Ok(_) => {
                stopped = Some("the Hessian is singular here".to_string());
                break;
            }
            Err(Fail(e)) => {
                stopped = Some(e);
                break;
            }
        }
    }

    // The surface over the window, for the contours.
    let values = surface_field(kind, grid, window)?;

    Ok(json!({
        "surface": name,
        "lr": lr,
        "gd": gd,
        "gd_steps": gd_ran,
        "newton": path,
        "stopped": stopped,
        "grid": grid,
        "window": window,
        "field": nums(&values),
    }))
}

/* ---------- race: every optimizer in ft-optim, from one start ---------- */

/// One of ft-optim's optimizers by name, at the given step size and PyTorch's defaults for everything
/// else (SGD gets momentum 0.9). LBFGS steps through a closure, so the race runs it separately, and not at
/// PyTorch's defaults: one iteration a step, with ft-optim's default strong-Wolfe line search.
fn racer(name: &str, params: Vec<TensorNodeId>, lr: f64) -> Result<Box<dyn Optimizer>, Fail> {
    Ok(match name {
        "SGD" => Box::new(SGD::new(params, lr).momentum(0.9)),
        "ASGD" => Box::new(ASGD::new(params, lr)),
        "Adam" => Box::new(Adam::new(params, lr)),
        "AdamW" => Box::new(AdamW::new(params, lr)),
        "NAdam" => Box::new(NAdam::new(params, lr)),
        "RAdam" => Box::new(RAdam::new(params, lr)),
        "Adamax" => Box::new(Adamax::new(params, lr)),
        "SparseAdam" => Box::new(SparseAdam::new(params, lr)),
        "Adagrad" => Box::new(Adagrad::new(params, lr)),
        "Adadelta" => Box::new(Adadelta::new(params, lr)),
        "Adafactor" => Box::new(Adafactor::new(params, lr)),
        "RMSprop" => Box::new(RMSprop::new(params, lr)),
        "Rprop" => Box::new(Rprop::new(params, lr)),
        "Muon" => Box::new(Muon::new(params, lr)),
        other => return Err(Fail(format!("optimizer: {other:?} is not one ft-optim has"))),
    })
}

/// One racer's run: the point and f before every step, while f stays finite.
struct Lap {
    path: Vec<f64>,
    evals: usize,
    stopped: Option<String>,
}

fn run_racer(kind: Kind, name: &str, lr: f64, start: [f64; 2], steps: usize) -> Result<Lap, Fail> {
    let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
    // Muon updates matrices only, so every racer gets the point as a 1 × 2 matrix.
    let p = s.tensor_variable(start.to_vec(), vec![1, 2], true)?;
    let boundary = s.autograd_graph_node_count();
    let mut path = Vec::with_capacity(3 * (steps + 1));
    let mut evals = 0;
    let mut stopped = None;
    // LBFGS takes one iteration a step, with its strong-Wolfe line search.
    let mut lbfgs = (name == "LBFGS").then(|| LBFGS::new(vec![p], lr).max_iter(1));
    let mut opt = if lbfgs.is_some() {
        None
    } else {
        Some(racer(name, vec![p], lr)?)
    };
    for k in 0..=steps {
        s.truncate_autograd_graph(boundary);
        let q = s.tensor_values(p)?;
        let f = s.with_no_grad(|s| -> Result<f64, AutogradError> {
            let f = surface(s, kind, p)?;
            Ok(s.tensor_values(f)?[0])
        })?;
        path.extend([q[0], q[1], f]);
        if k == steps || !f.is_finite() {
            break;
        }
        let stepped = if let Some(opt) = lbfgs.as_mut() {
            let mut closure = |s: &mut FrankenTorchSession| -> Result<f64, AutogradError> {
                evals += 1;
                s.truncate_autograd_graph(boundary);
                s.tensor_zero_grads(&[p])?;
                let f = surface(s, kind, p)?;
                let value = s.tensor_values(f)?[0];
                s.tensor_backward(f)?;
                Ok(value)
            };
            opt.step_with_closure(&mut s, &mut closure).map(|_| ())
        } else if let Some(opt) = opt.as_mut() {
            evals += 1;
            opt.zero_grad(&mut s)
                .and_then(|()| surface(&mut s, kind, p))
                .and_then(|f| s.tensor_backward(f))
                .and_then(|report| opt.step(&mut s, &report))
        } else {
            Ok(())
        };
        if let Err(e) = stepped {
            stopped = Some(e.to_string());
            break;
        }
    }
    Ok(Lap {
        path,
        evals,
        stopped,
    })
}

fn race(request: &Value) -> Out {
    let (name, kind) = surface_name(request)?;
    let start = match floats(request, "start", &[-1.2, 1.0])?.as_slice() {
        [a, b] => [*a, *b],
        _ => return Err(Fail("start must be [a, b]".into())),
    };
    let steps = count(request, "steps", 300, 3000)?;
    let target = scalar(request, "target", 1e-4)?;
    let grid = count(request, "grid", 0, 200)?;
    let window = window_of(request, &[-2.0, 2.0, -1.0, 3.0])?;
    let list = request["racers"]
        .as_array()
        .ok_or_else(|| Fail("racers must be a list of { name, lr }".into()))?;
    if list.is_empty() || list.len() > 24 {
        return Err(Fail("racers must list 1 to 24 optimizers".into()));
    }
    let mut racers = Vec::with_capacity(list.len());
    let mut all = Vec::new();
    for r in list {
        let who = r["name"]
            .as_str()
            .ok_or_else(|| Fail("each racer needs a name".into()))?;
        let lr = scalar(r, "lr", 0.01)?;
        let lap = run_racer(kind, who, lr, start, steps)?;
        let fs: Vec<f64> = lap.path.chunks(3).map(|c| c[2]).collect();
        // The first step at which f is below the target, and the lowest f reached.
        let reached = fs.iter().position(|f| *f < target);
        let best = fs.iter().copied().fold(f64::INFINITY, f64::min);
        all.extend_from_slice(&lap.path);
        racers.push(json!({
            "name": who,
            "lr": lr,
            "path": shorts(&lap.path),
            "reached": reached,
            "last": num(*fs.last().unwrap_or(&f64::NAN)),
            "best": num(best),
            "evals": lap.evals,
            "stopped": lap.stopped,
        }));
    }
    let field = if grid >= 2 {
        shorts(&surface_field(kind, grid, window)?)
    } else {
        json!([])
    };
    Ok(json!({
        "surface": name,
        "start": start,
        "steps": steps,
        "target": target,
        "racers": racers,
        "grid": grid,
        "window": window,
        "field": field,
        "fingerprint": fingerprint(&all),
    }))
}

/* ---------- filter: a convolution kernel, learned by gradient descent ---------- */

/// Values as bytes for the page to show, mapping [lo, hi] onto 0 to 255, as base64.
fn shades(values: &[f64], lo: f64, hi: f64) -> String {
    let span = if hi > lo { hi - lo } else { 1.0 };
    let bytes: Vec<u8> = values
        .iter()
        .map(|v| (((v - lo) / span) * 255.0).round().clamp(0.0, 255.0) as u8)
        .collect();
    base64(&bytes)
}

fn filter(request: &Value) -> Out {
    let width = count(request, "width", 64, 160)?.max(3);
    let height = count(request, "height", 64, 160)?.max(3);
    let image = floats(request, "image", &[])?;
    if image.len() != width * height {
        return Err(Fail(format!(
            "image must hold width × height = {} pixels",
            width * height
        )));
    }
    let kernel = floats(request, "kernel", &[])?;
    if kernel.len() != 9 {
        return Err(Fail("kernel must hold 9 values, row by row".into()));
    }
    let steps = count(request, "steps", 200, 3000)?;
    let lr = scalar(request, "lr", 0.05)?;
    let seed = match &request["seed"] {
        Value::Null => 7,
        v => v
            .as_u64()
            .ok_or_else(|| Fail(format!("seed: {v} is not a whole number")))?,
    };
    let name = match &request["optimizer"] {
        Value::Null => "adam",
        v => v
            .as_str()
            .ok_or_else(|| Fail(format!("optimizer: {v} is not a name")))?,
    };
    // The steps whose output image the page shows; the kernel and the loss come back for every step.
    let frames: Vec<usize> = match &request["frames"] {
        Value::Null => vec![0, steps],
        Value::Array(a) => a.iter().filter_map(Value::as_u64).map(|f| f as usize).collect(),
        v => return Err(Fail(format!("frames must be a list of steps, not {v}"))),
    };

    let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
    s.manual_seed(seed);
    let shape = vec![1, 1, height, width];
    // The image as the dataset gives it, pixels 0 to 255, scaled to 0 to 1.
    let x = s.tensor_variable(image.iter().map(|v| v / 255.0).collect(), shape.clone(), false)?;
    // The target: the image through the classic kernel, by the same conv2d the model learns with.
    let k = s.tensor_variable(kernel.clone(), vec![1, 1, 3, 3], false)?;
    let filtered = s.tensor_conv2d(x, k, None, (1, 1), (1, 1))?;
    let target = s.tensor_values(filtered)?;
    let y = s.tensor_variable(target.clone(), shape, false)?;
    let lo = target.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = target.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    // The model: one 3 × 3 kernel, starting from small random numbers.
    let noise = s.tensor_randn(vec![1, 1, 3, 3], false)?;
    let start: Vec<f64> = s.tensor_values(noise)?.iter().map(|v| v * 0.3).collect();
    let w = s.tensor_variable(start, vec![1, 1, 3, 3], true)?;
    let mut opt = optimizer(name, vec![w], lr)?;
    let boundary = s.autograd_graph_node_count();

    let mut losses = Vec::with_capacity(steps + 1);
    let mut kernels = Vec::with_capacity(9 * (steps + 1));
    // The largest gap between a learned weight and the kernel's, each step, from the exact weights.
    let mut gaps = Vec::with_capacity(steps + 1);
    let mut shown = Vec::new();
    for step in 0..=steps {
        let out = s.tensor_conv2d(x, w, None, (1, 1), (1, 1))?;
        let loss = s.tensor_mse_loss(out, y, "mean")?;
        losses.push(s.tensor_values(loss)?[0]);
        let now = s.tensor_values(w)?;
        gaps.push(
            now.iter()
                .zip(&kernel)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max),
        );
        kernels.extend(now);
        if frames.contains(&step) {
            shown.push(json!({ "step": step, "image": shades(&s.tensor_values(out)?, lo, hi) }));
        }
        if step == steps {
            s.truncate_autograd_graph(boundary);
            break;
        }
        opt.zero_grad(&mut s)?;
        let report = s.tensor_backward(loss)?;
        opt.step(&mut s, &report)?;
        drop(report);
        s.truncate_autograd_graph(boundary);
    }
    let learned = s.tensor_values(w)?;
    Ok(json!({
        "width": width,
        "height": height,
        "kernel": nums(&kernel),
        "target": shades(&target, lo, hi),
        "range": [num(lo), num(hi)],
        "losses": nums(&losses),
        "kernels": shorts(&kernels),
        "gaps": shorts(&gaps),
        "frames": shown,
        "learned": nums(&learned),
        "fingerprint": fingerprint(&learned),
    }))
}

/* ---------- schedules: every learning-rate scheduler, stepped through a run ---------- */

/// Every learning-rate scheduler in ft-optim, in the order the page shows them.
const SCHEDULERS: [&str; 15] = [
    "StepLR",
    "MultiStepLR",
    "ExponentialLR",
    "CosineAnnealingLR",
    "CosineAnnealingWarmRestarts",
    "CyclicLR",
    "OneCycleLR",
    "LinearLR",
    "ConstantLR",
    "PolynomialLR",
    "LambdaLR",
    "MultiplicativeLR",
    "ReduceLROnPlateau",
    "SequentialLR",
    "ChainedScheduler",
];

/// A scheduler and the Rust that makes it, written out with the values used (a computed factor rounded
/// for reading). Each is set up from the run's length and one period that sets its pace.
fn scheduler(
    name: &str,
    opt: &dyn Optimizer,
    epochs: usize,
    period: usize,
) -> Result<(Box<dyn LRScheduler>, String), Fail> {
    let p = period;
    let half = (p / 2).max(1);
    // Halves every `n` epochs.
    let halving = |n: usize| 0.5_f64.powf(1.0 / n as f64);
    Ok(match name {
        "StepLR" => (
            Box::new(StepLR::new(opt, p).gamma(0.5)),
            format!("StepLR::new(&opt, {p}).gamma(0.5)"),
        ),
        "MultiStepLR" => (
            Box::new(MultiStepLR::new(opt, vec![p, 3 * p]).gamma(0.3)),
            format!("MultiStepLR::new(&opt, vec![{p}, {}]).gamma(0.3)", 3 * p),
        ),
        "ExponentialLR" => {
            let g = halving(p);
            (
                Box::new(ExponentialLR::new(opt, g)),
                format!("ExponentialLR::new(&opt, {g:.4})"),
            )
        }
        "CosineAnnealingLR" => (
            Box::new(CosineAnnealingLR::new(opt, p)),
            format!("CosineAnnealingLR::new(&opt, {p})"),
        ),
        "CosineAnnealingWarmRestarts" => (
            Box::new(CosineAnnealingWarmRestarts::new(opt, p).t_mult(2)),
            format!("CosineAnnealingWarmRestarts::new(&opt, {p}).t_mult(2)"),
        ),
        "CyclicLR" => {
            let lr = opt.get_lr();
            (
                Box::new(CyclicLR::new(opt, lr / 10.0, lr, half).mode(CyclicLRMode::Triangular2)),
                format!("CyclicLR::new(&opt, {}, {lr}, {half}).mode(Triangular2)", lr / 10.0),
            )
        }
        "OneCycleLR" => {
            let lr = opt.get_lr();
            let pct = (p as f64 / epochs as f64).clamp(0.05, 0.95);
            (
                Box::new(OneCycleLR::new(opt, lr, epochs).pct_start(pct)),
                format!("OneCycleLR::new(&opt, {lr}, {epochs}).pct_start({pct:.2})"),
            )
        }
        "LinearLR" => (
            Box::new(LinearLR::new(opt).start_factor(0.1).total_iters(p)),
            format!("LinearLR::new(&opt).start_factor(0.1).total_iters({p})"),
        ),
        "ConstantLR" => (
            Box::new(ConstantLR::new(opt, 0.25, p)),
            format!("ConstantLR::new(&opt, 0.25, {p})"),
        ),
        "PolynomialLR" => (
            Box::new(PolynomialLR::new(opt, 2 * p, 2.0)),
            format!("PolynomialLR::new(&opt, {}, 2.0)", 2 * p),
        ),
        "LambdaLR" => {
            // Warm up for `p` epochs, then decay as one over the square root: the Transformer schedule.
            let w = p as f64;
            (
                Box::new(LambdaLR::new(opt, move |e| {
                    let t = (e + 1) as f64;
                    (t / w).min((w / t).sqrt())
                })),
                format!("LambdaLR::new(&opt, |e| {{ let t = (e + 1) as f64; (t / {w:.1}).min(({w:.1} / t).sqrt()) }})"),
            )
        }
        "MultiplicativeLR" => {
            // Shrink by 6% an epoch for the first third of each period, then hold.
            let third = (p / 3).max(1) as i64;
            let p = p as i64;
            (
                Box::new(MultiplicativeLR::new(opt, move |e| {
                    if e % p < third { 0.94 } else { 1.0 }
                })),
                format!("MultiplicativeLR::new(&opt, |e| if e % {p} < {third} {{ 0.94 }} else {{ 1.0 }})"),
            )
        }
        "ReduceLROnPlateau" => {
            // The watched loss falls by a steady ratio for a while, so the plateau is measured in absolute
            // terms: once an epoch gains less than 0.001, it counts as stuck.
            let patience = (p / 6).max(1);
            let floor = opt.get_lr() / 64.0;
            (
                Box::new(
                    ReduceLROnPlateau::new(opt)
                        .factor(0.5)
                        .patience(patience)
                        .threshold_mode_abs()
                        .threshold(1e-3)
                        .min_lr(floor),
                ),
                format!("ReduceLROnPlateau::new(&opt).factor(0.5).patience({patience}).threshold_mode_abs().threshold(1e-3).min_lr({floor})"),
            )
        }
        "SequentialLR" => {
            let rest = epochs.saturating_sub(p).max(1);
            let warm: Box<dyn LRScheduler> =
                Box::new(LinearLR::new(opt).start_factor(0.05).total_iters(p));
            let cool: Box<dyn LRScheduler> = Box::new(CosineAnnealingLR::new(opt, rest));
            (
                Box::new(SequentialLR::new(opt, vec![warm, cool], vec![p])),
                format!("SequentialLR::new(&opt, vec![warmup, cosine], vec![{p}])  // LinearLR to 1 over {p}, then CosineAnnealingLR over {rest}"),
            )
        }
        "ChainedScheduler" => {
            let g = halving(2 * p);
            let restarts: Box<dyn LRScheduler> = Box::new(CosineAnnealingWarmRestarts::new(opt, half));
            let decay: Box<dyn LRScheduler> = Box::new(ExponentialLR::new(opt, g));
            (
                Box::new(ChainedScheduler::new(opt, vec![restarts, decay])),
                format!("ChainedScheduler::new(&opt, vec![restarts, decay])  // CosineAnnealingWarmRestarts({half}) × ExponentialLR({g:.4})"),
            )
        }
        other => return Err(Fail(format!("scheduler: {other:?} is not one ft-optim has"))),
    })
}

fn schedules(request: &Value) -> Out {
    let epochs = count(request, "epochs", 120, 2000)?.max(2);
    let period = count(request, "period", 30, 2000)?.max(2);
    let lr = scalar(request, "lr", 0.1)?;
    // ReduceLROnPlateau watches a real loss: SGD with momentum training on one of the lab's surfaces
    // at the rate the scheduler sets, a few steps an epoch.
    let (_, kind) = surface_name(request)?;
    let start = match floats(request, "start", &[-2.5, 1.0])?.as_slice() {
        [a, b] => [*a, *b],
        _ => return Err(Fail("start must be [a, b]".into())),
    };
    let per_epoch = count(request, "steps_per_epoch", 4, 100)?.max(1);
    let mut out = Vec::with_capacity(SCHEDULERS.len());
    let mut all = Vec::new();
    for name in SCHEDULERS {
        let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
        let p = s.tensor_variable(start.to_vec(), vec![2], true)?;
        let boundary = s.autograd_graph_node_count();
        let mut opt = SGD::new(vec![p], lr).momentum(0.9);
        let (mut sched, call) = scheduler(name, &opt, epochs, period)?;
        let mut lrs = Vec::with_capacity(epochs);
        let mut watched = Vec::new();
        for _ in 0..epochs {
            if name == "ReduceLROnPlateau" {
                // The rate this epoch trains at, the epoch, and then the scheduler sees its loss.
                lrs.push(opt.get_lr());
                let mut loss = f64::NAN;
                for _ in 0..per_epoch {
                    s.truncate_autograd_graph(boundary);
                    opt.zero_grad(&mut s)?;
                    let f = surface(&mut s, kind, p)?;
                    loss = s.tensor_values(f)?[0];
                    let report = s.tensor_backward(f)?;
                    opt.step(&mut s, &report)?;
                }
                watched.push(loss);
                sched.step_with_metric(&mut opt, loss);
            } else {
                sched.step(&mut opt, None);
                lrs.push(opt.get_lr());
            }
        }
        all.extend_from_slice(&lrs);
        out.push(json!({
            "name": name,
            "call": call,
            "lrs": shorts(&lrs),
            "first": num(lrs[0]),
            "last": num(*lrs.last().unwrap_or(&f64::NAN)),
            "peak": num(lrs.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
            "watched": shorts(&watched),
        }));
    }
    Ok(json!({
        "epochs": epochs,
        "period": period,
        "lr": lr,
        "schedules": out,
        "fingerprint": fingerprint(&all),
    }))
}
