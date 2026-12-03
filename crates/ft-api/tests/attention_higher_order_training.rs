//! Attention derivatives are checked against an unfused math graph and a
//! separate scalar softmax oracle, including mixed Q/K/V Hessian terms.

use ft_api::FrankenTorchSession;
use ft_autograd::{AutogradError, TensorNodeId};
use ft_core::{DType, DenseTensor, Device, ExecutionMode, TensorMeta};

#[derive(Clone, Copy, Debug)]
enum Mask {
    None,
    Causal,
    Shared,
    Batched,
}

#[derive(Clone, Copy, Debug)]
enum Entry {
    Functional,
    Tensor,
}

const SHAPES: [&[usize]; 3] = [&[2, 2, 2], &[2, 3, 2], &[2, 3, 3]];
const MASKS: [Mask; 4] = [Mask::None, Mask::Causal, Mask::Shared, Mask::Batched];

fn fixture() -> [Vec<f64>; 3] {
    std::array::from_fn(|operand| {
        (0..SHAPES[operand].iter().product())
            .map(|i| ((i * 7 + operand * 3) % 17) as f64 / 8.0 - 1.0)
            .collect()
    })
}

fn tensor(
    s: &mut FrankenTorchSession,
    values: Vec<f64>,
    shape: &[usize],
    dtype: DType,
    grad: bool,
) -> TensorNodeId {
    let storage = DenseTensor::from_contiguous_values(values, shape.to_vec(), Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
    s.tensor_variable_from_storage(storage, grad)
}

fn values(s: &FrankenTorchSession, node: TensorNodeId) -> Vec<f64> {
    s.tensor_snapshot(node)
        .unwrap()
        .to_contiguous()
        .unwrap()
        .contiguous_values_as_f64()
        .unwrap()
}

fn close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            actual.is_finite()
                && expected.is_finite()
                && (actual - expected).abs() <= tolerance * (1.0 + expected.abs()),
            "element {index}: {actual} != {expected} (tolerance {tolerance})"
        );
    }
}

fn scale(entry: Entry) -> f64 {
    match entry {
        Entry::Functional => 1.0 / 2.0_f64.sqrt(),
        Entry::Tensor => 0.73,
    }
}

fn expanded_mask(kind: Mask, batch: usize) -> Vec<f64> {
    let mut mask = vec![0.0; batch * 6];
    for b in 0..batch {
        let rows: [f64; 6] = match kind {
            Mask::None => [0.0; 6],
            Mask::Causal => [
                0.0,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
                0.0,
                0.0,
                f64::NEG_INFINITY,
            ],
            Mask::Shared => [
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
                0.0,
                -0.35,
                f64::NEG_INFINITY,
            ],
            Mask::Batched if b % 2 == 0 => [
                0.0,
                f64::NEG_INFINITY,
                0.2,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
            ],
            Mask::Batched => [
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
                -0.4,
                0.1,
                0.0,
            ],
        };
        mask[b * 6..(b + 1) * 6].copy_from_slice(&rows);
    }
    mask
}

fn attention(
    s: &mut FrankenTorchSession,
    inputs: &[TensorNodeId],
    entry: Entry,
    kind: Mask,
) -> Result<TensorNodeId, AutogradError> {
    let dtype = s.tensor_dtype(inputs[0])?;
    let shape = s.tensor_shape(inputs[0])?;
    let batch = shape[..shape.len() - 2].iter().product();
    let mask = match kind {
        Mask::Shared => Some(tensor(s, expanded_mask(kind, 1), &[2, 3], dtype, false)),
        Mask::Batched => Some(tensor(
            s,
            expanded_mask(kind, batch),
            &[batch, 2, 3],
            dtype,
            false,
        )),
        _ => None,
    };
    match entry {
        Entry::Functional => s.scaled_dot_product_attention(
            inputs[0],
            inputs[1],
            inputs[2],
            mask,
            0.0,
            matches!(kind, Mask::Causal),
        ),
        Entry::Tensor => s.tensor_scaled_dot_product_attention(
            inputs[0],
            inputs[1],
            inputs[2],
            mask,
            matches!(kind, Mask::Causal),
            Some(scale(entry)),
        ),
    }
}

// This graph uses only ordinary tensor operations; no attention implementation
// or hand-written attention derivative participates in its backward passes.
fn math_attention(
    s: &mut FrankenTorchSession,
    inputs: &[TensorNodeId],
    entry: Entry,
    kind: Mask,
) -> Result<TensorNodeId, AutogradError> {
    let shape = s.tensor_shape(inputs[0])?;
    let batch = shape[0];
    let dtype = s.tensor_dtype(inputs[0])?;
    let key_t = s.tensor_transpose(inputs[1], 1, 2)?;
    let scores = s.tensor_bmm(inputs[0], key_t)?;
    let factor = s.full_like(scores, scale(entry), false)?;
    let scores = s.tensor_mul(scores, factor)?;
    let mask_values = expanded_mask(kind, batch);
    let mut blocked = vec![0.0; batch * 6];
    for (row, mask) in mask_values.as_chunks::<3>().0.iter().enumerate() {
        if mask.iter().all(|&value| value == f64::NEG_INFINITY) {
            blocked[row * 3..(row + 1) * 3].fill(1.0);
        }
    }
    let mask = tensor(s, mask_values, &[batch, 2, 3], dtype, false);
    let scores = s.tensor_add(scores, mask)?;
    let blocked = tensor(s, blocked, &[batch, 2, 3], dtype, false);
    let zero = s.full_like(scores, 0.0, false)?;
    let safe_scores = s.tensor_where(blocked, zero, scores)?;
    let probabilities = s.tensor_softmax(safe_scores, 2)?;
    let probabilities = s.tensor_where(blocked, zero, probabilities)?;
    s.tensor_bmm(probabilities, inputs[2])
}

fn weights(len: usize) -> Vec<f64> {
    (0..len)
        .map(|i| ((i * 3) % 11) as f64 / 7.0 - 0.7)
        .collect()
}

fn tangents(data: &[Vec<f64>; 3]) -> [Vec<f64>; 3] {
    std::array::from_fn(|operand| {
        (0..data[operand].len())
            .map(|i| ((i * 5 + operand * 2) % 13) as f64 / 10.0 - 0.6)
            .collect()
    })
}

fn derivatives(
    s: &mut FrankenTorchSession,
    output: TensorNodeId,
    inputs: &[TensorNodeId],
    weights: &[f64],
    directions: &[Vec<f64>],
    tolerance: f64,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let seeds = [weights.to_vec()];
    let ordinary = s
        .tensor_autograd_grad(&[output], inputs, Some(&seeds), true, false)
        .unwrap();
    let graph = s
        .tensor_autograd_grad_report(&[output], inputs, Some(&seeds), true, true)
        .unwrap();
    let gradient_nodes: Vec<_> = inputs
        .iter()
        .map(|&input| {
            let node = graph
                .gradient_node(input)
                .expect("differentiable attention gradient");
            assert_eq!(s.tensor_dtype(node).unwrap(), DType::F64);
            node
        })
        .collect();
    let first: Vec<_> = inputs
        .iter()
        .enumerate()
        .map(|(index, &input)| {
            let gradient = graph.gradient(input).unwrap().to_vec();
            close(&gradient, ordinary[index].as_ref().unwrap(), tolerance);
            gradient
        })
        .collect();
    let second = s
        .tensor_autograd_grad(&gradient_nodes, inputs, Some(directions), true, false)
        .unwrap()
        .into_iter()
        .map(|gradient| gradient.unwrap())
        .collect();
    (first, second)
}

// Scalar loops supply an oracle independent of tensor dispatch and autograd.
fn oracle(data: &[Vec<f64>; 3], kind: Mask, scale: f64) -> Vec<f64> {
    let batch = data[0].len() / 4;
    let mask = expanded_mask(kind, batch);
    let mut output = vec![0.0; batch * 6];
    for b in 0..batch {
        for q in 0..2 {
            let mut scores = [0.0; 3];
            for k in 0..3 {
                scores[k] = (0..2)
                    .map(|d| data[0][b * 4 + q * 2 + d] * data[1][b * 6 + k * 2 + d])
                    .sum::<f64>()
                    * scale
                    + mask[b * 6 + q * 3 + k];
            }
            let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if maximum == f64::NEG_INFINITY {
                continue;
            }
            let probabilities = scores.map(|score| (score - maximum).exp());
            let denominator: f64 = probabilities.iter().sum();
            for d in 0..3 {
                output[b * 6 + q * 3 + d] = (0..3)
                    .map(|k| probabilities[k] / denominator * data[2][b * 9 + k * 3 + d])
                    .sum();
            }
        }
    }
    output
}

fn shifted(data: &[Vec<f64>; 3], directions: &[Vec<f64>; 3], step: f64) -> [Vec<f64>; 3] {
    std::array::from_fn(|operand| {
        data[operand]
            .iter()
            .zip(&directions[operand])
            .map(|(&value, &direction)| value + step * direction)
            .collect()
    })
}

#[test]
fn weighted_attention_hessians_match_unfused_math_for_all_native_paths() {
    for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
        for dtype in [DType::F64, DType::F32] {
            let tolerance = if dtype == DType::F64 { 2e-10 } else { 2e-5 };
            for entry in [Entry::Functional, Entry::Tensor] {
                for kind in MASKS {
                    let mut s = FrankenTorchSession::new(mode);
                    let data = fixture();
                    let inputs: [TensorNodeId; 3] = std::array::from_fn(|i| {
                        tensor(&mut s, data[i].clone(), SHAPES[i], dtype, true)
                    });
                    let native = attention(&mut s, &inputs, entry, kind).unwrap();
                    let math = math_attention(&mut s, &inputs, entry, kind).unwrap();
                    assert_eq!(s.tensor_dtype(native).unwrap(), dtype);
                    assert_eq!(s.tensor_shape(native).unwrap(), [2, 2, 3]);
                    close(&values(&s, native), &values(&s, math), tolerance);
                    let seeds = weights(12);
                    let directions = tangents(&data);
                    let (native_first, native_second) =
                        derivatives(&mut s, native, &inputs, &seeds, &directions, tolerance);
                    let (math_first, math_second) =
                        derivatives(&mut s, math, &inputs, &seeds, &directions, tolerance);
                    for i in 0..3 {
                        close(&native_first[i], &math_first[i], tolerance);
                        close(&native_second[i], &math_second[i], tolerance);
                    }
                }
            }
        }
    }
}

#[test]
fn weighted_attention_hessian_matches_scalar_finite_differences() {
    let data = fixture();
    let directions = tangents(&data);
    let seeds = weights(12);
    let step = 2e-4;
    for entry in [Entry::Functional, Entry::Tensor] {
        for kind in MASKS {
            let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
            let inputs: [TensorNodeId; 3] = std::array::from_fn(|i| {
                tensor(&mut s, data[i].clone(), SHAPES[i], DType::F64, true)
            });
            let output = attention(&mut s, &inputs, entry, kind).unwrap();
            let (_, hessian) = derivatives(&mut s, output, &inputs, &seeds, &directions, 2e-10);
            let loss = |point: &[Vec<f64>; 3]| -> f64 {
                oracle(point, kind, scale(entry))
                    .iter()
                    .zip(&seeds)
                    .map(|(value, weight)| value * weight)
                    .sum()
            };
            for operand in 0..3 {
                let mut expected = vec![0.0; data[operand].len()];
                for (coordinate, derivative) in expected.iter_mut().enumerate() {
                    let mut pp = shifted(&data, &directions, step);
                    let mut pm = pp.clone();
                    let mut mp = shifted(&data, &directions, -step);
                    let mut mm = mp.clone();
                    pp[operand][coordinate] += step;
                    pm[operand][coordinate] -= step;
                    mp[operand][coordinate] += step;
                    mm[operand][coordinate] -= step;
                    *derivative =
                        (loss(&pp) - loss(&pm) - loss(&mp) + loss(&mm)) / (4.0 * step * step);
                }
                close(&hessian[operand], &expected, 3e-6);
            }
            assert!(hessian.iter().flatten().any(|value| value.abs() > 1e-3));
        }
    }
}

#[test]
fn exact_attention_jvp_matches_math_and_scalar_directional_derivatives() {
    for dtype in [DType::F64, DType::F32] {
        let tolerance = if dtype == DType::F64 { 2e-9 } else { 2e-5 };
        for entry in [Entry::Functional, Entry::Tensor] {
            for kind in MASKS {
                let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
                let data = fixture();
                let inputs: [TensorNodeId; 3] = std::array::from_fn(|i| {
                    tensor(&mut s, data[i].clone(), SHAPES[i], dtype, false)
                });
                let data = inputs.map(|input| values(&s, input));
                let directions = tangents(&data);
                let (native, jvp) = s
                    .tensor_functional_jvp(
                        |s, inputs| attention(s, inputs, entry, kind),
                        &inputs,
                        &directions,
                    )
                    .unwrap();
                let (math, math_jvp) = s
                    .tensor_functional_jvp(
                        |s, inputs| math_attention(s, inputs, entry, kind),
                        &inputs,
                        &directions,
                    )
                    .unwrap();
                assert_eq!(s.tensor_dtype(native).unwrap(), dtype);
                assert!(!s.tensor_requires_grad(native).unwrap());
                close(&values(&s, native), &values(&s, math), tolerance);
                close(&jvp, &math_jvp, tolerance);
                let step = 1e-5;
                let plus = oracle(&shifted(&data, &directions, step), kind, scale(entry));
                let minus = oracle(&shifted(&data, &directions, -step), kind, scale(entry));
                let numerical: Vec<_> = plus
                    .iter()
                    .zip(minus)
                    .map(|(plus, minus)| (plus - minus) / (2.0 * step))
                    .collect();
                close(&jvp, &numerical, tolerance);
            }
        }
    }
}

fn strided_tensor(
    s: &mut FrankenTorchSession,
    values: &[f64],
    shape: &[usize],
    dtype: DType,
    grad: bool,
) -> TensorNodeId {
    let strides = vec![shape[1] * (shape[2] * 2 + 1) + 3, shape[2] * 2 + 1, 2];
    let offset = 1;
    let len = offset
        + (shape[0] - 1) * strides[0]
        + (shape[1] - 1) * strides[1]
        + (shape[2] - 1) * strides[2]
        + 1;
    let mut backing = vec![123.0; len];
    for b in 0..shape[0] {
        for row in 0..shape[1] {
            for column in 0..shape[2] {
                backing[offset + b * strides[0] + row * strides[1] + column * strides[2]] =
                    values[(b * shape[1] + row) * shape[2] + column];
            }
        }
    }
    let storage = DenseTensor::from_contiguous_values(backing, vec![len], Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
    let meta =
        TensorMeta::from_shape_and_strides(shape.to_vec(), strides, offset, dtype, Device::Cpu)
            .unwrap();
    let tensor = DenseTensor::from_typed_storage(meta, storage.typed_storage().clone()).unwrap();
    s.tensor_variable_from_storage(tensor, grad)
}

#[test]
fn strided_attention_preserves_logical_values_and_higher_derivatives() {
    for dtype in [DType::F64, DType::F32] {
        let tolerance = if dtype == DType::F64 { 2e-10 } else { 2e-5 };
        for entry in [Entry::Functional, Entry::Tensor] {
            let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
            let data = fixture();
            let inputs: [TensorNodeId; 3] =
                std::array::from_fn(|i| strided_tensor(&mut s, &data[i], SHAPES[i], dtype, true));
            let dense: [TensorNodeId; 3] =
                std::array::from_fn(|i| tensor(&mut s, data[i].clone(), SHAPES[i], dtype, true));
            let output = attention(&mut s, &inputs, entry, Mask::Causal).unwrap();
            let math = math_attention(&mut s, &dense, entry, Mask::Causal).unwrap();
            close(&values(&s, output), &values(&s, math), tolerance);
            let seeds = weights(12);
            let directions = tangents(&data);
            let (first, second) =
                derivatives(&mut s, output, &inputs, &seeds, &directions, tolerance);
            let (expected_first, expected_second) =
                derivatives(&mut s, math, &dense, &seeds, &directions, tolerance);
            for i in 0..3 {
                close(&first[i], &expected_first[i], tolerance);
                close(&second[i], &expected_second[i], tolerance);
            }
            let frozen: [TensorNodeId; 3] =
                std::array::from_fn(|i| strided_tensor(&mut s, &data[i], SHAPES[i], dtype, false));
            let inference = attention(&mut s, &frozen, entry, Mask::Causal).unwrap();
            assert!(!s.tensor_requires_grad(inference).unwrap());
            close(&values(&s, inference), &values(&s, math), tolerance);
        }
    }
}

#[test]
fn broadcast_attention_higher_derivatives_accumulate_into_original_batches() {
    for dtype in [DType::F64, DType::F32] {
        let tolerance = if dtype == DType::F64 { 2e-10 } else { 3e-5 };
        let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
        let shapes = [vec![2, 1, 2, 2], vec![1, 3, 3, 2], vec![2, 3, 3, 3]];
        let data: [Vec<f64>; 3] = std::array::from_fn(|operand| {
            (0..shapes[operand].iter().product())
                .map(|i| ((i * 7 + operand * 3) % 17) as f64 / 8.0 - 1.0)
                .collect()
        });
        let inputs: [TensorNodeId; 3] =
            std::array::from_fn(|i| tensor(&mut s, data[i].clone(), &shapes[i], dtype, true));
        let output = attention(&mut s, &inputs, Entry::Tensor, Mask::Causal).unwrap();
        assert_eq!(s.tensor_shape(output).unwrap(), [2, 3, 2, 3]);
        let expanded_shapes = [vec![2, 3, 2, 2], vec![2, 3, 3, 2], vec![2, 3, 3, 3]];
        let flat_shapes = [vec![6, 2, 2], vec![6, 3, 2], vec![6, 3, 3]];
        let expanded: [TensorNodeId; 3] = std::array::from_fn(|i| {
            let expanded = s
                .tensor_broadcast_to(inputs[i], expanded_shapes[i].clone())
                .unwrap();
            s.tensor_reshape(expanded, flat_shapes[i].clone()).unwrap()
        });
        let math = math_attention(&mut s, &expanded, Entry::Tensor, Mask::Causal).unwrap();
        close(&values(&s, output), &values(&s, math), tolerance);
        let seeds = weights(36);
        let directions = tangents(&data);
        let (first, second) = derivatives(&mut s, output, &inputs, &seeds, &directions, tolerance);
        let (expected_first, expected_second) =
            derivatives(&mut s, math, &inputs, &seeds, &directions, tolerance);
        for i in 0..3 {
            close(&first[i], &expected_first[i], tolerance);
            close(&second[i], &expected_second[i], tolerance);
        }
    }
}

#[test]
fn grouped_attention_dropout_and_score_scale_match_scalar_adjoint() {
    let queries = [-1.0, 0.75, 1.5, -0.5];
    let keys = [0.5, -1.5, 1.0, 0.25];
    let vals = [1.25, -0.5, -2.0, 0.5];
    let bias = [0.5, -0.25];
    let upstream = [2.0, -1.0, 0.5, 1.5];
    let scale = -0.75;
    for (dtype, tolerance) in [
        (DType::F64, 1e-10),
        (DType::F32, 1e-5),
        (DType::F16, 0.002),
        (DType::BF16, 0.01),
    ] {
        let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
        let q = tensor(&mut s, queries.to_vec(), &[4, 1, 1], dtype, true);
        let k = tensor(&mut s, keys.to_vec(), &[2, 2, 1], dtype, true);
        let v = tensor(&mut s, vals.to_vec(), &[2, 2, 1], dtype, true);
        let mask = tensor(&mut s, bias.to_vec(), &[1, 2], DType::F32, true);
        // Replay the public dropout stream independently of attention. The
        // oracle below computes the softmax and its adjoint in scalar math.
        let ones = s.ones(vec![4, 1, 2], false).unwrap();
        s.manual_seed(18);
        let factors = s.functional_dropout(ones, 0.5, true).unwrap();
        let factors = values(&s, factors);
        s.manual_seed(18);
        let out = s
            .scaled_dot_product_attention_full(q, k, v, Some(mask), 0.5, false, Some(scale), true)
            .unwrap();
        assert_eq!(s.tensor_dtype(out).unwrap(), dtype);
        assert_eq!(s.tensor_shape(out).unwrap(), [4, 1, 1]);
        let grads = s
            .tensor_autograd_grad(
                &[out],
                &[q, k, v, mask],
                Some(&[upstream.to_vec()]),
                false,
                false,
            )
            .unwrap();
        let (mut result, mut dq, mut dk, mut dv, mut dm) =
            ([0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 2]);
        for head in 0..4 {
            let pair = 2 * (head / 2);
            let key_diff = keys[pair] - keys[pair + 1];
            let log_odds = scale * queries[head] * key_diff + bias[0] - bias[1];
            let prob = 1.0 / (1.0 + (-log_odds).exp());
            let a = factors[2 * head];
            let b = factors[2 * head + 1];
            let u = upstream[head];
            result[head] = prob * a * vals[pair] + (1.0 - prob) * b * vals[pair + 1];
            let ds = u * prob * (1.0 - prob) * (a * vals[pair] - b * vals[pair + 1]);
            dq[head] = scale * key_diff * ds;
            dk[pair] += scale * queries[head] * ds;
            dk[pair + 1] -= scale * queries[head] * ds;
            dv[pair] += u * prob * a;
            dv[pair + 1] += u * (1.0 - prob) * b;
            dm[0] += ds;
            dm[1] -= ds;
        }
        close(&values(&s, out), &result, tolerance);
        for (grad, expected) in grads.iter().zip([&dq[..], &dk[..], &dv[..], &dm[..]]) {
            close(grad.as_ref().unwrap(), expected, tolerance);
        }
    }
}

#[test]
fn grouped_attention_validates_heads_before_sampling_or_recording() {
    let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
    let q = s.ones(vec![4, 1, 2], true).unwrap();
    let k = s.ones(vec![4, 3, 2], true).unwrap();
    let v = s.ones(vec![1, 3, 2], true).unwrap();
    let nodes = s.autograd_graph_node_count();
    s.manual_seed(91);
    for p in [0.0, 0.25, 1.0, f64::NAN] {
        assert!(
            s.scaled_dot_product_attention_full(q, k, v, None, p, false, None, true)
                .is_err()
        );
        assert_eq!(s.autograd_graph_node_count(), nodes);
    }
    let after = s.functional_dropout(q, 0.5, true).unwrap();
    s.manual_seed(91);
    let reference = s.functional_dropout(q, 0.5, true).unwrap();
    assert_eq!(values(&s, after), values(&s, reference));
}

#[test]
fn grouped_attention_fused_inference_validates_logical_masks_and_devices() {
    let shapes: [&[usize]; 4] = [&[2, 2, 1, 1], &[2, 1, 2, 1], &[2, 1, 2, 1], &[1, 2]];
    let data = [
        vec![0.0; 4],
        vec![0.0; 4],
        vec![1.0, 3.0, 5.0, 7.0],
        vec![0.0, f64::NEG_INFINITY],
    ];
    for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
        let mut s = FrankenTorchSession::new(mode);
        for foreign in [None, Some(0), Some(1), Some(2), Some(3)] {
            let [q, k, v, m]: [TensorNodeId; 4] = std::array::from_fn(|index| {
                let device = if Some(index) == foreign {
                    Device::Cpu
                } else {
                    Device::Metal
                };
                let storage = DenseTensor::from_contiguous_values(
                    data[index].clone(),
                    shapes[index].to_vec(),
                    device,
                )
                .unwrap();
                s.tensor_variable_from_storage(storage, false)
            });
            let before = s.autograd_graph_node_count();
            let output =
                s.scaled_dot_product_attention_full(q, k, v, Some(m), 0.0, false, None, true);
            if foreign.is_some() {
                assert!(output.is_err());
                assert_eq!(s.autograd_graph_node_count(), before);
            } else {
                let output = output.unwrap();
                assert_eq!(s.tensor_device(output).unwrap(), Device::Metal);
                assert_eq!(values(&s, output), [1.0, 1.0, 5.0, 5.0]);
                // B*H equals four, but [4,1,2] cannot broadcast to [2,2,1,2].
                let mask =
                    DenseTensor::from_contiguous_values(vec![0.0; 8], vec![4, 1, 2], Device::Metal)
                        .unwrap();
                let bad = s.tensor_variable_from_storage(mask, false);
                let before = s.autograd_graph_node_count();
                assert!(
                    s.scaled_dot_product_attention_full(q, k, v, Some(bad), 0.0, false, None, true)
                        .is_err()
                );
                assert_eq!(s.autograd_graph_node_count(), before);
            }
        }
    }
}

#[test]
fn native_attention_preserves_saved_operand_version_checks_in_both_backwards() {
    for dtype in [DType::F64, DType::F32] {
        for create_graph in [false, true] {
            let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
            let data = fixture();
            let inputs: [TensorNodeId; 3] =
                std::array::from_fn(|i| tensor(&mut s, data[i].clone(), SHAPES[i], dtype, i != 1));
            let output = attention(&mut s, &inputs, Entry::Tensor, Mask::None).unwrap();
            s.tensor_update_param_values(inputs[1], vec![0.5; data[1].len()])
                .unwrap();
            assert!(
                s.tensor_autograd_grad(
                    &[output],
                    &[inputs[0]],
                    Some(&[weights(12)]),
                    true,
                    create_graph,
                )
                .is_err(),
                "mutated frozen keys must be detected with create_graph={create_graph}"
            );
        }
    }
}
