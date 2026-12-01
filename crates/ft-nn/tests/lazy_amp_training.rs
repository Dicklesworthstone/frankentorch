//! Mixed-precision composition of lazy modules and adaptive softmax.
//! Pointwise scalar formulas independently check weighted gradients; all
//! fixture values are exactly representable in F16 and BF16.

use ft_api::FrankenTorchSession;
use ft_autograd::TensorNodeId;
use ft_core::{DType, DenseTensor, Device, ExecutionMode, TensorMeta};
use ft_nn::{
    AdaptiveLogSoftmaxWithLoss, Conv1d, Conv2d, Conv3d, LazyConv1d, LazyConv2d, LazyConv3d,
    LazyLinear, Linear, Module, Sequential,
};

const FIRST_WEIGHT: [f64; 6] = [0.5, -0.25, 0.125, -0.125, 0.5, -0.25];
const FIRST_BIAS: [f64; 2] = [0.125, -0.25];
const SECOND_WEIGHT: [f64; 4] = [0.25, -0.25, 0.125, 0.25];
const SECOND_BIAS: [f64; 2] = [0.0, 0.125];

fn values(session: &FrankenTorchSession, input: TensorNodeId) -> Vec<f64> {
    session
        .tensor_snapshot(input)
        .unwrap()
        .to_contiguous()
        .unwrap()
        .contiguous_values_as_f64()
        .unwrap()
}

fn tensor(
    session: &mut FrankenTorchSession,
    data: Vec<f64>,
    shape: Vec<usize>,
    dtype: DType,
    requires_grad: bool,
) -> TensorNodeId {
    let storage = DenseTensor::from_contiguous_values(data, shape, Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
    session.tensor_variable_from_storage(storage, requires_grad)
}

fn lazy(dimensions: usize, outputs: usize) -> Box<dyn Module> {
    match dimensions {
        0 => Box::new(LazyLinear::new(outputs, true)),
        1 => Box::new(LazyConv1d::new(outputs, 1, 1, 0, true)),
        2 => Box::new(LazyConv2d::new(outputs, (1, 1), (1, 1), (0, 0), true)),
        3 => Box::new(LazyConv3d::new(
            outputs,
            (1, 1, 1),
            (1, 1, 1),
            (0, 0, 0),
            true,
        )),
        _ => unreachable!(),
    }
}

fn eager(
    session: &mut FrankenTorchSession,
    dimensions: usize,
    inputs: usize,
    outputs: usize,
) -> Box<dyn Module> {
    match dimensions {
        0 => Box::new(Linear::new_with_dtype(session, inputs, outputs, true, DType::F32).unwrap()),
        1 => Box::new(
            Conv1d::new_with_dtype(session, inputs, outputs, 1, 1, 0, true, DType::F32).unwrap(),
        ),
        2 => Box::new(
            Conv2d::new_with_dtype(
                session,
                inputs,
                outputs,
                (1, 1),
                (1, 1),
                (0, 0),
                true,
                DType::F32,
            )
            .unwrap(),
        ),
        3 => Box::new(
            Conv3d::new_with_dtype(
                session,
                inputs,
                outputs,
                (1, 1, 1),
                (1, 1, 1),
                (0, 0, 0),
                true,
                DType::F32,
            )
            .unwrap(),
        ),
        _ => unreachable!(),
    }
}

fn assert_close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 3e-6 * (1.0 + expected.abs()),
            "element {index}: {actual} != {expected}"
        );
    }
}

fn weighted_loss(
    session: &mut FrankenTorchSession,
    output: TensorNodeId,
    seed: &[f64],
) -> TensorNodeId {
    let shape = session.tensor_shape(output).unwrap();
    let output = session.tensor_to_f32(output).unwrap();
    let seed = tensor(session, seed.to_vec(), shape, DType::F32, false);
    let weighted = session.tensor_mul(output, seed).unwrap();
    session.tensor_sum(weighted).unwrap()
}

fn pointwise_reference(input: &[f64], spatial: usize, seed: &[f64]) -> Vec<Vec<f64>> {
    let mut output = vec![0.0; 4 * spatial];
    let mut dx = vec![0.0; 6 * spatial];
    let mut dw1 = vec![0.0; 6];
    let mut db1 = vec![0.0; 2];
    let mut dw2 = vec![0.0; 4];
    let mut db2 = vec![0.0; 2];
    for batch in 0..2 {
        for position in 0..spatial {
            let mut hidden = FIRST_BIAS;
            for (out, hidden_value) in hidden.iter_mut().enumerate() {
                for (feature, &weight) in FIRST_WEIGHT[out * 3..out * 3 + 3].iter().enumerate() {
                    *hidden_value += weight * input[(batch * 3 + feature) * spatial + position];
                }
            }
            let mut hidden_gradient = [0.0; 2];
            for (out, &bias) in SECOND_BIAS.iter().enumerate() {
                let index = (batch * 2 + out) * spatial + position;
                output[index] = bias;
                db2[out] += seed[index];
                for (feature, &hidden_value) in hidden.iter().enumerate() {
                    let weight = SECOND_WEIGHT[out * 2 + feature];
                    output[index] += weight * hidden_value;
                    dw2[out * 2 + feature] += seed[index] * hidden_value;
                    hidden_gradient[feature] += seed[index] * weight;
                }
            }
            for (out, &gradient) in hidden_gradient.iter().enumerate() {
                db1[out] += gradient;
                for (feature, &weight) in FIRST_WEIGHT[out * 3..out * 3 + 3].iter().enumerate() {
                    let index = (batch * 3 + feature) * spatial + position;
                    dx[index] += gradient * weight;
                    dw1[out * 3 + feature] += gradient * input[index];
                }
            }
        }
    }
    vec![output, dx, dw1, db1, dw2, db2]
}

#[test]
fn two_lazy_layers_keep_f32_parameters_and_match_weighted_scalar_gradients_under_amp() {
    for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
        for amp_dtype in [DType::F16, DType::BF16] {
            for dimensions in 0..=3 {
                let mut session = FrankenTorchSession::new(mode);
                session.manual_seed(0x5eed_abc1);
                let spatial = 1usize << dimensions;
                let mut shape = vec![2, 3];
                shape.extend(std::iter::repeat_n(2, dimensions));
                let data: Vec<f64> = (0..6 * spatial)
                    .map(|i| ((i % 7) as f64 - 3.0) * 0.125)
                    .collect();
                let input = if dimensions == 0 {
                    // A real strided offset leaf. tensor_transpose materializes
                    // contiguous storage, so it cannot exercise this path.
                    let mut physical = vec![99.0_f32; 13];
                    for row in 0..2 {
                        for feature in 0..3 {
                            physical[1 + row * 7 + feature * 2] = data[row * 3 + feature] as f32;
                        }
                    }
                    let meta = TensorMeta::from_shape_and_strides(
                        shape.clone(),
                        vec![7, 2],
                        1,
                        DType::F32,
                        Device::Cpu,
                    )
                    .unwrap();
                    let storage = DenseTensor::from_storage_f32(meta, physical).unwrap();
                    assert!(!storage.meta().is_contiguous());
                    session.tensor_variable_from_storage(storage, true)
                } else {
                    tensor(&mut session, data.clone(), shape, DType::F32, true)
                };
                let mut reference_session = session.clone();
                let mut reference = Sequential::new();
                reference.push(eager(&mut reference_session, dimensions, 3, 2));
                reference.push(eager(&mut reference_session, dimensions, 2, 2));
                let mut model = Sequential::new();
                model.push(lazy(dimensions, 2));
                model.push(lazy(dimensions, 2));
                let inference = session
                    .with_no_grad(|s| s.with_autocast(amp_dtype, |s| model.forward(s, input)))
                    .unwrap();
                let reference_inference = reference_session
                    .with_no_grad(|s| {
                        s.with_autocast(amp_dtype, |s| {
                            let input = s.tensor_contiguous(input)?;
                            reference.forward(s, input)
                        })
                    })
                    .unwrap();
                assert_eq!(session.tensor_dtype(inference).unwrap(), amp_dtype);
                assert!(!session.tensor_requires_grad(inference).unwrap());
                assert_eq!(
                    values(&session, inference),
                    values(&reference_session, reference_inference)
                );
                let parameters = model.parameters();
                assert_eq!(parameters.len(), 4);
                for (&actual, &expected) in parameters.iter().zip(&reference.parameters()) {
                    assert_eq!(session.tensor_dtype(actual).unwrap(), DType::F32);
                    assert!(session.tensor_is_leaf(actual).unwrap());
                    assert!(session.tensor_requires_grad(actual).unwrap());
                    assert_eq!(
                        values(&session, actual),
                        values(&reference_session, expected)
                    );
                }
                let next = session.rand(vec![8], false).unwrap();
                let reference_next = reference_session.rand(vec![8], false).unwrap();
                assert_eq!(
                    values(&session, next),
                    values(&reference_session, reference_next)
                );

                for (&parameter, data) in parameters.iter().zip([
                    FIRST_WEIGHT.to_vec(),
                    FIRST_BIAS.to_vec(),
                    SECOND_WEIGHT.to_vec(),
                    SECOND_BIAS.to_vec(),
                ]) {
                    session.tensor_update_param_values(parameter, data).unwrap();
                }
                let seed: Vec<_> = (0..4 * spatial)
                    .map(|i| ((i % 5) as f64 - 2.0) * 0.25)
                    .collect();
                let expected = pointwise_reference(&data, spatial, &seed);
                let output = session
                    .with_autocast(amp_dtype, |s| model.forward(s, input))
                    .unwrap();
                let mut output_shape = vec![2, 2];
                output_shape.extend(std::iter::repeat_n(2, dimensions));
                assert_eq!(session.tensor_shape(output).unwrap(), output_shape);
                assert_eq!(session.tensor_dtype(output).unwrap(), amp_dtype);
                assert_eq!(session.tensor_dtype(input).unwrap(), DType::F32);
                assert_close(&values(&session, output), &expected[0]);
                let loss = weighted_loss(&mut session, output, &seed);
                let report = session.tensor_backward(loss).unwrap();
                assert_close(
                    session.tensor_gradient(&report, input).unwrap(),
                    &expected[1],
                );
                for (index, &parameter) in parameters.iter().enumerate() {
                    assert_close(
                        session.tensor_gradient(&report, parameter).unwrap(),
                        &expected[index + 2],
                    );
                    assert_eq!(session.tensor_dtype(parameter).unwrap(), DType::F32);
                }
                assert_eq!(model.parameters(), parameters);
                let state = model.state_dict(&session).unwrap();
                assert_eq!(state.len(), 4);
                assert!(
                    state
                        .values()
                        .all(|parameter| parameter.meta().dtype() == DType::F32)
                );
            }
        }
    }
}

#[test]
fn lazy_amp_preflight_preserves_state_rng_and_explicit_f64_boundaries() {
    for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
        for amp_dtype in [DType::F16, DType::BF16] {
            for input_dtype in [DType::F16, DType::BF16] {
                for dimensions in 0..=3 {
                    let mut session = FrankenTorchSession::new(mode);
                    session.manual_seed(0x1234_9876);
                    let mut shape = vec![1, 2];
                    shape.extend(std::iter::repeat_n(2, dimensions));
                    let count = shape.iter().product::<usize>();
                    let input = tensor(
                        &mut session,
                        vec![0.25; count],
                        shape.clone(),
                        input_dtype,
                        true,
                    );
                    let foreign = DenseTensor::from_contiguous_values(
                        vec![0.25; count],
                        shape.clone(),
                        Device::Metal,
                    )
                    .unwrap()
                    .to_dtype(input_dtype)
                    .unwrap();
                    let foreign = session.tensor_variable_from_storage(foreign, true);
                    let model = lazy(dimensions, 2);
                    let nodes = session.autograd_graph_node_count();
                    let mut untouched = session.clone();
                    assert!(model.forward(&mut session, input).is_err());
                    assert!(
                        session
                            .with_autocast(amp_dtype, |s| model.forward(s, foreign))
                            .is_err()
                    );
                    assert_eq!(session.autograd_graph_node_count(), nodes);
                    assert!(model.parameters().is_empty());
                    let next = session.rand(vec![4], false).unwrap();
                    let expected_next = untouched.rand(vec![4], false).unwrap();
                    assert_eq!(values(&session, next), values(&untouched, expected_next));

                    let output = session
                        .with_autocast(amp_dtype, |s| model.forward(s, input))
                        .unwrap();
                    assert_eq!(session.tensor_dtype(output).unwrap(), amp_dtype);
                    assert_eq!(session.tensor_dtype(input).unwrap(), input_dtype);
                    let parameters = model.parameters();
                    assert!(
                        parameters
                            .iter()
                            .all(|&p| session.tensor_dtype(p).unwrap() == DType::F32)
                    );
                    let double = tensor(&mut session, vec![0.25; count], shape, DType::F64, true);
                    let nodes = session.autograd_graph_node_count();
                    assert!(
                        session
                            .with_autocast(amp_dtype, |s| model.forward(s, double))
                            .is_err()
                    );
                    assert_eq!(session.autograd_graph_node_count(), nodes);
                    assert_eq!(model.parameters(), parameters);

                    let double_model = lazy(dimensions, 2);
                    double_model.forward(&mut session, double).unwrap();
                    let double_output = session
                        .with_autocast(amp_dtype, |s| double_model.forward(s, double))
                        .unwrap();
                    assert_eq!(session.tensor_dtype(double_output).unwrap(), DType::F64);
                    let parameters = double_model.parameters();
                    let nodes = session.autograd_graph_node_count();
                    let mut untouched = session.clone();
                    assert!(
                        session
                            .with_autocast(amp_dtype, |s| double_model.forward(s, input))
                            .is_err()
                    );
                    assert_eq!(session.autograd_graph_node_count(), nodes);
                    assert_eq!(double_model.parameters(), parameters);
                    assert!(
                        parameters
                            .iter()
                            .all(|&p| session.tensor_dtype(p).unwrap() == DType::F64)
                    );
                    let next = session.rand(vec![4], false).unwrap();
                    let expected_next = untouched.rand(vec![4], false).unwrap();
                    assert_eq!(values(&session, next), values(&untouched, expected_next));
                }
            }
        }
    }
}

fn adaptive_parameters() -> [Vec<f64>; 6] {
    [
        vec![
            0.5, -0.5, 0.0, 0.0, 0.0, 0.5, -0.5, 0.0, 0.0, 0.0, 0.5, -0.5, -0.5, 0.0, 0.0, 0.5,
        ],
        vec![0.0; 4],
        vec![0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0],
        vec![0.5, -0.5, -0.5, 0.5],
        vec![0.25; 4],
        vec![0.0; 3],
    ]
}

fn adaptive_reference_gradients(seed: &[f64; 4]) -> Vec<Vec<f64>> {
    let parameters = adaptive_parameters();
    let labels = [0usize, 3, 4, 6];
    let mut gradients = vec![vec![0.0; 16]];
    gradients.extend(parameters.iter().map(|values| vec![0.0; values.len()]));
    for (row, (&label, &weight)) in labels.iter().zip(seed).enumerate() {
        // Objective is weighted selected log-probability + one quarter loss.
        let coefficient = weight - 0.25 / 4.0;
        let route = if label < 2 {
            label
        } else if label < 4 {
            2
        } else {
            3
        };
        for head_class in 0..4 {
            let selected = if head_class == route { 1.0 } else { 0.0 };
            let gradient = coefficient * (selected - 0.25);
            gradients[2][head_class] += gradient;
            for feature in 0..4 {
                gradients[1][head_class * 4 + feature] += gradient;
                gradients[0][row * 4 + feature] +=
                    gradient * parameters[0][head_class * 4 + feature];
            }
        }
        if label < 2 {
            continue;
        }
        let (first, second, width, hidden, relative) = if label < 4 {
            (2, 3, 2, vec![0.5, 0.5], label - 2)
        } else {
            (4, 5, 3, vec![1.0], label - 4)
        };
        let mut hidden_gradient = vec![0.0; hidden.len()];
        for class in 0..width {
            let selected = if class == relative { 1.0 } else { 0.0 };
            let gradient = coefficient * (selected - 1.0 / width as f64);
            for (feature, &value) in hidden.iter().enumerate() {
                let index = class * hidden.len() + feature;
                gradients[second + 1][index] += gradient * value;
                hidden_gradient[feature] += gradient * parameters[second][index];
            }
        }
        for (unit, &gradient) in hidden_gradient.iter().enumerate() {
            for feature in 0..4 {
                gradients[first + 1][unit * 4 + feature] += gradient;
                gradients[0][row * 4 + feature] += gradient * parameters[first][unit * 4 + feature];
            }
        }
    }
    gradients
}

#[test]
fn adaptive_softmax_consumes_amp_activations_with_f32_probabilities_and_master_gradients() {
    for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
        for amp_dtype in [DType::F16, DType::BF16] {
            let mut session = FrankenTorchSession::new(mode);
            let model = session
                .with_no_grad(|s| {
                    AdaptiveLogSoftmaxWithLoss::new_with_dtype(
                        s,
                        4,
                        7,
                        &[2, 4],
                        2.0,
                        true,
                        DType::F32,
                    )
                })
                .unwrap();
            let parameters = model.parameters();
            assert_eq!(parameters.len(), 6);
            for (&parameter, data) in parameters.iter().zip(adaptive_parameters()) {
                assert!(session.tensor_is_leaf(parameter).unwrap());
                assert!(session.tensor_requires_grad(parameter).unwrap());
                session.tensor_update_param_values(parameter, data).unwrap();
            }
            let original = tensor(&mut session, vec![1.0; 16], vec![4, 4], DType::F32, true);
            let input = session.tensor_to_dtype(original, amp_dtype).unwrap();
            let targets = tensor(
                &mut session,
                vec![0.0, 3.0, 4.0, 6.0],
                vec![4],
                DType::F64,
                false,
            );
            let expected_output = [-4.0_f64.ln(), -8.0_f64.ln(), -12.0_f64.ln(), -12.0_f64.ln()];
            let expected_loss = -expected_output.iter().sum::<f64>() / 4.0;
            // Every head/tail logit is zero. Shortlist classes have probability
            // 1/4, the first tail's classes 1/8, and the second tail's 1/12.
            let (inference, inference_loss) = session
                .with_no_grad(|s| s.with_autocast(amp_dtype, |s| model.forward(s, input, targets)))
                .unwrap();
            for node in [inference, inference_loss] {
                assert_eq!(session.tensor_dtype(node).unwrap(), DType::F32);
                assert!(!session.tensor_requires_grad(node).unwrap());
            }
            assert_close(&values(&session, inference), &expected_output);
            assert_close(&values(&session, inference_loss), &[expected_loss]);

            let (output, loss) = session
                .with_autocast(amp_dtype, |s| model.forward(s, input, targets))
                .unwrap();
            assert_eq!(session.tensor_dtype(output).unwrap(), DType::F32);
            assert_eq!(session.tensor_dtype(loss).unwrap(), DType::F32);
            assert_close(&values(&session, output), &expected_output);
            assert_close(&values(&session, loss), &[expected_loss]);
            let log_prob = session
                .with_autocast(amp_dtype, |s| model.log_prob(s, input))
                .unwrap();
            assert_eq!(session.tensor_dtype(log_prob).unwrap(), DType::F32);
            let expected_row = [
                -4.0_f64.ln(),
                -4.0_f64.ln(),
                -8.0_f64.ln(),
                -8.0_f64.ln(),
                -12.0_f64.ln(),
                -12.0_f64.ln(),
                -12.0_f64.ln(),
            ];
            for row in values(&session, log_prob).chunks_exact(7) {
                assert_close(row, &expected_row);
            }
            let prediction = session
                .with_autocast(amp_dtype, |s| model.predict(s, input))
                .unwrap();
            assert_eq!(values(&session, prediction), [0.0; 4]);

            let seed = [0.5, -0.25, 1.0, 0.75];
            let selected = weighted_loss(&mut session, output, &seed);
            let quarter = session.full_like(loss, 0.25, false).unwrap();
            let loss_term = session.tensor_mul(loss, quarter).unwrap();
            let objective = session.tensor_add(selected, loss_term).unwrap();
            let report = session.tensor_backward(objective).unwrap();
            let expected = adaptive_reference_gradients(&seed);
            assert_close(
                session.tensor_gradient(&report, input).unwrap(),
                &expected[0],
            );
            assert_close(
                session.tensor_gradient(&report, original).unwrap(),
                &expected[0],
            );
            for (index, &parameter) in parameters.iter().enumerate() {
                assert_eq!(session.tensor_dtype(parameter).unwrap(), DType::F32);
                assert_close(
                    session.tensor_gradient(&report, parameter).unwrap(),
                    &expected[index + 1],
                );
            }
            assert_eq!(model.parameters(), parameters);
            assert_eq!(session.tensor_dtype(input).unwrap(), amp_dtype);
            assert_eq!(session.tensor_dtype(original).unwrap(), DType::F32);

            let double = tensor(&mut session, vec![1.0; 16], vec![4, 4], DType::F64, true);
            let invalid_targets = tensor(
                &mut session,
                vec![0.0, 3.0, 4.0, 7.0],
                vec![4],
                DType::F64,
                false,
            );
            let nodes = session.autograd_graph_node_count();
            assert!(model.forward(&mut session, input, targets).is_err());
            assert!(
                session
                    .with_autocast(amp_dtype, |s| model.forward(s, double, targets))
                    .is_err()
            );
            assert!(
                session
                    .with_autocast(amp_dtype, |s| model.forward(s, input, invalid_targets))
                    .is_err()
            );
            assert_eq!(session.autograd_graph_node_count(), nodes);
            assert_eq!(model.parameters(), parameters);
        }
    }
}
