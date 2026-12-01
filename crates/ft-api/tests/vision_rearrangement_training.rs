//! Independent coordinate oracles for differentiable ViT/Swin rearrangements.
//! The expected values and VJPs use explicit image coordinates, not reshape,
//! transpose, or a partition/reverse round trip.

use ft_api::FrankenTorchSession;
use ft_autograd::{AutogradError, TensorNodeId};
use ft_core::{DType, DenseTensor, Device, ExecutionMode, TensorMeta};

const DTYPES: [DType; 4] = [DType::F64, DType::F32, DType::F16, DType::BF16];
const MODES: [ExecutionMode; 2] = [ExecutionMode::Strict, ExecutionMode::Hardened];

fn tensor(
    session: &mut FrankenTorchSession,
    values: Vec<f64>,
    shape: &[usize],
    dtype: DType,
    grad: bool,
) -> TensorNodeId {
    let storage = DenseTensor::from_storage(
        TensorMeta::from_shape(shape.to_vec(), DType::F64, Device::Cpu),
        values,
    )
    .unwrap()
    .to_dtype(dtype)
    .unwrap();
    session.tensor_variable_from_storage(storage, grad)
}

fn values(session: &FrankenTorchSession, input: TensorNodeId) -> Vec<f64> {
    session
        .tensor_snapshot(input)
        .unwrap()
        .to_contiguous()
        .unwrap()
        .contiguous_values_as_f64()
        .unwrap()
}

fn patch_indices(b: usize, c: usize, h: usize, w: usize, p: usize) -> Vec<usize> {
    let mut indices = Vec::new();
    for batch in 0..b {
        for row in (0..h).step_by(p) {
            for col in (0..w).step_by(p) {
                for channel in 0..c {
                    for dy in 0..p {
                        for dx in 0..p {
                            indices.push(((batch * c + channel) * h + row + dy) * w + col + dx);
                        }
                    }
                }
            }
        }
    }
    indices
}

fn window_indices(b: usize, h: usize, w: usize, c: usize, p: usize) -> Vec<usize> {
    let mut indices = Vec::new();
    for batch in 0..b {
        for row in (0..h).step_by(p) {
            for col in (0..w).step_by(p) {
                for dy in 0..p {
                    for dx in 0..p {
                        for channel in 0..c {
                            indices.push(((batch * h + row + dy) * w + col + dx) * c + channel);
                        }
                    }
                }
            }
        }
    }
    indices
}

fn inverse(indices: &[usize]) -> Vec<usize> {
    let mut inverse = vec![0; indices.len()];
    for (output, &input) in indices.iter().enumerate() {
        inverse[input] = output;
    }
    inverse
}

fn assert_permutation(
    session: &mut FrankenTorchSession,
    input: TensorNodeId,
    output: TensorNodeId,
    shape: &[usize],
    indices: &[usize],
) {
    assert_eq!(session.tensor_shape(output).unwrap(), shape);
    assert_eq!(
        session.tensor_dtype(output).unwrap(),
        session.tensor_dtype(input).unwrap()
    );
    assert_eq!(
        session.tensor_device(output).unwrap(),
        session.tensor_device(input).unwrap()
    );
    let requires_grad = session.tensor_requires_grad(input).unwrap();
    assert_eq!(session.tensor_requires_grad(output).unwrap(), requires_grad);
    let source = values(session, input);
    let actual = values(session, output);
    assert_eq!(actual.len(), indices.len());
    for (i, &source_index) in indices.iter().enumerate() {
        assert_eq!(
            actual[i].to_bits(),
            source[source_index].to_bits(),
            "output {i}"
        );
    }
    if requires_grad {
        let weights: Vec<f64> = (0..indices.len()).map(|i| (i % 11) as f64 - 4.0).collect();
        let mut expected = vec![0.0; source.len()];
        for (&index, &weight) in indices.iter().zip(&weights) {
            expected[index] += weight;
        }
        let gradients = session
            .tensor_autograd_grad(&[output], &[input], Some(&[weights]), false, false)
            .unwrap();
        assert_eq!(gradients, vec![Some(expected)]);
    }
}

#[test]
fn patches_preserve_coordinate_order_and_weighted_image_gradients() {
    for mode in MODES {
        for dtype in DTYPES {
            for grad in [false, true] {
                let mut session = FrankenTorchSession::new(mode);
                let input = tensor(
                    &mut session,
                    (0..144).map(|i| i as f64 - 20.0).collect(),
                    &[2, 3, 4, 6],
                    dtype,
                    grad,
                );
                let output = session.patch_embed(input, 2).unwrap();
                assert_permutation(
                    &mut session,
                    input,
                    output,
                    &[2, 6, 12],
                    &patch_indices(2, 3, 4, 6, 2),
                );
            }
        }
    }
}

#[test]
fn windows_and_reverse_each_preserve_order_and_weighted_gradients() {
    for mode in MODES {
        for dtype in DTYPES {
            for reverse in [false, true] {
                let mut session = FrankenTorchSession::new(mode);
                let indices = window_indices(2, 4, 6, 3, 2);
                let input_shape = if reverse { [12, 2, 2, 3] } else { [2, 4, 6, 3] };
                let input = tensor(
                    &mut session,
                    (0..144).map(|i| i as f64 - 20.0).collect(),
                    &input_shape,
                    dtype,
                    true,
                );
                let (output, expected_shape, indices) = if reverse {
                    (
                        session.window_reverse(input, 2, 4, 6).unwrap(),
                        [2, 4, 6, 3],
                        inverse(&indices),
                    )
                } else {
                    (
                        session.window_partition(input, 2).unwrap(),
                        [12, 2, 2, 3],
                        indices,
                    )
                };
                assert_permutation(&mut session, input, output, &expected_shape, &indices);
            }
        }
    }
}

#[test]
fn rearrangements_preserve_cubic_second_and_third_derivatives() {
    for mode in MODES {
        for dtype in DTYPES {
            for operation in 0..3 {
                let mut session = FrankenTorchSession::new(mode);
                let source: Vec<f64> = (0..16).map(|i| ((i % 5) as f64 - 2.0) / 4.0).collect();
                let shape = match operation {
                    0 => [1, 1, 4, 4],
                    1 => [1, 4, 4, 1],
                    _ => [4, 2, 2, 1],
                };
                let input = tensor(&mut session, source.clone(), &shape, dtype, true);
                let (output, indices) = match operation {
                    0 => (
                        session.patch_embed(input, 2).unwrap(),
                        patch_indices(1, 1, 4, 4, 2),
                    ),
                    1 => (
                        session.window_partition(input, 2).unwrap(),
                        window_indices(1, 4, 4, 1, 2),
                    ),
                    _ => (
                        session.window_reverse(input, 2, 4, 4).unwrap(),
                        inverse(&window_indices(1, 4, 4, 1, 2)),
                    ),
                };
                let output = session.tensor_to_dtype(output, DType::F64).unwrap();
                let output_shape = session.tensor_shape(output).unwrap().to_vec();
                let weights: Vec<f64> = (0..16).map(|i| (i % 5) as f64 - 2.0).collect();
                let weight_node = tensor(
                    &mut session,
                    weights.clone(),
                    &output_shape,
                    DType::F64,
                    false,
                );
                let cube = session.tensor_pow(output, 3.0).unwrap();
                let weighted = session.tensor_mul(cube, weight_node).unwrap();
                let loss = session.tensor_sum(weighted).unwrap();
                let first = session
                    .tensor_autograd_grad_report(&[loss], &[input], None, true, true)
                    .unwrap();
                let first_node = first
                    .gradient_node(input)
                    .expect("differentiable first derivative");
                let second = session
                    .tensor_autograd_grad_report(
                        &[first_node],
                        &[input],
                        Some(&[vec![1.0; 16]]),
                        true,
                        true,
                    )
                    .unwrap();
                let second_node = second
                    .gradient_node(input)
                    .expect("differentiable second derivative");
                let third = session
                    .tensor_autograd_grad_report(
                        &[second_node],
                        &[input],
                        Some(&[vec![1.0; 16]]),
                        false,
                        false,
                    )
                    .unwrap();
                let mut expected_first = vec![0.0; 16];
                let mut expected_second = vec![0.0; 16];
                let mut expected_third = vec![0.0; 16];
                for (output, &input) in indices.iter().enumerate() {
                    let weight = weights[output];
                    let x = source[input];
                    expected_first[input] = 3.0 * weight * x * x;
                    expected_second[input] = 6.0 * weight * x;
                    expected_third[input] = 6.0 * weight;
                }
                assert_eq!(first.gradient(input), Some(expected_first.as_slice()));
                assert_eq!(second.gradient(input), Some(expected_second.as_slice()));
                assert_eq!(third.gradient(input), Some(expected_third.as_slice()));
            }
        }
    }
}

#[test]
fn rearrangements_read_strided_offset_storage_and_keep_its_gradient() {
    for mode in MODES {
        for dtype in DTYPES {
            for operation in 0..3 {
                let mut session = FrankenTorchSession::new(mode);
                let (shape, strides) = match operation {
                    0 => (vec![1, 2, 4, 4], vec![100, 40, 8, 2]),
                    1 => (vec![1, 4, 4, 2], vec![100, 20, 4, 1]),
                    _ => (vec![4, 2, 2, 2], vec![19, 8, 3, 1]),
                };
                let backing = DenseTensor::from_storage(
                    TensorMeta::from_shape(vec![100], DType::F64, Device::Cpu),
                    (0..100).map(|i| i as f64 - 20.0).collect(),
                )
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
                let meta =
                    TensorMeta::from_shape_and_strides(shape, strides, 3, dtype, Device::Cpu)
                        .unwrap();
                assert!(!meta.is_contiguous());
                let storage =
                    DenseTensor::from_typed_storage(meta, backing.typed_storage().clone()).unwrap();
                let input = session.tensor_variable_from_storage(storage, true);
                let (output, shape, indices) = match operation {
                    0 => (
                        session.patch_embed(input, 2).unwrap(),
                        vec![1, 4, 8],
                        patch_indices(1, 2, 4, 4, 2),
                    ),
                    1 => (
                        session.window_partition(input, 2).unwrap(),
                        vec![4, 2, 2, 2],
                        window_indices(1, 4, 4, 2, 2),
                    ),
                    _ => (
                        session.window_reverse(input, 2, 4, 4).unwrap(),
                        vec![1, 4, 4, 2],
                        inverse(&window_indices(1, 4, 4, 2, 2)),
                    ),
                };
                assert_permutation(&mut session, input, output, &shape, &indices);
            }
        }
    }
}

#[test]
fn rearrangements_preserve_nonfinite_bits_and_device_metadata() {
    for dtype in DTYPES {
        for operation in 0..3 {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let source = vec![
                f64::NAN,
                -0.0,
                f64::INFINITY,
                f64::NEG_INFINITY,
                1.0,
                -1.0,
                0.0,
                2.0,
            ];
            let shape = vec![1, 2, 2, 2];
            let storage = DenseTensor::from_storage(
                TensorMeta::from_shape(shape, DType::F64, Device::Metal),
                source,
            )
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
            let input = session.tensor_variable_from_storage(storage, false);
            let (output, shape, indices) = match operation {
                0 => (
                    session.patch_embed(input, 2).unwrap(),
                    vec![1, 1, 8],
                    patch_indices(1, 2, 2, 2, 2),
                ),
                1 => (
                    session.window_partition(input, 2).unwrap(),
                    vec![1, 2, 2, 2],
                    window_indices(1, 2, 2, 2, 2),
                ),
                _ => (
                    session.window_reverse(input, 2, 2, 2).unwrap(),
                    vec![1, 2, 2, 2],
                    inverse(&window_indices(1, 2, 2, 2, 2)),
                ),
            };
            assert_permutation(&mut session, input, output, &shape, &indices);
        }
    }
}

#[test]
fn empty_rearrangements_keep_shape_dtype_and_empty_gradients() {
    for mode in MODES {
        for dtype in DTYPES {
            for (shape, output_shape) in [
                ([0, 2, 4, 4], [0, 4, 8]),
                ([1, 0, 4, 4], [1, 4, 0]),
                ([1, 2, 0, 4], [1, 0, 8]),
                ([1, 2, 4, 0], [1, 0, 8]),
            ] {
                let mut session = FrankenTorchSession::new(mode);
                let input = tensor(&mut session, vec![], &shape, dtype, true);
                let output = session.patch_embed(input, 2).unwrap();
                assert_permutation(&mut session, input, output, &output_shape, &[]);
            }
            for (shape, output_shape) in [
                ([0, 4, 4, 2], [0, 2, 2, 2]),
                ([1, 4, 4, 0], [4, 2, 2, 0]),
                ([1, 0, 4, 2], [0, 2, 2, 2]),
                ([1, 4, 0, 2], [0, 2, 2, 2]),
            ] {
                let mut session = FrankenTorchSession::new(mode);
                let input = tensor(&mut session, vec![], &shape, dtype, true);
                let output = session.window_partition(input, 2).unwrap();
                assert_permutation(&mut session, input, output, &output_shape, &[]);
            }
            let mut session = FrankenTorchSession::new(mode);
            let input = tensor(&mut session, vec![], &[0, 2, 2, 3], dtype, true);
            let output = session.window_reverse(input, 2, 4, 6).unwrap();
            assert_permutation(&mut session, input, output, &[0, 4, 6, 3], &[]);
        }
    }
}

#[test]
fn no_grad_rearrangements_do_not_retain_training_edges() {
    for dtype in DTYPES {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let input = tensor(&mut session, vec![1.0; 16], &[1, 4, 4, 1], dtype, true);
        let image = tensor(&mut session, vec![1.0; 16], &[1, 1, 4, 4], dtype, true);
        let training_windows = session.window_partition(input, 2).unwrap();
        session.no_grad_enter();
        let patches = session.patch_embed(image, 2).unwrap();
        let windows = session.window_partition(input, 2).unwrap();
        let restored = session.window_reverse(training_windows, 2, 4, 4).unwrap();
        session.no_grad_exit();
        assert!(session.is_grad_enabled());
        assert!(session.tensor_requires_grad(training_windows).unwrap());
        for output in [patches, windows, restored] {
            assert!(!session.tensor_requires_grad(output).unwrap());
            assert_eq!(session.tensor_dtype(output).unwrap(), dtype);
        }
    }
}

fn fails_without_nodes(
    session: &mut FrankenTorchSession,
    operation: impl FnOnce(&mut FrankenTorchSession) -> Result<TensorNodeId, AutogradError>,
) {
    let before = session.autograd_graph_node_count();
    assert!(operation(session).is_err());
    assert_eq!(session.autograd_graph_node_count(), before);
}

#[test]
fn invalid_rearrangements_fail_before_graph_mutation() {
    let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
    let image = tensor(&mut session, vec![1.0; 16], &[1, 1, 4, 4], DType::F64, true);
    let features = tensor(&mut session, vec![1.0; 16], &[1, 4, 4, 1], DType::F64, true);
    let windows = tensor(&mut session, vec![1.0; 16], &[4, 2, 2, 1], DType::F64, true);
    let incomplete = tensor(&mut session, vec![1.0; 12], &[3, 2, 2, 1], DType::F64, true);
    let rank_two = tensor(&mut session, vec![1.0; 4], &[2, 2], DType::F64, true);
    let empty = tensor(&mut session, vec![], &[0, 0, 0, 0], DType::F64, true);
    let empty_windows = tensor(&mut session, vec![], &[0, 1, 1, 1], DType::F64, true);
    for size in [0, 3] {
        fails_without_nodes(&mut session, |s| s.patch_embed(image, size));
        fails_without_nodes(&mut session, |s| s.window_partition(features, size));
    }
    fails_without_nodes(&mut session, |s| s.patch_embed(rank_two, 2));
    fails_without_nodes(&mut session, |s| s.window_partition(rank_two, 2));
    fails_without_nodes(&mut session, |s| s.window_reverse(rank_two, 2, 4, 4));
    fails_without_nodes(&mut session, |s| s.window_reverse(windows, 0, 4, 4));
    fails_without_nodes(&mut session, |s| s.window_reverse(windows, 1, 4, 4));
    fails_without_nodes(&mut session, |s| s.window_reverse(windows, 2, 0, 4));
    fails_without_nodes(&mut session, |s| s.window_reverse(windows, 2, 4, 0));
    fails_without_nodes(&mut session, |s| s.window_reverse(windows, 2, 3, 4));
    fails_without_nodes(&mut session, |s| s.window_reverse(windows, 2, 4, 3));
    fails_without_nodes(&mut session, |s| s.window_reverse(incomplete, 2, 4, 4));
    fails_without_nodes(&mut session, |s| s.patch_embed(empty, usize::MAX));
    fails_without_nodes(&mut session, |s| s.window_partition(empty, usize::MAX));
    fails_without_nodes(&mut session, |s| {
        s.window_reverse(empty_windows, 1, usize::MAX, usize::MAX)
    });
    let missing = TensorNodeId(usize::MAX);
    fails_without_nodes(&mut session, |s| s.patch_embed(missing, 2));
    fails_without_nodes(&mut session, |s| s.window_partition(missing, 2));
    fails_without_nodes(&mut session, |s| s.window_reverse(missing, 2, 4, 4));
}
