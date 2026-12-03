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

// Fixed one-dimensional interpolation matrices. The multidimensional reference
// below is their tensor product, followed by an ordinary matrix-vector product;
// it does not call an interpolation, pooling, gather, or resize implementation.
fn resize_axis_fixture(mode: &str) -> Vec<Vec<f64>> {
    match mode {
        "nearest" => vec![
            vec![1.0, 0.0, 0.0],
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ],
        "nearest-exact" => vec![
            vec![1.0, 0.0, 0.0],
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
            vec![0.0, 0.0, 1.0],
        ],
        "area" => vec![vec![0.5, 0.5, 0.0], vec![0.0, 0.5, 0.5]],
        "bicubic" => vec![
            vec![1.10546875, -0.10546875],
            vec![0.7734375, 0.2265625],
            vec![0.2265625, 0.7734375],
            vec![-0.10546875, 1.10546875],
        ],
        _ => vec![
            vec![1.0, 0.0],
            vec![0.75, 0.25],
            vec![0.25, 0.75],
            vec![0.0, 1.0],
        ],
    }
}

fn resize_product_matrix(axis: &[Vec<f64>], dimensions: usize) -> Vec<Vec<f64>> {
    let mut matrix = vec![vec![1.0]];
    for _ in 0..dimensions {
        matrix = matrix
            .iter()
            .flat_map(|left| {
                axis.iter().map(move |right| {
                    left.iter()
                        .flat_map(|a| right.iter().map(move |b| a * b))
                        .collect()
                })
            })
            .collect();
    }
    matrix
}

fn resize_reference(source: &[f64], matrix: &[Vec<f64>]) -> Vec<f64> {
    source
        .chunks(matrix[0].len())
        .flat_map(|plane| {
            matrix
                .iter()
                .map(move |row| row.iter().zip(plane).map(|(a, b)| a * b).sum())
        })
        .collect()
}

fn resize_adjoint(weights: &[f64], matrix: &[Vec<f64>]) -> Vec<f64> {
    weights
        .chunks(matrix.len())
        .flat_map(|plane| {
            (0..matrix[0].len()).map(move |column| {
                matrix
                    .iter()
                    .zip(plane)
                    .map(|(row, weight)| row[column] * weight)
                    .sum()
            })
        })
        .collect()
}

fn assert_resize_close(actual: &[f64], expected: &[f64], dtype: DType) {
    let tolerance = match dtype {
        DType::F64 => 2e-11,
        DType::F32 => 1e-5,
        DType::F16 => 4e-3,
        DType::BF16 => 2.5e-2,
        _ => panic!("non-floating resize test"),
    };
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= tolerance * (1.0 + expected.abs()),
            "{dtype:?} element {index}: actual={actual}, expected={expected}"
        );
    }
}

fn assert_resize_operator(
    session: &mut FrankenTorchSession,
    input: TensorNodeId,
    output: TensorNodeId,
    output_shape: &[usize],
    matrix: &[Vec<f64>],
) {
    let dtype = session.tensor_dtype(input).unwrap();
    assert_eq!(session.tensor_dtype(output).unwrap(), dtype);
    assert_eq!(session.tensor_shape(output).unwrap(), output_shape);
    assert_eq!(
        session.tensor_device(output).unwrap(),
        session.tensor_device(input).unwrap()
    );
    let expected = resize_reference(&values(session, input), matrix);
    assert_resize_close(&values(session, output), &expected, dtype);
    let grad = session.tensor_requires_grad(input).unwrap();
    assert_eq!(session.tensor_requires_grad(output).unwrap(), grad);
    if grad {
        let weights: Vec<f64> = (0..expected.len())
            .map(|i| ((i % 7) as f64 - 3.0) / 4.0)
            .collect();
        let expected_gradient = resize_adjoint(&weights, matrix);
        let actual = session
            .tensor_autograd_grad(&[output], &[input], Some(&[weights]), false, false)
            .unwrap();
        assert_resize_close(actual[0].as_ref().unwrap(), &expected_gradient, dtype);
    }
}

const RESIZE_CASES: [(&str, usize); 13] = [
    ("nearest", 1),
    ("nearest", 2),
    ("nearest", 3),
    ("nearest-exact", 1),
    ("nearest-exact", 2),
    ("nearest-exact", 3),
    ("linear", 1),
    ("bilinear", 2),
    ("bicubic", 2),
    ("trilinear", 3),
    ("area", 1),
    ("area", 2),
    ("area", 3),
];

#[test]
fn resize_all_modes_preserve_typed_values_and_weighted_gradients() {
    for mode in MODES {
        for dtype in DTYPES {
            for (operation, dimensions) in RESIZE_CASES {
                let axis = resize_axis_fixture(operation);
                let matrix = resize_product_matrix(&axis, dimensions);
                for grad in [false, true] {
                    let mut session = FrankenTorchSession::new(mode);
                    let mut shape = vec![2, 2];
                    shape.extend(vec![axis[0].len(); dimensions]);
                    let mut output_shape = vec![2, 2];
                    output_shape.extend(vec![axis.len(); dimensions]);
                    let source = (0..shape.iter().product::<usize>())
                        .map(|i| ((i % 19) as f64 - 8.0) / 8.0)
                        .collect();
                    let input = tensor(&mut session, source, &shape, dtype, grad);
                    let output = session
                        .tensor_interpolate(
                            input,
                            Some(vec![axis.len(); dimensions]),
                            None,
                            operation,
                            None,
                        )
                        .unwrap();
                    assert_resize_operator(&mut session, input, output, &output_shape, &matrix);
                }
            }
        }
    }
}

// Explicit scale_factor=1.6 maps four input pixels to six output pixels.
// Its inverse is exactly 5/8, distinct from the inferred 4/6 resize ratio.
fn resize_scale_axis_fixture(operation: &str) -> Vec<Vec<f64>> {
    match operation {
        "nearest" => [0, 0, 1, 1, 2, 3]
            .into_iter()
            .map(|index| {
                let mut row = vec![0.0; 4];
                row[index] = 1.0;
                row
            })
            .collect(),
        "nearest-exact" => [0, 0, 1, 2, 2, 3]
            .into_iter()
            .map(|index| {
                let mut row = vec![0.0; 4];
                row[index] = 1.0;
                row
            })
            .collect(),
        "bicubic" => vec![
            vec![1.09283447265625, -0.09283447265625, 0.0, 0.0],
            vec![0.5701904296875, 0.51055908203125, -0.08074951171875, 0.0],
            vec![
                -0.04119873046875,
                0.99151611328125,
                0.05242919921875,
                -0.00274658203125,
            ],
            vec![
                -0.05035400390625,
                0.34271240234375,
                0.81842041015625,
                -0.11077880859375,
            ],
            vec![0.0, -0.11077880859375, 0.81842041015625, 0.2923583984375],
            vec![0.0, -0.00274658203125, 0.05242919921875, 0.9503173828125],
        ],
        _ => vec![
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.5625, 0.4375, 0.0, 0.0],
            vec![0.0, 0.9375, 0.0625, 0.0],
            vec![0.0, 0.3125, 0.6875, 0.0],
            vec![0.0, 0.0, 0.6875, 0.3125],
            vec![0.0, 0.0, 0.0625, 0.9375],
        ],
    }
}

#[test]
fn resize_fractional_scales_keep_requested_sampling_coordinates() {
    for mode in MODES {
        for dtype in DTYPES {
            for (operation, dimensions) in RESIZE_CASES {
                if operation == "area" {
                    continue;
                }
                let matrix =
                    resize_product_matrix(&resize_scale_axis_fixture(operation), dimensions);
                for grad in [false, true] {
                    let mut session = FrankenTorchSession::new(mode);
                    let mut shape = vec![1, 2];
                    shape.extend(vec![4; dimensions]);
                    let mut output_shape = vec![1, 2];
                    output_shape.extend(vec![6; dimensions]);
                    let source = (0..shape.iter().product::<usize>())
                        .map(|i| ((i % 13) as f64 - 5.0) / 8.0)
                        .collect();
                    let input = tensor(&mut session, source, &shape, dtype, grad);
                    let output = session
                        .functional_interpolate(
                            input,
                            None,
                            Some(vec![1.6; dimensions]),
                            operation,
                            None,
                        )
                        .unwrap();
                    assert_resize_operator(&mut session, input, output, &output_shape, &matrix);
                }
            }
        }
    }
}

#[test]
fn resize_same_size_linear_and_exact_nearest_keep_distinct_coordinates() {
    for dtype in DTYPES {
        for grad in [false, true] {
            for (operation, scale, expected) in [
                ("linear", 1.2, vec![0.0, 4.0, 16.0, 36.0]),
                ("nearest-exact", 1.2, vec![0.0, 4.0, 16.0, 16.0]),
                (
                    "nearest-exact",
                    2.2,
                    vec![0.0, 0.0, 4.0, 4.0, 16.0, 16.0, 16.0, 36.0],
                ),
            ] {
                let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
                let input = tensor(
                    &mut session,
                    vec![0.0, 4.0, 16.0, 36.0],
                    &[1, 1, 4],
                    dtype,
                    grad,
                );
                let output = session
                    .tensor_interpolate(input, None, Some(vec![scale]), operation, None)
                    .unwrap();
                assert_eq!(session.tensor_dtype(output).unwrap(), dtype);
                assert_eq!(values(&session, output), expected);
                if grad {
                    let mut expected_gradient = vec![0.0; 4];
                    for value in expected {
                        let index = [0.0, 4.0, 16.0, 36.0]
                            .iter()
                            .position(|&source| source == value)
                            .unwrap();
                        expected_gradient[index] += 1.0;
                    }
                    let output_len = session.tensor_numel(output).unwrap();
                    let gradients = session
                        .tensor_autograd_grad(
                            &[output],
                            &[input],
                            Some(&[vec![1.0; output_len]]),
                            false,
                            false,
                        )
                        .unwrap();
                    assert_eq!(gradients, vec![Some(expected_gradient)]);
                }
            }
        }
    }
}

#[test]
fn resize_align_corners_singletons_select_the_first_spatial_corner() {
    for mode in MODES {
        for dtype in DTYPES {
            for (operation, dimensions) in [
                ("linear", 1),
                ("bilinear", 2),
                ("bicubic", 2),
                ("trilinear", 3),
            ] {
                for grad in [false, true] {
                    let mut session = FrankenTorchSession::new(mode);
                    let mut shape = vec![1, 1];
                    shape.extend(vec![3; dimensions]);
                    let length: usize = shape.iter().product();
                    let input = tensor(
                        &mut session,
                        (0..length).map(|i| i as f64 + 2.0).collect(),
                        &shape,
                        dtype,
                        grad,
                    );
                    let output = session
                        .tensor_interpolate(
                            input,
                            Some(vec![1; dimensions]),
                            None,
                            operation,
                            Some(true),
                        )
                        .unwrap();
                    assert_eq!(values(&session, output), vec![2.0]);
                    assert_eq!(session.tensor_dtype(output).unwrap(), dtype);
                    if grad {
                        let gradients = session
                            .tensor_autograd_grad(
                                &[output],
                                &[input],
                                Some(&[vec![3.0]]),
                                false,
                                false,
                            )
                            .unwrap();
                        let mut expected = vec![0.0; length];
                        expected[0] = 3.0;
                        assert_eq!(gradients, vec![Some(expected)]);
                    }
                }
            }
        }
    }
}

#[test]
fn resize_strided_offset_inputs_use_logical_coordinates() {
    for dtype in DTYPES {
        for (operation, dimensions) in RESIZE_CASES {
            let axis = resize_axis_fixture(operation);
            let matrix = resize_product_matrix(&axis, dimensions);
            for grad in [false, true] {
                let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
                let mut shape = vec![1, 2];
                shape.extend(vec![axis[0].len(); dimensions]);
                let mut strides = vec![2; shape.len()];
                for dim in (0..shape.len() - 1).rev() {
                    strides[dim] = strides[dim + 1] * shape[dim + 1] + 3;
                }
                let backing_len = 4 + shape
                    .iter()
                    .zip(&strides)
                    .map(|(&extent, &stride)| (extent - 1) * stride)
                    .sum::<usize>();
                let backing = DenseTensor::from_storage(
                    TensorMeta::from_shape(vec![backing_len], DType::F64, Device::Cpu),
                    (0..backing_len)
                        .map(|i| ((i % 23) as f64 - 9.0) / 8.0)
                        .collect(),
                )
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
                let meta =
                    TensorMeta::from_shape_and_strides(shape, strides, 3, dtype, Device::Cpu)
                        .unwrap();
                let storage =
                    DenseTensor::from_typed_storage(meta, backing.typed_storage().clone()).unwrap();
                let input = session.tensor_variable_from_storage(storage, grad);
                let output = session
                    .tensor_interpolate(
                        input,
                        Some(vec![axis.len(); dimensions]),
                        None,
                        operation,
                        None,
                    )
                    .unwrap();
                let mut output_shape = vec![1, 2];
                output_shape.extend(vec![axis.len(); dimensions]);
                assert_resize_operator(&mut session, input, output, &output_shape, &matrix);
            }
        }
    }
}

#[test]
fn resize_empty_batches_and_no_grad_preserve_dtype_and_graph_contracts() {
    for dtype in DTYPES {
        for (operation, dimensions) in RESIZE_CASES {
            let axis = resize_axis_fixture(operation);
            for empty in [false, true] {
                let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
                let mut shape = vec![usize::from(!empty), 2];
                shape.extend(vec![axis[0].len(); dimensions]);
                let input = tensor(
                    &mut session,
                    vec![1.0; shape.iter().product()],
                    &shape,
                    dtype,
                    true,
                );
                if empty {
                    let output = session
                        .tensor_interpolate(
                            input,
                            Some(vec![axis.len(); dimensions]),
                            None,
                            operation,
                            None,
                        )
                        .unwrap();
                    let mut expected_shape = vec![0, 2];
                    expected_shape.extend(vec![axis.len(); dimensions]);
                    assert_eq!(session.tensor_shape(output).unwrap(), expected_shape);
                    assert_eq!(session.tensor_dtype(output).unwrap(), dtype);
                    assert!(session.tensor_requires_grad(output).unwrap());
                    let gradients = session
                        .tensor_autograd_grad(&[output], &[input], Some(&[vec![]]), false, false)
                        .unwrap();
                    assert_eq!(gradients, vec![Some(vec![])]);
                }
                session.no_grad_enter();
                let output = session
                    .tensor_interpolate(
                        input,
                        Some(vec![axis.len(); dimensions]),
                        None,
                        operation,
                        None,
                    )
                    .unwrap();
                session.no_grad_exit();
                assert!(session.is_grad_enabled());
                assert!(!session.tensor_requires_grad(output).unwrap());
                assert_eq!(session.tensor_dtype(output).unwrap(), dtype);
                assert_eq!(
                    values(&session, output).len(),
                    usize::from(!empty) * 2 * axis.len().pow(dimensions as u32)
                );
            }
        }
    }
}

#[test]
fn resize_bilinear_preserves_nonlinear_upstream_second_and_third_derivatives() {
    let matrix = resize_product_matrix(&resize_axis_fixture("bilinear"), 2);
    let source = vec![-0.75, 0.25, 0.5, 1.0];
    let expected_output = resize_reference(&source, &matrix);
    let weights: Vec<f64> = (0..16).map(|i| ((i % 5) as f64 - 2.0) / 4.0).collect();
    let expected_first = resize_adjoint(
        &expected_output
            .iter()
            .zip(&weights)
            .map(|(y, w)| 3.0 * w * y * y)
            .collect::<Vec<_>>(),
        &matrix,
    );
    let expected_second = resize_adjoint(
        &expected_output
            .iter()
            .zip(&weights)
            .map(|(y, w)| 6.0 * w * y)
            .collect::<Vec<_>>(),
        &matrix,
    );
    let expected_third = resize_adjoint(
        &weights.iter().map(|w| 6.0 * w).collect::<Vec<_>>(),
        &matrix,
    );
    for mode in MODES {
        for dtype in DTYPES {
            let mut session = FrankenTorchSession::new(mode);
            let input = tensor(&mut session, source.clone(), &[1, 1, 2, 2], dtype, true);
            let output = session
                .tensor_interpolate(input, Some(vec![4, 4]), None, "bilinear", None)
                .unwrap();
            let output = session.tensor_to_dtype(output, DType::F64).unwrap();
            let weight = tensor(
                &mut session,
                weights.clone(),
                &[1, 1, 4, 4],
                DType::F64,
                false,
            );
            let cube = session.tensor_pow(output, 3.0).unwrap();
            let weighted = session.tensor_mul(cube, weight).unwrap();
            let loss = session.tensor_sum(weighted).unwrap();
            let first = session
                .tensor_autograd_grad_report(&[loss], &[input], None, true, true)
                .unwrap();
            let first_node = first.gradient_node(input).unwrap();
            let second = session
                .tensor_autograd_grad_report(
                    &[first_node],
                    &[input],
                    Some(&[vec![1.0; 4]]),
                    true,
                    true,
                )
                .unwrap();
            let second_node = second.gradient_node(input).unwrap();
            let third = session
                .tensor_autograd_grad_report(
                    &[second_node],
                    &[input],
                    Some(&[vec![1.0; 4]]),
                    false,
                    false,
                )
                .unwrap();
            assert_resize_close(first.gradient(input).unwrap(), &expected_first, dtype);
            assert_resize_close(second.gradient(input).unwrap(), &expected_second, dtype);
            assert_resize_close(third.gradient(input).unwrap(), &expected_third, dtype);
        }
    }
}

#[test]
fn resize_nearest_preserves_nonfinite_values_and_signed_zero() {
    for dtype in DTYPES {
        for (operation, expected_indices) in [
            ("nearest", [0, 0, 1, 1, 2]),
            ("nearest-exact", [0, 0, 1, 2, 2]),
        ] {
            for grad in [false, true] {
                let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
                let input = tensor(
                    &mut session,
                    vec![-0.0, f64::NAN, f64::INFINITY],
                    &[1, 1, 3],
                    dtype,
                    grad,
                );
                let output = session
                    .tensor_interpolate(input, Some(vec![5]), None, operation, None)
                    .unwrap();
                let source = values(&session, input);
                for (&actual, &index) in values(&session, output).iter().zip(&expected_indices) {
                    assert_eq!(actual.to_bits(), source[index].to_bits());
                }
                if grad {
                    let gradients = session
                        .tensor_autograd_grad(
                            &[output],
                            &[input],
                            Some(&[vec![1.0; 5]]),
                            false,
                            false,
                        )
                        .unwrap();
                    let mut expected = vec![0.0; 3];
                    for index in expected_indices {
                        expected[index] += 1.0;
                    }
                    assert_eq!(gradients, vec![Some(expected)]);
                }
            }
        }
    }
}

#[test]
fn resize_linear_adjoint_does_not_depend_on_mutated_original_input_values() {
    for dtype in [DType::F64, DType::F32] {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let input = tensor(&mut session, vec![2.0, 7.0], &[1, 1, 2], dtype, true);
        let output = session
            .tensor_interpolate(input, Some(vec![4]), None, "linear", None)
            .unwrap();
        session.no_grad_enter();
        session.tensor_add_scalar_(input, 10.0).unwrap();
        session.no_grad_exit();
        let gradients = session
            .tensor_autograd_grad(
                &[output],
                &[input],
                Some(&[vec![1.0, 2.0, 3.0, 4.0]]),
                false,
                false,
            )
            .unwrap();
        assert_eq!(gradients, vec![Some(vec![3.25, 6.75])]);
    }
}

#[test]
fn invalid_resize_requests_fail_before_recording_graph_nodes() {
    let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
    let input = tensor(&mut session, vec![1.0; 4], &[1, 1, 2, 2], DType::F32, true);
    let zero_channels = tensor(&mut session, vec![], &[1, 0, 2, 2], DType::F32, true);
    let empty_batch = tensor(&mut session, vec![], &[0, 1, 2, 2], DType::F32, true);
    let rank_two = tensor(&mut session, vec![1.0; 4], &[2, 2], DType::F32, true);
    for operation in ["nearest", "nearest-exact", "area"] {
        for align in [false, true] {
            fails_without_nodes(&mut session, |s| {
                s.tensor_interpolate(input, Some(vec![4, 4]), None, operation, Some(align))
            });
        }
    }
    for size in [vec![0, 4], vec![4], vec![4, 4, 4]] {
        fails_without_nodes(&mut session, |s| {
            s.tensor_interpolate(input, Some(size), None, "bilinear", None)
        });
    }
    for scale in [0.0, -1.0, f64::NAN, f64::INFINITY, 0.1] {
        fails_without_nodes(&mut session, |s| {
            s.tensor_interpolate(input, None, Some(vec![scale, 2.0]), "bilinear", None)
        });
    }
    for operation in ["linear", "trilinear", "invalid"] {
        fails_without_nodes(&mut session, |s| {
            s.tensor_interpolate(input, Some(vec![4, 4]), None, operation, None)
        });
    }
    fails_without_nodes(&mut session, |s| {
        s.tensor_interpolate(input, None, None, "bilinear", None)
    });
    fails_without_nodes(&mut session, |s| {
        s.tensor_interpolate(
            input,
            Some(vec![4, 4]),
            Some(vec![2.0, 2.0]),
            "bilinear",
            None,
        )
    });
    fails_without_nodes(&mut session, |s| {
        s.tensor_interpolate(input, None, Some(vec![2.0]), "bilinear", None)
    });
    fails_without_nodes(&mut session, |s| {
        s.tensor_interpolate(zero_channels, Some(vec![4, 4]), None, "bilinear", None)
    });
    fails_without_nodes(&mut session, |s| {
        s.tensor_interpolate(rank_two, Some(vec![4, 4]), None, "bilinear", None)
    });
    fails_without_nodes(&mut session, |s| {
        s.tensor_interpolate(
            empty_batch,
            Some(vec![usize::MAX, usize::MAX]),
            None,
            "bilinear",
            None,
        )
    });
    fails_without_nodes(&mut session, |s| {
        s.tensor_interpolate(
            TensorNodeId(usize::MAX),
            Some(vec![4, 4]),
            None,
            "bilinear",
            None,
        )
    });
}

fn adaptive_pool(
    session: &mut FrankenTorchSession,
    input: TensorNodeId,
    output_size: &[usize],
) -> Result<TensorNodeId, AutogradError> {
    match output_size {
        [width] => session.functional_adaptive_avg_pool1d(input, *width),
        [height, width] => session.functional_adaptive_avg_pool2d(input, (*height, *width)),
        [depth, height, width] => {
            session.functional_adaptive_avg_pool3d(input, (*depth, *height, *width))
        }
        _ => panic!("invalid adaptive pooling fixture rank"),
    }
}

#[test]
fn adaptive_pool_unbatched_typed_training_uses_exact_averaging_bins() {
    let axis = resize_axis_fixture("area");
    for mode in MODES {
        for dtype in DTYPES {
            for dimensions in 1..=3 {
                let mut session = FrankenTorchSession::new(mode);
                let mut shape = vec![2];
                shape.extend(vec![3; dimensions]);
                let input = tensor(
                    &mut session,
                    (0..shape.iter().product::<usize>())
                        .map(|i| ((i % 13) as f64 - 4.0) / 8.0)
                        .collect(),
                    &shape,
                    dtype,
                    true,
                );
                let output = adaptive_pool(&mut session, input, &vec![2; dimensions]).unwrap();
                let mut output_shape = vec![2];
                output_shape.extend(vec![2; dimensions]);
                assert_resize_operator(
                    &mut session,
                    input,
                    output,
                    &output_shape,
                    &resize_product_matrix(&axis, dimensions),
                );

                session.no_grad_enter();
                let output = adaptive_pool(&mut session, input, &vec![2; dimensions]).unwrap();
                session.no_grad_exit();
                assert_eq!(session.tensor_dtype(output).unwrap(), dtype);
                assert!(!session.tensor_requires_grad(output).unwrap());
                let expected = resize_reference(
                    &values(&session, input),
                    &resize_product_matrix(&axis, dimensions),
                );
                assert_resize_close(&values(&session, output), &expected, dtype);
            }
        }
    }
}

#[test]
fn adaptive_pool_empty_spatial_outputs_keep_typed_inference_contracts() {
    for dtype in DTYPES {
        for dimensions in 1..=3 {
            for empty_axis in 0..dimensions {
                for no_grad in [false, true] {
                    let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
                    let mut shape = vec![1, 2];
                    shape.extend(vec![3; dimensions]);
                    let input = tensor(
                        &mut session,
                        vec![1.0; shape.iter().product()],
                        &shape,
                        dtype,
                        no_grad,
                    );
                    let mut output_size = vec![4; dimensions];
                    output_size[empty_axis] = 0;
                    if no_grad {
                        session.no_grad_enter();
                    }
                    let output = adaptive_pool(&mut session, input, &output_size).unwrap();
                    if no_grad {
                        session.no_grad_exit();
                    }
                    let mut expected_shape = vec![1, 2];
                    expected_shape.extend(output_size);
                    assert_eq!(session.tensor_shape(output).unwrap(), expected_shape);
                    assert_eq!(session.tensor_dtype(output).unwrap(), dtype);
                    assert_eq!(session.tensor_device(output).unwrap(), Device::Cpu);
                    assert!(!session.tensor_requires_grad(output).unwrap());
                    assert!(values(&session, output).is_empty());
                    assert!(session.is_grad_enabled());
                }
            }
        }
    }
}
