//! Public module contracts for typed activation training. The independent
//! formulas below follow PyTorch's ATen activation kernels, including the
//! inclusive threshold/shrink boundaries and ELU-family derivative at zero.
use std::sync::Arc;

use ft_api::FrankenTorchSession;
use ft_autograd::{AutogradError, TensorNodeId};
use ft_core::{DType, DenseTensor, Device, ExecutionMode, TensorMeta, TensorStorage};
use ft_nn::{CELU, Hardshrink, Module, SELU, Softshrink, Softsign, Threshold};

const SELU_ALPHA: f64 = 1.673_263_242_354_377_2;
const SELU_SCALE: f64 = 1.050_700_987_355_480_5;

#[derive(Clone, Copy, Debug)]
enum Activation {
    Celu,
    Selu,
    Threshold,
    Softshrink,
    Hardshrink,
    Softsign,
}

const ACTIVATIONS: [Activation; 6] = [
    Activation::Celu,
    Activation::Selu,
    Activation::Threshold,
    Activation::Softshrink,
    Activation::Hardshrink,
    Activation::Softsign,
];

impl Activation {
    fn forward(
        self,
        session: &mut FrankenTorchSession,
        input: TensorNodeId,
    ) -> Result<TensorNodeId, AutogradError> {
        match self {
            Self::Celu => CELU::new(2.0).forward(session, input),
            Self::Selu => SELU.forward(session, input),
            Self::Threshold => Threshold::new(0.5, -1.0).forward(session, input),
            Self::Softshrink => Softshrink::new(0.5).forward(session, input),
            Self::Hardshrink => Hardshrink::new(0.5).forward(session, input),
            Self::Softsign => Softsign.forward(session, input),
        }
    }

    fn value(self, x: f64) -> f64 {
        match self {
            Self::Celu => {
                if x > 0.0 {
                    x
                } else {
                    2.0 * (x / 2.0).exp_m1()
                }
            }
            Self::Selu => {
                if x > 0.0 {
                    SELU_SCALE * x
                } else {
                    SELU_SCALE * SELU_ALPHA * x.exp_m1()
                }
            }
            Self::Threshold => {
                if x <= 0.5 {
                    -1.0
                } else {
                    x
                }
            }
            Self::Softshrink => {
                if x > 0.5 {
                    x - 0.5
                } else if x < -0.5 {
                    x + 0.5
                } else {
                    x * 0.0
                }
            }
            Self::Hardshrink => {
                if x.abs() <= 0.5 {
                    0.0
                } else {
                    x
                }
            }
            Self::Softsign => x / (1.0 + x.abs()),
        }
    }

    fn derivative(self, x: f64) -> f64 {
        match self {
            Self::Celu => {
                if x > 0.0 {
                    1.0
                } else {
                    (x / 2.0).exp()
                }
            }
            Self::Selu => {
                if x > 0.0 {
                    SELU_SCALE
                } else {
                    SELU_SCALE * SELU_ALPHA * x.exp()
                }
            }
            Self::Threshold => {
                if x <= 0.5 {
                    0.0
                } else {
                    1.0
                }
            }
            Self::Softshrink | Self::Hardshrink => {
                if x.abs() <= 0.5 {
                    0.0
                } else {
                    1.0
                }
            }
            Self::Softsign => (1.0 + x.abs()).powi(-2),
        }
    }
}

fn variable(
    session: &mut FrankenTorchSession,
    values: &[f64],
    shape: &[usize],
    dtype: DType,
    requires_grad: bool,
) -> TensorNodeId {
    let tensor = DenseTensor::from_contiguous_values(values.to_vec(), shape.to_vec(), Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
    session.tensor_variable_from_storage(tensor, requires_grad)
}

fn close(actual: &[f64], expected: &[f64], dtype: DType) {
    assert_eq!(actual.len(), expected.len());
    let tolerance = if dtype == DType::F32 { 3e-6 } else { 2e-12 };
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let matches = if expected.is_nan() {
            actual.is_nan()
        } else if expected.is_infinite() {
            actual == expected
        } else {
            (actual - expected).abs() <= tolerance * expected.abs().max(1.0)
        };
        assert!(
            matches,
            "element {index}: got {actual}, expected {expected} ({dtype:?})"
        );
    }
}

#[test]
fn activation_modules_preserve_dtype_and_weighted_boundary_gradients() {
    let values = [-2.0, -0.5, 0.0, 0.5, 1.25, 1000.0];
    let seed = [0.5, -1.0, 2.0, 0.25, -0.75, 1.5];
    for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
        for dtype in [DType::F32, DType::F64] {
            for activation in ACTIVATIONS {
                let mut session = FrankenTorchSession::new(mode);
                let input = variable(&mut session, &values, &[2, 3], dtype, true);
                let output = activation.forward(&mut session, input).unwrap();
                assert_eq!(
                    session.tensor_dtype(output).unwrap(),
                    dtype,
                    "{activation:?}"
                );
                assert_eq!(session.tensor_shape(output).unwrap(), vec![2, 3]);
                close(
                    &session.tensor_values_lossy_f64(output).unwrap(),
                    &values.map(|x| activation.value(x)),
                    dtype,
                );
                let gradients = session
                    .tensor_autograd_grad(&[output], &[input], Some(&[seed.to_vec()]), false, false)
                    .unwrap();
                let expected: Vec<f64> = values
                    .iter()
                    .zip(seed)
                    .map(|(&x, weight)| weight * activation.derivative(x))
                    .collect();
                close(gradients[0].as_ref().unwrap(), &expected, dtype);
            }
        }
    }
}

#[test]
fn activation_native_and_training_forwards_agree_on_extremes() {
    let values = [
        f64::NEG_INFINITY,
        -1000.0,
        -0.5,
        0.0,
        0.5,
        1000.0,
        f64::INFINITY,
        f64::NAN,
    ];
    for dtype in [DType::F32, DType::F64] {
        for requires_grad in [false, true] {
            for activation in ACTIVATIONS {
                let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
                let input = variable(&mut session, &values, &[values.len()], dtype, requires_grad);
                let output = activation.forward(&mut session, input).unwrap();
                assert_eq!(session.tensor_dtype(output).unwrap(), dtype);
                close(
                    &session.tensor_values_lossy_f64(output).unwrap(),
                    &values.map(|x| activation.value(x)),
                    dtype,
                );
            }
        }
    }
}

#[test]
fn activation_modules_read_logical_strided_values_and_gradients() {
    let values = [-2.0, -0.5, 0.0, 0.5, 1.25, 1000.0];
    let storage = [
        99.0, values[0], values[1], values[2], 99.0, values[3], values[4], values[5], 99.0,
    ];
    for dtype in [DType::F32, DType::F64] {
        for activation in ACTIVATIONS {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let meta =
                TensorMeta::from_shape_and_strides(vec![2, 3], vec![4, 1], 1, dtype, Device::Cpu)
                    .unwrap();
            let typed_storage = if dtype == DType::F32 {
                TensorStorage::F32(Arc::new(storage.iter().map(|&x| x as f32).collect()))
            } else {
                TensorStorage::F64(Arc::new(storage.to_vec()))
            };
            let tensor = DenseTensor::from_typed_storage(meta, typed_storage).unwrap();
            let input = session.tensor_variable_from_storage(tensor, true);
            let output = activation.forward(&mut session, input).unwrap();
            assert_eq!(session.tensor_dtype(output).unwrap(), dtype);
            assert_eq!(session.tensor_shape(output).unwrap(), vec![2, 3]);
            close(
                &session.tensor_values_lossy_f64(output).unwrap(),
                &values.map(|x| activation.value(x)),
                dtype,
            );
            let gradients = session
                .tensor_autograd_grad(
                    &[output],
                    &[input],
                    Some(&[vec![1.0; values.len()]]),
                    false,
                    false,
                )
                .unwrap();
            close(
                gradients[0].as_ref().unwrap(),
                &values.map(|x| activation.derivative(x)),
                dtype,
            );
        }
    }
}

#[test]
fn exponential_activation_higher_derivatives_mask_before_exponentiating() {
    let values = [-2.0, 0.0, 1000.0];
    let weights = [0.5, 2.0, -3.0];
    for dtype in [DType::F32, DType::F64] {
        for activation in [Activation::Celu, Activation::Selu] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let input = variable(&mut session, &values, &[3], dtype, true);
            let output = activation.forward(&mut session, input).unwrap();
            let first = session
                .tensor_autograd_grad_report(
                    &[output],
                    &[input],
                    Some(&[weights.to_vec()]),
                    true,
                    true,
                )
                .unwrap();
            let expected_first: Vec<f64> = values
                .iter()
                .zip(weights)
                .map(|(&x, weight)| weight * activation.derivative(x))
                .collect();
            close(first.gradient(input).unwrap(), &expected_first, dtype);
            let second = session
                .tensor_autograd_grad_report(
                    &[first.gradient_node(input).unwrap()],
                    &[input],
                    Some(&[vec![1.0; 3]]),
                    true,
                    true,
                )
                .unwrap();
            let curvature_scale = if matches!(activation, Activation::Celu) {
                0.5
            } else {
                1.0
            };
            let expected_second = [
                expected_first[0] * curvature_scale,
                expected_first[1] * curvature_scale,
                0.0,
            ];
            close(second.gradient(input).unwrap(), &expected_second, dtype);
            let third = session
                .tensor_autograd_grad(
                    &[second.gradient_node(input).unwrap()],
                    &[input],
                    Some(&[vec![1.0; 3]]),
                    false,
                    false,
                )
                .unwrap();
            close(
                third[0].as_ref().unwrap(),
                &expected_second.map(|x| x * curvature_scale),
                dtype,
            );
        }
    }
}

#[test]
fn threshold_nan_selection_keeps_input_and_its_gradient() {
    for dtype in [DType::F32, DType::F64] {
        for requires_grad in [false, true] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let input = variable(
                &mut session,
                &[-1.0, 0.5, f64::NAN],
                &[3],
                dtype,
                requires_grad,
            );
            let output = Threshold::new(f64::NAN, 42.0)
                .forward(&mut session, input)
                .unwrap();
            close(
                &session.tensor_values_lossy_f64(output).unwrap(),
                &[-1.0, 0.5, f64::NAN],
                dtype,
            );
            if requires_grad {
                let gradients = session
                    .tensor_autograd_grad(
                        &[output],
                        &[input],
                        Some(&[vec![2.0, -3.0, 4.0]]),
                        false,
                        false,
                    )
                    .unwrap();
                close(gradients[0].as_ref().unwrap(), &[2.0, -3.0, 4.0], dtype);
            }
        }
    }
}

#[test]
fn activation_modules_support_scalar_and_empty_training_shapes() {
    for dtype in [DType::F32, DType::F64] {
        for activation in ACTIVATIONS {
            for (values, shape) in [(vec![-2.0], vec![]), (vec![], vec![2, 0, 3])] {
                let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
                let input = variable(&mut session, &values, &shape, dtype, true);
                let output = activation.forward(&mut session, input).unwrap();
                assert_eq!(session.tensor_dtype(output).unwrap(), dtype);
                assert_eq!(session.tensor_shape(output).unwrap(), shape);
                let expected_values: Vec<f64> =
                    values.iter().map(|&x| activation.value(x)).collect();
                close(
                    &session.tensor_values_lossy_f64(output).unwrap(),
                    &expected_values,
                    dtype,
                );
                let gradients = session
                    .tensor_autograd_grad(
                        &[output],
                        &[input],
                        Some(&[vec![1.0; values.len()]]),
                        false,
                        false,
                    )
                    .unwrap();
                let expected_gradients: Vec<f64> =
                    values.iter().map(|&x| activation.derivative(x)).collect();
                close(gradients[0].as_ref().unwrap(), &expected_gradients, dtype);
            }
        }
    }
}

#[test]
fn activation_backward_rejects_input_mutated_after_forward() {
    for dtype in [DType::F32, DType::F64] {
        for activation in ACTIVATIONS {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let input = variable(&mut session, &[-2.0, 2.0], &[2], dtype, true);
            let output = activation.forward(&mut session, input).unwrap();
            session
                .tensor_update_param_values(input, vec![2.0, -2.0])
                .unwrap();
            assert!(
                matches!(
                    session.tensor_autograd_grad(&[output], &[input], Some(&[vec![1.0, 1.0]]), false, false),
                    Err(AutogradError::BorrowedInputVersionMismatch { node, .. }) if node == input
                ),
                "{activation:?} ({dtype:?}) must validate the saved input"
            );
        }
    }
}

#[test]
fn celu_accepts_negative_nonzero_alpha_and_differentiates_it() {
    let values = [-1.0_f64, 0.0, 1.0];
    let alpha = -2.0_f64;
    for dtype in [DType::F32, DType::F64] {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let input = variable(&mut session, &values, &[3], dtype, true);
        let output = CELU::new(alpha).forward(&mut session, input).unwrap();
        let expected_values = values.map(|x| {
            if x > 0.0 {
                x
            } else {
                alpha * (x / alpha).exp_m1()
            }
        });
        close(
            &session.tensor_values_lossy_f64(output).unwrap(),
            &expected_values,
            dtype,
        );
        let first = session
            .tensor_autograd_grad_report(&[output], &[input], Some(&[vec![1.0; 3]]), true, true)
            .unwrap();
        close(
            first.gradient(input).unwrap(),
            &[(values[0] / alpha).exp(), 1.0, 1.0],
            dtype,
        );
        let second = session
            .tensor_autograd_grad(
                &[first.gradient_node(input).unwrap()],
                &[input],
                Some(&[vec![1.0; 3]]),
                false,
                false,
            )
            .unwrap();
        close(
            second[0].as_ref().unwrap(),
            &[(values[0] / alpha).exp() / alpha, 1.0 / alpha, 0.0],
            dtype,
        );
    }
}

#[test]
fn celu_rejects_invalid_alpha_before_recording_operations() {
    for dtype in [DType::F32, DType::F64] {
        for requires_grad in [false, true] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let input = variable(&mut session, &[-1.0, 1.0], &[2], dtype, requires_grad);
            let nodes = session.autograd_graph_node_count();
            for alpha in [0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                assert!(CELU::new(alpha).forward(&mut session, input).is_err());
                assert_eq!(session.autograd_graph_node_count(), nodes);
                assert!(session.tensor_celu(input, alpha).is_err());
                assert_eq!(session.autograd_graph_node_count(), nodes);
            }
        }
    }
}
