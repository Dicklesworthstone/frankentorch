//! Independent activation derivatives, including small tails and large inputs
//! that expose unstable exponential identities in differentiable backward.

use ft_autograd::{AutogradError, BackwardOptions, TensorNodeId, TensorTape};
use ft_core::{DType, DenseTensor, Device, ExecutionMode};

#[derive(Clone, Copy, Debug)]
enum Activation {
    Silu,
    Mish,
}

impl Activation {
    fn forward(
        self,
        tape: &mut TensorTape,
        input: TensorNodeId,
        mode: ExecutionMode,
    ) -> TensorNodeId {
        match self {
            Self::Silu => tape.silu(input, mode).unwrap().0,
            Self::Mish => tape.mish(input, mode).unwrap().0,
        }
    }

    // Analytic derivatives of x*s(x) or x*t(x). This oracle does not
    // execute a tape or differentiate the implementation under test.
    fn derivatives(self, x: f64) -> [f64; 4] {
        let sigmoid = 1.0 / (1.0 + (-x).exp());
        let sigmoid_first = sigmoid * (1.0 - sigmoid);
        let sigmoid_second = sigmoid_first * (1.0 - 2.0 * sigmoid);
        let sigmoid_third = sigmoid_first * (1.0 - 6.0 * sigmoid_first);
        let (value, first, second, third) = match self {
            Self::Silu => (sigmoid, sigmoid_first, sigmoid_second, sigmoid_third),
            Self::Mish => {
                let tanh = x.exp().ln_1p().tanh();
                let complement = 1.0 - tanh * tanh;
                (
                    tanh,
                    complement * sigmoid,
                    complement * (sigmoid_first - 2.0 * tanh * sigmoid * sigmoid),
                    complement
                        * (sigmoid_second - 6.0 * tanh * sigmoid * sigmoid_first
                            + (6.0 * tanh * tanh - 2.0) * sigmoid * sigmoid * sigmoid),
                )
            }
        };
        [
            x * value,
            value + x * first,
            2.0 * first + x * second,
            3.0 * second + x * third,
        ]
    }
}

fn options(mode: ExecutionMode, create_graph: bool) -> BackwardOptions {
    BackwardOptions {
        create_graph,
        ..match mode {
            ExecutionMode::Strict => BackwardOptions::strict_default(),
            ExecutionMode::Hardened => BackwardOptions::hardened_default(),
        }
    }
}

fn close(actual: f64, expected: f64, context: &str) {
    // A unit-sized absolute tolerance would conceal the wrong sign and
    // lost curvature in the -40/-400 tails. Compare those relatively.
    let tolerance = 2e-10 * expected.abs().max(f64::MIN_POSITIVE);
    assert!(
        actual.is_finite() && (actual - expected).abs() <= tolerance,
        "{context}: {actual:e} != {expected:e}, tolerance {tolerance:e}"
    );
}

#[test]
fn activation_curvature_preserves_finite_tails_through_third_order() {
    for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
        for dtype in [DType::F64, DType::F32, DType::F16, DType::BF16] {
            for activation in [Activation::Silu, Activation::Mish] {
                // PyTorch's higher-order Mish uses exp().log1p(), so do
                // not assert finite curvature in its overflow domain.
                let samples: &[f64] = match activation {
                    Activation::Silu => &[
                        -1000.0, -400.0, -40.0, -8.0, -2.0, -0.0, 0.75, 2.0, 20.0, 40.0, 400.0,
                        1000.0,
                    ],
                    Activation::Mish => &[
                        -1000.0, -400.0, -40.0, -8.0, -2.0, -0.0, 0.75, 2.0, 20.0, 40.0,
                    ],
                };
                for disable_grad_before_backward in [false, true] {
                    let mut tape = TensorTape::new();
                    let tensor = DenseTensor::from_contiguous_values(
                        samples.to_vec(),
                        vec![samples.len()],
                        Device::Cpu,
                    )
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap();
                    let stored = tensor.contiguous_values_as_f64().unwrap();
                    let input = tape.leaf_tensor(tensor, true);
                    let output = activation.forward(&mut tape, input, mode);
                    let mut objective = tape.sum(output, mode).unwrap().0;
                    if disable_grad_before_backward {
                        tape.set_grad_enabled(false);
                    }
                    for order in 1..=3 {
                        let report = tape
                            .backward_with_options(objective, options(mode, order < 3))
                            .unwrap();
                        let gradient = report.gradient(input).unwrap();
                        assert_eq!(gradient.len(), stored.len());
                        for (index, (&actual, &x)) in gradient.iter().zip(&stored).enumerate() {
                            let expected = activation.derivatives(x)[order];
                            close(
                                actual,
                                expected,
                                &format!(
                                    "{activation:?} {dtype:?} {mode:?} order {order} index {index} x={x}"
                                ),
                            );
                        }
                        if order < 3 {
                            objective = report.gradient_node(input).unwrap();
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn mish_create_graph_preserves_large_finite_first_derivatives() {
    let samples = [355.0, 400.0, 700.0, 710.0, 1000.0];
    for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
        for dtype in [DType::F64, DType::F32, DType::F16, DType::BF16] {
            let mut tape = TensorTape::new();
            let tensor = DenseTensor::from_contiguous_values(
                samples.to_vec(),
                vec![samples.len()],
                Device::Cpu,
            )
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
            let input = tape.leaf_tensor(tensor, true);
            let output = tape.mish(input, mode).unwrap().0;
            let report = tape
                .backward_with_options(output, options(mode, true))
                .unwrap();
            // The old squared-exponential identity returned NaN starting
            // near 355, though both PyTorch and ordinary backward return 1.
            for &gradient in report.gradient(input).unwrap() {
                assert_eq!(gradient, 1.0, "{dtype:?} {mode:?}");
            }
        }
    }
}

#[test]
fn activation_curvature_tracks_nonlinear_upstream_gradients() {
    let coefficients = [-2.0, 0.25, 3.0, -0.75, 1.5, -1.0, 0.5, 2.0];
    for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
        for activation in [Activation::Silu, Activation::Mish] {
            let last = match activation {
                Activation::Silu => 400.0,
                Activation::Mish => 40.0,
            };
            let samples = [-40.0, -8.0, -2.0, -0.25, 0.5, 2.0, 20.0, last];
            let mut tape = TensorTape::new();
            let input = tape
                .leaf(samples.to_vec(), vec![samples.len()], true)
                .unwrap();
            let output = activation.forward(&mut tape, input, mode);
            let squared = tape.mul(output, output, mode).unwrap().0;
            let cubed = tape.mul(squared, output, mode).unwrap().0;
            let weights = tape
                .leaf(coefficients.to_vec(), vec![samples.len()], false)
                .unwrap();
            let weighted = tape.mul(cubed, weights, mode).unwrap().0;
            let mut objective = tape.sum(weighted, mode).unwrap().0;
            for order in 1..=3 {
                let report = tape
                    .backward_with_options(objective, options(mode, order < 3))
                    .unwrap();
                let gradient = report.gradient(input).unwrap();
                assert_eq!(gradient.len(), samples.len());
                for (index, &actual) in gradient.iter().enumerate() {
                    let [value, first, second, third] = activation.derivatives(samples[index]);
                    let expected = match order {
                        1 => 3.0 * coefficients[index] * value * value * first,
                        2 => {
                            3.0 * coefficients[index]
                                * (2.0 * value * first * first + value * value * second)
                        }
                        _ => {
                            3.0 * coefficients[index]
                                * (2.0 * first * first * first
                                    + 6.0 * value * first * second
                                    + value * value * third)
                        }
                    };
                    close(
                        actual,
                        expected,
                        &format!("cubic {activation:?} {mode:?} order {order} index {index}"),
                    );
                }
                if order < 3 {
                    objective = report.gradient_node(input).unwrap();
                }
            }
        }
    }
}

#[test]
fn activation_curvature_keeps_original_input_version_guards() {
    for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
        for dtype in [DType::F64, DType::F32] {
            for activation in [Activation::Silu, Activation::Mish] {
                let mut tape = TensorTape::new();
                let tensor = DenseTensor::from_contiguous_values(
                    vec![-40.0, 0.75, 4.0],
                    vec![3],
                    Device::Cpu,
                )
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
                let input = tape.leaf_tensor(tensor, true);
                let output = activation.forward(&mut tape, input, mode);
                let first = tape
                    .backward_with_options(output, options(mode, true))
                    .unwrap();
                let derivative = first.gradient_node(input).unwrap();
                let accumulated = tape.tensor_accumulated_gradient_values(input).unwrap();
                if dtype == DType::F32 {
                    tape.update_tensor_values_f32(input, vec![1.0, 2.0, 3.0])
                        .unwrap();
                } else {
                    tape.update_tensor_values(input, vec![1.0, 2.0, 3.0])
                        .unwrap();
                }
                let error = tape
                    .backward_with_options(derivative, options(mode, false))
                    .unwrap_err();
                assert!(
                    matches!(error, AutogradError::BorrowedInputVersionMismatch { node, .. } if node == input),
                    "{activation:?} {dtype:?} {mode:?}: {error:?}"
                );
                assert_eq!(
                    tape.tensor_accumulated_gradient_values(input).unwrap(),
                    accumulated,
                    "version rejection must not alter accumulated gradients"
                );
            }
        }
    }
}
