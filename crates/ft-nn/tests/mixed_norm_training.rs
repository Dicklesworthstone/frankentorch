//! Mixed-precision normalization with trainable affine parameters.
use ft_api::FrankenTorchSession;
use ft_autograd::{AutogradError, BackwardOptions, TensorNodeId};
use ft_core::{DType, DenseTensor, Device, ExecutionMode, TensorMeta};
use ft_nn::{GroupNorm, InstanceNorm1d, LayerNorm, Module, RMSNorm};
use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};

fn activation(s: &mut FrankenTorchSession, dtype: DType) -> TensorNodeId {
    // Deviations exceed the F16 squaring range. All inputs themselves are
    // exactly representable in both half formats.
    let values = (0..16)
        .map(|i| ((i * 7 % 17) as f64 - 8.0) * 128.0)
        .collect();
    let storage = DenseTensor::from_contiguous_values(values, vec![2, 4, 2], Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
    s.tensor_variable_from_storage(storage, true)
}

fn norm(s: &mut FrankenTorchSession, layer: bool, dtype: DType) -> Box<dyn Module> {
    if layer {
        Box::new(LayerNorm::new_with_dtype(s, vec![4, 2], 0.25, dtype).unwrap())
    } else {
        Box::new(GroupNorm::new_with_dtype(s, 2, 4, 0.25, true, dtype).unwrap())
    }
}

fn close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert!(
            (actual - expected).abs() < tolerance * (1.0 + expected.abs()),
            "{actual} != {expected}"
        );
    }
}

#[test]
fn weighted_mixed_norm_training_matches_row_derivatives() {
    for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
        for dtype in [DType::BF16, DType::F16] {
            for layer in [true, false] {
                let mut s = FrankenTorchSession::new(mode);
                let x = activation(&mut s, dtype);
                let module = norm(&mut s, layer, DType::F32);
                let params = module.parameters();
                let width = if layer { 8 } else { 4 };
                let affine_index = |i: usize| if layer { i % 8 } else { i / 2 % 4 };
                let weight: Vec<f64> = (0..width).map(|i| i as f64 * 0.25 - 0.5).collect();
                let bias: Vec<f64> = (0..width).map(|i| 0.25 - i as f64 * 0.125).collect();
                s.tensor_update_param_values(params[0], weight.clone())
                    .unwrap();
                s.tensor_update_param_values(params[1], bias.clone())
                    .unwrap();
                let inputs = s.tensor_values_lossy_f64(x).unwrap();
                let seed: Vec<f64> = (0..16).map(|i| (3 * i % 7) as f64 - 2.0).collect();
                let mut expected = vec![0.0; 16];
                let mut dx = vec![0.0; 16];
                let mut dw = vec![0.0; width];
                let mut db = vec![0.0; width];
                for (row, chunk) in inputs.chunks_exact(width).enumerate() {
                    let mean = chunk.iter().sum::<f64>() / width as f64;
                    let variance =
                        chunk.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / width as f64;
                    let inv = (variance + 0.25).sqrt().recip();
                    let indices = row * width..(row + 1) * width;
                    let z = |i: usize| (inputs[i] - mean) * inv;
                    let g = |i: usize| seed[i] * weight[affine_index(i)];
                    let mean_g = indices.clone().map(g).sum::<f64>() / width as f64;
                    let mean_gz = indices.clone().map(|i| g(i) * z(i)).sum::<f64>() / width as f64;
                    for i in indices {
                        let j = affine_index(i);
                        expected[i] = z(i) * weight[j] + bias[j];
                        dx[i] = inv * (g(i) - mean_g - z(i) * mean_gz);
                        dw[j] += z(i) * seed[i];
                        db[j] += seed[i];
                    }
                }
                let out = module.forward(&mut s, x).unwrap();
                assert_eq!(s.tensor_dtype(out).unwrap(), dtype);
                close(&s.tensor_values_lossy_f64(out).unwrap(), &expected, 0.004);
                let promoted = s.tensor_to_dtype(out, DType::F32).unwrap();
                let seed = s
                    .tensor_variable_f32(
                        seed.into_iter().map(|v| v as f32).collect(),
                        vec![2, 4, 2],
                        false,
                    )
                    .unwrap();
                let product = s.tensor_mul(promoted, seed).unwrap();
                let loss = s.tensor_sum(product).unwrap();
                let report = s.tensor_backward(loss).unwrap();
                close(report.gradient(x).unwrap(), &dx, 1e-7);
                close(report.gradient(params[0]).unwrap(), &dw, 2e-5);
                close(report.gradient(params[1]).unwrap(), &db, 1e-6);
            }
        }
    }
}

#[test]
fn mixed_rms_norm_matches_weighted_row_derivatives() {
    let eps = 0.125;
    let weights: Vec<f64> = (0..8).map(|i| (i as f64 - 3.0) * 0.25).collect();
    let seed: Vec<f64> = (0..16).map(|i| (3 * i % 7) as f64 - 2.0).collect();
    for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
        for dtype in [DType::F16, DType::BF16] {
            let mut s = FrankenTorchSession::new(mode);
            let x = activation(&mut s, dtype);
            let module = RMSNorm::new_with_dtype(&mut s, vec![4, 2], eps, DType::F32).unwrap();
            s.tensor_update_param_values(module.weight(), weights.clone())
                .unwrap();
            let mut expected = Vec::new();
            let mut dx = Vec::new();
            let mut dw = [0.0; 8];
            let values = s.tensor_values_lossy_f64(x).unwrap();
            for (row, g) in values.chunks_exact(8).zip(seed.chunks_exact(8)) {
                let inv = (row.iter().map(|v| v * v).sum::<f64>() / 8.0 + eps)
                    .sqrt()
                    .recip();
                let dot = (0..8).map(|j| row[j] * weights[j] * g[j]).sum::<f64>();
                for j in 0..8 {
                    expected.push(row[j] * inv * weights[j]);
                    dx.push(inv * weights[j] * g[j] - row[j] * inv.powi(3) * dot / 8.0);
                    dw[j] += row[j] * inv * g[j];
                }
            }
            let y = module.forward(&mut s, x).unwrap();
            assert_eq!(s.tensor_dtype(y).unwrap(), dtype);
            close(&s.tensor_values_lossy_f64(y).unwrap(), &expected, 0.004);
            let y = s.tensor_to_dtype(y, DType::F32).unwrap();
            let gradient = s
                .tensor_variable_f32(
                    seed.iter().map(|v| *v as f32).collect(),
                    vec![2, 4, 2],
                    false,
                )
                .unwrap();
            let product = s.tensor_mul(y, gradient).unwrap();
            let loss = s.tensor_sum(product).unwrap();
            let report = s.tensor_backward(loss).unwrap();
            close(report.gradient(x).unwrap(), &dx, 1e-7);
            close(report.gradient(module.weight()).unwrap(), &dw, 2e-5);
        }
    }
}

#[test]
fn mixed_rms_norm_promotes_affine_weights_before_rounding_output() {
    // For BF16, rounding this F64 weight to F32 before multiplication
    // produces the midpoint 1.00390625, which rounds down to 1.0.
    // Retaining the F64 weight pushes the result above the midpoint.
    let weights = vec![1.1831149324, -0.75];
    for dtype in [DType::F16, DType::BF16] {
        let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
        let input = DenseTensor::from_contiguous_values(vec![3.0, 4.0], vec![2], Device::Cpu)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let x = s.tensor_variable_from_storage(input, true);
        let no_weight = s.tensor_rms_norm(x, vec![2], None, 0.0).unwrap();
        assert_eq!(s.tensor_dtype(no_weight).unwrap(), dtype);
        close(
            &s.tensor_values_lossy_f64(no_weight).unwrap(),
            &[3.0 / 12.5_f64.sqrt(), 4.0 / 12.5_f64.sqrt()],
            0.004,
        );
        for weight_dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
            let weight = DenseTensor::from_contiguous_values(weights.clone(), vec![2], Device::Cpu)
                .unwrap()
                .to_dtype(weight_dtype)
                .unwrap();
            let w = s.tensor_variable_from_storage(weight, true);
            let out = s.tensor_rms_norm(x, vec![2], Some(w), 0.0).unwrap();
            let y = s.tensor_values_lossy_f64(out).unwrap();
            assert_eq!(s.tensor_dtype(out).unwrap(), dtype);
            let wv = s.tensor_values_lossy_f64(w).unwrap();
            close(
                &y,
                &[3.0 * wv[0] / 12.5_f64.sqrt(), 4.0 * wv[1] / 12.5_f64.sqrt()],
                0.004,
            );
            if dtype == DType::BF16 && weight_dtype == DType::F64 {
                assert_eq!(y[0], 1.0078125);
            }
            if matches!(weight_dtype, DType::F32 | DType::F64) {
                let model = RMSNorm::new_with_dtype(&mut s, vec![2], 0.0, weight_dtype).unwrap();
                s.tensor_update_param_values(model.weight(), weights.clone())
                    .unwrap();
                let out = model.forward(&mut s, x).unwrap();
                assert_eq!(s.tensor_values_lossy_f64(out).unwrap(), y);
            }
            let promoted = s.tensor_to_dtype(out, DType::F32).unwrap();
            let loss = s.tensor_sum(promoted).unwrap();
            let replacement =
                DenseTensor::from_contiguous_values(vec![0.0; 2], vec![2], Device::Cpu)
                    .unwrap()
                    .to_dtype(weight_dtype)
                    .unwrap();
            s.tensor_load_state(&[(w, replacement)]).unwrap();
            assert!(matches!(
                s.tensor_backward(loss),
                Err(AutogradError::BorrowedInputVersionMismatch { node, .. }) if node == w
            ));
        }
    }
}

#[test]
fn mixed_norm_validates_parameters_before_cast_and_protects_saved_input() {
    for layer in [true, false] {
        let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = activation(&mut s, DType::F16);
        let invalid = norm(&mut s, layer, DType::F64);
        let nodes = s.autograd_graph_node_count();
        assert!(invalid.forward(&mut s, x).is_err());
        assert_eq!(s.autograd_graph_node_count(), nodes);

        let model = norm(&mut s, layer, DType::F32);
        let out = model.forward(&mut s, x).unwrap();
        let promoted = s.tensor_to_dtype(out, DType::F32).unwrap();
        let loss = s.tensor_sum(promoted).unwrap();
        let replacement =
            DenseTensor::from_contiguous_values(vec![0.0; 16], vec![2, 4, 2], Device::Cpu)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap();
        s.tensor_load_state(&[(x, replacement)]).unwrap();
        assert!(matches!(s.tensor_backward(loss),
            Err(AutogradError::BorrowedInputVersionMismatch { node, .. }) if node == x));
    }
}

#[test]
fn unbatched_nonaffine_instance_norm_preserves_half_activations() {
    for dtype in [DType::F16, DType::BF16] {
        let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
        let model = InstanceNorm1d::new(&mut s, 2, 0.0, false).unwrap();
        let storage = DenseTensor::from_contiguous_values(
            vec![512.0, -512.0, -1024.0, 0.0],
            vec![2, 2],
            Device::Cpu,
        )
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
        let x = s.tensor_variable_from_storage(storage, false);
        let out = s.with_no_grad(|s| model.forward(s, x)).unwrap();
        assert_eq!(s.tensor_shape(out).unwrap(), vec![2, 2]);
        assert_eq!(s.tensor_dtype(out).unwrap(), dtype);
        assert!(!s.tensor_requires_grad(out).unwrap());
        assert_eq!(
            s.tensor_values_lossy_f64(out).unwrap(),
            [1.0, -1.0, -1.0, 1.0]
        );
    }
}

const RMS_INPUT: [f64; 8] = [0.5, -1.25, 2.0, 0.75, -0.25, 1.5, -2.5, 1.0];
const RMS_SEED: [f64; 8] = [0.25, -1.0, 0.5, 0.75, 2.0, -0.5, 1.25, -0.75];

fn rms_strided_input(
    s: &mut FrankenTorchSession,
    dtype: DType,
    requires_grad: bool,
) -> TensorNodeId {
    let mut physical = vec![256.0; 17];
    for (index, value) in RMS_INPUT.into_iter().enumerate() {
        physical[1 + 2 * index] = value;
    }
    let storage = DenseTensor::from_contiguous_values(physical, vec![17], Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
    let meta = TensorMeta::from_shape_and_strides(
        vec![2, 2, 2],
        vec![8, 4, 2],
        1,
        dtype,
        Device::Cpu,
    )
    .unwrap();
    let input = DenseTensor::from_typed_storage(meta, storage.typed_storage().clone()).unwrap();
    assert!(!input.meta().is_contiguous());
    s.tensor_variable_from_storage(input, requires_grad)
}

fn rms_weighted_loss(
    s: &mut FrankenTorchSession,
    output: TensorNodeId,
    dtype: DType,
) -> TensorNodeId {
    let output = s.tensor_to_dtype(output, dtype).unwrap();
    let seed = DenseTensor::from_contiguous_values(RMS_SEED.to_vec(), vec![2, 2, 2], Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
    let seed = s.tensor_variable_from_storage(seed, false);
    let weighted = s.tensor_mul(output, seed).unwrap();
    s.tensor_sum(weighted).unwrap()
}

fn replace_norm_operand(s: &mut FrankenTorchSession, node: TensorNodeId) {
    let snapshot = s.tensor_snapshot(node).unwrap();
    let replacement = DenseTensor::from_contiguous_values(
        vec![2.0; s.tensor_values_len(node).unwrap()],
        snapshot.meta().shape().to_vec(),
        snapshot.meta().device(),
    )
    .unwrap()
    .to_dtype(snapshot.meta().dtype())
    .unwrap();
    s.tensor_load_state(&[(node, replacement)]).unwrap();
}

#[test]
fn rms_norm_guards_original_strided_and_promoted_operands_before_backward_side_effects() {
    for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
        for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
            let parameter_dtype = if dtype == DType::F64 { dtype } else { DType::F32 };
            for input_grad in [false, true] {
                for change_weight in [false, true] {
                    // The weight's value is needed only for the input adjoint.
                    if change_weight && !input_grad {
                        continue;
                    }
                    let mut s = FrankenTorchSession::new(mode);
                    let input = rms_strided_input(&mut s, dtype, input_grad);
                    let model =
                        RMSNorm::new_with_dtype(&mut s, vec![2, 2], 0.125, parameter_dtype)
                            .unwrap();
                    let output = model.forward(&mut s, input).unwrap();
                    let loss = rms_weighted_loss(&mut s, output, parameter_dtype);
                    let calls = Arc::new(AtomicUsize::new(0));
                    let observed = Arc::clone(&calls);
                    s.tensor_register_hook(loss, move |_| {
                        observed.fetch_add(1, Ordering::SeqCst);
                        Ok(None)
                    })
                    .unwrap();
                    let changed = if change_weight { model.weight() } else { input };
                    replace_norm_operand(&mut s, changed);
                    let nodes = s.autograd_graph_node_count();
                    for create_graph in [false, true] {
                        let error = s
                            .tensor_backward_with_options(
                                loss,
                                BackwardOptions::for_mode(mode).with_create_graph(create_graph),
                            )
                            .unwrap_err();
                        assert!(
                            matches!(error,
                                AutogradError::BorrowedInputVersionMismatch { node, .. }
                                    if node == changed),
                            "dtype={dtype:?}, input_grad={input_grad}, weight={change_weight}: {error:?}",
                        );
                        assert_eq!(s.autograd_graph_node_count(), nodes);
                        assert_eq!(calls.load(Ordering::SeqCst), 0);
                        for node in [input, model.weight()] {
                            assert!(s.tensor_accumulated_gradient(node).unwrap().is_none());
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn rms_norm_weight_only_training_does_not_guard_unused_weight_values() {
    let eps = 0.125;
    let mut expected = [0.0; 4];
    for (row, seed) in RMS_INPUT.chunks_exact(4).zip(RMS_SEED.chunks_exact(4)) {
        let inv = (row.iter().map(|x| x * x).sum::<f64>() / 4.0 + eps)
            .sqrt()
            .recip();
        for index in 0..4 {
            expected[index] += row[index] * inv * seed[index];
        }
    }
    for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
        for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
            let parameter_dtype = if dtype == DType::F64 { dtype } else { DType::F32 };
            let mut s = FrankenTorchSession::new(mode);
            let input = rms_strided_input(&mut s, dtype, false);
            let model =
                RMSNorm::new_with_dtype(&mut s, vec![2, 2], eps, parameter_dtype).unwrap();
            let output = model.forward(&mut s, input).unwrap();
            let loss = rms_weighted_loss(&mut s, output, parameter_dtype);
            replace_norm_operand(&mut s, model.weight());
            let report = s.tensor_backward(loss).unwrap();
            assert!(report.gradient(input).is_none());
            close(report.gradient(model.weight()).unwrap(), &expected, 2e-6);

            let untracked = s.with_no_grad(|s| model.forward(s, input)).unwrap();
            assert!(!s.tensor_requires_grad(untracked).unwrap());
            assert_eq!(s.tensor_dtype(untracked).unwrap(), dtype);
        }
    }
}

#[test]
fn rms_norm_saved_input_guard_preserves_curvature_and_survives_create_graph() {
    let eps = 0.125;
    let weights = [0.75, -1.0, 0.5, 1.25];
    let direction = [0.5, -0.25, 1.0, -0.75, 1.25, 0.5, -0.5, 0.25];
    let mut expected_gradient = Vec::new();
    let mut expected_hessian_vector = Vec::new();
    // Independent derivative of sum_j a_j*x_j / sqrt(mean(x^2)+eps).
    // The nonuniform seed and direction exercise all cross-coordinate terms.
    for row in 0..2 {
        let x = &RMS_INPUT[row * 4..row * 4 + 4];
        let seed = &RMS_SEED[row * 4..row * 4 + 4];
        let v = &direction[row * 4..row * 4 + 4];
        let inv = (x.iter().map(|x| x * x).sum::<f64>() / 4.0 + eps)
            .sqrt()
            .recip();
        let a: Vec<f64> = seed.iter().zip(weights).map(|(g, w)| g * w).collect();
        let ax = a.iter().zip(x).map(|(a, x)| a * x).sum::<f64>();
        let xv = x.iter().zip(v).map(|(x, v)| x * v).sum::<f64>();
        let av = a.iter().zip(v).map(|(a, v)| a * v).sum::<f64>();
        for index in 0..4 {
            expected_gradient.push(a[index] * inv - x[index] * ax * inv.powi(3) / 4.0);
            expected_hessian_vector.push(
                -(a[index] * xv + v[index] * ax + x[index] * av) * inv.powi(3) / 4.0
                    + 3.0 * x[index] * ax * xv * inv.powi(5) / 16.0,
            );
        }
    }
    for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
        for dtype in [DType::F32, DType::F64] {
            let mut s = FrankenTorchSession::new(mode);
            let input = rms_strided_input(&mut s, dtype, true);
            let model = RMSNorm::new_with_dtype(&mut s, vec![2, 2], eps, dtype).unwrap();
            s.tensor_update_param_values(model.weight(), weights.to_vec()).unwrap();
            let output = model.forward(&mut s, input).unwrap();
            let loss = rms_weighted_loss(&mut s, output, dtype);
            let first = s
                .tensor_autograd_grad_report(&[loss], &[input], None, true, true)
                .unwrap();
            close(first.gradient(input).unwrap(), &expected_gradient, 2e-6);
            let gradient = first.gradient_node(input).unwrap();
            let second = s
                .tensor_autograd_grad_report(
                    &[gradient],
                    &[input],
                    Some(&[direction.to_vec()]),
                    true,
                    false,
                )
                .unwrap();
            close(second.gradient(input).unwrap(), &expected_hessian_vector, 3e-6);
            replace_norm_operand(&mut s, input);
            assert!(matches!(
                s.tensor_autograd_grad_report(
                    &[gradient],
                    &[input],
                    Some(&[direction.to_vec()]),
                    true,
                    false,
                ),
                Err(AutogradError::BorrowedInputVersionMismatch { node, .. }) if node == input
            ));
        }
    }
}
