use ft_api::FrankenTorchSession;
use ft_autograd::TensorNodeId;
use ft_core::{DType, DenseTensor, Device, ExecutionMode};
use ft_nn::{LSTM, Module, named_parameters, pack_padded_sequence};

fn leaf(
    session: &mut FrankenTorchSession,
    values: &[f64],
    shape: &[usize],
    dtype: DType,
) -> TensorNodeId {
    let storage = DenseTensor::from_contiguous_values(values.to_vec(), shape.to_vec(), Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
    session.tensor_variable_from_storage(storage, true)
}

fn close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (value, reference) in actual.iter().zip(expected) {
        assert!(
            (value - reference).abs() < tolerance,
            "{value} != {reference}"
        );
    }
}

#[test]
fn projected_lstm_recurrence_and_weight_gradients_match_scalar_reference() {
    for dtype in [DType::F64, DType::F32] {
        let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
        let model = LSTM::new_with_projection(&mut s, 1, 2, 1, false, 0.0, true, 1, dtype).unwrap();
        let parameters = named_parameters(&model, "");
        assert_eq!(parameters[4].0, "weight_hr_l0");
        for ((_, id), values) in parameters.iter().zip([
            vec![0.5, -0.1, 0.7, 0.4, 0.8, -0.6, -0.3, 0.9],
            vec![0.2, 0.6, -0.7, 0.5, -0.4, 0.3, 0.1, -0.2],
            vec![0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8],
            vec![0.0; 8],
            vec![0.7, -0.5],
        ]) {
            s.tensor_update_param_values(*id, values).unwrap();
        }
        let x = leaf(&mut s, &[0.75, -0.35], &[2, 1], dtype);
        let h = leaf(&mut s, &[-0.13], &[1, 1], dtype);
        let c = leaf(&mut s, &[0.22, -0.41], &[1, 2], dtype);
        for training in [false, true] {
            let y = if training {
                model.forward_lstm(&mut s, x, Some(h), Some(c)).unwrap()
            } else {
                s.with_no_grad(|s| model.forward_lstm(s, x, Some(h), Some(c)))
                    .unwrap()
            };
            assert_eq!(s.tensor_shape(y.output).unwrap(), [2, 1]);
            assert_eq!(s.tensor_shape(y.h_n).unwrap(), [1, 1]);
            assert_eq!(s.tensor_shape(y.c_n).unwrap(), [1, 2]);
            assert_eq!(s.tensor_requires_grad(y.output).unwrap(), training);
            // Independent scalar gate recurrence with h_t = W_hr (o_t * tanh(c_t)).
            close(
                &s.tensor_values_lossy_f64(y.output).unwrap(),
                &[0.3603587581, 0.1971355569],
                2e-6,
            );
            close(
                &s.tensor_values_lossy_f64(y.h_n).unwrap(),
                &[0.1971355569],
                2e-6,
            );
            close(
                &s.tensor_values_lossy_f64(y.c_n).unwrap(),
                &[0.3338674503, -0.3532544907],
                2e-6,
            );
            if training {
                let gradients = s
                    .tensor_autograd_grad(
                        &[y.output, y.h_n, y.c_n],
                        &[x, h, c, parameters[4].1],
                        Some(&[vec![0.8, -0.7], vec![0.5], vec![0.6, -0.3]]),
                        false,
                        false,
                    )
                    .unwrap();
                // Central differences of the weighted scalar recurrence, step 1e-6.
                for (grad, expected) in gradients.iter().zip([
                    &[0.1609218401, 0.3555089428][..],
                    &[-0.0035265148],
                    &[0.2943494491, -0.1059728785],
                    &[0.1781890875, -0.1267515172],
                ]) {
                    close(grad.as_ref().unwrap(), expected, 2e-6);
                }
            }
        }
    }
}

#[test]
fn projected_lstm_packed_multilayer_bidirectional_restores_each_sequence() {
    let mut s = FrankenTorchSession::new(ExecutionMode::Hardened);
    let model = LSTM::new_with_projection(&mut s, 1, 3, 2, true, 0.0, true, 2, DType::F32).unwrap();
    let params = named_parameters(&model, "");
    let state = model.state_dict(&s).unwrap();
    for layer in 0..2 {
        for suffix in ["", "_reverse"] {
            for (name, shape) in [
                ("weight_hr", vec![2, 3]),
                ("weight_hh", vec![12, 2]),
                ("weight_ih", vec![12, if layer == 0 { 1 } else { 4 }]),
            ] {
                assert_eq!(
                    state
                        .get(&format!("{name}_l{layer}{suffix}"))
                        .unwrap()
                        .meta()
                        .shape(),
                    shape
                );
            }
        }
    }
    let input = leaf(&mut s, &[0.6, 99.0, -0.2, 0.4], &[2, 2, 1], DType::F32);
    let packed = pack_padded_sequence(&mut s, input, &[1, 2], true, false).unwrap();
    let y = model.forward_packed(&mut s, &packed, None, None).unwrap();
    assert_eq!(y.output.sorted_indices, [1, 0]);
    assert_eq!(y.output.batch_sizes, [2, 1]);
    assert_eq!(s.tensor_shape(y.output.data).unwrap(), [3, 4]);
    assert_eq!(s.tensor_shape(y.h_n).unwrap(), [4, 2, 2]);
    assert_eq!(s.tensor_shape(y.c_n).unwrap(), [4, 2, 3]);
    let packed_values = s.tensor_values_lossy_f64(y.output.data).unwrap();
    let hs = s.tensor_values_lossy_f64(y.h_n).unwrap();
    let cs = s.tensor_values_lossy_f64(y.c_n).unwrap();
    for (sample, values) in [&[0.6][..], &[-0.2, 0.4]].into_iter().enumerate() {
        let x = leaf(&mut s, values, &[values.len(), 1], DType::F32);
        let seq = model.forward_lstm(&mut s, x, None, None).unwrap();
        let outputs = s.tensor_values_lossy_f64(seq.output).unwrap();
        let rows: &[usize] = if sample == 0 { &[1] } else { &[0, 2] };
        for (time, row) in rows.iter().copied().enumerate() {
            close(
                &packed_values[row * 4..row * 4 + 4],
                &outputs[time * 4..time * 4 + 4],
                2e-6,
            );
        }
        for (packed_states, single, width) in [(&hs, seq.h_n, 2), (&cs, seq.c_n, 3)] {
            let reference = s.tensor_values_lossy_f64(single).unwrap();
            for layer_dir in 0..4 {
                let offset = (layer_dir * 2 + sample) * width;
                close(
                    &packed_states[offset..offset + width],
                    &reference[layer_dir * width..(layer_dir + 1) * width],
                    2e-6,
                );
            }
        }
    }
    let loss = s.tensor_sum(y.output.data).unwrap();
    let grads = s.tensor_backward(loss).unwrap();
    assert_eq!(grads.gradient(input).unwrap()[1], 0.0);
    for (name, id) in params {
        let grad = grads.gradient(id).unwrap();
        assert!(grad.iter().all(|g| g.is_finite()), "{name}");
        if name.starts_with("weight_hr") {
            assert!(grad.iter().any(|g| g.abs() > 1e-8), "{name}");
        }
    }
}

#[test]
fn projected_lstm_rejects_invalid_projection_and_initial_state_atomically() {
    let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
    for projection in [3, 4] {
        let before = s.autograd_graph_node_count();
        assert!(
            LSTM::new_with_projection(&mut s, 1, 3, 1, false, 0.0, false, projection, DType::F32)
                .is_err()
        );
        assert_eq!(s.autograd_graph_node_count(), before);
    }
    let model =
        LSTM::new_with_projection(&mut s, 1, 3, 1, false, 0.0, false, 2, DType::F32).unwrap();
    let input = leaf(&mut s, &[0.5], &[1, 1, 1], DType::F32);
    let packed = pack_padded_sequence(&mut s, input, &[1], false, false).unwrap();
    let full = leaf(&mut s, &[0.0; 3], &[1, 1, 3], DType::F32);
    let projected = leaf(&mut s, &[0.0; 2], &[1, 1, 2], DType::F32);
    for (h, c) in [(Some(full), None), (None, Some(projected))] {
        let before = s.autograd_graph_node_count();
        assert!(model.forward_lstm(&mut s, input, h, c).is_err());
        assert!(model.forward_packed(&mut s, &packed, h, c).is_err());
        assert_eq!(s.autograd_graph_node_count(), before);
    }
}
