//! Regression contracts for metric-learning training, independent batches and
//! scalar reductions. The distance/epsilon/clamp ordering follows PyTorch's
//! aten/src/ATen/native/Distance.cpp and Loss.cpp; the gradients below are
//! analytic derivatives of the displayed small examples.
use ft_api::FrankenTorchSession;
use ft_autograd::{AutogradError, TensorNodeId};
use ft_core::{DType, DenseTensor, Device, ExecutionMode, TensorMeta};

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

fn close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= tolerance,
            "element {index}: got {actual}, expected {expected}"
        );
    }
}

#[test]
fn triplet_batched_typed_reductions_and_weighted_gradients() {
    for dtype in [DType::F32, DType::F64] {
        for reduction in ["none", "mean", "sum"] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let anchor = variable(&mut session, &[0.0; 4], &[2, 2], dtype, true);
            let positive = variable(&mut session, &[3.0, 4.0, 1.0, 0.0], &[2, 2], dtype, true);
            let negative = variable(&mut session, &[0.0, 2.0, 3.0, 0.0], &[2, 2], dtype, true);
            let loss = session
                .tensor_triplet_margin_loss_with_eps(
                    anchor, positive, negative, 1.0, 2.0, 0.0, false, reduction,
                )
                .unwrap();
            assert_eq!(session.tensor_dtype(loss).unwrap(), dtype);
            let (expected, seed, scale, shape) = match reduction {
                "none" => (vec![4.0, 0.0], vec![2.0, 5.0], 2.0, vec![2]),
                "mean" => (vec![2.0], vec![1.0], 0.5, vec![]),
                _ => (vec![4.0], vec![1.0], 1.0, vec![]),
            };
            assert_eq!(session.tensor_shape(loss).unwrap(), shape);
            close(
                &session.tensor_values_lossy_f64(loss).unwrap(),
                &expected,
                1e-6,
            );
            let gradients = session
                .tensor_autograd_grad(
                    &[loss],
                    &[anchor, positive, negative],
                    Some(&[seed]),
                    false,
                    false,
                )
                .unwrap();
            for (actual, expected) in gradients.iter().zip([
                vec![-0.6 * scale, 0.2 * scale, 0.0, 0.0],
                vec![0.6 * scale, 0.8 * scale, 0.0, 0.0],
                vec![0.0, -scale, 0.0, 0.0],
            ]) {
                close(actual.as_ref().unwrap(), &expected, 2e-6);
            }
        }
    }
}

#[test]
fn triplet_epsilon_swap_and_boundary_subgradients() {
    let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
    let a = variable(&mut session, &[0.0, 0.0], &[2], DType::F64, true);
    let p = variable(&mut session, &[0.0, 0.0], &[2], DType::F64, true);
    let n = variable(&mut session, &[0.5, 0.0], &[2], DType::F64, true);
    let loss = session
        .tensor_triplet_margin_loss(a, p, n, 1.0, 2.0, "none")
        .unwrap();
    assert!(session.tensor_shape(loss).unwrap().is_empty());
    let eps = 1e-6_f64;
    let negative_norm = ((eps - 0.5).powi(2) + eps.powi(2)).sqrt();
    close(
        &session.tensor_values_lossy_f64(loss).unwrap(),
        &[1.0 + 2.0_f64.sqrt() * eps - negative_norm],
        1e-12,
    );
    let gradients = session
        .tensor_autograd_grad(&[loss], &[a, p, n], None, false, false)
        .unwrap();
    let unit = 1.0 / 2.0_f64.sqrt();
    close(
        gradients[0].as_ref().unwrap(),
        &[
            unit - (eps - 0.5) / negative_norm,
            unit - eps / negative_norm,
        ],
        1e-10,
    );
    close(gradients[1].as_ref().unwrap(), &[-unit, -unit], 1e-10);
    close(
        gradients[2].as_ref().unwrap(),
        &[(eps - 0.5) / negative_norm, eps / negative_norm],
        1e-10,
    );

    // At the distance-swap tie, minimum sends half of the adjoint to each
    // negative distance. Here d(a,p)=2 and d(a,n)=d(p,n)=sqrt(2).
    let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
    let a = variable(&mut session, &[0.0, 0.0], &[2], DType::F64, true);
    let p = variable(&mut session, &[2.0, 0.0], &[2], DType::F64, true);
    let n = variable(&mut session, &[1.0, 1.0], &[2], DType::F64, true);
    let loss = session
        .tensor_triplet_margin_loss_with_eps(a, p, n, 1.0, 2.0, 0.0, true, "none")
        .unwrap();
    let gradients = session
        .tensor_autograd_grad(&[loss], &[a, p, n], None, false, false)
        .unwrap();
    close(
        gradients[0].as_ref().unwrap(),
        &[-1.0 + 0.5 * unit, 0.5 * unit],
        1e-10,
    );
    close(
        gradients[1].as_ref().unwrap(),
        &[1.0 - 0.5 * unit, 0.5 * unit],
        1e-10,
    );
    close(gradients[2].as_ref().unwrap(), &[0.0, -unit], 1e-10);

    // The hinge is exactly zero. PyTorch uses clamp_min, whose derivative at
    // the boundary is one, rather than ReLU's zero or maximum's half.
    let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
    let a = variable(&mut session, &[0.0], &[1], DType::F64, true);
    let p = variable(&mut session, &[1.0], &[1], DType::F64, true);
    let n = variable(&mut session, &[-2.0], &[1], DType::F64, true);
    let loss = session
        .tensor_triplet_margin_loss_with_eps(a, p, n, 1.0, 1.0, 0.0, false, "mean")
        .unwrap();
    close(&session.tensor_values_lossy_f64(loss).unwrap(), &[0.0], 0.0);
    let gradients = session
        .tensor_autograd_grad(&[loss], &[a, p, n], None, false, false)
        .unwrap();
    for (actual, expected) in gradients.iter().zip([vec![-2.0], vec![1.0], vec![1.0]]) {
        close(actual.as_ref().unwrap(), &expected, 1e-12);
    }
}

#[test]
fn pairwise_norm_orders_and_scalar_shapes() {
    for requires_grad in [false, true] {
        for (p, expected) in [
            (0.0, 2.0),
            (1.0, 7.0),
            (2.0, 5.0),
            (-1.0, 12.0 / 7.0),
            (f64::INFINITY, 4.0),
            (f64::NEG_INFINITY, 3.0),
        ] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let a = variable(&mut session, &[3.0, 4.0], &[2], DType::F64, requires_grad);
            let zero = variable(&mut session, &[0.0], &[], DType::F64, false);
            let distance = session.tensor_pairwise_distance(a, zero, p, 0.0).unwrap();
            assert!(session.tensor_shape(distance).unwrap().is_empty());
            close(
                &session.tensor_values_lossy_f64(distance).unwrap(),
                &[expected],
                1e-12,
            );
        }
    }
    let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
    let a = variable(&mut session, &[3.0], &[], DType::F32, true);
    let b = variable(&mut session, &[1.0], &[], DType::F32, true);
    let distance = session.tensor_pairwise_distance(a, b, 2.0, 0.5).unwrap();
    assert!(session.tensor_shape(distance).unwrap().is_empty());
    assert_eq!(session.tensor_dtype(distance).unwrap(), DType::F32);
    close(
        &session.tensor_values_lossy_f64(distance).unwrap(),
        &[2.5],
        1e-6,
    );
}

#[test]
fn pairwise_broadcast_and_strided_gradients() {
    let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
    let a = variable(&mut session, &[3.0, 4.0], &[1, 2], DType::F32, true);
    let b = variable(&mut session, &[0.0, 1.0], &[2, 1], DType::F64, true);
    let distance = session.tensor_pairwise_distance(a, b, 2.0, 0.0).unwrap();
    assert_eq!(session.tensor_dtype(distance).unwrap(), DType::F64);
    assert_eq!(session.tensor_shape(distance).unwrap(), vec![2]);
    let root = 13.0_f64.sqrt();
    close(
        &session.tensor_values_lossy_f64(distance).unwrap(),
        &[5.0, root],
        1e-12,
    );
    let gradients = session
        .tensor_autograd_grad(&[distance], &[a, b], Some(&[vec![1.0; 2]]), false, false)
        .unwrap();
    close(
        gradients[0].as_ref().unwrap(),
        &[0.6 + 2.0 / root, 0.8 + 3.0 / root],
        1e-6,
    );
    close(gradients[1].as_ref().unwrap(), &[-1.4, -5.0 / root], 1e-12);

    let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
    let original = variable(
        &mut session,
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        &[2, 3],
        DType::F32,
        true,
    );
    let transposed = session.tensor_transpose(original, 0, 1).unwrap();
    let zero = variable(&mut session, &[0.0, 0.0], &[2], DType::F32, false);
    let distance = session
        .tensor_pairwise_distance(transposed, zero, 2.0, 0.0)
        .unwrap();
    let roots = [17.0_f64.sqrt(), 29.0_f64.sqrt(), 45.0_f64.sqrt()];
    close(
        &session.tensor_values_lossy_f64(distance).unwrap(),
        &roots,
        1e-6,
    );
    let gradients = session
        .tensor_autograd_grad(
            &[distance],
            &[original],
            Some(&[vec![1.0; 3]]),
            false,
            false,
        )
        .unwrap();
    close(
        gradients[0].as_ref().unwrap(),
        &[
            1.0 / roots[0],
            2.0 / roots[1],
            3.0 / roots[2],
            4.0 / roots[0],
            5.0 / roots[1],
            6.0 / roots[2],
        ],
        1e-6,
    );

    let original = variable(
        &mut session,
        &[99.0, 99.0, 3.0, 4.0, 5.0, 12.0],
        &[3, 2],
        DType::F64,
        false,
    );
    let offset = session.tensor_narrow(original, 0, 1, 2).unwrap();
    let zero = variable(&mut session, &[0.0; 4], &[2, 2], DType::F64, false);
    let distance = session
        .tensor_pairwise_distance(offset, zero, 2.0, 0.0)
        .unwrap();
    close(
        &session.tensor_values_lossy_f64(distance).unwrap(),
        &[5.0, 13.0],
        1e-12,
    );
}

#[test]
fn triplet_empty_and_non_finite_contracts() {
    for requires_grad in [false, true] {
        for reduction in ["none", "mean", "sum"] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let empty = variable(&mut session, &[], &[0, 2], DType::F32, requires_grad);
            let loss = session
                .tensor_triplet_margin_loss(empty, empty, empty, 1.0, 2.0, reduction)
                .unwrap();
            assert_eq!(session.tensor_dtype(loss).unwrap(), DType::F32);
            let values = session.tensor_values_lossy_f64(loss).unwrap();
            match reduction {
                "none" => {
                    assert_eq!(session.tensor_shape(loss).unwrap(), vec![0]);
                    assert!(values.is_empty());
                }
                "mean" => assert!(values[0].is_nan()),
                _ => close(&values, &[0.0], 0.0),
            }
        }
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let empty = variable(&mut session, &[], &[2, 0], DType::F64, requires_grad);
        let loss = session
            .tensor_triplet_margin_loss(empty, empty, empty, 2.0, 2.0, "none")
            .unwrap();
        close(
            &session.tensor_values_lossy_f64(loss).unwrap(),
            &[2.0, 2.0],
            0.0,
        );
        if requires_grad {
            let gradients = session
                .tensor_autograd_grad(&[loss], &[empty], Some(&[vec![1.0; 2]]), false, false)
                .unwrap();
            assert!(gradients[0].as_ref().unwrap().is_empty());
        }

        let a = variable(
            &mut session,
            &[f64::NAN, 0.0],
            &[1, 2],
            DType::F64,
            requires_grad,
        );
        let other = variable(
            &mut session,
            &[0.0, 0.0],
            &[1, 2],
            DType::F64,
            requires_grad,
        );
        let loss = session
            .tensor_triplet_margin_loss_swap(a, other, other, 1.0, 2.0, true, "none")
            .unwrap();
        assert!(session.tensor_values_lossy_f64(loss).unwrap()[0].is_nan());
    }
}

#[test]
fn metric_learning_preflight_is_atomic() {
    let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
    let a = variable(&mut session, &[0.0, 0.0], &[1, 2], DType::F32, true);
    let p = variable(&mut session, &[0.0; 4], &[2, 2], DType::F32, true);
    let n = variable(&mut session, &[0.0; 6], &[3, 2], DType::F32, true);
    let rank_mismatch = variable(&mut session, &[0.0, 0.0], &[2], DType::F32, true);
    // Complex tensors can reach the operator, which accepts only real floats.
    // Integer storage is rejected earlier, at DenseTensor construction.
    let complex = DenseTensor::from_contiguous_values_complex64(
        vec![ft_core::Complex64::new(1.0, 0.0); 2],
        vec![1, 2],
        Device::Cpu,
    )
    .unwrap();
    let complex = session.tensor_variable_from_storage(complex, false);
    let empty = variable(&mut session, &[], &[2, 0], DType::F32, true);
    let boundary = session.autograd_graph_node_count();
    assert!(
        session
            .tensor_triplet_margin_loss(a, p, n, 1.0, 2.0, "mean")
            .is_err()
    );
    assert_eq!(session.autograd_graph_node_count(), boundary);
    assert!(
        session
            .tensor_triplet_margin_loss(a, a, rank_mismatch, 1.0, 2.0, "mean")
            .is_err()
    );
    assert_eq!(session.autograd_graph_node_count(), boundary);
    assert!(
        session
            .tensor_triplet_margin_loss(a, a, a, 0.0, 2.0, "mean")
            .is_err()
    );
    assert_eq!(session.autograd_graph_node_count(), boundary);
    assert!(
        session
            .tensor_triplet_margin_loss(a, a, a, 1.0, 2.0, "bad")
            .is_err()
    );
    assert_eq!(session.autograd_graph_node_count(), boundary);
    assert!(
        session
            .tensor_pairwise_distance(a, complex, 2.0, 1e-6)
            .is_err()
    );
    assert_eq!(session.autograd_graph_node_count(), boundary);
    assert!(session.tensor_pairwise_distance(p, n, 2.0, 1e-6).is_err());
    assert_eq!(session.autograd_graph_node_count(), boundary);
    assert!(
        session
            .tensor_pairwise_distance(empty, empty, -1.0, 1e-6)
            .is_err()
    );
    assert_eq!(session.autograd_graph_node_count(), boundary);
}

#[test]
fn metric_learning_supports_higher_order_gradients() {
    let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
    let a = variable(&mut session, &[3.0, 4.0], &[2], DType::F64, true);
    let p = variable(&mut session, &[0.0, 0.0], &[2], DType::F64, false);
    let n = variable(&mut session, &[3.0, 6.0], &[2], DType::F64, false);
    let loss = session
        .tensor_triplet_margin_loss_with_eps(a, p, n, 1.0, 2.0, 0.0, false, "mean")
        .unwrap();
    let report = session
        .tensor_autograd_grad_report(&[loss], &[a], None, false, true)
        .unwrap();
    close(report.gradient(a).unwrap(), &[0.6, 1.8], 1e-10);
    let derivative = report.gradient_node(a).unwrap();
    let hessian_row = session
        .tensor_autograd_grad(&[derivative], &[a], Some(&[vec![1.0, 0.0]]), false, false)
        .unwrap();
    close(hessian_row[0].as_ref().unwrap(), &[-0.372, -0.096], 1e-10);
}

// PyTorch clamps a CLONE of each norm under no-grad. The value is clipped,
// but its derivative remains that of the original norm, including below eps.
// Frozen offsets describe that exact local derivative graph independently of
// the implementation; differentiating the clipped forward numerically would
// assert a different contract below eps.
fn cosine_with_offsets(
    x: &[f64],
    y: &[f64],
    x_offset: f64,
    y_offset: f64,
) -> (f64, Vec<f64>, Vec<f64>) {
    let nx = x.iter().map(|v| v * v).sum::<f64>().sqrt();
    let ny = y.iter().map(|v| v * v).sum::<f64>().sqrt();
    let dx = nx + x_offset;
    let dy = ny + y_offset;
    let value = x.iter().zip(y).map(|(&a, &b)| (a / dx) * (b / dy)).sum();
    let gx = x
        .iter()
        .zip(y)
        .map(|(&a, &b)| b / dx / dy - if nx == 0.0 { 0.0 } else { value * a / dx / nx })
        .collect();
    let gy = x
        .iter()
        .zip(y)
        .map(|(&a, &b)| a / dx / dy - if ny == 0.0 { 0.0 } else { value * b / dy / ny })
        .collect();
    (value, gx, gy)
}

fn cosine_reference(x: &[f64], y: &[f64], eps: f64) -> (f64, Vec<f64>, Vec<f64>) {
    let nx = x.iter().map(|v| v * v).sum::<f64>().sqrt();
    let ny = y.iter().map(|v| v * v).sum::<f64>().sqrt();
    cosine_with_offsets(x, y, nx.max(eps) - nx, ny.max(eps) - ny)
}

fn cosine_alias(
    session: &mut FrankenTorchSession,
    x: TensorNodeId,
    y: TensorNodeId,
    eps: f64,
    alias: usize,
) -> Result<TensorNodeId, AutogradError> {
    match alias {
        0 => session.tensor_cosine_similarity(x, y, 0, eps),
        1 => session.cosine_similarity(x, y, 0, eps),
        2 => session.functional_cosine_similarity(x, y, 0, eps),
        3 => session.cosine_sim(x, y, eps),
        4 => session.cosine_sim_dim(x, y, 0, eps),
        _ => session.cosine_similarity_tensor(x, y, 0, eps),
    }
}

#[test]
fn cosine_aliases_preserve_typed_inference_training_and_scalar_outputs() {
    for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
        for dtype in [DType::F32, DType::F64] {
            for (requires_grad, no_grad) in [(false, false), (true, true), (true, false)] {
                for alias in 0..6 {
                    let mut session = FrankenTorchSession::new(mode);
                    let x = variable(&mut session, &[0.3, 0.4], &[2], dtype, requires_grad);
                    let y = variable(&mut session, &[-0.2, 0.1], &[2], dtype, requires_grad);
                    let result = if no_grad {
                        session.with_no_grad(|session| cosine_alias(session, x, y, 1.0, alias))
                    } else {
                        cosine_alias(&mut session, x, y, 1.0, alias)
                    }
                    .unwrap();
                    assert_eq!(session.tensor_dtype(result).unwrap(), dtype);
                    assert!(session.tensor_shape(result).unwrap().is_empty());
                    assert_eq!(
                        session.tensor_requires_grad(result).unwrap(),
                        requires_grad && !no_grad
                    );
                    close(
                        &session.tensor_values_lossy_f64(result).unwrap(),
                        &[-0.02],
                        1e-7,
                    );
                    if requires_grad && !no_grad {
                        let gradients = session
                            .tensor_autograd_grad(&[result], &[x, y], None, false, false)
                            .unwrap();
                        close(gradients[0].as_ref().unwrap(), &[-0.188, 0.116], 2e-6);
                        close(
                            gradients[1].as_ref().unwrap(),
                            &[0.28211145618000166, 0.40894427190999916],
                            2e-6,
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn cosine_zero_and_epsilon_boundary_gradients_match_norm_clone_contract() {
    for dtype in [DType::F32, DType::F64] {
        for (x_values, y_values, eps) in [
            ([0.0, 0.0], [3.0, 4.0], 0.1),
            ([0.0, 0.0], [0.0, 0.0], 0.1),
            ([3.0, 4.0], [-2.0, 1.0], 5.0),
            ([3.0, 4.0], [-2.0, 1.0], 0.0),
        ] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let x = variable(&mut session, &x_values, &[2], dtype, true);
            let y = variable(&mut session, &y_values, &[2], dtype, true);
            let result = session.tensor_cosine_similarity(x, y, 0, eps).unwrap();
            let (expected, gx, gy) = cosine_reference(&x_values, &y_values, eps);
            close(
                &session.tensor_values_lossy_f64(result).unwrap(),
                &[expected],
                1e-6,
            );
            let gradients = session
                .tensor_autograd_grad(&[result], &[x, y], None, false, false)
                .unwrap();
            close(gradients[0].as_ref().unwrap(), &gx, 2e-6);
            close(gradients[1].as_ref().unwrap(), &gy, 2e-6);
        }
    }
}

#[test]
fn cosine_broadcasts_before_normalizing_and_accumulates_weighted_gradients() {
    for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
        let mut session = FrankenTorchSession::new(mode);
        let x_values = [0.3_f32 as f64, 0.4_f32 as f64];
        let y_values = [0.2, -0.3];
        let seed = [2.0, -0.5];
        let x = variable(&mut session, &x_values, &[1, 2], DType::F32, true);
        let y = variable(&mut session, &y_values, &[2, 1], DType::F64, true);
        let result = session.tensor_cosine_similarity(x, y, 1, 1.0).unwrap();
        assert_eq!(session.tensor_shape(result).unwrap(), vec![2]);
        assert_eq!(session.tensor_dtype(result).unwrap(), DType::F64);
        let mut expected = Vec::new();
        let mut gx = vec![0.0; 2];
        let mut gy = vec![0.0; 2];
        for row in 0..2 {
            let (value, row_x, row_y) = cosine_reference(&x_values, &[y_values[row]; 2], 1.0);
            expected.push(value);
            for index in 0..2 {
                gx[index] += row_x[index] * seed[row];
                gy[row] += row_y[index] * seed[row];
            }
        }
        close(
            &session.tensor_values_lossy_f64(result).unwrap(),
            &expected,
            1e-7,
        );
        let gradients = session
            .tensor_autograd_grad(&[result], &[x, y], Some(&[seed.to_vec()]), false, false)
            .unwrap();
        close(gradients[0].as_ref().unwrap(), &gx, 2e-6);
        close(gradients[1].as_ref().unwrap(), &gy, 2e-6);
    }
}

#[test]
fn cosine_reads_offset_strided_inputs_and_reduces_arbitrary_axes() {
    let x_values = [0.3, -0.2, 0.4, 0.1, 3.0, 4.0];
    let y_values = [1.0, -2.0, 0.5, 1.0, -1.0, 2.0];
    for dtype in [DType::F32, DType::F64] {
        for requires_grad in [false, true] {
            for dim in 0..2 {
                let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
                let meta = TensorMeta::from_shape_and_strides(
                    vec![3, 2],
                    vec![1, 3],
                    1,
                    dtype,
                    Device::Cpu,
                )
                .unwrap();
                let storage = [99.0, 0.3, 0.4, 3.0, -0.2, 0.1, 4.0];
                let tensor = if dtype == DType::F32 {
                    DenseTensor::from_storage_f32(meta, storage.iter().map(|&x| x as f32).collect())
                } else {
                    DenseTensor::from_storage(meta, storage.to_vec())
                }
                .unwrap();
                let x = session.tensor_variable_from_storage(tensor, requires_grad);
                assert!(!session.tensor_is_contiguous(x).unwrap());
                let y = variable(&mut session, &y_values, &[3, 2], dtype, requires_grad);
                let result = session.tensor_cosine_similarity(x, y, dim, 0.7).unwrap();
                let lanes = if dim == 0 { 2 } else { 3 };
                let reduce = if dim == 0 { 3 } else { 2 };
                let seed = [2.0, -1.0, 0.5][..lanes].to_vec();
                let mut expected = Vec::new();
                let mut gx = vec![0.0; 6];
                let mut gy = vec![0.0; 6];
                for (lane, &weight) in seed.iter().enumerate() {
                    let indices: Vec<_> = (0..reduce)
                        .map(|k| if dim == 0 { k * 2 + lane } else { lane * 2 + k })
                        .collect();
                    let row_x: Vec<_> = indices.iter().map(|&i| x_values[i]).collect();
                    let row_y: Vec<_> = indices.iter().map(|&i| y_values[i]).collect();
                    let (value, row_gx, row_gy) = cosine_reference(&row_x, &row_y, 0.7);
                    expected.push(value);
                    for (k, &i) in indices.iter().enumerate() {
                        gx[i] = row_gx[k] * weight;
                        gy[i] = row_gy[k] * weight;
                    }
                }
                assert_eq!(session.tensor_shape(result).unwrap(), vec![lanes]);
                assert_eq!(session.tensor_dtype(result).unwrap(), dtype);
                close(
                    &session.tensor_values_lossy_f64(result).unwrap(),
                    &expected,
                    2e-6,
                );
                if requires_grad {
                    let gradients = session
                        .tensor_autograd_grad(&[result], &[x, y], Some(&[seed]), false, false)
                        .unwrap();
                    close(gradients[0].as_ref().unwrap(), &gx, 3e-6);
                    close(gradients[1].as_ref().unwrap(), &gy, 3e-6);
                }
            }
        }
    }
}

#[test]
fn cosine_higher_derivatives_preserve_the_unclamped_norm_graph() {
    for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
        for dtype in [DType::F32, DType::F64] {
            for eps in [0.1, 1.0] {
                let mut session = FrankenTorchSession::new(mode);
                let x = variable(&mut session, &[0.3, 0.4], &[2], dtype, true);
                let y = variable(&mut session, &[-0.2, 0.1], &[2], dtype, true);
                let xv = session.tensor_values_lossy_f64(x).unwrap();
                let yv = session.tensor_values_lossy_f64(y).unwrap();
                let nx = xv.iter().map(|v| v * v).sum::<f64>().sqrt();
                let ny = yv.iter().map(|v| v * v).sum::<f64>().sqrt();
                let x_offset = nx.max(eps) - nx;
                let y_offset = ny.max(eps) - ny;
                let loss = session.tensor_cosine_similarity(x, y, 0, eps).unwrap();
                let weight = -1.7;
                let report = session
                    .tensor_autograd_grad_report(
                        &[loss],
                        &[x, y],
                        Some(&[vec![weight]]),
                        false,
                        true,
                    )
                    .unwrap();
                let (_, gx, gy) = cosine_with_offsets(&xv, &yv, x_offset, y_offset);
                close(
                    report.gradient(x).unwrap(),
                    &gx.iter().map(|v| v * weight).collect::<Vec<_>>(),
                    3e-6,
                );
                close(
                    report.gradient(y).unwrap(),
                    &gy.iter().map(|v| v * weight).collect::<Vec<_>>(),
                    3e-6,
                );
                let x_seed = [0.7, -0.4];
                let y_seed = [-0.2, 1.1];
                let derivative_objective = |xx: &[f64], yy: &[f64]| {
                    let (_, gx, gy) = cosine_with_offsets(xx, yy, x_offset, y_offset);
                    weight
                        * (gx.iter().zip(x_seed).map(|(g, w)| g * w).sum::<f64>()
                            + gy.iter().zip(y_seed).map(|(g, w)| g * w).sum::<f64>())
                };
                let mut expected_x = Vec::new();
                let mut expected_y = Vec::new();
                let step = 1e-5;
                for i in 0..2 {
                    let mut plus = xv.clone();
                    let mut minus = xv.clone();
                    plus[i] += step;
                    minus[i] -= step;
                    expected_x.push(
                        (derivative_objective(&plus, &yv) - derivative_objective(&minus, &yv))
                            / (2.0 * step),
                    );
                    let mut plus = yv.clone();
                    let mut minus = yv.clone();
                    plus[i] += step;
                    minus[i] -= step;
                    expected_y.push(
                        (derivative_objective(&xv, &plus) - derivative_objective(&xv, &minus))
                            / (2.0 * step),
                    );
                }
                let hessian = session
                    .tensor_autograd_grad(
                        &[
                            report.gradient_node(x).unwrap(),
                            report.gradient_node(y).unwrap(),
                        ],
                        &[x, y],
                        Some(&[x_seed.to_vec(), y_seed.to_vec()]),
                        false,
                        false,
                    )
                    .unwrap();
                close(hessian[0].as_ref().unwrap(), &expected_x, 3e-5);
                close(hessian[1].as_ref().unwrap(), &expected_y, 3e-5);
            }
        }
    }
}

#[test]
fn cosine_empty_scalar_and_nonfinite_inputs_keep_public_semantics() {
    for dtype in [DType::F32, DType::F64] {
        for requires_grad in [false, true] {
            for (shape, output_shape, values) in [
                (vec![0, 2], vec![0], vec![]),
                (vec![2, 0], vec![2], vec![0.0, 0.0]),
                (vec![0], vec![], vec![0.0]),
            ] {
                let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
                let x = variable(&mut session, &[], &shape, dtype, requires_grad);
                let y = variable(&mut session, &[], &shape, dtype, requires_grad);
                let result = session
                    .tensor_cosine_similarity(x, y, shape.len() - 1, 1e-8)
                    .unwrap();
                assert_eq!(session.tensor_shape(result).unwrap(), output_shape);
                assert_eq!(session.tensor_dtype(result).unwrap(), dtype);
                close(
                    &session.tensor_values_lossy_f64(result).unwrap(),
                    &values,
                    0.0,
                );
                if requires_grad {
                    let gradients = session
                        .tensor_autograd_grad(
                            &[result],
                            &[x, y],
                            Some(&[vec![1.0; values.len()]]),
                            false,
                            false,
                        )
                        .unwrap();
                    assert!(gradients.iter().all(|g| g.as_ref().unwrap().is_empty()));
                }
            }
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let x = variable(&mut session, &[2.0], &[], dtype, requires_grad);
            let y = variable(&mut session, &[-3.0], &[], dtype, requires_grad);
            let result = session.tensor_cosine_similarity(x, y, 0, 1e-8).unwrap();
            assert!(session.tensor_shape(result).unwrap().is_empty());
            close(
                &session.tensor_values_lossy_f64(result).unwrap(),
                &[-1.0],
                1e-6,
            );

            for value in [f64::NAN, f64::INFINITY] {
                let x = variable(&mut session, &[value, 1.0], &[2], dtype, requires_grad);
                let y = variable(&mut session, &[1.0, 1.0], &[2], dtype, requires_grad);
                let result = session.tensor_cosine_similarity(x, y, 0, 1e-8).unwrap();
                assert!(session.tensor_values_lossy_f64(result).unwrap()[0].is_nan());
            }
            let x = variable(&mut session, &[1.0, 2.0], &[2], dtype, requires_grad);
            let result = session
                .tensor_cosine_similarity(x, x, 0, f64::INFINITY)
                .unwrap();
            close(
                &session.tensor_values_lossy_f64(result).unwrap(),
                &[0.0],
                0.0,
            );
        }
    }
}

#[test]
fn cosine_preflight_rejects_invalid_requests_without_graph_mutation() {
    for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
        let mut session = FrankenTorchSession::new(mode);
        let x = variable(&mut session, &[1.0, 2.0], &[2], DType::F32, true);
        let wrong_shape = variable(&mut session, &[1.0; 3], &[3], DType::F32, true);
        let remote =
            DenseTensor::from_contiguous_values(vec![1.0; 2], vec![2], Device::Metal).unwrap();
        let remote = session.tensor_variable_from_storage(remote, false);
        let complex = DenseTensor::from_contiguous_values_complex64(
            vec![ft_core::Complex64::new(1.0, 0.0); 2],
            vec![2],
            Device::Cpu,
        )
        .unwrap();
        let complex = session.tensor_variable_from_storage(complex, false);
        let boundary = session.autograd_graph_node_count();
        for (y, dim, eps) in [
            (x, 0, -1.0),
            (x, 0, f64::NAN),
            (x, 1, 1e-8),
            (x, usize::MAX, 1e-8),
            (wrong_shape, 0, 1e-8),
            (remote, 0, 1e-8),
            (complex, 0, 1e-8),
        ] {
            assert!(session.tensor_cosine_similarity(x, y, dim, eps).is_err());
            assert_eq!(session.autograd_graph_node_count(), boundary);
        }
    }
}

#[test]
fn normalization_aliases_preserve_vector_dtype_and_special_norm_orders() {
    for dtype in [DType::F32, DType::F64] {
        for requires_grad in [false, true] {
            for (p, expected) in [
                (0.0, [1.5, 2.0]),
                (1.0, [3.0 / 7.0, 4.0 / 7.0]),
                (2.0, [0.6, 0.8]),
                (f64::INFINITY, [0.75, 1.0]),
                (f64::NEG_INFINITY, [1.0, 4.0 / 3.0]),
            ] {
                for alias in [false, true] {
                    let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
                    let x = variable(&mut session, &[3.0, 4.0], &[2], dtype, requires_grad);
                    let result = if alias {
                        session.functional_normalize(x, p, 0)
                    } else {
                        session.tensor_normalize(x, p, 0, 1e-12)
                    }
                    .unwrap();
                    assert_eq!(session.tensor_shape(result).unwrap(), vec![2]);
                    assert_eq!(session.tensor_dtype(result).unwrap(), dtype);
                    close(
                        &session.tensor_values_lossy_f64(result).unwrap(),
                        &expected,
                        1e-6,
                    );
                }
            }
        }
    }
}

#[test]
fn normalization_clamp_has_its_own_threshold_derivative() {
    for dtype in [DType::F32, DType::F64] {
        for (values, eps, expected_gradient) in [
            ([0.3, 0.4], 1.0, [2.0, -1.0]),
            ([3.0, 4.0], 5.0, [0.352, -0.264]),
            ([0.0, 0.0], 1.0, [2.0, -1.0]),
        ] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let x = variable(&mut session, &values, &[2], dtype, true);
            let normalized = session.tensor_normalize(x, 2.0, 0, eps).unwrap();
            let gradients = session
                .tensor_autograd_grad(&[normalized], &[x], Some(&[vec![2.0, -1.0]]), false, false)
                .unwrap();
            close(gradients[0].as_ref().unwrap(), &expected_gradient, 2e-6);
        }
    }
}
