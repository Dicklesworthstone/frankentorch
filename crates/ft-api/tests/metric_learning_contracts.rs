//! Regression contracts for metric-learning training, independent batches and
//! scalar reductions. The distance/epsilon/clamp ordering follows PyTorch's
//! aten/src/ATen/native/Distance.cpp and Loss.cpp; the gradients below are
//! analytic derivatives of the displayed small examples.
use ft_api::FrankenTorchSession;
use ft_autograd::TensorNodeId;
use ft_core::{DType, DenseTensor, Device, ExecutionMode};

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
