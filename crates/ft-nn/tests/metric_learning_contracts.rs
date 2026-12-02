//! Public metric-learning modules must preserve independent examples, training
//! gradients, dtype, and the same reduction/epsilon contracts as the session API.
use ft_api::FrankenTorchSession;
use ft_autograd::TensorNodeId;
use ft_core::{DType, DenseTensor, Device, ExecutionMode};
use ft_nn::{
    CosineSimilarity, DistanceKind, Module, PairwiseDistance, Reduction, TripletMarginLoss,
    TripletMarginWithDistanceLoss,
};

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
    for (&actual, &expected) in actual.iter().zip(expected) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "got {actual}, expected {expected}"
        );
    }
}

#[test]
fn triplet_module_reduces_examples_after_the_hinge() {
    for dtype in [DType::F32, DType::F64] {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let a = variable(&mut session, &[0.0; 4], &[2, 2], dtype, true);
        let p = variable(&mut session, &[3.0, 4.0, 1.0, 0.0], &[2, 2], dtype, true);
        let n = variable(&mut session, &[0.0, 2.0, 3.0, 0.0], &[2, 2], dtype, true);
        // Independent losses are [4, 0]. Reducing the entire batch's norm
        // before the hinge incorrectly couples the active and inactive rows.
        let loss = TripletMarginLoss::new(1.0, 2.0)
            .with_eps(0.0)
            .forward_triplet(&mut session, a, p, n)
            .unwrap();
        assert_eq!(session.tensor_dtype(loss).unwrap(), dtype);
        assert!(session.tensor_shape(loss).unwrap().is_empty());
        close(
            &session.tensor_values_lossy_f64(loss).unwrap(),
            &[2.0],
            1e-6,
        );
        let grads = session
            .tensor_autograd_grad(&[loss], &[a, p, n], None, false, false)
            .unwrap();
        close(grads[0].as_ref().unwrap(), &[-0.3, 0.1, 0.0, 0.0], 1e-6);
        close(grads[1].as_ref().unwrap(), &[0.3, 0.4, 0.0, 0.0], 1e-6);
        close(grads[2].as_ref().unwrap(), &[0.0, -0.5, 0.0, 0.0], 1e-6);
    }
}

#[test]
fn triplet_module_epsilon_swap_and_reduction_options() {
    for requires_grad in [false, true] {
        for (reduction, expected, shape) in [
            (Reduction::None, vec![2.0 - 0.5_f64.sqrt(), 0.0], vec![2]),
            (Reduction::Mean, vec![1.0 - 0.5_f64.sqrt() / 2.0], vec![]),
            (Reduction::Sum, vec![2.0 - 0.5_f64.sqrt()], vec![]),
        ] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let a = variable(
                &mut session,
                &[0.0, 0.0, 1.0, 0.0],
                &[2, 2],
                DType::F64,
                requires_grad,
            );
            let p = variable(
                &mut session,
                &[0.0, 1.0, 1.0, 0.0],
                &[2, 2],
                DType::F64,
                requires_grad,
            );
            let n = variable(
                &mut session,
                &[0.5, 1.5, 5.0, 0.0],
                &[2, 2],
                DType::F64,
                requires_grad,
            );
            let loss = TripletMarginLoss::new(1.0, 2.0)
                .with_eps(0.0)
                .with_swap(true)
                .with_reduction(reduction)
                .forward_triplet(&mut session, a, p, n)
                .unwrap();
            assert_eq!(session.tensor_shape(loss).unwrap(), shape);
            close(
                &session.tensor_values_lossy_f64(loss).unwrap(),
                &expected,
                1e-12,
            );
        }
    }
    let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
    let a = variable(&mut session, &[0.0, 0.0], &[2], DType::F64, true);
    let n = variable(&mut session, &[0.5, 0.0], &[2], DType::F64, true);
    let loss = TripletMarginLoss::new(1.0, 2.0)
        .forward_triplet(&mut session, a, a, n)
        .unwrap();
    let eps = 1e-6_f64;
    close(
        &session.tensor_values_lossy_f64(loss).unwrap(),
        &[1.0 + 2.0_f64.sqrt() * eps - ((eps - 0.5).powi(2) + eps * eps).sqrt()],
        1e-12,
    );
}

#[test]
fn custom_l1_and_l2_distances_are_batched_and_differentiable() {
    for dtype in [DType::F32, DType::F64] {
        for (distance, expected, anchor_gradient) in [
            (DistanceKind::L1, 6.0, vec![-1.0, 0.0, 0.0, 0.0]),
            (DistanceKind::L2, 4.0, vec![-0.6, 0.2, 0.0, 0.0]),
        ] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let a = variable(&mut session, &[0.0; 4], &[2, 2], dtype, true);
            let p = variable(&mut session, &[3.0, 4.0, 1.0, 0.0], &[2, 2], dtype, true);
            let n = variable(&mut session, &[0.0, 2.0, 3.0, 0.0], &[2, 2], dtype, true);
            let loss = TripletMarginWithDistanceLoss::new(1.0, distance)
                .with_reduction(Reduction::None)
                .forward_triplet(&mut session, a, p, n)
                .unwrap();
            assert_eq!(session.tensor_dtype(loss).unwrap(), dtype);
            assert_eq!(session.tensor_shape(loss).unwrap(), vec![2]);
            close(
                &session.tensor_values_lossy_f64(loss).unwrap(),
                &[expected, 0.0],
                1e-6,
            );
            let gradients = session
                .tensor_autograd_grad(&[loss], &[a], Some(&[vec![1.0; 2]]), false, false)
                .unwrap();
            close(gradients[0].as_ref().unwrap(), &anchor_gradient, 1e-6);
        }
    }
}

#[test]
fn custom_cosine_distance_preserves_batches_and_gradients() {
    for dtype in [DType::F32, DType::F64] {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let a = variable(&mut session, &[1.0, 0.0, 0.0, 1.0], &[2, 2], dtype, true);
        let p = variable(&mut session, &[0.0, 1.0, 0.0, 1.0], &[2, 2], dtype, true);
        let n = variable(&mut session, &[-1.0, 0.0, 0.0, -1.0], &[2, 2], dtype, true);
        let loss = TripletMarginWithDistanceLoss::new(2.0, DistanceKind::Cosine)
            .with_reduction(Reduction::None)
            .forward_triplet(&mut session, a, p, n)
            .unwrap();
        assert_eq!(session.tensor_dtype(loss).unwrap(), dtype);
        assert_eq!(session.tensor_shape(loss).unwrap(), vec![2]);
        close(
            &session.tensor_values_lossy_f64(loss).unwrap(),
            &[1.0, 0.0],
            1e-6,
        );
        let gradients = session
            .tensor_autograd_grad(&[loss], &[a, p, n], Some(&[vec![1.0; 2]]), false, false)
            .unwrap();
        close(gradients[0].as_ref().unwrap(), &[0.0, -1.0, 0.0, 0.0], 1e-6);
        close(gradients[1].as_ref().unwrap(), &[-1.0, 0.0, 0.0, 0.0], 1e-6);
        close(gradients[2].as_ref().unwrap(), &[0.0; 4], 1e-6);
    }
}

#[test]
fn custom_cosine_zero_and_below_epsilon_norms_remain_trainable() {
    for (anchor, expected_loss, expected_gradient) in [
        ([0.0, 0.0], 1.0, [-1e8, 1e8]),
        // PyTorch clamps a cloned norm under no-grad. Its derivative remains
        // connected below epsilon, unlike an ordinary differentiable clamp.
        ([3e-9, 4e-9], 1.1, [-1.06e8, 9.2e7]),
    ] {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let a = variable(&mut session, &anchor, &[2], DType::F64, true);
        let p = variable(&mut session, &[1.0, 0.0], &[2], DType::F64, true);
        let n = variable(&mut session, &[0.0, 1.0], &[2], DType::F64, true);
        let loss = TripletMarginWithDistanceLoss::new(1.0, DistanceKind::Cosine)
            .forward_triplet(&mut session, a, p, n)
            .unwrap();
        assert!(session.tensor_shape(loss).unwrap().is_empty());
        close(
            &session.tensor_values_lossy_f64(loss).unwrap(),
            &[expected_loss],
            1e-12,
        );
        let gradients = session
            .tensor_autograd_grad(&[loss], &[a], None, false, false)
            .unwrap();
        close(gradients[0].as_ref().unwrap(), &expected_gradient, 1e-6);
    }
}

#[test]
fn pairwise_module_broadcasts_preserves_dtype_and_keeps_the_reduced_axis() {
    let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
    let a = variable(&mut session, &[3.0, 4.0], &[2], DType::F32, true);
    let zero = variable(&mut session, &[0.0, 0.0], &[2], DType::F32, false);
    for (keepdim, shape) in [(false, vec![]), (true, vec![1])] {
        let distance = PairwiseDistance::new()
            .with_eps(0.0)
            .with_keepdim(keepdim)
            .forward_pair(&mut session, a, zero)
            .unwrap();
        assert_eq!(session.tensor_dtype(distance).unwrap(), DType::F32);
        assert_eq!(session.tensor_shape(distance).unwrap(), shape);
        close(
            &session.tensor_values_lossy_f64(distance).unwrap(),
            &[5.0],
            1e-6,
        );
    }
    let b = variable(
        &mut session,
        &[0.0, 0.0, 1.0, 1.0],
        &[2, 2],
        DType::F32,
        false,
    );
    let distance = PairwiseDistance::new()
        .with_eps(0.0)
        .with_keepdim(true)
        .forward_pair(&mut session, a, b)
        .unwrap();
    assert_eq!(session.tensor_shape(distance).unwrap(), vec![2, 1]);
    close(
        &session.tensor_values_lossy_f64(distance).unwrap(),
        &[5.0, 13.0_f64.sqrt()],
        1e-6,
    );
    let distance = PairwiseDistance::new()
        .with_eps(0.5)
        .forward(&mut session, a)
        .unwrap();
    close(
        &session.tensor_values_lossy_f64(distance).unwrap(),
        &[32.5_f64.sqrt()],
        1e-6,
    );
}

#[test]
fn metric_modules_reject_invalid_batches_before_recording_nodes() {
    let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
    let a = variable(&mut session, &[0.0, 0.0], &[1, 2], DType::F32, true);
    let p = variable(&mut session, &[0.0; 4], &[2, 2], DType::F32, true);
    let n = variable(&mut session, &[0.0; 6], &[3, 2], DType::F32, true);
    let boundary = session.autograd_graph_node_count();
    assert!(
        TripletMarginLoss::new(1.0, 2.0)
            .forward_triplet(&mut session, a, p, n)
            .is_err()
    );
    assert_eq!(session.autograd_graph_node_count(), boundary);
    for distance in [DistanceKind::L1, DistanceKind::L2, DistanceKind::Cosine] {
        assert!(
            TripletMarginWithDistanceLoss::new(1.0, distance)
                .with_swap(true)
                .forward_triplet(&mut session, a, p, n)
                .is_err()
        );
        assert_eq!(session.autograd_graph_node_count(), boundary);
    }
    assert!(
        PairwiseDistance::new()
            .forward_pair(&mut session, p, n)
            .is_err()
    );
    assert_eq!(session.autograd_graph_node_count(), boundary);
}

#[test]
fn cosine_module_preserves_broadcast_training_and_norm_clone_gradients() {
    for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
        for dtype in [DType::F32, DType::F64] {
            let mut session = FrankenTorchSession::new(mode);
            let x = variable(&mut session, &[0.3, 0.4], &[2], dtype, true);
            let y = variable(&mut session, &[-0.2, 0.1], &[2], dtype, true);
            let result = CosineSimilarity::new(0)
                .with_eps(1.0)
                .forward_pair(&mut session, x, y)
                .unwrap();
            assert!(session.tensor_shape(result).unwrap().is_empty());
            assert_eq!(session.tensor_dtype(result).unwrap(), dtype);
            close(
                &session.tensor_values_lossy_f64(result).unwrap(),
                &[-0.02],
                1e-7,
            );
            let gradients = session
                .tensor_autograd_grad(&[result], &[x, y], None, false, false)
                .unwrap();
            close(gradients[0].as_ref().unwrap(), &[-0.188, 0.116], 2e-6);
            close(
                gradients[1].as_ref().unwrap(),
                &[0.28211145618000166, 0.40894427190999916],
                2e-6,
            );

            let mut session = FrankenTorchSession::new(mode);
            let x = variable(&mut session, &[3.0, 4.0], &[1, 2], dtype, true);
            let y = variable(&mut session, &[1.0, 0.0, 0.0, 1.0], &[2, 2], dtype, false);
            let result = CosineSimilarity::new(1)
                .forward_pair(&mut session, x, y)
                .unwrap();
            assert_eq!(session.tensor_shape(result).unwrap(), vec![2]);
            close(
                &session.tensor_values_lossy_f64(result).unwrap(),
                &[0.6, 0.8],
                1e-6,
            );
            let gradients = session
                .tensor_autograd_grad(&[result], &[x], Some(&[vec![2.0, -1.0]]), false, false)
                .unwrap();
            close(gradients[0].as_ref().unwrap(), &[0.352, -0.264], 2e-6);
        }
    }
}

#[test]
fn cosine_module_single_input_normalization_keeps_axes_and_threshold_gradients() {
    for dtype in [DType::F32, DType::F64] {
        for (shape, dim) in [(vec![2], 0), (vec![1, 2], 1), (vec![2, 1], 0)] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let x = variable(&mut session, &[3.0, 4.0], &shape, dtype, true);
            let normalized = CosineSimilarity::new(dim)
                .with_eps(5.0)
                .forward(&mut session, x)
                .unwrap();
            assert_eq!(session.tensor_shape(normalized).unwrap(), shape);
            assert_eq!(session.tensor_dtype(normalized).unwrap(), dtype);
            close(
                &session.tensor_values_lossy_f64(normalized).unwrap(),
                &[0.6, 0.8],
                1e-6,
            );
            let gradients = session
                .tensor_autograd_grad(&[normalized], &[x], Some(&[vec![2.0, -1.0]]), false, false)
                .unwrap();
            close(gradients[0].as_ref().unwrap(), &[0.352, -0.264], 2e-6);
        }
    }
}

#[test]
fn cosine_module_rejects_invalid_configuration_before_recording_nodes() {
    let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
    let x = variable(&mut session, &[1.0, 2.0], &[2], DType::F32, true);
    let y = variable(&mut session, &[1.0; 3], &[3], DType::F32, true);
    let boundary = session.autograd_graph_node_count();
    for (dim, eps) in [(0, -1.0), (0, f64::NAN), (1, 1e-8)] {
        let module = CosineSimilarity::new(dim).with_eps(eps);
        assert!(module.forward_pair(&mut session, x, x).is_err());
        assert_eq!(session.autograd_graph_node_count(), boundary);
        if dim == 1 {
            assert!(module.forward(&mut session, x).is_err());
            assert_eq!(session.autograd_graph_node_count(), boundary);
        }
    }
    assert!(
        CosineSimilarity::new(0)
            .forward_pair(&mut session, x, y)
            .is_err()
    );
    assert_eq!(session.autograd_graph_node_count(), boundary);
}
