//! Native token storage must reach functional embedding training without a
//! floating-point label conversion, and all lookup aliases share that contract.
use ft_api::FrankenTorchSession;
use ft_autograd::TensorNodeId;
use ft_core::{
    DType, DenseI32Tensor, DenseI64Tensor, DenseTensor, Device, ExecutionMode, TensorMeta,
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

fn ids(values: &[i64], shape: &[usize]) -> DenseI64Tensor {
    DenseI64Tensor::from_contiguous_values(values.to_vec(), shape.to_vec(), Device::Cpu).unwrap()
}

fn values(session: &FrankenTorchSession, node: TensorNodeId) -> Vec<f64> {
    session
        .tensor_snapshot(node)
        .unwrap()
        .to_contiguous()
        .unwrap()
        .contiguous_values_as_f64()
        .unwrap()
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
fn exact_ids_preserve_dense_sparse_and_padding_gradients() {
    // Guard values outside the logical integer view must not enter validation.
    let meta =
        TensorMeta::from_shape_and_strides(vec![2, 2], vec![2, 1], 1, DType::I64, Device::Cpu)
            .unwrap();
    let tokens = DenseI64Tensor::from_storage(meta, vec![i64::MAX, 2, 0, 2, 1, i64::MIN]).unwrap();
    for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
        for dtype in [DType::F32, DType::F64] {
            for sparse in [false, true] {
                let mut session = FrankenTorchSession::new(mode);
                let weight = variable(
                    &mut session,
                    &[10., 20., 1., 2., 3., 4., 7., 8.],
                    &[4, 2],
                    dtype,
                    true,
                );
                let output = session
                    .tensor_embedding_with_options(&tokens, weight, Some(0), None, 2.0, sparse)
                    .unwrap();
                assert_eq!(session.tensor_shape(output).unwrap(), [2, 2, 2]);
                assert_eq!(session.tensor_dtype(output).unwrap(), dtype);
                let expected = [3., 4., 10., 20., 3., 4., 1., 2.];
                assert_eq!(values(&session, output), expected);
                let seed = variable(
                    &mut session,
                    &[1., 2., 3., 4., 5., 6., 7., 8.],
                    &[2, 2, 2],
                    dtype,
                    false,
                );
                let weighted = session.tensor_mul(output, seed).unwrap();
                let loss = session.tensor_sum(weighted).unwrap();
                let report = session.tensor_backward(loss).unwrap();
                assert_eq!(
                    session.tensor_gradient(&report, weight).unwrap(),
                    &[0., 0., 7., 8., 6., 8., 0., 0.]
                );
                if sparse {
                    let gradient = report.sparse_gradient(weight).unwrap();
                    assert_eq!(gradient.dense_shape(), &[4, 2]);
                    assert_eq!(gradient.indices().storage(), &[1, 2]);
                } else {
                    assert!(report.sparse_gradient(weight).is_none());
                }
                let inference = session
                    .with_no_grad(|session| {
                        session.tensor_embedding_with_options(
                            &tokens,
                            weight,
                            Some(0),
                            None,
                            2.0,
                            sparse,
                        )
                    })
                    .unwrap();
                assert!(!session.tensor_requires_grad(inference).unwrap());
                assert_eq!(values(&session, inference), expected);
                session.tensor_requires_grad_(weight, false).unwrap();
                let frozen = session.tensor_embedding(&tokens, weight, Some(0)).unwrap();
                assert!(!session.tensor_requires_grad(frozen).unwrap());
                assert_eq!(values(&session, frozen), expected);
            }
        }
    }
}

#[test]
fn functional_aliases_accept_i32_i64_scalar_and_empty_tokens() {
    for dtype in [DType::F32, DType::F64] {
        for alias in 0..4 {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let weight = variable(
                &mut session,
                &[1., 2., 3., 4., 5., 6.],
                &[3, 2],
                dtype,
                true,
            );
            let scalar = ids(&[2], &[]);
            let output = match alias {
                0 => session.tensor_embedding(&scalar, weight, None),
                1 => session.functional_embedding(&scalar, weight),
                2 => session.embedding_lookup(weight, &scalar),
                _ => session.embedding_tensor(&scalar, weight, None),
            }
            .unwrap();
            assert_eq!(session.tensor_shape(output).unwrap(), [2]);
            assert_eq!(values(&session, output), [5., 6.]);
            let loss = session.tensor_sum(output).unwrap();
            let gradients = session
                .tensor_autograd_grad(&[loss], &[weight], None, false, false)
                .unwrap();
            assert_eq!(gradients[0].as_ref().unwrap(), &[0., 0., 0., 0., 1., 1.]);
            let empty =
                DenseI32Tensor::from_contiguous_values(vec![], vec![2, 0], Device::Cpu).unwrap();
            let output = session.functional_embedding(&empty, weight).unwrap();
            assert_eq!(session.tensor_shape(output).unwrap(), [2, 0, 2]);
            let loss = session.tensor_sum(output).unwrap();
            let gradients = session
                .tensor_autograd_grad(&[loss], &[weight], None, false, false)
                .unwrap();
            assert_eq!(gradients[0].as_ref().unwrap(), &[0.; 6]);
            let tokens =
                DenseI32Tensor::from_contiguous_values(vec![2, 0, 2], vec![3], Device::Cpu)
                    .unwrap();
            let summed = session.embedding_bag_sum(weight, &tokens).unwrap();
            let mean = session.embedding_bag_mean(weight, &tokens).unwrap();
            close(&values(&session, summed), &[11., 14.], 1e-6);
            close(&values(&session, mean), &[11. / 3., 14. / 3.], 1e-6);
        }
    }
}

#[test]
fn floating_index_views_and_strided_tables_use_logical_order() {
    for dtype in [DType::F32, DType::F64] {
        let mut session = FrankenTorchSession::new(ExecutionMode::Hardened);
        let weight_meta =
            TensorMeta::from_shape_and_strides(vec![3, 2], vec![4, 1], 1, dtype, Device::Cpu)
                .unwrap();
        let physical = vec![99., 1., 2., 99., 99., 3., 4., 99., 99., 5., 6.];
        let storage = if dtype == DType::F32 {
            DenseTensor::from_storage_f32(
                weight_meta,
                physical.into_iter().map(|v| v as f32).collect(),
            )
            .unwrap()
        } else {
            DenseTensor::from_storage(weight_meta, physical).unwrap()
        };
        let weight = session.tensor_variable_from_storage(storage, true);
        let index_meta =
            TensorMeta::from_shape_and_strides(vec![2, 2], vec![3, 1], 1, dtype, Device::Cpu)
                .unwrap();
        let physical = vec![f64::NAN, 2., 0., f64::NAN, 2., 1.];
        let storage = if dtype == DType::F32 {
            DenseTensor::from_storage_f32(
                index_meta,
                physical.into_iter().map(|v| v as f32).collect(),
            )
            .unwrap()
        } else {
            DenseTensor::from_storage(index_meta, physical).unwrap()
        };
        // Legacy floating indices remain deliberately nondifferentiable even
        // when the caller marked that tape leaf as requiring gradients.
        let tokens = session.tensor_variable_from_storage(storage, true);
        let output = session.functional_embedding(tokens, weight).unwrap();
        assert_eq!(values(&session, output), [5., 6., 1., 2., 5., 6., 3., 4.]);
        let seed = variable(
            &mut session,
            &[1., 2., 3., 4., 5., 6., 7., 8.],
            &[2, 2, 2],
            dtype,
            false,
        );
        let product = session.tensor_mul(output, seed).unwrap();
        let loss = session.tensor_sum(product).unwrap();
        let report = session.tensor_backward(loss).unwrap();
        assert_eq!(
            session.tensor_gradient(&report, weight).unwrap(),
            &[3., 4., 7., 8., 6., 8.]
        );
        assert!(session.tensor_gradient(&report, tokens).is_none());
        let exact = ids(&[2, 0, 2, 1], &[2, 2]);
        let inference = session
            .with_no_grad(|session| session.tensor_embedding(&exact, weight, None))
            .unwrap();
        assert_eq!(
            values(&session, inference),
            [5., 6., 1., 2., 5., 6., 3., 4.]
        );
    }
}

#[test]
fn invalid_native_tokens_precede_max_norm_mutation_and_graph_writes() {
    for dtype in [DType::F32, DType::F64] {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let weight = variable(&mut session, &[3., 4., 6., 8.], &[2, 2], dtype, true);
        for invalid in [i64::MIN, -1, 2, (1_i64 << 53) + 1, i64::MAX] {
            let tokens = ids(&[0, invalid], &[2]);
            let count = session.autograd_graph_node_count();
            let version = session.tensor_snapshot(weight).unwrap().version();
            assert!(
                session
                    .tensor_embedding_with_options(&tokens, weight, None, Some(1.), 2., false)
                    .is_err()
            );
            assert_eq!(session.autograd_graph_node_count(), count);
            assert_eq!(session.tensor_snapshot(weight).unwrap().version(), version);
            assert_eq!(values(&session, weight), [3., 4., 6., 8.]);
        }
        for invalid in [f64::NAN, f64::INFINITY, -1., 0.5] {
            let tokens = variable(&mut session, &[0., invalid], &[2], dtype, false);
            let count = session.autograd_graph_node_count();
            assert!(
                session
                    .tensor_embedding_with_options(tokens, weight, None, Some(1.), 2., false)
                    .is_err()
            );
            assert_eq!(session.autograd_graph_node_count(), count);
            assert_eq!(values(&session, weight), [3., 4., 6., 8.]);
        }
        let wrong_device =
            DenseI64Tensor::from_contiguous_values(vec![0], vec![1], Device::Cuda).unwrap();
        let count = session.autograd_graph_node_count();
        assert!(
            session
                .tensor_embedding_with_options(&wrong_device, weight, None, Some(1.), 2., false)
                .is_err()
        );
        assert_eq!(session.autograd_graph_node_count(), count);
        let tokens = ids(&[0, 0], &[2]);
        let output = session
            .tensor_embedding_with_options(&tokens, weight, None, Some(1.), 2., false)
            .unwrap();
        let scale = 1. / (5. + 1e-7);
        close(
            &values(&session, weight),
            &[3. * scale, 4. * scale, 6., 8.],
            1e-7,
        );
        let loss = session.tensor_sum(output).unwrap();
        let report = session.tensor_backward(loss).unwrap();
        assert_eq!(
            session.tensor_gradient(&report, weight).unwrap(),
            &[2., 2., 0., 0.]
        );
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn integer_bounds_are_exact_above_f64_precision_without_large_allocations() {
    let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
    let rows = (1_usize << 53) + 1;
    let weight = variable(&mut session, &[], &[rows, 0], DType::F32, true);
    let valid = ids(&[1_i64 << 53], &[1]);
    let output = session.functional_embedding(&valid, weight).unwrap();
    assert_eq!(session.tensor_shape(output).unwrap(), [1, 0]);
    let loss = session.tensor_sum(output).unwrap();
    let report = session.tensor_backward(loss).unwrap();
    assert_eq!(session.tensor_gradient(&report, weight).unwrap(), &[]);
    // This invalid row rounds DOWN to the preceding valid row in f64. Bounds
    // checking after an integer-to-float conversion would silently accept it.
    let invalid = ids(&[(1_i64 << 53) + 1], &[1]);
    let count = session.autograd_graph_node_count();
    assert!(session.functional_embedding(&invalid, weight).is_err());
    assert_eq!(session.autograd_graph_node_count(), count);
    let offsets = ids(&[0], &[1]);
    let output = session
        .tensor_embedding_bag(&valid, weight, &offsets, "sum")
        .unwrap();
    assert_eq!(session.tensor_shape(output).unwrap(), [1, 0]);
    let count = session.autograd_graph_node_count();
    assert!(
        session
            .tensor_embedding_bag(&invalid, weight, &offsets, "sum")
            .is_err()
    );
    assert_eq!(session.autograd_graph_node_count(), count);
}

#[test]
fn typed_bags_exclude_padding_and_reduce_empty_bags_with_correct_adjoints() {
    let tokens = ids(&[0, 2, 1, 2, 0], &[5]);
    let offsets =
        DenseI32Tensor::from_contiguous_values(vec![0, 0, 3, 5], vec![4], Device::Cpu).unwrap();
    for execution in [ExecutionMode::Strict, ExecutionMode::Hardened] {
        for dtype in [DType::F32, DType::F64] {
            for (mode, expected, gradient) in [
                (
                    "sum",
                    [0., 0., 4., 6., 3., 2., 0., 0.],
                    [0., 0., 3., 4., 8., 10., 0., 0.],
                ),
                (
                    "mean",
                    [0., 0., 2., 3., 3., 2., 0., 0.],
                    [0., 0., 1.5, 2., 6.5, 8., 0., 0.],
                ),
                (
                    "max",
                    [0., 0., 3., 4., 3., 2., 0., 0.],
                    [0., 0., 0., 4., 8., 6., 0., 0.],
                ),
            ] {
                let mut session = FrankenTorchSession::new(execution);
                let weight = variable(
                    &mut session,
                    &[f64::NAN, f64::INFINITY, 1., 4., 3., 2., -1., 8.],
                    &[4, 2],
                    dtype,
                    true,
                );
                let output = session
                    .tensor_embedding_bag_with_options(
                        &tokens,
                        weight,
                        &offsets,
                        mode,
                        Some(0),
                        None,
                    )
                    .unwrap();
                assert_eq!(session.tensor_dtype(output).unwrap(), dtype);
                assert_eq!(session.tensor_shape(output).unwrap(), [4, 2]);
                close(&values(&session, output), &expected, 1e-6);
                let seed = variable(
                    &mut session,
                    &[1., 2., 3., 4., 5., 6., 7., 8.],
                    &[4, 2],
                    dtype,
                    false,
                );
                let product = session.tensor_mul(output, seed).unwrap();
                let loss = session.tensor_sum(product).unwrap();
                let report = session.tensor_backward(loss).unwrap();
                close(
                    session.tensor_gradient(&report, weight).unwrap(),
                    &gradient,
                    1e-6,
                );
                let inference = session
                    .with_no_grad(|session| {
                        session.tensor_embedding_bag_with_options(
                            &tokens,
                            weight,
                            &offsets,
                            mode,
                            Some(0),
                            None,
                        )
                    })
                    .unwrap();
                close(&values(&session, inference), &expected, 1e-6);
                assert!(!session.tensor_requires_grad(inference).unwrap());
            }
        }
    }
}

#[test]
fn weighted_bags_train_strided_sample_weights_without_padding_nan_contamination() {
    for dtype in [DType::F32, DType::F64] {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let weight = variable(
            &mut session,
            &[f64::NAN, f64::INFINITY, 1., 4., 3., 2.],
            &[3, 2],
            dtype,
            true,
        );
        let tokens = ids(&[0, 2, 1, 2, 0], &[5]);
        let offsets = ids(&[0, 0, 3, 5], &[4]);
        let meta =
            TensorMeta::from_shape_and_strides(vec![5], vec![2], 1, dtype, Device::Cpu).unwrap();
        let physical = vec![99., f64::NAN, 99., 2., 99., 3., 99., 4., 99., f64::NAN];
        let storage = if dtype == DType::F32 {
            DenseTensor::from_storage_f32(meta, physical.into_iter().map(|v| v as f32).collect())
                .unwrap()
        } else {
            DenseTensor::from_storage(meta, physical).unwrap()
        };
        let sample_weights = session.tensor_variable_from_storage(storage, true);
        let output = session
            .tensor_embedding_bag_with_options(
                &tokens,
                weight,
                &offsets,
                "sum",
                Some(0),
                Some(sample_weights),
            )
            .unwrap();
        close(
            &values(&session, output),
            &[0., 0., 9., 16., 12., 8., 0., 0.],
            1e-6,
        );
        let seed = variable(
            &mut session,
            &[1., 2., 3., 4., 5., 6., 7., 8.],
            &[4, 2],
            dtype,
            false,
        );
        let product = session.tensor_mul(output, seed).unwrap();
        let loss = session.tensor_sum(product).unwrap();
        let report = session.tensor_backward(loss).unwrap();
        close(
            session.tensor_gradient(&report, weight).unwrap(),
            &[0., 0., 9., 12., 26., 32.],
            1e-6,
        );
        close(
            session.tensor_gradient(&report, sample_weights).unwrap(),
            &[0., 17., 19., 27., 0.],
            1e-6,
        );
    }
}

#[test]
fn bag_aliases_preserve_f32_training_and_empty_gradient_edges() {
    for alias in 0..3 {
        for mode in ["sum", "mean", "max"] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let weight = variable(&mut session, &[1., 4., 3., 2.], &[2, 2], DType::F32, true);
            let tokens = ids(&[1, 0], &[2]);
            let offsets = ids(&[0], &[1]);
            let output = match alias {
                0 => session.tensor_embedding_bag(&tokens, weight, &offsets, mode),
                1 => session.functional_embedding_bag(&tokens, weight, &offsets, mode),
                _ => session.embedding_bag_tensor(&tokens, weight, &offsets, mode),
            }
            .unwrap();
            assert_eq!(session.tensor_dtype(output).unwrap(), DType::F32);
            let (expected, expected_grad) = match mode {
                "sum" => ([4., 6.], [1., 1., 1., 1.]),
                "mean" => ([2., 3.], [0.5, 0.5, 0.5, 0.5]),
                _ => ([3., 4.], [0., 1., 1., 0.]),
            };
            close(&values(&session, output), &expected, 1e-6);
            let loss = session.tensor_sum(output).unwrap();
            let report = session.tensor_backward(loss).unwrap();
            close(
                session.tensor_gradient(&report, weight).unwrap(),
                &expected_grad,
                1e-6,
            );
            for (empty_offsets, bags) in [(vec![], 0), (vec![0, 0], 2)] {
                let tokens = ids(&[], &[0]);
                let offsets = ids(&empty_offsets, &[bags]);
                let output = session
                    .tensor_embedding_bag(&tokens, weight, &offsets, mode)
                    .unwrap();
                assert_eq!(session.tensor_shape(output).unwrap(), [bags, 2]);
                assert_eq!(values(&session, output), vec![0.; bags * 2]);
                let loss = session.tensor_sum(output).unwrap();
                let gradients = session
                    .tensor_autograd_grad(&[loss], &[weight], None, false, false)
                    .unwrap();
                assert_eq!(gradients[0].as_ref().unwrap(), &[0.; 4]);
            }
        }
    }
}

#[test]
fn invalid_bag_offsets_and_weighting_fail_before_any_tape_writes() {
    let mut session = FrankenTorchSession::new(ExecutionMode::Hardened);
    let weight = variable(&mut session, &[1., 2., 3., 4.], &[2, 2], DType::F32, true);
    let tokens = ids(&[1, 0], &[2]);
    for offsets in [
        vec![],
        vec![1],
        vec![0, -1],
        vec![0, 3],
        vec![0, 2, 1],
        vec![0, i64::MAX],
    ] {
        let offsets = ids(&offsets, &[offsets.len()]);
        let count = session.autograd_graph_node_count();
        assert!(
            session
                .tensor_embedding_bag(&tokens, weight, &offsets, "sum")
                .is_err()
        );
        assert_eq!(session.autograd_graph_node_count(), count);
    }
    let offsets = ids(&[0], &[1]);
    let sample_weights = variable(&mut session, &[1., 2.], &[2], DType::F32, true);
    for mode in ["mean", "max", "invalid"] {
        let count = session.autograd_graph_node_count();
        assert!(
            session
                .tensor_embedding_bag_with_options(
                    &tokens,
                    weight,
                    &offsets,
                    mode,
                    None,
                    Some(sample_weights)
                )
                .is_err()
        );
        assert_eq!(session.autograd_graph_node_count(), count);
    }
    let wrong_dtype = variable(&mut session, &[1., 2.], &[2], DType::F64, true);
    let count = session.autograd_graph_node_count();
    assert!(
        session
            .tensor_embedding_bag_with_options(
                &tokens,
                weight,
                &offsets,
                "sum",
                None,
                Some(wrong_dtype)
            )
            .is_err()
    );
    assert_eq!(session.autograd_graph_node_count(), count);
    let bad_tokens =
        DenseI32Tensor::from_contiguous_values(vec![0, i32::MIN], vec![2], Device::Cpu).unwrap();
    assert!(
        session
            .tensor_embedding_bag(&bad_tokens, weight, &offsets, "sum")
            .is_err()
    );
    assert_eq!(session.autograd_graph_node_count(), count);
}

#[test]
fn native_tokens_are_reusable_across_f32_classification_training_steps() {
    let tokens = ids(&[1, 2, 1], &[3]);
    let labels = ids(&[1, 2, 1], &[3]);
    for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
        let mut session = FrankenTorchSession::new(mode);
        let table = variable(
            &mut session,
            &[0., 0., 0.5, -0.5, -0.25, 0.75],
            &[3, 2],
            DType::F32,
            true,
        );
        let classifier = variable(
            &mut session,
            &[0.2, -0.3, 0.5, 0.1, -0.2, 0.4],
            &[3, 2],
            DType::F32,
            true,
        );
        let initial = values(&session, table);
        let mut previous_loss = f64::INFINITY;
        for _ in 0..3 {
            let embedded = session.functional_embedding(&tokens, table).unwrap();
            let logits = session.tensor_linear(embedded, classifier, None).unwrap();
            let loss = session
                .tensor_cross_entropy(logits, &labels, "mean")
                .unwrap();
            assert_eq!(session.tensor_dtype(loss).unwrap(), DType::F32);
            let current = values(&session, loss)[0];
            assert!(current < previous_loss);
            previous_loss = current;
            let report = session.tensor_backward(loss).unwrap();
            for parameter in [table, classifier] {
                let before = values(&session, parameter);
                let gradient = session.tensor_gradient(&report, parameter).unwrap();
                assert!(gradient.iter().all(|v| v.is_finite()));
                assert!(gradient.iter().any(|&v| v != 0.));
                let updated = before
                    .iter()
                    .zip(gradient)
                    .map(|(&v, &g)| v - 0.05 * g)
                    .collect();
                session
                    .tensor_update_param_values(parameter, updated)
                    .unwrap();
            }
        }
        let trained = values(&session, table);
        assert_eq!(&trained[..2], &initial[..2]);
        assert_ne!(&trained[2..], &initial[2..]);
    }
}

#[test]
fn sparse_lookup_keeps_support_on_the_original_strided_parameter() {
    let tokens = ids(&[2, 0, 2, 1], &[2, 2]);
    for dtype in [DType::F32, DType::F64] {
        for padding_idx in [None, Some(0)] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let meta =
                TensorMeta::from_shape_and_strides(vec![4, 2], vec![4, 1], 1, dtype, Device::Cpu)
                    .unwrap();
            let physical = [
                99., 10., 20., 99., 99., 1., 2., 99., 99., 3., 4., 99., 99., 7., 8.,
            ];
            let storage = DenseTensor::from_contiguous_values(
                physical.to_vec(),
                vec![physical.len()],
                Device::Cpu,
            )
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
            let storage =
                DenseTensor::from_typed_storage(meta, storage.typed_storage().clone()).unwrap();
            let weight = session.tensor_variable_from_storage(storage, true);
            let output = session
                .tensor_embedding_with_options(&tokens, weight, padding_idx, None, 2., true)
                .unwrap();
            assert_eq!(values(&session, output), [3., 4., 10., 20., 3., 4., 1., 2.]);
            let seed = variable(
                &mut session,
                &[1., 2., 3., 4., 5., 6., 7., 8.],
                &[2, 2, 2],
                dtype,
                false,
            );
            let product = session.tensor_mul(output, seed).unwrap();
            let loss = session.tensor_sum(product).unwrap();
            let report = session.tensor_backward(loss).unwrap();
            let expected = if padding_idx.is_some() {
                [0., 0., 7., 8., 6., 8., 0., 0.]
            } else {
                [3., 4., 7., 8., 6., 8., 0., 0.]
            };
            assert_eq!(session.tensor_gradient(&report, weight).unwrap(), &expected);
            let sparse = report
                .sparse_gradient(weight)
                .expect("sparse gradient belongs to the original leaf");
            assert_eq!(sparse.dense_shape(), &[4, 2]);
            let expected_rows: &[i64] = if padding_idx.is_some() {
                &[1, 2]
            } else {
                &[0, 1, 2]
            };
            assert_eq!(sparse.indices().storage(), expected_rows);
        }
    }
}

#[test]
fn half_bag_means_divide_before_narrowing_the_sum_or_count() {
    for (dtype, count, value, expected_sum) in [
        (DType::F16, 2, 40000., f64::INFINITY),
        (DType::F16, 65_536, 1., f64::INFINITY),
        (DType::BF16, 257, 1., 256.),
    ] {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let weight = variable(&mut session, &[value], &[1, 1], dtype, true);
        let tokens = ids(&vec![0; count], &[count]);
        let offsets = ids(&[0], &[1]);
        let output = session
            .tensor_embedding_bag(&tokens, weight, &offsets, "mean")
            .unwrap();
        assert_eq!(session.tensor_dtype(output).unwrap(), dtype);
        assert_eq!(values(&session, output), [value]);
        let loss = session.tensor_sum(output).unwrap();
        let report = session.tensor_backward(loss).unwrap();
        close(
            session.tensor_gradient(&report, weight).unwrap(),
            &[1.],
            1e-6,
        );
        let inference = session
            .with_no_grad(|session| session.tensor_embedding_bag(&tokens, weight, &offsets, "mean"))
            .unwrap();
        assert_eq!(session.tensor_dtype(inference).unwrap(), dtype);
        assert!(!session.tensor_requires_grad(inference).unwrap());
        assert_eq!(values(&session, inference), [value]);
        // Sum still narrows its final result to the weight dtype. An
        // overflowing half sum is legitimate even when its mean is finite.
        let sum = session
            .with_no_grad(|session| session.tensor_embedding_bag(&tokens, weight, &offsets, "sum"))
            .unwrap();
        assert_eq!(session.tensor_dtype(sum).unwrap(), dtype);
        assert_eq!(values(&session, sum), [expected_sum]);
    }
}

#[test]
fn max_norm_preserves_typed_strided_storage_and_only_mutates_valid_accessed_rows() {
    let tokens = ids(&[0, 0], &[2]);
    for dtype in [DType::F32, DType::F64, DType::F16, DType::BF16] {
        for frozen in [false, true] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Hardened);
            let meta =
                TensorMeta::from_shape_and_strides(vec![3, 2], vec![4, 1], 1, dtype, Device::Cpu)
                    .unwrap();
            let physical = [99., 3., 4., 99., 99., 6., 8., 99., 99., -3., 4.];
            let storage = DenseTensor::from_contiguous_values(
                physical.to_vec(),
                vec![physical.len()],
                Device::Cpu,
            )
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
            let storage =
                DenseTensor::from_typed_storage(meta, storage.typed_storage().clone()).unwrap();
            let weight = session.tensor_variable_from_storage(storage, !frozen);
            let before = session.tensor_snapshot(weight).unwrap();
            let bad_tokens = ids(&[0, i64::MAX], &[2]);
            let nodes = session.autograd_graph_node_count();
            assert!(
                session
                    .tensor_embedding_with_options(&bad_tokens, weight, None, Some(1.), 2., false)
                    .is_err()
            );
            assert_eq!(session.autograd_graph_node_count(), nodes);
            assert_eq!(
                session.tensor_snapshot(weight).unwrap().version(),
                before.version()
            );
            assert_eq!(values(&session, weight), [3., 4., 6., 8., -3., 4.]);

            let output = session
                .tensor_embedding_with_options(&tokens, weight, None, Some(1.), 2., false)
                .unwrap();
            let scale = 1. / (5. + 1e-7);
            let expected = DenseTensor::from_contiguous_values(
                vec![3. * scale, 4. * scale, 6., 8., -3., 4.],
                vec![3, 2],
                Device::Cpu,
            )
            .unwrap()
            .to_dtype(dtype)
            .unwrap()
            .contiguous_values_as_f64()
            .unwrap();
            assert_eq!(values(&session, weight), expected);
            assert_eq!(
                values(&session, output),
                [expected[0], expected[1], expected[0], expected[1]]
            );
            let after = session.tensor_snapshot(weight).unwrap();
            assert_eq!(after.version(), before.version() + 1);
            assert_eq!(after.meta().strides(), &[4, 1]);
            assert_eq!(after.meta().storage_offset(), 1);
            let physical = after.typed_storage().to_f64_vec();
            for guard in [0, 3, 4, 7, 8] {
                assert_eq!(physical[guard], 99.);
            }
            assert_eq!(session.tensor_requires_grad(output).unwrap(), !frozen);
            if !frozen {
                let loss = session.tensor_sum(output).unwrap();
                let report = session.tensor_backward(loss).unwrap();
                assert_eq!(
                    session.tensor_gradient(&report, weight).unwrap(),
                    &[2., 2., 0., 0., 0., 0.]
                );
            }
        }
    }
}
