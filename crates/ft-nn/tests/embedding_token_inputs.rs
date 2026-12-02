//! Fixed-width and ragged token batches enter the same differentiable reduction.
use ft_api::FrankenTorchSession;
use ft_core::{
    DType, DenseI32Tensor, DenseI64Tensor, DenseTensor, Device, ExecutionMode, TensorMeta,
};
use ft_nn::{Embedding, EmbeddingBag, EmbeddingBagMode, Module};

#[test]
fn native_integer_embedding_preserves_sparse_support_and_loaded_padding() {
    let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
    let model =
        Embedding::with_options_and_dtype(&mut session, 4, 2, Some(0), None, 2.0, true, DType::F32)
            .unwrap();
    session
        .tensor_update_param_values(model.weight(), vec![8., 9., 1., 2., 3., 4., 5., 6.])
        .unwrap();
    let tokens =
        DenseI64Tensor::from_contiguous_values(vec![0, 3, 1, 3], vec![2, 2], Device::Cpu).unwrap();
    let out = model.forward_indices(&mut session, &tokens).unwrap();
    assert_eq!(session.tensor_shape(out).unwrap(), [2, 2, 2]);
    assert_eq!(session.tensor_dtype(out).unwrap(), DType::F32);
    assert_eq!(
        session.tensor_values_f32(out).unwrap(),
        [8., 9., 5., 6., 1., 2., 5., 6.]
    );
    let loss = session.tensor_sum(out).unwrap();
    let grads = session.tensor_backward(loss).unwrap();
    let sparse = grads.sparse_gradient(model.weight()).unwrap();
    assert_eq!(sparse.indices().storage(), &[1, 3]);
    assert_eq!(
        session.tensor_gradient(&grads, model.weight()).unwrap(),
        &[0., 0., 1., 1., 0., 0., 2., 2.]
    );
}

#[test]
fn fixed_and_variable_bags_share_reductions_and_gradients() {
    // Bag 0 has a first-column tie, a second-column winner, and two
    // occurrences of token 1. Bag 1 consists entirely of padding.
    for (mode, expected, grad) in [
        (
            EmbeddingBagMode::Sum,
            [15., 7., 0., 0.],
            [0., 0., 2., 2., 1., 1.],
        ),
        (
            EmbeddingBagMode::Mean,
            [5., 7. / 3., 0., 0.],
            [0., 0., 2. / 3., 2. / 3., 1. / 3., 1. / 3.],
        ),
        (
            EmbeddingBagMode::Max,
            [5., 5., 0., 0.],
            [0., 0., 1., 0., 0., 1.],
        ),
    ] {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let model =
            EmbeddingBag::new_with_dtype(&mut session, 3, 2, mode, Some(0), DType::F64).unwrap();
        session
            .tensor_update_param_values(
                model.weight(),
                vec![f64::NAN, f64::INFINITY, 5., 1., 5., 5.],
            )
            .unwrap();
        let ids = [1, 2, 1, 0, 0, 0];
        let fixed =
            DenseI32Tensor::from_contiguous_values(ids.to_vec(), vec![2, 3], Device::Cpu).unwrap();
        let flat =
            DenseI32Tensor::from_contiguous_values(ids.to_vec(), vec![6], Device::Cpu).unwrap();
        let offsets =
            DenseI64Tensor::from_contiguous_values(vec![0, 3], vec![2], Device::Cpu).unwrap();
        let dense = model.forward_indices(&mut session, &fixed, None).unwrap();
        let ragged = model
            .forward_with_offsets(&mut session, &flat, &offsets, None)
            .unwrap();
        // Offset, stepped tape storage must expose the same logical token order.
        // NaN guard slots make accidentally reading physical padding observable.
        let meta =
            TensorMeta::from_shape_and_strides(vec![2, 3], vec![7, 2], 1, DType::F64, Device::Cpu)
                .unwrap();
        let mut physical = vec![f64::NAN; 13];
        for (i, token) in ids.iter().enumerate() {
            physical[1 + (i / 3) * 7 + (i % 3) * 2] = f64::from(*token);
        }
        let tape = session.tensor_variable_from_storage(
            DenseTensor::from_storage(meta, physical).unwrap(),
            false,
        );
        let module_output = model.forward(&mut session, tape).unwrap();
        for out in [dense, ragged, module_output] {
            assert_eq!(session.tensor_shape(out).unwrap(), [2, 2]);
            let values = session.tensor_values(out).unwrap();
            for (a, b) in values.iter().zip(expected) {
                assert!((*a - b).abs() < 1e-12);
            }
            let loss = session.tensor_sum(out).unwrap();
            let grads = session
                .tensor_autograd_grad(&[loss], &[model.weight()], None, false, false)
                .unwrap();
            for (a, b) in grads[0].as_ref().unwrap().iter().zip(grad) {
                assert!((*a - b).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn fixed_weighted_bags_train_strided_sample_weights() {
    let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
    let model = EmbeddingBag::new_with_dtype(
        &mut session,
        3,
        1,
        EmbeddingBagMode::Sum,
        Some(0),
        DType::F32,
    )
    .unwrap();
    session
        .tensor_update_param_values(model.weight(), vec![f64::NAN, 2., 5.])
        .unwrap();
    let ids =
        DenseI64Tensor::from_contiguous_values(vec![1, 0, 2, 1], vec![2, 2], Device::Cpu).unwrap();
    let base = session
        .tensor_variable_f32(vec![1., 3., f32::NAN, 4.], vec![2, 2], true)
        .unwrap();
    let psw = session.tensor_transpose(base, 0, 1).unwrap();
    let out = model
        .forward_indices(&mut session, &ids, Some(psw))
        .unwrap();
    assert_eq!(session.tensor_values_f32(out).unwrap(), [2., 23.]);
    let loss = session.tensor_sum(out).unwrap();
    let grad = session.tensor_backward(loss).unwrap();
    assert_eq!(
        session.tensor_gradient(&grad, model.weight()).unwrap(),
        &[0., 5., 3.]
    );
    assert_eq!(
        session.tensor_gradient(&grad, base).unwrap(),
        &[2., 5., 0., 2.]
    );
}

#[test]
fn native_index_errors_precede_renorm_and_tape_writes() {
    let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
    let model = Embedding::with_options_and_dtype(
        &mut session,
        2,
        1,
        None,
        Some(1.0),
        2.0,
        false,
        DType::F32,
    )
    .unwrap();
    session
        .tensor_update_param_values(model.weight(), vec![8., 9.])
        .unwrap();
    for (values, device) in [
        (vec![0, i64::MAX], Device::Cpu),
        (vec![1, -1], Device::Cpu),
        (vec![1, 0], Device::Cuda),
    ] {
        let tokens = DenseI64Tensor::from_contiguous_values(values, vec![2], device).unwrap();
        let before = session.autograd_graph_node_count();
        assert!(model.forward_indices(&mut session, &tokens).is_err());
        assert_eq!(session.autograd_graph_node_count(), before);
        assert_eq!(session.tensor_values_f32(model.weight()).unwrap(), [8., 9.]);
    }
    let bag = EmbeddingBag::new(&mut session, 2, 1, EmbeddingBagMode::Sum, None).unwrap();
    let empty = DenseI32Tensor::from_contiguous_values(vec![], vec![0, 3], Device::Cpu).unwrap();
    let out = bag.forward_indices(&mut session, &empty, None).unwrap();
    assert_eq!(session.tensor_shape(out).unwrap(), [0, 1]);
    let zero_width =
        DenseI32Tensor::from_contiguous_values(vec![], vec![2, 0], Device::Cpu).unwrap();
    let before = session.autograd_graph_node_count();
    assert!(
        bag.forward_indices(&mut session, &zero_width, None)
            .is_err()
    );
    assert_eq!(session.autograd_graph_node_count(), before);
}
