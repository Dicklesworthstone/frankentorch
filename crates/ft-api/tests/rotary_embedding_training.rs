//! Independent paired-coordinate formulas and derivatives for rotary embeddings.

use ft_api::FrankenTorchSession;
use ft_autograd::TensorNodeId;
use ft_core::{DType, DenseTensor, Device, ExecutionMode, TensorMeta};

const DTYPES: [DType; 4] = [DType::F64, DType::F32, DType::F16, DType::BF16];
const MODES: [ExecutionMode; 2] = [ExecutionMode::Strict, ExecutionMode::Hardened];

fn storage(values: Vec<f64>, shape: &[usize], dtype: DType) -> DenseTensor {
    DenseTensor::from_storage(
        TensorMeta::from_shape(shape.to_vec(), DType::F64, Device::Cpu),
        values,
    )
    .unwrap()
    .to_dtype(dtype)
    .unwrap()
}

fn tensor(
    s: &mut FrankenTorchSession,
    data: Vec<f64>,
    shape: &[usize],
    dtype: DType,
    grad: bool,
) -> TensorNodeId {
    s.tensor_variable_from_storage(storage(data, shape, dtype), grad)
}

fn values(s: &FrankenTorchSession, node: TensorNodeId) -> Vec<f64> {
    s.tensor_snapshot(node)
        .unwrap()
        .to_contiguous()
        .unwrap()
        .contiguous_values_as_f64()
        .unwrap()
}

fn cast(data: &[f64], dtype: DType) -> Vec<f64> {
    storage(data.to_vec(), &[data.len()], dtype)
        .contiguous_values_as_f64()
        .unwrap()
}

fn close(actual: &[f64], expected: &[f64], dtype: DType) {
    assert_eq!(actual.len(), expected.len());
    let tolerance = match dtype {
        DType::F64 => 1e-12,
        DType::F32 => 4e-6,
        DType::F16 => 3e-3,
        DType::BF16 => 3e-2,
        _ => unreachable!(),
    };
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tolerance * (1.0 + e.abs()),
            "{dtype:?}[{i}]: {a} != {e}"
        );
    }
}

// Compute each output coefficient and its derivatives directly. This oracle
// does not call any tensor arithmetic, gather, split, concatenate, or reshape.
fn oracle(
    x: &[f64],
    shape: &[usize],
    cos: &[f64],
    sin: &[f64],
    width: usize,
    positions: &[usize],
    weights: &[f64],
) -> [Vec<f64>; 4] {
    let dim = *shape.last().unwrap();
    let half = dim / 2;
    let seq = if shape.len() == 1 {
        1
    } else {
        shape[shape.len() - 2]
    };
    let per_batch: usize = if shape.len() > 2 {
        shape[1..].iter().product()
    } else {
        x.len()
    };
    let mut output = vec![0.0; x.len()];
    let mut dx = vec![0.0; x.len()];
    let mut dc = vec![0.0; cos.len()];
    let mut ds = vec![0.0; sin.len()];
    for i in 0..x.len() {
        let batch = if shape.len() > 2 { i / per_batch } else { 0 };
        let row = i / dim % seq;
        let position = positions[batch * seq + row];
        let column = i % dim;
        let coefficient = position * width + if width == half { column % half } else { column };
        let (paired, sign) = if column < half {
            (i + half, -1.0)
        } else {
            (i - half, 1.0)
        };
        output[i] = x[i] * cos[coefficient] + sign * x[paired] * sin[coefficient];
        dx[i] += weights[i] * cos[coefficient];
        dx[paired] += weights[i] * sign * sin[coefficient];
        dc[coefficient] += weights[i] * x[i];
        ds[coefficient] += weights[i] * sign * x[paired];
    }
    [output, dx, dc, ds]
}

#[allow(clippy::too_many_arguments)]
fn check_rotation(
    s: &mut FrankenTorchSession,
    q: TensorNodeId,
    k: TensorNodeId,
    cos: TensorNodeId,
    sin: TensorNodeId,
    positions: Option<TensorNodeId>,
    expected_positions: &[usize],
    check_cache_grad: bool,
) {
    let dtype = s.tensor_dtype(q).unwrap();
    let q_shape = s.tensor_shape(q).unwrap();
    let k_shape = s.tensor_shape(k).unwrap();
    let width = *s.tensor_shape(cos).unwrap().last().unwrap();
    let qv = values(s, q);
    let kv = values(s, k);
    let cv = cast(&values(s, cos), dtype);
    let sv = cast(&values(s, sin), dtype);
    let qw: Vec<f64> = (0..qv.len())
        .map(|i| ((i % 7) as f64 - 3.0) / 4.0)
        .collect();
    let kw: Vec<f64> = (0..kv.len())
        .map(|i| ((i % 5) as f64 - 2.0) / 4.0)
        .collect();
    let [qo, qg, qc, qs] = oracle(&qv, &q_shape, &cv, &sv, width, expected_positions, &qw);
    let [ko, kg, kc, ks] = oracle(&kv, &k_shape, &cv, &sv, width, expected_positions, &kw);
    let (actual_q, actual_k) = s.apply_rotary_pos_emb(q, k, cos, sin, positions).unwrap();
    assert_eq!(s.tensor_shape(actual_q).unwrap(), q_shape);
    assert_eq!(s.tensor_shape(actual_k).unwrap(), k_shape);
    assert_eq!(s.tensor_dtype(actual_q).unwrap(), dtype);
    assert_eq!(s.tensor_dtype(actual_k).unwrap(), dtype);
    assert_eq!(s.tensor_device(actual_q).unwrap(), Device::Cpu);
    close(&values(s, actual_q), &qo, dtype);
    close(&values(s, actual_k), &ko, dtype);
    if s.tensor_requires_grad(q).unwrap() {
        let inputs = if check_cache_grad {
            vec![q, k, cos, sin]
        } else {
            vec![q, k]
        };
        let gradients = s
            .tensor_autograd_grad(
                &[actual_q, actual_k],
                &inputs,
                Some(&[qw, kw]),
                false,
                false,
            )
            .unwrap();
        close(gradients[0].as_ref().unwrap(), &qg, dtype);
        close(gradients[1].as_ref().unwrap(), &kg, dtype);
        if check_cache_grad {
            let dc: Vec<f64> = qc.iter().zip(kc).map(|(a, b)| a + b).collect();
            let ds: Vec<f64> = qs.iter().zip(ks).map(|(a, b)| a + b).collect();
            close(gradients[2].as_ref().unwrap(), &dc, dtype);
            close(gradients[3].as_ref().unwrap(), &ds, dtype);
        }
    } else {
        assert!(!s.tensor_requires_grad(actual_q).unwrap());
        assert!(!s.tensor_requires_grad(actual_k).unwrap());
    }
}

#[test]
fn precomputed_half_width_caches_apply_to_typed_queries_and_keys() {
    for mode in MODES {
        for dtype in DTYPES {
            for grad in [false, true] {
                let mut s = FrankenTorchSession::new(mode);
                let q = tensor(
                    &mut s,
                    (0..48).map(|i| ((i % 11) as f64 - 5.0) / 4.0).collect(),
                    &[2, 3, 2, 4],
                    dtype,
                    grad,
                );
                let k = tensor(
                    &mut s,
                    (0..16).map(|i| ((i % 13) as f64 - 6.0) / 4.0).collect(),
                    &[2, 1, 2, 4],
                    dtype,
                    grad,
                );
                let (cos, sin) = s.precompute_rope_freqs(5, 4, 10000.0).unwrap();
                assert_eq!(s.tensor_shape(cos).unwrap(), [5, 2]);
                let expected_cos: Vec<f64> = (0..5)
                    .flat_map(|p| [(p as f64).cos(), (p as f64 / 100.0).cos()])
                    .collect();
                let expected_sin: Vec<f64> = (0..5)
                    .flat_map(|p| [(p as f64).sin(), (p as f64 / 100.0).sin()])
                    .collect();
                close(&values(&s, cos), &expected_cos, DType::F64);
                close(&values(&s, sin), &expected_sin, DType::F64);
                check_rotation(&mut s, q, k, cos, sin, None, &[0, 1, 0, 1], false);
            }
        }
    }
}

#[test]
fn half_and_full_caches_train_with_batch_positions_across_head_axes() {
    for mode in MODES {
        for dtype in DTYPES {
            for width in [2, 4] {
                let mut s = FrankenTorchSession::new(mode);
                let q = tensor(
                    &mut s,
                    (0..64).map(|i| ((i % 11) as f64 - 5.0) / 4.0).collect(),
                    &[2, 2, 2, 2, 4],
                    dtype,
                    true,
                );
                let k = tensor(
                    &mut s,
                    (0..16).map(|i| ((i % 13) as f64 - 6.0) / 4.0).collect(),
                    &[2, 1, 2, 4],
                    dtype,
                    true,
                );
                let cos = tensor(
                    &mut s,
                    (0..5 * width)
                        .map(|i| ((i % 7) as f64 + 1.0) / 8.0)
                        .collect(),
                    &[5, width],
                    DType::F64,
                    true,
                );
                let sin = tensor(
                    &mut s,
                    (0..5 * width)
                        .map(|i| ((i % 5) as f64 - 2.0) / 8.0)
                        .collect(),
                    &[5, width],
                    DType::F64,
                    true,
                );
                let ids = tensor(&mut s, vec![3.0, 1.0, 3.0, 4.0], &[2, 2], DType::F32, false);
                check_rotation(&mut s, q, k, cos, sin, Some(ids), &[3, 1, 3, 4], true);
            }
        }
    }
}

#[test]
fn strided_queries_caches_and_positions_preserve_values_and_gradients() {
    for mode in MODES {
        for dtype in DTYPES {
            let mut s = FrankenTorchSession::new(mode);
            let strided = |s: &mut FrankenTorchSession,
                           shape: &[usize],
                           strides: &[usize],
                           offset,
                           data: Vec<f64>,
                           dtype,
                           grad| {
                let backing = storage(data, &[100], dtype);
                let meta = TensorMeta::from_shape_and_strides(
                    shape.to_vec(),
                    strides.to_vec(),
                    offset,
                    dtype,
                    Device::Cpu,
                )
                .unwrap();
                assert!(!meta.is_contiguous());
                s.tensor_variable_from_storage(
                    DenseTensor::from_typed_storage(meta, backing.typed_storage().clone()).unwrap(),
                    grad,
                )
            };
            let q = strided(
                &mut s,
                &[2, 2, 2, 4],
                &[44, 18, 7, 1],
                3,
                (0..100).map(|i| ((i % 11) as f64 - 5.0) / 4.0).collect(),
                dtype,
                true,
            );
            let k = strided(
                &mut s,
                &[2, 1, 2, 4],
                &[30, 12, 7, 1],
                3,
                (0..100).map(|i| ((i % 13) as f64 - 6.0) / 4.0).collect(),
                dtype,
                true,
            );
            let cos = strided(
                &mut s,
                &[5, 2],
                &[5, 2],
                2,
                (0..100).map(|i| ((i % 7) as f64 + 1.0) / 8.0).collect(),
                DType::F64,
                true,
            );
            let sin = strided(
                &mut s,
                &[5, 2],
                &[5, 2],
                2,
                (0..100).map(|i| ((i % 5) as f64 - 2.0) / 8.0).collect(),
                DType::F64,
                true,
            );
            let mut indices = vec![0.0; 100];
            indices[1] = 3.0;
            indices[3] = 1.0;
            indices[6] = 3.0;
            indices[8] = 4.0;
            let ids = strided(&mut s, &[2, 2], &[5, 2], 1, indices, DType::F32, false);
            check_rotation(&mut s, q, k, cos, sin, Some(ids), &[3, 1, 3, 4], true);
        }
    }
}

#[test]
fn shared_positions_and_single_vectors_remain_supported() {
    for shape in [vec![2], vec![1, 2]] {
        let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
        let q = tensor(
            &mut s,
            (0..32).map(|i| i as f64 / 4.0).collect(),
            &[2, 2, 2, 4],
            DType::F64,
            false,
        );
        let k = tensor(&mut s, vec![1.0; 16], &[2, 1, 2, 4], DType::F64, false);
        let (cos, sin) = s.precompute_rope_freqs(5, 4, 10000.0).unwrap();
        let ids = tensor(&mut s, vec![4.0, 1.0], &shape, DType::F64, false);
        check_rotation(&mut s, q, k, cos, sin, Some(ids), &[4, 1, 4, 1], false);
    }
    let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
    let q = tensor(&mut s, vec![1.0, 2.0, 3.0, 4.0], &[4], DType::F64, true);
    let k = tensor(&mut s, vec![5.0, 6.0, 7.0, 8.0], &[4], DType::F64, true);
    let cos = tensor(&mut s, vec![0.5; 4], &[4], DType::F64, true);
    let sin = tensor(&mut s, vec![0.5; 4], &[4], DType::F64, true);
    check_rotation(&mut s, q, k, cos, sin, None, &[0], true);
}

#[test]
fn rotary_query_hessian_and_mixed_cache_derivatives_match_analytic_values() {
    for mode in MODES {
        for dtype in DTYPES {
            let mut s = FrankenTorchSession::new(mode);
            let q = tensor(&mut s, vec![1.0, 2.0, 3.0, 4.0], &[1, 1, 1, 4], dtype, true);
            let k = tensor(&mut s, vec![0.0; 4], &[1, 1, 1, 4], dtype, false);
            let cos = tensor(
                &mut s,
                vec![9.0, 9.0, 8.0, 8.0, 0.5, 0.25],
                &[3, 2],
                DType::F64,
                true,
            );
            let sin = tensor(
                &mut s,
                vec![9.0, 9.0, 8.0, 8.0, 0.25, -0.5],
                &[3, 2],
                DType::F64,
                true,
            );
            let ids = tensor(&mut s, vec![2.0], &[1], DType::F64, false);
            let (out, _) = s.apply_rotary_pos_emb(q, k, cos, sin, Some(ids)).unwrap();
            let out = s.tensor_to_dtype(out, DType::F64).unwrap();
            let squared = s.tensor_mul(out, out).unwrap();
            let loss = s.tensor_sum(squared).unwrap();
            let first = s
                .tensor_autograd_grad_report(&[loss], &[q, cos, sin], None, true, true)
                .unwrap();
            close(
                first.gradient(q).unwrap(),
                &[0.625, 1.25, 1.875, 2.5],
                dtype,
            );
            close(
                first.gradient(cos).unwrap(),
                &[0.0, 0.0, 0.0, 0.0, 10.0, 10.0],
                dtype,
            );
            close(
                first.gradient(sin).unwrap(),
                &[0.0, 0.0, 0.0, 0.0, 5.0, -20.0],
                dtype,
            );
            let q_gradient = first.gradient_node(q).unwrap();
            let cosine_gradient = first.gradient_node(cos).unwrap();
            let hessian = s
                .tensor_autograd_grad(&[q_gradient], &[q], Some(&[vec![1.0; 4]]), true, false)
                .unwrap();
            close(hessian[0].as_ref().unwrap(), &[0.625; 4], dtype);
            let mixed = s
                .tensor_autograd_grad(
                    &[cosine_gradient],
                    &[q],
                    Some(&[vec![1.0; 6]]),
                    false,
                    false,
                )
                .unwrap();
            close(mixed[0].as_ref().unwrap(), &[2.0, 2.0, 6.0, 4.0], dtype);
        }
    }
}

#[test]
fn empty_sequences_batches_and_no_grad_keep_their_contracts() {
    for dtype in DTYPES {
        for empty_batch in [false, true] {
            let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
            let (batch, seq) = if empty_batch { (0, 2) } else { (2, 0) };
            let q = tensor(&mut s, vec![], &[batch, 3, seq, 4], dtype, true);
            let k = tensor(&mut s, vec![], &[batch, 1, seq, 4], dtype, true);
            let (cos, sin) = s
                .precompute_rope_freqs(if empty_batch { 3 } else { 0 }, 4, 10000.0)
                .unwrap();
            let ids = if empty_batch {
                Some(tensor(&mut s, vec![], &[0, 2], DType::F64, false))
            } else {
                None
            };
            let (qo, ko) = s.apply_rotary_pos_emb(q, k, cos, sin, ids).unwrap();
            assert_eq!(s.tensor_shape(qo).unwrap(), [batch, 3, seq, 4]);
            assert_eq!(s.tensor_shape(ko).unwrap(), [batch, 1, seq, 4]);
            assert_eq!(s.tensor_dtype(qo).unwrap(), dtype);
            let gradients = s
                .tensor_autograd_grad(&[qo, ko], &[q, k], Some(&[vec![], vec![]]), false, false)
                .unwrap();
            assert_eq!(gradients, vec![Some(vec![]), Some(vec![])]);
        }
        let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
        let q = tensor(&mut s, vec![1.0; 8], &[1, 1, 2, 4], dtype, true);
        let k = tensor(&mut s, vec![1.0; 8], &[1, 1, 2, 4], dtype, true);
        let cos = tensor(&mut s, vec![0.5; 4], &[2, 2], DType::F64, true);
        let sin = tensor(&mut s, vec![0.25; 4], &[2, 2], DType::F64, true);
        s.no_grad_enter();
        let (qo, ko) = s.apply_rotary_pos_emb(q, k, cos, sin, None).unwrap();
        s.no_grad_exit();
        assert!(!s.tensor_requires_grad(qo).unwrap());
        assert!(!s.tensor_requires_grad(ko).unwrap());
        assert_eq!(s.tensor_dtype(qo).unwrap(), dtype);
        assert!(s.is_grad_enabled());
    }
}

fn reject(
    s: &mut FrankenTorchSession,
    q: TensorNodeId,
    k: TensorNodeId,
    cos: TensorNodeId,
    sin: TensorNodeId,
    ids: Option<TensorNodeId>,
) {
    let before = s.autograd_graph_node_count();
    assert!(s.apply_rotary_pos_emb(q, k, cos, sin, ids).is_err());
    assert_eq!(s.autograd_graph_node_count(), before);
}

#[test]
fn invalid_rotary_requests_fail_before_graph_mutation() {
    let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
    let q = tensor(&mut s, vec![1.0; 16], &[2, 1, 2, 4], DType::F64, true);
    let k = tensor(&mut s, vec![1.0; 16], &[2, 1, 2, 4], DType::F64, true);
    let cos = tensor(&mut s, vec![0.5; 6], &[3, 2], DType::F64, true);
    let sin = tensor(&mut s, vec![0.25; 6], &[3, 2], DType::F64, true);
    for (shape, data) in [
        (vec![], vec![1.0]),
        (vec![1, 0], vec![]),
        (vec![1, 3], vec![1.0; 3]),
    ] {
        let invalid = tensor(&mut s, data, &shape, DType::F64, true);
        reject(&mut s, invalid, k, cos, sin, None);
    }
    for (shape, dtype) in [
        (vec![2, 1, 1, 4], DType::F64),
        (vec![2, 1, 2, 6], DType::F64),
        (vec![2, 1, 2, 4], DType::F32),
    ] {
        let invalid = tensor(
            &mut s,
            vec![1.0; shape.iter().product()],
            &shape,
            dtype,
            true,
        );
        reject(&mut s, q, invalid, cos, sin, None);
    }
    let complex = tensor(
        &mut s,
        vec![1.0; 16],
        &[2, 1, 2, 4],
        DType::Complex128,
        false,
    );
    reject(&mut s, complex, complex, cos, sin, None);
    for shape in [vec![3, 3], vec![1, 2], vec![1, 3, 2]] {
        let invalid = tensor(
            &mut s,
            vec![0.5; shape.iter().product()],
            &shape,
            DType::F64,
            true,
        );
        reject(&mut s, q, k, invalid, invalid, None);
    }
    let bad_sin = tensor(&mut s, vec![0.5; 8], &[4, 2], DType::F64, true);
    reject(&mut s, q, k, cos, bad_sin, None);
    let complex_cache = tensor(&mut s, vec![0.5; 6], &[3, 2], DType::Complex128, false);
    reject(&mut s, q, k, complex_cache, complex_cache, None);
    let other_device = s.tensor_variable_from_storage(
        DenseTensor::from_storage(
            TensorMeta::from_shape(vec![3, 2], DType::F64, Device::Metal),
            vec![0.5; 6],
        )
        .unwrap(),
        false,
    );
    reject(&mut s, q, k, other_device, other_device, None);
    for bad in [-1.0, 0.5, f64::NAN, f64::INFINITY, 3.0] {
        let ids = tensor(&mut s, vec![0.0, bad], &[2], DType::F64, false);
        reject(&mut s, q, k, cos, sin, Some(ids));
    }
    for shape in [vec![3, 2], vec![2, 1], vec![1, 1, 2], vec![]] {
        let ids = tensor(
            &mut s,
            vec![0.0; shape.iter().product()],
            &shape,
            DType::F64,
            false,
        );
        reject(&mut s, q, k, cos, sin, Some(ids));
    }
    reject(&mut s, q, k, cos, sin, Some(TensorNodeId(usize::MAX)));
    reject(&mut s, TensorNodeId(usize::MAX), k, cos, sin, None);
}

#[test]
fn precomputation_rejects_invalid_dimensions_base_and_allocation_overflow() {
    let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
    for (length, dim, base) in [
        (3, 0, 10000.0),
        (3, 3, 10000.0),
        (3, 4, 0.0),
        (3, 4, -1.0),
        (3, 4, f64::NAN),
        (3, 4, f64::INFINITY),
        (usize::MAX, 4, 10000.0),
        (usize::MAX / 8 + 1, 2, 10000.0),
        (isize::MAX as usize / 8 + 1, 2, 10000.0),
    ] {
        let before = s.autograd_graph_node_count();
        assert!(s.precompute_rope_freqs(length, dim, base).is_err());
        assert_eq!(s.autograd_graph_node_count(), before);
    }
}
