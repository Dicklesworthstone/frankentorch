use ft_core::{DType, Device, TensorMeta};
use ft_kernel_cpu::{
    KernelError, cholesky_contiguous_f32, cholesky_contiguous_f64, cholesky_ex_contiguous_f32,
    cholesky_ex_contiguous_f64,
};

#[test]
fn cholesky_reads_only_the_selected_triangle() {
    for upper in [false, true] {
        // [[4, 2], [2, 10]] has the exact lower factor [[2, 0], [1, 3]].
        let (matrix, expected) = if upper {
            ([4.0, 2.0, f64::NAN, 10.0], [2.0, 1.0, 0.0, 3.0])
        } else {
            ([4.0, f64::NAN, 2.0, 10.0], [2.0, 0.0, 1.0, 3.0])
        };
        let meta = TensorMeta::from_shape(vec![2, 2], DType::F64, Device::Cpu);
        let factor = cholesky_contiguous_f64(&matrix, &meta, upper).unwrap();
        assert_eq!(factor.factor, expected);
        let meta = TensorMeta::from_shape(vec![2, 2], DType::F32, Device::Cpu);
        let factor = cholesky_contiguous_f32(&matrix.map(|v| v as f32), &meta, upper).unwrap();
        assert_eq!(factor, expected.map(|v| v as f32));
    }
}

#[test]
fn failed_pivot_preserves_the_partial_factor_and_actual_minor() {
    for upper in [false, true] {
        for last in [0.0, f64::NAN] {
            let matrix = [4.0, 2.0, 2.0, last];
            let meta = TensorMeta::from_shape(vec![2, 2], DType::F64, Device::Cpu);
            let (factor, info) = cholesky_ex_contiguous_f64(&matrix, &meta, upper).unwrap();
            assert_eq!(info, 2);
            assert_eq!(factor.factor[0], 2.0);
            assert_eq!(factor.factor[if upper { 1 } else { 2 }], 1.0);
            if last.is_nan() {
                assert!(factor.factor[3].is_nan());
            } else {
                assert_eq!(factor.factor[3], -1.0);
            }
            assert!(matches!(
                cholesky_contiguous_f64(&matrix, &meta, upper),
                Err(KernelError::NotPositiveDefinite)
            ));
            let meta = TensorMeta::from_shape(vec![2, 2], DType::F32, Device::Cpu);
            let values = matrix.map(|v| v as f32);
            let (factor, info) = cholesky_ex_contiguous_f32(&values, &meta, upper).unwrap();
            assert_eq!(info, 2);
            assert_eq!(factor[0], 2.0);
            assert_eq!(factor[if upper { 1 } else { 2 }], 1.0);
            if last.is_nan() {
                assert!(factor[3].is_nan());
            } else {
                assert_eq!(factor[3], -1.0);
            }
        }
    }
}
