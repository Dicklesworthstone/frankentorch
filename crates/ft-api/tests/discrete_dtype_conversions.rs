//! Integration, autograd-boundary, indexing/masking, and pinned-PyTorch differential
//! tests for tape-level discrete (`I32`, `I64`, `Bool`) tensor storage and conversions.
//!
//! Pinned differential oracle: PyTorch `2.6.0+cpu` (`x86_64` Linux).
//! Set `FT_EMIT_DIFF_JSON=1` when running `pytorch_differential_conversion_matrix` with
//! `-- --nocapture` to emit machine-readable `FT_DIFF_CASE:` JSON lines for live
//! differential cross-checking against PyTorch `2.6.0+cpu`.

use std::sync::Arc;

use ft_api::{FrankenTorchSession, TensorContext};
use ft_autograd::AutogradError;
use ft_core::{
    BFloat16, Complex64, Complex128, DType, DenseTensor, DenseTensorError, Device, ExecutionMode,
    Float16, TensorMeta, TensorStorage,
};

fn emit_enabled() -> bool {
    std::env::var("FT_EMIT_DIFF_JSON").is_ok_and(|v| v == "1")
}

fn dtype_tag(dt: DType) -> &'static str {
    match dt {
        DType::F64 => "f64",
        DType::F32 => "f32",
        DType::F16 => "f16",
        DType::BF16 => "bf16",
        DType::I32 => "i32",
        DType::I64 => "i64",
        DType::Bool => "bool",
        DType::Complex64 => "c64",
        DType::Complex128 => "c128",
        DType::QInt8 => "qint8",
        DType::QUInt8 => "quint8",
    }
}

fn format_values_json(session: &FrankenTorchSession, node: ft_autograd::TensorNodeId) -> String {
    let dt = session.tensor_dtype(node).unwrap();
    match dt {
        DType::I32 => {
            let vals = session.tensor_values_i32(node).unwrap();
            let parts: Vec<String> = vals.iter().map(ToString::to_string).collect();
            format!("[{}]", parts.join(","))
        }
        DType::I64 => {
            let vals = session.tensor_values_i64(node).unwrap();
            // Emit i64 as JSON strings to preserve full 64-bit precision in any parser.
            let parts: Vec<String> = vals.iter().map(|v| format!("\"{v}\"")).collect();
            format!("[{}]", parts.join(","))
        }
        DType::Bool => {
            let vals = session.tensor_values_bool(node).unwrap();
            let parts: Vec<String> = vals
                .iter()
                .map(|&b| if b { "true" } else { "false" }.to_string())
                .collect();
            format!("[{}]", parts.join(","))
        }
        DType::F64 => {
            let t = session
                .tensor_snapshot(node)
                .unwrap()
                .to_contiguous()
                .unwrap();
            let vals = t.contiguous_values().unwrap();
            let parts: Vec<String> = vals
                .iter()
                .map(|v| format!("\"{:016x}\"", v.to_bits()))
                .collect();
            format!("[{}]", parts.join(","))
        }
        DType::F32 => {
            let t = session
                .tensor_snapshot(node)
                .unwrap()
                .to_contiguous()
                .unwrap();
            let vals = t.contiguous_values_f32().unwrap();
            let parts: Vec<String> = vals
                .iter()
                .map(|v| format!("\"{:08x}\"", v.to_bits()))
                .collect();
            format!("[{}]", parts.join(","))
        }
        DType::F16 => {
            let t = session
                .tensor_snapshot(node)
                .unwrap()
                .to_contiguous()
                .unwrap();
            let TensorStorage::F16(vals) = t.typed_storage() else {
                unreachable!("F16 storage expected")
            };
            let parts: Vec<String> = vals
                .iter()
                .map(|v| format!("\"{:04x}\"", v.to_bits()))
                .collect();
            format!("[{}]", parts.join(","))
        }
        DType::BF16 => {
            let t = session
                .tensor_snapshot(node)
                .unwrap()
                .to_contiguous()
                .unwrap();
            let TensorStorage::BF16(vals) = t.typed_storage() else {
                unreachable!("BF16 storage expected")
            };
            let parts: Vec<String> = vals
                .iter()
                .map(|v| format!("\"{:04x}\"", v.to_bits()))
                .collect();
            format!("[{}]", parts.join(","))
        }
        other => panic!("unexpected output dtype in differential emit: {other:?}"),
    }
}

fn emit_case(
    case_id: &str,
    op: &str,
    src_dtype: DType,
    session: &FrankenTorchSession,
    src: ft_autograd::TensorNodeId,
    dst: ft_autograd::TensorNodeId,
) {
    if !emit_enabled() {
        return;
    }
    let dst_dtype = session.tensor_dtype(dst).unwrap();
    let shape = session.tensor_shape(dst).unwrap();
    let strides = session.tensor_stride(dst).unwrap();
    let req_grad = session.tensor_requires_grad(dst).unwrap();
    let values_json = format_values_json(session, dst);
    println!(
        "FT_DIFF_CASE:{{\"case_id\":\"{case_id}\",\"op\":\"{op}\",\"src_dtype\":\"{}\",\"dst_dtype\":\"{}\",\"shape\":{shape:?},\"strides\":{strides:?},\"requires_grad\":{req_grad},\"alias_same_node\":{},\"values\":{values_json}}}",
        dtype_tag(src_dtype),
        dtype_tag(dst_dtype),
        src == dst
    );
}

#[test]
fn pytorch_differential_conversion_matrix() {
    let mut s = FrankenTorchSession::new(ExecutionMode::Strict);

    // 1. Truncation toward zero on ordinary 1-D F64 (also checked via convenience + type_as + Tensor wrapper).
    let trunc_src = s
        .tensor_variable(
            vec![-3.9, -2.5, -1.1, -0.9, -0.0, 0.0, 0.9, 1.1, 2.5, 3.9],
            vec![10],
            true,
        )
        .unwrap();
    let trunc_i32 = s.tensor_int(trunc_src).unwrap();
    assert_eq!(s.tensor_dtype(trunc_i32).unwrap(), DType::I32);
    assert_eq!(
        s.tensor_values_i32(trunc_i32).unwrap(),
        vec![-3, -2, -1, 0, 0, 0, 0, 1, 2, 3]
    );
    assert!(!s.tensor_requires_grad(trunc_i32).unwrap());
    emit_case(
        "trunc_f64_to_i32",
        "int",
        DType::F64,
        &s,
        trunc_src,
        trunc_i32,
    );

    let trunc_i64 = s.tensor_long(trunc_src).unwrap();
    assert_eq!(s.tensor_dtype(trunc_i64).unwrap(), DType::I64);
    assert_eq!(
        s.tensor_values_i64(trunc_i64).unwrap(),
        vec![-3, -2, -1, 0, 0, 0, 0, 1, 2, 3]
    );
    assert!(!s.tensor_requires_grad(trunc_i64).unwrap());
    emit_case(
        "trunc_f64_to_i64",
        "long",
        DType::F64,
        &s,
        trunc_src,
        trunc_i64,
    );

    let trunc_bool = s.tensor_bool(trunc_src).unwrap();
    assert_eq!(s.tensor_dtype(trunc_bool).unwrap(), DType::Bool);
    assert_eq!(
        s.tensor_values_bool(trunc_bool).unwrap(),
        vec![true, true, true, true, false, false, true, true, true, true]
    );
    assert!(!s.tensor_requires_grad(trunc_bool).unwrap());
    emit_case(
        "trunc_f64_to_bool",
        "bool",
        DType::F64,
        &s,
        trunc_src,
        trunc_bool,
    );

    // 2. Signed i32 boundaries, overflow, NaN, and +/-Inf from F64 (pinned PyTorch 2.6.0+cpu x86_64).
    let f64_i32_edge = s
        .tensor_variable(
            vec![
                2_147_483_647.0,
                -2_147_483_648.0,
                2_147_483_647.9,
                -2_147_483_648.9,
                2_147_483_648.0,
                -2_147_483_649.0,
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
                1e20,
                -1e20,
            ],
            vec![11],
            false,
        )
        .unwrap();
    let f64_i32_out = s.tensor_to_dtype(f64_i32_edge, DType::I32).unwrap();
    assert_eq!(
        s.tensor_values_i32(f64_i32_out).unwrap(),
        vec![
            i32::MAX,
            i32::MIN,
            i32::MAX,
            i32::MIN,
            i32::MIN,
            i32::MIN,
            i32::MIN,
            i32::MIN,
            i32::MIN,
            i32::MIN,
            i32::MIN,
        ]
    );
    emit_case(
        "f64_edge_to_i32",
        "to_dtype",
        DType::F64,
        &s,
        f64_i32_edge,
        f64_i32_out,
    );

    // 3. Signed i32 boundaries & NaN/Inf from F32.
    let f32_i32_edge = s
        .tensor_variable_f32(
            vec![
                -2.9_f32,
                0.0_f32,
                -0.0_f32,
                2_147_483_520.0_f32,
                2_147_483_648.0_f32,
                -2_147_483_648.0_f32,
                -2_147_483_904.0_f32,
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
            ],
            vec![10],
            false,
        )
        .unwrap();
    let f32_i32_out = s.tensor_int(f32_i32_edge).unwrap();
    assert_eq!(
        s.tensor_values_i32(f32_i32_out).unwrap(),
        vec![
            -2,
            0,
            0,
            2_147_483_520,
            i32::MIN,
            i32::MIN,
            i32::MIN,
            i32::MIN,
            i32::MIN,
            i32::MIN,
        ]
    );
    emit_case(
        "f32_edge_to_i32",
        "int",
        DType::F32,
        &s,
        f32_i32_edge,
        f32_i32_out,
    );

    let f32_bool_out = s.tensor_bool(f32_i32_edge).unwrap();
    assert_eq!(
        s.tensor_values_bool(f32_bool_out).unwrap(),
        vec![true, false, false, true, true, true, true, true, true, true]
    );
    emit_case(
        "f32_edge_to_bool",
        "bool",
        DType::F32,
        &s,
        f32_i32_edge,
        f32_bool_out,
    );

    // 4. Signed i64 boundaries, overflow, NaN, and +/-Inf from F64.
    let f64_i64_edge = s
        .tensor_variable(
            vec![
                9_223_372_036_854_774_784.0,
                -9_223_372_036_854_775_808.0,
                9_223_372_036_854_775_808.0,
                -9_223_372_036_854_777_856.0,
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
                0.0,
                -0.0,
            ],
            vec![9],
            false,
        )
        .unwrap();
    let f64_i64_out = s.tensor_long(f64_i64_edge).unwrap();
    assert_eq!(
        s.tensor_values_i64(f64_i64_out).unwrap(),
        vec![
            9_223_372_036_854_774_784,
            i64::MIN,
            i64::MIN,
            i64::MIN,
            i64::MIN,
            i64::MIN,
            i64::MIN,
            0,
            0,
        ]
    );
    emit_case(
        "f64_edge_to_i64",
        "long",
        DType::F64,
        &s,
        f64_i64_edge,
        f64_i64_out,
    );

    let f64_bool_edge = s.tensor_bool(f64_i64_edge).unwrap();
    assert_eq!(
        s.tensor_values_bool(f64_bool_edge).unwrap(),
        vec![true, true, true, true, true, true, true, false, false]
    );
    emit_case(
        "f64_edge_to_bool",
        "bool",
        DType::F64,
        &s,
        f64_i64_edge,
        f64_bool_edge,
    );

    // 5. I64 values beyond f64 2^53 exact representation -> I64, I32 (wrapping), Bool, F64, F32, F16, BF16.
    let i64_big_vals = vec![
        0_i64,
        1_i64,
        -1_i64,
        i64::from(i32::MAX),
        i64::from(i32::MIN),
        2_147_483_648_i64,
        -2_147_483_649_i64,
        (1_i64 << 53) - 1,
        1_i64 << 53,
        (1_i64 << 53) + 1,
        (1_i64 << 53) + 2,
        (1_i64 << 53) + 3,
        -(1_i64 << 53) - 1,
        i64::MAX - 1,
        i64::MAX,
        i64::MIN,
    ];
    let i64_big = s
        .tensor_variable_i64(i64_big_vals.clone(), vec![16])
        .unwrap();
    let i64_to_i64 = s.tensor_long(i64_big).unwrap();
    assert_eq!(i64_to_i64, i64_big);
    assert_eq!(s.tensor_values_i64(i64_to_i64).unwrap(), i64_big_vals);
    emit_case(
        "i64_big_to_i64",
        "long",
        DType::I64,
        &s,
        i64_big,
        i64_to_i64,
    );

    let i64_to_i32 = s.tensor_int(i64_big).unwrap();
    assert_eq!(
        s.tensor_values_i32(i64_to_i32).unwrap(),
        vec![
            0,
            1,
            -1,
            i32::MAX,
            i32::MIN,
            i32::MIN,
            i32::MAX,
            -1,
            0,
            1,
            2,
            3,
            -1,
            -2,
            -1,
            0
        ]
    );
    emit_case("i64_big_to_i32", "int", DType::I64, &s, i64_big, i64_to_i32);

    let i64_to_bool = s.tensor_bool(i64_big).unwrap();
    let mut expected_big_bool = vec![true; 16];
    expected_big_bool[0] = false;
    assert_eq!(
        s.tensor_values_bool(i64_to_bool).unwrap(),
        expected_big_bool
    );
    emit_case(
        "i64_big_to_bool",
        "bool",
        DType::I64,
        &s,
        i64_big,
        i64_to_bool,
    );

    let i64_to_f64 = s.tensor_double(i64_big).unwrap();
    assert!(!s.tensor_requires_grad(i64_to_f64).unwrap());
    let expected_f64: Vec<f64> = i64_big_vals.iter().map(|&v| v as f64).collect();
    assert_eq!(s.tensor_values(i64_to_f64).unwrap(), expected_f64);
    emit_case(
        "i64_big_to_f64",
        "double",
        DType::I64,
        &s,
        i64_big,
        i64_to_f64,
    );

    let i64_to_f32 = s.tensor_float(i64_big).unwrap();
    assert!(!s.tensor_requires_grad(i64_to_f32).unwrap());
    let expected_f32: Vec<f32> = i64_big_vals.iter().map(|&v| v as f32).collect();
    assert_eq!(s.tensor_values_f32(i64_to_f32).unwrap(), expected_f32);
    emit_case(
        "i64_big_to_f32",
        "float",
        DType::I64,
        &s,
        i64_big,
        i64_to_f32,
    );

    // 6. I64 -> F16 / BF16 rounding boundaries (pinned vs PyTorch 2.6.0+cpu).
    let half_round_src = s
        .tensor_variable_i64(
            vec![
                0,
                128,
                129,
                257,
                259,
                2049,
                2050,
                2051,
                65504,
                65519,
                65520,
                (1_i64 << 53) + 1,
            ],
            vec![12],
        )
        .unwrap();
    let to_f16 = s.tensor_half(half_round_src).unwrap();
    let to_bf16 = s.tensor_bfloat16(half_round_src).unwrap();
    assert_eq!(s.tensor_dtype(to_f16).unwrap(), DType::F16);
    assert_eq!(s.tensor_dtype(to_bf16).unwrap(), DType::BF16);
    assert!(!s.tensor_requires_grad(to_f16).unwrap());
    assert!(!s.tensor_requires_grad(to_bf16).unwrap());
    let f16_snap = s.tensor_snapshot(to_f16).unwrap();
    let TensorStorage::F16(f16_vals) = f16_snap.typed_storage() else {
        panic!("expected F16 storage");
    };
    let f16_as_f32: Vec<f32> = f16_vals.iter().map(|v| v.to_f32()).collect();
    assert_eq!(
        f16_as_f32,
        vec![
            0.0,
            128.0,
            129.0,
            257.0,
            259.0,
            2048.0,
            2050.0,
            2052.0,
            65504.0,
            65504.0,
            f32::INFINITY,
            f32::INFINITY,
        ]
    );
    emit_case(
        "i64_round_to_f16",
        "half",
        DType::I64,
        &s,
        half_round_src,
        to_f16,
    );

    let bf16_snap = s.tensor_snapshot(to_bf16).unwrap();
    let TensorStorage::BF16(bf16_vals) = bf16_snap.typed_storage() else {
        panic!("expected BF16 storage");
    };
    let bf16_as_f32: Vec<f32> = bf16_vals.iter().map(|v| v.to_f32()).collect();
    assert_eq!(
        bf16_as_f32,
        vec![
            0.0,
            128.0,
            129.0,
            256.0,
            260.0,
            2048.0,
            2048.0,
            2048.0,
            65536.0,
            65536.0,
            65536.0,
            9_007_199_254_740_992.0_f32,
        ]
    );
    emit_case(
        "i64_round_to_bf16",
        "bfloat16",
        DType::I64,
        &s,
        half_round_src,
        to_bf16,
    );

    // 7. Bool -> all target dtypes.
    let bool_src = s
        .tensor_variable_bool(vec![false, true, false, true], vec![2, 2])
        .unwrap();
    let b_i32 = s.tensor_int(bool_src).unwrap();
    let b_i64 = s.tensor_long(bool_src).unwrap();
    let b_f32 = s.tensor_float(bool_src).unwrap();
    let b_f64 = s.tensor_double(bool_src).unwrap();
    let b_f16 = s.tensor_half(bool_src).unwrap();
    let b_bf16 = s.tensor_bfloat16(bool_src).unwrap();
    assert_eq!(s.tensor_values_i32(b_i32).unwrap(), vec![0, 1, 0, 1]);
    assert_eq!(s.tensor_values_i64(b_i64).unwrap(), vec![0, 1, 0, 1]);
    assert_eq!(
        s.tensor_values_f32(b_f32).unwrap(),
        vec![0.0, 1.0, 0.0, 1.0]
    );
    assert_eq!(s.tensor_values(b_f64).unwrap(), vec![0.0, 1.0, 0.0, 1.0]);
    assert_eq!(s.tensor_shape(b_i64).unwrap(), vec![2, 2]);
    emit_case("bool_2x2_to_i32", "int", DType::Bool, &s, bool_src, b_i32);
    emit_case("bool_2x2_to_i64", "long", DType::Bool, &s, bool_src, b_i64);
    emit_case("bool_2x2_to_f32", "float", DType::Bool, &s, bool_src, b_f32);
    emit_case(
        "bool_2x2_to_f64",
        "double",
        DType::Bool,
        &s,
        bool_src,
        b_f64,
    );
    emit_case("bool_2x2_to_f16", "half", DType::Bool, &s, bool_src, b_f16);
    emit_case(
        "bool_2x2_to_bf16",
        "bfloat16",
        DType::Bool,
        &s,
        bool_src,
        b_bf16,
    );

    // 8. I32 -> I64 / Bool / F32 / F64 / F16 / BF16.
    let i32_src = s
        .tensor_variable_i32(vec![i32::MIN, -7, 0, 7, i32::MAX], vec![5])
        .unwrap();
    let i32_to_i64 = s.tensor_long(i32_src).unwrap();
    let i32_to_bool = s.tensor_bool(i32_src).unwrap();
    let i32_to_f64 = s.tensor_double(i32_src).unwrap();
    let i32_to_f32 = s.tensor_float(i32_src).unwrap();
    assert_eq!(
        s.tensor_values_i64(i32_to_i64).unwrap(),
        vec![i64::from(i32::MIN), -7, 0, 7, i64::from(i32::MAX)]
    );
    assert_eq!(
        s.tensor_values_bool(i32_to_bool).unwrap(),
        vec![true, true, false, true, true]
    );
    assert_eq!(
        s.tensor_values(i32_to_f64).unwrap(),
        vec![f64::from(i32::MIN), -7.0, 0.0, 7.0, f64::from(i32::MAX)]
    );
    assert_eq!(
        s.tensor_values_f32(i32_to_f32).unwrap(),
        vec![i32::MIN as f32, -7.0, 0.0, 7.0, i32::MAX as f32]
    );
    emit_case("i32_to_i64", "long", DType::I32, &s, i32_src, i32_to_i64);
    emit_case("i32_to_bool", "bool", DType::I32, &s, i32_src, i32_to_bool);
    emit_case("i32_to_f64", "double", DType::I32, &s, i32_src, i32_to_f64);
    emit_case("i32_to_f32", "float", DType::I32, &s, i32_src, i32_to_f32);

    // 9. F16 and BF16 -> I32, I64, Bool.
    let f16_src = s.tensor_variable_from_storage(
        DenseTensor::from_contiguous_values_f16(
            vec![
                Float16::from_f32(-3.5),
                Float16::from_f32(-0.0),
                Float16::from_f32(0.0),
                Float16::from_f32(2.75),
                Float16::from_f32(f32::NAN),
                Float16::from_f32(f32::INFINITY),
            ],
            vec![6],
            Device::Cpu,
        )
        .unwrap(),
        false,
    );
    let f16_to_i32 = s.tensor_int(f16_src).unwrap();
    let f16_to_i64 = s.tensor_long(f16_src).unwrap();
    let f16_to_bool = s.tensor_bool(f16_src).unwrap();
    assert_eq!(
        s.tensor_values_i32(f16_to_i32).unwrap(),
        vec![-3, 0, 0, 2, i32::MIN, i32::MIN]
    );
    assert_eq!(
        s.tensor_values_i64(f16_to_i64).unwrap(),
        vec![-3, 0, 0, 2, i64::MIN, i64::MIN]
    );
    assert_eq!(
        s.tensor_values_bool(f16_to_bool).unwrap(),
        vec![true, false, false, true, true, true]
    );
    emit_case("f16_to_i32", "int", DType::F16, &s, f16_src, f16_to_i32);
    emit_case("f16_to_i64", "long", DType::F16, &s, f16_src, f16_to_i64);
    emit_case("f16_to_bool", "bool", DType::F16, &s, f16_src, f16_to_bool);

    let bf16_src = s.tensor_variable_from_storage(
        DenseTensor::from_contiguous_values_bf16(
            vec![
                BFloat16::from_f32(-3.5),
                BFloat16::from_f32(-0.0),
                BFloat16::from_f32(0.0),
                BFloat16::from_f32(2.75),
                BFloat16::from_f32(f32::NAN),
                BFloat16::from_f32(f32::NEG_INFINITY),
            ],
            vec![6],
            Device::Cpu,
        )
        .unwrap(),
        false,
    );
    let bf16_to_i32 = s.tensor_int(bf16_src).unwrap();
    let bf16_to_i64 = s.tensor_long(bf16_src).unwrap();
    let bf16_to_bool = s.tensor_bool(bf16_src).unwrap();
    assert_eq!(
        s.tensor_values_i32(bf16_to_i32).unwrap(),
        vec![-3, 0, 0, 2, i32::MIN, i32::MIN]
    );
    assert_eq!(
        s.tensor_values_i64(bf16_to_i64).unwrap(),
        vec![-3, 0, 0, 2, i64::MIN, i64::MIN]
    );
    assert_eq!(
        s.tensor_values_bool(bf16_to_bool).unwrap(),
        vec![true, false, false, true, true, true]
    );
    emit_case("bf16_to_i32", "int", DType::BF16, &s, bf16_src, bf16_to_i32);
    emit_case(
        "bf16_to_i64",
        "long",
        DType::BF16,
        &s,
        bf16_src,
        bf16_to_i64,
    );
    emit_case(
        "bf16_to_bool",
        "bool",
        DType::BF16,
        &s,
        bf16_src,
        bf16_to_bool,
    );

    // 10. 0-D scalar tensors across all targets + type_as.
    let scalar_f64 = s.tensor_variable(vec![-7.8], vec![], true).unwrap();
    let scalar_i32 = s.tensor_int(scalar_f64).unwrap();
    let scalar_i64 = s.tensor_long(scalar_f64).unwrap();
    let scalar_bool = s.tensor_bool(scalar_f64).unwrap();
    let scalar_zero = s.tensor_variable(vec![-0.0], vec![], false).unwrap();
    let scalar_zero_bool = s.tensor_bool(scalar_zero).unwrap();
    let scalar_i64_back = s.tensor_type_as(scalar_i64, scalar_f64).unwrap();
    assert_eq!(s.tensor_shape(scalar_i32).unwrap(), Vec::<usize>::new());
    assert_eq!(s.tensor_values_i32(scalar_i32).unwrap(), vec![-7]);
    assert_eq!(s.tensor_shape(scalar_i64).unwrap(), Vec::<usize>::new());
    assert_eq!(s.tensor_values_i64(scalar_i64).unwrap(), vec![-7]);
    assert_eq!(s.tensor_shape(scalar_bool).unwrap(), Vec::<usize>::new());
    assert_eq!(s.tensor_values_bool(scalar_bool).unwrap(), vec![true]);
    assert_eq!(s.tensor_values_bool(scalar_zero_bool).unwrap(), vec![false]);
    assert_eq!(s.tensor_dtype(scalar_i64_back).unwrap(), DType::F64);
    assert_eq!(s.tensor_values(scalar_i64_back).unwrap(), vec![-7.0]);
    assert!(!s.tensor_requires_grad(scalar_i64_back).unwrap());
    emit_case(
        "scalar_f64_to_i32",
        "int",
        DType::F64,
        &s,
        scalar_f64,
        scalar_i32,
    );
    emit_case(
        "scalar_f64_to_i64",
        "long",
        DType::F64,
        &s,
        scalar_f64,
        scalar_i64,
    );
    emit_case(
        "scalar_f64_to_bool",
        "bool",
        DType::F64,
        &s,
        scalar_f64,
        scalar_bool,
    );
    emit_case(
        "scalar_neg0_to_bool",
        "bool",
        DType::F64,
        &s,
        scalar_zero,
        scalar_zero_bool,
    );
    emit_case(
        "scalar_i64_type_as_f64",
        "type_as",
        DType::I64,
        &s,
        scalar_i64,
        scalar_i64_back,
    );

    // 11. Empty (0-element) tensors [0] and [2, 0, 3].
    let empty_1d = s.tensor_variable(vec![], vec![0], true).unwrap();
    let empty_3d = s.tensor_variable(vec![], vec![2, 0, 3], false).unwrap();
    for (prefix, src, expected_shape) in [
        ("empty_1d", empty_1d, vec![0]),
        ("empty_3d", empty_3d, vec![2, 0, 3]),
    ] {
        let e_i32 = s.tensor_int(src).unwrap();
        let e_i64 = s.tensor_long(src).unwrap();
        let e_bool = s.tensor_bool(src).unwrap();
        let e_back = s.tensor_type_as(e_i64, src).unwrap();
        assert_eq!(s.tensor_shape(e_i32).unwrap(), expected_shape);
        assert!(s.tensor_values_i32(e_i32).unwrap().is_empty());
        assert_eq!(s.tensor_shape(e_i64).unwrap(), expected_shape);
        assert!(s.tensor_values_i64(e_i64).unwrap().is_empty());
        assert_eq!(s.tensor_shape(e_bool).unwrap(), expected_shape);
        assert!(s.tensor_values_bool(e_bool).unwrap().is_empty());
        assert_eq!(s.tensor_shape(e_back).unwrap(), expected_shape);
        assert_eq!(s.tensor_dtype(e_back).unwrap(), DType::F64);
        assert!(s.tensor_values(e_back).unwrap().is_empty());
        emit_case(
            &format!("{prefix}_to_i32"),
            "int",
            DType::F64,
            &s,
            src,
            e_i32,
        );
        emit_case(
            &format!("{prefix}_to_i64"),
            "long",
            DType::F64,
            &s,
            src,
            e_i64,
        );
        emit_case(
            &format!("{prefix}_to_bool"),
            "bool",
            DType::F64,
            &s,
            src,
            e_bool,
        );
        emit_case(
            &format!("{prefix}_i64_type_as_f64"),
            "type_as",
            DType::I64,
            &s,
            e_i64,
            e_back,
        );
    }

    // 12. Strided non-contiguous (transposed + offset) views -> discrete and back.
    let strided_f64_meta =
        TensorMeta::from_shape_and_strides(vec![2, 3], vec![1, 3], 1, DType::F64, Device::Cpu)
            .unwrap();
    let strided_f64 = s.tensor_variable_from_storage(
        DenseTensor::from_storage(
            strided_f64_meta,
            vec![99.0, -1.9, 0.0, 99.0, 2.7, -0.0, 99.0, 3.8, -4.1],
        )
        .unwrap(),
        true,
    );
    // Logical elements at indices [1, 4, 7, 2, 5, 8]: [-1.9, 2.7, 3.8, 0.0, -0.0, -4.1]
    let strided_i64 = s.tensor_long(strided_f64).unwrap();
    let strided_i32 = s.tensor_int(strided_f64).unwrap();
    let strided_bool = s.tensor_bool(strided_f64).unwrap();
    assert_eq!(s.tensor_shape(strided_i64).unwrap(), vec![2, 3]);
    assert_eq!(
        s.tensor_values_i64(strided_i64).unwrap(),
        vec![-1, 2, 3, 0, 0, -4]
    );
    assert_eq!(
        s.tensor_values_i32(strided_i32).unwrap(),
        vec![-1, 2, 3, 0, 0, -4]
    );
    assert_eq!(
        s.tensor_values_bool(strided_bool).unwrap(),
        vec![true, true, true, false, false, true]
    );
    emit_case(
        "strided_f64_to_i64",
        "long",
        DType::F64,
        &s,
        strided_f64,
        strided_i64,
    );
    emit_case(
        "strided_f64_to_i32",
        "int",
        DType::F64,
        &s,
        strided_f64,
        strided_i32,
    );
    emit_case(
        "strided_f64_to_bool",
        "bool",
        DType::F64,
        &s,
        strided_f64,
        strided_bool,
    );

    // Non-contiguous strided I64 view containing > 2^53 integers: same-dtype alias preserves strides,
    // cross-dtype converts in logical row-major order.
    let strided_i64_meta =
        TensorMeta::from_shape_and_strides(vec![2, 3], vec![1, 3], 1, DType::I64, Device::Cpu)
            .unwrap();
    let strided_i64_view = s.tensor_variable_from_storage(
        DenseTensor::from_storage_i64(
            strided_i64_meta,
            vec![
                777,
                (1_i64 << 53) + 1,
                0,
                777,
                i64::MAX,
                (1_i64 << 53) + 3,
                777,
                i64::MIN,
                -5,
            ],
        )
        .unwrap(),
        false,
    );
    let strided_i64_alias = s.tensor_long(strided_i64_view).unwrap();
    assert_eq!(strided_i64_alias, strided_i64_view);
    assert_eq!(s.tensor_stride(strided_i64_alias).unwrap(), vec![1, 3]);
    assert_eq!(
        s.tensor_values_i64(strided_i64_alias).unwrap(),
        vec![
            (1_i64 << 53) + 1,
            i64::MAX,
            i64::MIN,
            0,
            (1_i64 << 53) + 3,
            -5
        ]
    );
    emit_case(
        "strided_i64_same_alias",
        "long",
        DType::I64,
        &s,
        strided_i64_view,
        strided_i64_alias,
    );

    let strided_i64_to_i32 = s.tensor_int(strided_i64_view).unwrap();
    assert_eq!(
        s.tensor_values_i32(strided_i64_to_i32).unwrap(),
        vec![1, -1, 0, 0, 3, -5]
    );
    emit_case(
        "strided_i64_to_i32",
        "int",
        DType::I64,
        &s,
        strided_i64_view,
        strided_i64_to_i32,
    );

    let strided_i64_to_bool = s.tensor_bool(strided_i64_view).unwrap();
    assert_eq!(
        s.tensor_values_bool(strided_i64_to_bool).unwrap(),
        vec![true, true, true, false, true, true]
    );
    emit_case(
        "strided_i64_to_bool",
        "bool",
        DType::I64,
        &s,
        strided_i64_view,
        strided_i64_to_bool,
    );

    // 13. Complex -> Bool truthiness (0+0j false, 0+1j true, 0+NaNj true).
    let c128_src = s.tensor_variable_from_storage(
        DenseTensor::from_contiguous_values_complex128(
            vec![
                Complex128::new(0.0, 0.0),
                Complex128::new(-0.0, -0.0),
                Complex128::new(0.0, 1.0),
                Complex128::new(1.0, 0.0),
                Complex128::new(0.0, f64::NAN),
            ],
            vec![5],
            Device::Cpu,
        )
        .unwrap(),
        false,
    );
    let c128_bool = s.tensor_bool(c128_src).unwrap();
    assert_eq!(
        s.tensor_values_bool(c128_bool).unwrap(),
        vec![false, false, true, true, true]
    );
    emit_case(
        "c128_to_bool",
        "bool",
        DType::Complex128,
        &s,
        c128_src,
        c128_bool,
    );

    let c64_src = s.tensor_variable_from_storage(
        DenseTensor::from_contiguous_values_complex64(
            vec![
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, -2.5),
                Complex64::new(f32::NAN, 0.0),
            ],
            vec![3],
            Device::Cpu,
        )
        .unwrap(),
        false,
    );
    let c64_bool = s.tensor_bool(c64_src).unwrap();
    assert_eq!(
        s.tensor_values_bool(c64_bool).unwrap(),
        vec![false, true, true]
    );
    emit_case(
        "c64_to_bool",
        "bool",
        DType::Complex64,
        &s,
        c64_src,
        c64_bool,
    );

    // 14. Tensor ergonomic wrapper methods match session methods.
    let ctx = TensorContext::new(ExecutionMode::Strict);
    let t = ctx.tensor(vec![-2.9, 0.0, 3.7], vec![3], true).unwrap();
    let t_i32 = t.int().unwrap();
    let t_i64 = t.long().unwrap();
    let t_bool = t.bool().unwrap();
    let t_type_as_i64 = t.type_as(&t_i64).unwrap();
    let t_back_f32 = t_i64.float().unwrap();
    let t_back_f64 = t_i32.double().unwrap();
    assert_eq!(t_i32.values_i32().unwrap(), vec![-2, 0, 3]);
    assert_eq!(t_i64.values_i64().unwrap(), vec![-2, 0, 3]);
    assert_eq!(t_bool.values_bool().unwrap(), vec![true, false, true]);
    assert_eq!(t_type_as_i64.values_i64().unwrap(), vec![-2, 0, 3]);
    assert_eq!(t_back_f32.values_f32().unwrap(), vec![-2.0, 0.0, 3.0]);
    assert_eq!(t_back_f64.values().unwrap(), vec![-2.0, 0.0, 3.0]);
}

#[test]
fn same_dtype_alias_and_noncontiguous_stride_preservation() {
    let mut s = FrankenTorchSession::new(ExecutionMode::Strict);

    // Non-contiguous views for each discrete dtype.
    let i64_meta =
        TensorMeta::from_shape_and_strides(vec![2, 2], vec![1, 2], 1, DType::I64, Device::Cpu)
            .unwrap();
    let i64_tensor = DenseTensor::from_storage_i64(
        i64_meta.clone(),
        vec![99, (1_i64 << 53) + 1, i64::MAX, (1_i64 << 53) + 3, i64::MIN],
    )
    .unwrap();
    let i64_node = s.tensor_variable_from_storage(i64_tensor.clone(), false);

    // Same-dtype conversions must return the exact same node (no copy, strides & offset preserved).
    assert_eq!(s.tensor_to_dtype(i64_node, DType::I64).unwrap(), i64_node);
    assert_eq!(s.tensor_long(i64_node).unwrap(), i64_node);
    let other_i64 = s.tensor_variable_i64(vec![0], vec![1]).unwrap();
    assert_eq!(s.tensor_type_as(i64_node, other_i64).unwrap(), i64_node);

    let snap = s.tensor_snapshot(i64_node).unwrap();
    assert_eq!(snap.meta(), &i64_meta);
    assert!(snap.shares_storage_with(&i64_tensor));
    assert_eq!(
        s.tensor_values_i64(i64_node).unwrap(),
        vec![(1_i64 << 53) + 1, (1_i64 << 53) + 3, i64::MAX, i64::MIN]
    );

    // Same-dtype check for I32 and Bool.
    let i32_node = s.tensor_variable_i32(vec![-1, 2], vec![2]).unwrap();
    assert_eq!(s.tensor_int(i32_node).unwrap(), i32_node);
    assert_eq!(s.tensor_to_dtype(i32_node, DType::I32).unwrap(), i32_node);
    let bool_node = s.tensor_variable_bool(vec![true, false], vec![2]).unwrap();
    assert_eq!(s.tensor_bool(bool_node).unwrap(), bool_node);
    assert_eq!(
        s.tensor_to_dtype(bool_node, DType::Bool).unwrap(),
        bool_node
    );
}

#[test]
fn i64_precision_beyond_f64_2_pow_53_preserved_end_to_end() {
    let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
    let exact_vals = vec![
        (1_i64 << 53) - 1,
        1_i64 << 53,
        (1_i64 << 53) + 1,
        (1_i64 << 53) + 3,
        i64::MAX - 1,
        i64::MAX,
        i64::MIN,
        -(1_i64 << 53) - 1,
    ];
    let x = s
        .tensor_variable_i64(exact_vals.clone(), vec![2, 4])
        .unwrap();

    // Clone & detach preserve exact 64-bit integers.
    let cloned = s.tensor_clone(x, false).unwrap();
    assert_eq!(s.tensor_values_i64(cloned).unwrap(), exact_vals);

    // Transpose (non-contiguous view) -> contiguous preserves exact 64-bit integers.
    let transposed = s.tensor_transpose(x, 0, 1).unwrap();
    assert_eq!(s.tensor_shape(transposed).unwrap(), vec![4, 2]);
    let expected_t = vec![
        exact_vals[0],
        exact_vals[4],
        exact_vals[1],
        exact_vals[5],
        exact_vals[2],
        exact_vals[6],
        exact_vals[3],
        exact_vals[7],
    ];
    assert_eq!(s.tensor_values_i64(transposed).unwrap(), expected_t);

    // index_select with converted I64 index preserves exact > 2^53 payloads.
    let col_idx_raw = s.tensor_variable(vec![2.9, 3.1], vec![2], false).unwrap();
    let col_idx = s.tensor_long(col_idx_raw).unwrap();
    let selected = s.tensor_index_select(x, 1, col_idx).unwrap();
    assert_eq!(s.tensor_dtype(selected).unwrap(), DType::I64);
    assert_eq!(
        s.tensor_values_i64(selected).unwrap(),
        vec![exact_vals[2], exact_vals[3], exact_vals[6], exact_vals[7]]
    );

    // gather with converted I64 index preserves exact > 2^53 payloads.
    let g_idx = s.tensor_variable_i64(vec![2, 0, 3, 1], vec![2, 2]).unwrap();
    let gathered = s.tensor_gather(x, 1, g_idx).unwrap();
    assert_eq!(s.tensor_dtype(gathered).unwrap(), DType::I64);
    assert_eq!(
        s.tensor_values_i64(gathered).unwrap(),
        vec![exact_vals[2], exact_vals[0], exact_vals[7], exact_vals[5]]
    );

    // masked_select with converted Bool mask preserves exact > 2^53 payloads.
    let mask_f = s
        .tensor_variable(
            vec![0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0],
            vec![2, 4],
            false,
        )
        .unwrap();
    let mask = s.tensor_bool(mask_f).unwrap();
    let ms = s.tensor_masked_select(x, mask).unwrap();
    assert_eq!(s.tensor_dtype(ms).unwrap(), DType::I64);
    assert_eq!(
        s.tensor_values_i64(ms).unwrap(),
        vec![exact_vals[2], exact_vals[3], exact_vals[5], exact_vals[6]]
    );

    // where with Bool mask between two I64 tensors preserves exact > 2^53 payloads on both branches.
    let y = s
        .tensor_variable_i64(
            vec![
                i64::MIN + 1,
                i64::MIN + 2,
                i64::MIN + 3,
                i64::MIN + 4,
                i64::MAX - 2,
                i64::MAX - 3,
                i64::MAX - 4,
                i64::MAX - 5,
            ],
            vec![2, 4],
        )
        .unwrap();
    let w = s.tensor_where(mask, x, y).unwrap();
    assert_eq!(s.tensor_dtype(w).unwrap(), DType::I64);
    assert_eq!(
        s.tensor_values_i64(w).unwrap(),
        vec![
            i64::MIN + 1,
            i64::MIN + 2,
            exact_vals[2],
            exact_vals[3],
            i64::MAX - 2,
            exact_vals[5],
            exact_vals[6],
            i64::MAX - 5,
        ]
    );
}

#[test]
fn indexing_workflows_with_converted_integer_tensors() {
    let mut s = FrankenTorchSession::new(ExecutionMode::Strict);

    // Source float tensor with autograd enabled.
    let data = s
        .tensor_variable(vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0], vec![3, 2], true)
        .unwrap();

    // Converted I64 and I32 indices for index_select (torch.index_select requires 0 <= idx < dim).
    let raw_idx = s
        .tensor_variable(vec![2.9, 0.1, 2.2], vec![3], false)
        .unwrap();
    let idx_i64 = s.tensor_long(raw_idx).unwrap();
    let idx_i32 = s.tensor_int(raw_idx).unwrap();
    assert_eq!(s.tensor_values_i64(idx_i64).unwrap(), vec![2, 0, 2]);
    assert_eq!(s.tensor_values_i32(idx_i32).unwrap(), vec![2, 0, 2]);

    // 1. index_select with both I64 and I32 indices + autograd backward.
    let sel_i64 = s.tensor_index_select(data, 0, idx_i64).unwrap();
    let sel_i32 = s.tensor_index_select(data, 0, idx_i32).unwrap();
    assert_eq!(
        s.tensor_values(sel_i64).unwrap(),
        vec![50.0, 60.0, 10.0, 20.0, 50.0, 60.0]
    );
    assert_eq!(
        s.tensor_values(sel_i32).unwrap(),
        vec![50.0, 60.0, 10.0, 20.0, 50.0, 60.0]
    );
    // Also verify no-grad fast path matches and BOTH paths reject negative indices like PyTorch!
    let data_ng = s
        .tensor_variable(vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0], vec![3, 2], false)
        .unwrap();
    let sel_ng = s.tensor_index_select(data_ng, 0, idx_i64).unwrap();
    assert_eq!(
        s.tensor_values(sel_ng).unwrap(),
        vec![50.0, 60.0, 10.0, 20.0, 50.0, 60.0]
    );
    let neg_idx = s.tensor_variable_i64(vec![-1], vec![1]).unwrap();
    assert!(s.tensor_index_select(data, 0, neg_idx).is_err());
    assert!(s.tensor_index_select(data_ng, 0, neg_idx).is_err());

    let loss = s.tensor_sum(sel_i64).unwrap();
    let report = s.tensor_backward(loss).unwrap();
    // Row 0 selected once, row 1 never, row 2 selected twice.
    assert_eq!(
        report.gradient(data).unwrap(),
        &[1.0, 1.0, 0.0, 0.0, 2.0, 2.0]
    );

    // 2. index_select_sparse with converted I64 indices.
    let mut s_sp = FrankenTorchSession::new(ExecutionMode::Strict);
    let table = s_sp
        .tensor_variable(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![3, 2], true)
        .unwrap();
    let sp_idx_raw = s_sp
        .tensor_variable(vec![2.0, 0.0], vec![2], false)
        .unwrap();
    let sp_idx = s_sp.tensor_long(sp_idx_raw).unwrap();
    let sp_out = s_sp.tensor_index_select_sparse(table, 0, sp_idx).unwrap();
    assert_eq!(
        s_sp.tensor_values(sp_out).unwrap(),
        vec![5.0, 6.0, 1.0, 2.0]
    );
    let sp_loss = s_sp.tensor_sum(sp_out).unwrap();
    let sp_rep = s_sp.tensor_backward(sp_loss).unwrap();
    assert!(sp_rep.sparse_gradient(table).is_some());

    // 3. take with 2-D converted I64 index tensor.
    let mut s2 = FrankenTorchSession::new(ExecutionMode::Strict);
    let x = s2
        .tensor_variable(vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0], vec![2, 3], true)
        .unwrap();
    let take_idx_raw = s2
        .tensor_variable(vec![5.0, 0.0, 3.0, 1.0], vec![2, 2], false)
        .unwrap();
    let take_idx = s2.tensor_long(take_idx_raw).unwrap();
    let taken = s2.tensor_take(x, take_idx).unwrap();
    assert_eq!(s2.tensor_shape(taken).unwrap(), vec![2, 2]);
    assert_eq!(
        s2.tensor_values(taken).unwrap(),
        vec![60.0, 10.0, 40.0, 20.0]
    );

    // 4. gather with non-contiguous transposed I64 index tensor.
    let g_idx_base = s2
        .tensor_variable_i64(vec![2, 0, 1, 2], vec![2, 2])
        .unwrap();
    let g_idx_t = s2.tensor_transpose(g_idx_base, 0, 1).unwrap(); // [[2, 1], [0, 2]]
    let gathered = s2.tensor_gather(x, 1, g_idx_t).unwrap();
    assert_eq!(
        s2.tensor_values(gathered).unwrap(),
        vec![30.0, 20.0, 40.0, 60.0]
    );

    // 5. scatter and scatter_add with converted I64 / I32 indices + autograd.
    let base = s2.tensor_variable(vec![0.0; 6], vec![2, 3], true).unwrap();
    let src = s2
        .tensor_variable(vec![5.0, 7.0, 9.0, 11.0], vec![2, 2], true)
        .unwrap();
    let sc_idx_raw = s2
        .tensor_variable(vec![2.0, 0.0, 1.0, 1.0], vec![2, 2], false)
        .unwrap();
    let sc_idx_i64 = s2.tensor_long(sc_idx_raw).unwrap();
    let sc_idx_i32 = s2.tensor_int(sc_idx_i64).unwrap();
    let scattered = s2.tensor_scatter(base, 1, sc_idx_i64, src).unwrap();
    assert_eq!(
        s2.tensor_values(scattered).unwrap(),
        vec![7.0, 0.0, 5.0, 0.0, 11.0, 0.0]
    );
    let scattered_add = s2.tensor_scatter_add(base, 1, sc_idx_i32, src).unwrap();
    assert_eq!(
        s2.tensor_values(scattered_add).unwrap(),
        vec![7.0, 0.0, 5.0, 0.0, 20.0, 0.0]
    );
    let sc_loss = s2.tensor_sum(scattered_add).unwrap();
    let sc_rep = s2.tensor_backward(sc_loss).unwrap();
    assert_eq!(sc_rep.gradient(src).unwrap(), &[1.0, 1.0, 1.0, 1.0]);

    // 6. index_put (1-D overwrite and 2-D multi-index accumulate) with I64 & I32 indices.
    let mut s3 = FrankenTorchSession::new(ExecutionMode::Strict);
    let mat = s3
        .tensor_variable(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![3, 2], false)
        .unwrap();
    let r_idx = s3.tensor_variable_i64(vec![0, 2], vec![2]).unwrap();
    let c_idx = s3.tensor_variable_i32(vec![1, 0], vec![2]).unwrap();
    let put_vals = s3
        .tensor_variable(vec![10.0, 20.0], vec![2], false)
        .unwrap();
    let ip_acc = s3
        .tensor_index_put(mat, &[r_idx, c_idx], put_vals, true)
        .unwrap();
    assert_eq!(
        s3.tensor_values(ip_acc).unwrap(),
        vec![1.0, 12.0, 3.0, 4.0, 25.0, 6.0]
    );

    // 7. put with I32 indices (including negative wrapped flat index).
    let flat_idx = s3.tensor_variable_i32(vec![0, -1], vec![2]).unwrap();
    let put_out = s3.tensor_put(mat, flat_idx, put_vals).unwrap();
    assert_eq!(
        s3.tensor_values(put_out).unwrap(),
        vec![10.0, 2.0, 3.0, 4.0, 5.0, 20.0]
    );

    // 8. index_add, index_copy, index_fill, index_reduce with converted I64/I32 indices.
    let row_idx = s3.tensor_variable_i64(vec![2, 0], vec![2]).unwrap();
    let row_src = s3
        .tensor_variable(vec![10.0, 20.0, 30.0, 40.0], vec![2, 2], false)
        .unwrap();
    let ia = s3.tensor_index_add(mat, 0, row_idx, row_src).unwrap();
    assert_eq!(
        s3.tensor_values(ia).unwrap(),
        vec![31.0, 42.0, 3.0, 4.0, 15.0, 26.0]
    );
    let ic = s3.tensor_index_copy(mat, 0, row_idx, row_src).unwrap();
    assert_eq!(
        s3.tensor_values(ic).unwrap(),
        vec![30.0, 40.0, 3.0, 4.0, 10.0, 20.0]
    );
    let ifill = s3.tensor_index_fill(mat, 0, row_idx, -9.0).unwrap();
    assert_eq!(
        s3.tensor_values(ifill).unwrap(),
        vec![-9.0, -9.0, 3.0, 4.0, -9.0, -9.0]
    );
    let ired = s3
        .tensor_index_reduce(mat, 0, row_idx, row_src, "amax", true)
        .unwrap();
    assert_eq!(
        s3.tensor_values(ired).unwrap(),
        vec![30.0, 40.0, 3.0, 4.0, 10.0, 20.0]
    );

    // 9. one_hot and cross_entropy_loss with converted I64 / I32 tape tensors
    //    (including exact 64-bit ignore_index beyond f64 2^53).
    let oh_idx = s3.tensor_variable_i64(vec![0, 2, 1], vec![3]).unwrap();
    let oh = s3.one_hot(oh_idx, 3).unwrap();
    assert_eq!(s3.tensor_shape(oh).unwrap(), vec![3, 3]);
    assert_eq!(
        s3.tensor_values(oh).unwrap(),
        vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    );
    let big_ignore = (1_i64 << 53) + 1;
    let ce_logits = s3
        .tensor_variable(vec![0.0, 0.0, 10.0, -10.0], vec![2, 2], true)
        .unwrap();
    let ce_targets = s3
        .tensor_variable_i64(vec![1, big_ignore], vec![2])
        .unwrap();
    let ce_loss = s3
        .tensor_cross_entropy_full(ce_logits, ce_targets, None, Some(big_ignore), "mean")
        .unwrap();
    assert!((s3.tensor_values(ce_loss).unwrap()[0] - 2.0_f64.ln()).abs() < 1e-12);
    let ce_rep = s3.tensor_backward(ce_loss).unwrap();
    assert_eq!(ce_rep.gradient(ce_logits).unwrap(), &[0.5, -0.5, 0.0, 0.0]);
}

#[test]
fn masking_workflows_with_converted_bool_tensors() {
    let mut s = FrankenTorchSession::new(ExecutionMode::Strict);

    // Convert numeric scores into a Bool mask via tensor_bool and tensor_type_as.
    let scores = s
        .tensor_variable(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3], true)
        .unwrap();
    let raw_mask = s
        .tensor_variable(vec![0.0, 1.5, -0.0, -2.0, 0.0, f64::NAN], vec![2, 3], false)
        .unwrap();
    let mask = s.tensor_bool(raw_mask).unwrap();
    assert_eq!(s.tensor_dtype(mask).unwrap(), DType::Bool);
    assert_eq!(
        s.tensor_values_bool(mask).unwrap(),
        vec![false, true, false, true, false, true]
    );

    // 1. masked_select with Bool mask + autograd.
    let selected = s.tensor_masked_select(scores, mask).unwrap();
    assert_eq!(s.tensor_dtype(selected).unwrap(), DType::F64);
    assert_eq!(s.tensor_values(selected).unwrap(), vec![2.0, 4.0, 6.0]);
    let sel_loss = s.tensor_sum(selected).unwrap();
    let sel_rep = s.tensor_backward(sel_loss).unwrap();
    assert_eq!(
        sel_rep.gradient(scores).unwrap(),
        &[0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    );

    // 2. masked_select with broadcasted Bool mask on F32.
    let mut s2 = FrankenTorchSession::new(ExecutionMode::Strict);
    let f32_in = s2
        .tensor_variable_f32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3], false)
        .unwrap();
    let bcast_mask = s2
        .tensor_variable_bool(vec![true, false, true], vec![1, 3])
        .unwrap();
    let f32_sel = s2.tensor_masked_select(f32_in, bcast_mask).unwrap();
    assert_eq!(s2.tensor_dtype(f32_sel).unwrap(), DType::F32);
    assert_eq!(
        s2.tensor_values_f32(f32_sel).unwrap(),
        vec![1.0, 3.0, 4.0, 6.0]
    );

    // 3. masked_fill with Bool mask (same-shape and broadcast) on F64 (with autograd), F32, F16, and I64.
    let x_f64 = s2
        .tensor_variable(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3], true)
        .unwrap();
    let filled_f64 = s2.tensor_masked_fill(x_f64, bcast_mask, -100.0).unwrap();
    assert_eq!(s2.tensor_dtype(filled_f64).unwrap(), DType::F64);
    assert_eq!(
        s2.tensor_values(filled_f64).unwrap(),
        vec![-100.0, 2.0, -100.0, -100.0, 5.0, -100.0]
    );
    let fill_loss = s2.tensor_sum(filled_f64).unwrap();
    let fill_rep = s2.tensor_backward(fill_loss).unwrap();
    assert_eq!(
        fill_rep.gradient(x_f64).unwrap(),
        &[0.0, 1.0, 0.0, 0.0, 1.0, 0.0]
    );

    let filled_f32 = s2.tensor_masked_fill(f32_in, bcast_mask, -5.0).unwrap();
    assert_eq!(s2.tensor_dtype(filled_f32).unwrap(), DType::F32);
    assert_eq!(
        s2.tensor_values_f32(filled_f32).unwrap(),
        vec![-5.0, 2.0, -5.0, -5.0, 5.0, -5.0]
    );

    let x_i64 = s2
        .tensor_variable_i64(
            vec![
                (1_i64 << 53) + 1,
                (1_i64 << 53) + 3,
                i64::MAX,
                i64::MIN,
                i64::MAX - 1,
                7,
            ],
            vec![2, 3],
        )
        .unwrap();
    let filled_i64 = s2.tensor_masked_fill(x_i64, bcast_mask, 42.0).unwrap();
    assert_eq!(s2.tensor_dtype(filled_i64).unwrap(), DType::I64);
    assert_eq!(
        s2.tensor_values_i64(filled_i64).unwrap(),
        vec![42, (1_i64 << 53) + 3, 42, 42, i64::MAX - 1, 42]
    );

    // 4. masked_scatter with Bool mask + autograd on both input and source.
    let mut s3 = FrankenTorchSession::new(ExecutionMode::Strict);
    let dst = s3
        .tensor_variable(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2], true)
        .unwrap();
    let src = s3
        .tensor_variable(vec![10.0, 20.0, 30.0], vec![3], true)
        .unwrap();
    let ms_mask = s3
        .tensor_variable_bool(vec![false, true, true, false], vec![2, 2])
        .unwrap();
    let scattered = s3.tensor_masked_scatter(dst, ms_mask, src).unwrap();
    assert_eq!(
        s3.tensor_values(scattered).unwrap(),
        vec![1.0, 10.0, 20.0, 4.0]
    );
    let ms_loss = s3.tensor_sum(scattered).unwrap();
    let ms_rep = s3.tensor_backward(ms_loss).unwrap();
    assert_eq!(ms_rep.gradient(dst).unwrap(), &[1.0, 0.0, 0.0, 1.0]);
    assert_eq!(ms_rep.gradient(src).unwrap(), &[1.0, 1.0, 0.0]);

    // 5. where with Bool condition (same-shape and broadcasted) + autograd.
    let mut s4 = FrankenTorchSession::new(ExecutionMode::Strict);
    let a = s4
        .tensor_variable(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2], true)
        .unwrap();
    let b = s4
        .tensor_variable(vec![10.0, 20.0, 30.0, 40.0], vec![2, 2], true)
        .unwrap();
    let cond = s4
        .tensor_variable_bool(vec![true, false], vec![1, 2])
        .unwrap();
    let w = s4.tensor_where(cond, a, b).unwrap();
    assert_eq!(s4.tensor_values(w).unwrap(), vec![1.0, 20.0, 3.0, 40.0]);
    let w_loss = s4.tensor_sum(w).unwrap();
    let w_rep = s4.tensor_backward(w_loss).unwrap();
    assert_eq!(w_rep.gradient(a).unwrap(), &[1.0, 0.0, 1.0, 0.0]);
    assert_eq!(w_rep.gradient(b).unwrap(), &[0.0, 1.0, 0.0, 1.0]);

    // 6. nonzero, nonzero_as_tuple, count_nonzero on Bool, I32, and I64 (including > 2^53).
    let bool_2d = s4
        .tensor_variable_bool(vec![false, true, true, false, false, true], vec![2, 3])
        .unwrap();
    let nz = s4.tensor_nonzero(bool_2d).unwrap();
    assert_eq!(s4.tensor_shape(nz).unwrap(), vec![3, 2]);
    assert_eq!(
        s4.tensor_values(nz).unwrap(),
        vec![0.0, 1.0, 0.0, 2.0, 1.0, 2.0]
    );
    let nz_tuple = s4.tensor_nonzero_as_tuple(bool_2d).unwrap();
    assert_eq!(nz_tuple.len(), 2);
    assert_eq!(s4.tensor_values(nz_tuple[0]).unwrap(), vec![0.0, 0.0, 1.0]);
    assert_eq!(s4.tensor_values(nz_tuple[1]).unwrap(), vec![1.0, 2.0, 2.0]);
    let cnz = s4.tensor_count_nonzero(bool_2d).unwrap();
    assert_eq!(s4.tensor_values(cnz).unwrap(), vec![3.0]);

    let i64_nz_in = s4
        .tensor_variable_i64(vec![0, (1_i64 << 53) + 1, 0, i64::MIN], vec![4])
        .unwrap();
    let i64_nz = s4.tensor_nonzero(i64_nz_in).unwrap();
    assert_eq!(s4.tensor_values(i64_nz).unwrap(), vec![1.0, 3.0]);
    let i64_cnz = s4.tensor_count_nonzero(i64_nz_in).unwrap();
    assert_eq!(s4.tensor_values(i64_cnz).unwrap(), vec![2.0]);
}

#[test]
fn autograd_boundary_gradients_cannot_cross_discrete_casts() {
    // 1. Every round-trip float -> discrete -> float detaches cleanly from upstream leaf.
    for (discrete_dt, float_dt) in [
        (DType::I32, DType::F64),
        (DType::I32, DType::F32),
        (DType::I64, DType::F64),
        (DType::I64, DType::F32),
        (DType::I64, DType::F16),
        (DType::I64, DType::BF16),
        (DType::Bool, DType::F64),
        (DType::Bool, DType::F32),
    ] {
        let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = s
            .tensor_variable(vec![1.5, -2.5, 3.5], vec![3], true)
            .unwrap();
        let discrete = s.tensor_to_dtype(x, discrete_dt).unwrap();
        assert!(!s.tensor_requires_grad(discrete).unwrap());
        assert!(s.tensor_is_leaf(discrete).unwrap());
        assert!(s.tensor_grad_fn(discrete).unwrap().is_none());

        let round_tripped = s.tensor_to_dtype(discrete, float_dt).unwrap();
        assert!(
            !s.tensor_requires_grad(round_tripped).unwrap(),
            "round-trip {discrete_dt:?} -> {float_dt:?} must remain detached"
        );
        assert!(s.tensor_grad_fn(round_tripped).unwrap().is_none());

        // Direct backward on the round-tripped tensor must fail with TensorRootDoesNotRequireGrad.
        let rt_f64 = s.tensor_to_dtype(round_tripped, DType::F64).unwrap();
        let rt_sum = s.tensor_sum(rt_f64).unwrap();
        assert!(matches!(
            s.tensor_backward(rt_sum),
            Err(AutogradError::TensorRootDoesNotRequireGrad { .. })
        ));

        // Combine with a differentiable weight `w`: `w` receives exact gradient while `x` gets None.
        let w = s
            .tensor_variable(vec![2.0, 3.0, 4.0], vec![3], true)
            .unwrap();
        let prod = s.tensor_mul(rt_f64, w).unwrap();
        let loss = s.tensor_sum(prod).unwrap();
        let report = s.tensor_backward(loss).unwrap();
        assert_eq!(
            report.gradient(w).unwrap(),
            s.tensor_values(rt_f64).unwrap().as_slice()
        );
        assert!(
            report.gradient(x).is_none(),
            "gradients must NOT cross {discrete_dt:?} -> {float_dt:?}"
        );
    }

    // 2. Converted Bool mask from a requires_grad leaf in `where` / `masked_fill`:
    //    gradients flow to value branches but NEVER to the condition leaf.
    let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
    let cond_leaf = s
        .tensor_variable(vec![1.0, 0.0, -2.0], vec![3], true)
        .unwrap();
    let y = s
        .tensor_variable(vec![10.0, 20.0, 30.0], vec![3], true)
        .unwrap();
    let z = s
        .tensor_variable(vec![100.0, 200.0, 300.0], vec![3], true)
        .unwrap();
    let mask = s.tensor_bool(cond_leaf).unwrap();
    let w = s.tensor_where(mask, y, z).unwrap();
    let loss = s.tensor_sum(w).unwrap();
    let rep = s.tensor_backward(loss).unwrap();
    assert_eq!(rep.gradient(y).unwrap(), &[1.0, 0.0, 1.0]);
    assert_eq!(rep.gradient(z).unwrap(), &[0.0, 1.0, 0.0]);
    assert!(rep.gradient(cond_leaf).is_none());

    // 3. Converted I64 index from a requires_grad leaf in `index_select`:
    //    gradients flow to indexed values but NEVER to the index leaf.
    let mut s2 = FrankenTorchSession::new(ExecutionMode::Strict);
    let idx_leaf = s2.tensor_variable(vec![2.0, 0.0], vec![2], true).unwrap();
    let vals = s2
        .tensor_variable(vec![10.0, 20.0, 30.0], vec![3], true)
        .unwrap();
    let idx = s2.tensor_long(idx_leaf).unwrap();
    let sel = s2.tensor_index_select(vals, 0, idx).unwrap();
    let loss2 = s2.tensor_sum(sel).unwrap();
    let rep2 = s2.tensor_backward(loss2).unwrap();
    assert_eq!(rep2.gradient(vals).unwrap(), &[1.0, 0.0, 1.0]);
    assert!(rep2.gradient(idx_leaf).is_none());
}

#[test]
fn invalid_conversions_and_discrete_misuse_errors() {
    let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
    let f = s
        .tensor_variable(vec![1.0, 2.0, 3.0], vec![3], false)
        .unwrap();
    let i32_t = s.tensor_int(f).unwrap();
    let i64_t = s.tensor_long(f).unwrap();
    let bool_t = s.tensor_bool(f).unwrap();

    // 1. Enabling requires_grad on discrete tensors fails explicitly with TensorRequiresGradNonFloating.
    for (node, expected_dt) in [
        (i32_t, DType::I32),
        (i64_t, DType::I64),
        (bool_t, DType::Bool),
    ] {
        assert!(matches!(
            s.tensor_requires_grad_(node, true),
            Err(AutogradError::TensorRequiresGradNonFloating { dtype, .. }) if dtype == expected_dt
        ));
    }

    // 2. Unsupported bare to_dtype targets remain explicit UnsupportedDType errors.
    for unsupported in [
        DType::QInt8,
        DType::QUInt8,
        DType::Complex64,
        DType::Complex128,
    ] {
        assert!(matches!(
            s.tensor_to_dtype(f, unsupported),
            Err(AutogradError::DenseTensor(DenseTensorError::UnsupportedDType(dt))) if dt == unsupported
        ));
    }

    // 3. Complex -> I32 / I64 is explicitly rejected (while Complex -> Bool succeeds).
    let c128 = s.tensor_variable_from_storage(
        DenseTensor::from_contiguous_values_complex128(
            vec![Complex128::new(1.0, 2.0)],
            vec![1],
            Device::Cpu,
        )
        .unwrap(),
        false,
    );
    assert!(matches!(
        s.tensor_int(c128),
        Err(AutogradError::DenseTensor(
            DenseTensorError::UnsupportedDType(DType::Complex128)
        ))
    ));
    assert!(matches!(
        s.tensor_long(c128),
        Err(AutogradError::DenseTensor(
            DenseTensorError::UnsupportedDType(DType::Complex128)
        ))
    ));
    let c128_as_bool = s.tensor_bool(c128).unwrap();
    assert_eq!(s.tensor_values_bool(c128_as_bool).unwrap(), vec![true]);

    // 4. Passing a Bool tensor as an index tensor fails explicitly across indexing ops.
    assert!(s.tensor_index_select(f, 0, bool_t).is_err());
    assert!(s.tensor_gather(f, 0, bool_t).is_err());
    assert!(s.tensor_scatter(f, 0, bool_t, f).is_err());
    assert!(s.tensor_put(f, bool_t, f).is_err());
    assert!(s.tensor_index_add(f, 0, bool_t, f).is_err());

    // 5. Out-of-bounds integer indices (including > 2^53 and i64::MAX) fail explicitly.
    for bad_idx_vals in [
        vec![3_i64],
        vec![-4_i64],
        vec![(1_i64 << 53) + 1],
        vec![i64::MAX],
        vec![i64::MIN],
    ] {
        let bad_idx = s.tensor_variable_i64(bad_idx_vals, vec![1]).unwrap();
        assert!(s.tensor_index_select(f, 0, bad_idx).is_err());
        assert!(s.tensor_gather(f, 0, bad_idx).is_err());
    }

    // 6. Floating-point arithmetic and scalar item() on discrete tensors fail explicitly.
    assert!(s.tensor_add(i64_t, i64_t).is_err());
    assert!(s.tensor_mul_scalar(i32_t, 2.0).is_err());
    let scalar_i64 = s.tensor_variable_i64(vec![42], vec![]).unwrap();
    assert!(matches!(
        s.tensor_item(scalar_i64),
        Err(AutogradError::DenseTensor(
            DenseTensorError::UnsupportedDType(DType::I64)
        ))
    ));

    // 7. DenseTensor::from_typed_storage rejects dtype/storage mismatches cleanly.
    let bad_meta = TensorMeta::from_shape(vec![2], DType::I64, Device::Cpu);
    assert!(matches!(
        DenseTensor::from_typed_storage(bad_meta, TensorStorage::I32(Arc::new(vec![1, 2]))),
        Err(DenseTensorError::UnsupportedDType(DType::I64))
    ));
}
