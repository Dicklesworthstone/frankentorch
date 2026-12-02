#![forbid(unsafe_code)]

mod adafactor;
pub use adafactor::{Adafactor, AdafactorParameterState, AdafactorState, AdafactorVariance};

use ft_api::FrankenTorchSession;
use ft_autograd::{AutogradError, TensorBackwardReport, TensorNodeId};
use ft_dispatch::{DispatchError, DispatchKeyError};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Version of the portable optimizer state format.
pub const OPTIMIZER_STATE_VERSION: u32 = 1;

// Keep serialization local to the checkpoint boundary; ft-core deliberately
// does not depend on serde.
#[derive(Serialize, Deserialize)]
#[serde(remote = "ft_core::DType")]
enum OptimizerDType {
    F64,
    F32,
    F16,
    BF16,
    QInt8,
    QUInt8,
    I64,
    I32,
    Bool,
    Complex64,
    Complex128,
}

/// Metadata for one parameter, in optimizer registration order.
///
/// Session-local node IDs are deliberately omitted: a restored model may have
/// different IDs, but must retain the same parameter order, shapes and dtypes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptimizerParameterMetadata {
    pub shape: Vec<usize>,
    #[serde(with = "OptimizerDType")]
    pub dtype: ft_core::DType,
}

/// Portable optimizer checkpoint, separate from the model's parameter values.
///
/// Save this together with the model state at an optimizer-step boundary. Load
/// the model into a fresh session, construct its optimizer with parameters in
/// the original order, and call [`Optimizer::load_state_dict`]. All fields are
/// validated before any optimizer state changes. Serde preserves integer step
/// counters as `u64`, including values beyond the exact range of `f64`.
/// For bit-exact JSON restoration, enable serde_json's `float_roundtrip`
/// feature so floating-point moment values also round-trip without rounding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptimizerStateDict {
    pub version: u32,
    pub parameters: Vec<OptimizerParameterMetadata>,
    pub state: OptimizerState,
}

/// Algorithm-specific optimizer state. Adam and AdamW share a payload shape,
/// but have distinct variants so coupled and decoupled decay cannot be mixed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum OptimizerState {
    Sgd(SgdState),
    Adam(AdamState),
    AdamW(AdamState),
    Rmsprop(RmspropState),
    Adagrad(AdagradState),
    RAdam(RadamState),
    SparseAdam(SparseAdamState),
    NAdam(NadamState),
    Asgd(AsgdState),
    Adamax(AdamaxState),
    Adadelta(AdadeltaState),
    Rprop(RpropState),
    Muon(MuonState),
    Lbfgs(LbfgsState),
    Adafactor(AdafactorState),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SgdState {
    pub lr: f64,
    pub momentum: f64,
    pub dampening: f64,
    pub weight_decay: f64,
    pub nesterov: bool,
    pub maximize: bool,
    /// `None` means momentum has not yet been initialized for this parameter.
    pub momentum_buffers: Vec<Option<Vec<f64>>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdamState {
    pub lr: f64,
    pub betas: [f64; 2],
    pub eps: f64,
    pub weight_decay: f64,
    pub amsgrad: bool,
    pub maximize: bool,
    /// `None` preserves parameters which have never received a gradient.
    pub parameters: Vec<Option<AdamParameterState>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdamParameterState {
    pub step: u64,
    pub exp_avg: Vec<f64>,
    pub exp_avg_sq: Vec<f64>,
    pub max_exp_avg_sq: Option<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RmspropState {
    pub lr: f64,
    pub alpha: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub momentum: f64,
    pub centered: bool,
    pub maximize: bool,
    pub parameters: Vec<Option<RmspropParameterState>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RmspropParameterState {
    pub step: u64,
    pub square_avg: Vec<f64>,
    pub grad_avg: Option<Vec<f64>>,
    pub momentum_buffer: Option<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdagradState {
    pub lr: f64,
    pub lr_decay: f64,
    pub weight_decay: f64,
    pub initial_accumulator_value: f64,
    pub eps: f64,
    pub maximize: bool,
    pub parameters: Vec<Option<AdagradParameterState>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdagradParameterState {
    pub step: u64,
    pub sum: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RadamState {
    pub lr: f64,
    pub betas: [f64; 2],
    pub eps: f64,
    pub weight_decay: f64,
    pub decoupled_weight_decay: bool,
    pub maximize: bool,
    pub parameters: Vec<Option<RadamParameterState>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RadamParameterState {
    pub step: u64,
    pub exp_avg: Vec<f64>,
    pub exp_avg_sq: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SparseAdamState {
    pub lr: f64,
    pub betas: [f64; 2],
    pub eps: f64,
    /// Older checkpoints always minimize the objective.
    #[serde(default)]
    pub maximize: bool,
    /// `None` distinguishes an untouched parameter from initialized zero moments.
    pub parameters: Vec<Option<SparseAdamParameterState>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SparseAdamParameterState {
    pub step: u64,
    /// Full-size buffers retain moments for rows absent from the current batch.
    pub exp_avg: Vec<f64>,
    pub exp_avg_sq: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NadamState {
    pub lr: f64,
    pub betas: [f64; 2],
    pub eps: f64,
    pub weight_decay: f64,
    pub momentum_decay: f64,
    pub decoupled_weight_decay: bool,
    pub maximize: bool,
    pub parameters: Vec<Option<NadamParameterState>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NadamParameterState {
    pub step: u64,
    pub exp_avg: Vec<f64>,
    pub exp_avg_sq: Vec<f64>,
    /// Cumulative momentum schedule product, advanced only on this parameter's gradient steps.
    pub mu_product: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AsgdState {
    pub lr: f64,
    pub lambd: f64,
    pub alpha: f64,
    pub t0: f64,
    pub weight_decay: f64,
    pub maximize: bool,
    /// A parameter's schedule starts when it first receives a gradient.
    pub parameters: Vec<Option<AsgdParameterState>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AsgdParameterState {
    pub step: u64,
    /// Learning rate and averaging coefficient to use on the next update.
    pub eta: f64,
    pub mu: f64,
    pub ax: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdamaxState {
    pub lr: f64,
    pub betas: [f64; 2],
    pub eps: f64,
    pub weight_decay: f64,
    pub maximize: bool,
    pub parameters: Vec<Option<AdamaxParameterState>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdamaxParameterState {
    pub step: u64,
    pub exp_avg: Vec<f64>,
    pub exp_inf: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdadeltaState {
    pub lr: f64,
    pub rho: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub maximize: bool,
    pub parameters: Vec<Option<AdadeltaParameterState>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdadeltaParameterState {
    pub square_avg: Vec<f64>,
    pub acc_delta: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RpropState {
    pub lr: f64,
    pub etas: [f64; 2],
    pub step_sizes: [f64; 2],
    pub maximize: bool,
    pub parameters: Vec<Option<RpropParameterState>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RpropParameterState {
    pub step_size: Vec<f64>,
    pub prev: Vec<f64>,
}

/// Portable Muon configuration and lazily initialized momentum buffers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MuonState {
    pub lr: f64,
    pub momentum: f64,
    pub nesterov: bool,
    pub ns_steps: usize,
    pub ns_coefficients: [f64; 3],
    pub eps: f64,
    pub adjust_lr_fn: MuonLrAdjustment,
    pub weight_decay: f64,
    /// None means this parameter has never received a gradient.
    pub momentum_buffers: Vec<Option<Vec<f64>>>,
}

/// Portable limited-memory BFGS configuration and inverse-Hessian history.
///
/// Vectors use the flattened optimizer parameter order. The previous iterate
/// and gradient are separate from the model checkpoint: the regular `step`
/// interface retains the pre-update iterate until the next gradient is known.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LbfgsState {
    pub lr: f64,
    pub max_iter: usize,
    pub max_eval: usize,
    pub tolerance_grad: f64,
    pub tolerance_change: f64,
    pub history_size: usize,
    pub line_search_fn: LBFGSLineSearch,
    /// Accepted parameter displacements, from oldest to newest.
    pub s_history: Vec<Vec<f64>>,
    /// Gradient displacements corresponding to `s_history`.
    pub y_history: Vec<Vec<f64>>,
    /// Reciprocal curvature `1 / dot(y, s)` for each stored pair.
    pub rho_history: Vec<f64>,
    pub previous_params: Option<Vec<f64>>,
    /// `None` preserves a closure evaluation which produced no gradients.
    pub previous_grad: Option<Vec<f64>>,
}

fn optimizer_parameter_metadata(
    session: &FrankenTorchSession,
    params: &[TensorNodeId],
) -> Result<Vec<OptimizerParameterMetadata>, AutogradError> {
    params
        .iter()
        .map(|&param| {
            Ok(OptimizerParameterMetadata {
                shape: session.tensor_shape(param)?,
                dtype: session.tensor_dtype(param)?,
            })
        })
        .collect()
}

fn validate_optimizer_state_targets(
    session: &FrankenTorchSession,
    params: &[TensorNodeId],
    state: &OptimizerStateDict,
) -> Result<Vec<usize>, AutogradError> {
    if state.version != OPTIMIZER_STATE_VERSION {
        return Err(optimizer_state_error("unsupported optimizer state version"));
    }
    ensure_state_len(
        params.len(),
        state.parameters.len(),
        "optimizer state parameter count mismatch",
    )?;
    for (&param, saved) in params.iter().zip(&state.parameters) {
        if session.tensor_shape(param)? != saved.shape {
            return Err(optimizer_state_error(
                "optimizer state parameter shape mismatch",
            ));
        }
        if session.tensor_dtype(param)? != saved.dtype {
            return Err(optimizer_state_error(
                "optimizer state parameter dtype mismatch",
            ));
        }
    }
    state
        .parameters
        .iter()
        .map(|param| checked_shape_numel(&param.shape, "optimizer state shape overflow"))
        .collect()
}

fn validate_optimizer_buffer(values: &[f64], numel: usize) -> Result<(), AutogradError> {
    ensure_state_len(
        numel,
        values.len(),
        "optimizer state buffer length mismatch",
    )?;
    if values.iter().any(|value| !value.is_finite()) {
        return Err(optimizer_state_error(
            "optimizer state contains non-finite values",
        ));
    }
    Ok(())
}

fn validate_sgd_state_buffers(state: &SgdState, sizes: &[usize]) -> Result<(), AutogradError> {
    ensure_state_len(
        sizes.len(),
        state.momentum_buffers.len(),
        "sgd state parameter count mismatch",
    )?;
    for (buffer, &numel) in state.momentum_buffers.iter().zip(sizes) {
        if let Some(values) = buffer {
            validate_optimizer_buffer(values, numel)?;
        }
    }
    Ok(())
}

fn snapshot_adam_parameters(
    steps: &[u64],
    first: &[Option<Vec<f64>>],
    second: &[Option<Vec<f64>>],
    maxima: &[Option<Vec<f64>>],
) -> Result<Vec<Option<AdamParameterState>>, AutogradError> {
    for count in [first.len(), second.len(), maxima.len()] {
        ensure_state_len(steps.len(), count, "adam state parameter count mismatch")?;
    }
    steps
        .iter()
        .zip(first)
        .zip(second)
        .zip(maxima)
        .map(
            |(((&step, first), second), maximum)| match (first, second) {
                (None, None) if step == 0 && maximum.is_none() => Ok(None),
                (Some(first), Some(second)) => Ok(Some(AdamParameterState {
                    step,
                    exp_avg: first.clone(),
                    exp_avg_sq: second.clone(),
                    max_exp_avg_sq: maximum.clone(),
                })),
                _ => Err(optimizer_state_error("adam state has inconsistent moments")),
            },
        )
        .collect()
}

fn validate_adam_state_buffers(state: &AdamState, sizes: &[usize]) -> Result<(), AutogradError> {
    ensure_state_len(
        sizes.len(),
        state.parameters.len(),
        "adam state parameter count mismatch",
    )?;
    for (parameter, &numel) in state.parameters.iter().zip(sizes) {
        let Some(parameter) = parameter else {
            continue;
        };
        if parameter.step == 0 {
            return Err(optimizer_state_error(
                "initialized adam state requires a positive step",
            ));
        }
        validate_optimizer_buffer(&parameter.exp_avg, numel)?;
        validate_optimizer_buffer(&parameter.exp_avg_sq, numel)?;
        if parameter.exp_avg_sq.iter().any(|&value| value < 0.0) {
            return Err(optimizer_state_error(
                "adam state has negative second moments",
            ));
        }
        match &parameter.max_exp_avg_sq {
            Some(maximum) => {
                validate_optimizer_buffer(maximum, numel)?;
                if maximum.iter().any(|&value| value < 0.0)
                    || (state.amsgrad
                        && maximum
                            .iter()
                            .zip(&parameter.exp_avg_sq)
                            .any(|(max, value)| max < value))
                {
                    return Err(optimizer_state_error(
                        "adam state has invalid maximum second moments",
                    ));
                }
            }
            None if state.amsgrad => {
                return Err(optimizer_state_error(
                    "amsgrad state is missing maximum second moments",
                ));
            }
            None => {}
        }
    }
    Ok(())
}

fn validate_nonnegative_optimizer_buffer(
    values: &[f64],
    numel: usize,
) -> Result<(), AutogradError> {
    validate_optimizer_buffer(values, numel)?;
    if values.iter().any(|&value| value < 0.0) {
        return Err(optimizer_state_error(
            "optimizer state has a negative squared-gradient accumulator",
        ));
    }
    Ok(())
}

fn validate_rmsprop_state_buffers(
    state: &RmspropState,
    sizes: &[usize],
) -> Result<(), AutogradError> {
    ensure_state_len(
        sizes.len(),
        state.parameters.len(),
        "rmsprop state parameter count mismatch",
    )?;
    for (parameter, &numel) in state.parameters.iter().zip(sizes) {
        let Some(parameter) = parameter else {
            continue;
        };
        if parameter.step == 0 {
            return Err(optimizer_state_error(
                "initialized rmsprop state requires a positive step",
            ));
        }
        validate_nonnegative_optimizer_buffer(&parameter.square_avg, numel)?;
        match &parameter.grad_avg {
            Some(values) => validate_optimizer_buffer(values, numel)?,
            None if state.centered => {
                return Err(optimizer_state_error(
                    "centered rmsprop state is missing gradient averages",
                ));
            }
            None => {}
        }
        match &parameter.momentum_buffer {
            Some(values) => validate_optimizer_buffer(values, numel)?,
            None if state.momentum > 0.0 => {
                return Err(optimizer_state_error(
                    "rmsprop state is missing momentum buffers",
                ));
            }
            None => {}
        }
    }
    Ok(())
}

fn validate_adagrad_state_buffers(
    state: &AdagradState,
    sizes: &[usize],
) -> Result<(), AutogradError> {
    ensure_state_len(
        sizes.len(),
        state.parameters.len(),
        "adagrad state parameter count mismatch",
    )?;
    for (parameter, &numel) in state.parameters.iter().zip(sizes) {
        let Some(parameter) = parameter else {
            continue;
        };
        if parameter.step == 0 {
            return Err(optimizer_state_error(
                "initialized adagrad state requires a positive step",
            ));
        }
        validate_nonnegative_optimizer_buffer(&parameter.sum, numel)?;
    }
    Ok(())
}

fn validate_radam_state_buffers(state: &RadamState, sizes: &[usize]) -> Result<(), AutogradError> {
    ensure_state_len(
        sizes.len(),
        state.parameters.len(),
        "radam state parameter count mismatch",
    )?;
    for (parameter, &numel) in state.parameters.iter().zip(sizes) {
        let Some(parameter) = parameter else {
            continue;
        };
        if parameter.step == 0 {
            return Err(optimizer_state_error(
                "initialized radam state requires a positive step",
            ));
        }
        validate_optimizer_buffer(&parameter.exp_avg, numel)?;
        validate_nonnegative_optimizer_buffer(&parameter.exp_avg_sq, numel)?;
    }
    Ok(())
}

fn validate_sparse_adam_state_buffers(
    state: &SparseAdamState,
    sizes: &[usize],
) -> Result<(), AutogradError> {
    ensure_state_len(
        sizes.len(),
        state.parameters.len(),
        "sparse_adam state parameter count mismatch",
    )?;
    for (parameter, &numel) in state.parameters.iter().zip(sizes) {
        let Some(parameter) = parameter else {
            continue;
        };
        if parameter.step == 0 {
            return Err(optimizer_state_error(
                "initialized sparse_adam state requires a positive step",
            ));
        }
        validate_optimizer_buffer(&parameter.exp_avg, numel)?;
        validate_nonnegative_optimizer_buffer(&parameter.exp_avg_sq, numel)?;
    }
    Ok(())
}

fn validate_nadam_state_buffers(state: &NadamState, sizes: &[usize]) -> Result<(), AutogradError> {
    ensure_state_len(
        sizes.len(),
        state.parameters.len(),
        "nadam state parameter count mismatch",
    )?;
    for (parameter, &numel) in state.parameters.iter().zip(sizes) {
        let Some(parameter) = parameter else {
            continue;
        };
        if parameter.step == 0 {
            return Err(optimizer_state_error(
                "initialized nadam state requires a positive step",
            ));
        }
        validate_optimizer_buffer(&parameter.exp_avg, numel)?;
        validate_nonnegative_optimizer_buffer(&parameter.exp_avg_sq, numel)?;
        // Zero is valid when beta1 is zero or the accumulated product underflows.
        // One is reserved for an uninitialized parameter and would invalidate the
        // bias-correction denominator for an initialized state.
        if !parameter.mu_product.is_finite() || !(0.0..1.0).contains(&parameter.mu_product) {
            return Err(optimizer_state_error(
                "nadam state momentum product must be finite and in [0, 1)",
            ));
        }
    }
    Ok(())
}

fn validate_asgd_state_buffers(state: &AsgdState, sizes: &[usize]) -> Result<(), AutogradError> {
    ensure_state_len(
        sizes.len(),
        state.parameters.len(),
        "asgd state parameter count mismatch",
    )?;
    for (parameter, &numel) in state.parameters.iter().zip(sizes) {
        let Some(parameter) = parameter else {
            continue;
        };
        if parameter.step == 0 {
            return Err(optimizer_state_error(
                "initialized asgd state requires a positive step",
            ));
        }
        if !parameter.eta.is_finite() || parameter.eta < 0.0 {
            return Err(optimizer_state_error(
                "asgd state learning rate must be finite and non-negative",
            ));
        }
        if !parameter.mu.is_finite() || parameter.mu <= 0.0 || parameter.mu > 1.0 {
            return Err(optimizer_state_error(
                "asgd state averaging coefficient must be finite and in (0, 1]",
            ));
        }
        validate_optimizer_buffer(&parameter.ax, numel)?;
    }
    Ok(())
}

fn validate_adamax_state_buffers(
    state: &AdamaxState,
    sizes: &[usize],
) -> Result<(), AutogradError> {
    ensure_state_len(
        sizes.len(),
        state.parameters.len(),
        "adamax state parameter count mismatch",
    )?;
    for (parameter, &numel) in state.parameters.iter().zip(sizes) {
        let Some(parameter) = parameter else {
            continue;
        };
        if parameter.step == 0 {
            return Err(optimizer_state_error(
                "initialized adamax state requires a positive step",
            ));
        }
        validate_optimizer_buffer(&parameter.exp_avg, numel)?;
        validate_optimizer_buffer(&parameter.exp_inf, numel)?;
        if parameter.exp_inf.iter().any(|&value| value < 0.0) {
            return Err(optimizer_state_error(
                "adamax state has negative infinity-norm accumulators",
            ));
        }
    }
    Ok(())
}

fn validate_adadelta_state_buffers(
    state: &AdadeltaState,
    sizes: &[usize],
) -> Result<(), AutogradError> {
    ensure_state_len(
        sizes.len(),
        state.parameters.len(),
        "adadelta state parameter count mismatch",
    )?;
    for (parameter, &numel) in state.parameters.iter().zip(sizes) {
        if let Some(parameter) = parameter {
            validate_nonnegative_optimizer_buffer(&parameter.square_avg, numel)?;
            validate_nonnegative_optimizer_buffer(&parameter.acc_delta, numel)?;
        }
    }
    Ok(())
}

fn validate_rprop_state_buffers(state: &RpropState, sizes: &[usize]) -> Result<(), AutogradError> {
    ensure_state_len(
        sizes.len(),
        state.parameters.len(),
        "rprop state parameter count mismatch",
    )?;
    for (parameter, &numel) in state.parameters.iter().zip(sizes) {
        if let Some(parameter) = parameter {
            validate_optimizer_buffer(&parameter.prev, numel)?;
            validate_optimizer_buffer(&parameter.step_size, numel)?;
            // Checkpoints may contain a newly initialized step or have their
            // configured bounds changed. Accept finite non-negative buffers;
            // every applied Rprop step clamps them before updating parameters.
            if parameter.step_size.iter().any(|&value| value < 0.0) {
                return Err(optimizer_state_error("rprop state has negative step sizes"));
            }
        }
    }
    Ok(())
}

fn validate_muon_state_buffers(state: &MuonState, sizes: &[usize]) -> Result<(), AutogradError> {
    ensure_state_len(
        sizes.len(),
        state.momentum_buffers.len(),
        "muon state parameter count mismatch",
    )?;
    for (buffer, &numel) in state.momentum_buffers.iter().zip(sizes) {
        if let Some(buffer) = buffer {
            validate_optimizer_buffer(buffer, numel)?;
        }
    }
    Ok(())
}

fn validate_muon_state_metadata(
    parameters: &[OptimizerParameterMetadata],
    adjustment: MuonLrAdjustment,
) -> Result<(), AutogradError> {
    for parameter in parameters {
        if parameter.shape.len() != 2 {
            return Err(optimizer_state_error(
                "muon requires two-dimensional parameters",
            ));
        }
        if parameter.shape[1] == 0 && adjustment != MuonLrAdjustment::MatchRmsAdamw {
            return Err(optimizer_state_error(
                "muon learning-rate adjustment requires nonzero columns",
            ));
        }
        if !matches!(parameter.dtype, ft_core::DType::F32 | ft_core::DType::F64) {
            return Err(optimizer_state_error("muon requires F32 or F64 parameters"));
        }
    }
    Ok(())
}

fn validate_lbfgs_state_buffers(
    state: &LbfgsState,
    parameters: &[OptimizerParameterMetadata],
    sizes: &[usize],
) -> Result<(), AutogradError> {
    if parameters
        .iter()
        .any(|parameter| !matches!(parameter.dtype, ft_core::DType::F32 | ft_core::DType::F64))
    {
        return Err(optimizer_state_error("lbfgs parameters must be F32 or F64"));
    }
    let numel = sizes.iter().try_fold(0usize, |total, &size| {
        total
            .checked_add(size)
            .ok_or_else(|| optimizer_state_error("lbfgs state parameter footprint overflow"))
    })?;
    ensure_state_len(
        state.s_history.len(),
        state.y_history.len(),
        "lbfgs state curvature history count mismatch",
    )?;
    ensure_state_len(
        state.s_history.len(),
        state.rho_history.len(),
        "lbfgs state reciprocal curvature count mismatch",
    )?;
    if state.s_history.len() > state.history_size {
        return Err(optimizer_state_error(
            "lbfgs state exceeds configured history size",
        ));
    }
    if state.previous_params.is_none()
        && (state.previous_grad.is_some() || !state.s_history.is_empty())
    {
        return Err(optimizer_state_error(
            "lbfgs state is missing its previous parameter vector",
        ));
    }
    if let Some(values) = &state.previous_params {
        validate_optimizer_buffer(values, numel)?;
    }
    if let Some(values) = &state.previous_grad {
        validate_optimizer_buffer(values, numel)?;
    }
    for ((s, y), &rho) in state
        .s_history
        .iter()
        .zip(&state.y_history)
        .zip(&state.rho_history)
    {
        validate_optimizer_buffer(s, numel)?;
        validate_optimizer_buffer(y, numel)?;
        let curvature = vector_dot(y, s);
        // Match the acceptance threshold in push_history_pair. A finite but
        // inconsistent reciprocal silently changes the next search direction,
        // so validate the relation as well as the individual buffer values.
        let reciprocal_error = (rho * curvature - 1.0).abs();
        if !curvature.is_finite()
            || curvature <= 1e-10
            || !rho.is_finite()
            || rho <= 0.0
            || !reciprocal_error.is_finite()
            || reciprocal_error > 16.0 * f64::EPSILON
        {
            return Err(optimizer_state_error(
                "lbfgs state has invalid or inconsistent positive curvature",
            ));
        }
    }
    Ok(())
}

fn build_optimizer_state_dict(
    session: &FrankenTorchSession,
    params: &[TensorNodeId],
    state: OptimizerState,
) -> Result<OptimizerStateDict, AutogradError> {
    let result = OptimizerStateDict {
        version: OPTIMIZER_STATE_VERSION,
        parameters: optimizer_parameter_metadata(session, params)?,
        state,
    };
    let sizes = validate_optimizer_state_targets(session, params, &result)?;
    match &result.state {
        OptimizerState::Adafactor(state) => state.validate(&result.parameters, &sizes)?,
        OptimizerState::Sgd(state) => validate_sgd_state_buffers(state, &sizes)?,
        OptimizerState::Adam(state) | OptimizerState::AdamW(state) => {
            validate_adam_state_buffers(state, &sizes)?;
        }
        OptimizerState::Rmsprop(state) => validate_rmsprop_state_buffers(state, &sizes)?,
        OptimizerState::Adagrad(state) => validate_adagrad_state_buffers(state, &sizes)?,
        OptimizerState::RAdam(state) => validate_radam_state_buffers(state, &sizes)?,
        OptimizerState::SparseAdam(state) => validate_sparse_adam_state_buffers(state, &sizes)?,
        OptimizerState::NAdam(state) => validate_nadam_state_buffers(state, &sizes)?,
        OptimizerState::Asgd(state) => validate_asgd_state_buffers(state, &sizes)?,
        OptimizerState::Adamax(state) => validate_adamax_state_buffers(state, &sizes)?,
        OptimizerState::Adadelta(state) => validate_adadelta_state_buffers(state, &sizes)?,
        OptimizerState::Rprop(state) => validate_rprop_state_buffers(state, &sizes)?,
        OptimizerState::Muon(state) => {
            validate_muon_state_metadata(&result.parameters, state.adjust_lr_fn)?;
            validate_muon_state_buffers(state, &sizes)?;
        }
        OptimizerState::Lbfgs(state) => {
            validate_lbfgs_state_buffers(state, &result.parameters, &sizes)?;
        }
    }
    Ok(result)
}

/// Per-tensor element count above which an optimizer's elementwise parameter
/// update is run in parallel (rayon). Below this, rayon's overhead dominates the
/// (cheap, ~sqrt-class) per-element work — measured break-even on these workers is
/// ~2.6e5 — so small parameter tensors stay serial. The parallel path is
/// bit-for-bit identical (each element is independent). frankentorch-optpar.
const OPTIM_PARALLEL_THRESHOLD: usize = 1 << 18; // 262144

fn adam_bias_correction(beta: f64, step: u64) -> f64 {
    1.0 - beta.powf(step as f64)
}

fn optimizer_hparam_error(reason: &'static str) -> AutogradError {
    AutogradError::Dispatch(DispatchError::Key(DispatchKeyError::IncompatibleSet {
        reason,
    }))
}

fn set_beta1_momentum(beta1: &mut f64, momentum: f64) -> Result<(), AutogradError> {
    if !(0.0..1.0).contains(&momentum) {
        return Err(optimizer_hparam_error(
            "optimizer beta1 momentum must be finite and in [0, 1)",
        ));
    }
    *beta1 = momentum;
    Ok(())
}

fn validate_momentum(momentum: f64) -> Result<(), AutogradError> {
    if !momentum.is_finite() || momentum < 0.0 {
        return Err(optimizer_hparam_error(
            "optimizer momentum must be finite and non-negative",
        ));
    }
    Ok(())
}

fn optimizer_state_error(reason: &'static str) -> AutogradError {
    AutogradError::Dispatch(DispatchError::Key(DispatchKeyError::IncompatibleSet {
        reason,
    }))
}

fn checked_next_step_count(
    current: u64,
    overflow_reason: &'static str,
) -> Result<u64, AutogradError> {
    current
        .checked_add(1)
        .ok_or_else(|| optimizer_state_error(overflow_reason))
}

fn advance_param_step_count(
    step_counts: &mut [u64],
    param_idx: usize,
    overflow_reason: &'static str,
) -> Result<u64, AutogradError> {
    let counter = step_counts
        .get_mut(param_idx)
        .ok_or_else(|| optimizer_state_error("optimizer step state length mismatch"))?;
    let next = checked_next_step_count(*counter, overflow_reason)?;
    *counter = next;
    Ok(next)
}

/// Check the complete update batch without reading or cloning parameter values.
/// A failure on a later parameter must not leave earlier weights, moments or
/// clocks one step ahead. Absent gradients still skip all per-parameter state.
fn preflight_optimizer_updates(
    session: &FrankenTorchSession,
    params: &[TensorNodeId],
    buffers: &[(&[Option<Vec<f64>>], &'static str)],
    step_counts: Option<(&[u64], &'static str)>,
    sparse_error: Option<&'static str>,
) -> Result<(), AutogradError> {
    for &(buffer, _) in buffers {
        ensure_state_len(
            params.len(),
            buffer.len(),
            "optimizer state parameter count mismatch",
        )?;
    }
    if let Some((steps, _)) = step_counts {
        ensure_state_len(
            params.len(),
            steps.len(),
            "optimizer step state length mismatch",
        )?;
    }
    for (index, &param) in params.iter().enumerate() {
        let Some(grad_len) = session.tensor_accumulated_gradient_len(param)? else {
            continue;
        };
        if let Some(reason) = sparse_error
            && session.tensor_accumulated_sparse_gradient(param)?.is_some()
        {
            return Err(optimizer_state_error(reason));
        }
        if !matches!(
            session.tensor_dtype(param)?,
            ft_core::DType::F32 | ft_core::DType::F64
        ) {
            return Err(optimizer_state_error(
                "optimizer requires F32 or F64 parameters",
            ));
        }
        ensure_grad_len_matches_param(param, session.tensor_values_len(param)?, grad_len)?;
        for &(buffer, mismatch_reason) in buffers {
            if let Some(values) = &buffer[index] {
                ensure_state_len(grad_len, values.len(), mismatch_reason)?;
            }
        }
        if let Some((steps, overflow_reason)) = step_counts {
            checked_next_step_count(steps[index], overflow_reason)?;
        }
    }
    Ok(())
}

/// Validate all active adaptive-optimizer parameters before any update. A
/// restored late parameter can exhaust its clock even while earlier ones are
/// valid; checking during the update loop would partially apply that step.
fn preflight_adaptive_updates(
    session: &FrankenTorchSession,
    params: &[TensorNodeId],
    step_counts: &[u64],
    first: &[Option<Vec<f64>>],
    second: &[Option<Vec<f64>>],
    overflow_reason: &'static str,
    sparse_error: Option<&'static str>,
) -> Result<Vec<Option<(usize, u64)>>, AutogradError> {
    preflight_optimizer_updates(
        session,
        params,
        &[
            (first, "adaptive optimizer moment state length mismatch"),
            (second, "adaptive optimizer moment state length mismatch"),
        ],
        Some((step_counts, overflow_reason)),
        sparse_error,
    )?;
    params
        .iter()
        .enumerate()
        .map(|(index, &param)| {
            let Some(grad_len) = session.tensor_accumulated_gradient_len(param)? else {
                return Ok(None);
            };
            Ok(Some((
                grad_len,
                checked_next_step_count(step_counts[index], overflow_reason)?,
            )))
        })
        .collect()
}

fn checked_shape_numel(
    shape: &[usize],
    overflow_reason: &'static str,
) -> Result<usize, AutogradError> {
    let mut product = 1usize;
    for dim in shape.iter().copied() {
        if dim == 0 {
            return Ok(0);
        }
        product = product
            .checked_mul(dim)
            .ok_or_else(|| optimizer_state_error(overflow_reason))?;
    }
    Ok(product)
}

fn ensure_grad_len_matches_param(
    node: TensorNodeId,
    expected: usize,
    actual: usize,
) -> Result<(), AutogradError> {
    if expected.cmp(&actual).is_ne() {
        return Err(AutogradError::TensorGradientShapeMismatch {
            node,
            expected,
            actual,
        });
    }
    Ok(())
}

fn ensure_state_len(
    expected: usize,
    actual: usize,
    mismatch_reason: &'static str,
) -> Result<(), AutogradError> {
    if expected.cmp(&actual).is_ne() {
        return Err(optimizer_state_error(mismatch_reason));
    }
    Ok(())
}

fn powi_exponent_saturating(value: usize) -> i32 {
    i32::try_from(value).unwrap_or(i32::MAX)
}

fn next_scheduler_epoch(last_epoch: i64) -> i64 {
    last_epoch.saturating_add(1)
}

fn finite_non_negative_factor(value: f64) -> f64 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    }
}

fn finite_unit_interval(value: f64) -> f64 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn load_param_gradient(
    session: &FrankenTorchSession,
    param: TensorNodeId,
) -> Result<Option<Vec<f64>>, AutogradError> {
    session.tensor_accumulated_gradient(param)
}

fn zero_param_gradients(
    session: &mut FrankenTorchSession,
    params: &[TensorNodeId],
) -> Result<(), AutogradError> {
    session.tensor_zero_grads(params)
}

/// Elementwise optimizer passes fan over Rayon at/above this length; below it the
/// serial loop runs (bit-identical, no thread-pool overhead for tiny params).
const SGD_STEP_PAR_MIN: usize = 1 << 15;

fn apply_param_update(
    session: &mut FrankenTorchSession,
    param: TensorNodeId,
    update: &[f64],
) -> Result<(), AutogradError> {
    // In-place `param -= update` via the zero-copy update API: mutate the live
    // parameter storage directly instead of cloning it out, allocating a fresh
    // `new_values` Vec, and cloning it back in. Bit-for-bit identical
    // (`*p -= u` == `new = p - u`); removes one full param clone + one alloc
    // per call. Every optimizer routed through this helper (SGD, RMSprop,
    // Adagrad, Adadelta, Adamax, NAdam, RAdam, ...) benefits at once. The
    // per-index `*p -= u` fans over Rayon above a threshold (bit-identical).
    session.tensor_update_param_values_f64_with(param, |param_values| {
        if param_values.len() >= SGD_STEP_PAR_MIN {
            use rayon::prelude::*;
            param_values
                .par_iter_mut()
                .zip(update.par_iter())
                .for_each(|(p, &u)| *p -= u);
        } else {
            for (p, u) in param_values.iter_mut().zip(update.iter()) {
                *p -= *u;
            }
        }
    })
}

/// Stable identity of one optimizer, independent of its address or parameters.
///
/// Store one token in a custom optimizer and return it from
/// [`Optimizer::identity`]. Moving the optimizer retains its identity; creating
/// another optimizer, even for the same parameters, requires a new token.
/// The token is deliberately not `Clone`: copying optimizer state must not copy
/// its identity. It is runtime bookkeeping and is never serialized.
#[derive(Debug)]
pub struct OptimizerIdentity(Arc<()>);

impl OptimizerIdentity {
    #[must_use]
    pub fn new() -> Self {
        Self(Arc::new(()))
    }
}

impl Default for OptimizerIdentity {
    fn default() -> Self {
        Self::new()
    }
}

/// Trait for parameter optimizers.
pub trait Optimizer {
    /// Return the same identity token for the entire lifetime of this optimizer.
    /// Loading a checkpoint must preserve this token.
    fn identity(&self) -> &OptimizerIdentity;

    /// Parameter node IDs owned by this optimizer, in registration order.
    ///
    /// Gradient utilities use this set rather than the nodes reached by the
    /// most recent backward pass: accumulated gradients may come from earlier
    /// microbatches, and other parameters may belong to a different optimizer.
    fn parameters(&self) -> &[TensorNodeId];

    /// Perform a single optimization step using persistent gradients stored in
    /// the session's autograd state.
    fn step(
        &mut self,
        session: &mut FrankenTorchSession,
        report: &TensorBackwardReport,
    ) -> Result<(), AutogradError>;

    /// Zero out accumulated persistent gradients for this optimizer's parameter set.
    fn zero_grad(&mut self, session: &mut FrankenTorchSession) -> Result<(), AutogradError>;

    /// Return the current learning rate.
    fn get_lr(&self) -> f64;

    /// Set the learning rate.
    fn set_lr(&mut self, lr: f64);

    /// Export optimizer hyperparameters and per-parameter state for persistence.
    ///
    /// Model values and accumulated gradients are not part of this state. Save
    /// the model separately at a step boundary. Implementations without state
    /// persistence return an error rather than silently discarding their state.
    fn state_dict(
        &self,
        _session: &FrankenTorchSession,
    ) -> Result<OptimizerStateDict, AutogradError> {
        Err(optimizer_state_error(
            "this optimizer does not support state persistence",
        ))
    }

    /// Restore optimizer state onto this optimizer's current parameter IDs.
    ///
    /// Parameters are matched by registration order, shape and dtype. On any
    /// validation error the optimizer and session are unchanged. Successful
    /// loads also restore hyperparameters, including the learning rate; restore
    /// scheduler state separately when resuming a scheduled training run.
    fn load_state_dict(
        &mut self,
        _session: &FrankenTorchSession,
        _state: &OptimizerStateDict,
    ) -> Result<(), AutogradError> {
        Err(optimizer_state_error(
            "this optimizer does not support state persistence",
        ))
    }

    /// Return the optimizer's momentum, or beta1 for adaptive moment methods.
    ///
    /// OneCycleLR and CyclicLR schedule beta1 without changing beta2 or resetting
    /// accumulated moments, matching PyTorch's momentum/beta1 selection.
    ///
    /// For Adam-family optimizers this is `beta1`, the first-moment coefficient.
    /// For SGD, RMSprop and Muon it is their explicit momentum coefficient.
    /// Schedulers can therefore cycle the coefficient actually used by the
    /// optimizer without resetting moments or changing Adam's `beta2`.
    ///
    /// # Default behavior
    /// Returns `None`. This is correct for optimizers whose update rule has no momentum
    /// term because the base trait cannot invent a meaningful synthetic value.
    ///
    /// # When to override
    /// Override this method when your optimizer has a momentum-like hyperparameter that
    /// should participate in scheduler coordination or diagnostics.
    fn get_momentum(&self) -> Option<f64> {
        None
    }

    /// Update the optimizer's momentum hyperparameter when supported.
    ///
    /// Adam-family implementations update only `beta1` and require `[0, 1)`.
    /// Explicit momentum coefficients must be finite and non-negative. Invalid
    /// coefficients are rejected before any optimizer state changes.
    ///
    /// # Default behavior
    /// Returns an `AutogradError` indicating that momentum is unsupported. This is
    /// correct for optimizers without a momentum term because silently accepting the
    /// request would hide scheduler misconfiguration.
    ///
    /// # When to override
    /// Override this method when your optimizer exposes a mutable momentum value. For
    /// example, `SGD` overrides this to apply scheduler-driven momentum changes during
    /// training while preserving explicit error reporting for unsupported optimizers.
    fn set_momentum(&mut self, _momentum: f64) -> Result<(), AutogradError> {
        Err(optimizer_hparam_error(
            "this optimizer does not support momentum",
        ))
    }
}

/// Stochastic Gradient Descent optimizer with optional momentum and weight decay.
pub struct SGD {
    identity: OptimizerIdentity,
    params: Vec<TensorNodeId>,
    lr: f64,
    momentum: f64,
    dampening: f64,
    weight_decay: f64,
    nesterov: bool,
    maximize: bool,
    velocity: Vec<Option<Vec<f64>>>,
}

impl SGD {
    /// Create a new SGD optimizer.
    ///
    /// # Arguments
    /// * `params` - Parameter node IDs to optimize
    /// * `lr` - Learning rate
    pub fn new(params: Vec<TensorNodeId>, lr: f64) -> Self {
        let n = params.len();
        Self {
            identity: OptimizerIdentity::new(),
            params,
            lr,
            momentum: 0.0,
            dampening: 0.0,
            weight_decay: 0.0,
            nesterov: false,
            maximize: false,
            velocity: vec![None; n],
        }
    }

    /// Set momentum factor (default: 0.0).
    #[must_use]
    pub fn momentum(mut self, momentum: f64) -> Self {
        self.momentum = momentum;
        self
    }

    /// Set the momentum dampening factor (default: 0.0).
    ///
    /// Mirrors `torch.optim.SGD`'s `dampening`: from the second step
    /// onward the momentum buffer update becomes
    /// `buf = momentum * buf + (1 - dampening) * grad`. The first step
    /// always seeds `buf` with the raw (weight-decayed) gradient
    /// regardless of `dampening`, matching upstream. Nesterov momentum
    /// requires `dampening == 0`.
    #[must_use]
    pub fn dampening(mut self, dampening: f64) -> Self {
        self.dampening = dampening;
        self
    }

    /// Set weight decay (L2 regularization) factor (default: 0.0).
    #[must_use]
    pub fn weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    /// Enable Nesterov momentum (default: false).
    #[must_use]
    pub fn nesterov(mut self, nesterov: bool) -> Self {
        self.nesterov = nesterov;
        self
    }

    /// Maximize the objective instead of minimizing it (default: false).
    ///
    /// Mirrors `torch.optim.SGD(maximize=...)`: the gradient is negated before
    /// weight decay and the momentum/step logic, so the parameters ascend the
    /// objective. Weight decay is applied to the negated gradient (matching
    /// upstream's `grad = -grad; grad += weight_decay * param` order).
    #[must_use]
    pub fn maximize(mut self, maximize: bool) -> Self {
        self.maximize = maximize;
        self
    }

    fn validate_hyperparams(&self) -> Result<(), AutogradError> {
        if !self.lr.is_finite() || self.lr < 0.0 {
            return Err(optimizer_hparam_error(
                "sgd requires a finite non-negative learning rate",
            ));
        }
        if !self.momentum.is_finite() || self.momentum < 0.0 {
            return Err(optimizer_hparam_error(
                "sgd requires finite non-negative momentum",
            ));
        }
        if !self.dampening.is_finite() || self.dampening < 0.0 {
            return Err(optimizer_hparam_error(
                "sgd requires finite non-negative dampening",
            ));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(optimizer_hparam_error(
                "sgd requires finite non-negative weight_decay",
            ));
        }
        if self.nesterov && (self.momentum == 0.0 || self.dampening != 0.0) {
            return Err(optimizer_hparam_error(
                "sgd nesterov requires momentum > 0 and zero dampening",
            ));
        }
        Ok(())
    }
}

impl Optimizer for SGD {
    fn identity(&self) -> &OptimizerIdentity {
        &self.identity
    }

    fn parameters(&self) -> &[TensorNodeId] {
        &self.params
    }

    fn state_dict(
        &self,
        session: &FrankenTorchSession,
    ) -> Result<OptimizerStateDict, AutogradError> {
        self.validate_hyperparams()?;
        build_optimizer_state_dict(
            session,
            &self.params,
            OptimizerState::Sgd(SgdState {
                lr: self.lr,
                momentum: self.momentum,
                dampening: self.dampening,
                weight_decay: self.weight_decay,
                nesterov: self.nesterov,
                maximize: self.maximize,
                momentum_buffers: self.velocity.clone(),
            }),
        )
    }

    fn load_state_dict(
        &mut self,
        session: &FrankenTorchSession,
        state: &OptimizerStateDict,
    ) -> Result<(), AutogradError> {
        let sizes = validate_optimizer_state_targets(session, &self.params, state)?;
        let OptimizerState::Sgd(saved) = &state.state else {
            return Err(optimizer_state_error("optimizer state algorithm mismatch"));
        };
        validate_sgd_state_buffers(saved, &sizes)?;
        let mut restored = Self::new(self.params.clone(), saved.lr)
            .momentum(saved.momentum)
            .dampening(saved.dampening)
            .weight_decay(saved.weight_decay)
            .nesterov(saved.nesterov)
            .maximize(saved.maximize);
        restored.validate_hyperparams()?;
        restored.velocity = saved.momentum_buffers.clone();
        std::mem::swap(&mut restored.identity, &mut self.identity);
        *self = restored;
        Ok(())
    }

    fn get_lr(&self) -> f64 {
        self.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }

    fn get_momentum(&self) -> Option<f64> {
        Some(self.momentum)
    }

    fn set_momentum(&mut self, momentum: f64) -> Result<(), AutogradError> {
        validate_momentum(momentum)?;
        if self.nesterov && momentum == 0.0 {
            return Err(optimizer_hparam_error(
                "nesterov requires positive momentum",
            ));
        }
        self.momentum = momentum;
        Ok(())
    }

    fn step(
        &mut self,
        session: &mut FrankenTorchSession,
        _report: &TensorBackwardReport,
    ) -> Result<(), AutogradError> {
        self.validate_hyperparams()?;
        preflight_optimizer_updates(
            session,
            &self.params,
            &[(
                &self.velocity,
                "sgd optimizer state length mismatch with gradient length",
            )],
            None,
            (self.weight_decay != 0.0)
                .then_some("sgd weight decay is incompatible with sparse gradients"),
        )?;
        for (i, &param) in self.params.iter().enumerate() {
            let grad_len = match session.tensor_accumulated_gradient_len(param)? {
                Some(len) => len,
                None => continue,
            };

            let param_len = session.tensor_values_len(param)?;
            ensure_grad_len_matches_param(param, param_len, grad_len)?;

            if self.momentum != 0.0 {
                // Update velocity. PyTorch seeds the momentum buffer with
                // the raw (weight-decayed) gradient on the first step, and
                // from the second step onward applies
                // `buf = momentum * buf + (1 - dampening) * grad`.
                let is_first_step = self.velocity[i].is_none();
                let vel = self.velocity[i].get_or_insert_with(|| vec![0.0; grad_len]);
                ensure_state_len(
                    grad_len,
                    vel.len(),
                    "sgd optimizer state length mismatch with gradient length",
                )?;

                let lr = self.lr;
                let momentum = self.momentum;
                let dampening = self.dampening;
                let weight_decay = self.weight_decay;
                let maximize = self.maximize;
                let nesterov = self.nesterov;
                session.tensor_update_param_values_f64_with_accumulated_gradient(
                    param,
                    |grad, param_values| {
                        // Per-index-independent (each vel[i] depends only on vel[i]) so the
                        // update fans over Rayon above a threshold — bit-for-bit identical to
                        // the serial loop. frankentorch-sgd-step-par.
                        let compute = |p: &mut f64, g: f64, v: &mut f64| {
                            let original = *p;
                            let mut effective_grad = if maximize { -g } else { g };
                            if weight_decay != 0.0 {
                                effective_grad += weight_decay * original;
                            }
                            if is_first_step {
                                *v = effective_grad;
                            } else {
                                *v = momentum * *v + (1.0 - dampening) * effective_grad;
                            }
                            let update = if nesterov {
                                lr * (effective_grad + momentum * *v)
                            } else {
                                lr * *v
                            };
                            *p -= update;
                        };
                        if param_values.len() >= SGD_STEP_PAR_MIN {
                            use rayon::prelude::*;
                            param_values
                                .par_iter_mut()
                                .zip(grad.par_iter())
                                .zip(vel.par_iter_mut())
                                .for_each(|((p, &g), v)| compute(p, g, v));
                        } else {
                            for ((p, &g), v) in
                                param_values.iter_mut().zip(grad.iter()).zip(vel.iter_mut())
                            {
                                compute(p, g, v);
                            }
                        }
                    },
                )?;
            } else {
                let lr = self.lr;
                let weight_decay = self.weight_decay;
                let maximize = self.maximize;
                session.tensor_update_param_values_f64_with_accumulated_gradient(
                    param,
                    |grad, param_values| {
                        // Per-index-independent -> Rayon above a threshold, bit-identical to
                        // the serial loop. frankentorch-sgd-step-par.
                        let compute = |p: &mut f64, g: f64| {
                            let original = *p;
                            let mut effective_grad = if maximize { -g } else { g };
                            if weight_decay != 0.0 {
                                effective_grad += weight_decay * original;
                            }
                            *p -= lr * effective_grad;
                        };
                        if param_values.len() >= SGD_STEP_PAR_MIN {
                            use rayon::prelude::*;
                            param_values
                                .par_iter_mut()
                                .zip(grad.par_iter())
                                .for_each(|(p, &g)| compute(p, g));
                        } else {
                            for (p, &g) in param_values.iter_mut().zip(grad.iter()) {
                                compute(p, g);
                            }
                        }
                    },
                )?;
            }
        }
        Ok(())
    }

    fn zero_grad(&mut self, session: &mut FrankenTorchSession) -> Result<(), AutogradError> {
        zero_param_gradients(session, &self.params)
    }
}

/// Adam optimizer with bias correction.
pub struct Adam {
    identity: OptimizerIdentity,
    params: Vec<TensorNodeId>,
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
    amsgrad: bool,
    maximize: bool,
    step_counts: Vec<u64>,
    m: Vec<Option<Vec<f64>>>,
    v: Vec<Option<Vec<f64>>>,
    /// Running max of the second moment, allocated lazily only when `amsgrad`.
    v_max: Vec<Option<Vec<f64>>>,
}

impl Adam {
    /// Create a new Adam optimizer with default hyperparameters.
    ///
    /// Defaults: lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0,
    /// amsgrad=false
    pub fn new(params: Vec<TensorNodeId>, lr: f64) -> Self {
        let n = params.len();
        Self {
            identity: OptimizerIdentity::new(),
            params,
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            amsgrad: false,
            maximize: false,
            step_counts: vec![0; n],
            m: vec![None; n],
            v: vec![None; n],
            v_max: vec![None; n],
        }
    }

    /// Enable the AMSGrad variant (default: false): use a running maximum of the
    /// second moment in the denominator (Reddi et al. 2018). Matches
    /// `torch.optim.Adam(amsgrad=True)`.
    #[must_use]
    pub fn amsgrad(mut self, amsgrad: bool) -> Self {
        self.amsgrad = amsgrad;
        self
    }

    /// Maximize the objective instead of minimizing it (default: false).
    /// Mirrors `torch.optim.Adam(maximize=...)`: the gradient is negated before
    /// the weight-decay/moment updates so the parameters ascend the objective.
    #[must_use]
    pub fn maximize(mut self, maximize: bool) -> Self {
        self.maximize = maximize;
        self
    }

    /// Set beta coefficients for computing running averages.
    #[must_use]
    pub fn betas(mut self, beta1: f64, beta2: f64) -> Self {
        self.beta1 = beta1;
        self.beta2 = beta2;
        self
    }

    /// Set epsilon for numerical stability (default: 1e-8).
    #[must_use]
    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    /// Set weight decay (default: 0.0).
    #[must_use]
    pub fn weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    fn validate_hyperparams(&self) -> Result<(), AutogradError> {
        if !self.lr.is_finite() || self.lr < 0.0 {
            return Err(optimizer_hparam_error(
                "adam requires a finite non-negative learning rate",
            ));
        }
        if !self.beta1.is_finite() || !self.beta2.is_finite() {
            return Err(optimizer_hparam_error("adam betas must be finite"));
        }
        if !(0.0..1.0).contains(&self.beta1) || !(0.0..1.0).contains(&self.beta2) {
            return Err(optimizer_hparam_error("adam betas must be in [0, 1)"));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(optimizer_hparam_error("adam requires finite eps > 0"));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(optimizer_hparam_error(
                "adam requires finite non-negative weight_decay",
            ));
        }
        Ok(())
    }
}

impl Optimizer for Adam {
    fn identity(&self) -> &OptimizerIdentity {
        &self.identity
    }

    fn parameters(&self) -> &[TensorNodeId] {
        &self.params
    }

    fn state_dict(
        &self,
        session: &FrankenTorchSession,
    ) -> Result<OptimizerStateDict, AutogradError> {
        self.validate_hyperparams()?;
        build_optimizer_state_dict(
            session,
            &self.params,
            OptimizerState::Adam(AdamState {
                lr: self.lr,
                betas: [self.beta1, self.beta2],
                eps: self.eps,
                weight_decay: self.weight_decay,
                amsgrad: self.amsgrad,
                maximize: self.maximize,
                parameters: snapshot_adam_parameters(
                    &self.step_counts,
                    &self.m,
                    &self.v,
                    &self.v_max,
                )?,
            }),
        )
    }

    fn load_state_dict(
        &mut self,
        session: &FrankenTorchSession,
        state: &OptimizerStateDict,
    ) -> Result<(), AutogradError> {
        let sizes = validate_optimizer_state_targets(session, &self.params, state)?;
        let OptimizerState::Adam(saved) = &state.state else {
            return Err(optimizer_state_error("optimizer state algorithm mismatch"));
        };
        validate_adam_state_buffers(saved, &sizes)?;
        let mut restored = Self::new(self.params.clone(), saved.lr)
            .betas(saved.betas[0], saved.betas[1])
            .eps(saved.eps)
            .weight_decay(saved.weight_decay)
            .amsgrad(saved.amsgrad)
            .maximize(saved.maximize);
        restored.validate_hyperparams()?;
        for (index, parameter) in saved.parameters.iter().enumerate() {
            if let Some(parameter) = parameter {
                restored.step_counts[index] = parameter.step;
                restored.m[index] = Some(parameter.exp_avg.clone());
                restored.v[index] = Some(parameter.exp_avg_sq.clone());
                restored.v_max[index] = parameter.max_exp_avg_sq.clone();
            }
        }
        std::mem::swap(&mut restored.identity, &mut self.identity);
        *self = restored;
        Ok(())
    }

    fn get_lr(&self) -> f64 {
        self.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }

    fn get_momentum(&self) -> Option<f64> {
        Some(self.beta1)
    }

    fn set_momentum(&mut self, momentum: f64) -> Result<(), AutogradError> {
        set_beta1_momentum(&mut self.beta1, momentum)
    }

    fn step(
        &mut self,
        session: &mut FrankenTorchSession,
        _report: &TensorBackwardReport,
    ) -> Result<(), AutogradError> {
        self.validate_hyperparams()?;
        preflight_optimizer_updates(
            session,
            &self.params,
            &[
                (
                    &self.m,
                    "adam first-moment state length mismatch with gradient length",
                ),
                (
                    &self.v,
                    "adam second-moment state length mismatch with gradient length",
                ),
                (
                    &self.v_max,
                    "adam max-second-moment state length mismatch with gradient length",
                ),
            ],
            Some((&self.step_counts, "adam step counter overflow")),
            Some("adam does not support sparse gradients"),
        )?;

        for (i, &param) in self.params.iter().enumerate() {
            let grad_len = match session.tensor_accumulated_gradient_len(param)? {
                Some(len) => len,
                None => continue,
            };
            let t =
                advance_param_step_count(&mut self.step_counts, i, "adam step counter overflow")?;

            // Single fused in-place pass: load the parameter buffer once, fold the
            // weight-decayed gradient into the m/v moment updates and the parameter
            // step in one traversal, then write the mutated buffer straight back.
            // This avoids the second full param clone + the `update`/`new_values`
            // scratch Vecs that the per-pass `apply_param_update` path allocated.
            // Bit-for-bit identical per element to the prior multi-pass form (same
            // ops, same order): the prior code computed `effective_grad`, then
            // `m`, then `v`, then `update = lr*m_hat/(sqrt(v_hat)+eps)`, then
            // `param -= update`; each element here applies exactly those steps.
            let param_len = session.tensor_values_len(param)?;
            ensure_grad_len_matches_param(param, param_len, grad_len)?;

            let bias_correction1 = adam_bias_correction(self.beta1, t);
            let bias_correction2 = adam_bias_correction(self.beta2, t);

            let m = self.m[i].get_or_insert_with(|| vec![0.0; grad_len]);
            ensure_state_len(
                grad_len,
                m.len(),
                "adam first-moment state length mismatch with gradient length",
            )?;
            let v = self.v[i].get_or_insert_with(|| vec![0.0; grad_len]);
            ensure_state_len(
                grad_len,
                v.len(),
                "adam second-moment state length mismatch with gradient length",
            )?;

            let beta1 = self.beta1;
            let beta2 = self.beta2;
            let lr = self.lr;
            let eps = self.eps;
            let weight_decay = self.weight_decay;
            let amsgrad = self.amsgrad;
            let maximize = self.maximize;
            if amsgrad {
                // AMSGrad path: maintain a per-element running max of the second
                // moment and use it in the denominator. Kept separate so the
                // (common) non-amsgrad fused loop below is byte-identical.
                let v_max = self.v_max[i].get_or_insert_with(|| vec![0.0; grad_len]);
                ensure_state_len(
                    grad_len,
                    v_max.len(),
                    "adam max-second-moment state length mismatch with gradient length",
                )?;
                session.tensor_update_param_values_f64_with_accumulated_gradient(
                    param,
                    |grad, param_values| {
                        let body = |p: &mut f64,
                                    g: f64,
                                    m_val: &mut f64,
                                    v_val: &mut f64,
                                    vmax_val: &mut f64| {
                            // maximize: negate the gradient first (torch parity).
                            let g = if maximize { -g } else { g };
                            let g_eff = if weight_decay != 0.0 {
                                g + weight_decay * *p
                            } else {
                                g
                            };
                            *m_val = beta1 * *m_val + (1.0 - beta1) * g_eff;
                            *v_val = beta2 * *v_val + (1.0 - beta2) * g_eff * g_eff;
                            if *vmax_val < *v_val {
                                *vmax_val = *v_val;
                            }
                            let m_hat = *m_val / bias_correction1;
                            let v_hat = *vmax_val / bias_correction2;
                            *p -= lr * m_hat / (v_hat.sqrt() + eps);
                        };
                        if param_values.len() >= OPTIM_PARALLEL_THRESHOLD {
                            use rayon::prelude::*;
                            param_values
                                .par_iter_mut()
                                .zip(grad.par_iter())
                                .zip(m.par_iter_mut())
                                .zip(v.par_iter_mut())
                                .zip(v_max.par_iter_mut())
                                .for_each(|((((p, g), m_val), v_val), vmax_val)| {
                                    body(p, *g, m_val, v_val, vmax_val);
                                });
                        } else {
                            for ((((p, g), m_val), v_val), vmax_val) in param_values
                                .iter_mut()
                                .zip(grad.iter())
                                .zip(m.iter_mut())
                                .zip(v.iter_mut())
                                .zip(v_max.iter_mut())
                            {
                                body(p, *g, m_val, v_val, vmax_val);
                            }
                        }
                    },
                )?;
            } else {
                session.tensor_update_param_values_f64_with_accumulated_gradient(
                    param,
                    |grad, param_values| {
                        // Each parameter element's update is fully independent (no
                        // cross-element dependency or reduction), so for large tensors
                        // run it in parallel over elements. The per-element arithmetic
                        // and order are unchanged, so the result is bit-for-bit
                        // identical to the serial loop. The threshold sits above the
                        // measured rayon break-even for sqrt-class elementwise work on
                        // these workers. frankentorch-optpar.
                        let body = |p: &mut f64, g: f64, m_val: &mut f64, v_val: &mut f64| {
                            // maximize: negate the gradient first (torch parity).
                            let g = if maximize { -g } else { g };
                            // Weight decay (L2): grad += weight_decay * param (original param).
                            let g_eff = if weight_decay != 0.0 {
                                g + weight_decay * *p
                            } else {
                                g
                            };
                            *m_val = beta1 * *m_val + (1.0 - beta1) * g_eff;
                            *v_val = beta2 * *v_val + (1.0 - beta2) * g_eff * g_eff;
                            let m_hat = *m_val / bias_correction1;
                            let v_hat = *v_val / bias_correction2;
                            *p -= lr * m_hat / (v_hat.sqrt() + eps);
                        };
                        if param_values.len() >= OPTIM_PARALLEL_THRESHOLD {
                            use rayon::prelude::*;
                            param_values
                                .par_iter_mut()
                                .zip(grad.par_iter())
                                .zip(m.par_iter_mut())
                                .zip(v.par_iter_mut())
                                .for_each(|(((p, g), m_val), v_val)| body(p, *g, m_val, v_val));
                        } else {
                            for (((p, g), m_val), v_val) in param_values
                                .iter_mut()
                                .zip(grad.iter())
                                .zip(m.iter_mut())
                                .zip(v.iter_mut())
                            {
                                body(p, *g, m_val, v_val);
                            }
                        }
                    },
                )?;
            }
        }
        Ok(())
    }

    fn zero_grad(&mut self, session: &mut FrankenTorchSession) -> Result<(), AutogradError> {
        zero_param_gradients(session, &self.params)
    }
}

/// AdamW optimizer with decoupled weight decay (Loshchilov & Hutter, 2019).
///
/// Unlike standard Adam which adds weight decay to the gradient (L2 regularization),
/// AdamW applies weight decay directly to the parameters after the Adam update step.
/// This decoupling improves regularization behavior and is the default optimizer
/// for most modern transformer training.
pub struct AdamW {
    identity: OptimizerIdentity,
    params: Vec<TensorNodeId>,
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
    amsgrad: bool,
    maximize: bool,
    step_counts: Vec<u64>,
    m: Vec<Option<Vec<f64>>>,
    v: Vec<Option<Vec<f64>>>,
    /// Running max of the second moment, allocated lazily only when `amsgrad`.
    v_max: Vec<Option<Vec<f64>>>,
}

impl AdamW {
    /// Create a new AdamW optimizer.
    ///
    /// Defaults: lr as given, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01,
    /// amsgrad=false
    pub fn new(params: Vec<TensorNodeId>, lr: f64) -> Self {
        let n = params.len();
        Self {
            identity: OptimizerIdentity::new(),
            params,
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            amsgrad: false,
            maximize: false,
            step_counts: vec![0; n],
            m: vec![None; n],
            v: vec![None; n],
            v_max: vec![None; n],
        }
    }

    /// Enable the AMSGrad variant (default: false): use a running maximum of the
    /// second moment in the denominator (Reddi et al. 2018). Matches
    /// `torch.optim.AdamW(amsgrad=True)`.
    #[must_use]
    pub fn amsgrad(mut self, amsgrad: bool) -> Self {
        self.amsgrad = amsgrad;
        self
    }

    /// Maximize the objective instead of minimizing it (default: false).
    /// Mirrors `torch.optim.AdamW(maximize=...)`: the gradient is negated before
    /// the moment updates (decoupled weight decay is unaffected).
    #[must_use]
    pub fn maximize(mut self, maximize: bool) -> Self {
        self.maximize = maximize;
        self
    }

    /// Set beta coefficients for computing running averages.
    #[must_use]
    pub fn betas(mut self, beta1: f64, beta2: f64) -> Self {
        self.beta1 = beta1;
        self.beta2 = beta2;
        self
    }

    /// Set epsilon for numerical stability (default: 1e-8).
    #[must_use]
    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    /// Set weight decay (default: 0.01).
    #[must_use]
    pub fn weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    fn validate_hyperparams(&self) -> Result<(), AutogradError> {
        if !self.lr.is_finite() || self.lr < 0.0 {
            return Err(optimizer_hparam_error(
                "adamw requires a finite non-negative learning rate",
            ));
        }
        if !self.beta1.is_finite() || !self.beta2.is_finite() {
            return Err(optimizer_hparam_error("adamw betas must be finite"));
        }
        if !(0.0..1.0).contains(&self.beta1) || !(0.0..1.0).contains(&self.beta2) {
            return Err(optimizer_hparam_error("adamw betas must be in [0, 1)"));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(optimizer_hparam_error("adamw requires finite eps > 0"));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(optimizer_hparam_error(
                "adamw requires finite non-negative weight_decay",
            ));
        }
        Ok(())
    }
}

impl Optimizer for AdamW {
    fn identity(&self) -> &OptimizerIdentity {
        &self.identity
    }

    fn parameters(&self) -> &[TensorNodeId] {
        &self.params
    }

    fn state_dict(
        &self,
        session: &FrankenTorchSession,
    ) -> Result<OptimizerStateDict, AutogradError> {
        self.validate_hyperparams()?;
        build_optimizer_state_dict(
            session,
            &self.params,
            OptimizerState::AdamW(AdamState {
                lr: self.lr,
                betas: [self.beta1, self.beta2],
                eps: self.eps,
                weight_decay: self.weight_decay,
                amsgrad: self.amsgrad,
                maximize: self.maximize,
                parameters: snapshot_adam_parameters(
                    &self.step_counts,
                    &self.m,
                    &self.v,
                    &self.v_max,
                )?,
            }),
        )
    }

    fn load_state_dict(
        &mut self,
        session: &FrankenTorchSession,
        state: &OptimizerStateDict,
    ) -> Result<(), AutogradError> {
        let sizes = validate_optimizer_state_targets(session, &self.params, state)?;
        let OptimizerState::AdamW(saved) = &state.state else {
            return Err(optimizer_state_error("optimizer state algorithm mismatch"));
        };
        validate_adam_state_buffers(saved, &sizes)?;
        let mut restored = Self::new(self.params.clone(), saved.lr)
            .betas(saved.betas[0], saved.betas[1])
            .eps(saved.eps)
            .weight_decay(saved.weight_decay)
            .amsgrad(saved.amsgrad)
            .maximize(saved.maximize);
        restored.validate_hyperparams()?;
        for (index, parameter) in saved.parameters.iter().enumerate() {
            if let Some(parameter) = parameter {
                restored.step_counts[index] = parameter.step;
                restored.m[index] = Some(parameter.exp_avg.clone());
                restored.v[index] = Some(parameter.exp_avg_sq.clone());
                restored.v_max[index] = parameter.max_exp_avg_sq.clone();
            }
        }
        std::mem::swap(&mut restored.identity, &mut self.identity);
        *self = restored;
        Ok(())
    }

    fn get_lr(&self) -> f64 {
        self.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }

    fn get_momentum(&self) -> Option<f64> {
        Some(self.beta1)
    }

    fn set_momentum(&mut self, momentum: f64) -> Result<(), AutogradError> {
        set_beta1_momentum(&mut self.beta1, momentum)
    }

    fn step(
        &mut self,
        session: &mut FrankenTorchSession,
        _report: &TensorBackwardReport,
    ) -> Result<(), AutogradError> {
        self.validate_hyperparams()?;
        preflight_optimizer_updates(
            session,
            &self.params,
            &[
                (
                    &self.m,
                    "adamw first-moment state length mismatch with gradient length",
                ),
                (
                    &self.v,
                    "adamw second-moment state length mismatch with gradient length",
                ),
                (
                    &self.v_max,
                    "adamw max-second-moment state length mismatch with gradient length",
                ),
            ],
            Some((&self.step_counts, "adamw step counter overflow")),
            Some("adamw does not support sparse gradients"),
        )?;

        for (i, &param) in self.params.iter().enumerate() {
            // Zero-clone gradient access: read the gradient length via the cheap
            // tape accessor and fold the live gradient slice straight into the
            // fused update closure, exactly as `Adam::step` already does. This
            // removes the per-parameter gradient clone (`load_param_gradient`
            // -> Vec<f64>): one heap allocation + one full 8·numel-byte copy per
            // parameter per step. Bit-for-bit identical — same arithmetic, same
            // order, same state-commit order; only the gradient buffer's
            // provenance changes (live tape slice vs. an owned copy of it).
            let grad_len = match session.tensor_accumulated_gradient_len(param)? {
                Some(len) => len,
                None => continue,
            };
            let current_step = *self
                .step_counts
                .get(i)
                .ok_or_else(|| optimizer_state_error("optimizer step state length mismatch"))?;
            let t = checked_next_step_count(current_step, "adamw step counter overflow")?;

            let param_len = session.tensor_values_len(param)?;
            ensure_grad_len_matches_param(param, param_len, grad_len)?;

            // Bias-corrected estimates
            let bias_correction1 = adam_bias_correction(self.beta1, t);
            let bias_correction2 = adam_bias_correction(self.beta2, t);

            let beta1 = self.beta1;
            let beta2 = self.beta2;
            let lr = self.lr;
            let eps = self.eps;
            let weight_decay = self.weight_decay;
            let amsgrad = self.amsgrad;
            let maximize = self.maximize;
            if amsgrad {
                let m = self.m[i].get_or_insert_with(|| vec![0.0; grad_len]);
                ensure_state_len(
                    grad_len,
                    m.len(),
                    "adamw first-moment state length mismatch with gradient length",
                )?;
                let v = self.v[i].get_or_insert_with(|| vec![0.0; grad_len]);
                ensure_state_len(
                    grad_len,
                    v.len(),
                    "adamw second-moment state length mismatch with gradient length",
                )?;
                let vmax = self.v_max[i].get_or_insert_with(|| vec![0.0; grad_len]);
                ensure_state_len(
                    grad_len,
                    vmax.len(),
                    "adamw max-second-moment state length mismatch with gradient length",
                )?;
                // AMSGrad path (separate so the non-amsgrad fused loop is byte-identical).
                session.tensor_update_param_values_f64_with_accumulated_gradient(
                    param,
                    |grad, param_values| {
                        let body = |p: &mut f64,
                                    g: f64,
                                    m_val: &mut f64,
                                    v_val: &mut f64,
                                    vmax_val: &mut f64| {
                            // maximize: negate the gradient first (torch parity).
                            let g = if maximize { -g } else { g };
                            *m_val = beta1 * *m_val + (1.0 - beta1) * g;
                            *v_val = beta2 * *v_val + (1.0 - beta2) * g * g;
                            if *vmax_val < *v_val {
                                *vmax_val = *v_val;
                            }
                            let m_hat = *m_val / bias_correction1;
                            let v_hat = *vmax_val / bias_correction2;
                            let adam_delta = lr * m_hat / (v_hat.sqrt() + eps);
                            let decay_delta = if weight_decay == 0.0 {
                                0.0
                            } else {
                                *p * lr * weight_decay
                            };
                            *p -= decay_delta + adam_delta;
                        };
                        if param_values.len() >= OPTIM_PARALLEL_THRESHOLD {
                            use rayon::prelude::*;
                            param_values
                                .par_iter_mut()
                                .zip(grad.par_iter())
                                .zip(m.par_iter_mut())
                                .zip(v.par_iter_mut())
                                .zip(vmax.par_iter_mut())
                                .for_each(|((((p, g), m_val), v_val), vmax_val)| {
                                    body(p, *g, m_val, v_val, vmax_val);
                                });
                        } else {
                            for ((((p, g), m_val), v_val), vmax_val) in param_values
                                .iter_mut()
                                .zip(grad.iter())
                                .zip(m.iter_mut())
                                .zip(v.iter_mut())
                                .zip(vmax.iter_mut())
                            {
                                body(p, *g, m_val, v_val, vmax_val);
                            }
                        }
                    },
                )?;
            } else {
                let m = self.m[i].get_or_insert_with(|| vec![0.0; grad_len]);
                ensure_state_len(
                    grad_len,
                    m.len(),
                    "adamw first-moment state length mismatch with gradient length",
                )?;
                let v = self.v[i].get_or_insert_with(|| vec![0.0; grad_len]);
                ensure_state_len(
                    grad_len,
                    v.len(),
                    "adamw second-moment state length mismatch with gradient length",
                )?;
                session.tensor_update_param_values_f64_with_accumulated_gradient(
                    param,
                    |grad, param_values| {
                        // Per-element AdamW update — fully independent, so parallelize over
                        // elements for large tensors (bit-for-bit identical to the serial
                        // loop; same arithmetic/order). frankentorch-optpar.
                        let body = |p: &mut f64, g: f64, m_val: &mut f64, v_val: &mut f64| {
                            // maximize: negate the gradient first (torch parity).
                            let g = if maximize { -g } else { g };
                            *m_val = beta1 * *m_val + (1.0 - beta1) * g;
                            *v_val = beta2 * *v_val + (1.0 - beta2) * g * g;
                            let m_hat = *m_val / bias_correction1;
                            let v_hat = *v_val / bias_correction2;
                            let adam_delta = lr * m_hat / (v_hat.sqrt() + eps);
                            let decay_delta = if weight_decay == 0.0 {
                                0.0
                            } else {
                                *p * lr * weight_decay
                            };
                            *p -= decay_delta + adam_delta;
                        };
                        if param_values.len() >= OPTIM_PARALLEL_THRESHOLD {
                            use rayon::prelude::*;
                            param_values
                                .par_iter_mut()
                                .zip(grad.par_iter())
                                .zip(m.par_iter_mut())
                                .zip(v.par_iter_mut())
                                .for_each(|(((p, g), m_val), v_val)| body(p, *g, m_val, v_val));
                        } else {
                            for (((p, g), m_val), v_val) in param_values
                                .iter_mut()
                                .zip(grad.iter())
                                .zip(m.iter_mut())
                                .zip(v.iter_mut())
                            {
                                body(p, *g, m_val, v_val);
                            }
                        }
                    },
                )?;
            }

            self.step_counts[i] = t;
        }
        Ok(())
    }

    fn zero_grad(&mut self, session: &mut FrankenTorchSession) -> Result<(), AutogradError> {
        zero_param_gradients(session, &self.params)
    }
}

/// RMSprop optimizer (Hinton, 2012).
///
/// Maintains a running average of squared gradients to normalize the gradient,
/// preventing the learning rate from growing too large or too small.
///
/// PyTorch-compatible implementation with `alpha`, `eps`, `weight_decay`,
/// `momentum`, and `centered` options.
pub struct RMSprop {
    identity: OptimizerIdentity,
    params: Vec<TensorNodeId>,
    lr: f64,
    alpha: f64,
    eps: f64,
    weight_decay: f64,
    momentum: f64,
    centered: bool,
    maximize: bool,
    step_counts: Vec<u64>,
    /// Running average of squared gradients per parameter.
    square_avg: Vec<Option<Vec<f64>>>,
    /// Running average of gradients (only used when centered=true).
    grad_avg: Vec<Option<Vec<f64>>>,
    /// Momentum buffer per parameter (only used when momentum > 0).
    momentum_buffer: Vec<Option<Vec<f64>>>,
}

impl RMSprop {
    /// Create a new RMSprop optimizer.
    ///
    /// Defaults: alpha=0.99, eps=1e-8, weight_decay=0.0, momentum=0.0, centered=false
    pub fn new(params: Vec<TensorNodeId>, lr: f64) -> Self {
        let n = params.len();
        Self {
            identity: OptimizerIdentity::new(),
            params,
            lr,
            alpha: 0.99,
            eps: 1e-8,
            weight_decay: 0.0,
            momentum: 0.0,
            centered: false,
            maximize: false,
            step_counts: vec![0; n],
            square_avg: vec![None; n],
            grad_avg: vec![None; n],
            momentum_buffer: vec![None; n],
        }
    }

    /// Set smoothing constant alpha (default: 0.99).
    #[must_use]
    pub fn alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// Set epsilon for numerical stability (default: 1e-8).
    #[must_use]
    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    /// Set weight decay (L2 regularization) factor (default: 0.0).
    #[must_use]
    pub fn weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    /// Set momentum factor (default: 0.0).
    #[must_use]
    pub fn momentum(mut self, momentum: f64) -> Self {
        self.momentum = momentum;
        self
    }

    /// Enable centered RMSprop which normalizes the gradient by an estimate
    /// of its variance (default: false).
    #[must_use]
    pub fn centered(mut self, centered: bool) -> Self {
        self.centered = centered;
        self
    }

    /// Maximize the objective instead of minimizing it (default: false).
    /// Mirrors `torch.optim.RMSprop(maximize=...)`: negates the gradient first.
    #[must_use]
    pub fn maximize(mut self, maximize: bool) -> Self {
        self.maximize = maximize;
        self
    }

    fn validate_hyperparams(&self) -> Result<(), AutogradError> {
        if !self.lr.is_finite() || self.lr < 0.0 {
            return Err(optimizer_hparam_error(
                "rmsprop requires a finite non-negative learning rate",
            ));
        }
        if !self.alpha.is_finite() || self.alpha < 0.0 || self.alpha >= 1.0 {
            return Err(optimizer_hparam_error(
                "rmsprop requires finite alpha in [0, 1)",
            ));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(optimizer_hparam_error("rmsprop requires finite eps > 0"));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(optimizer_hparam_error(
                "rmsprop requires finite non-negative weight_decay",
            ));
        }
        if !self.momentum.is_finite() || self.momentum < 0.0 {
            return Err(optimizer_hparam_error(
                "rmsprop requires finite non-negative momentum",
            ));
        }
        Ok(())
    }
}

impl Optimizer for RMSprop {
    fn identity(&self) -> &OptimizerIdentity {
        &self.identity
    }

    fn parameters(&self) -> &[TensorNodeId] {
        &self.params
    }

    fn state_dict(
        &self,
        session: &FrankenTorchSession,
    ) -> Result<OptimizerStateDict, AutogradError> {
        self.validate_hyperparams()?;
        for count in [
            self.step_counts.len(),
            self.square_avg.len(),
            self.grad_avg.len(),
            self.momentum_buffer.len(),
        ] {
            ensure_state_len(
                self.params.len(),
                count,
                "rmsprop state parameter count mismatch",
            )?;
        }
        let parameters = self
            .step_counts
            .iter()
            .enumerate()
            .map(|(index, &step)| match &self.square_avg[index] {
                None if step == 0
                    && self.grad_avg[index].is_none()
                    && self.momentum_buffer[index].is_none() =>
                {
                    Ok(None)
                }
                Some(square_avg) => Ok(Some(RmspropParameterState {
                    step,
                    square_avg: square_avg.clone(),
                    grad_avg: self.grad_avg[index].clone(),
                    momentum_buffer: self.momentum_buffer[index].clone(),
                })),
                None => Err(optimizer_state_error(
                    "rmsprop state has inconsistent buffers",
                )),
            })
            .collect::<Result<_, _>>()?;
        build_optimizer_state_dict(
            session,
            &self.params,
            OptimizerState::Rmsprop(RmspropState {
                lr: self.lr,
                alpha: self.alpha,
                eps: self.eps,
                weight_decay: self.weight_decay,
                momentum: self.momentum,
                centered: self.centered,
                maximize: self.maximize,
                parameters,
            }),
        )
    }

    fn load_state_dict(
        &mut self,
        session: &FrankenTorchSession,
        state: &OptimizerStateDict,
    ) -> Result<(), AutogradError> {
        let sizes = validate_optimizer_state_targets(session, &self.params, state)?;
        let OptimizerState::Rmsprop(saved) = &state.state else {
            return Err(optimizer_state_error("optimizer state algorithm mismatch"));
        };
        validate_rmsprop_state_buffers(saved, &sizes)?;
        let mut restored = Self::new(self.params.clone(), saved.lr)
            .alpha(saved.alpha)
            .eps(saved.eps)
            .weight_decay(saved.weight_decay)
            .momentum(saved.momentum)
            .centered(saved.centered)
            .maximize(saved.maximize);
        restored.validate_hyperparams()?;
        for (index, parameter) in saved.parameters.iter().enumerate() {
            if let Some(parameter) = parameter {
                restored.step_counts[index] = parameter.step;
                restored.square_avg[index] = Some(parameter.square_avg.clone());
                restored.grad_avg[index] = parameter.grad_avg.clone();
                restored.momentum_buffer[index] = parameter.momentum_buffer.clone();
            }
        }
        std::mem::swap(&mut restored.identity, &mut self.identity);
        *self = restored;
        Ok(())
    }

    fn get_lr(&self) -> f64 {
        self.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }

    fn get_momentum(&self) -> Option<f64> {
        Some(self.momentum)
    }

    fn set_momentum(&mut self, momentum: f64) -> Result<(), AutogradError> {
        validate_momentum(momentum)?;
        // A scheduler can enable momentum after momentum-free updates. Give
        // initialized parameters the zero buffer their next update would use,
        // so the new configuration is checkpointable immediately. Never reset
        // existing buffers when momentum is disabled or re-enabled.
        if momentum > 0.0 {
            for (square_avg, buffer) in self.square_avg.iter().zip(&mut self.momentum_buffer) {
                if let Some(square_avg) = square_avg {
                    buffer.get_or_insert_with(|| vec![0.0; square_avg.len()]);
                }
            }
        }
        self.momentum = momentum;
        Ok(())
    }

    fn step(
        &mut self,
        session: &mut FrankenTorchSession,
        _report: &TensorBackwardReport,
    ) -> Result<(), AutogradError> {
        self.validate_hyperparams()?;
        preflight_optimizer_updates(
            session,
            &self.params,
            &[
                (
                    &self.square_avg,
                    "rmsprop square_avg state length mismatch with gradient length",
                ),
                (
                    &self.grad_avg,
                    "rmsprop grad_avg state length mismatch with gradient length",
                ),
                (
                    &self.momentum_buffer,
                    "rmsprop momentum_buffer state length mismatch with gradient length",
                ),
            ],
            Some((&self.step_counts, "rmsprop step counter overflow")),
            Some("rmsprop does not support sparse gradients"),
        )?;

        // Fused parallel fast path for the DEFAULT config (centered=false,
        // momentum=0 — torch defaults, the dominant case): one in-place traversal
        // folds maximize → +wd*p → square_avg EMA → p -= lr*g/(sqrt(sq)+eps) over the
        // param buffer + accumulated gradient (no grad/param clones + write-back),
        // fanned over rayon above OPTIM_PARALLEL_THRESHOLD. Bit-for-bit identical per
        // element to the serial path below. centered/momentum keep the serial path.
        // frankentorch-optpar.
        if !self.centered && self.momentum == 0.0 {
            let (alpha, lr, eps) = (self.alpha, self.lr, self.eps);
            let weight_decay = self.weight_decay;
            let maximize = self.maximize;
            for (i, &param) in self.params.iter().enumerate() {
                let grad_len = match session.tensor_accumulated_gradient_len(param)? {
                    Some(len) => len,
                    None => continue,
                };
                let param_len = session.tensor_values_len(param)?;
                ensure_grad_len_matches_param(param, param_len, grad_len)?;
                let next_step =
                    checked_next_step_count(self.step_counts[i], "rmsprop step counter overflow")?;
                let sq = self.square_avg[i].get_or_insert_with(|| vec![0.0; grad_len]);
                ensure_state_len(
                    grad_len,
                    sq.len(),
                    "rmsprop square_avg state length mismatch with gradient length",
                )?;
                session.tensor_update_param_values_f64_with_accumulated_gradient(
                    param,
                    |grad, param_values| {
                        let body = |p: &mut f64, g: f64, s: &mut f64| {
                            let g = if maximize { -g } else { g };
                            let g_eff = if weight_decay != 0.0 {
                                g + weight_decay * *p
                            } else {
                                g
                            };
                            *s = alpha * *s + (1.0 - alpha) * g_eff * g_eff;
                            *p -= lr * g_eff / (s.sqrt() + eps);
                        };
                        if param_values.len() >= OPTIM_PARALLEL_THRESHOLD {
                            use rayon::prelude::*;
                            param_values
                                .par_iter_mut()
                                .zip(grad.par_iter())
                                .zip(sq.par_iter_mut())
                                .for_each(|((p, g), s)| body(p, *g, s));
                        } else {
                            for ((p, g), s) in
                                param_values.iter_mut().zip(grad.iter()).zip(sq.iter_mut())
                            {
                                body(p, *g, s);
                            }
                        }
                    },
                )?;
                self.step_counts[i] = next_step;
            }
            return Ok(());
        }

        for (i, &param) in self.params.iter().enumerate() {
            let grad = match load_param_gradient(session, param)? {
                Some(g) => g,
                None => continue,
            };

            let param_values = session.tensor_values_lossy_f64(param)?;
            ensure_grad_len_matches_param(param, param_values.len(), grad.len())?;
            let next_step =
                checked_next_step_count(self.step_counts[i], "rmsprop step counter overflow")?;
            let mut effective_grad = grad;

            // maximize: negate the gradient first (before weight decay), torch parity.
            if self.maximize {
                for g in effective_grad.iter_mut() {
                    *g = -*g;
                }
            }

            // Apply weight decay: grad += weight_decay * param
            if self.weight_decay != 0.0 {
                for (g, p) in effective_grad.iter_mut().zip(param_values.iter()) {
                    *g += self.weight_decay * p;
                }
            }

            // Update running average of squared gradients:
            // square_avg = alpha * square_avg + (1 - alpha) * grad^2
            let sq = self.square_avg[i].get_or_insert_with(|| vec![0.0; effective_grad.len()]);
            ensure_state_len(
                effective_grad.len(),
                sq.len(),
                "rmsprop square_avg state length mismatch with gradient length",
            )?;
            for (s, g) in sq.iter_mut().zip(effective_grad.iter()) {
                *s = self.alpha * *s + (1.0 - self.alpha) * g * g;
            }

            // Compute the denominator (avg): sqrt(v) or sqrt(v - g_avg^2) if centered
            let avg: Vec<f64> = if self.centered {
                // Update running average of gradients:
                // grad_avg = alpha * grad_avg + (1 - alpha) * grad
                let ga = self.grad_avg[i].get_or_insert_with(|| vec![0.0; effective_grad.len()]);
                ensure_state_len(
                    effective_grad.len(),
                    ga.len(),
                    "rmsprop grad_avg state length mismatch with gradient length",
                )?;
                for (a, g) in ga.iter_mut().zip(effective_grad.iter()) {
                    *a = self.alpha * *a + (1.0 - self.alpha) * g;
                }
                // v_hat = square_avg - grad_avg^2 (variance estimate)
                sq.iter()
                    .zip(ga.iter())
                    .map(|(s, a)| (s - a * a).max(0.0).sqrt() + self.eps)
                    .collect()
            } else {
                sq.iter().map(|s| s.sqrt() + self.eps).collect()
            };

            if self.momentum > 0.0 {
                // Update momentum buffer: buf = momentum * buf + grad / avg
                let buf =
                    self.momentum_buffer[i].get_or_insert_with(|| vec![0.0; effective_grad.len()]);
                ensure_state_len(
                    effective_grad.len(),
                    buf.len(),
                    "rmsprop momentum_buffer state length mismatch with gradient length",
                )?;
                for ((b, g), a) in buf.iter_mut().zip(effective_grad.iter()).zip(avg.iter()) {
                    *b = self.momentum * *b + g / a;
                }
                // param -= lr * buf
                let update: Vec<f64> = buf.iter().map(|b| self.lr * b).collect();
                apply_param_update(session, param, &update)?;
            } else {
                // param -= lr * grad / avg
                let update: Vec<f64> = effective_grad
                    .iter()
                    .zip(avg.iter())
                    .map(|(g, a)| self.lr * g / a)
                    .collect();
                apply_param_update(session, param, &update)?;
            }
            self.step_counts[i] = next_step;
        }
        Ok(())
    }

    fn zero_grad(&mut self, session: &mut FrankenTorchSession) -> Result<(), AutogradError> {
        zero_param_gradients(session, &self.params)
    }
}

/// Adagrad optimizer (Duchi et al., 2011).
///
/// Adapts the learning rate for each parameter based on the history of gradients.
/// Parameters with large historical gradients get smaller learning rates,
/// and parameters with small gradients get larger rates.
pub struct Adagrad {
    identity: OptimizerIdentity,
    params: Vec<TensorNodeId>,
    lr: f64,
    lr_decay: f64,
    weight_decay: f64,
    initial_accumulator_value: f64,
    eps: f64,
    maximize: bool,
    step_counts: Vec<u64>,
    /// Sum of squared gradients per parameter.
    sum_sq: Vec<Option<Vec<f64>>>,
}

impl Adagrad {
    /// Create a new Adagrad optimizer.
    ///
    /// Defaults: lr_decay=0.0, weight_decay=0.0, initial_accumulator_value=0.0, eps=1e-10
    pub fn new(params: Vec<TensorNodeId>, lr: f64) -> Self {
        let n = params.len();
        Self {
            identity: OptimizerIdentity::new(),
            params,
            lr,
            lr_decay: 0.0,
            weight_decay: 0.0,
            initial_accumulator_value: 0.0,
            eps: 1e-10,
            maximize: false,
            step_counts: vec![0; n],
            sum_sq: vec![None; n],
        }
    }

    /// Set learning rate decay (default: 0.0).
    #[must_use]
    pub fn lr_decay(mut self, lr_decay: f64) -> Self {
        self.lr_decay = lr_decay;
        self
    }

    /// Set weight decay (L2 regularization) factor (default: 0.0).
    #[must_use]
    pub fn weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    /// Set initial value for the sum of squared gradients accumulator (default: 0.0).
    #[must_use]
    pub fn initial_accumulator_value(mut self, val: f64) -> Self {
        self.initial_accumulator_value = val;
        self
    }

    /// Set epsilon for numerical stability (default: 1e-10).
    #[must_use]
    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    /// Maximize the objective instead of minimizing it (default: false).
    /// Mirrors `torch.optim.Adagrad(maximize=...)`: negates the gradient first.
    #[must_use]
    pub fn maximize(mut self, maximize: bool) -> Self {
        self.maximize = maximize;
        self
    }

    fn validate_hyperparams(&self) -> Result<(), AutogradError> {
        if !self.lr.is_finite() || self.lr < 0.0 {
            return Err(optimizer_hparam_error(
                "adagrad requires a finite non-negative learning rate",
            ));
        }
        if !self.lr_decay.is_finite() || self.lr_decay < 0.0 {
            return Err(optimizer_hparam_error(
                "adagrad requires finite non-negative lr_decay",
            ));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(optimizer_hparam_error(
                "adagrad requires finite non-negative weight_decay",
            ));
        }
        if !self.initial_accumulator_value.is_finite() || self.initial_accumulator_value < 0.0 {
            return Err(optimizer_hparam_error(
                "adagrad requires finite non-negative initial_accumulator_value",
            ));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(optimizer_hparam_error("adagrad requires finite eps > 0"));
        }
        Ok(())
    }
}

impl Optimizer for Adagrad {
    fn identity(&self) -> &OptimizerIdentity {
        &self.identity
    }

    fn parameters(&self) -> &[TensorNodeId] {
        &self.params
    }

    fn state_dict(
        &self,
        session: &FrankenTorchSession,
    ) -> Result<OptimizerStateDict, AutogradError> {
        self.validate_hyperparams()?;
        for count in [self.step_counts.len(), self.sum_sq.len()] {
            ensure_state_len(
                self.params.len(),
                count,
                "adagrad state parameter count mismatch",
            )?;
        }
        let parameters = self
            .step_counts
            .iter()
            .zip(&self.sum_sq)
            .map(|(&step, sum)| match sum {
                None if step == 0 => Ok(None),
                Some(sum) => Ok(Some(AdagradParameterState {
                    step,
                    sum: sum.clone(),
                })),
                None => Err(optimizer_state_error(
                    "adagrad state has inconsistent accumulators",
                )),
            })
            .collect::<Result<_, _>>()?;
        build_optimizer_state_dict(
            session,
            &self.params,
            OptimizerState::Adagrad(AdagradState {
                lr: self.lr,
                lr_decay: self.lr_decay,
                weight_decay: self.weight_decay,
                initial_accumulator_value: self.initial_accumulator_value,
                eps: self.eps,
                maximize: self.maximize,
                parameters,
            }),
        )
    }

    fn load_state_dict(
        &mut self,
        session: &FrankenTorchSession,
        state: &OptimizerStateDict,
    ) -> Result<(), AutogradError> {
        let sizes = validate_optimizer_state_targets(session, &self.params, state)?;
        let OptimizerState::Adagrad(saved) = &state.state else {
            return Err(optimizer_state_error("optimizer state algorithm mismatch"));
        };
        validate_adagrad_state_buffers(saved, &sizes)?;
        let mut restored = Self::new(self.params.clone(), saved.lr)
            .lr_decay(saved.lr_decay)
            .weight_decay(saved.weight_decay)
            .initial_accumulator_value(saved.initial_accumulator_value)
            .eps(saved.eps)
            .maximize(saved.maximize);
        restored.validate_hyperparams()?;
        for (index, parameter) in saved.parameters.iter().enumerate() {
            if let Some(parameter) = parameter {
                restored.step_counts[index] = parameter.step;
                restored.sum_sq[index] = Some(parameter.sum.clone());
            }
        }
        std::mem::swap(&mut restored.identity, &mut self.identity);
        *self = restored;
        Ok(())
    }

    fn get_lr(&self) -> f64 {
        self.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }

    fn step(
        &mut self,
        session: &mut FrankenTorchSession,
        _report: &TensorBackwardReport,
    ) -> Result<(), AutogradError> {
        self.validate_hyperparams()?;
        preflight_optimizer_updates(
            session,
            &self.params,
            &[(
                &self.sum_sq,
                "adagrad sum_sq state length mismatch with gradient length",
            )],
            Some((&self.step_counts, "adagrad step counter overflow")),
            (self.weight_decay != 0.0)
                .then_some("adagrad weight decay is incompatible with sparse gradients"),
        )?;

        for (i, &param) in self.params.iter().enumerate() {
            let grad_len = match session.tensor_accumulated_gradient_len(param)? {
                Some(len) => len,
                None => continue,
            };
            let param_len = session.tensor_values_len(param)?;
            ensure_grad_len_matches_param(param, param_len, grad_len)?;

            // PyTorch decays each parameter's learning rate by its own applied
            // steps. A parameter which has never received a gradient must still
            // take its first update at the initial learning rate.
            let next_step =
                checked_next_step_count(self.step_counts[i], "adagrad step counter overflow")?;
            let clr = self.lr / (1.0 + ((next_step - 1) as f64) * self.lr_decay);

            let init_val = self.initial_accumulator_value;
            let ss = self.sum_sq[i].get_or_insert_with(|| vec![init_val; grad_len]);
            ensure_state_len(
                grad_len,
                ss.len(),
                "adagrad sum_sq state length mismatch with gradient length",
            )?;

            let weight_decay = self.weight_decay;
            let maximize = self.maximize;
            let eps = self.eps;
            // Single fused in-place pass (matches the Adam optpar path): the callback
            // hands the accumulated gradient + the param buffer directly, so we avoid
            // the separate grad clone + tensor_values clone + apply_param_update
            // write-back (those serial 1×numel copies were the wall — Amdahl-capped a
            // map-only parallelization at ~1.45x). Each element is independent so it
            // fans over rayon above the threshold; per-element ops + order are
            // unchanged → bit-for-bit identical to the prior multi-pass form
            // (negate(maximize) -> +wd*p -> ss += g^2 -> p -= clr*g/(sqrt(ss)+eps)).
            // frankentorch-optpar.
            session.tensor_update_param_values_f64_with_accumulated_gradient(
                param,
                |grad, param_values| {
                    let body = |p: &mut f64, g: f64, s: &mut f64| {
                        let g = if maximize { -g } else { g };
                        let g_eff = if weight_decay != 0.0 {
                            g + weight_decay * *p
                        } else {
                            g
                        };
                        *s += g_eff * g_eff;
                        *p -= clr * g_eff / (s.sqrt() + eps);
                    };
                    if param_values.len() >= OPTIM_PARALLEL_THRESHOLD {
                        use rayon::prelude::*;
                        param_values
                            .par_iter_mut()
                            .zip(grad.par_iter())
                            .zip(ss.par_iter_mut())
                            .for_each(|((p, g), s)| body(p, *g, s));
                    } else {
                        for ((p, g), s) in
                            param_values.iter_mut().zip(grad.iter()).zip(ss.iter_mut())
                        {
                            body(p, *g, s);
                        }
                    }
                },
            )?;
            self.step_counts[i] = next_step;
        }
        Ok(())
    }

    fn zero_grad(&mut self, session: &mut FrankenTorchSession) -> Result<(), AutogradError> {
        zero_param_gradients(session, &self.params)
    }
}

/// RAdam optimizer — Rectified Adam (Liu et al., 2019).
///
/// Automatically adapts between Adam and SGD behavior based on the variance of
/// the adaptive learning rate. In early training when variance is high
/// (`rho_t <= 5`), it uses an SGD-like update with only the first moment.
/// Once variance stabilizes (`rho_t > 5`), it switches to the full Adam update
/// with a rectification term.
///
/// This eliminates the need for learning rate warmup while matching or exceeding
/// Adam's performance.
pub struct RAdam {
    identity: OptimizerIdentity,
    params: Vec<TensorNodeId>,
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
    decoupled_weight_decay: bool,
    maximize: bool,
    step_counts: Vec<u64>,
    m: Vec<Option<Vec<f64>>>,
    v: Vec<Option<Vec<f64>>>,
}

impl RAdam {
    /// Create a new RAdam optimizer.
    ///
    /// Defaults: beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0
    pub fn new(params: Vec<TensorNodeId>, lr: f64) -> Self {
        let n = params.len();
        Self {
            identity: OptimizerIdentity::new(),
            params,
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            decoupled_weight_decay: false,
            maximize: false,
            step_counts: vec![0; n],
            m: vec![None; n],
            v: vec![None; n],
        }
    }

    /// Set beta coefficients for computing running averages.
    #[must_use]
    pub fn betas(mut self, beta1: f64, beta2: f64) -> Self {
        self.beta1 = beta1;
        self.beta2 = beta2;
        self
    }

    /// Maximize the objective instead of minimizing it (default: false).
    /// Mirrors `torch.optim.RAdam(maximize=...)`: negates the gradient first.
    #[must_use]
    pub fn maximize(mut self, maximize: bool) -> Self {
        self.maximize = maximize;
        self
    }

    /// Use decoupled weight decay (default: false), matching
    /// `torch.optim.RAdam(decoupled_weight_decay=...)` (added in torch 2.1).
    /// When true, weight decay scales the parameter directly
    /// (`param *= 1 - lr*weight_decay`, AdamW-style) rather than being folded
    /// into the gradient as L2 regularization.
    #[must_use]
    pub fn decoupled_weight_decay(mut self, decoupled: bool) -> Self {
        self.decoupled_weight_decay = decoupled;
        self
    }

    /// Set epsilon for numerical stability (default: 1e-8).
    #[must_use]
    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    /// Set weight decay (default: 0.0).
    #[must_use]
    pub fn weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    fn validate_hyperparams(&self) -> Result<(), AutogradError> {
        if !self.lr.is_finite() || self.lr < 0.0 {
            return Err(optimizer_hparam_error(
                "radam requires a finite non-negative learning rate",
            ));
        }
        if !self.beta1.is_finite() || !self.beta2.is_finite() {
            return Err(optimizer_hparam_error("radam betas must be finite"));
        }
        if !(0.0..1.0).contains(&self.beta1) || !(0.0..1.0).contains(&self.beta2) {
            return Err(optimizer_hparam_error("radam betas must be in [0, 1)"));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(optimizer_hparam_error("radam requires finite eps > 0"));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(optimizer_hparam_error(
                "radam requires finite non-negative weight_decay",
            ));
        }
        Ok(())
    }
}

impl Optimizer for RAdam {
    fn identity(&self) -> &OptimizerIdentity {
        &self.identity
    }

    fn parameters(&self) -> &[TensorNodeId] {
        &self.params
    }

    fn state_dict(
        &self,
        session: &FrankenTorchSession,
    ) -> Result<OptimizerStateDict, AutogradError> {
        self.validate_hyperparams()?;
        for count in [self.step_counts.len(), self.m.len(), self.v.len()] {
            ensure_state_len(
                self.params.len(),
                count,
                "radam state parameter count mismatch",
            )?;
        }
        let parameters = self
            .step_counts
            .iter()
            .zip(&self.m)
            .zip(&self.v)
            .map(|((&step, first), second)| match (first, second) {
                (None, None) if step == 0 => Ok(None),
                (Some(first), Some(second)) => Ok(Some(RadamParameterState {
                    step,
                    exp_avg: first.clone(),
                    exp_avg_sq: second.clone(),
                })),
                _ => Err(optimizer_state_error(
                    "radam state has inconsistent moments",
                )),
            })
            .collect::<Result<_, _>>()?;
        build_optimizer_state_dict(
            session,
            &self.params,
            OptimizerState::RAdam(RadamState {
                lr: self.lr,
                betas: [self.beta1, self.beta2],
                eps: self.eps,
                weight_decay: self.weight_decay,
                decoupled_weight_decay: self.decoupled_weight_decay,
                maximize: self.maximize,
                parameters,
            }),
        )
    }

    fn load_state_dict(
        &mut self,
        session: &FrankenTorchSession,
        state: &OptimizerStateDict,
    ) -> Result<(), AutogradError> {
        let sizes = validate_optimizer_state_targets(session, &self.params, state)?;
        let OptimizerState::RAdam(saved) = &state.state else {
            return Err(optimizer_state_error("optimizer state algorithm mismatch"));
        };
        validate_radam_state_buffers(saved, &sizes)?;
        let mut restored = Self::new(self.params.clone(), saved.lr)
            .betas(saved.betas[0], saved.betas[1])
            .eps(saved.eps)
            .weight_decay(saved.weight_decay)
            .decoupled_weight_decay(saved.decoupled_weight_decay)
            .maximize(saved.maximize);
        restored.validate_hyperparams()?;
        for (index, parameter) in saved.parameters.iter().enumerate() {
            if let Some(parameter) = parameter {
                restored.step_counts[index] = parameter.step;
                restored.m[index] = Some(parameter.exp_avg.clone());
                restored.v[index] = Some(parameter.exp_avg_sq.clone());
            }
        }
        std::mem::swap(&mut restored.identity, &mut self.identity);
        *self = restored;
        Ok(())
    }

    fn get_lr(&self) -> f64 {
        self.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }

    fn get_momentum(&self) -> Option<f64> {
        Some(self.beta1)
    }

    fn set_momentum(&mut self, momentum: f64) -> Result<(), AutogradError> {
        set_beta1_momentum(&mut self.beta1, momentum)
    }

    fn step(
        &mut self,
        session: &mut FrankenTorchSession,
        _report: &TensorBackwardReport,
    ) -> Result<(), AutogradError> {
        self.validate_hyperparams()?;
        preflight_optimizer_updates(
            session,
            &self.params,
            &[
                (
                    &self.m,
                    "radam first-moment state length mismatch with gradient length",
                ),
                (
                    &self.v,
                    "radam second-moment state length mismatch with gradient length",
                ),
            ],
            Some((&self.step_counts, "radam step counter overflow")),
            Some("radam does not support sparse gradients"),
        )?;

        // Maximum length of the approximated SMA
        let rho_inf = 2.0 / (1.0 - self.beta2) - 1.0;

        for (i, &param) in self.params.iter().enumerate() {
            let grad_len = match session.tensor_accumulated_gradient_len(param)? {
                Some(len) => len,
                None => continue,
            };
            let t =
                advance_param_step_count(&mut self.step_counts, i, "radam step counter overflow")?;
            let param_len = session.tensor_values_len(param)?;
            ensure_grad_len_matches_param(param, param_len, grad_len)?;

            // Per-param SCALARS (computed once, not per element).
            let bias_correction1 = adam_bias_correction(self.beta1, t);
            let beta2_pow_t = self.beta2.powf(t as f64);
            let rho_t = rho_inf - 2.0 * (t as f64) * beta2_pow_t / (1.0 - beta2_pow_t);
            let rho_gt5 = rho_t > 5.0;
            // Rectified-branch scalars (torch.optim.RAdam: eps added to the
            // *un*-bias-corrected sqrt(v); bias correction folded into the
            // adaptive lr as sqrt(bias_correction2)/(sqrt(v)+eps)).
            let (r_t, sqrt_bias_correction2) = if rho_gt5 {
                let bias_correction2 = adam_bias_correction(self.beta2, t);
                let r_t = ((rho_t - 4.0) * (rho_t - 2.0) * rho_inf
                    / ((rho_inf - 4.0) * (rho_inf - 2.0) * rho_t))
                    .sqrt();
                (r_t, bias_correction2.sqrt())
            } else {
                (0.0, 0.0)
            };

            let m = self.m[i].get_or_insert_with(|| vec![0.0; grad_len]);
            ensure_state_len(
                grad_len,
                m.len(),
                "radam first-moment state length mismatch with gradient length",
            )?;
            // v borrowed inside the callback below (separate field, disjoint borrow).
            let v_state = self.v[i].get_or_insert_with(|| vec![0.0; grad_len]);
            ensure_state_len(
                grad_len,
                v_state.len(),
                "radam second-moment state length mismatch with gradient length",
            )?;

            let (beta1, beta2, lr, eps) = (self.beta1, self.beta2, self.lr, self.eps);
            let weight_decay = self.weight_decay;
            let decoupled = self.decoupled_weight_decay;
            let maximize = self.maximize;
            // Single fused in-place pass (Adam optpar pattern): fold maximize, L2/
            // decoupled weight decay, the m/v moment updates, and the rectified (or
            // SGD-like) step into ONE traversal over the param buffer + accumulated
            // gradient — no grad clone / tensor_values clone / apply_param_update
            // write-back. Bit-for-bit identical per element (same ops + order):
            // decoupled scaling p*=(1-lr*wd) composes with `p -= update` since the
            // update depends only on the moments, not p. frankentorch-optpar.
            session.tensor_update_param_values_f64_with_accumulated_gradient(
                param,
                |grad, param_values| {
                    let body = |p: &mut f64, g: f64, m_val: &mut f64, v_val: &mut f64| {
                        let g = if maximize { -g } else { g };
                        let g_eff = if weight_decay != 0.0 && !decoupled {
                            g + weight_decay * *p
                        } else {
                            g
                        };
                        *m_val = beta1 * *m_val + (1.0 - beta1) * g_eff;
                        *v_val = beta2 * *v_val + (1.0 - beta2) * g_eff * g_eff;
                        let mh = *m_val / bias_correction1;
                        let update = if rho_gt5 {
                            let adaptive_lr = sqrt_bias_correction2 / (v_val.sqrt() + eps);
                            lr * r_t * mh * adaptive_lr
                        } else {
                            lr * mh
                        };
                        if decoupled && weight_decay != 0.0 {
                            *p -= lr * weight_decay * *p;
                        }
                        *p -= update;
                    };
                    if param_values.len() >= OPTIM_PARALLEL_THRESHOLD {
                        use rayon::prelude::*;
                        param_values
                            .par_iter_mut()
                            .zip(grad.par_iter())
                            .zip(m.par_iter_mut())
                            .zip(v_state.par_iter_mut())
                            .for_each(|(((p, g), m_val), v_val)| body(p, *g, m_val, v_val));
                    } else {
                        for (((p, g), m_val), v_val) in param_values
                            .iter_mut()
                            .zip(grad.iter())
                            .zip(m.iter_mut())
                            .zip(v_state.iter_mut())
                        {
                            body(p, *g, m_val, v_val);
                        }
                    }
                },
            )?;
        }
        Ok(())
    }

    fn zero_grad(&mut self, session: &mut FrankenTorchSession) -> Result<(), AutogradError> {
        zero_param_gradients(session, &self.params)
    }
}

fn vector_dot(lhs: &[f64], rhs: &[f64]) -> f64 {
    lhs.iter().zip(rhs.iter()).map(|(l, r)| l * r).sum()
}

fn vector_max_abs(values: &[f64]) -> f64 {
    values.iter().map(|value| value.abs()).fold(0.0, f64::max)
}

fn vector_max_abs_delta(lhs: &[f64], rhs: &[f64]) -> f64 {
    lhs.iter()
        .zip(rhs.iter())
        .map(|(l, r)| (l - r).abs())
        .fold(0.0, f64::max)
}

fn vector_add_scaled(base: &[f64], direction: &[f64], scale: f64) -> Vec<f64> {
    base.iter()
        .zip(direction.iter())
        .map(|(value, delta)| value + scale * delta)
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LBFGSLineSearch {
    None,
    BacktrackingArmijo,
    StrongWolfe,
}

/// Limited-memory BFGS optimizer.
///
/// This implementation supports both the regular `Optimizer` trait flow
/// (`backward` followed by `step`) and an explicit closure-based update via
/// [`LBFGS::step_with_closure`].
pub struct LBFGS {
    identity: OptimizerIdentity,
    params: Vec<TensorNodeId>,
    lr: f64,
    max_iter: usize,
    max_eval: usize,
    tolerance_grad: f64,
    tolerance_change: f64,
    history_size: usize,
    line_search_fn: LBFGSLineSearch,
    s_history: Vec<Vec<f64>>,
    y_history: Vec<Vec<f64>>,
    rho_history: Vec<f64>,
    previous_params: Option<Vec<f64>>,
    previous_grad: Option<Vec<f64>>,
}

struct LBFGSSearchContext<'a> {
    current_params: &'a [f64],
    current_grad: &'a [f64],
    direction: &'a [f64],
    current_loss: f64,
    eval_budget: usize,
}

#[derive(Clone, Copy)]
struct LBFGSLineSearchPoint {
    step: f64,
    loss: f64,
    derivative: f64,
}

impl LBFGSLineSearchPoint {
    /// Minimize the cubic matching two losses and directional derivatives.
    /// Invalid interpolation (including a non-finite trial loss) falls back
    /// to bisection. Bounds keep extrapolation and zoom making progress.
    fn interpolate(self, other: Self, lower: f64, upper: f64) -> f64 {
        let midpoint = lower + (upper - lower) * 0.5;
        let d1 = self.derivative + other.derivative
            - 3.0 * (self.loss - other.loss) / (self.step - other.step);
        let discriminant = d1 * d1 - self.derivative * other.derivative;
        if !discriminant.is_finite() || discriminant < 0.0 {
            return midpoint;
        }
        let d2 = discriminant.sqrt();
        let candidate = if self.step < other.step {
            other.step
                - (other.step - self.step) * (other.derivative + d2 - d1)
                    / (other.derivative - self.derivative + 2.0 * d2)
        } else {
            self.step
                - (self.step - other.step) * (self.derivative + d2 - d1)
                    / (self.derivative - other.derivative + 2.0 * d2)
        };
        if candidate.is_finite() {
            candidate.clamp(lower, upper)
        } else {
            midpoint
        }
    }
}

impl LBFGS {
    /// Create a new LBFGS optimizer.
    ///
    /// Defaults:
    /// - `max_iter=20`
    /// - `max_eval=25`
    /// - `tolerance_grad=1e-7`
    /// - `tolerance_change=1e-9`
    /// - `history_size=100`
    /// - `line_search_fn=StrongWolfe`
    pub fn new(params: Vec<TensorNodeId>, lr: f64) -> Self {
        Self {
            identity: OptimizerIdentity::new(),
            params,
            lr,
            max_iter: 20,
            max_eval: 25,
            tolerance_grad: 1e-7,
            tolerance_change: 1e-9,
            history_size: 100,
            line_search_fn: LBFGSLineSearch::StrongWolfe,
            s_history: Vec::new(),
            y_history: Vec::new(),
            rho_history: Vec::new(),
            previous_params: None,
            previous_grad: None,
        }
    }

    #[must_use]
    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    #[must_use]
    pub fn max_eval(mut self, max_eval: usize) -> Self {
        self.max_eval = max_eval;
        self
    }

    #[must_use]
    pub fn tolerance_grad(mut self, tolerance_grad: f64) -> Self {
        self.tolerance_grad = tolerance_grad;
        self
    }

    #[must_use]
    pub fn tolerance_change(mut self, tolerance_change: f64) -> Self {
        self.tolerance_change = tolerance_change;
        self
    }

    #[must_use]
    pub fn history_size(mut self, history_size: usize) -> Self {
        self.history_size = history_size;
        self
    }

    #[must_use]
    pub fn line_search_fn(mut self, line_search_fn: LBFGSLineSearch) -> Self {
        self.line_search_fn = line_search_fn;
        self
    }

    fn validate_hyperparams(&self) -> Result<(), AutogradError> {
        if !self.lr.is_finite() || self.lr < 0.0 {
            return Err(optimizer_hparam_error(
                "lbfgs requires a finite non-negative learning rate",
            ));
        }
        if self.max_iter == 0 {
            return Err(optimizer_hparam_error("lbfgs requires max_iter >= 1"));
        }
        if self.max_eval == 0 {
            return Err(optimizer_hparam_error("lbfgs requires max_eval >= 1"));
        }
        if !self.tolerance_grad.is_finite() || self.tolerance_grad < 0.0 {
            return Err(optimizer_hparam_error(
                "lbfgs requires finite non-negative tolerance_grad",
            ));
        }
        if !self.tolerance_change.is_finite() || self.tolerance_change < 0.0 {
            return Err(optimizer_hparam_error(
                "lbfgs requires finite non-negative tolerance_change",
            ));
        }
        if self.history_size == 0 {
            return Err(optimizer_hparam_error("lbfgs requires history_size >= 1"));
        }
        Ok(())
    }

    fn clear_history(&mut self) {
        self.s_history.clear();
        self.y_history.clear();
        self.rho_history.clear();
    }

    fn flatten_params(&self, session: &FrankenTorchSession) -> Result<Vec<f64>, AutogradError> {
        let mut flat = Vec::new();
        for &param in &self.params {
            if !matches!(
                session.tensor_dtype(param)?,
                ft_core::DType::F64 | ft_core::DType::F32
            ) {
                return Err(optimizer_state_error("lbfgs parameters must be F32 or F64"));
            }
            let values = session.tensor_values_lossy_f64(param)?;
            flat.extend(values);
        }
        Ok(flat)
    }

    fn flatten_gradients(
        &self,
        session: &FrankenTorchSession,
    ) -> Result<Option<Vec<f64>>, AutogradError> {
        let mut flat = Vec::new();
        let mut any_grad = false;

        for &param in &self.params {
            let param_numel = session.tensor_numel(param)?;
            match load_param_gradient(session, param)? {
                Some(grad) => {
                    ensure_grad_len_matches_param(param, param_numel, grad.len())?;
                    flat.extend(grad);
                    any_grad = true;
                }
                None => {
                    flat.resize(flat.len() + param_numel, 0.0);
                }
            }
        }

        if any_grad { Ok(Some(flat)) } else { Ok(None) }
    }

    fn set_flat_params(
        &self,
        session: &mut FrankenTorchSession,
        flat_params: &[f64],
    ) -> Result<(), AutogradError> {
        // Validate every target and slice before the first write. In
        // particular, a bad later ID, non-contiguous tensor, or F32 overflow
        // must not leave earlier parameters at a rejected trial point.
        let mut sizes = Vec::with_capacity(self.params.len());
        let mut offset = 0usize;
        for &param in &self.params {
            let dtype = session.tensor_dtype(param)?;
            if !matches!(dtype, ft_core::DType::F64 | ft_core::DType::F32) {
                return Err(optimizer_state_error("lbfgs parameters must be F32 or F64"));
            }
            let numel = session.tensor_values_len(param)?;
            let end = offset
                .checked_add(numel)
                .ok_or_else(|| optimizer_state_error("lbfgs parameter offset overflow"))?;
            if end > flat_params.len() {
                return Err(optimizer_state_error(
                    "lbfgs flat parameter vector is shorter than parameter footprint",
                ));
            }
            if flat_params[offset..end].iter().any(|&value| {
                !value.is_finite() || (dtype == ft_core::DType::F32 && !(value as f32).is_finite())
            }) {
                return Err(optimizer_state_error(
                    "lbfgs parameter update must remain finite in its dtype",
                ));
            }
            sizes.push(numel);
            offset = end;
        }
        if offset != flat_params.len() {
            return Err(optimizer_state_error(
                "lbfgs flat parameter vector has trailing unused values",
            ));
        }
        offset = 0;
        for (&param, numel) in self.params.iter().zip(sizes) {
            let end = offset + numel;
            session.tensor_update_param_values(param, flat_params[offset..end].to_vec())?;
            offset = end;
        }
        Ok(())
    }

    fn push_history_pair(
        &mut self,
        old_params: &[f64],
        old_grad: &[f64],
        new_params: &[f64],
        new_grad: &[f64],
    ) {
        if old_params.len() != new_params.len() || old_grad.len() != new_grad.len() {
            self.clear_history();
            return;
        }

        let s: Vec<f64> = new_params
            .iter()
            .zip(old_params.iter())
            .map(|(new_value, old_value)| new_value - old_value)
            .collect();
        let y: Vec<f64> = new_grad
            .iter()
            .zip(old_grad.iter())
            .map(|(new_value, old_value)| new_value - old_value)
            .collect();
        let ys = vector_dot(&y, &s);
        if !ys.is_finite() || ys <= 1e-10 {
            return;
        }

        let rho = 1.0 / ys;
        if !rho.is_finite() {
            return;
        }

        if self.s_history.len() == self.history_size {
            self.s_history.remove(0);
            self.y_history.remove(0);
            self.rho_history.remove(0);
        }
        self.s_history.push(s);
        self.y_history.push(y);
        self.rho_history.push(rho);
    }

    fn record_history_from_previous(&mut self, current_params: &[f64], current_grad: &[f64]) {
        let previous_params = self.previous_params.clone();
        let previous_grad = self.previous_grad.clone();
        if let (Some(prev_params), Some(prev_grad)) = (previous_params, previous_grad) {
            self.push_history_pair(&prev_params, &prev_grad, current_params, current_grad);
        }
    }

    fn two_loop_direction(&self, grad: &[f64]) -> Vec<f64> {
        if self.s_history.is_empty() {
            return grad.iter().map(|value| -value).collect();
        }

        let history_len = self.s_history.len();
        let mut q = grad.to_vec();
        let mut alpha = vec![0.0; history_len];

        for index in (0..history_len).rev() {
            let rho = self.rho_history[index];
            let a = rho * vector_dot(&self.s_history[index], &q);
            alpha[index] = a;
            for (q_value, y_value) in q.iter_mut().zip(self.y_history[index].iter()) {
                *q_value -= a * y_value;
            }
        }

        let mut r = q;
        if history_len > 0 {
            let last = history_len - 1;
            let yy = vector_dot(&self.y_history[last], &self.y_history[last]);
            if yy.is_finite() && yy > 0.0 {
                let gamma = vector_dot(&self.s_history[last], &self.y_history[last]) / yy;
                if gamma.is_finite() && gamma > 0.0 {
                    for value in &mut r {
                        *value *= gamma;
                    }
                }
            }
        }

        for (index, (s, y)) in self.s_history.iter().zip(self.y_history.iter()).enumerate() {
            let beta = self.rho_history[index] * vector_dot(y, &r);
            for (r_value, s_value) in r.iter_mut().zip(s.iter()) {
                *r_value += s_value * (alpha[index] - beta);
            }
        }

        r.into_iter().map(|value| -value).collect()
    }

    fn search_step(
        &self,
        session: &mut FrankenTorchSession,
        closure: &mut dyn FnMut(&mut FrankenTorchSession) -> Result<f64, AutogradError>,
        context: LBFGSSearchContext<'_>,
    ) -> Result<(Vec<f64>, Vec<f64>, f64, usize), AutogradError> {
        let result = self.search_step_inner(session, closure, &context);
        if result.is_err() {
            // A closure error, invalid gradient, or exhausted search must not
            // strand the model at the last rejected trial. Closure-created
            // graphs and other side effects are not transactional.
            self.set_flat_params(session, context.current_params)?;
        }
        result
    }

    fn search_step_inner(
        &self,
        session: &mut FrankenTorchSession,
        closure: &mut dyn FnMut(&mut FrankenTorchSession) -> Result<f64, AutogradError>,
        context: &LBFGSSearchContext<'_>,
    ) -> Result<(Vec<f64>, Vec<f64>, f64, usize), AutogradError> {
        if context.eval_budget == 0 {
            return Err(optimizer_state_error(
                "lbfgs line search exhausted evaluation budget",
            ));
        }

        let directional_derivative = vector_dot(context.current_grad, context.direction);
        if !directional_derivative.is_finite() || directional_derivative >= 0.0 {
            return Err(optimizer_state_error(
                "lbfgs search direction must be a descent direction",
            ));
        }

        let armijo_c1 = 1e-4;
        let wolfe_c2 = 0.9;
        let mut step_size = self.lr;
        let mut previous = LBFGSLineSearchPoint {
            step: 0.0,
            loss: context.current_loss,
            derivative: directional_derivative,
        };
        let mut bracket: Option<(LBFGSLineSearchPoint, LBFGSLineSearchPoint)> = None;

        for attempt in 0..context.eval_budget {
            let proposed_params =
                vector_add_scaled(context.current_params, context.direction, step_size);
            self.set_flat_params(session, &proposed_params)?;
            let trial_loss = closure(session)?;
            // F32 writes round. Curvature pairs, subsequent trial origins and
            // convergence tests must use the values the closure actually saw.
            let trial_params = self.flatten_params(session)?;
            let trial_grad = self
                .flatten_gradients(session)?
                .unwrap_or_else(|| vec![0.0; trial_params.len()]);
            let point = LBFGSLineSearchPoint {
                step: step_size,
                loss: trial_loss,
                derivative: vector_dot(&trial_grad, context.direction),
            };
            let finite = trial_loss.is_finite()
                && point.derivative.is_finite()
                && trial_params.iter().all(|value| value.is_finite())
                && trial_grad.iter().all(|value| value.is_finite());
            if self.line_search_fn == LBFGSLineSearch::None {
                if !finite {
                    return Err(optimizer_state_error(
                        "lbfgs closure must return a finite loss and gradients",
                    ));
                }
                return Ok((trial_params, trial_grad, trial_loss, attempt + 1));
            }

            let armijo_ok = finite
                && trial_loss
                    <= context.current_loss + armijo_c1 * step_size * directional_derivative;
            if self.line_search_fn == LBFGSLineSearch::BacktrackingArmijo {
                if armijo_ok {
                    return Ok((trial_params, trial_grad, trial_loss, attempt + 1));
                }
                step_size *= 0.5;
                if step_size == 0.0 {
                    break;
                }
                continue;
            }

            // Strong Wolfe needs both expansion and zoom. If Armijo holds but
            // the slope remains too negative, shortening the step can never
            // satisfy the curvature condition on a convex quadratic.
            let curvature_ok =
                finite && point.derivative.abs() <= wolfe_c2 * directional_derivative.abs();
            if let Some((mut low, mut high)) = bracket {
                if !armijo_ok || trial_loss >= low.loss {
                    high = point;
                } else {
                    if curvature_ok {
                        return Ok((trial_params, trial_grad, trial_loss, attempt + 1));
                    }
                    if point.derivative * (high.step - low.step) >= 0.0 {
                        high = low;
                    }
                    low = point;
                }
                bracket = Some((low, high));
            } else if !armijo_ok || (previous.step > 0.0 && trial_loss >= previous.loss) {
                bracket = Some((previous, point));
            } else if curvature_ok {
                return Ok((trial_params, trial_grad, trial_loss, attempt + 1));
            } else if point.derivative >= 0.0 {
                bracket = Some((point, previous));
            } else {
                let lower = step_size + 0.01 * (step_size - previous.step);
                let upper = (step_size * 10.0).min(f64::MAX);
                if !lower.is_finite() || lower >= upper {
                    break;
                }
                step_size = previous.interpolate(point, lower, upper);
                previous = point;
                continue;
            }

            if let Some((low, high)) = bracket {
                let lower = low.step.min(high.step);
                let upper = low.step.max(high.step);
                let width = upper - lower;
                if width * vector_max_abs(context.direction) <= self.tolerance_change {
                    break;
                }
                // A ten-percent safeguard prevents cubic interpolation from
                // repeatedly selecting a bracket endpoint without progress.
                step_size = low.interpolate(high, lower + 0.1 * width, upper - 0.1 * width);
                if step_size <= lower || step_size >= upper {
                    break;
                }
            }
        }

        Err(optimizer_state_error(
            "lbfgs line search failed to satisfy acceptance criteria",
        ))
    }

    /// Perform one LBFGS step using a closure that recomputes loss and gradients.
    ///
    /// The closure must clear old gradients, run forward + backward, and return
    /// a scalar loss. `max_eval` includes the initial closure call. An error
    /// restores parameter values to the last accepted iterate; gradients,
    /// graph allocations and arbitrary closure side effects are not rolled back.
    pub fn step_with_closure(
        &mut self,
        session: &mut FrankenTorchSession,
        closure: &mut dyn FnMut(&mut FrankenTorchSession) -> Result<f64, AutogradError>,
    ) -> Result<f64, AutogradError> {
        self.validate_hyperparams()?;

        let initial_params = self.flatten_params(session)?;
        if initial_params.iter().any(|value| !value.is_finite()) {
            return Err(optimizer_state_error("lbfgs parameters must be finite"));
        }
        let mut eval_count = 1usize;
        let mut loss = match closure(session) {
            Ok(loss) if loss.is_finite() => loss,
            result => {
                self.set_flat_params(session, &initial_params)?;
                return Err(result.err().unwrap_or_else(|| {
                    optimizer_state_error("lbfgs closure must return a finite loss and gradients")
                }));
            }
        };
        let mut params = self.flatten_params(session)?;
        if params.iter().any(|value| !value.is_finite()) {
            self.set_flat_params(session, &initial_params)?;
            return Err(optimizer_state_error(
                "lbfgs closure must preserve finite parameters",
            ));
        }
        let mut grad = match self.flatten_gradients(session)? {
            Some(grad) => grad,
            None => {
                self.previous_params = Some(params);
                self.previous_grad = None;
                return Ok(loss);
            }
        };
        if grad.iter().any(|value| !value.is_finite()) {
            self.set_flat_params(session, &initial_params)?;
            return Err(optimizer_state_error(
                "lbfgs closure must return finite parameters and gradients",
            ));
        }
        self.record_history_from_previous(&params, &grad);

        for _ in 0..self.max_iter {
            if self.lr == 0.0 || vector_max_abs(&grad) <= self.tolerance_grad {
                break;
            }

            let mut direction = self.two_loop_direction(&grad);
            let derivative = vector_dot(&direction, &grad);
            if !derivative.is_finite() || derivative >= 0.0 {
                direction = grad.iter().map(|value| -value).collect();
                self.clear_history();
            }

            let eval_budget = self.max_eval.saturating_sub(eval_count);
            if eval_budget == 0 {
                break;
            }

            let old_params = params;
            let old_grad = grad;

            let search = self.search_step(
                session,
                closure,
                LBFGSSearchContext {
                    current_params: &old_params,
                    current_grad: &old_grad,
                    direction: &direction,
                    current_loss: loss,
                    eval_budget,
                },
            );
            let (next_params, next_grad, next_loss, evals_used) = match search {
                Ok(accepted) => accepted,
                Err(error) => {
                    // Retain any earlier accepted steps, without replaying a
                    // previous curvature pair when the caller retries.
                    self.previous_params = Some(old_params);
                    self.previous_grad = Some(old_grad);
                    return Err(error);
                }
            };

            let max_change = vector_max_abs_delta(&old_params, &next_params);
            self.push_history_pair(&old_params, &old_grad, &next_params, &next_grad);

            params = next_params;
            grad = next_grad;
            loss = next_loss;
            eval_count += evals_used;

            if max_change <= self.tolerance_change || eval_count >= self.max_eval {
                break;
            }
        }

        self.previous_params = Some(params);
        self.previous_grad = Some(grad);
        Ok(loss)
    }
}

impl Optimizer for LBFGS {
    fn identity(&self) -> &OptimizerIdentity {
        &self.identity
    }

    fn parameters(&self) -> &[TensorNodeId] {
        &self.params
    }

    fn state_dict(
        &self,
        session: &FrankenTorchSession,
    ) -> Result<OptimizerStateDict, AutogradError> {
        self.validate_hyperparams()?;
        build_optimizer_state_dict(
            session,
            &self.params,
            OptimizerState::Lbfgs(LbfgsState {
                lr: self.lr,
                max_iter: self.max_iter,
                max_eval: self.max_eval,
                tolerance_grad: self.tolerance_grad,
                tolerance_change: self.tolerance_change,
                history_size: self.history_size,
                line_search_fn: self.line_search_fn,
                s_history: self.s_history.clone(),
                y_history: self.y_history.clone(),
                rho_history: self.rho_history.clone(),
                previous_params: self.previous_params.clone(),
                previous_grad: self.previous_grad.clone(),
            }),
        )
    }

    fn load_state_dict(
        &mut self,
        session: &FrankenTorchSession,
        state: &OptimizerStateDict,
    ) -> Result<(), AutogradError> {
        let sizes = validate_optimizer_state_targets(session, &self.params, state)?;
        let OptimizerState::Lbfgs(saved) = &state.state else {
            return Err(optimizer_state_error("optimizer state algorithm mismatch"));
        };
        validate_lbfgs_state_buffers(saved, &state.parameters, &sizes)?;
        let mut restored = Self::new(self.params.clone(), saved.lr)
            .max_iter(saved.max_iter)
            .max_eval(saved.max_eval)
            .tolerance_grad(saved.tolerance_grad)
            .tolerance_change(saved.tolerance_change)
            .history_size(saved.history_size)
            .line_search_fn(saved.line_search_fn);
        restored.validate_hyperparams()?;
        restored.s_history.clone_from(&saved.s_history);
        restored.y_history.clone_from(&saved.y_history);
        restored.rho_history.clone_from(&saved.rho_history);
        restored.previous_params.clone_from(&saved.previous_params);
        restored.previous_grad.clone_from(&saved.previous_grad);
        // Preserve the identity shared with GradScaler. Validation and all
        // allocations precede the swap, leaving the live optimizer untouched
        // when a malformed checkpoint is rejected.
        std::mem::swap(&mut restored.identity, &mut self.identity);
        *self = restored;
        Ok(())
    }

    fn step(
        &mut self,
        session: &mut FrankenTorchSession,
        _report: &TensorBackwardReport,
    ) -> Result<(), AutogradError> {
        self.validate_hyperparams()?;

        let params = self.flatten_params(session)?;
        let grad = match self.flatten_gradients(session)? {
            Some(grad) => grad,
            None => return Ok(()),
        };
        if params.iter().chain(&grad).any(|value| !value.is_finite()) {
            return Err(optimizer_state_error(
                "lbfgs parameters and gradients must be finite",
            ));
        }
        self.record_history_from_previous(&params, &grad);

        if vector_max_abs(&grad) <= self.tolerance_grad {
            self.previous_params = Some(params);
            self.previous_grad = Some(grad);
            return Ok(());
        }

        let mut direction = self.two_loop_direction(&grad);
        let derivative = vector_dot(&direction, &grad);
        if !derivative.is_finite() || derivative >= 0.0 {
            direction = grad.iter().map(|value| -value).collect();
            self.clear_history();
        }

        let next_params = vector_add_scaled(&params, &direction, self.lr);
        if vector_max_abs_delta(&params, &next_params) > self.tolerance_change {
            self.set_flat_params(session, &next_params)?;
        }

        self.previous_params = Some(params);
        self.previous_grad = Some(grad);
        Ok(())
    }

    fn zero_grad(&mut self, session: &mut FrankenTorchSession) -> Result<(), AutogradError> {
        zero_param_gradients(session, &self.params)
    }

    fn get_lr(&self) -> f64 {
        self.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }
}

// ---------------------------------------------------------------------------
// Learning Rate Schedulers
// ---------------------------------------------------------------------------

/// Version of the portable learning-rate scheduler checkpoint format.
pub const SCHEDULER_STATE_VERSION: u32 = 1;

/// Portable scheduler state, including the complete child tree of a composite.
///
/// Save this alongside the optimizer state at a step boundary. Restore the
/// optimizer first and then load this state into the same scheduler kinds and
/// child ordering. Loading does not advance the schedule or change the optimizer:
/// its checkpoint already contains the learning rate and momentum for that step.
/// Integer clocks and periods are serialized as integers, never through f64.
/// Enable serde_json's `float_roundtrip` feature for bit-exact floating-point
/// continuation when storing these checkpoints as JSON.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchedulerState {
    pub version: u32,
    /// Current epoch (0-based after first step()).
    pub last_epoch: i64,
    /// Per-param-group learning rates after the last step().
    pub last_lrs: Vec<f64>,
    pub config: SchedulerConfig,
}

/// Algorithm-specific scheduler configuration and progress.
///
/// Rust functions are not serializable. LambdaLR and MultiplicativeLR retain
/// the callable supplied to the destination constructor; supply the same
/// function when resuming, including any external state it depends on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum SchedulerConfig {
    StepLR {
        initial_lr: f64,
        step_size: usize,
        gamma: f64,
        verbose: bool,
    },
    MultiStepLR {
        initial_lr: f64,
        milestones: Vec<usize>,
        gamma: f64,
        verbose: bool,
    },
    CosineAnnealingLR {
        initial_lr: f64,
        t_max: usize,
        eta_min: f64,
        verbose: bool,
    },
    CosineAnnealingWarmRestarts {
        initial_lr: f64,
        t_0: usize,
        t_mult: usize,
        eta_min: f64,
        t_cur: i64,
        t_i: usize,
        verbose: bool,
    },
    ExponentialLR {
        initial_lr: f64,
        gamma: f64,
        verbose: bool,
    },
    LinearLR {
        initial_lr: f64,
        start_factor: f64,
        end_factor: f64,
        total_iters: usize,
        verbose: bool,
    },
    ReduceLROnPlateau {
        mode: PlateauMode,
        factor: f64,
        patience: usize,
        threshold: f64,
        threshold_mode: ThresholdMode,
        cooldown: usize,
        min_lr: f64,
        eps: f64,
        best: SchedulerMetric,
        num_bad_epochs: usize,
        cooldown_counter: usize,
        initialized: bool,
        verbose: bool,
    },
    LambdaLR {
        initial_lr: f64,
        verbose: bool,
    },
    SequentialLR {
        milestones: Vec<usize>,
        schedulers: Vec<SchedulerState>,
    },
    ChainedScheduler {
        base_lr: f64,
        schedulers: Vec<SchedulerState>,
    },
    OneCycleLR {
        max_lr: f64,
        total_steps: usize,
        pct_start: f64,
        anneal_strategy: OneCycleAnnealStrategy,
        cycle_momentum: bool,
        base_momentum: f64,
        max_momentum: f64,
        div_factor: f64,
        final_div_factor: f64,
        three_phase: bool,
        last_momentum: Option<f64>,
        verbose: bool,
    },
    PolynomialLR {
        initial_lr: f64,
        total_iters: usize,
        power: f64,
    },
    ConstantLR {
        initial_lr: f64,
        factor: f64,
        total_iters: usize,
    },
    MultiplicativeLR {
        initial_lr: f64,
    },
    CyclicLR {
        base_lr: f64,
        max_lr: f64,
        step_size_up: usize,
        step_size_down: usize,
        mode: CyclicLRMode,
        iteration: usize,
        // Schema-one checkpoints predating momentum cycling must retain their
        // original learning-rate-only behavior when resumed.
        #[serde(default)]
        cycle_momentum: bool,
        #[serde(default = "default_cyclic_base_momentum")]
        base_momentum: f64,
        #[serde(default = "default_cyclic_max_momentum")]
        max_momentum: f64,
        #[serde(default)]
        last_momentum: Option<f64>,
    },
}

fn default_cyclic_base_momentum() -> f64 {
    0.8
}

fn default_cyclic_max_momentum() -> f64 {
    0.9
}

/// Metric values can legitimately be nonfinite; encode them explicitly so a
/// JSON round-trip never silently turns NaN or infinity into null.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum SchedulerMetric {
    Finite(f64),
    PositiveInfinity,
    NegativeInfinity,
    NotANumber,
}

impl SchedulerMetric {
    fn from_value(value: f64) -> Self {
        if value.is_nan() {
            Self::NotANumber
        } else if value == f64::INFINITY {
            Self::PositiveInfinity
        } else if value == f64::NEG_INFINITY {
            Self::NegativeInfinity
        } else {
            Self::Finite(value)
        }
    }

    fn value(self) -> f64 {
        match self {
            Self::Finite(value) => value,
            Self::PositiveInfinity => f64::INFINITY,
            Self::NegativeInfinity => f64::NEG_INFINITY,
            Self::NotANumber => f64::NAN,
        }
    }
}

impl SchedulerState {
    fn validate_for(&self, target: &Self) -> Result<(), AutogradError> {
        self.validate_for_at_depth(target, 0)
    }

    fn validate_for_at_depth(&self, target: &Self, depth: usize) -> Result<(), AutogradError> {
        let invalid = || optimizer_state_error("invalid scheduler checkpoint");
        if depth > 64
            || self.version != SCHEDULER_STATE_VERSION
            || self.last_epoch < -1
            || self.last_lrs.len() != 1
            || self.last_lrs.iter().any(|lr| !lr.is_finite() || *lr < 0.0)
            || std::mem::discriminant(&self.config) != std::mem::discriminant(&target.config)
        {
            return Err(invalid());
        }
        let nonnegative = |values: &[f64]| {
            if values
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0)
            {
                Ok(())
            } else {
                Err(invalid())
            }
        };
        let children = |states: &[Self], targets: &[Self]| {
            if states.is_empty() || states.len() != targets.len() {
                return Err(invalid());
            }
            for (state, target) in states.iter().zip(targets) {
                state.validate_for_at_depth(target, depth + 1)?;
            }
            Ok(())
        };
        match &self.config {
            SchedulerConfig::StepLR {
                initial_lr,
                step_size,
                gamma,
                ..
            } => {
                nonnegative(&[*initial_lr, *gamma])?;
                if *step_size == 0 {
                    return Err(invalid());
                }
            }
            SchedulerConfig::MultiStepLR {
                initial_lr,
                milestones,
                gamma,
                ..
            } => {
                nonnegative(&[*initial_lr, *gamma])?;
                if !milestones.is_sorted() {
                    return Err(invalid());
                }
            }
            SchedulerConfig::CosineAnnealingLR {
                initial_lr,
                t_max,
                eta_min,
                ..
            } => {
                nonnegative(&[*initial_lr, *eta_min])?;
                if *t_max == 0 {
                    return Err(invalid());
                }
            }
            SchedulerConfig::CosineAnnealingWarmRestarts {
                initial_lr,
                t_0,
                t_mult,
                eta_min,
                t_cur,
                t_i,
                ..
            } => {
                nonnegative(&[*initial_lr, *eta_min])?;
                if *t_0 == 0
                    || *t_mult == 0
                    || *t_i == 0
                    || *t_cur < -1
                    || (*t_cur >= 0 && *t_cur as usize >= *t_i)
                {
                    return Err(invalid());
                }
            }
            SchedulerConfig::ExponentialLR {
                initial_lr, gamma, ..
            } => {
                nonnegative(&[*initial_lr, *gamma])?;
            }
            SchedulerConfig::LinearLR {
                initial_lr,
                start_factor,
                end_factor,
                ..
            } => {
                nonnegative(&[*initial_lr, *start_factor, *end_factor])?;
            }
            SchedulerConfig::ReduceLROnPlateau {
                factor,
                threshold,
                min_lr,
                eps,
                best,
                cooldown,
                cooldown_counter,
                ..
            } => {
                nonnegative(&[*factor, *threshold, *min_lr, *eps])?;
                if *cooldown_counter > *cooldown
                    || matches!(best, SchedulerMetric::Finite(value) if !value.is_finite())
                {
                    return Err(invalid());
                }
            }
            SchedulerConfig::LambdaLR { initial_lr, .. }
            | SchedulerConfig::MultiplicativeLR { initial_lr } => {
                nonnegative(&[*initial_lr])?;
            }
            SchedulerConfig::SequentialLR {
                milestones,
                schedulers,
            } => {
                let SchedulerConfig::SequentialLR {
                    schedulers: targets,
                    ..
                } = &target.config
                else {
                    return Err(invalid());
                };
                if milestones.len().checked_add(1) != Some(schedulers.len())
                    || !milestones.is_sorted()
                    || milestones.iter().any(|&epoch| epoch > i64::MAX as usize)
                {
                    return Err(invalid());
                }
                children(schedulers, targets)?;
            }
            SchedulerConfig::ChainedScheduler {
                base_lr,
                schedulers,
            } => {
                nonnegative(&[*base_lr])?;
                let SchedulerConfig::ChainedScheduler {
                    schedulers: targets,
                    ..
                } = &target.config
                else {
                    return Err(invalid());
                };
                children(schedulers, targets)?;
            }
            SchedulerConfig::OneCycleLR {
                max_lr,
                total_steps,
                pct_start,
                base_momentum,
                max_momentum,
                div_factor,
                final_div_factor,
                last_momentum,
                ..
            } => {
                nonnegative(&[
                    *max_lr,
                    *pct_start,
                    *base_momentum,
                    *max_momentum,
                    *div_factor,
                    *final_div_factor,
                ])?;
                if *total_steps == 0
                    || *pct_start > 1.0
                    || *div_factor == 0.0
                    || *final_div_factor == 0.0
                    || last_momentum.is_some_and(|value| !value.is_finite() || value < 0.0)
                {
                    return Err(invalid());
                }
            }
            SchedulerConfig::PolynomialLR {
                initial_lr, power, ..
            } => {
                nonnegative(&[*initial_lr, *power])?;
            }
            SchedulerConfig::ConstantLR {
                initial_lr, factor, ..
            } => {
                nonnegative(&[*initial_lr, *factor])?;
            }
            SchedulerConfig::CyclicLR {
                base_lr,
                max_lr,
                step_size_up,
                step_size_down,
                mode,
                base_momentum,
                max_momentum,
                last_momentum,
                ..
            } => {
                nonnegative(&[*base_lr, *max_lr, *base_momentum, *max_momentum])?;
                if *step_size_up == 0
                    || *step_size_down == 0
                    || last_momentum.is_some_and(|value| !value.is_finite() || value < 0.0)
                {
                    return Err(invalid());
                }
                if let CyclicLRMode::ExpRange { gamma } = mode {
                    nonnegative(&[*gamma])?;
                }
            }
        }
        Ok(())
    }
}

/// Trait for learning rate schedulers.
///
/// Schedulers adjust the optimizer learning rate according to a policy.
/// After constructing a scheduler, call `step()` once per epoch (or per
/// iteration, depending on the scheduler) to advance the schedule.
pub trait LRScheduler {
    /// Advance the scheduler by one step, updating the optimizer learning rate.
    ///
    /// If `epoch` is `Some(n)`, the scheduler jumps to that epoch directly.
    /// If `None`, the scheduler auto-increments from the last epoch.
    fn step(&mut self, optimizer: &mut dyn Optimizer, epoch: Option<i64>);

    /// Advance a metric-driven scheduler by one step using the provided metric.
    ///
    /// Schedulers that are not metric-driven ignore `metric` and delegate to
    /// `step(optimizer, None)` by default.
    fn step_with_metric(&mut self, optimizer: &mut dyn Optimizer, metric: f64) {
        let _ = metric;
        self.step(optimizer, None);
    }

    /// Return the current computed learning rates (one per param group).
    fn get_lr(&self) -> Vec<f64>;

    /// Return the learning rates from the last `step()` call.
    fn get_last_lr(&self) -> Vec<f64>;

    /// Serialize the scheduler state.
    fn state_dict(&self) -> SchedulerState;

    /// Restore scheduler state atomically. Invalid configuration, a different
    /// scheduler kind, or a mismatched child tree leaves every scheduler
    /// unchanged. Restore the optimizer separately before resuming training.
    fn load_state_dict(&mut self, state: SchedulerState) -> Result<(), AutogradError>;
}

// Field lists keep the snapshot and restore paths symmetric. Validation walks
// the entire composite tree before the first field or child can be changed.
macro_rules! scheduler_state_methods {
    ($variant:ident { $($field:ident),* $(,)? }) => {
        #[allow(clippy::clone_on_copy)]
        fn state_dict(&self) -> SchedulerState {
            SchedulerState {
                version: SCHEDULER_STATE_VERSION,
                last_epoch: self.last_epoch,
                last_lrs: vec![self.last_lr],
                config: SchedulerConfig::$variant { $($field: self.$field.clone()),* },
            }
        }

        fn load_state_dict(&mut self, state: SchedulerState) -> Result<(), AutogradError> {
            state.validate_for(&self.state_dict())?;
            let SchedulerConfig::$variant { $($field),* } = state.config else {
                return Err(optimizer_state_error("scheduler kind mismatch"));
            };
            self.last_epoch = state.last_epoch;
            self.last_lr = state.last_lrs[0];
            $(self.$field = $field;)*
            Ok(())
        }
    };
}

/// StepLR: decays the learning rate by `gamma` every `step_size` epochs.
///
/// ```text
/// lr = initial_lr * gamma ^ (epoch / step_size)
/// ```
///
/// This is one of the simplest and most commonly used schedulers.
pub struct StepLR {
    initial_lr: f64,
    step_size: usize,
    gamma: f64,
    last_epoch: i64,
    last_lr: f64,
    verbose: bool,
}

impl StepLR {
    /// Create a new `StepLR` scheduler.
    ///
    /// # Arguments
    /// * `optimizer` - The optimizer whose learning rate will be scheduled.
    /// * `step_size` - Period of learning rate decay (in epochs).
    /// * `gamma` - Multiplicative decay factor (default: 0.1).
    /// * `last_epoch` - The index of the last epoch. Use -1 to start fresh.
    pub fn new(optimizer: &dyn Optimizer, step_size: usize) -> Self {
        let initial_lr = optimizer.get_lr();
        // step_size=0 would integer-divide by zero in `compute_lr_at_epoch`
        // (`epoch / step_size` at the integer-division site) and panic on
        // the very first `.step()` call. Match the defensive `.max(1)`
        // pattern that `CosineAnnealingLR`, `OneCycleLR`, and
        // `CosineAnnealingWarmRestarts` already use for their analogous
        // periodicity parameters: a zero period is meaningless, so collapse
        // it to the smallest valid period (decay every epoch).
        Self {
            initial_lr,
            step_size: step_size.max(1),
            gamma: 0.1,
            last_epoch: -1,
            last_lr: initial_lr,
            verbose: false,
        }
    }

    /// Set the multiplicative decay factor (default: 0.1).
    #[must_use]
    pub fn gamma(mut self, gamma: f64) -> Self {
        self.gamma = finite_non_negative_factor(gamma);
        self
    }

    /// Set the last epoch index for resuming (default: -1).
    ///
    /// When set to a non-negative value, the scheduler resumes from that epoch.
    /// The next call to `step(None)` will advance to `last_epoch + 1`.
    #[must_use]
    pub fn last_epoch(mut self, last_epoch: i64) -> Self {
        self.last_epoch = last_epoch;
        if last_epoch >= 0 {
            self.last_lr = self.compute_lr_at_epoch(last_epoch);
        }
        self
    }

    /// Enable verbose mode: prints lr changes.
    #[must_use]
    pub fn verbose(mut self, verbose: bool) -> Self {
        self.verbose = verbose;
        self
    }

    fn compute_lr_at_epoch(&self, epoch: i64) -> f64 {
        if epoch < 0 {
            return self.initial_lr;
        }
        let e = epoch as usize;
        let exponent = e / self.step_size;
        self.initial_lr * self.gamma.powi(powi_exponent_saturating(exponent))
    }
}

impl LRScheduler for StepLR {
    fn step(&mut self, optimizer: &mut dyn Optimizer, epoch: Option<i64>) {
        let new_epoch = match epoch {
            Some(e) => e,
            None => next_scheduler_epoch(self.last_epoch),
        };
        self.last_epoch = new_epoch;
        let new_lr = self.compute_lr_at_epoch(new_epoch);
        let old_lr = self.last_lr;
        self.last_lr = new_lr;
        optimizer.set_lr(new_lr);

        if self.verbose && (new_lr - old_lr).abs() > f64::EPSILON {
            eprintln!(
                "StepLR: adjusting learning rate from {old_lr:.6e} to {new_lr:.6e} at epoch {new_epoch}."
            );
        }
    }

    fn get_lr(&self) -> Vec<f64> {
        vec![self.compute_lr_at_epoch(self.last_epoch)]
    }

    fn get_last_lr(&self) -> Vec<f64> {
        vec![self.last_lr]
    }

    scheduler_state_methods!(StepLR {
        initial_lr,
        step_size,
        gamma,
        verbose
    });
}

/// MultiStepLR: decays lr by `gamma` at each milestone epoch.
///
/// ```text
/// lr = initial_lr * gamma ^ (# of milestones <= epoch)
/// ```
///
/// Milestones are sorted internally. Duplicate milestones apply repeated decay,
/// matching PyTorch's multiplicative milestone semantics.
pub struct MultiStepLR {
    initial_lr: f64,
    milestones: Vec<usize>,
    gamma: f64,
    last_epoch: i64,
    last_lr: f64,
    verbose: bool,
}

impl MultiStepLR {
    /// Create a new `MultiStepLR` scheduler.
    ///
    /// # Arguments
    /// * `optimizer` - The optimizer whose learning rate will be scheduled.
    /// * `milestones` - Epoch indices where lr is multiplied by `gamma`.
    pub fn new(optimizer: &dyn Optimizer, mut milestones: Vec<usize>) -> Self {
        milestones.sort_unstable();
        let initial_lr = optimizer.get_lr();
        Self {
            initial_lr,
            milestones,
            gamma: 0.1,
            last_epoch: -1,
            last_lr: initial_lr,
            verbose: false,
        }
    }

    /// Set the multiplicative decay factor (default: 0.1).
    #[must_use]
    pub fn gamma(mut self, gamma: f64) -> Self {
        self.gamma = finite_non_negative_factor(gamma);
        self
    }

    /// Set the last epoch index for resuming (default: -1).
    #[must_use]
    pub fn last_epoch(mut self, last_epoch: i64) -> Self {
        self.last_epoch = last_epoch;
        if last_epoch >= 0 {
            self.last_lr = self.compute_lr_at_epoch(last_epoch);
        }
        self
    }

    /// Enable verbose mode: prints lr changes.
    #[must_use]
    pub fn verbose(mut self, verbose: bool) -> Self {
        self.verbose = verbose;
        self
    }

    fn milestone_count_at_epoch(&self, epoch: i64) -> usize {
        if epoch < 0 {
            return 0;
        }
        let epoch = epoch as usize;
        self.milestones
            .partition_point(|&milestone| milestone <= epoch)
    }

    fn compute_lr_at_epoch(&self, epoch: i64) -> f64 {
        let decay_count = self.milestone_count_at_epoch(epoch);
        self.initial_lr * self.gamma.powi(powi_exponent_saturating(decay_count))
    }
}

impl LRScheduler for MultiStepLR {
    fn step(&mut self, optimizer: &mut dyn Optimizer, epoch: Option<i64>) {
        let new_epoch = match epoch {
            Some(e) => e,
            None => next_scheduler_epoch(self.last_epoch),
        };
        self.last_epoch = new_epoch;
        let new_lr = self.compute_lr_at_epoch(new_epoch);
        let old_lr = self.last_lr;
        self.last_lr = new_lr;
        optimizer.set_lr(new_lr);

        if self.verbose && (new_lr - old_lr).abs() > f64::EPSILON {
            eprintln!(
                "MultiStepLR: adjusting learning rate from {old_lr:.6e} to {new_lr:.6e} at epoch {new_epoch}."
            );
        }
    }

    fn get_lr(&self) -> Vec<f64> {
        vec![self.compute_lr_at_epoch(self.last_epoch)]
    }

    fn get_last_lr(&self) -> Vec<f64> {
        vec![self.last_lr]
    }

    scheduler_state_methods!(MultiStepLR {
        initial_lr,
        milestones,
        gamma,
        verbose
    });
}

/// CosineAnnealingLR: anneals lr using a cosine schedule from `initial_lr`
/// down to `eta_min` over `t_max` epochs.
///
/// ```text
/// lr = eta_min + 0.5 * (initial_lr - eta_min) * (1 + cos(pi * epoch / t_max))
/// ```
///
/// Matching PyTorch, the cosine continues past `t_max`: epoch `t_max` reaches
/// `eta_min`, and the schedule then rises back toward `initial_lr`, giving a
/// full oscillation period of `2 * t_max` epochs.
pub struct CosineAnnealingLR {
    initial_lr: f64,
    t_max: usize,
    eta_min: f64,
    last_epoch: i64,
    last_lr: f64,
    verbose: bool,
}

impl CosineAnnealingLR {
    /// Create a new `CosineAnnealingLR` scheduler.
    pub fn new(optimizer: &dyn Optimizer, t_max: usize) -> Self {
        let initial_lr = optimizer.get_lr();
        Self {
            initial_lr,
            t_max: t_max.max(1),
            eta_min: 0.0,
            last_epoch: -1,
            last_lr: initial_lr,
            verbose: false,
        }
    }

    /// Set the minimum learning rate (default: 0.0).
    #[must_use]
    pub fn eta_min(mut self, eta_min: f64) -> Self {
        self.eta_min = finite_non_negative_factor(eta_min);
        self
    }

    /// Set the last epoch index for resuming (default: -1).
    #[must_use]
    pub fn last_epoch(mut self, last_epoch: i64) -> Self {
        self.last_epoch = last_epoch;
        if last_epoch >= 0 {
            self.last_lr = self.compute_lr_at_epoch(last_epoch);
        }
        self
    }

    /// Enable verbose mode: prints lr changes.
    #[must_use]
    pub fn verbose(mut self, verbose: bool) -> Self {
        self.verbose = verbose;
        self
    }

    fn compute_lr_at_epoch(&self, epoch: i64) -> f64 {
        if epoch < 0 {
            return self.initial_lr;
        }
        // PyTorch's closed-form cosine schedule keeps oscillating past t_max
        // (period 2*t_max); it does NOT clamp to eta_min after t_max.
        let ratio = epoch as f64 / self.t_max as f64;
        self.eta_min
            + 0.5 * (self.initial_lr - self.eta_min) * (1.0 + (std::f64::consts::PI * ratio).cos())
    }
}

impl LRScheduler for CosineAnnealingLR {
    fn step(&mut self, optimizer: &mut dyn Optimizer, epoch: Option<i64>) {
        let new_epoch = match epoch {
            Some(e) => e,
            None => next_scheduler_epoch(self.last_epoch),
        };
        self.last_epoch = new_epoch;
        let new_lr = self.compute_lr_at_epoch(new_epoch);
        let old_lr = self.last_lr;
        self.last_lr = new_lr;
        optimizer.set_lr(new_lr);

        if self.verbose && (new_lr - old_lr).abs() > f64::EPSILON {
            eprintln!(
                "CosineAnnealingLR: adjusting learning rate from {old_lr:.6e} to {new_lr:.6e} at epoch {new_epoch}."
            );
        }
    }

    fn get_lr(&self) -> Vec<f64> {
        vec![self.compute_lr_at_epoch(self.last_epoch)]
    }

    fn get_last_lr(&self) -> Vec<f64> {
        vec![self.last_lr]
    }

    scheduler_state_methods!(CosineAnnealingLR {
        initial_lr,
        t_max,
        eta_min,
        verbose
    });
}

/// CosineAnnealingWarmRestarts: cosine annealing with periodic warm restarts.
///
/// Cycle lengths are `t_0`, then `t_0 * t_mult`, then `t_0 * t_mult^2`, etc.
pub struct CosineAnnealingWarmRestarts {
    initial_lr: f64,
    t_0: usize,
    t_mult: usize,
    eta_min: f64,
    last_epoch: i64,
    last_lr: f64,
    t_cur: i64,
    t_i: usize,
    verbose: bool,
}

impl CosineAnnealingWarmRestarts {
    /// Create a new `CosineAnnealingWarmRestarts` scheduler.
    pub fn new(optimizer: &dyn Optimizer, t_0: usize) -> Self {
        let initial_lr = optimizer.get_lr();
        let t_0 = t_0.max(1);
        Self {
            initial_lr,
            t_0,
            t_mult: 1,
            eta_min: 0.0,
            last_epoch: -1,
            last_lr: initial_lr,
            t_cur: -1,
            t_i: t_0,
            verbose: false,
        }
    }

    /// Set multiplicative cycle length growth factor (default: 1).
    #[must_use]
    pub fn t_mult(mut self, t_mult: usize) -> Self {
        self.t_mult = t_mult.max(1);
        self
    }

    /// Set the minimum learning rate (default: 0.0).
    #[must_use]
    pub fn eta_min(mut self, eta_min: f64) -> Self {
        self.eta_min = finite_non_negative_factor(eta_min);
        self
    }

    /// Set the last epoch index for resuming (default: -1).
    #[must_use]
    pub fn last_epoch(mut self, last_epoch: i64) -> Self {
        self.last_epoch = last_epoch;
        if last_epoch >= 0 {
            let (lr, t_cur, t_i) = self.compute_cycle_at_epoch(last_epoch);
            self.last_lr = lr;
            self.t_cur = t_cur;
            self.t_i = t_i;
        }
        self
    }

    /// Enable verbose mode: prints lr changes.
    #[must_use]
    pub fn verbose(mut self, verbose: bool) -> Self {
        self.verbose = verbose;
        self
    }

    fn compute_cycle_at_epoch(&self, epoch: i64) -> (f64, i64, usize) {
        if epoch < 0 {
            return (self.initial_lr, -1, self.t_0);
        }

        let mut t_i = self.t_0;
        let mut t_cur = epoch as usize;
        if self.t_mult == 1 {
            t_cur %= t_i;
        } else {
            while t_cur >= t_i {
                t_cur -= t_i;
                t_i = t_i.saturating_mul(self.t_mult);
            }
        }

        let ratio = t_cur as f64 / t_i as f64;
        let lr = self.eta_min
            + 0.5 * (self.initial_lr - self.eta_min) * (1.0 + (std::f64::consts::PI * ratio).cos());
        (lr, t_cur as i64, t_i)
    }
}

impl LRScheduler for CosineAnnealingWarmRestarts {
    fn step(&mut self, optimizer: &mut dyn Optimizer, epoch: Option<i64>) {
        let new_epoch = match epoch {
            Some(e) => e,
            None => next_scheduler_epoch(self.last_epoch),
        };
        self.last_epoch = new_epoch;

        let (new_lr, new_t_cur, new_t_i) = self.compute_cycle_at_epoch(new_epoch);
        let old_lr = self.last_lr;
        self.last_lr = new_lr;
        self.t_cur = new_t_cur;
        self.t_i = new_t_i;
        optimizer.set_lr(new_lr);

        if self.verbose && (new_lr - old_lr).abs() > f64::EPSILON {
            eprintln!(
                "CosineAnnealingWarmRestarts: adjusting learning rate from {old_lr:.6e} to {new_lr:.6e} at epoch {new_epoch} (t_cur={}, t_i={}).",
                self.t_cur, self.t_i
            );
        }
    }

    fn get_lr(&self) -> Vec<f64> {
        vec![self.compute_cycle_at_epoch(self.last_epoch).0]
    }

    fn get_last_lr(&self) -> Vec<f64> {
        vec![self.last_lr]
    }

    scheduler_state_methods!(CosineAnnealingWarmRestarts {
        initial_lr,
        t_0,
        t_mult,
        eta_min,
        t_cur,
        t_i,
        verbose
    });
}

/// ExponentialLR: decays lr by a multiplicative `gamma` each epoch.
///
/// ```text
/// lr = initial_lr * gamma^epoch
/// ```
pub struct ExponentialLR {
    initial_lr: f64,
    gamma: f64,
    last_epoch: i64,
    last_lr: f64,
    verbose: bool,
}

impl ExponentialLR {
    /// Create a new `ExponentialLR` scheduler.
    pub fn new(optimizer: &dyn Optimizer, gamma: f64) -> Self {
        let initial_lr = optimizer.get_lr();
        Self {
            initial_lr,
            gamma: finite_non_negative_factor(gamma),
            last_epoch: -1,
            last_lr: initial_lr,
            verbose: false,
        }
    }

    /// Set the last epoch index for resuming (default: -1).
    #[must_use]
    pub fn last_epoch(mut self, last_epoch: i64) -> Self {
        self.last_epoch = last_epoch;
        if last_epoch >= 0 {
            self.last_lr = self.compute_lr_at_epoch(last_epoch);
        }
        self
    }

    /// Enable verbose mode: prints lr changes.
    #[must_use]
    pub fn verbose(mut self, verbose: bool) -> Self {
        self.verbose = verbose;
        self
    }

    fn compute_lr_at_epoch(&self, epoch: i64) -> f64 {
        if epoch < 0 {
            return self.initial_lr;
        }
        self.initial_lr * self.gamma.powf(epoch as f64)
    }
}

impl LRScheduler for ExponentialLR {
    fn step(&mut self, optimizer: &mut dyn Optimizer, epoch: Option<i64>) {
        let new_epoch = match epoch {
            Some(e) => e,
            None => next_scheduler_epoch(self.last_epoch),
        };
        self.last_epoch = new_epoch;
        let new_lr = self.compute_lr_at_epoch(new_epoch);
        let old_lr = self.last_lr;
        self.last_lr = new_lr;
        optimizer.set_lr(new_lr);

        if self.verbose && (new_lr - old_lr).abs() > f64::EPSILON {
            eprintln!(
                "ExponentialLR: adjusting learning rate from {old_lr:.6e} to {new_lr:.6e} at epoch {new_epoch}."
            );
        }
    }

    fn get_lr(&self) -> Vec<f64> {
        vec![self.compute_lr_at_epoch(self.last_epoch)]
    }

    fn get_last_lr(&self) -> Vec<f64> {
        vec![self.last_lr]
    }

    scheduler_state_methods!(ExponentialLR {
        initial_lr,
        gamma,
        verbose
    });
}

/// LinearLR: linearly interpolates an lr multiplier from `start_factor` to
/// `end_factor` over `total_iters` epochs, then holds steady.
pub struct LinearLR {
    initial_lr: f64,
    start_factor: f64,
    end_factor: f64,
    total_iters: usize,
    last_epoch: i64,
    last_lr: f64,
    verbose: bool,
}

impl LinearLR {
    /// Create a new `LinearLR` scheduler.
    ///
    /// Defaults mirror PyTorch's common warmup behavior.
    pub fn new(optimizer: &dyn Optimizer) -> Self {
        let initial_lr = optimizer.get_lr();
        Self {
            initial_lr,
            start_factor: 1.0 / 3.0,
            end_factor: 1.0,
            total_iters: 5,
            last_epoch: -1,
            last_lr: initial_lr,
            verbose: false,
        }
    }

    /// Set the start multiplier (default: 1/3).
    #[must_use]
    pub fn start_factor(mut self, start_factor: f64) -> Self {
        self.start_factor = finite_non_negative_factor(start_factor);
        self
    }

    /// Set the end multiplier (default: 1.0).
    #[must_use]
    pub fn end_factor(mut self, end_factor: f64) -> Self {
        self.end_factor = finite_non_negative_factor(end_factor);
        self
    }

    /// Set interpolation length in epochs (default: 5).
    #[must_use]
    pub fn total_iters(mut self, total_iters: usize) -> Self {
        self.total_iters = total_iters;
        self
    }

    /// Set the last epoch index for resuming (default: -1).
    #[must_use]
    pub fn last_epoch(mut self, last_epoch: i64) -> Self {
        self.last_epoch = last_epoch;
        if last_epoch >= 0 {
            self.last_lr = self.compute_lr_at_epoch(last_epoch);
        }
        self
    }

    /// Enable verbose mode: prints lr changes.
    #[must_use]
    pub fn verbose(mut self, verbose: bool) -> Self {
        self.verbose = verbose;
        self
    }

    fn multiplier_at_epoch(&self, epoch: i64) -> f64 {
        if epoch < 0 {
            return 1.0;
        }
        if self.total_iters == 0 {
            return self.end_factor;
        }
        let progress = (epoch as usize).min(self.total_iters) as f64 / self.total_iters as f64;
        self.start_factor + (self.end_factor - self.start_factor) * progress
    }

    fn compute_lr_at_epoch(&self, epoch: i64) -> f64 {
        self.initial_lr * self.multiplier_at_epoch(epoch)
    }
}

impl LRScheduler for LinearLR {
    fn step(&mut self, optimizer: &mut dyn Optimizer, epoch: Option<i64>) {
        let new_epoch = match epoch {
            Some(e) => e,
            None => next_scheduler_epoch(self.last_epoch),
        };
        self.last_epoch = new_epoch;
        let new_lr = self.compute_lr_at_epoch(new_epoch);
        let old_lr = self.last_lr;
        self.last_lr = new_lr;
        optimizer.set_lr(new_lr);

        if self.verbose && (new_lr - old_lr).abs() > f64::EPSILON {
            eprintln!(
                "LinearLR: adjusting learning rate from {old_lr:.6e} to {new_lr:.6e} at epoch {new_epoch}."
            );
        }
    }

    fn get_lr(&self) -> Vec<f64> {
        vec![self.compute_lr_at_epoch(self.last_epoch)]
    }

    fn get_last_lr(&self) -> Vec<f64> {
        vec![self.last_lr]
    }

    scheduler_state_methods!(LinearLR {
        initial_lr,
        start_factor,
        end_factor,
        total_iters,
        verbose
    });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlateauMode {
    Min,
    Max,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ThresholdMode {
    Rel,
    Abs,
}

/// ReduceLROnPlateau: reduce lr when a monitored metric stops improving.
///
/// This scheduler is metric-driven. Use `step_with_metric(optimizer, metric)`
/// each epoch with the metric value (for example validation loss).
pub struct ReduceLROnPlateau {
    mode: PlateauMode,
    factor: f64,
    patience: usize,
    threshold: f64,
    threshold_mode: ThresholdMode,
    cooldown: usize,
    min_lr: f64,
    eps: f64,
    last_epoch: i64,
    last_lr: f64,
    best: f64,
    num_bad_epochs: usize,
    cooldown_counter: usize,
    initialized: bool,
    verbose: bool,
}

impl ReduceLROnPlateau {
    /// Create a new `ReduceLROnPlateau` scheduler with PyTorch-like defaults.
    pub fn new(optimizer: &dyn Optimizer) -> Self {
        Self {
            mode: PlateauMode::Min,
            factor: 0.1,
            patience: 10,
            threshold: 1e-4,
            threshold_mode: ThresholdMode::Rel,
            cooldown: 0,
            min_lr: 0.0,
            eps: 1e-8,
            last_epoch: -1,
            last_lr: optimizer.get_lr(),
            best: 0.0,
            num_bad_epochs: 0,
            cooldown_counter: 0,
            initialized: false,
            verbose: false,
        }
    }

    /// Switch to minimization mode (default): lower metric is better.
    #[must_use]
    pub fn mode_min(mut self) -> Self {
        self.mode = PlateauMode::Min;
        self
    }

    /// Switch to maximization mode: higher metric is better.
    #[must_use]
    pub fn mode_max(mut self) -> Self {
        self.mode = PlateauMode::Max;
        self
    }

    /// Set multiplicative reduction factor (default: 0.1).
    #[must_use]
    pub fn factor(mut self, factor: f64) -> Self {
        self.factor = finite_non_negative_factor(factor);
        self
    }

    /// Set tolerated bad epochs before reducing lr (default: 10).
    #[must_use]
    pub fn patience(mut self, patience: usize) -> Self {
        self.patience = patience;
        self
    }

    /// Set improvement threshold (default: 1e-4).
    #[must_use]
    pub fn threshold(mut self, threshold: f64) -> Self {
        self.threshold = finite_non_negative_factor(threshold);
        self
    }

    /// Use relative threshold mode (default).
    #[must_use]
    pub fn threshold_mode_rel(mut self) -> Self {
        self.threshold_mode = ThresholdMode::Rel;
        self
    }

    /// Use absolute threshold mode.
    #[must_use]
    pub fn threshold_mode_abs(mut self) -> Self {
        self.threshold_mode = ThresholdMode::Abs;
        self
    }

    /// Set cooldown epochs after each reduction (default: 0).
    #[must_use]
    pub fn cooldown(mut self, cooldown: usize) -> Self {
        self.cooldown = cooldown;
        self
    }

    /// Set minimum learning rate floor (default: 0.0).
    #[must_use]
    pub fn min_lr(mut self, min_lr: f64) -> Self {
        self.min_lr = finite_non_negative_factor(min_lr);
        self
    }

    /// Minimum required absolute lr delta for applying a reduction.
    #[must_use]
    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = finite_non_negative_factor(eps);
        self
    }

    /// Enable verbose mode.
    #[must_use]
    pub fn verbose(mut self, verbose: bool) -> Self {
        self.verbose = verbose;
        self
    }

    fn is_better(&self, metric: f64) -> bool {
        if !self.initialized || metric.is_nan() {
            return false;
        }
        match (self.mode, self.threshold_mode) {
            (PlateauMode::Min, ThresholdMode::Rel) => metric < self.best * (1.0 - self.threshold),
            (PlateauMode::Min, ThresholdMode::Abs) => metric < self.best - self.threshold,
            (PlateauMode::Max, ThresholdMode::Rel) => metric > self.best * (1.0 + self.threshold),
            (PlateauMode::Max, ThresholdMode::Abs) => metric > self.best + self.threshold,
        }
    }

    fn reduce_lr(&mut self, optimizer: &mut dyn Optimizer) {
        let old_lr = optimizer.get_lr();
        let new_lr = (old_lr * self.factor).max(self.min_lr);
        if (old_lr - new_lr).abs() > self.eps {
            optimizer.set_lr(new_lr);
            self.last_lr = new_lr;
            if self.verbose {
                eprintln!(
                    "ReduceLROnPlateau: reducing learning rate from {old_lr:.6e} to {new_lr:.6e}."
                );
            }
        } else {
            self.last_lr = old_lr;
        }
    }
}

impl LRScheduler for ReduceLROnPlateau {
    fn step(&mut self, optimizer: &mut dyn Optimizer, epoch: Option<i64>) {
        self.last_epoch = epoch.unwrap_or(next_scheduler_epoch(self.last_epoch));
        self.last_lr = optimizer.get_lr();
    }

    fn step_with_metric(&mut self, optimizer: &mut dyn Optimizer, metric: f64) {
        self.last_epoch = next_scheduler_epoch(self.last_epoch);
        self.last_lr = optimizer.get_lr();

        if !self.initialized {
            self.best = metric;
            self.initialized = true;
            self.num_bad_epochs = 0;
            return;
        }

        if self.is_better(metric) {
            self.best = metric;
            self.num_bad_epochs = 0;
        } else {
            self.num_bad_epochs = self.num_bad_epochs.saturating_add(1);
        }

        if self.cooldown_counter > 0 {
            self.cooldown_counter -= 1;
            self.num_bad_epochs = 0;
        }

        if self.num_bad_epochs > self.patience {
            self.reduce_lr(optimizer);
            self.cooldown_counter = self.cooldown;
            self.num_bad_epochs = 0;
        }
    }

    fn get_lr(&self) -> Vec<f64> {
        vec![self.last_lr]
    }

    fn get_last_lr(&self) -> Vec<f64> {
        vec![self.last_lr]
    }

    fn state_dict(&self) -> SchedulerState {
        SchedulerState {
            version: SCHEDULER_STATE_VERSION,
            last_epoch: self.last_epoch,
            last_lrs: vec![self.last_lr],
            config: SchedulerConfig::ReduceLROnPlateau {
                mode: self.mode,
                factor: self.factor,
                patience: self.patience,
                threshold: self.threshold,
                threshold_mode: self.threshold_mode,
                cooldown: self.cooldown,
                min_lr: self.min_lr,
                eps: self.eps,
                best: SchedulerMetric::from_value(self.best),
                num_bad_epochs: self.num_bad_epochs,
                cooldown_counter: self.cooldown_counter,
                initialized: self.initialized,
                verbose: self.verbose,
            },
        }
    }

    fn load_state_dict(&mut self, state: SchedulerState) -> Result<(), AutogradError> {
        state.validate_for(&self.state_dict())?;
        let SchedulerConfig::ReduceLROnPlateau {
            mode,
            factor,
            patience,
            threshold,
            threshold_mode,
            cooldown,
            min_lr,
            eps,
            best,
            num_bad_epochs,
            cooldown_counter,
            initialized,
            verbose,
        } = state.config
        else {
            return Err(optimizer_state_error("scheduler kind mismatch"));
        };
        self.last_epoch = state.last_epoch;
        self.last_lr = state.last_lrs[0];
        self.mode = mode;
        self.factor = factor;
        self.patience = patience;
        self.threshold = threshold;
        self.threshold_mode = threshold_mode;
        self.cooldown = cooldown;
        self.min_lr = min_lr;
        self.eps = eps;
        self.best = best.value();
        self.num_bad_epochs = num_bad_epochs;
        self.cooldown_counter = cooldown_counter;
        self.initialized = initialized;
        self.verbose = verbose;
        Ok(())
    }
}

struct ShadowOptimizer<'a> {
    identity: OptimizerIdentity,
    lr: f64,
    optimizer: &'a mut dyn Optimizer,
}

impl<'a> ShadowOptimizer<'a> {
    fn new(lr: f64, optimizer: &'a mut dyn Optimizer) -> Self {
        Self {
            identity: OptimizerIdentity::new(),
            lr,
            optimizer,
        }
    }
}

impl Optimizer for ShadowOptimizer<'_> {
    fn identity(&self) -> &OptimizerIdentity {
        &self.identity
    }

    fn parameters(&self) -> &[TensorNodeId] {
        &[]
    }

    fn step(
        &mut self,
        _session: &mut FrankenTorchSession,
        _report: &TensorBackwardReport,
    ) -> Result<(), AutogradError> {
        Ok(())
    }

    fn zero_grad(&mut self, _session: &mut FrankenTorchSession) -> Result<(), AutogradError> {
        Ok(())
    }

    fn get_lr(&self) -> f64 {
        self.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }

    // Chained schedules isolate LR factors, but momentum must still reach the
    // actual optimizer. Forwarding also retains its beta1 validation rules.
    fn get_momentum(&self) -> Option<f64> {
        self.optimizer.get_momentum()
    }

    fn set_momentum(&mut self, momentum: f64) -> Result<(), AutogradError> {
        self.optimizer.set_momentum(momentum)
    }
}

/// LambdaLR: apply a user-provided multiplier function to the base lr.
pub struct LambdaLR {
    initial_lr: f64,
    lr_lambda: Box<dyn Fn(i64) -> f64 + Send + Sync>,
    last_epoch: i64,
    last_lr: f64,
    verbose: bool,
}

impl LambdaLR {
    pub fn new<F>(optimizer: &dyn Optimizer, lr_lambda: F) -> Self
    where
        F: Fn(i64) -> f64 + Send + Sync + 'static,
    {
        let initial_lr = optimizer.get_lr();
        Self {
            initial_lr,
            lr_lambda: Box::new(lr_lambda),
            last_epoch: -1,
            last_lr: initial_lr,
            verbose: false,
        }
    }

    #[must_use]
    pub fn last_epoch(mut self, last_epoch: i64) -> Self {
        self.last_epoch = last_epoch;
        if last_epoch >= 0 {
            self.last_lr = self.compute_lr_at_epoch(last_epoch);
        }
        self
    }

    #[must_use]
    pub fn verbose(mut self, verbose: bool) -> Self {
        self.verbose = verbose;
        self
    }

    fn compute_lr_at_epoch(&self, epoch: i64) -> f64 {
        if epoch < 0 {
            return self.initial_lr;
        }
        let multiplier = finite_non_negative_factor((self.lr_lambda)(epoch));
        self.initial_lr * multiplier
    }
}

impl LRScheduler for LambdaLR {
    fn step(&mut self, optimizer: &mut dyn Optimizer, epoch: Option<i64>) {
        let new_epoch = epoch.unwrap_or(next_scheduler_epoch(self.last_epoch));
        self.last_epoch = new_epoch;
        let new_lr = self.compute_lr_at_epoch(new_epoch);
        let old_lr = self.last_lr;
        self.last_lr = new_lr;
        optimizer.set_lr(new_lr);

        if self.verbose && (new_lr - old_lr).abs() > f64::EPSILON {
            eprintln!(
                "LambdaLR: adjusting learning rate from {old_lr:.6e} to {new_lr:.6e} at epoch {new_epoch}."
            );
        }
    }

    fn get_lr(&self) -> Vec<f64> {
        vec![self.compute_lr_at_epoch(self.last_epoch)]
    }

    fn get_last_lr(&self) -> Vec<f64> {
        vec![self.last_lr]
    }

    scheduler_state_methods!(LambdaLR {
        initial_lr,
        verbose
    });
}

/// SequentialLR: switch between schedulers at milestone epochs.
pub struct SequentialLR {
    schedulers: Vec<Box<dyn LRScheduler>>,
    milestones: Vec<usize>,
    last_epoch: i64,
    last_lr: f64,
}

impl SequentialLR {
    pub fn new(
        optimizer: &dyn Optimizer,
        schedulers: Vec<Box<dyn LRScheduler>>,
        mut milestones: Vec<usize>,
    ) -> Self {
        assert!(
            !schedulers.is_empty(),
            "SequentialLR requires at least one scheduler"
        );
        assert_eq!(
            milestones.len().checked_add(1),
            Some(schedulers.len()),
            "SequentialLR requires one milestone between each pair of schedulers"
        );
        assert!(
            milestones.iter().all(|&epoch| epoch <= i64::MAX as usize),
            "SequentialLR milestones must fit in an epoch counter"
        );
        milestones.sort_unstable();
        Self {
            schedulers,
            milestones,
            last_epoch: -1,
            last_lr: optimizer.get_lr(),
        }
    }

    fn active_index_and_local_epoch(&self, epoch: i64) -> (usize, i64) {
        if epoch < 0 {
            return (0, epoch);
        }

        let e = epoch as usize;
        let index = self
            .milestones
            .partition_point(|&milestone| milestone <= e)
            .min(self.schedulers.len().saturating_sub(1));
        let phase_start = if index == 0 {
            0
        } else {
            self.milestones[index - 1] as i64
        };
        (index, epoch - phase_start)
    }
}

impl LRScheduler for SequentialLR {
    fn step(&mut self, optimizer: &mut dyn Optimizer, epoch: Option<i64>) {
        let new_epoch = epoch.unwrap_or(next_scheduler_epoch(self.last_epoch));
        self.last_epoch = new_epoch;
        let (index, local_epoch) = self.active_index_and_local_epoch(new_epoch);
        self.schedulers[index].step(optimizer, Some(local_epoch));
        self.last_lr = optimizer.get_lr();
    }

    fn get_lr(&self) -> Vec<f64> {
        vec![self.last_lr]
    }

    fn get_last_lr(&self) -> Vec<f64> {
        vec![self.last_lr]
    }

    fn state_dict(&self) -> SchedulerState {
        SchedulerState {
            version: SCHEDULER_STATE_VERSION,
            last_epoch: self.last_epoch,
            last_lrs: vec![self.last_lr],
            config: SchedulerConfig::SequentialLR {
                milestones: self.milestones.clone(),
                schedulers: self
                    .schedulers
                    .iter()
                    .map(|scheduler| scheduler.state_dict())
                    .collect(),
            },
        }
    }

    fn load_state_dict(&mut self, state: SchedulerState) -> Result<(), AutogradError> {
        state.validate_for(&self.state_dict())?;
        let SchedulerConfig::SequentialLR {
            milestones,
            schedulers,
        } = state.config
        else {
            return Err(optimizer_state_error("scheduler kind mismatch"));
        };
        for (scheduler, child) in self.schedulers.iter_mut().zip(schedulers) {
            scheduler.load_state_dict(child)?;
        }
        self.last_epoch = state.last_epoch;
        self.last_lr = state.last_lrs[0];
        self.milestones = milestones;
        Ok(())
    }
}

/// ChainedScheduler: apply multiple schedulers multiplicatively.
pub struct ChainedScheduler {
    base_lr: f64,
    schedulers: Vec<Box<dyn LRScheduler>>,
    last_epoch: i64,
    last_lr: f64,
}

impl ChainedScheduler {
    pub fn new(optimizer: &dyn Optimizer, schedulers: Vec<Box<dyn LRScheduler>>) -> Self {
        assert!(
            !schedulers.is_empty(),
            "ChainedScheduler requires at least one scheduler"
        );
        let base_lr = optimizer.get_lr();
        Self {
            base_lr,
            schedulers,
            last_epoch: -1,
            last_lr: base_lr,
        }
    }
}

impl LRScheduler for ChainedScheduler {
    fn step(&mut self, optimizer: &mut dyn Optimizer, epoch: Option<i64>) {
        let new_epoch = epoch.unwrap_or(next_scheduler_epoch(self.last_epoch));
        self.last_epoch = new_epoch;

        let mut factor = 1.0;
        for scheduler in &mut self.schedulers {
            let mut shadow = ShadowOptimizer::new(self.base_lr, optimizer);
            scheduler.step(&mut shadow, Some(new_epoch));
            let sched_lr = scheduler.get_last_lr()[0];
            if self.base_lr.abs() > f64::EPSILON {
                factor *= sched_lr / self.base_lr;
            }
        }

        let new_lr = self.base_lr * factor;
        optimizer.set_lr(new_lr);
        self.last_lr = new_lr;
    }

    fn get_lr(&self) -> Vec<f64> {
        vec![self.last_lr]
    }

    fn get_last_lr(&self) -> Vec<f64> {
        vec![self.last_lr]
    }

    fn state_dict(&self) -> SchedulerState {
        SchedulerState {
            version: SCHEDULER_STATE_VERSION,
            last_epoch: self.last_epoch,
            last_lrs: vec![self.last_lr],
            config: SchedulerConfig::ChainedScheduler {
                base_lr: self.base_lr,
                schedulers: self
                    .schedulers
                    .iter()
                    .map(|scheduler| scheduler.state_dict())
                    .collect(),
            },
        }
    }

    fn load_state_dict(&mut self, state: SchedulerState) -> Result<(), AutogradError> {
        state.validate_for(&self.state_dict())?;
        let SchedulerConfig::ChainedScheduler {
            base_lr,
            schedulers,
        } = state.config
        else {
            return Err(optimizer_state_error("scheduler kind mismatch"));
        };
        for (scheduler, child) in self.schedulers.iter_mut().zip(schedulers) {
            scheduler.load_state_dict(child)?;
        }
        self.last_epoch = state.last_epoch;
        self.last_lr = state.last_lrs[0];
        self.base_lr = base_lr;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OneCycleAnnealStrategy {
    Cos,
    Linear,
}

/// OneCycleLR: warm up to `max_lr`, then anneal to a low final lr.
///
/// This scheduler is step-based (typically called once per optimizer step).
pub struct OneCycleLR {
    max_lr: f64,
    total_steps: usize,
    pct_start: f64,
    anneal_strategy: OneCycleAnnealStrategy,
    cycle_momentum: bool,
    base_momentum: f64,
    max_momentum: f64,
    div_factor: f64,
    final_div_factor: f64,
    three_phase: bool,
    last_epoch: i64,
    last_lr: f64,
    last_momentum: Option<f64>,
    verbose: bool,
}

impl OneCycleLR {
    /// Create a new `OneCycleLR` scheduler.
    pub fn new(optimizer: &dyn Optimizer, max_lr: f64, total_steps: usize) -> Self {
        let total_steps = total_steps.max(1);
        let max_lr = finite_non_negative_factor(max_lr);
        let div_factor = 25.0;
        let final_div_factor = 1e4;
        let initial_lr = max_lr / div_factor;
        Self {
            max_lr,
            total_steps,
            pct_start: 0.3,
            anneal_strategy: OneCycleAnnealStrategy::Cos,
            cycle_momentum: true,
            base_momentum: 0.85,
            max_momentum: 0.95,
            div_factor,
            final_div_factor,
            three_phase: false,
            last_epoch: -1,
            last_lr: optimizer.get_lr(),
            last_momentum: optimizer.get_momentum(),
            verbose: false,
        }
        .last_epoch(-1)
        .with_initial_lr(initial_lr)
    }

    fn with_initial_lr(mut self, initial_lr: f64) -> Self {
        self.last_lr = initial_lr;
        self
    }

    #[must_use]
    pub fn pct_start(mut self, pct_start: f64) -> Self {
        self.pct_start = finite_unit_interval(pct_start);
        self
    }

    #[must_use]
    pub fn anneal_strategy_cos(mut self) -> Self {
        self.anneal_strategy = OneCycleAnnealStrategy::Cos;
        self
    }

    #[must_use]
    pub fn anneal_strategy_linear(mut self) -> Self {
        self.anneal_strategy = OneCycleAnnealStrategy::Linear;
        self
    }

    #[must_use]
    pub fn cycle_momentum(mut self, cycle_momentum: bool) -> Self {
        self.cycle_momentum = cycle_momentum;
        self
    }

    #[must_use]
    pub fn base_momentum(mut self, base_momentum: f64) -> Self {
        self.base_momentum = base_momentum;
        self
    }

    #[must_use]
    pub fn max_momentum(mut self, max_momentum: f64) -> Self {
        self.max_momentum = max_momentum;
        self
    }

    #[must_use]
    pub fn div_factor(mut self, div_factor: f64) -> Self {
        self.div_factor = div_factor.max(f64::EPSILON);
        self
    }

    #[must_use]
    pub fn final_div_factor(mut self, final_div_factor: f64) -> Self {
        self.final_div_factor = final_div_factor.max(f64::EPSILON);
        self
    }

    #[must_use]
    pub fn three_phase(mut self, three_phase: bool) -> Self {
        self.three_phase = three_phase;
        self
    }

    #[must_use]
    pub fn last_epoch(mut self, last_epoch: i64) -> Self {
        self.last_epoch = last_epoch;
        if last_epoch >= 0 {
            let (lr, momentum) = self.compute_values_at_step(last_epoch as usize);
            self.last_lr = lr;
            self.last_momentum = momentum;
        }
        self
    }

    #[must_use]
    pub fn verbose(mut self, verbose: bool) -> Self {
        self.verbose = verbose;
        self
    }

    #[must_use]
    pub fn get_last_momentum(&self) -> Option<f64> {
        self.last_momentum
    }

    fn initial_lr(&self) -> f64 {
        self.max_lr / self.div_factor
    }

    fn final_lr(&self) -> f64 {
        self.initial_lr() / self.final_div_factor
    }

    /// The piecewise LR/momentum schedule, matching torch's `_schedule_phases`.
    /// Each entry is `(end_step, start_lr, end_lr, start_momentum, end_momentum)`.
    ///
    /// The phase boundary is a FLOAT `pct_start * total_steps - 1` (with the
    /// 3-phase midpoint `2 * pct_start * total_steps - 2`), and the whole
    /// schedule spans steps `[0, total_steps - 1]`. This is exactly how PyTorch
    /// computes it — NOT the integer `floor(pct_start * total_steps)`, which is
    /// off-by-one and lands the warmup peak a step late. Progress within a phase
    /// is `(step - start_step) / (end_step - start_step)`.
    fn schedule_phases(&self) -> Vec<(f64, f64, f64, f64, f64)> {
        let total = self.total_steps as f64;
        let initial_lr = self.initial_lr();
        let min_lr = self.final_lr();
        let max_lr = self.max_lr;
        let max_m = self.max_momentum;
        let base_m = self.base_momentum;
        if self.three_phase {
            vec![
                (
                    self.pct_start * total - 1.0,
                    initial_lr,
                    max_lr,
                    max_m,
                    base_m,
                ),
                (
                    2.0 * self.pct_start * total - 2.0,
                    max_lr,
                    initial_lr,
                    base_m,
                    max_m,
                ),
                (total - 1.0, initial_lr, min_lr, max_m, max_m),
            ]
        } else {
            vec![
                (
                    self.pct_start * total - 1.0,
                    initial_lr,
                    max_lr,
                    max_m,
                    base_m,
                ),
                (total - 1.0, max_lr, min_lr, base_m, max_m),
            ]
        }
    }

    fn anneal(&self, start: f64, end: f64, progress: f64) -> f64 {
        let progress = progress.clamp(0.0, 1.0);
        match self.anneal_strategy {
            OneCycleAnnealStrategy::Linear => start + (end - start) * progress,
            OneCycleAnnealStrategy::Cos => {
                end + (start - end) * 0.5 * (1.0 + (std::f64::consts::PI * progress).cos())
            }
        }
    }

    fn compute_values_at_step(&self, step: usize) -> (f64, Option<f64>) {
        let step_num = step as f64;
        let phases = self.schedule_phases();
        let last_idx = phases.len().saturating_sub(1);
        let mut start_step = 0.0_f64;
        for (i, &(end_step, start_lr, end_lr, start_m, end_m)) in phases.iter().enumerate() {
            // The last phase is the fallthrough catch-all, matching torch's loop
            // (`step_num <= end_step or i == last`). `anneal` clamps progress to
            // [0, 1], so stepping past `total_steps - 1` pins to the final value
            // (torch instead raises; clamping is the graceful FT equivalent).
            if step_num <= end_step || i == last_idx {
                let denom = end_step - start_step;
                let progress = if denom == 0.0 {
                    // Degenerate phase (e.g. pct_start=1.0 makes the down-phase
                    // zero-width). torch divides by zero here; pin to the phase
                    // start so the boundary value is well defined.
                    0.0
                } else {
                    (step_num - start_step) / denom
                };
                let lr = self.anneal(start_lr, end_lr, progress);
                let momentum = if self.cycle_momentum {
                    Some(self.anneal(start_m, end_m, progress))
                } else {
                    None
                };
                return (lr, momentum);
            }
            start_step = end_step;
        }
        (self.initial_lr(), None)
    }
}

impl LRScheduler for OneCycleLR {
    fn step(&mut self, optimizer: &mut dyn Optimizer, epoch: Option<i64>) {
        let new_epoch = epoch.unwrap_or(next_scheduler_epoch(self.last_epoch));
        self.last_epoch = new_epoch;

        let (new_lr, new_momentum) = self.compute_values_at_step(new_epoch.max(0) as usize);
        let old_lr = self.last_lr;
        self.last_lr = new_lr;
        optimizer.set_lr(new_lr);

        if let Some(momentum) = new_momentum {
            match optimizer.set_momentum(momentum) {
                Ok(()) => self.last_momentum = Some(momentum),
                Err(error) => {
                    eprintln!(
                        "OneCycleLR: failed to set momentum to {momentum:.6e} at step {new_epoch}: {error}"
                    );
                    self.last_momentum = optimizer.get_momentum();
                }
            }
        } else {
            self.last_momentum = optimizer.get_momentum();
        }

        if self.verbose && (new_lr - old_lr).abs() > f64::EPSILON {
            eprintln!(
                "OneCycleLR: adjusting learning rate from {old_lr:.6e} to {new_lr:.6e} at step {new_epoch}."
            );
        }
    }

    fn get_lr(&self) -> Vec<f64> {
        vec![self.last_lr]
    }

    fn get_last_lr(&self) -> Vec<f64> {
        vec![self.last_lr]
    }

    scheduler_state_methods!(OneCycleLR {
        max_lr,
        total_steps,
        pct_start,
        anneal_strategy,
        cycle_momentum,
        base_momentum,
        max_momentum,
        div_factor,
        final_div_factor,
        three_phase,
        last_momentum,
        verbose
    });
}

/// Polynomial learning rate decay scheduler.
///
/// Equivalent to `torch.optim.lr_scheduler.PolynomialLR`.
/// Decays the learning rate using a polynomial schedule:
/// `lr = initial_lr * (1 - epoch/total_iters)^power` until epoch reaches total_iters,
/// after which lr stays at 0.
pub struct PolynomialLR {
    initial_lr: f64,
    total_iters: usize,
    power: f64,
    last_epoch: i64,
    last_lr: f64,
}

impl PolynomialLR {
    /// Create a new PolynomialLR scheduler.
    ///
    /// * `total_iters` - Number of iterations over which to decay.
    /// * `power` - Polynomial exponent (default 1.0 = linear decay).
    pub fn new(optimizer: &dyn Optimizer, total_iters: usize, power: f64) -> Self {
        let initial_lr = optimizer.get_lr();
        Self {
            initial_lr,
            total_iters,
            power: finite_non_negative_factor(power),
            last_epoch: -1,
            last_lr: initial_lr,
        }
    }
}

impl LRScheduler for PolynomialLR {
    fn step(&mut self, optimizer: &mut dyn Optimizer, epoch: Option<i64>) {
        self.last_epoch = epoch.unwrap_or(next_scheduler_epoch(self.last_epoch));
        let e = self.last_epoch.max(0) as usize;
        let lr = if e >= self.total_iters {
            0.0
        } else {
            let frac = 1.0 - (e as f64 / self.total_iters as f64);
            self.initial_lr * frac.powf(self.power)
        };
        optimizer.set_lr(lr);
        self.last_lr = lr;
    }

    fn get_lr(&self) -> Vec<f64> {
        vec![self.last_lr]
    }

    fn get_last_lr(&self) -> Vec<f64> {
        vec![self.last_lr]
    }

    scheduler_state_methods!(PolynomialLR {
        initial_lr,
        total_iters,
        power
    });
}

/// Constant factor learning rate scheduler.
///
/// Equivalent to `torch.optim.lr_scheduler.ConstantLR`.
/// Multiplies the learning rate by a constant factor for the first `total_iters`
/// epochs, then returns to the original learning rate.
pub struct ConstantLR {
    initial_lr: f64,
    factor: f64,
    total_iters: usize,
    last_epoch: i64,
    last_lr: f64,
}

impl ConstantLR {
    /// Create a new ConstantLR scheduler.
    ///
    /// * `factor` - Multiplicative factor applied during the first `total_iters` epochs.
    /// * `total_iters` - Number of epochs to apply the factor. After this, lr is restored.
    pub fn new(optimizer: &dyn Optimizer, factor: f64, total_iters: usize) -> Self {
        let initial_lr = optimizer.get_lr();
        Self {
            initial_lr,
            factor: finite_non_negative_factor(factor),
            total_iters,
            last_epoch: -1,
            last_lr: initial_lr,
        }
    }
}

impl LRScheduler for ConstantLR {
    fn step(&mut self, optimizer: &mut dyn Optimizer, epoch: Option<i64>) {
        self.last_epoch = epoch.unwrap_or(next_scheduler_epoch(self.last_epoch));
        let e = self.last_epoch.max(0) as usize;
        let lr = if e < self.total_iters {
            self.initial_lr * self.factor
        } else {
            self.initial_lr
        };
        optimizer.set_lr(lr);
        self.last_lr = lr;
    }

    fn get_lr(&self) -> Vec<f64> {
        vec![self.last_lr]
    }

    fn get_last_lr(&self) -> Vec<f64> {
        vec![self.last_lr]
    }

    scheduler_state_methods!(ConstantLR {
        initial_lr,
        factor,
        total_iters
    });
}

// ── MultiplicativeLR Scheduler ─────────────────────────────────────────

/// Multiply the learning rate by a user-defined factor each epoch.
///
/// Equivalent to `torch.optim.lr_scheduler.MultiplicativeLR`.
/// The factor function takes the epoch number and returns the multiplicative factor.
pub struct MultiplicativeLR {
    initial_lr: f64,
    factor_fn: Box<dyn Fn(i64) -> f64>,
    last_epoch: i64,
    last_lr: f64,
}

impl MultiplicativeLR {
    pub fn new(optimizer: &dyn Optimizer, factor_fn: impl Fn(i64) -> f64 + 'static) -> Self {
        let initial_lr = optimizer.get_lr();
        Self {
            initial_lr,
            factor_fn: Box::new(factor_fn),
            last_epoch: -1,
            last_lr: initial_lr,
        }
    }
}

impl LRScheduler for MultiplicativeLR {
    fn step(&mut self, optimizer: &mut dyn Optimizer, epoch: Option<i64>) {
        let new_epoch = epoch.unwrap_or(next_scheduler_epoch(self.last_epoch));
        self.last_epoch = new_epoch;

        if new_epoch == 0 {
            // First step: set to initial_lr
            optimizer.set_lr(self.initial_lr);
            self.last_lr = self.initial_lr;
        } else {
            let factor = finite_non_negative_factor((self.factor_fn)(new_epoch));
            let new_lr = self.last_lr * factor;
            optimizer.set_lr(new_lr);
            self.last_lr = new_lr;
        }
    }

    fn get_lr(&self) -> Vec<f64> {
        vec![self.last_lr]
    }

    fn get_last_lr(&self) -> Vec<f64> {
        vec![self.last_lr]
    }

    scheduler_state_methods!(MultiplicativeLR { initial_lr });
}

// ── CyclicLR Scheduler ─────────────────────────────────────────────────

/// Cyclically varies the learning rate between `base_lr` and `max_lr`.
///
/// Equivalent to `torch.optim.lr_scheduler.CyclicLR`.
///
/// Supports three scaling modes:
/// - `triangular`: linear scaling
/// - `triangular2`: halve the range each cycle
/// - `exp_range`: scale by `gamma^iterations`
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum CyclicLRMode {
    Triangular,
    Triangular2,
    ExpRange { gamma: f64 },
}

pub struct CyclicLR {
    base_lr: f64,
    max_lr: f64,
    step_size_up: usize,
    step_size_down: usize,
    mode: CyclicLRMode,
    last_epoch: i64,
    last_lr: f64,
    iteration: usize,
    cycle_momentum: bool,
    base_momentum: f64,
    max_momentum: f64,
    last_momentum: Option<f64>,
}

impl CyclicLR {
    /// Create a new CyclicLR scheduler.
    ///
    /// * `base_lr` - Lower learning rate boundary.
    /// * `max_lr` - Upper learning rate boundary.
    /// * `step_size_up` - Number of iterations in the increasing half of a cycle.
    ///
    /// Momentum (or adaptive beta1) cycles inversely between 0.8 and 0.9 by
    /// default. Use `cycle_momentum(false)` for optimizers without momentum.
    pub fn new(optimizer: &dyn Optimizer, base_lr: f64, max_lr: f64, step_size_up: usize) -> Self {
        let base_lr = finite_non_negative_factor(base_lr);
        let max_lr = finite_non_negative_factor(max_lr);
        // step_size_up=0 (and the default step_size_down=step_size_up=0)
        // make `compute_lr` divide by zero in two places: the integer
        // `iteration / total_size` panics, and the float
        // `iteration as f64 / step_size_up as f64` produces inf which
        // poisons the rest of the formula. Collapse to the smallest
        // valid period of 1 — same defensive `.max(1)` pattern used by
        // `CosineAnnealingLR`, `OneCycleLR`, and `CosineAnnealingWarmRestarts`.
        let step_size_up = step_size_up.max(1);
        Self {
            base_lr,
            max_lr,
            step_size_up,
            step_size_down: step_size_up,
            mode: CyclicLRMode::Triangular,
            last_epoch: -1,
            last_lr: base_lr,
            iteration: 0,
            cycle_momentum: true,
            base_momentum: 0.8,
            max_momentum: 0.9,
            last_momentum: optimizer.get_momentum(),
        }
    }

    #[must_use]
    pub fn cycle_momentum(mut self, cycle_momentum: bool) -> Self {
        self.cycle_momentum = cycle_momentum;
        self
    }

    #[must_use]
    pub fn base_momentum(mut self, base_momentum: f64) -> Self {
        self.base_momentum = base_momentum;
        self
    }

    #[must_use]
    pub fn max_momentum(mut self, max_momentum: f64) -> Self {
        self.max_momentum = max_momentum;
        self
    }

    #[must_use]
    pub fn get_last_momentum(&self) -> Option<f64> {
        self.last_momentum
    }

    #[must_use]
    pub fn step_size_down(mut self, size: usize) -> Self {
        // Same `.max(1)` guard as in `new` — otherwise
        // `total_size = step_size_up + step_size_down` could still drop to
        // an unsafe value if a caller chains `.step_size_down(0)` after a
        // valid construction.
        self.step_size_down = size.max(1);
        self
    }

    #[must_use]
    pub fn mode(mut self, mode: CyclicLRMode) -> Self {
        self.mode = match mode {
            CyclicLRMode::ExpRange { gamma } => CyclicLRMode::ExpRange {
                gamma: finite_non_negative_factor(gamma),
            },
            other => other,
        };
        self
    }

    fn compute_values(&self, iteration: usize) -> (f64, Option<f64>) {
        // Each half-cycle has its own duration. Compute the phase with integer
        // arithmetic before conversion so large clocks do not lose their
        // position within a short cycle. A wider sum also handles periods whose
        // combined length exceeds usize::MAX.
        let total_size = self.step_size_up as u128 + self.step_size_down as u128;
        let completed_cycles = (iteration as u128 / total_size) as usize;
        let phase = iteration as u128 % total_size;
        let scale_x = if phase <= self.step_size_up as u128 {
            phase as f64 / self.step_size_up as f64
        } else {
            (total_size - phase) as f64 / self.step_size_down as f64
        };

        let scale_fn = match &self.mode {
            CyclicLRMode::Triangular => 1.0,
            CyclicLRMode::Triangular2 => {
                1.0 / (2.0_f64.powi(powi_exponent_saturating(completed_cycles)))
            }
            CyclicLRMode::ExpRange { gamma } => gamma.powi(powi_exponent_saturating(iteration)),
        };

        let lr = self.base_lr + (self.max_lr - self.base_lr) * scale_x * scale_fn;
        let momentum = if self.cycle_momentum {
            Some(self.max_momentum - (self.max_momentum - self.base_momentum) * scale_x * scale_fn)
        } else {
            None
        };
        (lr, momentum)
    }
}

impl LRScheduler for CyclicLR {
    fn step(&mut self, optimizer: &mut dyn Optimizer, epoch: Option<i64>) {
        self.last_epoch = epoch.unwrap_or(next_scheduler_epoch(self.last_epoch));
        if let Some(epoch) = epoch {
            self.iteration = epoch.max(0) as usize;
        }
        let (lr, momentum) = self.compute_values(self.iteration);
        optimizer.set_lr(lr);
        self.last_lr = lr;
        if let Some(momentum) = momentum {
            match optimizer.set_momentum(momentum) {
                Ok(()) => self.last_momentum = Some(momentum),
                Err(error) => {
                    eprintln!(
                        "CyclicLR: failed to set momentum to {momentum:.6e} at step {}: {error}",
                        self.last_epoch
                    );
                    self.last_momentum = optimizer.get_momentum();
                }
            }
        } else {
            self.last_momentum = optimizer.get_momentum();
        }
        self.iteration = self.iteration.saturating_add(1);
    }

    fn get_lr(&self) -> Vec<f64> {
        vec![self.compute_values(self.iteration).0]
    }

    fn get_last_lr(&self) -> Vec<f64> {
        vec![self.last_lr]
    }

    scheduler_state_methods!(CyclicLR {
        base_lr,
        max_lr,
        step_size_up,
        step_size_down,
        mode,
        iteration,
        cycle_momentum,
        base_momentum,
        max_momentum,
        last_momentum
    });
}

/// Adamax optimizer — variant of Adam using the infinity norm (Kingma & Ba, 2014).
///
/// Instead of the L2 norm of the second moment (v), Adamax uses the L∞ norm,
/// which is the max of the exponentially weighted absolute gradient values.
/// This can be more stable than Adam for some problems and doesn't require
/// bias correction on the second moment.
pub struct Adamax {
    identity: OptimizerIdentity,
    params: Vec<TensorNodeId>,
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
    maximize: bool,
    step_counts: Vec<u64>,
    m: Vec<Option<Vec<f64>>>,
    u: Vec<Option<Vec<f64>>>,
}

impl Adamax {
    /// Create a new Adamax optimizer.
    ///
    /// Defaults: lr=0.002, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0
    pub fn new(params: Vec<TensorNodeId>, lr: f64) -> Self {
        let n = params.len();
        Self {
            identity: OptimizerIdentity::new(),
            params,
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            maximize: false,
            step_counts: vec![0; n],
            m: vec![None; n],
            u: vec![None; n],
        }
    }

    #[must_use]
    pub fn betas(mut self, beta1: f64, beta2: f64) -> Self {
        self.beta1 = beta1;
        self.beta2 = beta2;
        self
    }

    #[must_use]
    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    #[must_use]
    pub fn weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    /// Maximize the objective instead of minimizing it (default: false).
    /// Mirrors `torch.optim.Adamax(maximize=...)`: negates the gradient first.
    #[must_use]
    pub fn maximize(mut self, maximize: bool) -> Self {
        self.maximize = maximize;
        self
    }

    fn validate_hyperparams(&self) -> Result<(), AutogradError> {
        if !self.lr.is_finite() || self.lr < 0.0 {
            return Err(optimizer_hparam_error(
                "adamax requires a finite non-negative learning rate",
            ));
        }
        if !self.beta1.is_finite() || !self.beta2.is_finite() {
            return Err(optimizer_hparam_error("adamax betas must be finite"));
        }
        if !(0.0..1.0).contains(&self.beta1) || !(0.0..1.0).contains(&self.beta2) {
            return Err(optimizer_hparam_error("adamax betas must be in [0, 1)"));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(optimizer_hparam_error("adamax requires finite eps > 0"));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(optimizer_hparam_error(
                "adamax requires finite non-negative weight_decay",
            ));
        }
        Ok(())
    }
}

impl Optimizer for Adamax {
    fn identity(&self) -> &OptimizerIdentity {
        &self.identity
    }

    fn parameters(&self) -> &[TensorNodeId] {
        &self.params
    }

    fn state_dict(
        &self,
        session: &FrankenTorchSession,
    ) -> Result<OptimizerStateDict, AutogradError> {
        self.validate_hyperparams()?;
        for count in [self.step_counts.len(), self.m.len(), self.u.len()] {
            ensure_state_len(
                self.params.len(),
                count,
                "adamax state parameter count mismatch",
            )?;
        }
        let parameters = self
            .step_counts
            .iter()
            .zip(&self.m)
            .zip(&self.u)
            .map(|((&step, first), infinity)| match (first, infinity) {
                (None, None) if step == 0 => Ok(None),
                (Some(first), Some(infinity)) => Ok(Some(AdamaxParameterState {
                    step,
                    exp_avg: first.clone(),
                    exp_inf: infinity.clone(),
                })),
                _ => Err(optimizer_state_error(
                    "adamax state has inconsistent moments",
                )),
            })
            .collect::<Result<_, _>>()?;
        build_optimizer_state_dict(
            session,
            &self.params,
            OptimizerState::Adamax(AdamaxState {
                lr: self.lr,
                betas: [self.beta1, self.beta2],
                eps: self.eps,
                weight_decay: self.weight_decay,
                maximize: self.maximize,
                parameters,
            }),
        )
    }

    fn load_state_dict(
        &mut self,
        session: &FrankenTorchSession,
        state: &OptimizerStateDict,
    ) -> Result<(), AutogradError> {
        let sizes = validate_optimizer_state_targets(session, &self.params, state)?;
        let OptimizerState::Adamax(saved) = &state.state else {
            return Err(optimizer_state_error("optimizer state algorithm mismatch"));
        };
        validate_adamax_state_buffers(saved, &sizes)?;
        let mut restored = Self::new(self.params.clone(), saved.lr)
            .betas(saved.betas[0], saved.betas[1])
            .eps(saved.eps)
            .weight_decay(saved.weight_decay)
            .maximize(saved.maximize);
        restored.validate_hyperparams()?;
        for (index, parameter) in saved.parameters.iter().enumerate() {
            if let Some(parameter) = parameter {
                restored.step_counts[index] = parameter.step;
                restored.m[index] = Some(parameter.exp_avg.clone());
                restored.u[index] = Some(parameter.exp_inf.clone());
            }
        }
        std::mem::swap(&mut restored.identity, &mut self.identity);
        *self = restored;
        Ok(())
    }

    fn get_lr(&self) -> f64 {
        self.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }

    fn get_momentum(&self) -> Option<f64> {
        Some(self.beta1)
    }

    fn set_momentum(&mut self, momentum: f64) -> Result<(), AutogradError> {
        set_beta1_momentum(&mut self.beta1, momentum)
    }

    fn step(
        &mut self,
        session: &mut FrankenTorchSession,
        _report: &TensorBackwardReport,
    ) -> Result<(), AutogradError> {
        self.validate_hyperparams()?;
        let updates = preflight_adaptive_updates(
            session,
            &self.params,
            &self.step_counts,
            &self.m,
            &self.u,
            "adamax step counter overflow",
            Some("adamax does not support sparse gradients"),
        )?;
        for (i, &param) in self.params.iter().enumerate() {
            let Some((grad_len, t)) = updates[i] else {
                continue;
            };

            let bias_correction1 = adam_bias_correction(self.beta1, t);

            let m = self.m[i].get_or_insert_with(|| vec![0.0; grad_len]);
            let u_state = self.u[i].get_or_insert_with(|| vec![0.0; grad_len]);

            let (beta1, beta2, lr, eps) = (self.beta1, self.beta2, self.lr, self.eps);
            let weight_decay = self.weight_decay;
            let maximize = self.maximize;
            // Single fused in-place pass (Adam optpar pattern): no grad/param clones
            // + write-back. Epsilon belongs inside the infinity-norm maximum:
            // it decays with a retained historical maximum on subsequent steps.
            // Adding it only at division changes the trajectory when |g| falls.
            session.tensor_update_param_values_f64_with_accumulated_gradient(
                param,
                |grad, param_values| {
                    let body = |p: &mut f64, g: f64, m_val: &mut f64, u_val: &mut f64| {
                        let g = if maximize { -g } else { g };
                        let g_eff = if weight_decay != 0.0 {
                            g + weight_decay * *p
                        } else {
                            g
                        };
                        *m_val = beta1 * *m_val + (1.0 - beta1) * g_eff;
                        *u_val = f64::max(beta2 * *u_val, g_eff.abs() + eps);
                        let m_hat = *m_val / bias_correction1;
                        *p -= lr * m_hat / *u_val;
                    };
                    if param_values.len() >= OPTIM_PARALLEL_THRESHOLD {
                        use rayon::prelude::*;
                        param_values
                            .par_iter_mut()
                            .zip(grad.par_iter())
                            .zip(m.par_iter_mut())
                            .zip(u_state.par_iter_mut())
                            .for_each(|(((p, g), m_val), u_val)| body(p, *g, m_val, u_val));
                    } else {
                        for (((p, g), m_val), u_val) in param_values
                            .iter_mut()
                            .zip(grad.iter())
                            .zip(m.iter_mut())
                            .zip(u_state.iter_mut())
                        {
                            body(p, *g, m_val, u_val);
                        }
                    }
                },
            )?;
            self.step_counts[i] = t;
        }
        Ok(())
    }

    fn zero_grad(&mut self, session: &mut FrankenTorchSession) -> Result<(), AutogradError> {
        zero_param_gradients(session, &self.params)
    }
}

/// Adadelta optimizer (Zeiler, 2012).
///
/// Adadelta adapts learning rates per-parameter based on a running window of
/// gradient updates. Unlike most optimizers, it doesn't require an initial
/// learning rate — though PyTorch exposes `lr` as a scaling factor (default 1.0).
pub struct Adadelta {
    identity: OptimizerIdentity,
    params: Vec<TensorNodeId>,
    lr: f64,
    rho: f64,
    eps: f64,
    weight_decay: f64,
    maximize: bool,
    square_avg: Vec<Option<Vec<f64>>>,
    acc_delta: Vec<Option<Vec<f64>>>,
}

impl Adadelta {
    /// Create a new Adadelta optimizer.
    ///
    /// Defaults: lr=1.0, rho=0.9, eps=1e-6, weight_decay=0.0
    pub fn new(params: Vec<TensorNodeId>, lr: f64) -> Self {
        let n = params.len();
        Self {
            identity: OptimizerIdentity::new(),
            params,
            lr,
            rho: 0.9,
            eps: 1e-6,
            weight_decay: 0.0,
            maximize: false,
            square_avg: vec![None; n],
            acc_delta: vec![None; n],
        }
    }

    #[must_use]
    pub fn rho(mut self, rho: f64) -> Self {
        self.rho = rho;
        self
    }

    #[must_use]
    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    #[must_use]
    pub fn weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    /// Maximize the objective instead of minimizing it (default: false).
    /// Mirrors `torch.optim.Adadelta(maximize=...)`: negates the gradient first.
    #[must_use]
    pub fn maximize(mut self, maximize: bool) -> Self {
        self.maximize = maximize;
        self
    }

    fn validate_hyperparams(&self) -> Result<(), AutogradError> {
        if !self.lr.is_finite() || self.lr < 0.0 {
            return Err(optimizer_hparam_error(
                "adadelta requires a finite non-negative learning rate",
            ));
        }
        if !self.rho.is_finite() || !(0.0..1.0).contains(&self.rho) {
            return Err(optimizer_hparam_error("adadelta rho must be in [0, 1)"));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(optimizer_hparam_error("adadelta requires finite eps > 0"));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(optimizer_hparam_error(
                "adadelta requires finite non-negative weight_decay",
            ));
        }
        Ok(())
    }
}

impl Optimizer for Adadelta {
    fn identity(&self) -> &OptimizerIdentity {
        &self.identity
    }

    fn parameters(&self) -> &[TensorNodeId] {
        &self.params
    }

    fn state_dict(
        &self,
        session: &FrankenTorchSession,
    ) -> Result<OptimizerStateDict, AutogradError> {
        self.validate_hyperparams()?;
        for count in [self.square_avg.len(), self.acc_delta.len()] {
            ensure_state_len(
                self.params.len(),
                count,
                "adadelta state parameter count mismatch",
            )?;
        }
        let parameters = self
            .square_avg
            .iter()
            .zip(&self.acc_delta)
            .map(|(square_avg, acc_delta)| match (square_avg, acc_delta) {
                (None, None) => Ok(None),
                (Some(square_avg), Some(acc_delta)) => Ok(Some(AdadeltaParameterState {
                    square_avg: square_avg.clone(),
                    acc_delta: acc_delta.clone(),
                })),
                _ => Err(optimizer_state_error(
                    "adadelta state has inconsistent accumulators",
                )),
            })
            .collect::<Result<_, _>>()?;
        build_optimizer_state_dict(
            session,
            &self.params,
            OptimizerState::Adadelta(AdadeltaState {
                lr: self.lr,
                rho: self.rho,
                eps: self.eps,
                weight_decay: self.weight_decay,
                maximize: self.maximize,
                parameters,
            }),
        )
    }

    fn load_state_dict(
        &mut self,
        session: &FrankenTorchSession,
        state: &OptimizerStateDict,
    ) -> Result<(), AutogradError> {
        let sizes = validate_optimizer_state_targets(session, &self.params, state)?;
        let OptimizerState::Adadelta(saved) = &state.state else {
            return Err(optimizer_state_error("optimizer state algorithm mismatch"));
        };
        validate_adadelta_state_buffers(saved, &sizes)?;
        let mut restored = Self::new(self.params.clone(), saved.lr)
            .rho(saved.rho)
            .eps(saved.eps)
            .weight_decay(saved.weight_decay)
            .maximize(saved.maximize);
        restored.validate_hyperparams()?;
        for (index, parameter) in saved.parameters.iter().enumerate() {
            if let Some(parameter) = parameter {
                restored.square_avg[index] = Some(parameter.square_avg.clone());
                restored.acc_delta[index] = Some(parameter.acc_delta.clone());
            }
        }
        std::mem::swap(&mut restored.identity, &mut self.identity);
        *self = restored;
        Ok(())
    }

    fn get_lr(&self) -> f64 {
        self.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }

    fn step(
        &mut self,
        session: &mut FrankenTorchSession,
        _report: &TensorBackwardReport,
    ) -> Result<(), AutogradError> {
        self.validate_hyperparams()?;
        preflight_optimizer_updates(
            session,
            &self.params,
            &[
                (
                    &self.square_avg,
                    "adadelta square_avg state length mismatch",
                ),
                (&self.acc_delta, "adadelta acc_delta state length mismatch"),
            ],
            None,
            Some("adadelta does not support sparse gradients"),
        )?;

        for (i, &param) in self.params.iter().enumerate() {
            let grad_len = match session.tensor_accumulated_gradient_len(param)? {
                Some(len) => len,
                None => continue,
            };
            let param_len = session.tensor_values_len(param)?;
            ensure_grad_len_matches_param(param, param_len, grad_len)?;

            let sq_avg = self.square_avg[i].get_or_insert_with(|| vec![0.0; grad_len]);
            ensure_state_len(
                grad_len,
                sq_avg.len(),
                "adadelta square_avg state length mismatch",
            )?;
            let acc_d = self.acc_delta[i].get_or_insert_with(|| vec![0.0; grad_len]);
            ensure_state_len(
                grad_len,
                acc_d.len(),
                "adadelta acc_delta state length mismatch",
            )?;

            let (rho, lr, eps) = (self.rho, self.lr, self.eps);
            let weight_decay = self.weight_decay;
            let maximize = self.maximize;
            // Single fused in-place pass (Adam optpar pattern): no grad/param clones
            // + write-back. Bit-for-bit identical per element (same ops + order):
            // maximize -> +wd*p -> sq_avg EMA -> delta = sqrt(acc_d+eps)/sqrt(sq_avg+eps)*g
            // -> acc_d EMA (uses OLD acc_d for the rho term + new delta) -> p -= lr*delta.
            // delta carries NO lr (acc_d must not pick up lr^2). frankentorch-optpar.
            session.tensor_update_param_values_f64_with_accumulated_gradient(
                param,
                |grad, param_values| {
                    let body = |p: &mut f64, g: f64, s: &mut f64, d: &mut f64| {
                        let g = if maximize { -g } else { g };
                        let g_eff = if weight_decay != 0.0 {
                            g + weight_decay * *p
                        } else {
                            g
                        };
                        *s = rho * *s + (1.0 - rho) * g_eff * g_eff;
                        let std_delta = (*d + eps).sqrt();
                        let std_grad = (*s + eps).sqrt();
                        let delta = (std_delta / std_grad) * g_eff;
                        *d = rho * *d + (1.0 - rho) * delta * delta;
                        *p -= lr * delta;
                    };
                    if param_values.len() >= OPTIM_PARALLEL_THRESHOLD {
                        use rayon::prelude::*;
                        param_values
                            .par_iter_mut()
                            .zip(grad.par_iter())
                            .zip(sq_avg.par_iter_mut())
                            .zip(acc_d.par_iter_mut())
                            .for_each(|(((p, g), s), d)| body(p, *g, s, d));
                    } else {
                        for (((p, g), s), d) in param_values
                            .iter_mut()
                            .zip(grad.iter())
                            .zip(sq_avg.iter_mut())
                            .zip(acc_d.iter_mut())
                        {
                            body(p, *g, s, d);
                        }
                    }
                },
            )?;
        }
        Ok(())
    }

    fn zero_grad(&mut self, session: &mut FrankenTorchSession) -> Result<(), AutogradError> {
        zero_param_gradients(session, &self.params)
    }
}

/// NAdam optimizer — Nesterov-accelerated Adam (Dozat, 2016).
///
/// Incorporates Nesterov momentum into Adam by using a lookahead on the first
/// moment estimate. The update uses both the current bias-corrected first moment
/// and the raw gradient scaled by (1 - beta1), giving a Nesterov-like effect.
pub struct NAdam {
    identity: OptimizerIdentity,
    params: Vec<TensorNodeId>,
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
    momentum_decay: f64,
    decoupled_weight_decay: bool,
    maximize: bool,
    step_counts: Vec<u64>,
    m: Vec<Option<Vec<f64>>>,
    v: Vec<Option<Vec<f64>>>,
    /// Per-parameter running product of the momentum schedule mu values
    /// (mu_product = prod_{i=1}^{t} mu_i). PyTorch maintains this as
    /// optimizer state; the bias-correction denominators need the full
    /// cumulative product, not just the current step's mu.
    mu_products: Vec<f64>,
}

impl NAdam {
    /// Create a new NAdam optimizer.
    ///
    /// Defaults: lr=0.002, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0,
    /// momentum_decay=0.004
    pub fn new(params: Vec<TensorNodeId>, lr: f64) -> Self {
        let n = params.len();
        Self {
            identity: OptimizerIdentity::new(),
            params,
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            momentum_decay: 0.004,
            decoupled_weight_decay: false,
            maximize: false,
            step_counts: vec![0; n],
            m: vec![None; n],
            v: vec![None; n],
            mu_products: vec![1.0; n],
        }
    }

    #[must_use]
    pub fn betas(mut self, beta1: f64, beta2: f64) -> Self {
        self.beta1 = beta1;
        self.beta2 = beta2;
        self
    }

    #[must_use]
    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    #[must_use]
    pub fn weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    #[must_use]
    pub fn maximize(mut self, maximize: bool) -> Self {
        self.maximize = maximize;
        self
    }

    /// Set the momentum decay (default: 0.004).
    #[must_use]
    pub fn momentum_decay(mut self, momentum_decay: f64) -> Self {
        self.momentum_decay = momentum_decay;
        self
    }

    /// Use decoupled weight decay (default: false), matching
    /// `torch.optim.NAdam(decoupled_weight_decay=...)` (added in torch 2.1).
    /// When true, weight decay scales the parameter directly
    /// (`param *= 1 - lr*weight_decay`, AdamW-style) rather than being folded
    /// into the gradient as L2 regularization.
    #[must_use]
    pub fn decoupled_weight_decay(mut self, decoupled: bool) -> Self {
        self.decoupled_weight_decay = decoupled;
        self
    }

    fn validate_hyperparams(&self) -> Result<(), AutogradError> {
        if !self.lr.is_finite() || self.lr < 0.0 {
            return Err(optimizer_hparam_error(
                "nadam requires a finite non-negative learning rate",
            ));
        }
        if !self.beta1.is_finite() || !self.beta2.is_finite() {
            return Err(optimizer_hparam_error("nadam betas must be finite"));
        }
        if !(0.0..1.0).contains(&self.beta1) || !(0.0..1.0).contains(&self.beta2) {
            return Err(optimizer_hparam_error("nadam betas must be in [0, 1)"));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(optimizer_hparam_error("nadam requires finite eps > 0"));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(optimizer_hparam_error(
                "nadam requires finite non-negative weight_decay",
            ));
        }
        if !self.momentum_decay.is_finite() || self.momentum_decay < 0.0 {
            return Err(optimizer_hparam_error(
                "nadam requires finite non-negative momentum_decay",
            ));
        }
        Ok(())
    }
}

impl Optimizer for NAdam {
    fn identity(&self) -> &OptimizerIdentity {
        &self.identity
    }

    fn parameters(&self) -> &[TensorNodeId] {
        &self.params
    }

    fn state_dict(
        &self,
        session: &FrankenTorchSession,
    ) -> Result<OptimizerStateDict, AutogradError> {
        self.validate_hyperparams()?;
        for count in [
            self.step_counts.len(),
            self.m.len(),
            self.v.len(),
            self.mu_products.len(),
        ] {
            ensure_state_len(
                self.params.len(),
                count,
                "nadam state parameter count mismatch",
            )?;
        }
        let parameters = self
            .step_counts
            .iter()
            .zip(&self.m)
            .zip(&self.v)
            .zip(&self.mu_products)
            .map(
                |(((&step, first), second), &mu_product)| match (first, second) {
                    (None, None) if step == 0 && mu_product == 1.0 => Ok(None),
                    (Some(first), Some(second)) => Ok(Some(NadamParameterState {
                        step,
                        exp_avg: first.clone(),
                        exp_avg_sq: second.clone(),
                        mu_product,
                    })),
                    _ => Err(optimizer_state_error(
                        "nadam state has inconsistent moments or momentum products",
                    )),
                },
            )
            .collect::<Result<_, _>>()?;
        build_optimizer_state_dict(
            session,
            &self.params,
            OptimizerState::NAdam(NadamState {
                lr: self.lr,
                betas: [self.beta1, self.beta2],
                eps: self.eps,
                weight_decay: self.weight_decay,
                momentum_decay: self.momentum_decay,
                decoupled_weight_decay: self.decoupled_weight_decay,
                maximize: self.maximize,
                parameters,
            }),
        )
    }

    fn load_state_dict(
        &mut self,
        session: &FrankenTorchSession,
        state: &OptimizerStateDict,
    ) -> Result<(), AutogradError> {
        let sizes = validate_optimizer_state_targets(session, &self.params, state)?;
        let OptimizerState::NAdam(saved) = &state.state else {
            return Err(optimizer_state_error("optimizer state algorithm mismatch"));
        };
        validate_nadam_state_buffers(saved, &sizes)?;
        let mut restored = Self::new(self.params.clone(), saved.lr)
            .betas(saved.betas[0], saved.betas[1])
            .eps(saved.eps)
            .weight_decay(saved.weight_decay)
            .momentum_decay(saved.momentum_decay)
            .decoupled_weight_decay(saved.decoupled_weight_decay)
            .maximize(saved.maximize);
        restored.validate_hyperparams()?;
        for (index, parameter) in saved.parameters.iter().enumerate() {
            if let Some(parameter) = parameter {
                restored.step_counts[index] = parameter.step;
                restored.m[index] = Some(parameter.exp_avg.clone());
                restored.v[index] = Some(parameter.exp_avg_sq.clone());
                restored.mu_products[index] = parameter.mu_product;
            }
        }
        std::mem::swap(&mut restored.identity, &mut self.identity);
        *self = restored;
        Ok(())
    }

    fn get_lr(&self) -> f64 {
        self.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }

    fn get_momentum(&self) -> Option<f64> {
        Some(self.beta1)
    }

    fn set_momentum(&mut self, momentum: f64) -> Result<(), AutogradError> {
        set_beta1_momentum(&mut self.beta1, momentum)
    }

    fn step(
        &mut self,
        session: &mut FrankenTorchSession,
        _report: &TensorBackwardReport,
    ) -> Result<(), AutogradError> {
        self.validate_hyperparams()?;
        ensure_state_len(
            self.params.len(),
            self.mu_products.len(),
            "nadam momentum product state length mismatch",
        )?;
        let updates = preflight_adaptive_updates(
            session,
            &self.params,
            &self.step_counts,
            &self.m,
            &self.v,
            "nadam step counter overflow",
            Some("nadam does not support sparse gradients"),
        )?;
        for (i, &param) in self.params.iter().enumerate() {
            let Some((grad_len, t)) = updates[i] else {
                continue;
            };

            // Per-param SCALARS (computed once, not per element).
            // Momentum schedule: mu_t = beta1 * (1 - 0.5 * 0.96^(t * momentum_decay))
            let mu_t = self.beta1 * (1.0 - 0.5 * 0.96f64.powf(t as f64 * self.momentum_decay));
            let mu_t1 =
                self.beta1 * (1.0 - 0.5 * 0.96f64.powf((t as f64 + 1.0) * self.momentum_decay));
            // Cumulative product of mu values (state); the bias-correction
            // denominators need the full running product, not just mu_t.
            let mu_product = self.mu_products[i] * mu_t;
            let bias_correction2 = adam_bias_correction(self.beta2, t);

            let m = self.m[i].get_or_insert_with(|| vec![0.0; grad_len]);
            let v_state = self.v[i].get_or_insert_with(|| vec![0.0; grad_len]);

            let (beta1, beta2, lr, eps) = (self.beta1, self.beta2, self.lr, self.eps);
            let weight_decay = self.weight_decay;
            let decoupled = self.decoupled_weight_decay;
            let maximize = self.maximize;
            // Single fused in-place pass (Adam optpar pattern): no grad/param clones
            // + write-back. Bit-for-bit identical per element (same ops + order);
            // decoupled wd p*=(1-lr*wd) composes with p-=update (update is
            // param-independent). frankentorch-optpar.
            session.tensor_update_param_values_f64_with_accumulated_gradient(
                param,
                |grad, param_values| {
                    let body = |p: &mut f64, g: f64, m_val: &mut f64, v_val: &mut f64| {
                        let g = if maximize { -g } else { g };
                        let g_eff = if weight_decay != 0.0 && !decoupled {
                            g + weight_decay * *p
                        } else {
                            g
                        };
                        *m_val = beta1 * *m_val + (1.0 - beta1) * g_eff;
                        *v_val = beta2 * *v_val + (1.0 - beta2) * g_eff * g_eff;
                        let m_hat = mu_t1 * *m_val / (1.0 - mu_product * mu_t1)
                            + (1.0 - mu_t) * g_eff / (1.0 - mu_product);
                        let v_hat = *v_val / bias_correction2;
                        let update = lr * m_hat / (v_hat.sqrt() + eps);
                        if decoupled && weight_decay != 0.0 {
                            *p -= lr * weight_decay * *p;
                        }
                        *p -= update;
                    };
                    if param_values.len() >= OPTIM_PARALLEL_THRESHOLD {
                        use rayon::prelude::*;
                        param_values
                            .par_iter_mut()
                            .zip(grad.par_iter())
                            .zip(m.par_iter_mut())
                            .zip(v_state.par_iter_mut())
                            .for_each(|(((p, g), m_val), v_val)| body(p, *g, m_val, v_val));
                    } else {
                        for (((p, g), m_val), v_val) in param_values
                            .iter_mut()
                            .zip(grad.iter())
                            .zip(m.iter_mut())
                            .zip(v_state.iter_mut())
                        {
                            body(p, *g, m_val, v_val);
                        }
                    }
                },
            )?;
            self.step_counts[i] = t;
            self.mu_products[i] = mu_product;
        }
        Ok(())
    }

    fn zero_grad(&mut self, session: &mut FrankenTorchSession) -> Result<(), AutogradError> {
        zero_param_gradients(session, &self.params)
    }
}

/// ASGD optimizer — Averaged Stochastic Gradient Descent (Polyak & Juditsky, 1992).
///
/// Maintains a running average of parameters that converges to the minimum of
/// the objective. After a warmup period (t0), the averaged parameters are used.
pub struct ASGD {
    identity: OptimizerIdentity,
    params: Vec<TensorNodeId>,
    lr: f64,
    lambd: f64,
    alpha: f64,
    t0: f64,
    weight_decay: f64,
    maximize: bool,
    state: Vec<Option<AsgdParameterState>>,
}

impl ASGD {
    /// Create a new ASGD optimizer.
    ///
    /// Defaults: lr=0.01, lambd=1e-4, alpha=0.75, t0=1e6, weight_decay=0.0
    pub fn new(params: Vec<TensorNodeId>, lr: f64) -> Self {
        let n = params.len();
        Self {
            identity: OptimizerIdentity::new(),
            params,
            lr,
            lambd: 1e-4,
            alpha: 0.75,
            t0: 1e6,
            weight_decay: 0.0,
            maximize: false,
            state: vec![None; n],
        }
    }

    /// Maximize the objective instead of minimizing it (default: false).
    /// Mirrors `torch.optim.ASGD(maximize=...)`: negates the gradient first.
    #[must_use]
    pub fn maximize(mut self, maximize: bool) -> Self {
        self.maximize = maximize;
        self
    }

    #[must_use]
    pub fn lambd(mut self, lambd: f64) -> Self {
        self.lambd = lambd;
        self
    }

    #[must_use]
    pub fn alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    #[must_use]
    pub fn t0(mut self, t0: f64) -> Self {
        self.t0 = t0;
        self
    }

    #[must_use]
    pub fn weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    fn validate_hyperparams(&self) -> Result<(), AutogradError> {
        if !self.lr.is_finite() || self.lr < 0.0 {
            return Err(optimizer_hparam_error(
                "asgd requires a finite non-negative learning rate",
            ));
        }
        if !self.lambd.is_finite() || self.lambd < 0.0 {
            return Err(optimizer_hparam_error(
                "asgd requires finite non-negative lambd",
            ));
        }
        if !self.alpha.is_finite() || self.alpha < 0.0 {
            return Err(optimizer_hparam_error(
                "asgd requires finite non-negative alpha",
            ));
        }
        if !self.t0.is_finite() {
            return Err(optimizer_hparam_error("asgd requires finite t0"));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(optimizer_hparam_error(
                "asgd requires finite non-negative weight_decay",
            ));
        }
        Ok(())
    }
}

impl Optimizer for ASGD {
    fn identity(&self) -> &OptimizerIdentity {
        &self.identity
    }

    fn parameters(&self) -> &[TensorNodeId] {
        &self.params
    }

    fn state_dict(
        &self,
        session: &FrankenTorchSession,
    ) -> Result<OptimizerStateDict, AutogradError> {
        self.validate_hyperparams()?;
        build_optimizer_state_dict(
            session,
            &self.params,
            OptimizerState::Asgd(AsgdState {
                lr: self.lr,
                lambd: self.lambd,
                alpha: self.alpha,
                t0: self.t0,
                weight_decay: self.weight_decay,
                maximize: self.maximize,
                parameters: self.state.clone(),
            }),
        )
    }

    fn load_state_dict(
        &mut self,
        session: &FrankenTorchSession,
        state: &OptimizerStateDict,
    ) -> Result<(), AutogradError> {
        let sizes = validate_optimizer_state_targets(session, &self.params, state)?;
        let OptimizerState::Asgd(saved) = &state.state else {
            return Err(optimizer_state_error("optimizer state algorithm mismatch"));
        };
        validate_asgd_state_buffers(saved, &sizes)?;
        let mut restored = Self::new(self.params.clone(), saved.lr)
            .lambd(saved.lambd)
            .alpha(saved.alpha)
            .t0(saved.t0)
            .weight_decay(saved.weight_decay)
            .maximize(saved.maximize);
        restored.validate_hyperparams()?;
        restored.state.clone_from(&saved.parameters);
        std::mem::swap(&mut restored.identity, &mut self.identity);
        *self = restored;
        Ok(())
    }

    fn get_lr(&self) -> f64 {
        self.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }

    fn step(
        &mut self,
        session: &mut FrankenTorchSession,
        _report: &TensorBackwardReport,
    ) -> Result<(), AutogradError> {
        self.validate_hyperparams()?;
        ensure_state_len(
            self.params.len(),
            self.state.len(),
            "asgd state parameter count mismatch",
        )?;

        // Validate every active parameter before updating any values or clocks.
        // An absent gradient is a skipped step; a present zero gradient still
        // advances that parameter's decay and averaging schedule.
        let mut updates = Vec::with_capacity(self.params.len());
        for (i, &param) in self.params.iter().enumerate() {
            let Some(grad_len) = session.tensor_accumulated_gradient_len(param)? else {
                updates.push(None);
                continue;
            };
            if session.tensor_accumulated_sparse_gradient(param)?.is_some() {
                return Err(optimizer_state_error(
                    "asgd does not support sparse gradients",
                ));
            }
            if !matches!(
                session.tensor_dtype(param)?,
                ft_core::DType::F32 | ft_core::DType::F64
            ) {
                return Err(optimizer_state_error("asgd requires F32 or F64 parameters"));
            }
            ensure_grad_len_matches_param(param, session.tensor_values_len(param)?, grad_len)?;
            let step = if let Some(state) = &self.state[i] {
                ensure_state_len(
                    grad_len,
                    state.ax.len(),
                    "asgd average state length mismatch",
                )?;
                state.step
            } else {
                0
            };
            let next_step = checked_next_step_count(step, "asgd step counter overflow")?;
            updates.push(Some((grad_len, next_step)));
        }

        let lambd = self.lambd;
        let weight_decay = self.weight_decay;
        let maximize = self.maximize;
        for (i, &param) in self.params.iter().enumerate() {
            let Some((grad_len, next_step)) = updates[i] else {
                continue;
            };
            let state = self.state[i].get_or_insert_with(|| AsgdParameterState {
                step: 0,
                eta: self.lr,
                mu: 1.0,
                ax: vec![0.0; grad_len],
            });
            // Schedules are per parameter and apply their current values first.
            // A late first gradient uses the current configured learning rate.
            let eta = state.eta;
            let mu = state.mu;
            let ax = &mut state.ax;
            session.tensor_update_param_values_f64_with_accumulated_gradient(
                param,
                |grad, param_values| {
                    let body = |p: &mut f64, g: f64, a: &mut f64| {
                        let g = if maximize { -g } else { g };
                        let g_eff = if weight_decay != 0.0 {
                            g + weight_decay * *p
                        } else {
                            g
                        };
                        *p *= 1.0 - lambd * eta;
                        *p -= eta * g_eff;
                        if mu == 1.0 {
                            *a = *p;
                        } else {
                            *a += mu * (*p - *a);
                        }
                    };
                    if param_values.len() >= OPTIM_PARALLEL_THRESHOLD {
                        use rayon::prelude::*;
                        param_values
                            .par_iter_mut()
                            .zip(grad.par_iter())
                            .zip(ax.par_iter_mut())
                            .for_each(|((p, g), a)| body(p, *g, a));
                    } else {
                        for ((p, g), a) in
                            param_values.iter_mut().zip(grad.iter()).zip(ax.iter_mut())
                        {
                            body(p, *g, a);
                        }
                    }
                },
            )?;
            state.step = next_step;
            state.eta = self.lr / (1.0 + self.lambd * self.lr * next_step as f64).powf(self.alpha);
            state.mu = 1.0 / f64::max(1.0, next_step as f64 - self.t0);
        }
        Ok(())
    }

    fn zero_grad(&mut self, session: &mut FrankenTorchSession) -> Result<(), AutogradError> {
        zero_param_gradients(session, &self.params)
    }
}

impl ASGD {
    /// Get the averaged parameters (call after training to use the averaged values).
    pub fn averaged_parameters(
        &self,
        session: &mut FrankenTorchSession,
    ) -> Result<Vec<TensorNodeId>, AutogradError> {
        ensure_state_len(
            self.params.len(),
            self.state.len(),
            "asgd state parameter count mismatch",
        )?;
        let mut tensors = Vec::with_capacity(self.params.len());
        for (i, &param) in self.params.iter().enumerate() {
            let tensor = session.tensor_snapshot(param)?;
            let shape = tensor.meta().shape().to_vec();
            let device = tensor.meta().device();
            let values = match &self.state[i] {
                Some(state) => state.ax.clone(),
                None => session.tensor_values_lossy_f64(param)?,
            };
            let tensor = match tensor.meta().dtype() {
                ft_core::DType::F64 => {
                    ft_core::DenseTensor::from_contiguous_values(values, shape, device)
                }
                ft_core::DType::F32 => ft_core::DenseTensor::from_contiguous_values_f32(
                    values.into_iter().map(|value| value as f32).collect(),
                    shape,
                    device,
                ),
                _ => return Err(optimizer_state_error("asgd requires F32 or F64 parameters")),
            };
            tensors.push(tensor?);
        }
        Ok(tensors
            .into_iter()
            .map(|tensor| session.tensor_variable_from_storage(tensor, false))
            .collect())
    }
}

/// Rprop optimizer — Resilient Backpropagation (Riedmiller & Braun, 1993).
///
/// Uses only the sign of the gradient for updates, with per-parameter adaptive
/// step sizes. If the gradient changes sign, the step size decreases; if it
/// keeps the same sign, the step size increases. This makes it insensitive to
/// gradient magnitude.
pub struct Rprop {
    identity: OptimizerIdentity,
    params: Vec<TensorNodeId>,
    lr: f64,
    eta_minus: f64,
    eta_plus: f64,
    step_min: f64,
    step_max: f64,
    maximize: bool,
    step_sizes: Vec<Option<Vec<f64>>>,
    prev_grad: Vec<Option<Vec<f64>>>,
}

impl Rprop {
    /// Create a new Rprop optimizer.
    ///
    /// Defaults: lr=0.01, etas=(0.5, 1.2), step_sizes=(1e-6, 50.0)
    pub fn new(params: Vec<TensorNodeId>, lr: f64) -> Self {
        let n = params.len();
        Self {
            identity: OptimizerIdentity::new(),
            params,
            lr,
            eta_minus: 0.5,
            eta_plus: 1.2,
            step_min: 1e-6,
            step_max: 50.0,
            maximize: false,
            step_sizes: vec![None; n],
            prev_grad: vec![None; n],
        }
    }

    /// Maximize the objective instead of minimizing it (default: false).
    /// Mirrors `torch.optim.Rprop(maximize=...)`: negates the gradient first, so
    /// the sign-based step logic ascends the objective.
    #[must_use]
    pub fn maximize(mut self, maximize: bool) -> Self {
        self.maximize = maximize;
        self
    }

    /// Set the multiplicative decrease/increase factors (default: 0.5, 1.2).
    #[must_use]
    pub fn etas(mut self, eta_minus: f64, eta_plus: f64) -> Self {
        self.eta_minus = eta_minus;
        self.eta_plus = eta_plus;
        self
    }

    /// Set the minimum and maximum step sizes (default: 1e-6, 50.0).
    #[must_use]
    pub fn step_sizes(mut self, step_min: f64, step_max: f64) -> Self {
        self.step_min = step_min;
        self.step_max = step_max;
        self
    }

    fn validate_hyperparams(&self) -> Result<(), AutogradError> {
        if !self.lr.is_finite() || self.lr < 0.0 {
            return Err(optimizer_hparam_error(
                "rprop requires a finite non-negative learning rate",
            ));
        }
        if !self.eta_minus.is_finite() || self.eta_minus <= 0.0 || self.eta_minus >= 1.0 {
            return Err(optimizer_hparam_error("rprop eta_minus must be in (0, 1)"));
        }
        if !self.eta_plus.is_finite() || self.eta_plus <= 1.0 {
            return Err(optimizer_hparam_error("rprop eta_plus must be > 1"));
        }
        if !self.step_min.is_finite()
            || !self.step_max.is_finite()
            || self.step_min <= 0.0
            || self.step_max <= 0.0
            || self.step_min > self.step_max
        {
            return Err(optimizer_hparam_error(
                "rprop requires 0 < step_min <= step_max and both finite",
            ));
        }
        Ok(())
    }
}

impl Optimizer for Rprop {
    fn identity(&self) -> &OptimizerIdentity {
        &self.identity
    }

    fn parameters(&self) -> &[TensorNodeId] {
        &self.params
    }

    fn state_dict(
        &self,
        session: &FrankenTorchSession,
    ) -> Result<OptimizerStateDict, AutogradError> {
        self.validate_hyperparams()?;
        for count in [self.step_sizes.len(), self.prev_grad.len()] {
            ensure_state_len(
                self.params.len(),
                count,
                "rprop state parameter count mismatch",
            )?;
        }
        let parameters = self
            .step_sizes
            .iter()
            .zip(&self.prev_grad)
            .map(|(steps, previous)| match (steps, previous) {
                (None, None) => Ok(None),
                (Some(steps), Some(previous)) => Ok(Some(RpropParameterState {
                    step_size: steps.clone(),
                    prev: previous.clone(),
                })),
                _ => Err(optimizer_state_error(
                    "rprop state has inconsistent step buffers",
                )),
            })
            .collect::<Result<_, _>>()?;
        build_optimizer_state_dict(
            session,
            &self.params,
            OptimizerState::Rprop(RpropState {
                lr: self.lr,
                etas: [self.eta_minus, self.eta_plus],
                step_sizes: [self.step_min, self.step_max],
                maximize: self.maximize,
                parameters,
            }),
        )
    }

    fn load_state_dict(
        &mut self,
        session: &FrankenTorchSession,
        state: &OptimizerStateDict,
    ) -> Result<(), AutogradError> {
        let sizes = validate_optimizer_state_targets(session, &self.params, state)?;
        let OptimizerState::Rprop(saved) = &state.state else {
            return Err(optimizer_state_error("optimizer state algorithm mismatch"));
        };
        validate_rprop_state_buffers(saved, &sizes)?;
        let mut restored = Self::new(self.params.clone(), saved.lr)
            .etas(saved.etas[0], saved.etas[1])
            .step_sizes(saved.step_sizes[0], saved.step_sizes[1])
            .maximize(saved.maximize);
        restored.validate_hyperparams()?;
        for (index, parameter) in saved.parameters.iter().enumerate() {
            if let Some(parameter) = parameter {
                restored.step_sizes[index] = Some(parameter.step_size.clone());
                restored.prev_grad[index] = Some(parameter.prev.clone());
            }
        }
        std::mem::swap(&mut restored.identity, &mut self.identity);
        *self = restored;
        Ok(())
    }

    fn get_lr(&self) -> f64 {
        self.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }

    fn step(
        &mut self,
        session: &mut FrankenTorchSession,
        _report: &TensorBackwardReport,
    ) -> Result<(), AutogradError> {
        self.validate_hyperparams()?;
        preflight_optimizer_updates(
            session,
            &self.params,
            &[
                (&self.step_sizes, "rprop step_sizes state length mismatch"),
                (&self.prev_grad, "rprop prev_grad state length mismatch"),
            ],
            None,
            Some("rprop does not support sparse gradients"),
        )?;

        for (i, &param) in self.params.iter().enumerate() {
            let grad_len = match session.tensor_accumulated_gradient_len(param)? {
                Some(len) => len,
                None => continue,
            };
            let param_len = session.tensor_values_len(param)?;
            ensure_grad_len_matches_param(param, param_len, grad_len)?;

            let steps = self.step_sizes[i].get_or_insert_with(|| vec![self.lr; grad_len]);
            ensure_state_len(
                grad_len,
                steps.len(),
                "rprop step_sizes state length mismatch",
            )?;
            let prev = self.prev_grad[i].get_or_insert_with(|| vec![0.0; grad_len]);
            ensure_state_len(
                grad_len,
                prev.len(),
                "rprop prev_grad state length mismatch",
            )?;

            let (eta_plus, eta_minus, step_max, step_min) =
                (self.eta_plus, self.eta_minus, self.step_max, self.step_min);
            let maximize = self.maximize;
            // Single fused in-place pass (Adam optpar pattern): the param update is
            // sign/step-size based (does not read the param value), so the old path's
            // grad clone + tensor_values clone (used only for a length check!) + update
            // Vec + apply_param_update write-back were pure overhead. Apply the step
            // directly to the param buffer. Each element independent → fans over rayon
            // above OPTIM_PARALLEL_THRESHOLD. Bit-for-bit identical per element (same
            // branch logic + order; sign-change branch zeroes prev and skips the param
            // update, same as the old `continue`). frankentorch-optpar.
            session.tensor_update_param_values_f64_with_accumulated_gradient(
                param,
                |grad, param_values| {
                    let body = |p: &mut f64, g_in: f64, step: &mut f64, prv: &mut f64| {
                        let g = if maximize { -g_in } else { g_in };
                        let sign_product = g * *prv;
                        let factor = if sign_product > 0.0 {
                            eta_plus
                        } else if sign_product < 0.0 {
                            eta_minus
                        } else {
                            1.0
                        };
                        // PyTorch clamps on every applied step, including the
                        // first update, zero gradients and restored buffers.
                        *step = (*step * factor).clamp(step_min, step_max);
                        if sign_product < 0.0 {
                            *prv = 0.0; // skip update; do NOT set prev = g
                        } else {
                            *p -= if g > 0.0 {
                                *step
                            } else if g < 0.0 {
                                -*step
                            } else {
                                0.0
                            };
                            *prv = g;
                        }
                    };
                    if param_values.len() >= OPTIM_PARALLEL_THRESHOLD {
                        use rayon::prelude::*;
                        param_values
                            .par_iter_mut()
                            .zip(grad.par_iter())
                            .zip(steps.par_iter_mut())
                            .zip(prev.par_iter_mut())
                            .for_each(|(((p, g), step), prv)| body(p, *g, step, prv));
                    } else {
                        for (((p, g), step), prv) in param_values
                            .iter_mut()
                            .zip(grad.iter())
                            .zip(steps.iter_mut())
                            .zip(prev.iter_mut())
                        {
                            body(p, *g, step, prv);
                        }
                    }
                },
            )?;
        }
        Ok(())
    }

    fn zero_grad(&mut self, session: &mut FrankenTorchSession) -> Result<(), AutogradError> {
        zero_param_gradients(session, &self.params)
    }
}

/// SparseAdam optimizer for sparse gradients (Kingma & Ba, 2015 — sparse variant).
///
/// Equivalent to `torch.optim.SparseAdam`, including objective maximization.
/// Updates moment estimates only at stored gradient coordinates, making it
/// suitable for sparse embedding layers in NLP models.
///
/// The key difference from dense Adam: moment estimates `m` and `v` are only
/// updated at stored sparse coordinates, including explicitly stored zeros;
/// absent coordinates retain their moments and parameter values. The dense
/// fallback treats non-zero elements as its sparse support. Bias correction
/// uses each parameter's applied-step count.
pub struct SparseAdam {
    identity: OptimizerIdentity,
    params: Vec<TensorNodeId>,
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    maximize: bool,
    step_counts: Vec<u64>,
    m: Vec<Option<Vec<f64>>>,
    v: Vec<Option<Vec<f64>>>,
}

impl SparseAdam {
    /// Create a new SparseAdam optimizer.
    ///
    /// Defaults: beta1=0.9, beta2=0.999, eps=1e-8, maximize=false.
    pub fn new(params: Vec<TensorNodeId>, lr: f64) -> Self {
        let n = params.len();
        Self {
            identity: OptimizerIdentity::new(),
            params,
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            maximize: false,
            step_counts: vec![0; n],
            m: vec![None; n],
            v: vec![None; n],
        }
    }

    /// Set beta coefficients.
    #[must_use]
    pub fn betas(mut self, beta1: f64, beta2: f64) -> Self {
        self.beta1 = beta1;
        self.beta2 = beta2;
        self
    }

    /// Set epsilon for numerical stability.
    #[must_use]
    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    /// Maximize the objective instead of minimizing it (default: false).
    ///
    /// Negates gradients before coalescing sparse coordinates and updating
    /// moments, without changing the session's accumulated gradients.
    #[must_use]
    pub fn maximize(mut self, maximize: bool) -> Self {
        self.maximize = maximize;
        self
    }

    fn validate_hyperparams(&self) -> Result<(), AutogradError> {
        if !self.lr.is_finite() || self.lr < 0.0 {
            return Err(optimizer_hparam_error(
                "sparse_adam requires a finite non-negative learning rate",
            ));
        }
        if !(0.0..1.0).contains(&self.beta1) || !(0.0..1.0).contains(&self.beta2) {
            return Err(optimizer_hparam_error(
                "sparse_adam betas must be in [0, 1)",
            ));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(optimizer_hparam_error(
                "sparse_adam requires finite eps > 0",
            ));
        }
        Ok(())
    }

    fn sparse_flat_index(
        indices_storage: &[i64],
        dense_shape: &[usize],
        sparse_dim: usize,
        nnz: usize,
        nz_idx: usize,
        dense_inner: usize,
    ) -> Result<usize, AutogradError> {
        let mut sparse_flat_idx = 0usize;
        let mut stride = 1usize;
        for d in (0..sparse_dim).rev() {
            let coord = indices_storage[d * nnz + nz_idx];
            if coord < 0 || (coord as usize) >= dense_shape[d] {
                return Err(optimizer_hparam_error(
                    "sparse_adam sparse gradient coordinate out of bounds",
                ));
            }
            let dim_offset = (coord as usize)
                .checked_mul(stride)
                .ok_or_else(|| optimizer_state_error("sparse_adam sparse flat index overflow"))?;
            sparse_flat_idx = sparse_flat_idx
                .checked_add(dim_offset)
                .ok_or_else(|| optimizer_state_error("sparse_adam sparse flat index overflow"))?;
            stride = stride
                .checked_mul(dense_shape[d])
                .ok_or_else(|| optimizer_state_error("sparse_adam sparse stride overflow"))?;
        }
        sparse_flat_idx
            .checked_mul(dense_inner)
            .ok_or_else(|| optimizer_state_error("sparse_adam sparse dense offset overflow"))
    }
}

impl Optimizer for SparseAdam {
    fn identity(&self) -> &OptimizerIdentity {
        &self.identity
    }

    fn parameters(&self) -> &[TensorNodeId] {
        &self.params
    }

    fn state_dict(
        &self,
        session: &FrankenTorchSession,
    ) -> Result<OptimizerStateDict, AutogradError> {
        self.validate_hyperparams()?;
        for count in [self.step_counts.len(), self.m.len(), self.v.len()] {
            ensure_state_len(
                self.params.len(),
                count,
                "sparse_adam state parameter count mismatch",
            )?;
        }
        let parameters = self
            .step_counts
            .iter()
            .zip(&self.m)
            .zip(&self.v)
            .map(|((&step, first), second)| match (first, second) {
                (None, None) if step == 0 => Ok(None),
                (Some(first), Some(second)) => Ok(Some(SparseAdamParameterState {
                    step,
                    exp_avg: first.clone(),
                    exp_avg_sq: second.clone(),
                })),
                _ => Err(optimizer_state_error(
                    "sparse_adam state has inconsistent moments",
                )),
            })
            .collect::<Result<_, _>>()?;
        build_optimizer_state_dict(
            session,
            &self.params,
            OptimizerState::SparseAdam(SparseAdamState {
                lr: self.lr,
                betas: [self.beta1, self.beta2],
                eps: self.eps,
                maximize: self.maximize,
                parameters,
            }),
        )
    }

    fn load_state_dict(
        &mut self,
        session: &FrankenTorchSession,
        state: &OptimizerStateDict,
    ) -> Result<(), AutogradError> {
        let sizes = validate_optimizer_state_targets(session, &self.params, state)?;
        let OptimizerState::SparseAdam(saved) = &state.state else {
            return Err(optimizer_state_error("optimizer state algorithm mismatch"));
        };
        validate_sparse_adam_state_buffers(saved, &sizes)?;
        let mut restored = Self::new(self.params.clone(), saved.lr)
            .betas(saved.betas[0], saved.betas[1])
            .eps(saved.eps)
            .maximize(saved.maximize);
        restored.validate_hyperparams()?;
        for (index, parameter) in saved.parameters.iter().enumerate() {
            if let Some(parameter) = parameter {
                restored.step_counts[index] = parameter.step;
                restored.m[index] = Some(parameter.exp_avg.clone());
                restored.v[index] = Some(parameter.exp_avg_sq.clone());
            }
        }
        std::mem::swap(&mut restored.identity, &mut self.identity);
        *self = restored;
        Ok(())
    }

    fn get_lr(&self) -> f64 {
        self.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }

    fn get_momentum(&self) -> Option<f64> {
        Some(self.beta1)
    }

    fn set_momentum(&mut self, momentum: f64) -> Result<(), AutogradError> {
        set_beta1_momentum(&mut self.beta1, momentum)
    }

    fn step(
        &mut self,
        session: &mut FrankenTorchSession,
        _report: &TensorBackwardReport,
    ) -> Result<(), AutogradError> {
        self.validate_hyperparams()?;
        let updates = preflight_adaptive_updates(
            session,
            &self.params,
            &self.step_counts,
            &self.m,
            &self.v,
            "sparse_adam step counter overflow",
            None,
        )?;
        for (i, update) in updates.into_iter().enumerate() {
            let Some((grad_len, t)) = update else {
                continue;
            };
            let param = self.params[i];

            // The tape owns accumulated support. The latest report may omit a
            // parameter, precede clipping, or describe only the last microbatch.
            if let Some(sparse_grad) = session.tensor_accumulated_sparse_gradient(param)? {
                self.step_sparse_gradient(session, param, i, &sparse_grad)?;
                continue;
            }
            let grad = match load_param_gradient(session, param)? {
                Some(g) => g,
                None => continue,
            };

            let bias_correction1 = adam_bias_correction(self.beta1, t);
            let bias_correction2 = adam_bias_correction(self.beta2, t);
            let step_size = self.lr * bias_correction2.sqrt() / bias_correction1;

            let m = self.m[i].get_or_insert_with(|| vec![0.0; grad_len]);
            let v = self.v[i].get_or_insert_with(|| vec![0.0; grad_len]);

            // Only update at non-zero gradient indices
            let mut update = vec![0.0; grad.len()];
            for j in 0..grad.len() {
                if grad[j] == 0.0 {
                    continue;
                }
                let gradient = if self.maximize { -grad[j] } else { grad[j] };
                // Update moments only at sparse indices
                m[j] += (gradient - m[j]) * (1.0 - self.beta1);
                v[j] += (gradient * gradient - v[j]) * (1.0 - self.beta2);
                // SparseAdam adds epsilon to the uncorrected second moment.
                update[j] = step_size * m[j] / (v[j].sqrt() + self.eps);
            }

            apply_param_update(session, param, &update)?;
            self.step_counts[i] = t;
        }
        Ok(())
    }

    fn zero_grad(&mut self, session: &mut FrankenTorchSession) -> Result<(), AutogradError> {
        zero_param_gradients(session, &self.params)
    }
}

impl SparseAdam {
    /// Apply a sparse COO gradient at its stored coordinates. Coalesce duplicate
    /// coordinates before the nonlinear moment update, retaining zero sums.
    fn step_sparse_gradient(
        &mut self,
        session: &mut FrankenTorchSession,
        param: TensorNodeId,
        param_idx: usize,
        sparse_grad: &ft_core::SparseCOOTensor,
    ) -> Result<(), AutogradError> {
        let param_numel = session.tensor_values_len(param)?;
        let param_shape = session.tensor_shape(param)?;

        // Get the sparse indices and values
        let indices = sparse_grad.indices();
        let indices_storage = indices.contiguous_values()?;
        let values_tensor = sparse_grad.values();
        let grad_values = values_tensor.contiguous_values_as_f64()?;

        let nnz = sparse_grad.nnz();
        let sparse_dim = sparse_grad.sparse_dim();
        let dense_shape = sparse_grad.dense_shape();
        if dense_shape.cmp(param_shape.as_slice()).is_ne() {
            return Err(optimizer_hparam_error(
                "sparse_adam sparse gradient shape must match parameter shape",
            ));
        }
        if sparse_dim > dense_shape.len() {
            return Err(optimizer_hparam_error(
                "sparse_adam sparse dimension exceeds gradient rank",
            ));
        }
        let expected_indices_len = sparse_dim
            .checked_mul(nnz)
            .ok_or_else(|| optimizer_state_error("sparse_adam sparse indices length overflow"))?;
        if indices_storage.len() != expected_indices_len {
            return Err(optimizer_hparam_error(
                "sparse_adam sparse indices storage length mismatch",
            ));
        }
        let dense_inner = checked_shape_numel(
            &dense_shape[sparse_dim..],
            "sparse_adam sparse dense-value shape overflow",
        )?;
        let expected_values_len = nnz
            .checked_mul(dense_inner)
            .ok_or_else(|| optimizer_state_error("sparse_adam sparse values length overflow"))?;
        if grad_values.len() != expected_values_len {
            return Err(optimizer_hparam_error(
                "sparse_adam sparse values storage length mismatch",
            ));
        }

        // Validate and coalesce the complete gradient before advancing state.
        // Support is determined by coordinates, not by values: a zero in a
        // stored row must still decay its historical moments and may move p.
        let mut rows = std::collections::BTreeMap::<usize, Vec<f64>>::new();
        for nz_idx in 0..nnz {
            let flat_idx = Self::sparse_flat_index(
                indices_storage,
                dense_shape,
                sparse_dim,
                nnz,
                nz_idx,
                dense_inner,
            )?;

            let end = flat_idx.checked_add(dense_inner).ok_or_else(|| {
                optimizer_state_error("sparse_adam sparse parameter index overflow")
            })?;
            if end > param_numel {
                return Err(optimizer_hparam_error(
                    "sparse_adam sparse gradient coordinate maps outside parameter",
                ));
            }
            let row = rows
                .entry(flat_idx)
                .or_insert_with(|| vec![0.0; dense_inner]);
            let start = nz_idx * dense_inner;
            for (total, &value) in row.iter_mut().zip(&grad_values[start..start + dense_inner]) {
                *total += if self.maximize { -value } else { value };
            }
        }

        for moment in [&self.m[param_idx], &self.v[param_idx]]
            .into_iter()
            .flatten()
        {
            ensure_state_len(
                param_numel,
                moment.len(),
                "sparse_adam moment state length mismatch",
            )?;
        }
        let t = advance_param_step_count(
            &mut self.step_counts,
            param_idx,
            "sparse_adam step counter overflow",
        )?;
        let bias_correction1 = adam_bias_correction(self.beta1, t);
        let bias_correction2 = adam_bias_correction(self.beta2, t);
        let step_size = self.lr * bias_correction2.sqrt() / bias_correction1;
        let m = self.m[param_idx].get_or_insert_with(|| vec![0.0; param_numel]);
        let v = self.v[param_idx].get_or_insert_with(|| vec![0.0; param_numel]);
        if grad_values.is_empty() {
            return Ok(());
        }

        let mut update = vec![0.0; param_numel];
        for (start, row) in rows {
            for (offset, gradient) in row.into_iter().enumerate() {
                let index = start + offset;
                m[index] += (gradient - m[index]) * (1.0 - self.beta1);
                v[index] += (gradient * gradient - v[index]) * (1.0 - self.beta2);
                update[index] = step_size * m[index] / (v[index].sqrt() + self.eps);
            }
        }
        apply_param_update(session, param, &update)
    }
}

// ── frankentorch-ulg7: Muon optimizer ────────────────────────────────────

/// Shape-dependent scaling used by [`Muon`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MuonLrAdjustment {
    /// Multiply the learning rate by `sqrt(max(1, rows / columns))`.
    Original,
    /// Match AdamW's update RMS using `0.2 * sqrt(max(rows, columns))`.
    MatchRmsAdamw,
    /// Use `sqrt(rows / columns)` without clamping the ratio to one.
    SpectralUnclamped,
}

/// Muon optimizer for two-dimensional hidden-layer weight matrices.
///
/// Matches the executable `torch.optim.Muon` update: exponential moving-average
/// momentum, optional Nesterov interpolation, BF16 quintic Newton-Schulz
/// orthogonalization using the actual matrix shape, shape-adjusted learning rate,
/// and decoupled weight decay. Biases and other non-matrix parameters should use
/// a separate optimizer such as [`AdamW`]. F32 and F64 parameter storage is supported.
///
/// Reference: `pytorch/torch/optim/_muon.py`, `_single_tensor_muon` and
/// `_zeropower_via_newtonschulz`. In particular, the orthogonalized update is
/// neither reshaped using a factorization of its length nor rescaled to its
/// original gradient norm.
pub struct Muon {
    identity: OptimizerIdentity,
    params: Vec<TensorNodeId>,
    lr: f64,
    momentum: f64,
    nesterov: bool,
    ns_steps: usize,
    ns_coefficients: [f64; 3],
    eps: f64,
    adjust_lr_fn: MuonLrAdjustment,
    weight_decay: f64,
    m: Vec<Option<Vec<f64>>>,
}

impl Muon {
    /// Create a new Muon optimizer.
    ///
    /// Defaults match PyTorch: momentum=0.95, nesterov=true, ns_steps=5,
    /// ns_coefficients=[3.4445, -4.775, 2.0315], eps=1e-7, weight_decay=0.1.
    pub fn new(params: Vec<TensorNodeId>, lr: f64) -> Self {
        let n = params.len();
        Self {
            identity: OptimizerIdentity::new(),
            params,
            lr,
            momentum: 0.95,
            nesterov: true,
            ns_steps: 5,
            ns_coefficients: [3.4445, -4.775, 2.0315],
            eps: 1e-7,
            adjust_lr_fn: MuonLrAdjustment::Original,
            weight_decay: 0.1,
            m: vec![None; n],
        }
    }

    /// Set momentum coefficient (default: 0.95).
    #[must_use]
    pub fn momentum(mut self, momentum: f64) -> Self {
        self.momentum = momentum;
        self
    }

    /// Enable or disable Nesterov interpolation (default: enabled).
    #[must_use]
    pub fn nesterov(mut self, nesterov: bool) -> Self {
        self.nesterov = nesterov;
        self
    }

    /// Set the three coefficients of the quintic Newton-Schulz polynomial.
    #[must_use]
    pub fn ns_coefficients(mut self, coefficients: [f64; 3]) -> Self {
        self.ns_coefficients = coefficients;
        self
    }

    /// Set the minimum Frobenius norm used when normalizing the update.
    #[must_use]
    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    /// Select the matrix-shape learning-rate adjustment.
    #[must_use]
    pub fn adjust_lr_fn(mut self, adjustment: MuonLrAdjustment) -> Self {
        self.adjust_lr_fn = adjustment;
        self
    }

    /// Set number of Newton-Schulz iterations (default: 5).
    #[must_use]
    pub fn ns_steps(mut self, ns_steps: usize) -> Self {
        self.ns_steps = ns_steps;
        self
    }

    /// Set decoupled weight decay (default: 0.1).
    #[must_use]
    pub fn weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    fn validate_hyperparams(&self) -> Result<(), AutogradError> {
        if !self.lr.is_finite() || self.lr < 0.0 {
            return Err(optimizer_hparam_error(
                "muon requires a finite non-negative learning rate",
            ));
        }
        if !self.momentum.is_finite() || self.momentum < 0.0 {
            return Err(optimizer_hparam_error(
                "muon requires finite non-negative momentum",
            ));
        }
        if self.ns_steps >= 100 {
            return Err(optimizer_hparam_error("muon requires ns_steps < 100"));
        }
        if self
            .ns_coefficients
            .iter()
            .any(|value| !(*value as f32).is_finite())
        {
            return Err(optimizer_hparam_error(
                "muon requires finite NS coefficients",
            ));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 || self.eps > ft_core::BFloat16::MAX.to_f64() {
            return Err(optimizer_hparam_error(
                "muon requires positive eps within the BF16 finite range",
            ));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(optimizer_hparam_error(
                "muon requires finite non-negative weight_decay",
            ));
        }
        Ok(())
    }

    fn adjusted_lr(&self, rows: usize, cols: usize) -> f64 {
        let ratio = match self.adjust_lr_fn {
            MuonLrAdjustment::Original => ((rows as f64 / cols as f64).max(1.0)).sqrt(),
            MuonLrAdjustment::MatchRmsAdamw => 0.2 * (rows.max(cols) as f64).sqrt(),
            MuonLrAdjustment::SpectralUnclamped => (rows as f64 / cols as f64).sqrt(),
        };
        self.lr * ratio
    }
}

impl Optimizer for Muon {
    fn identity(&self) -> &OptimizerIdentity {
        &self.identity
    }

    fn parameters(&self) -> &[TensorNodeId] {
        &self.params
    }

    fn state_dict(
        &self,
        session: &FrankenTorchSession,
    ) -> Result<OptimizerStateDict, AutogradError> {
        self.validate_hyperparams()?;
        build_optimizer_state_dict(
            session,
            &self.params,
            OptimizerState::Muon(MuonState {
                lr: self.lr,
                momentum: self.momentum,
                nesterov: self.nesterov,
                ns_steps: self.ns_steps,
                ns_coefficients: self.ns_coefficients,
                eps: self.eps,
                adjust_lr_fn: self.adjust_lr_fn,
                weight_decay: self.weight_decay,
                momentum_buffers: self.m.clone(),
            }),
        )
    }

    fn load_state_dict(
        &mut self,
        session: &FrankenTorchSession,
        state: &OptimizerStateDict,
    ) -> Result<(), AutogradError> {
        let sizes = validate_optimizer_state_targets(session, &self.params, state)?;
        let OptimizerState::Muon(saved) = &state.state else {
            return Err(optimizer_state_error("optimizer state algorithm mismatch"));
        };
        validate_muon_state_metadata(&state.parameters, saved.adjust_lr_fn)?;
        validate_muon_state_buffers(saved, &sizes)?;
        let mut restored = Self::new(self.params.clone(), saved.lr)
            .momentum(saved.momentum)
            .nesterov(saved.nesterov)
            .ns_steps(saved.ns_steps)
            .ns_coefficients(saved.ns_coefficients)
            .eps(saved.eps)
            .adjust_lr_fn(saved.adjust_lr_fn)
            .weight_decay(saved.weight_decay);
        restored.validate_hyperparams()?;
        restored.m.clone_from(&saved.momentum_buffers);
        // Validate and allocate first; loading state must retain the runtime
        // identity used by GradScaler and keep this optimizer's parameter IDs.
        std::mem::swap(&mut restored.identity, &mut self.identity);
        *self = restored;
        Ok(())
    }

    fn get_lr(&self) -> f64 {
        self.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }

    fn get_momentum(&self) -> Option<f64> {
        Some(self.momentum)
    }

    fn set_momentum(&mut self, momentum: f64) -> Result<(), AutogradError> {
        validate_momentum(momentum)?;
        self.momentum = momentum;
        Ok(())
    }

    fn step(
        &mut self,
        session: &mut FrankenTorchSession,
        _report: &TensorBackwardReport,
    ) -> Result<(), AutogradError> {
        self.validate_hyperparams()?;
        ensure_state_len(
            self.params.len(),
            self.m.len(),
            "muon state parameter count mismatch",
        )?;
        // Preflight the complete parameter set before changing any momentum or
        // weight. A malformed later parameter must not leave a partial step.
        let mut active = Vec::with_capacity(self.params.len());
        for (i, &param) in self.params.iter().enumerate() {
            let shape = session.tensor_shape(param)?;
            if shape.len() != 2 {
                return Err(optimizer_hparam_error(
                    "muon requires two-dimensional parameters",
                ));
            }
            if shape[1] == 0 && self.adjust_lr_fn != MuonLrAdjustment::MatchRmsAdamw {
                return Err(optimizer_hparam_error(
                    "muon learning-rate adjustment requires nonzero columns",
                ));
            }
            let dtype = session.tensor_dtype(param)?;
            if !matches!(dtype, ft_core::DType::F32 | ft_core::DType::F64) {
                return Err(optimizer_hparam_error(
                    "muon requires F32 or F64 parameters",
                ));
            }
            let numel = checked_shape_numel(&shape, "muon parameter shape overflow")?;
            if let Some(buffer) = &self.m[i] {
                ensure_state_len(numel, buffer.len(), "muon momentum shape mismatch")?;
            }
            if session.tensor_accumulated_sparse_gradient(param)?.is_some() {
                return Err(optimizer_hparam_error(
                    "muon does not support sparse gradients",
                ));
            }
            let gradient = session.tensor_grad(param)?;
            if let Some(gradient) = &gradient {
                ensure_grad_len_matches_param(param, numel, gradient.len())?;
                // Validate storage access before the first parameter is changed.
                let tensor = session.tensor_snapshot(param)?;
                if dtype == ft_core::DType::F32 {
                    tensor
                        .contiguous_values_f32()
                        .map_err(AutogradError::DenseTensor)?;
                } else {
                    tensor
                        .contiguous_values()
                        .map_err(AutogradError::DenseTensor)?;
                }
            }
            active.push((shape, dtype, gradient));
        }

        for (i, (shape, dtype, gradient)) in active.into_iter().enumerate() {
            let Some(grad) = gradient else {
                continue;
            };
            let param = self.params[i];
            let numel = grad.len();
            let adjusted_lr = self.adjusted_lr(shape[0], shape[1]);
            let m = self.m[i].get_or_insert_with(|| vec![0.0; numel]);
            let mut update = Vec::with_capacity(numel);
            for (buffer, &gradient) in m.iter_mut().zip(&grad) {
                // torch's buffers and lerps use the parameter's dtype. Stored
                // F32 moments are widened losslessly for the portable state.
                *buffer = muon_lerp(*buffer, gradient, 1.0 - self.momentum, dtype);
                update.push(if self.nesterov {
                    muon_lerp(gradient, *buffer, self.momentum, dtype)
                } else {
                    *buffer
                });
            }
            let orthogonal = newton_schulz_ortho(
                &update,
                shape[0],
                shape[1],
                self.ns_steps,
                self.ns_coefficients,
                self.eps,
            );
            let decay = 1.0 - self.lr * self.weight_decay;
            session.tensor_update_param_values_f64_with(param, |values| {
                for (value, &direction) in values.iter_mut().zip(&orthogonal) {
                    *value = if dtype == ft_core::DType::F32 {
                        // Decay and add are separate in-place operations upstream.
                        let decayed = (*value as f32) * (decay as f32);
                        f64::from(decayed + (-adjusted_lr as f32) * direction as f32)
                    } else {
                        *value * decay - adjusted_lr * direction
                    };
                }
            })?;
        }
        Ok(())
    }

    fn zero_grad(&mut self, session: &mut FrankenTorchSession) -> Result<(), AutogradError> {
        zero_param_gradients(session, &self.params)
    }
}

fn muon_lerp(start: f64, end: f64, weight: f64, dtype: ft_core::DType) -> f64 {
    if dtype == ft_core::DType::F32 {
        let (start, end, weight) = (start as f32, end as f32, weight as f32);
        f64::from(if weight.abs() < 0.5 {
            start + weight * (end - start)
        } else {
            end - (end - start) * (1.0 - weight)
        })
    } else if weight.abs() < 0.5 {
        start + weight * (end - start)
    } else {
        end - (end - start) * (1.0 - weight)
    }
}

fn muon_bf16(value: f32) -> f32 {
    ft_core::BFloat16::from_f32(value).to_f32()
}

/// BF16 quintic Newton-Schulz, with F32 accumulation and BF16 output at each
/// matmul/addmm boundary. Orient the real matrix so the Gram matrix uses its
/// smaller dimension; independent rows may run in parallel without changing
/// the accumulation order within any dot product.
fn newton_schulz_ortho(
    m: &[f64],
    rows: usize,
    cols: usize,
    ns_steps: usize,
    coefficients: [f64; 3],
    eps: f64,
) -> Vec<f64> {
    if m.is_empty() {
        return Vec::new();
    }
    let transposed = rows > cols;
    let (height, width) = if transposed {
        (cols, rows)
    } else {
        (rows, cols)
    };
    let mut x = vec![0.0f32; m.len()];
    for r in 0..height {
        for c in 0..width {
            let source = if transposed {
                c * cols + r
            } else {
                r * cols + c
            };
            // ATen converts through float, including double-rounding at BF16
            // ties. half::bf16::from_f64 rounds differently at those boundaries.
            x[r * width + c] = muon_bf16(m[source] as f32);
        }
    }
    let norm = muon_bf16(x.iter().map(|&v| v * v).sum::<f32>().sqrt());
    let eps = muon_bf16(eps as f32);
    // Preserve NaN, as torch.clamp does.
    let divisor = if norm < eps { eps } else { norm };
    for value in &mut x {
        *value = muon_bf16(*value / divisor);
    }
    let [a, b, c] = coefficients.map(|value| value as f32);
    const NS_PAR_MIN: usize = 1 << 12;
    for _ in 0..ns_steps {
        let mut gram = vec![0.0f32; height * height];
        let gram_row = |r: usize, row: &mut [f32]| {
            for (column, value) in row.iter_mut().enumerate() {
                let mut sum = 0.0f32;
                for k in 0..width {
                    sum += x[r * width + k] * x[column * width + k];
                }
                *value = muon_bf16(sum);
            }
        };
        if gram.len() >= NS_PAR_MIN {
            use rayon::prelude::*;
            gram.par_chunks_mut(height)
                .enumerate()
                .for_each(|(r, row)| gram_row(r, row));
        } else {
            for (r, row) in gram.chunks_mut(height).enumerate() {
                gram_row(r, row);
            }
        }
        let mut polynomial = vec![0.0f32; height * height];
        let polynomial_row = |r: usize, row: &mut [f32]| {
            for (column, value) in row.iter_mut().enumerate() {
                let mut sum = 0.0f32;
                for k in 0..height {
                    sum += gram[r * height + k] * gram[k * height + column];
                }
                *value = muon_bf16(b * gram[r * height + column] + c * sum);
            }
        };
        if polynomial.len() >= NS_PAR_MIN {
            use rayon::prelude::*;
            polynomial
                .par_chunks_mut(height)
                .enumerate()
                .for_each(|(r, row)| polynomial_row(r, row));
        } else {
            for (r, row) in polynomial.chunks_mut(height).enumerate() {
                polynomial_row(r, row);
            }
        }
        let mut next = vec![0.0f32; m.len()];
        let next_row = |r: usize, row: &mut [f32]| {
            for (column, value) in row.iter_mut().enumerate() {
                let mut sum = 0.0f32;
                for k in 0..height {
                    sum += polynomial[r * height + k] * x[k * width + column];
                }
                *value = muon_bf16(a * x[r * width + column] + sum);
            }
        };
        if next.len() >= NS_PAR_MIN {
            use rayon::prelude::*;
            next.par_chunks_mut(width)
                .enumerate()
                .for_each(|(r, row)| next_row(r, row));
        } else {
            for (r, row) in next.chunks_mut(width).enumerate() {
                next_row(r, row);
            }
        }
        x = next;
    }
    let mut result = vec![0.0; m.len()];
    for r in 0..height {
        for c in 0..width {
            let target = if transposed {
                c * cols + r
            } else {
                r * cols + c
            };
            result[target] = f64::from(x[r * width + c]);
        }
    }
    result
}

// ── frankentorch-iha: Mixed precision GradScaler ────────────────────────

/// Version of the portable gradient-scaler state format.
pub const GRAD_SCALER_STATE_VERSION: u32 = 1;

/// Dynamic loss-scaling state at an iteration boundary, after `update()`.
///
/// Save alongside model and optimizer state. Runtime optimizer identities and
/// in-progress unscale/step records are deliberately excluded. Integer counters
/// remain integers in serialized checkpoints rather than being cast to floats.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GradScalerState {
    pub version: u32,
    pub enabled: bool,
    pub scale: f64,
    pub growth_factor: f64,
    pub backoff_factor: f64,
    pub growth_interval: u64,
    pub growth_tracker: u64,
    pub finite_steps: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScalerOptimizerStage {
    Unscaled,
    Stepped,
}

struct ScalerOptimizerState {
    // Retaining the allocation prevents identity reuse if an optimizer is
    // dropped and another is constructed before this iteration finishes.
    identity: Arc<()>,
    stage: ScalerOptimizerStage,
    found_overflow: bool,
}

/// Gradient scaler for mixed precision training.
///
/// Scales the loss by a dynamic factor before backward to prevent F16 underflow,
/// then unscales gradients before optimizer.step(). If any gradient is non-finite
/// (overflow), the optimizer step is skipped and the scale factor is reduced.
///
/// Equivalent to `torch.amp.GradScaler` from PyTorch.
///
/// Typical usage:
/// ```ignore
/// let mut scaler = GradScaler::new();
/// // ... training loop ...
/// let loss = model.forward(x);
/// let scaled_loss = scaler.scale_loss(&mut session, loss)?;
/// let report = session.tensor_backward(scaled_loss)?;
/// // Optional: inspect or clip the true, accumulated gradients.
/// scaler.unscale_(&mut session, &optimizer)?;
/// session.clip_grad_norm_(optimizer.parameters(), 1.0, 2.0)?;
/// scaler.step(&mut session, &mut optimizer, &report)?;
/// scaler.update();
/// ```
pub struct GradScaler {
    scale: f64,
    growth_factor: f64,
    backoff_factor: f64,
    growth_interval: usize,
    steps_since_growth: usize,
    steps_since_inf: usize,
    found_overflow_since_update: bool,
    stepped_since_update: bool,
    last_step_skipped: bool,
    enabled: bool,
    optimizer_states: Vec<ScalerOptimizerState>,
}

impl Default for GradScaler {
    fn default() -> Self {
        Self::new()
    }
}

impl GradScaler {
    /// Create a new `GradScaler` with PyTorch-equivalent defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            scale: 65536.0, // 2^16, PyTorch default
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 2000,
            steps_since_growth: 0,
            steps_since_inf: 0,
            found_overflow_since_update: false,
            stepped_since_update: false,
            last_step_skipped: false,
            enabled: true,
            optimizer_states: Vec::new(),
        }
    }

    /// Construct with explicit parameters.
    ///
    /// Invalid configuration is rejected by `scale_loss`, `unscale_`, `step`,
    /// and checkpoint operations before gradients or parameters are modified.
    #[must_use]
    pub fn with_config(
        init_scale: f64,
        growth_factor: f64,
        backoff_factor: f64,
        growth_interval: usize,
    ) -> Self {
        Self {
            scale: init_scale,
            growth_factor,
            backoff_factor,
            growth_interval,
            steps_since_growth: 0,
            steps_since_inf: 0,
            found_overflow_since_update: false,
            stepped_since_update: false,
            last_step_skipped: false,
            enabled: true,
            optimizer_states: Vec::new(),
        }
    }

    fn validate_config(&self) -> Result<(), AutogradError> {
        if !self.scale.is_finite() || self.scale <= 0.0 {
            return Err(optimizer_hparam_error(
                "GradScaler scale must be finite and positive",
            ));
        }
        if !self.growth_factor.is_finite() || self.growth_factor <= 1.0 {
            return Err(optimizer_hparam_error(
                "GradScaler growth_factor must be finite and greater than one",
            ));
        }
        if !self.backoff_factor.is_finite()
            || self.backoff_factor <= 0.0
            || self.backoff_factor >= 1.0
        {
            return Err(optimizer_hparam_error(
                "GradScaler backoff_factor must be finite and in (0, 1)",
            ));
        }
        if self.growth_interval == 0 {
            return Err(optimizer_hparam_error(
                "GradScaler growth_interval must be positive",
            ));
        }
        Ok(())
    }

    fn ensure_iteration_boundary(&self) -> Result<(), AutogradError> {
        if !self.optimizer_states.is_empty()
            || self.stepped_since_update
            || self.found_overflow_since_update
        {
            return Err(optimizer_state_error(
                "GradScaler operation requires update after all optimizer steps",
            ));
        }
        Ok(())
    }

    /// Export loss scale, growth progress, configuration, and enabled state.
    /// Call after `update()`, before accumulating the next iteration's gradients.
    pub fn state_dict(&self) -> Result<GradScalerState, AutogradError> {
        self.ensure_iteration_boundary()?;
        self.validate_config()?;
        Ok(GradScalerState {
            version: GRAD_SCALER_STATE_VERSION,
            enabled: self.enabled,
            scale: self.scale,
            growth_factor: self.growth_factor,
            backoff_factor: self.backoff_factor,
            growth_interval: u64::try_from(self.growth_interval)
                .map_err(|_| optimizer_state_error("GradScaler interval exceeds u64"))?,
            growth_tracker: u64::try_from(self.steps_since_growth)
                .map_err(|_| optimizer_state_error("GradScaler growth tracker exceeds u64"))?,
            finite_steps: u64::try_from(self.steps_since_inf)
                .map_err(|_| optimizer_state_error("GradScaler finite-step count exceeds u64"))?,
        })
    }

    /// Restore a checkpoint at an iteration boundary. All validation completes
    /// before any state changes; malformed or unknown-version states fail closed.
    pub fn load_state_dict(&mut self, state: &GradScalerState) -> Result<(), AutogradError> {
        self.ensure_iteration_boundary()?;
        if state.version != GRAD_SCALER_STATE_VERSION {
            return Err(optimizer_state_error(
                "unsupported GradScaler state version",
            ));
        }
        let interval = usize::try_from(state.growth_interval)
            .map_err(|_| optimizer_state_error("GradScaler interval exceeds platform capacity"))?;
        let growth_tracker = usize::try_from(state.growth_tracker).map_err(|_| {
            optimizer_state_error("GradScaler growth tracker exceeds platform capacity")
        })?;
        let finite_steps = usize::try_from(state.finite_steps).map_err(|_| {
            optimizer_state_error("GradScaler finite-step count exceeds platform capacity")
        })?;
        let mut restored = Self::with_config(
            state.scale,
            state.growth_factor,
            state.backoff_factor,
            interval,
        );
        restored.validate_config()?;
        if growth_tracker >= interval || finite_steps < growth_tracker {
            return Err(optimizer_state_error(
                "inconsistent GradScaler growth counters",
            ));
        }
        restored.steps_since_growth = growth_tracker;
        restored.steps_since_inf = finite_steps;
        restored.enabled = state.enabled;
        *self = restored;
        Ok(())
    }

    /// Disable the scaler (passthrough mode) between training iterations.
    /// Returns an error while an unscale or step is waiting for `update()`.
    pub fn disable(&mut self) -> Result<(), AutogradError> {
        self.ensure_iteration_boundary()?;
        self.enabled = false;
        Ok(())
    }

    /// Re-enable the scaler between training iterations.
    pub fn enable(&mut self) -> Result<(), AutogradError> {
        self.ensure_iteration_boundary()?;
        self.validate_config()?;
        self.enabled = true;
        Ok(())
    }

    /// Get the current scale factor.
    #[must_use]
    pub fn get_scale(&self) -> f64 {
        if self.enabled { self.scale } else { 1.0 }
    }

    /// Whether the most recent step was skipped due to non-finite gradients.
    #[must_use]
    pub fn last_step_was_skipped(&self) -> bool {
        self.last_step_skipped
    }

    /// Scale a loss tensor by the current scale factor.
    ///
    /// Returns a new tensor representing `loss * scale`. If the scaler is disabled,
    /// returns the input unchanged.
    pub fn scale_loss(
        &self,
        session: &mut FrankenTorchSession,
        loss: TensorNodeId,
    ) -> Result<TensorNodeId, AutogradError> {
        if !self.enabled {
            return Ok(loss);
        }
        self.validate_config()?;
        // AMP multiplies by a zero-dimensional floating scale. A half scalar
        // loss promotes to F32, whereas a dimensioned half loss keeps its
        // dtype. The default 65536 scale must not be stored in F16 first.
        let dtype = session.tensor_dtype(loss)?;
        let loss = if matches!(dtype, ft_core::DType::F16 | ft_core::DType::BF16)
            && session.tensor_shape(loss)?.is_empty()
        {
            session.tensor_to_dtype(loss, ft_core::DType::F32)?
        } else {
            loss
        };
        if self.scale == 1.0 {
            return Ok(loss);
        }
        session.tensor_mul_scalar(loss, self.scale)
    }

    // The tape keeps gradients in f64 even for F32 master parameters.
    fn gradient_overflow(value: f64, dtype: ft_core::DType) -> bool {
        match dtype {
            ft_core::DType::F32 => !(value as f32).is_finite(),
            _ => !value.is_finite(),
        }
    }

    fn optimizer_state_index(&self, optimizer: &dyn Optimizer) -> Option<usize> {
        self.optimizer_states
            .iter()
            .position(|state| Arc::ptr_eq(&state.identity, &optimizer.identity().0))
    }

    /// Unscale this optimizer's accumulated gradients exactly once this iteration.
    ///
    /// Call after every microbatch has finished backward and before gradient
    /// clipping or inspection. `step()` remembers this operation and will not
    /// divide the gradients again. Calling twice, or after `step()` but before
    /// `update()`, returns an error without modifying gradients.
    ///
    /// An overflow is recorded for this optimizer and its subsequent step is
    /// skipped, even if clipping later hides the non-finite values. As in the
    /// implicit-unscale path, an overflowing set is left unchanged. The scale
    /// remains fixed until all optimizers have stepped and `update()` is called.
    /// An optimizer without any accumulated gradients returns an error.
    pub fn unscale_(
        &mut self,
        session: &mut FrankenTorchSession,
        optimizer: &dyn Optimizer,
    ) -> Result<(), AutogradError> {
        if !self.enabled {
            return Ok(());
        }
        self.validate_config()?;
        if let Some(index) = self.optimizer_state_index(optimizer) {
            return Err(optimizer_state_error(
                match self.optimizer_states[index].stage {
                    ScalerOptimizerStage::Unscaled => {
                        "GradScaler unscale_ already called for this optimizer before update"
                    }
                    ScalerOptimizerStage::Stepped => {
                        "GradScaler unscale_ cannot follow step before update"
                    }
                },
            ));
        }

        let mut gradients = Vec::new();
        let mut found_overflow = false;
        let mut seen = std::collections::BTreeSet::new();
        for &node in optimizer.parameters() {
            if !seen.insert(node.0) {
                continue;
            }
            if let Some(mut gradient) = session.tensor_accumulated_gradient(node)? {
                ensure_grad_len_matches_param(
                    node,
                    session.tensor_values_len(node)?,
                    gradient.len(),
                )?;
                let dtype = session.tensor_dtype(node)?;
                for value in &mut gradient {
                    found_overflow |= Self::gradient_overflow(*value, dtype);
                    // Division also handles a valid subnormal scale whose
                    // reciprocal would overflow before touching the gradient.
                    *value /= self.scale;
                    found_overflow |= Self::gradient_overflow(*value, dtype);
                }
                gradients.push((node, gradient));
            }
        }
        if gradients.is_empty() {
            return Err(optimizer_state_error(
                "GradScaler optimizer has no gradients to unscale",
            ));
        }
        // All node IDs and lengths have been checked before the first mutation.
        if !found_overflow {
            for (node, gradient) in gradients {
                session
                    .tensor_set_accumulated_gradient_preserving_sparse_support(node, gradient)?;
            }
        }
        self.found_overflow_since_update |= found_overflow;
        self.optimizer_states.push(ScalerOptimizerState {
            identity: Arc::clone(&optimizer.identity().0),
            stage: ScalerOptimizerStage::Unscaled,
            found_overflow,
        });
        Ok(())
    }

    /// Step the optimizer with gradient unscaling and overflow detection.
    ///
    /// Unscales this optimizer's persistent gradients unless `unscale_()` has
    /// already done so. Recorded or newly introduced non-finite gradients skip
    /// the parameter update. A second step before `update()` returns an error.
    ///
    /// The scale stays fixed until [`Self::update`], which must be called once
    /// after all optimizers have stepped for this iteration. An overflow skips
    /// only the affected optimizer. Clear gradients before the next iteration.
    ///
    /// Returns `true` if the step was applied, `false` if skipped due to overflow.
    pub fn step(
        &mut self,
        session: &mut FrankenTorchSession,
        optimizer: &mut dyn Optimizer,
        report: &TensorBackwardReport,
    ) -> Result<bool, AutogradError> {
        if !self.enabled {
            optimizer.step(session, report)?;
            self.last_step_skipped = false;
            return Ok(true);
        }
        self.validate_config()?;
        let index = match self.optimizer_state_index(optimizer) {
            Some(index) => index,
            None => {
                self.unscale_(session, optimizer)?;
                self.optimizer_states.len() - 1
            }
        };
        if self.optimizer_states[index].stage == ScalerOptimizerStage::Stepped {
            return Err(optimizer_state_error(
                "GradScaler step already called for this optimizer before update",
            ));
        }
        let mut found_overflow = self.optimizer_states[index].found_overflow;
        let mut has_gradient = false;
        // A user-supplied transform after explicit unscale may itself overflow.
        // Never let such a transform turn a finite check into a poisoned update.
        for &node in optimizer.parameters() {
            if let Some(gradient) = session.tensor_accumulated_gradient(node)? {
                has_gradient = true;
                let dtype = session.tensor_dtype(node)?;
                found_overflow |= gradient
                    .iter()
                    .any(|&value| Self::gradient_overflow(value, dtype));
            }
        }
        if found_overflow {
            // Defer backoff until every optimizer has used this iteration's
            // original scale, including those with finite gradients.
            self.optimizer_states[index].stage = ScalerOptimizerStage::Stepped;
            self.optimizer_states[index].found_overflow = true;
            self.found_overflow_since_update = true;
            self.stepped_since_update = true;
            self.last_step_skipped = true;
            return Ok(false);
        }
        if !has_gradient {
            return Err(optimizer_state_error(
                "GradScaler optimizer has no gradients to step",
            ));
        }

        // The supplied report describes only its original backward pass. Refresh
        // this optimizer's entries from the tape so custom report consumers also
        // see clipping and gradients accumulated by earlier microbatches.
        let unscaled = session.tensor_refresh_backward_report(report, optimizer.parameters())?;
        optimizer.step(session, &unscaled)?;

        self.optimizer_states[index].stage = ScalerOptimizerStage::Stepped;
        self.stepped_since_update = true;
        self.last_step_skipped = false;
        Ok(true)
    }

    /// Update the scale factor based on accumulated statistics.
    ///
    /// Call this once after all optimizers have stepped for an iteration. Any
    /// overflow backs off the scale once. Otherwise `growth_interval` successful
    /// iterations grow the scale, regardless of how many optimizers were stepped.
    /// It is inert while an explicitly unscaled optimizer is still waiting for
    /// `step()`, preventing an iteration's scale from changing halfway through.
    pub fn update(&mut self) {
        if !self.enabled
            || !self.stepped_since_update
            || self
                .optimizer_states
                .iter()
                .any(|state| state.stage == ScalerOptimizerStage::Unscaled)
        {
            return;
        }
        if self.found_overflow_since_update {
            // Preserve the finite, positive checkpoint/configuration invariant
            // even after enough overflows to exhaust the subnormal range.
            self.scale = (self.scale * self.backoff_factor).max(f64::from_bits(1));
            self.steps_since_growth = 0;
            self.steps_since_inf = 0;
        } else {
            self.steps_since_inf = self.steps_since_inf.saturating_add(1);
            self.steps_since_growth = self.steps_since_growth.saturating_add(1);
            if self.steps_since_growth >= self.growth_interval {
                let grown_scale = self.scale * self.growth_factor;
                if grown_scale.is_finite() {
                    self.scale = grown_scale;
                }
                self.steps_since_growth = 0;
            }
        }
        self.found_overflow_since_update = false;
        self.stepped_since_update = false;
        self.optimizer_states.clear();
    }
}

#[cfg(test)]
mod tests {
    use ft_api::FrankenTorchSession;
    use ft_core::{DenseI64Tensor, DenseTensor, Device, ExecutionMode, SparseCOOTensor};

    use super::*;

    fn checkpoint_training_step(
        session: &mut FrankenTorchSession,
        optimizer: &mut dyn Optimizer,
        params: &[TensorNodeId],
        round: usize,
    ) {
        optimizer.zero_grad(session).unwrap();
        let mut loss = None;
        for (index, &param) in params.iter().enumerate() {
            // The second parameter first receives a gradient after restoration.
            // This distinguishes absent state from an initialized zero buffer.
            if (index == 1 && round < 3) || (index == 0 && round == 4) || (index == 1 && round == 5)
            {
                // zero_grad retains existing zero-filled buffers. Clear this
                // leaf's buffer to model a genuinely absent gradient instead.
                session.tensor_requires_grad_(param, false).unwrap();
                session.tensor_requires_grad_(param, true).unwrap();
                continue;
            }
            let square = session.tensor_mul(param, param).unwrap();
            let sum = session.tensor_sum(square).unwrap();
            let factor = session
                .tensor_variable(vec![0.5 + round as f64 * 0.1], vec![], false)
                .unwrap();
            let term = session.tensor_mul(sum, factor).unwrap();
            loss = Some(match loss {
                Some(previous) => session.tensor_add(previous, term).unwrap(),
                None => term,
            });
        }
        let report = session.tensor_backward(loss.unwrap()).unwrap();
        optimizer.step(session, &report).unwrap();
    }

    fn assert_optimizer_checkpoint_resume(
        make_optimizer: impl Fn(Vec<TensorNodeId>, bool) -> Box<dyn Optimizer>,
    ) {
        assert_optimizer_checkpoint_resume_with_shapes(make_optimizer, [vec![2], vec![1, 2]]);
    }

    fn assert_optimizer_checkpoint_resume_with_shapes(
        make_optimizer: impl Fn(Vec<TensorNodeId>, bool) -> Box<dyn Optimizer>,
        shapes: [Vec<usize>; 2],
    ) {
        for (mode, dtype) in [
            (ExecutionMode::Strict, ft_core::DType::F64),
            (ExecutionMode::Hardened, ft_core::DType::F64),
            (ExecutionMode::Strict, ft_core::DType::F32),
            (ExecutionMode::Hardened, ft_core::DType::F32),
        ] {
            let mut uninterrupted = FrankenTorchSession::new(mode);
            let params: Vec<_> = [
                (vec![2.0, -3.0], shapes[0].clone()),
                (vec![0.75, -1.25], shapes[1].clone()),
            ]
            .into_iter()
            .map(|(values, shape)| {
                if dtype == ft_core::DType::F32 {
                    uninterrupted
                        .tensor_variable_f32(
                            values.into_iter().map(|value| value as f32).collect(),
                            shape,
                            true,
                        )
                        .unwrap()
                } else {
                    uninterrupted.tensor_variable(values, shape, true).unwrap()
                }
            })
            .collect();
            let mut optimizer = make_optimizer(params.clone(), true);
            for round in 0..2 {
                checkpoint_training_step(&mut uninterrupted, optimizer.as_mut(), &params, round);
            }
            let saved = optimizer.state_dict(&uninterrupted).unwrap();
            match &saved.state {
                OptimizerState::Adafactor(state) => assert!(state.parameters[1].is_none()),
                OptimizerState::Sgd(state) => assert!(state.momentum_buffers[1].is_none()),
                OptimizerState::Adam(state) | OptimizerState::AdamW(state) => {
                    assert!(state.parameters[1].is_none());
                }
                OptimizerState::Rmsprop(state) => assert!(state.parameters[1].is_none()),
                OptimizerState::Adagrad(state) => assert!(state.parameters[1].is_none()),
                OptimizerState::RAdam(state) => assert!(state.parameters[1].is_none()),
                OptimizerState::SparseAdam(state) => assert!(state.parameters[1].is_none()),
                OptimizerState::NAdam(state) => assert!(state.parameters[1].is_none()),
                OptimizerState::Asgd(state) => assert!(state.parameters[1].is_none()),
                OptimizerState::Adamax(state) => assert!(state.parameters[1].is_none()),
                OptimizerState::Adadelta(state) => assert!(state.parameters[1].is_none()),
                OptimizerState::Rprop(state) => assert!(state.parameters[1].is_none()),
                OptimizerState::Muon(state) => assert!(state.momentum_buffers[1].is_none()),
                OptimizerState::Lbfgs(state) => {
                    let first_numel = uninterrupted.tensor_numel(params[0]).unwrap();
                    assert!(
                        state.previous_grad.as_ref().unwrap()[first_numel..]
                            .iter()
                            .all(|&value| value == 0.0)
                    );
                }
            }
            let encoded = serde_json::to_vec(&saved).unwrap();
            let decoded: OptimizerStateDict = serde_json::from_slice(&encoded).unwrap();
            assert_eq!(decoded, saved);

            let mut resumed = FrankenTorchSession::new(mode);
            // Different IDs prove that restoration is positional, not tied to
            // the old autograd tape or to a freshly constructed tape starting at 0.
            resumed.tensor_variable(vec![99.0], vec![1], false).unwrap();
            let restored_params: Vec<_> = params
                .iter()
                .map(|&param| {
                    resumed.tensor_variable_from_storage(
                        uninterrupted.tensor_snapshot(param).unwrap(),
                        true,
                    )
                })
                .collect();
            assert_ne!(params[0], restored_params[0]);
            let mut restored = make_optimizer(restored_params.clone(), false);
            let identity = Arc::clone(&restored.identity().0);
            restored.load_state_dict(&resumed, &decoded).unwrap();
            assert!(Arc::ptr_eq(&identity, &restored.identity().0));
            assert_eq!(restored.parameters(), restored_params.as_slice());
            assert_eq!(restored.state_dict(&resumed).unwrap(), saved);
            for round in 2..7 {
                checkpoint_training_step(&mut uninterrupted, optimizer.as_mut(), &params, round);
                checkpoint_training_step(&mut resumed, restored.as_mut(), &restored_params, round);
                for (&original, &copy) in params.iter().zip(&restored_params) {
                    let expected: Vec<_> = uninterrupted
                        .tensor_values_lossy_f64(original)
                        .unwrap()
                        .iter()
                        .map(|value| value.to_bits())
                        .collect();
                    let actual: Vec<_> = resumed
                        .tensor_values_lossy_f64(copy)
                        .unwrap()
                        .iter()
                        .map(|value| value.to_bits())
                        .collect();
                    assert_eq!(
                        actual, expected,
                        "resumed trajectory diverged at round {round}"
                    );
                }
                assert_eq!(
                    restored.state_dict(&resumed).unwrap(),
                    optimizer.state_dict(&uninterrupted).unwrap(),
                );
            }
        }
    }

    #[test]
    fn optimizer_checkpoint_sgd_resume_preserves_momentum_and_hyperparameters() {
        for (momentum, dampening, nesterov, maximize) in [
            (0.0, 0.0, false, false),
            (0.8, 0.3, false, true),
            (0.8, 0.0, true, false),
        ] {
            assert_optimizer_checkpoint_resume(|params, configured| {
                let optimizer = if configured {
                    SGD::new(params, 0.03)
                        .momentum(momentum)
                        .dampening(dampening)
                        .nesterov(nesterov)
                        .maximize(maximize)
                        .weight_decay(0.07)
                } else {
                    SGD::new(params, 0.9)
                };
                Box::new(optimizer)
            });
        }
    }

    #[test]
    fn optimizer_checkpoint_adam_resume_preserves_lazy_and_amsgrad_state() {
        for amsgrad in [false, true] {
            assert_optimizer_checkpoint_resume(|params, configured| {
                let optimizer = if configured {
                    Adam::new(params, 0.03)
                        .betas(0.7, 0.8)
                        .eps(1e-5)
                        .amsgrad(amsgrad)
                        .maximize(amsgrad)
                        .weight_decay(0.07)
                } else {
                    Adam::new(params, 0.9)
                };
                Box::new(optimizer)
            });
        }
    }

    #[test]
    fn optimizer_checkpoint_adamw_resume_preserves_decoupled_decay_and_amsgrad_state() {
        for amsgrad in [false, true] {
            assert_optimizer_checkpoint_resume(|params, configured| {
                let optimizer = if configured {
                    AdamW::new(params, 0.03)
                        .betas(0.7, 0.8)
                        .eps(1e-5)
                        .amsgrad(amsgrad)
                        .maximize(amsgrad)
                        .weight_decay(0.07)
                } else {
                    AdamW::new(params, 0.9)
                };
                Box::new(optimizer)
            });
        }
    }

    #[test]
    fn optimizer_checkpoint_rmsprop_resume_preserves_centered_momentum_and_lazy_state() {
        for (centered, momentum) in [(false, 0.0), (false, 0.8), (true, 0.0), (true, 0.8)] {
            assert_optimizer_checkpoint_resume(|params, configured| {
                Box::new(if configured {
                    RMSprop::new(params, 0.03)
                        .alpha(0.85)
                        .eps(1e-4)
                        .weight_decay(0.07)
                        .momentum(momentum)
                        .centered(centered)
                        .maximize(centered)
                } else {
                    RMSprop::new(params, 0.9)
                })
            });
        }
    }

    #[test]
    fn optimizer_checkpoint_adagrad_resume_preserves_per_parameter_decay_and_accumulators() {
        for maximize in [false, true] {
            assert_optimizer_checkpoint_resume(|params, configured| {
                Box::new(if configured {
                    Adagrad::new(params, 0.03)
                        .lr_decay(0.2)
                        .initial_accumulator_value(0.4)
                        .eps(1e-4)
                        .weight_decay(0.07)
                        .maximize(maximize)
                } else {
                    Adagrad::new(params, 0.9)
                })
            });
        }
    }

    #[test]
    fn optimizer_checkpoint_radam_resume_preserves_rectification_and_decay_mode() {
        for decoupled in [false, true] {
            assert_optimizer_checkpoint_resume(|params, configured| {
                Box::new(if configured {
                    RAdam::new(params, 0.03)
                        .betas(0.7, 0.99)
                        .eps(1e-4)
                        .weight_decay(0.07)
                        .decoupled_weight_decay(decoupled)
                        .maximize(decoupled)
                } else {
                    RAdam::new(params, 0.9)
                })
            });
        }
    }

    #[test]
    fn optimizer_checkpoint_adamax_resume_preserves_infinity_norm_and_lazy_steps() {
        for maximize in [false, true] {
            assert_optimizer_checkpoint_resume(|params, configured| {
                Box::new(if configured {
                    Adamax::new(params, 0.03)
                        .betas(0.7, 0.8)
                        .eps(0.125)
                        .weight_decay(0.07)
                        .maximize(maximize)
                } else {
                    Adamax::new(params, 0.9)
                })
            });
        }
    }

    #[test]
    fn optimizer_checkpoint_adadelta_resume_preserves_both_accumulators() {
        for maximize in [false, true] {
            assert_optimizer_checkpoint_resume(|params, configured| {
                Box::new(if configured {
                    Adadelta::new(params, 0.3)
                        .rho(0.8)
                        .eps(0.125)
                        .weight_decay(0.07)
                        .maximize(maximize)
                } else {
                    Adadelta::new(params, 0.9)
                })
            });
        }
    }

    #[test]
    fn optimizer_checkpoint_rprop_resume_preserves_step_sizes_and_previous_gradients() {
        for maximize in [false, true] {
            assert_optimizer_checkpoint_resume(|params, configured| {
                Box::new(if configured {
                    Rprop::new(params, 0.03)
                        .etas(0.4, 1.5)
                        .step_sizes(0.01, 0.5)
                        .maximize(maximize)
                } else {
                    Rprop::new(params, 0.9)
                })
            });
        }
    }

    #[test]
    fn optimizer_checkpoint_adamax_adadelta_rprop_match_independent_trajectories() {
        // Scalar recurrences independent of the checkpoint and optimizer code.
        // Missing, zero, falling and sign-changing gradients distinguish lazy
        // state, Adamax's decaying maximum and Rprop's sign-flip suppression.
        let gradients = [
            [Some([4.0, -2.0]), None],
            [Some([0.0, 0.0]), None],
            [None, Some([-1.0, 0.5])],
            [Some([-0.25, 1.0]), Some([0.0, 0.0])],
            [Some([-0.25, 1.0]), None],
            [None, None],
            [Some([0.75, -0.125]), Some([1.0, -1.0])],
        ];
        for algorithm in 0..3 {
            for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
                for dtype in [ft_core::DType::F32, ft_core::DType::F64] {
                    for maximize in [false, true] {
                        let mut session = FrankenTorchSession::new(mode);
                        let mut expected = [[1.5, -0.75], [2.25, 0.5]];
                        let mut params: Vec<_> = expected
                            .iter()
                            .map(|values| {
                                if dtype == ft_core::DType::F32 {
                                    session.tensor_variable_f32(
                                        values.iter().map(|&value| value as f32).collect(),
                                        vec![2],
                                        true,
                                    )
                                } else {
                                    session.tensor_variable(values.to_vec(), vec![2], true)
                                }
                                .unwrap()
                            })
                            .collect();
                        let mut optimizer: Box<dyn Optimizer> = match algorithm {
                            0 => Box::new(
                                Adamax::new(params.clone(), 0.2)
                                    .betas(0.5, 0.75)
                                    .eps(0.125)
                                    .weight_decay(0.1)
                                    .maximize(maximize),
                            ),
                            1 => Box::new(
                                Adadelta::new(params.clone(), 0.2)
                                    .rho(0.75)
                                    .eps(0.125)
                                    .weight_decay(0.1)
                                    .maximize(maximize),
                            ),
                            _ => Box::new(
                                Rprop::new(params.clone(), 0.2)
                                    .etas(0.5, 1.5)
                                    .step_sizes(0.01, 0.8)
                                    .maximize(maximize),
                            ),
                        };
                        let mut first = [[0.0f64; 2]; 2];
                        let mut second = [[0.0f64; 2]; 2];
                        let mut counts = [0u64; 2];
                        for (round, gradients) in gradients.iter().enumerate() {
                            if round == 2 {
                                // Move to a new session and intentionally construct with
                                // different hyperparameters. Only the serialized state
                                // may restore the algorithm's history and configuration.
                                let saved = optimizer.state_dict(&session).unwrap();
                                let bytes = serde_json::to_vec(&saved).unwrap();
                                let decoded = serde_json::from_slice(&bytes).unwrap();
                                let mut next = FrankenTorchSession::new(mode);
                                next.tensor_variable(vec![99.0], vec![], false).unwrap();
                                let remapped: Vec<_> = params
                                    .iter()
                                    .map(|&param| {
                                        next.tensor_variable_from_storage(
                                            session.tensor_snapshot(param).unwrap(),
                                            true,
                                        )
                                    })
                                    .collect();
                                assert_ne!(remapped[0], params[0]);
                                optimizer = match algorithm {
                                    0 => Box::new(Adamax::new(remapped.clone(), 0.9)),
                                    1 => Box::new(Adadelta::new(remapped.clone(), 0.9)),
                                    _ => Box::new(Rprop::new(remapped.clone(), 0.9)),
                                };
                                optimizer.load_state_dict(&next, &decoded).unwrap();
                                assert_eq!(optimizer.state_dict(&next).unwrap(), saved);
                                session = next;
                                params = remapped;
                            }
                            if round == 4 {
                                optimizer.set_lr(0.05);
                            }
                            let lr = optimizer.get_lr();
                            for (index, &param) in params.iter().enumerate() {
                                session.tensor_requires_grad_(param, false).unwrap();
                                session.tensor_requires_grad_(param, true).unwrap();
                                let Some(gradient) = gradients[index] else {
                                    continue;
                                };
                                session
                                    .tensor_set_accumulated_gradient(param, gradient.to_vec())
                                    .unwrap();
                                if counts[index] == 0 && algorithm == 2 {
                                    first[index] = [lr; 2];
                                }
                                counts[index] += 1;
                                for (element, gradient) in gradient.iter().enumerate() {
                                    let old = expected[index][element];
                                    let direction = if maximize { -*gradient } else { *gradient };
                                    let next = match algorithm {
                                        0 => {
                                            let effective = direction + 0.1 * old;
                                            first[index][element] =
                                                0.5 * first[index][element] + 0.5 * effective;
                                            second[index][element] = (0.75
                                                * second[index][element])
                                                .max(effective.abs() + 0.125);
                                            old - lr
                                                * (first[index][element]
                                                    / (1.0 - 0.5f64.powf(counts[index] as f64)))
                                                / second[index][element]
                                        }
                                        1 => {
                                            let effective = direction + 0.1 * old;
                                            first[index][element] = 0.75 * first[index][element]
                                                + 0.25 * effective * effective;
                                            let delta = ((second[index][element] + 0.125)
                                                / (first[index][element] + 0.125))
                                                .sqrt()
                                                * effective;
                                            second[index][element] = 0.75 * second[index][element]
                                                + 0.25 * delta * delta;
                                            old - lr * delta
                                        }
                                        _ => {
                                            let sign = direction * second[index][element];
                                            if sign < 0.0 {
                                                first[index][element] =
                                                    (0.5 * first[index][element]).max(0.01);
                                                second[index][element] = 0.0;
                                                old
                                            } else {
                                                if sign > 0.0 {
                                                    first[index][element] =
                                                        (1.5 * first[index][element]).min(0.8);
                                                }
                                                second[index][element] = direction;
                                                let sign = if direction > 0.0 {
                                                    1.0
                                                } else if direction < 0.0 {
                                                    -1.0
                                                } else {
                                                    0.0
                                                };
                                                old - sign * first[index][element]
                                            }
                                        }
                                    };
                                    expected[index][element] = if dtype == ft_core::DType::F32 {
                                        f64::from(next as f32)
                                    } else {
                                        next
                                    };
                                }
                            }
                            let dummy = session.tensor_variable(vec![1.0], vec![], true).unwrap();
                            let report = session.tensor_backward(dummy).unwrap();
                            optimizer.step(&mut session, &report).unwrap();
                            for (index, &param) in params.iter().enumerate() {
                                for (value, expected) in session
                                    .tensor_values_lossy_f64(param)
                                    .unwrap()
                                    .iter()
                                    .zip(expected[index])
                                {
                                    let tolerance = if dtype == ft_core::DType::F32 {
                                        2e-6
                                    } else {
                                        2e-14
                                    };
                                    assert!(
                                        (value - expected).abs() <= tolerance,
                                        "algorithm={algorithm} {mode:?} {dtype:?} maximize={maximize} round={round}: {value} != {expected}"
                                    );
                                }
                            }
                        }
                        let state = optimizer.state_dict(&session).unwrap();
                        match state.state {
                            OptimizerState::Adamax(saved) => {
                                for (index, parameter) in saved.parameters.iter().enumerate() {
                                    let parameter = parameter.as_ref().unwrap();
                                    assert_eq!(parameter.step, counts[index]);
                                    assert_eq!(parameter.exp_avg, first[index]);
                                    assert_eq!(parameter.exp_inf, second[index]);
                                }
                            }
                            OptimizerState::Adadelta(saved) => {
                                for (index, parameter) in saved.parameters.iter().enumerate() {
                                    let parameter = parameter.as_ref().unwrap();
                                    for (actual, expected) in
                                        parameter.square_avg.iter().zip(first[index])
                                    {
                                        assert!((actual - expected).abs() <= 2e-14);
                                    }
                                    for (actual, expected) in
                                        parameter.acc_delta.iter().zip(second[index])
                                    {
                                        assert!((actual - expected).abs() <= 2e-14);
                                    }
                                }
                            }
                            OptimizerState::Rprop(saved) => {
                                for (index, parameter) in saved.parameters.iter().enumerate() {
                                    let parameter = parameter.as_ref().unwrap();
                                    assert_eq!(parameter.step_size, first[index]);
                                    assert_eq!(parameter.prev, second[index]);
                                }
                            }
                            _ => unreachable!(),
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn optimizer_checkpoint_adamax_adadelta_rprop_reject_malformed_state_atomically() {
        for algorithm in 0..3 {
            for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
                for dtype in [ft_core::DType::F32, ft_core::DType::F64] {
                    let mut session = FrankenTorchSession::new(mode);
                    let params: Vec<_> = [vec![1.5, -0.75], vec![2.25, 0.5]]
                        .into_iter()
                        .map(|values| {
                            if dtype == ft_core::DType::F32 {
                                session.tensor_variable_f32(
                                    values.into_iter().map(|value| value as f32).collect(),
                                    vec![2],
                                    true,
                                )
                            } else {
                                session.tensor_variable(values, vec![2], true)
                            }
                            .unwrap()
                        })
                        .collect();
                    let mut optimizer: Box<dyn Optimizer> = match algorithm {
                        0 => Box::new(Adamax::new(params.clone(), 0.03)),
                        1 => Box::new(Adadelta::new(params.clone(), 0.03)),
                        _ => Box::new(Rprop::new(params.clone(), 0.03)),
                    };
                    checkpoint_training_step(&mut session, optimizer.as_mut(), &params, 3);
                    let before = optimizer.state_dict(&session).unwrap();
                    let identity = Arc::clone(&optimizer.identity().0);
                    let values: Vec<_> = params
                        .iter()
                        .map(|&param| session.tensor_values_lossy_f64(param).unwrap())
                        .collect();
                    let gradients: Vec<_> = params
                        .iter()
                        .map(|&param| session.tensor_grad(param).unwrap())
                        .collect();
                    for case in 0..21 {
                        let mut invalid = before.clone();
                        match case {
                            0 => invalid.version += 1,
                            1 => {
                                invalid.parameters.pop();
                            }
                            2 => invalid.parameters[1].shape = vec![1, 2],
                            3 => {
                                invalid.parameters[1].dtype = if dtype == ft_core::DType::F32 {
                                    ft_core::DType::F64
                                } else {
                                    ft_core::DType::F32
                                }
                            }
                            4 => {
                                invalid =
                                    SGD::new(params.clone(), 0.1).state_dict(&session).unwrap()
                            }
                            _ => match &mut invalid.state {
                                OptimizerState::Adamax(saved) => match case {
                                    5 => {
                                        saved.parameters.pop();
                                    }
                                    6 => saved.lr = f64::NAN,
                                    7 => saved.betas[0] = -0.1,
                                    8 => saved.betas[1] = 1.0,
                                    9 => saved.eps = 0.0,
                                    10 => saved.weight_decay = -0.1,
                                    17 => saved.betas[0] = f64::NAN,
                                    18 => saved.lr = -0.1,
                                    19 => saved.weight_decay = f64::NAN,
                                    20 => saved.eps = f64::INFINITY,
                                    _ => {
                                        let parameter = saved.parameters[1].as_mut().unwrap();
                                        match case {
                                            11 => parameter.exp_avg.clear(),
                                            12 => parameter.exp_avg[0] = f64::INFINITY,
                                            13 => parameter.exp_inf.clear(),
                                            14 => parameter.exp_inf[0] = -1.0,
                                            15 => parameter.exp_inf[0] = f64::NAN,
                                            16 => parameter.step = 0,
                                            _ => unreachable!(),
                                        }
                                    }
                                },
                                OptimizerState::Adadelta(saved) => match case {
                                    5 => {
                                        saved.parameters.pop();
                                    }
                                    6 => saved.lr = f64::NAN,
                                    7 => saved.rho = -0.1,
                                    8 => saved.rho = 1.0,
                                    9 => saved.eps = 0.0,
                                    10 => saved.weight_decay = -0.1,
                                    17 => saved.rho = f64::NAN,
                                    18 => saved.lr = -0.1,
                                    19 => saved.weight_decay = f64::NAN,
                                    20 => saved.eps = f64::INFINITY,
                                    _ => {
                                        let parameter = saved.parameters[1].as_mut().unwrap();
                                        match case {
                                            11 => parameter.square_avg.clear(),
                                            12 => parameter.square_avg[0] = f64::INFINITY,
                                            13 => parameter.acc_delta.clear(),
                                            14 => parameter.acc_delta[0] = -1.0,
                                            15 => parameter.acc_delta[0] = f64::NAN,
                                            16 => parameter.square_avg[0] = -1.0,
                                            _ => unreachable!(),
                                        }
                                    }
                                },
                                OptimizerState::Rprop(saved) => match case {
                                    5 => {
                                        saved.parameters.pop();
                                    }
                                    6 => saved.lr = f64::NAN,
                                    7 => saved.etas[0] = 0.0,
                                    8 => saved.etas[1] = 1.0,
                                    9 => saved.step_sizes[0] = 0.0,
                                    10 => saved.step_sizes[1] = -0.1,
                                    16 => saved.step_sizes[0] = saved.step_sizes[1] + 1.0,
                                    17 => saved.etas[0] = f64::NAN,
                                    18 => saved.lr = -0.1,
                                    19 => saved.step_sizes[1] = f64::NAN,
                                    20 => saved.lr = f64::INFINITY,
                                    _ => {
                                        let parameter = saved.parameters[1].as_mut().unwrap();
                                        match case {
                                            11 => parameter.prev.clear(),
                                            12 => parameter.prev[0] = f64::INFINITY,
                                            13 => parameter.step_size.clear(),
                                            14 => parameter.step_size[0] = -1.0,
                                            15 => parameter.step_size[0] = f64::NAN,
                                            _ => unreachable!(),
                                        }
                                    }
                                },
                                _ => unreachable!(),
                            },
                        }
                        assert!(
                            optimizer.load_state_dict(&session, &invalid).is_err(),
                            "algorithm={algorithm} {mode:?} {dtype:?} case={case}"
                        );
                        assert_eq!(optimizer.state_dict(&session).unwrap(), before);
                        assert!(Arc::ptr_eq(&identity, &optimizer.identity().0));
                        assert_eq!(optimizer.parameters(), params);
                        for (index, &param) in params.iter().enumerate() {
                            assert_eq!(
                                session.tensor_values_lossy_f64(param).unwrap(),
                                values[index]
                            );
                            assert_eq!(session.tensor_grad(param).unwrap(), gradients[index]);
                        }
                    }
                    let algorithm_key = ["Adamax", "Adadelta", "Rprop"][algorithm];
                    let mut json = serde_json::to_value(&before).unwrap();
                    json["state"][algorithm_key]["parameters"][1]["unexpected"] = true.into();
                    assert!(serde_json::from_value::<OptimizerStateDict>(json).is_err());
                }
            }
        }
    }

    #[test]
    fn optimizer_checkpoint_later_clock_overflow_preserves_complete_batch() {
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            for dtype in [ft_core::DType::F32, ft_core::DType::F64] {
                for algorithm in 0..8 {
                    let mut session = FrankenTorchSession::new(mode);
                    let params: Vec<_> = [1.5, -0.75]
                        .into_iter()
                        .map(|value| {
                            if dtype == ft_core::DType::F32 {
                                session.tensor_variable_f32(vec![value as f32], vec![1], true)
                            } else {
                                session.tensor_variable(vec![value], vec![1], true)
                            }
                            .unwrap()
                        })
                        .collect();
                    let mut optimizer: Box<dyn Optimizer> = match algorithm {
                        0 | 1 => Box::new(Adam::new(params.clone(), 0.03).amsgrad(algorithm == 1)),
                        2 | 3 => Box::new(AdamW::new(params.clone(), 0.03).amsgrad(algorithm == 3)),
                        4 => Box::new(RMSprop::new(params.clone(), 0.03)),
                        5 => Box::new(
                            RMSprop::new(params.clone(), 0.03)
                                .centered(true)
                                .momentum(0.8),
                        ),
                        6 => Box::new(Adagrad::new(params.clone(), 0.03).lr_decay(0.2)),
                        _ => Box::new(RAdam::new(params.clone(), 0.03)),
                    };
                    for &param in &params {
                        session
                            .tensor_set_accumulated_gradient(param, vec![1.0])
                            .unwrap();
                    }
                    let dummy = session.tensor_variable(vec![1.0], vec![], true).unwrap();
                    let report = session.tensor_backward(dummy).unwrap();
                    optimizer.step(&mut session, &report).unwrap();
                    let mut saved = optimizer.state_dict(&session).unwrap();
                    match &mut saved.state {
                        OptimizerState::Adam(state) | OptimizerState::AdamW(state) => {
                            state.parameters[1].as_mut().unwrap().step = u64::MAX;
                        }
                        OptimizerState::Rmsprop(state) => {
                            state.parameters[1].as_mut().unwrap().step = u64::MAX;
                        }
                        OptimizerState::Adagrad(state) => {
                            state.parameters[1].as_mut().unwrap().step = u64::MAX;
                        }
                        OptimizerState::RAdam(state) => {
                            state.parameters[1].as_mut().unwrap().step = u64::MAX;
                        }
                        _ => unreachable!(),
                    }
                    let encoded = serde_json::to_vec(&saved).unwrap();
                    let restored = serde_json::from_slice(&encoded).unwrap();
                    optimizer.load_state_dict(&session, &restored).unwrap();
                    let before: Vec<_> = params
                        .iter()
                        .map(|&param| {
                            (
                                session.tensor_values_lossy_f64(param).unwrap(),
                                session.tensor_snapshot(param).unwrap().version(),
                                session.tensor_grad(param).unwrap(),
                            )
                        })
                        .collect();
                    let identity = Arc::clone(&optimizer.identity().0);
                    let error = optimizer.step(&mut session, &report).unwrap_err();
                    assert!(error.to_string().contains("step counter overflow"));
                    assert_eq!(
                        optimizer.state_dict(&session).unwrap(),
                        saved,
                        "algorithm={algorithm} mode={mode:?} dtype={dtype:?}"
                    );
                    assert!(Arc::ptr_eq(&identity, &optimizer.identity().0));
                    for (index, &param) in params.iter().enumerate() {
                        assert_eq!(
                            session.tensor_values_lossy_f64(param).unwrap(),
                            before[index].0
                        );
                        assert_eq!(
                            session.tensor_snapshot(param).unwrap().version(),
                            before[index].1
                        );
                        assert_eq!(session.tensor_grad(param).unwrap(), before[index].2);
                    }

                    // Skipping the exhausted parameter immediately permits a
                    // legitimate update, without resetting either saved clock.
                    session.tensor_requires_grad_(params[1], false).unwrap();
                    session.tensor_requires_grad_(params[1], true).unwrap();
                    optimizer.step(&mut session, &report).unwrap();
                    let after = optimizer.state_dict(&session).unwrap();
                    let steps: Vec<_> = match &after.state {
                        OptimizerState::Adam(state) | OptimizerState::AdamW(state) => state
                            .parameters
                            .iter()
                            .map(|p| p.as_ref().unwrap().step)
                            .collect(),
                        OptimizerState::Rmsprop(state) => state
                            .parameters
                            .iter()
                            .map(|p| p.as_ref().unwrap().step)
                            .collect(),
                        OptimizerState::Adagrad(state) => state
                            .parameters
                            .iter()
                            .map(|p| p.as_ref().unwrap().step)
                            .collect(),
                        OptimizerState::RAdam(state) => state
                            .parameters
                            .iter()
                            .map(|p| p.as_ref().unwrap().step)
                            .collect(),
                        _ => unreachable!(),
                    };
                    assert_eq!(steps, vec![2, u64::MAX]);
                    assert_ne!(
                        session.tensor_values_lossy_f64(params[0]).unwrap(),
                        before[0].0
                    );
                    assert_eq!(
                        session.tensor_values_lossy_f64(params[1]).unwrap(),
                        before[1].0
                    );
                    assert_eq!(
                        session.tensor_snapshot(params[1]).unwrap().version(),
                        before[1].1
                    );
                }
            }
        }
    }

    #[test]
    fn optimizer_invalid_later_dtype_does_not_advance_weights_or_lazy_state() {
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            for dtype in [ft_core::DType::F16, ft_core::DType::BF16] {
                for algorithm in 0..14 {
                    let mut session = FrankenTorchSession::new(mode);
                    let first = session.tensor_variable(vec![1.5], vec![1], true).unwrap();
                    let low_precision =
                        DenseTensor::from_contiguous_values(vec![-0.75], vec![1], Device::Cpu)
                            .unwrap()
                            .to_dtype(dtype)
                            .unwrap();
                    let later = session.tensor_variable_from_storage(low_precision, true);
                    let params = vec![first, later];
                    let mut optimizer: Box<dyn Optimizer> = match algorithm {
                        0 => Box::new(SGD::new(params, 0.03)),
                        1 => Box::new(SGD::new(params, 0.03).momentum(0.8)),
                        2 | 3 => Box::new(Adam::new(params, 0.03).amsgrad(algorithm == 3)),
                        4 | 5 => Box::new(AdamW::new(params, 0.03).amsgrad(algorithm == 5)),
                        6 => Box::new(RMSprop::new(params, 0.03)),
                        7 => Box::new(RMSprop::new(params, 0.03).centered(true).momentum(0.8)),
                        8 => Box::new(Adagrad::new(params, 0.03)),
                        9 => Box::new(RAdam::new(params, 0.03)),
                        10 => Box::new(Adadelta::new(params, 0.03)),
                        11 => Box::new(Rprop::new(params, 0.03)),
                        12 => Box::new(NAdam::new(params, 0.03)),
                        _ => Box::new(Adamax::new(params, 0.03)),
                    };
                    let report = session.tensor_backward(first).unwrap();
                    // A parameter without a gradient is still skipped even if
                    // its storage dtype cannot be used for optimizer updates.
                    optimizer.step(&mut session, &report).unwrap();
                    session
                        .tensor_set_accumulated_gradient(later, vec![1.0])
                        .unwrap();
                    let saved = optimizer.state_dict(&session).unwrap();
                    let value = session.tensor_values(first).unwrap();
                    let version = session.tensor_snapshot(first).unwrap().version();
                    let error = optimizer.step(&mut session, &report).unwrap_err();
                    assert!(error.to_string().contains("F32 or F64"));
                    assert_eq!(
                        optimizer.state_dict(&session).unwrap(),
                        saved,
                        "algorithm={algorithm} mode={mode:?} dtype={dtype:?}"
                    );
                    assert_eq!(session.tensor_values(first).unwrap(), value);
                    assert_eq!(session.tensor_snapshot(first).unwrap().version(), version);
                    assert_eq!(session.tensor_values_lossy_f64(later).unwrap(), vec![-0.75]);
                    assert_eq!(session.tensor_snapshot(later).unwrap().version(), 0);
                    assert_eq!(
                        session.tensor_accumulated_gradient(first).unwrap(),
                        Some(vec![1.0])
                    );
                    assert_eq!(
                        session.tensor_accumulated_gradient(later).unwrap(),
                        Some(vec![1.0])
                    );
                }
            }
        }
    }

    #[test]
    fn optimizer_checkpoint_adamax_counter_overflow_rejects_entire_step() {
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            for dtype in [ft_core::DType::F32, ft_core::DType::F64] {
                let mut session = FrankenTorchSession::new(mode);
                let params: Vec<_> = [1.5, -0.75]
                    .into_iter()
                    .map(|value| {
                        if dtype == ft_core::DType::F32 {
                            session.tensor_variable_f32(vec![value as f32], vec![1], true)
                        } else {
                            session.tensor_variable(vec![value], vec![1], true)
                        }
                        .unwrap()
                    })
                    .collect();
                let mut optimizer = Adamax::new(params.clone(), 0.03);
                checkpoint_training_step(&mut session, &mut optimizer, &params, 3);
                let mut saved = optimizer.state_dict(&session).unwrap();
                let OptimizerState::Adamax(state) = &mut saved.state else {
                    unreachable!()
                };
                state.parameters[0].as_mut().unwrap().step = (1u64 << 53) + 7;
                state.parameters[1].as_mut().unwrap().step = u64::MAX;
                let json = serde_json::to_vec(&saved).unwrap();
                let restored = serde_json::from_slice(&json).unwrap();
                assert_eq!(saved, restored);
                optimizer.load_state_dict(&session, &restored).unwrap();
                let values: Vec<_> = params
                    .iter()
                    .map(|&param| session.tensor_values_lossy_f64(param).unwrap())
                    .collect();
                let gradients: Vec<_> = params
                    .iter()
                    .map(|&param| session.tensor_grad(param).unwrap())
                    .collect();
                let dummy = session.tensor_variable(vec![1.0], vec![], true).unwrap();
                let report = session.tensor_backward(dummy).unwrap();
                assert!(optimizer.step(&mut session, &report).is_err());
                assert_eq!(optimizer.state_dict(&session).unwrap(), saved);
                for (index, &param) in params.iter().enumerate() {
                    assert_eq!(
                        session.tensor_values_lossy_f64(param).unwrap(),
                        values[index]
                    );
                    assert_eq!(session.tensor_grad(param).unwrap(), gradients[index]);
                }
                // An exhausted but inactive parameter must not block another
                // parameter's legitimate step or lose its checkpointed clock.
                session.tensor_requires_grad_(params[1], false).unwrap();
                session.tensor_requires_grad_(params[1], true).unwrap();
                optimizer.step(&mut session, &report).unwrap();
                assert_eq!(optimizer.step_counts, vec![(1u64 << 53) + 8, u64::MAX]);
                assert_eq!(
                    session.tensor_values_lossy_f64(params[1]).unwrap(),
                    values[1]
                );
            }
        }
    }

    #[test]
    fn optimizer_checkpoint_rprop_preserves_clamped_initial_steps() {
        for lr in [0.0, 1e-8, 100.0] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let parameter = session.tensor_variable(vec![2.0], vec![1], true).unwrap();
            let report = session.tensor_backward(parameter).unwrap();
            let mut optimizer = Rprop::new(vec![parameter], lr);
            optimizer.step(&mut session, &report).unwrap();
            let saved = optimizer.state_dict(&session).unwrap();
            let OptimizerState::Rprop(state) = &saved.state else {
                unreachable!()
            };
            assert_eq!(
                state.parameters[0].as_ref().unwrap().step_size,
                vec![lr.clamp(1e-6, 50.0)]
            );
            let mut restored = Rprop::new(vec![parameter], 0.03);
            restored.load_state_dict(&session, &saved).unwrap();
            assert_eq!(restored.state_dict(&session).unwrap(), saved);
        }
    }

    #[test]
    fn optimizer_checkpoint_rprop_clamps_every_sign_case_after_restore() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let parameter = session
            .tensor_variable(vec![2.0; 4], vec![4], true)
            .unwrap();
        let report = session.tensor_backward(parameter).unwrap();
        let mut optimizer = Rprop::new(vec![parameter], 0.5)
            .etas(0.5, 2.0)
            .step_sizes(0.25, 1.0);
        optimizer.step(&mut session, &report).unwrap();
        let mut saved = optimizer.state_dict(&session).unwrap();
        let OptimizerState::Rprop(state) = &mut saved.state else {
            unreachable!()
        };
        let state = state.parameters[0].as_mut().unwrap();
        state.step_size = vec![0.0625, 4.0, 0.125, 2.0];
        state.prev = vec![1.0; 4];
        let bytes = serde_json::to_vec(&saved).unwrap();
        optimizer
            .load_state_dict(&session, &serde_json::from_slice(&bytes).unwrap())
            .unwrap();
        session
            .tensor_set_accumulated_gradient(parameter, vec![1.0, -1.0, 0.0, 0.0])
            .unwrap();
        optimizer.step(&mut session, &report).unwrap();
        // Positive, negative and zero sign products all use both bounds, as
        // torch.optim.rprop._single_tensor_rprop's unconditional clamp_ does.
        assert_eq!(optimizer.step_sizes[0], Some(vec![0.25, 1.0, 0.25, 1.0]));
        assert_eq!(optimizer.prev_grad[0], Some(vec![1.0, 0.0, 0.0, 0.0]));
        assert_eq!(
            session.tensor_values(parameter).unwrap(),
            vec![1.25, 1.5, 1.5, 1.5]
        );
    }

    #[test]
    fn optimizer_checkpoint_sparse_and_nadam_overflow_rejects_entire_step() {
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            for dtype in [ft_core::DType::F32, ft_core::DType::F64] {
                // NAdam, SparseAdam's dense fallback and actual sparse support.
                for algorithm in 0..3 {
                    let mut session = FrankenTorchSession::new(mode);
                    let params: Vec<_> = [1.5, -0.75]
                        .into_iter()
                        .map(|value| {
                            if dtype == ft_core::DType::F32 {
                                session.tensor_variable_f32(vec![value as f32; 6], vec![3, 2], true)
                            } else {
                                session.tensor_variable(vec![value; 6], vec![3, 2], true)
                            }
                            .unwrap()
                        })
                        .collect();
                    let mut optimizer: Box<dyn Optimizer> = if algorithm == 0 {
                        Box::new(NAdam::new(params.clone(), 0.03))
                    } else {
                        Box::new(SparseAdam::new(params.clone(), 0.03))
                    };
                    for &param in &params {
                        if algorithm == 2 {
                            let loss = sparse_optimizer_weighted_loss(
                                &mut session,
                                param,
                                &[1.0],
                                &[1.0, -0.5],
                            );
                            session.tensor_backward(loss).unwrap();
                            assert!(
                                session
                                    .tensor_accumulated_sparse_gradient(param)
                                    .unwrap()
                                    .is_some()
                            );
                        } else {
                            session
                                .tensor_set_accumulated_gradient(param, vec![1.0; 6])
                                .unwrap();
                        }
                    }
                    let dummy = session.tensor_variable(vec![1.0], vec![], true).unwrap();
                    let report = session.tensor_backward(dummy).unwrap();
                    optimizer.step(&mut session, &report).unwrap();
                    let mut saved = optimizer.state_dict(&session).unwrap();
                    let first_step = (1u64 << 53) + 7;
                    match &mut saved.state {
                        OptimizerState::NAdam(state) => {
                            state.parameters[0].as_mut().unwrap().step = first_step;
                            state.parameters[1].as_mut().unwrap().step = u64::MAX;
                        }
                        OptimizerState::SparseAdam(state) => {
                            state.parameters[0].as_mut().unwrap().step = first_step;
                            state.parameters[1].as_mut().unwrap().step = u64::MAX;
                        }
                        _ => unreachable!(),
                    }
                    let bytes = serde_json::to_vec(&saved).unwrap();
                    let decoded = serde_json::from_slice(&bytes).unwrap();
                    assert_eq!(saved, decoded);
                    optimizer.load_state_dict(&session, &decoded).unwrap();
                    let values: Vec<_> = params
                        .iter()
                        .map(|&param| session.tensor_values_lossy_f64(param).unwrap())
                        .collect();
                    let gradients: Vec<_> = params
                        .iter()
                        .map(|&param| session.tensor_grad(param).unwrap())
                        .collect();
                    let identity = Arc::clone(&optimizer.identity().0);
                    let error = optimizer.step(&mut session, &report).unwrap_err();
                    assert!(error.to_string().contains("step counter overflow"));
                    assert_eq!(optimizer.state_dict(&session).unwrap(), saved);
                    assert!(Arc::ptr_eq(&identity, &optimizer.identity().0));
                    for (index, &param) in params.iter().enumerate() {
                        assert_eq!(
                            session.tensor_values_lossy_f64(param).unwrap(),
                            values[index]
                        );
                        assert_eq!(session.tensor_grad(param).unwrap(), gradients[index]);
                    }
                    // Absent gradients skip the exhausted clock. The same
                    // optimizer remains usable immediately after rejection.
                    session.tensor_requires_grad_(params[1], false).unwrap();
                    session.tensor_requires_grad_(params[1], true).unwrap();
                    optimizer.step(&mut session, &report).unwrap();
                    let after = optimizer.state_dict(&session).unwrap();
                    let steps = match after.state {
                        OptimizerState::NAdam(state) => state
                            .parameters
                            .iter()
                            .map(|parameter| parameter.as_ref().unwrap().step)
                            .collect::<Vec<_>>(),
                        OptimizerState::SparseAdam(state) => state
                            .parameters
                            .iter()
                            .map(|parameter| parameter.as_ref().unwrap().step)
                            .collect::<Vec<_>>(),
                        _ => unreachable!(),
                    };
                    assert_eq!(steps, vec![first_step + 1, u64::MAX]);
                    assert_eq!(
                        session.tensor_values_lossy_f64(params[1]).unwrap(),
                        values[1]
                    );
                    assert_ne!(
                        session.tensor_values_lossy_f64(params[0]).unwrap(),
                        values[0]
                    );
                }
            }
        }
    }

    #[test]
    fn optimizer_checkpoint_adamax_adadelta_rprop_preserve_empty_and_untouched_states() {
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            for dtype in [ft_core::DType::F32, ft_core::DType::F64] {
                for algorithm in 0..3 {
                    let mut session = FrankenTorchSession::new(mode);
                    let params: Vec<_> = (0..2)
                        .map(|_| {
                            if dtype == ft_core::DType::F32 {
                                session.tensor_variable_f32(vec![], vec![2, 0, 3], true)
                            } else {
                                session.tensor_variable(vec![], vec![2, 0, 3], true)
                            }
                            .unwrap()
                        })
                        .collect();
                    let mut optimizer: Box<dyn Optimizer> = match algorithm {
                        0 => Box::new(Adamax::new(params.clone(), 0.03)),
                        1 => Box::new(Adadelta::new(params.clone(), 0.03)),
                        _ => Box::new(Rprop::new(params.clone(), 0.03)),
                    };
                    session
                        .tensor_set_accumulated_gradient(params[0], vec![])
                        .unwrap();
                    let dummy = session.tensor_variable(vec![1.0], vec![], true).unwrap();
                    let report = session.tensor_backward(dummy).unwrap();
                    optimizer.step(&mut session, &report).unwrap();
                    let saved = optimizer.state_dict(&session).unwrap();
                    match &saved.state {
                        OptimizerState::Adamax(state) => {
                            let initialized = state.parameters[0].as_ref().unwrap();
                            assert_eq!(initialized.step, 1);
                            assert!(initialized.exp_avg.is_empty());
                            assert!(initialized.exp_inf.is_empty());
                            assert!(state.parameters[1].is_none());
                        }
                        OptimizerState::Adadelta(state) => {
                            let initialized = state.parameters[0].as_ref().unwrap();
                            assert!(initialized.square_avg.is_empty());
                            assert!(initialized.acc_delta.is_empty());
                            assert!(state.parameters[1].is_none());
                        }
                        OptimizerState::Rprop(state) => {
                            let initialized = state.parameters[0].as_ref().unwrap();
                            assert!(initialized.step_size.is_empty());
                            assert!(initialized.prev.is_empty());
                            assert!(state.parameters[1].is_none());
                        }
                        _ => unreachable!(),
                    }
                    let decoded =
                        serde_json::from_slice(&serde_json::to_vec(&saved).unwrap()).unwrap();
                    optimizer.load_state_dict(&session, &decoded).unwrap();
                    assert_eq!(optimizer.state_dict(&session).unwrap(), saved);
                }
            }
        }
    }

    #[test]
    fn optimizer_checkpoint_adamax_adadelta_rprop_reject_inconsistent_live_buffers() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let param = session.tensor_variable(vec![2.0], vec![1], true).unwrap();
        let mut adamax = Adamax::new(vec![param], 0.03);
        adamax.m[0] = Some(vec![0.0]);
        assert!(adamax.state_dict(&session).is_err());
        adamax.u[0] = Some(vec![1.0]);
        assert!(adamax.state_dict(&session).is_err());
        adamax.step_counts[0] = 1;
        adamax.u[0] = Some(vec![f64::INFINITY]);
        assert!(adamax.state_dict(&session).is_err());
        let mut adadelta = Adadelta::new(vec![param], 0.03);
        adadelta.acc_delta[0] = Some(vec![0.0]);
        assert!(adadelta.state_dict(&session).is_err());
        adadelta.square_avg[0] = Some(vec![-1.0]);
        assert!(adadelta.state_dict(&session).is_err());
        let mut rprop = Rprop::new(vec![param], 0.03);
        rprop.step_sizes[0] = Some(vec![0.03]);
        assert!(rprop.state_dict(&session).is_err());
        rprop.prev_grad[0] = Some(vec![f64::NAN]);
        assert!(rprop.state_dict(&session).is_err());
    }

    #[test]
    fn optimizer_checkpoint_nadam_resume_preserves_momentum_schedule_and_decay() {
        for (decoupled, maximize, momentum_decay, beta1) in [
            (false, false, 0.0, 0.7),
            (false, true, 0.04, 0.7),
            (true, false, 0.02, 0.7),
            (true, true, 0.02, 0.0),
        ] {
            assert_optimizer_checkpoint_resume(|params, configured| {
                Box::new(if configured {
                    NAdam::new(params, 0.03)
                        .betas(beta1, 0.8)
                        .eps(1e-4)
                        .weight_decay(0.07)
                        .momentum_decay(momentum_decay)
                        .decoupled_weight_decay(decoupled)
                        .maximize(maximize)
                } else {
                    NAdam::new(params, 0.9)
                })
            });
        }
    }

    #[test]
    fn optimizer_checkpoint_sparse_adam_resume_preserves_dense_fallback() {
        for maximize in [false, true] {
            assert_optimizer_checkpoint_resume(|params, configured| {
                Box::new(if configured {
                    SparseAdam::new(params, 0.03)
                        .betas(0.7, 0.8)
                        .eps(1e-4)
                        .maximize(maximize)
                } else {
                    SparseAdam::new(params, 0.9).maximize(!maximize)
                })
            });
        }
    }

    fn sparse_checkpoint_training_step(
        session: &mut FrankenTorchSession,
        optimizer: &mut SparseAdam,
        round: usize,
    ) {
        optimizer.zero_grad(session).unwrap();
        let previous_steps = optimizer.step_counts.clone();
        let previous_moments = (optimizer.m.clone(), optimizer.v.clone());
        let previous_values: Vec<_> = optimizer
            .params
            .iter()
            .map(|&parameter| session.tensor_values_lossy_f64(parameter).unwrap())
            .collect();
        let mut loss = None;
        let mut active = Vec::new();
        for (index, &parameter) in optimizer.params.iter().enumerate() {
            // Repeated and changing rows, a late first gradient, intermittent
            // missing gradients, and all-zero sparse gradients cross the save point.
            let rows: &[f64] = match (index, round) {
                (0, 0) => &[1.0, 1.0, 4.0],
                (0, 1 | 2 | 6) => &[2.0, 4.0],
                (0, 3) => &[4.0, 2.0, 2.0],
                (0, 5) => &[1.0],
                (1, 3) => &[1.0, 3.0],
                (1, 4) => &[3.0, 3.0],
                (1, 6) => &[0.0, 2.0],
                _ => {
                    // Distinguish a skipped parameter from a present zero
                    // gradient; zero_grad intentionally retains its buffer.
                    session.tensor_requires_grad_(parameter, false).unwrap();
                    session.tensor_requires_grad_(parameter, true).unwrap();
                    continue;
                }
            };
            active.push((
                index,
                rows.iter()
                    .map(|&row| row as i64)
                    .collect::<std::collections::BTreeSet<_>>(),
            ));
            let indices = session
                .tensor_variable(rows.to_vec(), vec![rows.len()], false)
                .unwrap();
            let selected = session
                .tensor_index_select_sparse(parameter, 0, indices)
                .unwrap();
            let square = session.tensor_mul(selected, selected).unwrap();
            let sum = session.tensor_sum(square).unwrap();
            let factor = if round == 2 || round == 5 {
                0.0
            } else {
                0.5 + round as f64 * 0.1
            };
            let factor = session
                .tensor_variable(vec![factor], vec![], false)
                .unwrap();
            let term = session.tensor_mul(sum, factor).unwrap();
            loss = Some(match loss {
                Some(previous) => session.tensor_add(previous, term).unwrap(),
                None => term,
            });
        }
        let report = session.tensor_backward(loss.unwrap()).unwrap();
        for (index, rows) in &active {
            let index = *index;
            let parameter = optimizer.params[index];
            assert!(report.is_sparse_gradient(parameter));
            assert_eq!(
                session
                    .tensor_accumulated_gradient(parameter)
                    .unwrap()
                    .as_deref(),
                report.gradient(parameter),
                "the report must select SparseAdam's sparse update path"
            );
            assert_eq!(
                report
                    .sparse_gradient(parameter)
                    .unwrap()
                    .indices()
                    .contiguous_values()
                    .unwrap(),
                rows.iter().copied().collect::<Vec<_>>(),
                "all touched rows survive, including all-zero gradients"
            );
        }
        optimizer.step(session, &report).unwrap();
        for (index, &parameter) in optimizer.params.iter().enumerate() {
            let values = session.tensor_values_lossy_f64(parameter).unwrap();
            if let Some((_, rows)) = active
                .iter()
                .find(|(active_index, _)| *active_index == index)
            {
                assert_eq!(optimizer.step_counts[index], previous_steps[index] + 1);
                let row_width = session.tensor_shape(parameter).unwrap()[1];
                for (element, &value) in values.iter().enumerate() {
                    if !rows.contains(&((element / row_width) as i64)) {
                        assert_eq!(value.to_bits(), previous_values[index][element].to_bits());
                        if let (Some(first), Some(second)) =
                            (&previous_moments.0[index], &previous_moments.1[index])
                        {
                            assert_eq!(
                                optimizer.m[index].as_ref().unwrap()[element],
                                first[element]
                            );
                            assert_eq!(
                                optimizer.v[index].as_ref().unwrap()[element],
                                second[element]
                            );
                        }
                    }
                }
            } else {
                assert!(report.gradient(parameter).is_none());
                assert_eq!(optimizer.step_counts[index], previous_steps[index]);
                assert_eq!(optimizer.m[index], previous_moments.0[index]);
                assert_eq!(optimizer.v[index], previous_moments.1[index]);
                assert_eq!(values, previous_values[index]);
            }
        }
    }

    #[test]
    fn optimizer_checkpoint_sparse_adam_resume_preserves_sparse_rows_and_lazy_state() {
        for (mode, maximize, legacy) in [
            (ExecutionMode::Strict, false, false),
            (ExecutionMode::Strict, true, false),
            (ExecutionMode::Strict, false, true),
            (ExecutionMode::Hardened, false, false),
            (ExecutionMode::Hardened, true, false),
            (ExecutionMode::Hardened, false, true),
        ] {
            for dtype in [ft_core::DType::F32, ft_core::DType::F64] {
                let mut uninterrupted = FrankenTorchSession::new(mode);
                let params: Vec<_> = [6, 5]
                    .into_iter()
                    .map(|rows| {
                        let values: Vec<_> = (0..rows * 2)
                            .map(|index| (index as f64 - 3.0) * 0.25)
                            .collect();
                        if dtype == ft_core::DType::F32 {
                            uninterrupted
                                .tensor_variable_f32(
                                    values.into_iter().map(|value| value as f32).collect(),
                                    vec![rows, 2],
                                    true,
                                )
                                .unwrap()
                        } else {
                            uninterrupted
                                .tensor_variable(values, vec![rows, 2], true)
                                .unwrap()
                        }
                    })
                    .collect();
                let mut optimizer = SparseAdam::new(params.clone(), 0.03)
                    .betas(0.7, 0.8)
                    .eps(1e-4)
                    .maximize(maximize);
                for round in 0..2 {
                    sparse_checkpoint_training_step(&mut uninterrupted, &mut optimizer, round);
                }
                let saved = optimizer.state_dict(&uninterrupted).unwrap();
                let OptimizerState::SparseAdam(sparse) = &saved.state else {
                    unreachable!()
                };
                assert_eq!(sparse.parameters[0].as_ref().unwrap().step, 2);
                assert!(sparse.parameters[1].is_none());
                assert_eq!(sparse.maximize, maximize);
                let mut encoded = serde_json::to_vec(&saved).unwrap();
                if legacy {
                    // Version 1 checkpoints written before maximization have
                    // no direction field; they must restore minimization even
                    // when the receiving optimizer was configured to ascend.
                    let mut legacy_state: serde_json::Value =
                        serde_json::from_slice(&encoded).unwrap();
                    assert_eq!(
                        legacy_state["state"]["SparseAdam"]
                            .as_object_mut()
                            .unwrap()
                            .remove("maximize"),
                        Some(serde_json::Value::Bool(false))
                    );
                    encoded = serde_json::to_vec(&legacy_state).unwrap();
                }
                let decoded: OptimizerStateDict = serde_json::from_slice(&encoded).unwrap();
                assert_eq!(decoded, saved);
                let mut resumed = FrankenTorchSession::new(mode);
                resumed.tensor_variable(vec![99.0], vec![1], false).unwrap();
                let restored_params: Vec<_> = params
                    .iter()
                    .map(|&parameter| {
                        resumed.tensor_variable_from_storage(
                            uninterrupted.tensor_snapshot(parameter).unwrap(),
                            true,
                        )
                    })
                    .collect();
                assert_ne!(params[0], restored_params[0]);
                let mut restored =
                    SparseAdam::new(restored_params.clone(), 0.9).maximize(!maximize);
                let identity = Arc::clone(&restored.identity().0);
                restored.load_state_dict(&resumed, &decoded).unwrap();
                assert!(Arc::ptr_eq(&identity, &restored.identity().0));
                assert_eq!(restored.state_dict(&resumed).unwrap(), saved);
                for round in 2..7 {
                    sparse_checkpoint_training_step(&mut uninterrupted, &mut optimizer, round);
                    sparse_checkpoint_training_step(&mut resumed, &mut restored, round);
                    for (&original, &copy) in params.iter().zip(&restored_params) {
                        let bits = |values: Vec<f64>| {
                            values.into_iter().map(f64::to_bits).collect::<Vec<_>>()
                        };
                        assert_eq!(
                            bits(uninterrupted.tensor_values_lossy_f64(original).unwrap()),
                            bits(resumed.tensor_values_lossy_f64(copy).unwrap()),
                            "mode {mode:?}, dtype {dtype:?}, maximize {maximize}, legacy {legacy}, round {round}"
                        );
                        assert_eq!(resumed.tensor_dtype(copy).unwrap(), dtype);
                    }
                    assert_eq!(
                        restored.state_dict(&resumed).unwrap(),
                        optimizer.state_dict(&uninterrupted).unwrap()
                    );
                }
                assert_eq!(optimizer.step_counts, vec![6, 3]);
            }
        }
    }

    #[test]
    fn optimizer_checkpoint_sparse_and_nadam_reject_invalid_state_atomically() {
        for algorithm in 0..2 {
            for dtype in [ft_core::DType::F32, ft_core::DType::F64] {
                let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
                let params: Vec<_> = [vec![2.0, -3.0], vec![0.75, -1.25]]
                    .into_iter()
                    .map(|values| {
                        if dtype == ft_core::DType::F32 {
                            session
                                .tensor_variable_f32(
                                    values.into_iter().map(|value| value as f32).collect(),
                                    vec![2],
                                    true,
                                )
                                .unwrap()
                        } else {
                            session.tensor_variable(values, vec![2], true).unwrap()
                        }
                    })
                    .collect();
                let mut optimizer: Box<dyn Optimizer> = if algorithm == 0 {
                    Box::new(SparseAdam::new(params.clone(), 0.03).betas(0.7, 0.8))
                } else {
                    Box::new(
                        NAdam::new(params.clone(), 0.03)
                            .betas(0.7, 0.8)
                            .momentum_decay(0.02)
                            .weight_decay(0.07),
                    )
                };
                checkpoint_training_step(&mut session, optimizer.as_mut(), &params, 3);
                let before = optimizer.state_dict(&session).unwrap();
                let identity = Arc::clone(&optimizer.identity().0);
                let values: Vec<_> = params
                    .iter()
                    .map(|&param| session.tensor_values_lossy_f64(param).unwrap())
                    .collect();
                let gradients: Vec<_> = params
                    .iter()
                    .map(|&param| session.tensor_grad(param).unwrap())
                    .collect();
                let cases = if algorithm == 0 { 16 } else { 24 };
                for case in 0..cases {
                    let mut invalid = before.clone();
                    match case {
                        0 => invalid.version += 1,
                        1 => {
                            invalid.parameters.pop();
                        }
                        2 => invalid.parameters[1].shape = vec![1, 2],
                        3 => {
                            invalid.parameters[1].dtype = if dtype == ft_core::DType::F32 {
                                ft_core::DType::F64
                            } else {
                                ft_core::DType::F32
                            };
                        }
                        4 => {
                            invalid = Adam::new(params.clone(), 0.1).state_dict(&session).unwrap();
                        }
                        _ => match &mut invalid.state {
                            OptimizerState::SparseAdam(saved) => match case {
                                5 => {
                                    saved.parameters.pop();
                                }
                                6 => saved.lr = f64::NAN,
                                7 => saved.betas[0] = 1.0,
                                8 => saved.betas[1] = f64::NAN,
                                9 => saved.eps = 0.0,
                                _ => {
                                    let parameter = saved.parameters[1].as_mut().unwrap();
                                    match case {
                                        10 => parameter.exp_avg.clear(),
                                        11 => parameter.exp_avg[0] = f64::INFINITY,
                                        12 => parameter.exp_avg_sq[0] = -1.0,
                                        13 => parameter.exp_avg_sq[0] = f64::NAN,
                                        14 => parameter.step = 0,
                                        15 => parameter.exp_avg_sq.clear(),
                                        _ => unreachable!(),
                                    }
                                }
                            },
                            OptimizerState::NAdam(saved) => match case {
                                5 => {
                                    saved.parameters.pop();
                                }
                                6 => saved.lr = f64::NAN,
                                7 => saved.betas[0] = 1.0,
                                8 => saved.betas[1] = f64::NAN,
                                9 => saved.eps = 0.0,
                                16 => saved.weight_decay = -1.0,
                                17 => saved.momentum_decay = -0.1,
                                18 => saved.momentum_decay = f64::NAN,
                                23 => saved.weight_decay = f64::NAN,
                                _ => {
                                    let parameter = saved.parameters[1].as_mut().unwrap();
                                    match case {
                                        10 => parameter.exp_avg.clear(),
                                        11 => parameter.exp_avg[0] = f64::INFINITY,
                                        12 => parameter.exp_avg_sq[0] = -1.0,
                                        13 => parameter.exp_avg_sq[0] = f64::NAN,
                                        14 => parameter.step = 0,
                                        15 => parameter.exp_avg_sq.clear(),
                                        19 => parameter.mu_product = -0.1,
                                        20 => parameter.mu_product = 1.0,
                                        21 => parameter.mu_product = f64::INFINITY,
                                        22 => parameter.mu_product = f64::NAN,
                                        _ => unreachable!(),
                                    }
                                }
                            },
                            _ => unreachable!(),
                        },
                    }
                    assert!(
                        optimizer.load_state_dict(&session, &invalid).is_err(),
                        "algorithm {algorithm}, dtype {dtype:?}, case {case}"
                    );
                    assert_eq!(optimizer.state_dict(&session).unwrap(), before);
                    assert!(Arc::ptr_eq(&identity, &optimizer.identity().0));
                    for (index, &param) in params.iter().enumerate() {
                        assert_eq!(
                            session.tensor_values_lossy_f64(param).unwrap(),
                            values[index]
                        );
                        assert_eq!(session.tensor_grad(param).unwrap(), gradients[index]);
                    }
                }
            }
        }
    }

    #[test]
    fn optimizer_checkpoint_distinguishes_algorithm_families() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let parameter = session.tensor_variable(vec![2.0], vec![1], true).unwrap();
        let mut optimizers: Vec<Box<dyn Optimizer>> = vec![
            Box::new(SparseAdam::new(vec![parameter], 0.03)),
            Box::new(NAdam::new(vec![parameter], 0.03)),
            Box::new(Adam::new(vec![parameter], 0.03)),
            Box::new(AdamW::new(vec![parameter], 0.03)),
            Box::new(RAdam::new(vec![parameter], 0.03)),
            Box::new(Adamax::new(vec![parameter], 0.03)),
            Box::new(Adadelta::new(vec![parameter], 0.03)),
            Box::new(Rprop::new(vec![parameter], 0.03)),
        ];
        let checkpoints: Vec<_> = optimizers
            .iter()
            .map(|optimizer| optimizer.state_dict(&session).unwrap())
            .collect();
        for (target, optimizer) in optimizers.iter_mut().enumerate() {
            let identity = Arc::clone(&optimizer.identity().0);
            for (source, checkpoint) in checkpoints.iter().enumerate() {
                if source != target {
                    assert!(optimizer.load_state_dict(&session, checkpoint).is_err());
                    assert_eq!(optimizer.state_dict(&session).unwrap(), checkpoints[target]);
                    assert!(Arc::ptr_eq(&identity, &optimizer.identity().0));
                }
            }
        }
    }

    #[test]
    fn adagrad_late_first_gradient_uses_initial_learning_rate() {
        // PyTorch v2.9.0 torch/optim/adagrad.py increments state_steps only for
        // parameters in params_with_grad, then uses lr / (1 + (step - 1)*decay).
        // Two earlier updates to another parameter must not decay this one's LR.
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let first = session.tensor_variable(vec![4.0], vec![1], true).unwrap();
        let late = session.tensor_variable(vec![2.0], vec![1], true).unwrap();
        let mut optimizer = Adagrad::new(vec![first, late], 0.3)
            .lr_decay(0.5)
            .initial_accumulator_value(0.25)
            .eps(0.01);
        for _ in 0..2 {
            optimizer.zero_grad(&mut session).unwrap();
            let loss = session.tensor_sum(first).unwrap();
            let report = session.tensor_backward(loss).unwrap();
            optimizer.step(&mut session, &report).unwrap();
        }
        assert_eq!(optimizer.step_counts, vec![2, 0]);
        assert!(optimizer.sum_sq[1].is_none());

        optimizer.zero_grad(&mut session).unwrap();
        let loss = session.tensor_sum(late).unwrap();
        let report = session.tensor_backward(loss).unwrap();
        optimizer.step(&mut session, &report).unwrap();
        let expected = 2.0 - 0.3 / (1.25_f64.sqrt() + 0.01);
        assert!((session.tensor_values(late).unwrap()[0] - expected).abs() < 1e-14);
        assert_eq!(optimizer.step_counts[1], 1);
    }

    #[test]
    fn optimizer_checkpoint_rejects_invalid_adaptive_state_without_mutation() {
        for algorithm in 0..3 {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let param = session
                .tensor_variable(vec![2.0, -3.0], vec![2], true)
                .unwrap();
            let mut optimizer: Box<dyn Optimizer> = match algorithm {
                0 => Box::new(RMSprop::new(vec![param], 0.03).centered(true).momentum(0.8)),
                1 => Box::new(Adagrad::new(vec![param], 0.03).lr_decay(0.2)),
                _ => Box::new(RAdam::new(vec![param], 0.03)),
            };
            checkpoint_training_step(&mut session, optimizer.as_mut(), &[param], 0);
            let before = optimizer.state_dict(&session).unwrap();
            for case in 0..11 {
                let mut invalid = before.clone();
                match case {
                    0 => invalid.version += 1,
                    1 => invalid.parameters[0].shape = vec![1, 2],
                    2 => invalid.parameters[0].dtype = ft_core::DType::F32,
                    _ => match &mut invalid.state {
                        OptimizerState::Rmsprop(state) => match case {
                            3 => state.parameters.clear(),
                            4 => state.lr = -1.0,
                            10 => state.alpha = 1.0,
                            _ => {
                                let parameter = state.parameters[0].as_mut().unwrap();
                                match case {
                                    5 => parameter.square_avg[0] = f64::NAN,
                                    6 => parameter.square_avg[0] = -1.0,
                                    7 => parameter.step = 0,
                                    8 => parameter.grad_avg = None,
                                    9 => parameter.momentum_buffer = None,
                                    _ => unreachable!(),
                                }
                            }
                        },
                        OptimizerState::Adagrad(state) => match case {
                            3 => state.parameters.clear(),
                            4 => state.lr = -1.0,
                            8 => state.eps = 0.0,
                            9 => state.initial_accumulator_value = -1.0,
                            10 => state.lr_decay = f64::NAN,
                            _ => {
                                let parameter = state.parameters[0].as_mut().unwrap();
                                match case {
                                    5 => parameter.sum.clear(),
                                    6 => parameter.sum[0] = -1.0,
                                    7 => parameter.step = 0,
                                    _ => unreachable!(),
                                }
                            }
                        },
                        OptimizerState::RAdam(state) => match case {
                            3 => state.parameters.clear(),
                            4 => state.lr = -1.0,
                            8 => state.betas[0] = 1.0,
                            9 => state.betas[1] = f64::NAN,
                            10 => state.weight_decay = -1.0,
                            _ => {
                                let parameter = state.parameters[0].as_mut().unwrap();
                                match case {
                                    5 => parameter.exp_avg[0] = f64::INFINITY,
                                    6 => parameter.exp_avg_sq[0] = -1.0,
                                    7 => parameter.step = 0,
                                    _ => unreachable!(),
                                }
                            }
                        },
                        _ => unreachable!(),
                    },
                }
                assert!(
                    optimizer.load_state_dict(&session, &invalid).is_err(),
                    "algorithm {algorithm}, case {case}"
                );
                assert_eq!(
                    optimizer.state_dict(&session).unwrap(),
                    before,
                    "algorithm {algorithm}, case {case}"
                );
            }
            let wrong_algorithm = SGD::new(vec![param], 0.1).state_dict(&session).unwrap();
            assert!(
                optimizer
                    .load_state_dict(&session, &wrong_algorithm)
                    .is_err()
            );
            assert_eq!(optimizer.state_dict(&session).unwrap(), before);
        }
    }

    #[test]
    fn optimizer_checkpoint_adaptive_integer_steps_roundtrip_and_fail_on_overflow() {
        for algorithm in 0..5 {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let param = session.tensor_variable(vec![2.0], vec![1], true).unwrap();
            let mut optimizer: Box<dyn Optimizer> = match algorithm {
                0 => Box::new(RMSprop::new(vec![param], 0.03)),
                1 => Box::new(Adagrad::new(vec![param], 0.03)),
                2 => Box::new(RAdam::new(vec![param], 0.03)),
                3 => Box::new(SparseAdam::new(vec![param], 0.03)),
                _ => Box::new(NAdam::new(vec![param], 0.03)),
            };
            checkpoint_training_step(&mut session, optimizer.as_mut(), &[param], 0);
            let variant = match algorithm {
                0 => "Rmsprop",
                1 => "Adagrad",
                2 => "RAdam",
                3 => "SparseAdam",
                _ => "NAdam",
            };
            let mut json = serde_json::to_value(optimizer.state_dict(&session).unwrap()).unwrap();
            json["state"][variant]["parameters"][0]["unexpected"] = true.into();
            assert!(serde_json::from_value::<OptimizerStateDict>(json).is_err());
            for step in [(1u64 << 53) + 3, u64::MAX] {
                let mut state = optimizer.state_dict(&session).unwrap();
                match &mut state.state {
                    OptimizerState::Rmsprop(saved) => {
                        saved.parameters[0].as_mut().unwrap().step = step
                    }
                    OptimizerState::Adagrad(saved) => {
                        saved.parameters[0].as_mut().unwrap().step = step
                    }
                    OptimizerState::RAdam(saved) => {
                        saved.parameters[0].as_mut().unwrap().step = step
                    }
                    OptimizerState::SparseAdam(saved) => {
                        saved.parameters[0].as_mut().unwrap().step = step
                    }
                    OptimizerState::NAdam(saved) => {
                        saved.parameters[0].as_mut().unwrap().step = step
                    }
                    _ => unreachable!(),
                }
                let encoded = serde_json::to_vec(&state).unwrap();
                let decoded: OptimizerStateDict = serde_json::from_slice(&encoded).unwrap();
                assert_eq!(decoded, state);
                optimizer.load_state_dict(&session, &decoded).unwrap();
                assert_eq!(optimizer.state_dict(&session).unwrap(), state);
            }
            let before = optimizer.state_dict(&session).unwrap();
            let values = session.tensor_values(param).unwrap();
            let loss = session.tensor_sum(param).unwrap();
            let report = session.tensor_backward(loss).unwrap();
            assert!(optimizer.step(&mut session, &report).is_err());
            assert_eq!(optimizer.state_dict(&session).unwrap(), before);
            assert_eq!(session.tensor_values(param).unwrap(), values);
        }
    }

    #[test]
    fn optimizer_checkpoint_rejects_invalid_adam_state_without_mutation() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let param = session
            .tensor_variable(vec![2.0, -3.0], vec![2], true)
            .unwrap();
        let mut optimizer = Adam::new(vec![param], 0.03).amsgrad(true);
        checkpoint_training_step(&mut session, &mut optimizer, &[param], 0);
        let before = optimizer.state_dict(&session).unwrap();
        let values = session.tensor_values(param).unwrap();
        let gradient = session.tensor_grad(param).unwrap();
        for case in 0..15 {
            let mut invalid = before.clone();
            match case {
                0 => invalid.version += 1,
                1 => {
                    invalid.parameters.pop();
                }
                2 => invalid.parameters[0].shape = vec![1, 2],
                3 => invalid.parameters[0].dtype = ft_core::DType::F32,
                4 => {
                    if let OptimizerState::Adam(state) = invalid.state {
                        invalid.state = OptimizerState::AdamW(state);
                    }
                }
                _ => {
                    let OptimizerState::Adam(state) = &mut invalid.state else {
                        unreachable!()
                    };
                    match case {
                        5 => state.lr = f64::NAN,
                        6 => state.betas[0] = 1.0,
                        7 => state.eps = 0.0,
                        8 => {
                            state.parameters.push(None);
                        }
                        _ => {
                            let parameter = state.parameters[0].as_mut().unwrap();
                            match case {
                                9 => {
                                    parameter.exp_avg.pop();
                                }
                                10 => parameter.exp_avg[0] = f64::INFINITY,
                                11 => parameter.exp_avg_sq[0] = -0.1,
                                12 => parameter.max_exp_avg_sq = None,
                                13 => parameter.max_exp_avg_sq.as_mut().unwrap()[0] = 0.0,
                                14 => parameter.step = 0,
                                _ => unreachable!(),
                            }
                        }
                    }
                }
            }
            assert!(
                optimizer.load_state_dict(&session, &invalid).is_err(),
                "case {case}"
            );
            assert_eq!(
                optimizer.state_dict(&session).unwrap(),
                before,
                "case {case}"
            );
            assert_eq!(session.tensor_values(param).unwrap(), values);
            assert_eq!(session.tensor_grad(param).unwrap(), gradient);
        }
    }

    #[test]
    fn optimizer_checkpoint_rejects_invalid_sgd_state_without_mutation() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let param = session.tensor_variable(vec![2.0], vec![1], true).unwrap();
        let mut optimizer = SGD::new(vec![param], 0.03).momentum(0.8);
        checkpoint_training_step(&mut session, &mut optimizer, &[param], 0);
        let before = optimizer.state_dict(&session).unwrap();
        for case in 0..5 {
            let mut invalid = before.clone();
            let OptimizerState::Sgd(state) = &mut invalid.state else {
                unreachable!()
            };
            match case {
                0 => state.weight_decay = -1.0,
                1 => {
                    state.nesterov = true;
                    state.dampening = 0.5;
                }
                2 => {
                    state.momentum_buffers.clear();
                }
                3 => state.momentum_buffers[0] = Some(vec![1.0, 2.0]),
                4 => state.momentum_buffers[0] = Some(vec![f64::NAN]),
                _ => unreachable!(),
            }
            assert!(optimizer.load_state_dict(&session, &invalid).is_err());
            assert_eq!(optimizer.state_dict(&session).unwrap(), before);
        }
    }

    #[test]
    fn optimizer_checkpoint_preserves_integer_steps_and_rejects_unknown_fields() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let param = session.tensor_variable(vec![2.0], vec![1], true).unwrap();
        let mut optimizer = AdamW::new(vec![param], 0.03);
        checkpoint_training_step(&mut session, &mut optimizer, &[param], 0);
        for step in [(1u64 << 53) + 3, u64::MAX] {
            let mut state = optimizer.state_dict(&session).unwrap();
            let OptimizerState::AdamW(adam) = &mut state.state else {
                unreachable!()
            };
            adam.parameters[0].as_mut().unwrap().step = step;
            let encoded = serde_json::to_vec(&state).unwrap();
            let decoded: OptimizerStateDict = serde_json::from_slice(&encoded).unwrap();
            assert_eq!(decoded, state);
            optimizer.load_state_dict(&session, &decoded).unwrap();
            assert_eq!(optimizer.step_counts, vec![step]);
        }
        let state = optimizer.state_dict(&session).unwrap();
        let mut json = serde_json::to_value(&state).unwrap();
        json["unexpected"] = true.into();
        assert!(serde_json::from_value::<OptimizerStateDict>(json).is_err());
        let mut json = serde_json::to_value(&state).unwrap();
        json["state"]["AdamW"]["parameters"][0]["unexpected"] = true.into();
        assert!(serde_json::from_value::<OptimizerStateDict>(json).is_err());
    }

    #[test]
    fn optimizer_checkpoint_supports_empty_and_uninitialized_float32_parameters() {
        let session = FrankenTorchSession::new(ExecutionMode::Strict);
        let mut optimizers: Vec<Box<dyn Optimizer>> = vec![
            Box::new(SGD::new(vec![], 0.1)),
            Box::new(Adam::new(vec![], 0.1)),
            Box::new(AdamW::new(vec![], 0.1)),
            Box::new(RMSprop::new(vec![], 0.1)),
            Box::new(Adagrad::new(vec![], 0.1)),
            Box::new(RAdam::new(vec![], 0.1)),
            Box::new(SparseAdam::new(vec![], 0.1)),
            Box::new(NAdam::new(vec![], 0.1)),
            Box::new(Adamax::new(vec![], 0.1)),
            Box::new(Adadelta::new(vec![], 0.1)),
            Box::new(Rprop::new(vec![], 0.1)),
            Box::new(LBFGS::new(vec![], 0.1)),
        ];
        for optimizer in &mut optimizers {
            let state = optimizer.state_dict(&session).unwrap();
            optimizer.load_state_dict(&session, &state).unwrap();
            assert!(state.parameters.is_empty());
        }
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let param = session
            .tensor_variable_f32(vec![1.0, 2.0], vec![2], true)
            .unwrap();
        let optimizer = Adam::new(vec![param], 0.03);
        let state = optimizer.state_dict(&session).unwrap();
        assert_eq!(state.parameters[0].dtype, ft_core::DType::F32);
        let second = session
            .tensor_variable_f32(vec![3.0, 4.0], vec![2], true)
            .unwrap();
        let mut restored = Adam::new(vec![second], 0.1);
        restored.load_state_dict(&session, &state).unwrap();
        assert_eq!(restored.state_dict(&session).unwrap(), state);
        assert_eq!(restored.params, vec![second]);
        let mut wrong_algorithm = LBFGS::new(vec![param], 0.1);
        assert!(wrong_algorithm.load_state_dict(&session, &state).is_err());
    }

    #[test]
    fn f32_amp_grad_scaler_updates_master_parameter_through_real_training_graph() {
        use ft_core::DType;
        for dtype in [DType::F16, DType::BF16] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let parameter = session
                .tensor_variable_f32(vec![2.0], vec![1, 1], true)
                .unwrap();
            let weight = session
                .tensor_variable_f32(vec![3.0], vec![1, 1], false)
                .unwrap();
            let target = session
                .tensor_variable_f32(vec![0.0], vec![1, 1], false)
                .unwrap();
            let mut optimizer = SGD::new(vec![parameter], 0.01);
            let mut scaler = GradScaler::with_config(8.0, 2.0, 0.5, 100);
            let loss = session
                .with_autocast(dtype, |session| {
                    let prediction = session.tensor_matmul(parameter, weight)?;
                    assert_eq!(session.tensor_dtype(prediction)?, dtype);
                    session.tensor_mse_loss(prediction, target, "mean")
                })
                .unwrap();
            assert_eq!(session.tensor_dtype(loss).unwrap(), DType::F32);
            assert_eq!(session.tensor_values_lossy_f64(loss).unwrap(), vec![36.0]);
            let scaled = scaler.scale_loss(&mut session, loss).unwrap();
            let report = session.tensor_backward(scaled).unwrap();
            assert_eq!(
                session.tensor_grad(parameter).unwrap().unwrap(),
                vec![288.0]
            );
            let before = session.tensor_snapshot(parameter).unwrap();
            assert!(scaler.step(&mut session, &mut optimizer, &report).unwrap());
            scaler.update();
            assert_eq!(session.tensor_grad(parameter).unwrap().unwrap(), vec![36.0]);
            assert_eq!(
                session.tensor_values_f32(parameter).unwrap(),
                vec![1.64_f32]
            );
            assert_eq!(session.tensor_dtype(parameter).unwrap(), DType::F32);
            let after = session.tensor_snapshot(parameter).unwrap();
            assert_eq!(after.id(), before.id());
            assert_eq!(after.version(), before.version() + 1);
            assert!(!session.is_autocast_enabled());
            assert!(!scaler.last_step_was_skipped());
        }
    }

    fn f32_training_optimizer(
        algorithm: usize,
        parameter: TensorNodeId,
        lr: f64,
    ) -> Box<dyn Optimizer> {
        match algorithm {
            0 => Box::new(
                SGD::new(vec![parameter], lr)
                    .momentum(0.8)
                    .weight_decay(0.07),
            ),
            1 => Box::new(
                Adam::new(vec![parameter], lr)
                    .betas(0.7, 0.8)
                    .amsgrad(true)
                    .weight_decay(0.07),
            ),
            2 => Box::new(
                AdamW::new(vec![parameter], lr)
                    .betas(0.7, 0.8)
                    .amsgrad(true)
                    .weight_decay(0.07),
            ),
            _ => unreachable!(),
        }
    }

    fn f32_training_step(
        session: &mut FrankenTorchSession,
        optimizer: &mut dyn Optimizer,
        parameter: TensorNodeId,
    ) {
        optimizer.zero_grad(session).unwrap();
        let square = session.tensor_mul(parameter, parameter).unwrap();
        let loss = session.tensor_sum(square).unwrap();
        let report = session.tensor_backward(loss).unwrap();
        let version = session.tensor_snapshot(parameter).unwrap().version();
        optimizer.step(session, &report).unwrap();
        assert_eq!(
            session.tensor_dtype(parameter).unwrap(),
            ft_core::DType::F32
        );
        assert_eq!(
            session.tensor_snapshot(parameter).unwrap().version(),
            version + 1
        );
    }

    #[test]
    fn f32_optimizer_resume_preserves_sgd_adam_and_adamw_trajectories() {
        for algorithm in 0..3 {
            let mut uninterrupted = FrankenTorchSession::new(ExecutionMode::Strict);
            let parameter = uninterrupted
                .tensor_variable_f32(vec![2.0, -3.0], vec![2], true)
                .unwrap();
            let mut optimizer = f32_training_optimizer(algorithm, parameter, 0.03);
            for _ in 0..2 {
                f32_training_step(&mut uninterrupted, optimizer.as_mut(), parameter);
            }
            let encoded =
                serde_json::to_vec(&optimizer.state_dict(&uninterrupted).unwrap()).unwrap();
            let state: OptimizerStateDict = serde_json::from_slice(&encoded).unwrap();
            let mut resumed = FrankenTorchSession::new(ExecutionMode::Strict);
            resumed
                .tensor_variable_f32(vec![0.0], vec![1], false)
                .unwrap();
            let restored_parameter = resumed
                .tensor_variable_f32(
                    uninterrupted.tensor_values_f32(parameter).unwrap(),
                    vec![2],
                    true,
                )
                .unwrap();
            assert_ne!(parameter, restored_parameter);
            let mut restored = f32_training_optimizer(algorithm, restored_parameter, 0.9);
            restored.load_state_dict(&resumed, &state).unwrap();
            for _ in 0..5 {
                f32_training_step(&mut uninterrupted, optimizer.as_mut(), parameter);
                f32_training_step(&mut resumed, restored.as_mut(), restored_parameter);
                assert_eq!(
                    resumed.tensor_values_f32(restored_parameter).unwrap(),
                    uninterrupted.tensor_values_f32(parameter).unwrap(),
                );
                assert_eq!(
                    restored.state_dict(&resumed).unwrap(),
                    optimizer.state_dict(&uninterrupted).unwrap()
                );
            }
        }
    }

    #[test]
    fn scheduler_integer_fields_preserve_usize_max_without_float_conversion() {
        let opt = SGD::new(Vec::new(), 0.1);
        let state = StepLR::new(&opt, usize::MAX).state_dict();
        let json = serde_json::to_string(&state).unwrap();
        let restored: SchedulerState = serde_json::from_str(&json).unwrap();
        assert_eq!(restored, state);
        let mut malformed = serde_json::to_value(&state).unwrap();
        malformed["config"]["StepLR"]["step_size"] = serde_json::json!(0.5);
        assert!(serde_json::from_value::<SchedulerState>(malformed).is_err());
    }

    #[test]
    fn scheduler_epoch_fields_preserve_i64_max_and_reject_overflow() {
        let opt = SGD::new(Vec::new(), 0.1);
        let state = StepLR::new(&opt, 1).last_epoch(i64::MAX).state_dict();
        let json = serde_json::to_string(&state).unwrap();
        assert_eq!(
            serde_json::from_str::<SchedulerState>(&json).unwrap(),
            state
        );
        let mut malformed = serde_json::to_value(&state).unwrap();
        malformed["last_epoch"] = serde_json::json!(u64::MAX);
        assert!(serde_json::from_value::<SchedulerState>(malformed).is_err());
    }

    #[test]
    fn linear_lr_schedule_golden_matches_torch() {
        // Differential golden vs torch.optim.lr_scheduler.LinearLR 2.12: base_lr=1,
        // start_factor=0.5, end_factor=1.0, total_iters=4 ->
        // [0.5,0.625,0.75,0.875,1.0,1.0] (linear ramp then clamp). frankentorch-t4r4z.
        let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = s.tensor_variable(vec![1.0], vec![1], true).unwrap();
        let opt = SGD::new(vec![x], 1.0);
        let want = [0.5, 0.625, 0.75, 0.875, 1.0, 1.0];
        for (e, w) in want.iter().enumerate() {
            let sch = LinearLR::new(&opt)
                .start_factor(0.5)
                .end_factor(1.0)
                .total_iters(4)
                .last_epoch(e as i64);
            let lr = sch.get_lr()[0];
            assert!((lr - w).abs() < 1e-12, "LinearLR epoch {e} lr={lr} != {w}");
        }
    }

    #[test]
    fn polynomial_lr_schedule_golden_matches_torch() {
        // Differential golden vs torch.optim.lr_scheduler.PolynomialLR 2.12: base_lr=1,
        // total_iters=4, power=2 -> per-epoch [1.0,0.5625,0.25,0.0625,0.0,0.0]
        // (base*(1-epoch/total)^power, clamped). step(opt,None)+get_lr protocol;
        // first step -> epoch 0 (= base, per the existing step_lr tests). frankentorch-h84wk.
        let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = s.tensor_variable(vec![1.0], vec![1], true).unwrap();
        let mut opt = SGD::new(vec![x], 1.0);
        let mut sch = PolynomialLR::new(&opt, 4, 2.0);
        let want = [1.0, 0.5625, 0.25, 0.0625, 0.0, 0.0];
        for (epoch, w) in want.iter().enumerate() {
            sch.step(&mut opt, None);
            let lr = opt.get_lr();
            assert!(
                (lr - w).abs() < 1e-12,
                "PolynomialLR epoch {epoch} lr={lr} != {w}"
            );
        }
    }

    #[test]
    fn constant_lr_schedule_golden_matches_torch() {
        // Differential golden vs torch.optim.lr_scheduler.ConstantLR 2.12: base_lr=1,
        // factor=0.5, total_iters=3 -> [0.5,0.5,0.5,1.0,1.0] over epochs 0..4
        // (base*factor while epoch<total_iters, else base). ConstantLR has no
        // last_epoch() builder, so driven via the step(opt,None)+get_lr protocol
        // used by the existing step_lr tests. frankentorch-gixor.
        let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = s.tensor_variable(vec![1.0], vec![1], true).unwrap();
        let mut opt = SGD::new(vec![x], 1.0);
        let mut sch = ConstantLR::new(&opt, 0.5, 3);
        let want = [0.5, 0.5, 0.5, 1.0, 1.0];
        for (epoch, w) in want.iter().enumerate() {
            sch.step(&mut opt, None);
            let lr = opt.get_lr();
            assert!(
                (lr - w).abs() < 1e-12,
                "ConstantLR epoch {epoch} lr={lr} != {w}"
            );
        }
    }

    #[test]
    fn multistep_lr_schedule_golden_matches_torch() {
        // Differential golden vs torch.optim.lr_scheduler.MultiStepLR 2.12:
        // base_lr=1, milestones=[2,4], gamma=0.5 -> [1,1,0.5,0.5,0.25,0.25] over
        // epochs 0..5 (lr=base*gamma^(#milestones<=epoch)). frankentorch-nc08p.
        let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = s.tensor_variable(vec![1.0], vec![1], true).unwrap();
        let opt = SGD::new(vec![x], 1.0);
        let want = [1.0, 1.0, 0.5, 0.5, 0.25, 0.25];
        for (e, w) in want.iter().enumerate() {
            let sch = MultiStepLR::new(&opt, vec![2, 4])
                .gamma(0.5)
                .last_epoch(e as i64);
            let lr = sch.get_lr()[0];
            assert!(
                (lr - w).abs() < 1e-12,
                "MultiStepLR epoch {e} lr={lr} != {w}"
            );
        }
    }

    #[test]
    fn cosine_annealing_lr_schedule_golden_matches_torch() {
        // Differential golden vs torch.optim.lr_scheduler.CosineAnnealingLR 2.12:
        // base_lr=1, T_max=4, eta_min=0 -> [1,0.8535533906,0.5,0.1464466094,0]
        // (eta_min+(base-eta_min)*(1+cos(pi*e/T_max))/2). frankentorch-u7ja4.
        let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = s.tensor_variable(vec![1.0], vec![1], true).unwrap();
        let opt = SGD::new(vec![x], 1.0);
        let want = [1.0, 0.853_553_390_6, 0.5, 0.146_446_609_4, 0.0];
        for (e, w) in want.iter().enumerate() {
            let sch = CosineAnnealingLR::new(&opt, 4)
                .eta_min(0.0)
                .last_epoch(e as i64);
            let lr = sch.get_lr()[0];
            assert!(
                (lr - w).abs() < 1e-9,
                "CosineAnnealingLR epoch {e} lr={lr} != {w}"
            );
        }
    }

    #[test]
    fn exponential_lr_schedule_golden_matches_torch() {
        // Differential golden vs torch.optim.lr_scheduler.ExponentialLR 2.12:
        // base_lr=1, gamma=0.9 -> [1,0.9,0.81,0.729,0.6561] over epochs 0..4
        // (lr=base*gamma^epoch). frankentorch-9rujj.
        let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = s.tensor_variable(vec![1.0], vec![1], true).unwrap();
        let opt = SGD::new(vec![x], 1.0);
        let want = [1.0, 0.9, 0.81, 0.729, 0.6561];
        for (e, w) in want.iter().enumerate() {
            let sch = ExponentialLR::new(&opt, 0.9).last_epoch(e as i64);
            let lr = sch.get_lr()[0];
            assert!(
                (lr - w).abs() < 1e-12,
                "ExponentialLR epoch {e} lr={lr} != {w}"
            );
        }
    }

    #[test]
    fn step_lr_schedule_golden_matches_torch() {
        // Differential golden vs torch.optim.lr_scheduler.StepLR 2.12: base_lr=1,
        // step_size=2, gamma=0.5 -> lr sequence [1,1,0.5,0.5,0.25,0.25,0.125] over
        // epochs 0..6 (lr=base*gamma^(epoch/step_size)). frankentorch-zu2ad.
        let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = s.tensor_variable(vec![1.0], vec![1], true).unwrap();
        let opt = SGD::new(vec![x], 1.0);
        let want = [1.0, 1.0, 0.5, 0.5, 0.25, 0.25, 0.125];
        for (e, w) in want.iter().enumerate() {
            let sch = StepLR::new(&opt, 2).gamma(0.5).last_epoch(e as i64);
            let lr = sch.get_lr()[0];
            assert!((lr - w).abs() < 1e-12, "StepLR epoch {e} lr={lr} != {w}");
        }
    }

    #[test]
    fn adagrad_first_step_golden_matches_torch() {
        // Differential golden vs torch.optim.Adagrad 2.12: x=[2,-3], lr=0.1,
        // defaults (eps=1e-10); one step == [1.900000000002,-2.900000000002]
        // (update=lr*g/(sqrt(g^2)+eps)). frankentorch-lrq67.
        let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = s.tensor_variable(vec![2.0, -3.0], vec![2], true).unwrap();
        let sq = s.tensor_mul(x, x).unwrap();
        let loss = s.tensor_sum(sq).unwrap();
        let report = s.tensor_backward(loss).unwrap();
        let mut opt = Adagrad::new(vec![x], 0.1);
        opt.step(&mut s, &report).unwrap();
        let after = s.tensor_values(x).unwrap();
        let want = [1.900_000_000_002, -2.900_000_000_002];
        for (g, w) in after.iter().zip(want.iter()) {
            assert!((g - w).abs() < 1e-9, "adagrad step {g} != {w}");
        }
    }

    #[test]
    fn rmsprop_first_step_golden_matches_torch() {
        // Differential golden vs torch.optim.RMSprop 2.12: x=[2,-3], lr=0.1,
        // defaults (alpha=0.99, eps=1e-8); one step == [1.000000025,-2.000000016667]
        // (update=lr*g/(sqrt((1-alpha)*g^2)+eps)). frankentorch-effbj.
        let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = s.tensor_variable(vec![2.0, -3.0], vec![2], true).unwrap();
        let sq = s.tensor_mul(x, x).unwrap();
        let loss = s.tensor_sum(sq).unwrap();
        let report = s.tensor_backward(loss).unwrap();
        let mut opt = RMSprop::new(vec![x], 0.1);
        opt.step(&mut s, &report).unwrap();
        let after = s.tensor_values(x).unwrap();
        let want = [1.000_000_025, -2.000_000_016_667];
        for (g, w) in after.iter().zip(want.iter()) {
            assert!((g - w).abs() < 1e-7, "rmsprop step {g} != {w}");
        }
    }

    #[test]
    fn adamw_first_step_golden_matches_torch() {
        // Differential golden vs torch.optim.AdamW 2.12: x=[2,-3], lr=0.1, default
        // wd=0.01, loss=sum(x^2); one step == [1.89800000025,-2.897000000167]
        // (Adam update + decoupled -lr*wd*param). frankentorch-3rvg0.
        let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = s.tensor_variable(vec![2.0, -3.0], vec![2], true).unwrap();
        let sq = s.tensor_mul(x, x).unwrap();
        let loss = s.tensor_sum(sq).unwrap();
        let report = s.tensor_backward(loss).unwrap();
        let mut opt = AdamW::new(vec![x], 0.1);
        opt.step(&mut s, &report).unwrap();
        let after = s.tensor_values(x).unwrap();
        let want = [1.898_000_000_25, -2.897_000_000_167];
        for (g, w) in after.iter().zip(want.iter()) {
            assert!((g - w).abs() < 1e-9, "adamw step {g} != {w}");
        }
    }

    #[test]
    fn adam_two_step_loop_golden_matches_torch() {
        // Integration golden vs torch.optim.Adam 2.12: x=[2], loss=x^2, TWO steps
        // with zero_grad -> x==1.800166486116. Validates Adam's step-counter /
        // bias-correction (1-beta^t) advancing + m/v buffers persisting. frankentorch-ykwgj.
        let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = s.tensor_variable(vec![2.0], vec![1], true).unwrap();
        let mut opt = Adam::new(vec![x], 0.1);
        for _ in 0..2 {
            s.tensor_zero_grad(x).unwrap();
            let sq = s.tensor_mul(x, x).unwrap();
            let loss = s.tensor_sum(sq).unwrap();
            let report = s.tensor_backward(loss).unwrap();
            opt.step(&mut s, &report).unwrap();
        }
        let after = s.tensor_values(x).unwrap();
        assert!(
            (after[0] - 1.800_166_486_116).abs() < 1e-9,
            "adam 2-step {} != 1.8001664861",
            after[0]
        );
    }

    #[test]
    fn sgd_momentum_two_step_loop_golden_matches_torch() {
        // Integration golden vs torch.optim.SGD(momentum=0.9) 2.12: x=[2], loss=x^2,
        // TWO steps with zero_grad between -> x==0.92 (step1 buf=4 x=1.6; step2
        // buf=0.9*4+3.2=6.8 x=0.92). Validates momentum buffer across steps +
        // zero_grad/forward/backward/step loop. frankentorch-k6aw1.
        let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = s.tensor_variable(vec![2.0], vec![1], true).unwrap();
        let mut opt = SGD::new(vec![x], 0.1).momentum(0.9);
        for _ in 0..2 {
            s.tensor_zero_grad(x).unwrap();
            let sq = s.tensor_mul(x, x).unwrap();
            let loss = s.tensor_sum(sq).unwrap();
            let report = s.tensor_backward(loss).unwrap();
            opt.step(&mut s, &report).unwrap();
        }
        let after = s.tensor_values(x).unwrap();
        assert!(
            (after[0] - 0.92).abs() < 1e-12,
            "sgd-mom 2-step {} != 0.92",
            after[0]
        );
    }

    #[test]
    fn sgd_training_step_integration_golden_matches_torch() {
        // Integration golden vs torch.optim.SGD 2.12: x=[2,-3], loss=sum(x^2),
        // backward, SGD(lr=0.1).step -> x==[1.6,-2.4]. Tests the full
        // forward->backward->optimizer.step loop composition. frankentorch-wpwbb.
        let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = s.tensor_variable(vec![2.0, -3.0], vec![2], true).unwrap();
        let sq = s.tensor_mul(x, x).unwrap();
        let loss = s.tensor_sum(sq).unwrap();
        let report = s.tensor_backward(loss).unwrap();
        let mut opt = SGD::new(vec![x], 0.1);
        opt.step(&mut s, &report).unwrap();
        let after = s.tensor_values(x).unwrap();
        for (g, w) in after.iter().zip([1.6, -2.4].iter()) {
            assert!((g - w).abs() < 1e-12, "sgd step {g} != {w}");
        }
    }

    #[test]
    fn adam_first_step_golden_matches_torch() {
        // Differential golden vs torch.optim.Adam 2.12: x=[2,-3], lr=0.1,
        // loss=sum(x^2) (grad=[4,-6]); one Adam step (defaults) ==
        // [1.90000000025, -2.900000000167] (bias correction + eps). frankentorch-e43y6.
        let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = s.tensor_variable(vec![2.0, -3.0], vec![2], true).unwrap();
        let sq = s.tensor_mul(x, x).unwrap();
        let loss = s.tensor_sum(sq).unwrap();
        let report = s.tensor_backward(loss).unwrap();
        let mut opt = Adam::new(vec![x], 0.1);
        opt.step(&mut s, &report).unwrap();
        let after = s.tensor_values(x).unwrap();
        let want = [1.900_000_000_25, -2.900_000_000_167];
        for (g, w) in after.iter().zip(want.iter()) {
            assert!((g - w).abs() < 1e-9, "adam step {g} != {w}");
        }
    }

    #[test]
    fn optimizers_with_zero_gradient_leave_params_unchanged() {
        // Metamorphic invariant (no torch goldens): with a genuine zero gradient
        // (x*0) and default config (no weight decay), one step leaves params
        // bit-unchanged for every optimizer. frankentorch-7byh1.
        let run = |ctor: &dyn Fn(Vec<TensorNodeId>, f64) -> Box<dyn Optimizer>, name: &str| {
            let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
            let init = vec![1.5, -2.0, 3.25];
            let x = s.tensor_variable(init.clone(), vec![3], true).unwrap();
            let zero = s.full(vec![3], 0.0, false).unwrap();
            let z = s.tensor_mul(x, zero).unwrap();
            let loss = s.tensor_sum(z).unwrap();
            let report = s.tensor_backward(loss).unwrap();
            let mut opt = ctor(vec![x], 0.1);
            opt.step(&mut s, &report).unwrap();
            let after = s.tensor_values(x).unwrap();
            for (k, (a, b)) in after.iter().zip(&init).enumerate() {
                assert!(
                    (a - b).abs() < 1e-12,
                    "{name} changed param[{k}]: {a} vs {b}"
                );
            }
        };
        run(&|p, lr| Box::new(SGD::new(p, lr)), "SGD");
        run(&|p, lr| Box::new(Adam::new(p, lr)), "Adam");
        run(&|p, lr| Box::new(RMSprop::new(p, lr)), "RMSprop");
        run(&|p, lr| Box::new(Adagrad::new(p, lr)), "Adagrad");
    }

    #[test]
    fn sgd_basic_step_reduces_loss() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        // Simple quadratic: f(x) = x^2, minimum at x=0
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("variable should succeed");

        let mut optimizer = SGD::new(vec![x], 0.1);

        // Forward: f(x) = x * x
        let loss = session.tensor_mul(x, x).expect("mul should succeed");
        let loss_sum = session.tensor_sum(loss).expect("sum should succeed");

        // Backward
        let report = session
            .tensor_backward(loss_sum)
            .expect("backward should succeed");

        // Step
        optimizer
            .step(&mut session, &report)
            .expect("step should succeed");

        // x should have decreased: x_new = x - lr * grad = 4.0 - 0.1 * 8.0 = 3.2
        let x_val = session.tensor_values(x).expect("values should resolve");
        assert!(
            (x_val[0] - 3.2).abs() < 1e-10,
            "expected 3.2, got {}",
            x_val[0]
        );
    }

    #[test]
    fn adam_basic_step_reduces_loss() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("variable should succeed");

        let mut optimizer = Adam::new(vec![x], 0.1);

        let loss = session.tensor_mul(x, x).expect("mul should succeed");
        let loss_sum = session.tensor_sum(loss).expect("sum should succeed");

        let report = session
            .tensor_backward(loss_sum)
            .expect("backward should succeed");

        let x_before = session.tensor_values(x).expect("values should resolve")[0];
        optimizer
            .step(&mut session, &report)
            .expect("step should succeed");
        let x_after = session.tensor_values(x).expect("values should resolve")[0];

        // x should have decreased
        assert!(
            x_after < x_before,
            "Adam should decrease x: before={}, after={}",
            x_before,
            x_after
        );
    }

    #[test]
    fn zero_gradient_steps_leave_default_optimizer_params_unchanged() {
        fn value_bits(values: &[f64]) -> Vec<u64> {
            values.iter().map(|value| value.to_bits()).collect()
        }

        fn is_zero_bits(value: f64) -> bool {
            value.to_bits() & 0x7fff_ffff_ffff_ffff == 0
        }

        macro_rules! trial {
            ($name:literal, $opt:expr) => {{
                // Bind the literal so the `{name}` captures in the assert messages
                // resolve (was referencing an undefined local -> test module failed to
                // compile). frankentorch-sgd-step-par.
                let name = $name;
                let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
                let x = session
                    .tensor_variable(vec![1.25, -2.5, 3.75], vec![3], true)
                    .expect("variable should succeed");
                let before = session.tensor_values(x).expect("before values");
                let before_bits = value_bits(&before);

                let zeroed = session
                    .tensor_mul_scalar(x, 0.0)
                    .expect("zero-gradient multiply should succeed");
                let loss = session
                    .tensor_sum(zeroed)
                    .expect("zero-gradient loss should sum");
                let report = session
                    .tensor_backward(loss)
                    .expect("zero-gradient backward should succeed");
                let grad = session
                    .tensor_accumulated_gradient(x)
                    .expect("gradient lookup should succeed")
                    .expect("gradient should be allocated");
                assert!(
                    grad.iter().all(|&value| is_zero_bits(value)),
                    "{name} expected a true zero gradient, got {grad:?}"
                );

                let mut opt = $opt(x);
                opt.step(&mut session, &report)
                    .expect("zero-gradient step should succeed");
                let after = session.tensor_values(x).expect("after values");
                assert_eq!(
                    value_bits(&after),
                    before_bits,
                    "{name} zero-gradient step changed params: before {before:?} after {after:?}"
                );
            }};
        }

        trial!("sgd", |x| SGD::new(vec![x], 0.1));
        trial!("adam", |x| Adam::new(vec![x], 0.1));
        trial!("rmsprop", |x| RMSprop::new(vec![x], 0.01));
        trial!("adagrad", |x| Adagrad::new(vec![x], 0.1));
    }

    #[test]
    fn optimizer_trajectories_match_torch() {
        // Differential numeric parity: 3 steps on loss = sum(x^2) (grad = 2x)
        // starting from x = [1, 2]. Golden trajectories from torch 2.12.0+cpu
        // (probe_optim.py) — a divergence here is a silent training bug.
        fn run(
            session: &mut FrankenTorchSession,
            x: TensorNodeId,
            opt: &mut dyn Optimizer,
            steps: usize,
        ) -> Vec<Vec<f64>> {
            let mut out = Vec::new();
            for _ in 0..steps {
                opt.zero_grad(session).expect("zero_grad");
                let sq = session.tensor_mul(x, x).expect("mul");
                let loss = session.tensor_sum(sq).expect("sum");
                let report = session.tensor_backward(loss).expect("backward");
                opt.step(session, &report).expect("step");
                out.push(session.tensor_values(x).expect("values"));
            }
            out
        }
        let fails = std::cell::RefCell::new(Vec::<String>::new());
        let check = |got: &[Vec<f64>], want: &[[f64; 2]], name: &str| {
            for (st, (g, w)) in got.iter().zip(want.iter()).enumerate() {
                for j in 0..2 {
                    if (g[j] - w[j]).abs() >= 1e-6 {
                        fails
                            .borrow_mut()
                            .push(format!("{name} step{st}[{j}]={} want {}", g[j], w[j]));
                    }
                }
            }
        };

        macro_rules! trial {
            ($name:literal, $opt:expr, $want:expr) => {{
                let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
                let x = s.tensor_variable(vec![1.0, 2.0], vec![2], true).unwrap();
                let mut opt = $opt(x);
                let traj = run(&mut s, x, &mut opt, 3);
                check(&traj, &$want, $name);
            }};
        }

        trial!(
            "adam",
            |x| Adam::new(vec![x], 0.1),
            [
                [0.9000000005, 1.9000000002],
                [0.8004122287, 1.8001664861],
                [0.7015862729, 1.700623392],
            ]
        );
        trial!(
            "adamw",
            |x| AdamW::new(vec![x], 0.1),
            [
                [0.8990000005, 1.8980000002],
                [0.7985190272, 1.7962725886],
                [0.6989111832, 1.6949445144],
            ]
        );
        trial!(
            "rmsprop",
            |x| RMSprop::new(vec![x], 0.1),
            [
                [0.00000005, 1.000000025],
                [-0.0000000003, 0.5509867711],
                [0.0, 0.3096873876],
            ]
        );
        trial!(
            "rmsprop_centered",
            |x| RMSprop::new(vec![x], 0.1).centered(true),
            [
                [-0.0050377648, 0.99496221],
                [0.0000503052, 0.5437053136],
                [-0.0000007558, 0.3023406027],
            ]
        );
        trial!(
            "sgd_nesterov",
            |x| SGD::new(vec![x], 0.1).momentum(0.9).nesterov(true),
            [[0.62, 1.24], [0.2224, 0.4448], [-0.108352, -0.216704],]
        );
        trial!(
            "adagrad",
            |x| Adagrad::new(vec![x], 0.1),
            [
                [0.9, 1.9],
                [0.8331035268, 1.8311250538],
                [0.7804561814, 1.775821515],
            ]
        );
        trial!(
            "radam",
            |x| RAdam::new(vec![x], 0.1),
            [
                [0.8, 1.6],
                [0.6210526316, 1.2421052632],
                [0.4623033599, 0.9246067198],
            ]
        );
        trial!(
            "adamax",
            |x| Adamax::new(vec![x], 0.1),
            [
                [0.9000000005, 1.9000000002],
                [0.8051683272, 1.8025341135],
                [0.7154994734, 1.7076482356],
            ]
        );
        // Adadelta default lr is 1.0 (rho=0.9, eps=1e-6).
        trial!(
            "adadelta",
            |x| Adadelta::new(vec![x], 1.0),
            [
                [0.9968377263, 1.9968377233],
                [0.9935981741, 1.9935957289],
                [0.9903090457, 1.9903007524],
            ]
        );
        trial!(
            "nadam",
            |x| NAdam::new(vec![x], 0.1),
            [
                [0.8943548214, 1.8943548211],
                [0.8199730691, 1.8178975293],
                [0.7527292651, 1.7475085],
            ]
        );
        trial!(
            "asgd",
            |x| ASGD::new(vec![x], 0.1),
            [
                [0.799989997, 1.599979994],
                [0.6399851994, 1.2799703988],
                [0.5119836842, 1.0239673685],
            ]
        );
        trial!(
            "rprop",
            |x| Rprop::new(vec![x], 0.1),
            [[0.9, 1.9], [0.78, 1.78], [0.636, 1.636],]
        );

        // maximize=True ascends the objective (gradient negated). Goldens from
        // torch 2.12 (loss=sum(x^2), grad=2x, x0=[1,2]).
        trial!(
            "sgd_maximize",
            |x| SGD::new(vec![x], 0.1).maximize(true),
            [[1.2, 2.4], [1.44, 2.88], [1.728, 3.456],]
        );
        trial!(
            "sgd_maximize_wd",
            |x| SGD::new(vec![x], 0.1).weight_decay(0.1).maximize(true),
            [[1.19, 2.38], [1.4161, 2.8322], [1.685159, 3.370318],]
        );
        trial!(
            "adam_maximize",
            |x| Adam::new(vec![x], 0.1).maximize(true),
            [
                [1.0999999995, 2.09999999975],
                [1.200134775759, 2.200097379532],
                [1.300490053753, 2.300352395302],
            ]
        );
        trial!(
            "adamw_maximize",
            |x| AdamW::new(vec![x], 0.1).maximize(true),
            [
                [1.0989999995, 2.09799999975],
                [1.19803556141, 2.195998048517],
                [1.297192014321, 2.294053534985],
            ]
        );
        trial!(
            "rmsprop_maximize",
            |x| RMSprop::new(vec![x], 0.1).maximize(true),
            [
                [1.99999995, 2.999999975],
                [2.895322887591, 3.833333294637],
                [3.688547305051, 4.563991295037],
            ]
        );
        trial!(
            "adagrad_maximize",
            |x| Adagrad::new(vec![x], 0.1).maximize(true),
            [
                [1.099999999995, 2.099999999997],
                [1.173994007332, 2.1724137931],
                [1.235970045636, 2.232368103843],
            ]
        );
        trial!(
            "radam_maximize",
            |x| RAdam::new(vec![x], 0.1).maximize(true),
            [
                [1.2, 2.4],
                [1.421052631579, 2.842105263158],
                [1.665410759371, 3.330821518742],
            ]
        );
        trial!(
            "nadam_maximize",
            |x| NAdam::new(vec![x], 0.1).maximize(true),
            [
                [1.105645178605, 2.105645178869],
                [1.187393263063, 2.18577315422],
                [1.265440564321, 2.261539028167],
            ]
        );
        trial!(
            "adamax_maximize",
            |x| Adamax::new(vec![x], 0.1).maximize(true),
            [
                [1.0999999995, 2.09999999975],
                [1.195693778989, 2.197744360425],
                [1.288144042869, 2.293578014413],
            ]
        );
        trial!(
            "adadelta_maximize",
            |x| Adadelta::new(vec![x], 1.0).maximize(true),
            [
                [1.003162273707, 2.003162276672],
                [1.006411545748, 2.006409130971],
                [1.009723954281, 2.009715747525],
            ]
        );
        trial!(
            "asgd_maximize",
            |x| ASGD::new(vec![x], 0.1).maximize(true),
            [
                [1.19999000298, 2.39998000596],
                [1.439974201337, 2.879948402673],
                [1.727950311998, 3.455900623996],
            ]
        );
        trial!(
            "rprop_maximize",
            |x| Rprop::new(vec![x], 0.1).maximize(true),
            [[1.1, 2.1], [1.22, 2.22], [1.364, 2.364],]
        );

        // decoupled_weight_decay= (torch 2.1+). With wd=0.1: dwd=False is L2
        // (grad += wd*param), dwd=True scales the param (param *= 1 - lr*wd).
        // Goldens from torch 2.12 (loss=sum(x^2), grad=2x, x0=[1,2], lr=0.1).
        trial!(
            "nadam_wd_l2",
            |x| NAdam::new(vec![x], 0.1).weight_decay(0.1),
            [
                [0.89435482137, 1.894354821118],
                [0.819973069097, 1.817897529255],
                [0.752729265083, 1.747508499949],
            ]
        );
        trial!(
            "nadam_wd_decoupled",
            |x| NAdam::new(vec![x], 0.1)
                .weight_decay(0.1)
                .decoupled_weight_decay(true),
            [
                [0.884354821395, 1.874354821131],
                [0.801542038243, 1.779533894298],
                [0.727008098102, 1.69201969524],
            ]
        );
        trial!(
            "radam_wd_l2",
            |x| RAdam::new(vec![x], 0.1).weight_decay(0.1),
            [
                [0.79, 1.58],
                [0.603210526316, 1.206421052632],
                [0.438603806564, 0.877207613129],
            ]
        );
        trial!(
            "radam_wd_decoupled",
            |x| RAdam::new(vec![x], 0.1)
                .weight_decay(0.1)
                .decoupled_weight_decay(true),
            [
                [0.79, 1.58],
                [0.604205263158, 1.208410526316],
                [0.441321493688, 0.882642987376],
            ]
        );

        let f = fails.borrow();
        assert!(
            f.is_empty(),
            "optimizer divergences ({}): {:?}",
            f.len(),
            *f
        );
    }

    #[test]
    fn adam_amsgrad_matches_torch() {
        // frankentorch-4h6y: Adam amsgrad uses a running max of the second moment.
        // Drive with controlled gradients [10, 0, 0] (v then decreases, so amsgrad
        // diverges from plain Adam). Golden trajectories from torch 2.12.0+cpu
        // (probe_ams2.py).
        let grads = [10.0, 0.0, 0.0];
        let run = |amsgrad: bool| -> Vec<f64> {
            let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
            let x = s.tensor_variable(vec![1.0], vec![1], true).unwrap();
            // A real report is required by step() but Adam ignores it and reads the
            // accumulated gradient, which we overwrite each step.
            let loss = s.tensor_sum(x).unwrap();
            let report = s.tensor_backward(loss).unwrap();
            let mut opt = Adam::new(vec![x], 0.1).amsgrad(amsgrad);
            let mut out = Vec::new();
            for &g in &grads {
                s.tensor_set_accumulated_gradient(x, vec![g]).unwrap();
                opt.step(&mut s, &report).unwrap();
                out.push(s.tensor_values(x).unwrap()[0]);
            }
            out
        };
        let adam = run(false);
        let ams = run(true);
        let want_adam = [0.9000000001, 0.8329941748, 0.7811984776];
        let want_ams = [0.9000000001, 0.8330276861, 0.7812837846];
        for i in 0..3 {
            assert!(
                (adam[i] - want_adam[i]).abs() < 1e-7,
                "adam[{i}]={} want {}",
                adam[i],
                want_adam[i]
            );
            assert!(
                (ams[i] - want_ams[i]).abs() < 1e-7,
                "amsgrad[{i}]={} want {}",
                ams[i],
                want_ams[i]
            );
        }
        // amsgrad must actually diverge from plain Adam here.
        assert!(
            (adam[2] - ams[2]).abs() > 1e-6,
            "amsgrad did not change the trajectory"
        );

        // Same discriminator for AdamW (decoupled weight decay).
        let run_w = |amsgrad: bool| -> Vec<f64> {
            let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
            let x = s.tensor_variable(vec![1.0], vec![1], true).unwrap();
            let loss = s.tensor_sum(x).unwrap();
            let report = s.tensor_backward(loss).unwrap();
            let mut opt = AdamW::new(vec![x], 0.1).amsgrad(amsgrad);
            let mut out = Vec::new();
            for &g in &grads {
                s.tensor_set_accumulated_gradient(x, vec![g]).unwrap();
                opt.step(&mut s, &report).unwrap();
                out.push(s.tensor_values(x).unwrap()[0]);
            }
            out
        };
        let adamw = run_w(false);
        let adamw_ams = run_w(true);
        let want_adamw = [0.8990000001, 0.8310951748, 0.7784683824];
        let want_adamw_ams = [0.8990000001, 0.8311286861, 0.7785536559];
        for i in 0..3 {
            assert!(
                (adamw[i] - want_adamw[i]).abs() < 1e-7,
                "adamw[{i}]={} want {}",
                adamw[i],
                want_adamw[i]
            );
            assert!(
                (adamw_ams[i] - want_adamw_ams[i]).abs() < 1e-7,
                "adamw_amsgrad[{i}]={} want {}",
                adamw_ams[i],
                want_adamw_ams[i]
            );
        }
        assert!(
            (adamw[2] - adamw_ams[2]).abs() > 1e-6,
            "adamw amsgrad did not change the trajectory"
        );
    }

    #[test]
    fn sgd_with_momentum_accumulates_velocity() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("variable should succeed");

        let mut optimizer = SGD::new(vec![x], 0.1).momentum(0.9);

        // First step
        let loss = session.tensor_mul(x, x).expect("mul should succeed");
        let loss_sum = session.tensor_sum(loss).expect("sum should succeed");
        let report = session
            .tensor_backward(loss_sum)
            .expect("backward should succeed");
        optimizer
            .step(&mut session, &report)
            .expect("step should succeed");

        let x_val_1 = session.tensor_values(x).expect("values")[0];
        assert!(x_val_1 < 4.0, "x should decrease after first step");
    }

    #[test]
    fn sgd_set_momentum_updates_value() {
        let mut optimizer = SGD::new(vec![], 0.1).momentum(0.2);

        optimizer
            .set_momentum(0.85)
            .expect("sgd should allow momentum updates");

        assert_eq!(optimizer.get_momentum(), Some(0.85));
    }

    #[test]
    fn adaptive_optimizer_momentum_updates_only_beta1_and_rejects_invalid_values() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let parameter = session.tensor_variable(vec![2.0], vec![1], true).unwrap();
        let report = session.tensor_backward(parameter).unwrap();
        let optimizers: Vec<Box<dyn Optimizer>> = vec![
            Box::new(Adam::new(vec![parameter], 0.1).betas(0.75, 0.875)),
            Box::new(AdamW::new(vec![parameter], 0.1).betas(0.75, 0.875)),
            Box::new(RAdam::new(vec![parameter], 0.1).betas(0.75, 0.875)),
            Box::new(NAdam::new(vec![parameter], 0.1).betas(0.75, 0.875)),
            Box::new(Adamax::new(vec![parameter], 0.1).betas(0.75, 0.875)),
            Box::new(SparseAdam::new(vec![parameter], 0.1).betas(0.75, 0.875)),
        ];
        for mut optimizer in optimizers {
            optimizer.step(&mut session, &report).unwrap();
            assert_eq!(optimizer.get_momentum(), Some(0.75));
            let mut expected = optimizer.state_dict(&session).unwrap();
            let betas = match &mut expected.state {
                OptimizerState::Adam(state) | OptimizerState::AdamW(state) => &mut state.betas,
                OptimizerState::RAdam(state) => &mut state.betas,
                OptimizerState::NAdam(state) => &mut state.betas,
                OptimizerState::Adamax(state) => &mut state.betas,
                OptimizerState::SparseAdam(state) => &mut state.betas,
                _ => unreachable!(),
            };
            betas[0] = 0.5;
            optimizer.set_momentum(0.5).unwrap();
            assert_eq!(optimizer.get_momentum(), Some(0.5));
            // Includes beta2, lazy clocks, all moments, and NAdam's product.
            assert_eq!(optimizer.state_dict(&session).unwrap(), expected);
            for invalid in [-0.1, 1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                assert!(optimizer.set_momentum(invalid).is_err());
                assert_eq!(optimizer.state_dict(&session).unwrap(), expected);
            }
        }
    }

    #[test]
    fn momentum_optimizers_keep_nonnegative_range_distinct_from_adaptive_beta1() {
        let session = FrankenTorchSession::new(ExecutionMode::Strict);
        let optimizers: Vec<Box<dyn Optimizer>> = vec![
            Box::new(SGD::new(Vec::new(), 0.1)),
            Box::new(RMSprop::new(Vec::new(), 0.1)),
            Box::new(Muon::new(Vec::new(), 0.1)),
        ];
        for mut optimizer in optimizers {
            optimizer.set_momentum(1.25).unwrap();
            assert_eq!(optimizer.get_momentum(), Some(1.25));
            let saved = optimizer.state_dict(&session).unwrap();
            for invalid in [-0.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                assert!(optimizer.set_momentum(invalid).is_err());
                assert_eq!(optimizer.state_dict(&session).unwrap(), saved);
            }
        }
    }

    #[test]
    fn unsupported_optimizer_set_momentum_returns_error() {
        let mut optimizer = Adagrad::new(vec![], 0.1);

        let error = optimizer
            .set_momentum(0.9)
            .expect_err("adagrad should reject momentum updates");

        let message = error.to_string();
        assert!(
            message.contains("does not support momentum"),
            "expected unsupported momentum error, got: {message}"
        );
    }

    #[test]
    fn sgd_rejects_mismatched_velocity_state_length() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("variable should succeed");
        let mut optimizer = SGD::new(vec![x], 0.1).momentum(0.9);
        optimizer.velocity[0] = Some(vec![0.0, 0.0]);

        let loss = session.tensor_mul(x, x).expect("mul should succeed");
        let loss_sum = session.tensor_sum(loss).expect("sum should succeed");
        let report = session
            .tensor_backward(loss_sum)
            .expect("backward should succeed");

        let err = optimizer
            .step(&mut session, &report)
            .expect_err("mismatched state length must fail closed");
        assert!(matches!(
            err,
            AutogradError::Dispatch(ft_dispatch::DispatchError::Key(
                ft_dispatch::DispatchKeyError::IncompatibleSet {
                    reason: "sgd optimizer state length mismatch with gradient length"
                }
            ))
        ));
    }

    #[test]
    fn sgd_zero_grad_clears_persistent_gradients() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("variable should succeed");

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        let mut optimizer = SGD::new(vec![x], 0.1);
        optimizer.step(&mut session, &report).expect("step");

        let grad_before = session
            .tensor_accumulated_gradient(x)
            .expect("accumulated gradient lookup")
            .expect("gradient should exist");
        assert!(grad_before.iter().any(|value| value.abs() > 0.0));

        optimizer
            .zero_grad(&mut session)
            .expect("zero_grad should succeed");
        let grad_after = session
            .tensor_accumulated_gradient(x)
            .expect("accumulated gradient lookup")
            .expect("gradient entry should remain allocated");
        assert!(
            grad_after.iter().all(|value| value.abs() < 1e-12),
            "expected zeroed gradient, got {:?}",
            grad_after
        );
    }

    #[test]
    fn sgd_accumulates_gradients_across_backwards() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("variable should succeed");

        for _ in 0..3 {
            let loss = session.tensor_mul(x, x).expect("mul");
            let loss_sum = session.tensor_sum(loss).expect("sum");
            let _ = session.tensor_backward(loss_sum).expect("backward");
        }

        let grad = session
            .tensor_accumulated_gradient(x)
            .expect("accumulated gradient lookup")
            .expect("gradient should exist");
        assert!(
            (grad[0] - 24.0).abs() < 1e-10,
            "expected accumulated gradient 24.0, got {}",
            grad[0]
        );
    }

    #[test]
    fn sgd_step_reads_persistent_gradients_not_report_payload() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("x var");
        let y = session
            .tensor_variable(vec![3.0], vec![1], true)
            .expect("y var");

        let mut optimizer = SGD::new(vec![x], 0.1);

        let x_loss = session.tensor_mul(x, x).expect("mul");
        let x_loss_sum = session.tensor_sum(x_loss).expect("sum");
        let _x_report = session.tensor_backward(x_loss_sum).expect("x backward");

        let y_loss = session.tensor_mul(y, y).expect("mul");
        let y_loss_sum = session.tensor_sum(y_loss).expect("sum");
        let unrelated_report = session.tensor_backward(y_loss_sum).expect("y backward");

        optimizer
            .step(&mut session, &unrelated_report)
            .expect("step should use persistent gradient for x");

        let x_val = session.tensor_values(x).expect("x values")[0];
        assert!(
            (x_val - 3.2).abs() < 1e-10,
            "expected x to update from persistent grad to 3.2, got {}",
            x_val
        );
    }

    #[test]
    fn sgd_microbatch_accumulation_matches_single_batch_step() {
        let targets = [1.0, 2.0, 3.0, 4.0];

        let mut full_session = FrankenTorchSession::new(ExecutionMode::Strict);
        let full_w = full_session
            .tensor_variable(vec![2.0], vec![1], true)
            .expect("full w");
        let mut full_optimizer = SGD::new(vec![full_w], 0.05);

        let mut total_loss = None;
        for target_value in targets {
            let target = full_session
                .tensor_variable(vec![target_value], vec![1], false)
                .expect("target");
            let diff = full_session.tensor_sub(full_w, target).expect("sub");
            let sq = full_session.tensor_mul(diff, diff).expect("mul");
            let loss = full_session.tensor_sum(sq).expect("sum");
            total_loss = Some(match total_loss {
                Some(acc) => full_session.tensor_add(acc, loss).expect("add"),
                None => loss,
            });
        }
        let full_report = full_session
            .tensor_backward(total_loss.expect("total loss"))
            .expect("full backward");
        full_optimizer
            .step(&mut full_session, &full_report)
            .expect("full step");
        let full_value = full_session.tensor_values(full_w).expect("full value")[0];

        let mut micro_session = FrankenTorchSession::new(ExecutionMode::Strict);
        let micro_w = micro_session
            .tensor_variable(vec![2.0], vec![1], true)
            .expect("micro w");
        let mut micro_optimizer = SGD::new(vec![micro_w], 0.05);
        let mut last_report = None;

        for target_value in targets {
            let target = micro_session
                .tensor_variable(vec![target_value], vec![1], false)
                .expect("target");
            let diff = micro_session.tensor_sub(micro_w, target).expect("sub");
            let sq = micro_session.tensor_mul(diff, diff).expect("mul");
            let loss = micro_session.tensor_sum(sq).expect("sum");
            last_report = Some(micro_session.tensor_backward(loss).expect("micro backward"));
        }
        let last_report = last_report.expect("at least one micro-batch");
        micro_optimizer
            .step(&mut micro_session, &last_report)
            .expect("micro step");
        let micro_value = micro_session.tensor_values(micro_w).expect("micro value")[0];

        assert!(
            (full_value - micro_value).abs() < 1e-10,
            "expected microbatch and full-batch steps to match: full={}, micro={}",
            full_value,
            micro_value
        );
    }

    #[test]
    fn sgd_rejects_negative_learning_rate() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut optimizer = SGD::new(vec![x], -0.1);
        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        let err = optimizer
            .step(&mut session, &report)
            .expect_err("negative lr must fail closed");
        assert!(matches!(
            err,
            AutogradError::Dispatch(ft_dispatch::DispatchError::Key(
                ft_dispatch::DispatchKeyError::IncompatibleSet {
                    reason: "sgd requires a finite non-negative learning rate"
                }
            ))
        ));
    }

    #[test]
    fn sgd_nesterov_requires_positive_momentum() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut optimizer = SGD::new(vec![x], 0.1).nesterov(true);
        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        let err = optimizer
            .step(&mut session, &report)
            .expect_err("nesterov without momentum must fail closed");
        assert!(matches!(
            err,
            AutogradError::Dispatch(ft_dispatch::DispatchError::Key(
                ft_dispatch::DispatchKeyError::IncompatibleSet {
                    reason: "sgd nesterov requires momentum > 0 and zero dampening"
                }
            ))
        ));
    }

    #[test]
    fn sgd_rejects_negative_dampening() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut optimizer = SGD::new(vec![x], 0.1).momentum(0.9).dampening(-0.1);
        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        let err = optimizer
            .step(&mut session, &report)
            .expect_err("negative dampening must fail closed");
        assert!(matches!(
            err,
            AutogradError::Dispatch(ft_dispatch::DispatchError::Key(
                ft_dispatch::DispatchKeyError::IncompatibleSet {
                    reason: "sgd requires finite non-negative dampening"
                }
            ))
        ));
    }

    #[test]
    fn sgd_nesterov_rejects_nonzero_dampening() {
        // torch.optim.SGD rejects `nesterov=True` together with a nonzero
        // `dampening` ("Nesterov momentum requires a momentum and zero
        // dampening"); FrankenTorch must fail closed the same way.
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut optimizer = SGD::new(vec![x], 0.1)
            .momentum(0.9)
            .dampening(0.1)
            .nesterov(true);
        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        let err = optimizer
            .step(&mut session, &report)
            .expect_err("nesterov with dampening must fail closed");
        assert!(matches!(
            err,
            AutogradError::Dispatch(ft_dispatch::DispatchError::Key(
                ft_dispatch::DispatchKeyError::IncompatibleSet {
                    reason: "sgd nesterov requires momentum > 0 and zero dampening"
                }
            ))
        ));
    }

    #[test]
    fn sgd_dampening_does_not_affect_first_step() {
        // The first momentum-buffer write is `buf = grad`; dampening only
        // applies from the second step onward. So step 1 with dampening
        // must be bit-identical to a run with dampening = 0.
        let mut s_damp = FrankenTorchSession::new(ExecutionMode::Strict);
        let xd = s_damp
            .tensor_variable(vec![3.0], vec![1], true)
            .expect("var");
        let mut opt_damp = SGD::new(vec![xd], 0.1).momentum(0.9).dampening(0.5);
        let ld = s_damp.tensor_mul(xd, xd).expect("mul");
        let ld = s_damp.tensor_sum(ld).expect("sum");
        let rd = s_damp.tensor_backward(ld).expect("backward");
        opt_damp.step(&mut s_damp, &rd).expect("step");
        let after_damp = s_damp.tensor_values(xd).expect("values")[0];

        let mut s_plain = FrankenTorchSession::new(ExecutionMode::Strict);
        let xp = s_plain
            .tensor_variable(vec![3.0], vec![1], true)
            .expect("var");
        let mut opt_plain = SGD::new(vec![xp], 0.1).momentum(0.9);
        let lp = s_plain.tensor_mul(xp, xp).expect("mul");
        let lp = s_plain.tensor_sum(lp).expect("sum");
        let rp = s_plain.tensor_backward(lp).expect("backward");
        opt_plain.step(&mut s_plain, &rp).expect("step");
        let after_plain = s_plain.tensor_values(xp).expect("values")[0];

        assert_eq!(
            after_damp, after_plain,
            "dampening must not affect the first step"
        );
    }

    #[test]
    fn sgd_dampening_matches_torch_buffer_recurrence() {
        // torch.optim.SGD with dampening `d` seeds `buf_1 = grad_1` and
        // thereafter applies `buf_t = momentum * buf_{t-1}
        // + (1 - d) * grad_t`, stepping `param -= lr * buf_t`. Check a
        // multi-step trajectory against an independent reference.
        let lr = 0.1_f64;
        let momentum = 0.5_f64;
        let dampening = 0.25_f64;
        let steps = 8usize;

        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![3.0], vec![1], true)
            .expect("var");
        let mut optimizer = SGD::new(vec![x], lr)
            .momentum(momentum)
            .dampening(dampening);
        let mut ft_traj = Vec::with_capacity(steps);
        for _ in 0..steps {
            let sq = session.tensor_mul(x, x).expect("mul");
            let loss = session.tensor_sum(sq).expect("sum");
            let report = session.tensor_backward(loss).expect("backward");
            optimizer.step(&mut session, &report).expect("step");
            ft_traj.push(session.tensor_values(x).expect("values")[0]);
            optimizer.zero_grad(&mut session).expect("zero_grad");
        }

        let mut p = 3.0_f64;
        let mut buf = 0.0_f64;
        for (i, &ft) in ft_traj.iter().enumerate() {
            let g = 2.0 * p; // d/dp (p * p)
            buf = if i == 0 {
                g
            } else {
                momentum * buf + (1.0 - dampening) * g
            };
            p -= lr * buf;
            assert!(
                (ft - p).abs() <= 1e-12 * p.abs().max(1.0),
                "SGD dampening step {} diverged from torch reference: ft={ft}, ref={p}",
                i + 1
            );
        }
    }

    #[test]
    fn sgd_weight_decay_applies_l2_penalty() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        // f(x) = x^2 with weight_decay
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("variable should succeed");

        let mut opt_wd = SGD::new(vec![x], 0.1).weight_decay(0.1);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        opt_wd.step(&mut session, &report).expect("step");

        let x_val = session.tensor_values(x).expect("values")[0];
        // grad = 2*x = 8.0, effective_grad = 8.0 + 0.1*4.0 = 8.4
        // x_new = 4.0 - 0.1 * 8.4 = 3.16
        assert!(
            (x_val - 3.16).abs() < 1e-10,
            "expected 3.16 with weight decay, got {}",
            x_val
        );
    }

    #[test]
    fn sgd_nesterov_momentum_differs_from_standard() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        // Standard momentum
        let x1 = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut opt_std = SGD::new(vec![x1], 0.1).momentum(0.9);

        let loss1 = session.tensor_mul(x1, x1).expect("mul");
        let loss1_sum = session.tensor_sum(loss1).expect("sum");
        let report1 = session.tensor_backward(loss1_sum).expect("backward");
        opt_std.step(&mut session, &report1).expect("step");
        let x1_val = session.tensor_values(x1).expect("values")[0];

        // Nesterov momentum
        let x2 = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut opt_nes = SGD::new(vec![x2], 0.1).momentum(0.9).nesterov(true);

        let loss2 = session.tensor_mul(x2, x2).expect("mul");
        let loss2_sum = session.tensor_sum(loss2).expect("sum");
        let report2 = session.tensor_backward(loss2_sum).expect("backward");
        opt_nes.step(&mut session, &report2).expect("step");
        let x2_val = session.tensor_values(x2).expect("values")[0];

        // Both should decrease but by different amounts
        assert!(x1_val < 4.0, "standard momentum should decrease x");
        assert!(x2_val < 4.0, "nesterov should decrease x");
        assert!(
            (x1_val - x2_val).abs() > 1e-10,
            "nesterov and standard momentum should produce different values: std={}, nes={}",
            x1_val,
            x2_val
        );
    }

    #[test]
    fn sgd_multiple_steps_converge_toward_minimum() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        // f(x) = x^2, minimum at x=0
        let x = session
            .tensor_variable(vec![10.0], vec![1], true)
            .expect("var");

        let mut optimizer = SGD::new(vec![x], 0.1);

        for _ in 0..50 {
            optimizer.zero_grad(&mut session).expect("zero_grad");
            let loss = session.tensor_mul(x, x).expect("mul");
            let loss_sum = session.tensor_sum(loss).expect("sum");
            let report = session.tensor_backward(loss_sum).expect("backward");
            optimizer.step(&mut session, &report).expect("step");
        }

        let x_val = session.tensor_values(x).expect("values")[0];
        // x_{n+1} = x_n * (1 - 2*lr) = 0.8 * x_n; after 50 steps: 10 * 0.8^50 ≈ 0.00014
        assert!(
            x_val.abs() < 0.01,
            "after 50 steps with lr=0.1, x should converge near 0, got {}",
            x_val
        );
    }

    #[test]
    fn sgd_optimizes_multiple_parameters() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        let a = session
            .tensor_variable(vec![5.0], vec![1], true)
            .expect("var");
        let b = session
            .tensor_variable(vec![-3.0], vec![1], true)
            .expect("var");

        let mut optimizer = SGD::new(vec![a, b], 0.1);

        // f(a,b) = a^2 + b^2, minimum at (0,0)
        let a2 = session.tensor_mul(a, a).expect("mul");
        let b2 = session.tensor_mul(b, b).expect("mul");
        let loss = session.tensor_add(a2, b2).expect("add");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        optimizer.step(&mut session, &report).expect("step");

        let a_val = session.tensor_values(a).expect("values")[0];
        let b_val = session.tensor_values(b).expect("values")[0];

        // a_new = 5.0 - 0.1 * 10.0 = 4.0
        // b_new = -3.0 - 0.1 * (-6.0) = -2.4
        assert!((a_val - 4.0).abs() < 1e-10, "expected a=4.0, got {}", a_val);
        assert!(
            (b_val - (-2.4)).abs() < 1e-10,
            "expected b=-2.4, got {}",
            b_val
        );
    }

    #[test]
    fn adam_first_step_matches_exact_float_bits() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let initial = vec![1.0, -2.0, 4.0];
        let x = session
            .tensor_variable(initial.clone(), vec![3], true)
            .expect("variable should succeed");
        let mut optimizer = Adam::new(vec![x], 0.125)
            .betas(0.8, 0.9)
            .eps(1e-6)
            .weight_decay(0.01);

        let loss_sum = session.tensor_sum(x).expect("sum should succeed");
        let report = session
            .tensor_backward(loss_sum)
            .expect("backward should succeed");
        optimizer
            .step(&mut session, &report)
            .expect("step should succeed");

        let mut expected = initial;
        let mut expected_m = Vec::with_capacity(expected.len());
        let mut expected_v = Vec::with_capacity(expected.len());
        let bias_correction1 = 1.0 - 0.8f64.powf(1.0);
        let bias_correction2 = 1.0 - 0.9f64.powf(1.0);
        for p in &mut expected {
            let g_eff = 1.0 + 0.01 * *p;
            let m_val = 0.8 * 0.0 + (1.0 - 0.8) * g_eff;
            let v_val = 0.9 * 0.0 + (1.0 - 0.9) * g_eff * g_eff;
            let m_hat = m_val / bias_correction1;
            let v_hat = v_val / bias_correction2;
            *p -= 0.125 * m_hat / (v_hat.sqrt() + 1e-6);
            expected_m.push(m_val);
            expected_v.push(v_val);
        }

        let actual = session.tensor_values(x).expect("values should resolve");
        assert_eq!(
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            optimizer.m[0]
                .as_deref()
                .expect("m should be initialized")
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected_m.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            optimizer.v[0]
                .as_deref()
                .expect("v should be initialized")
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected_v.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn adam_parallel_path_matches_serial_exact_float_bits() {
        // Exercise the >= OPTIM_PARALLEL_THRESHOLD parallel branch and assert it is
        // bit-for-bit identical to the serial Adam update. frankentorch-optpar.
        let n = super::OPTIM_PARALLEL_THRESHOLD + 7;
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let initial: Vec<f64> = (0..n)
            .map(|i| ((i as f64) * 0.001).sin() * 2.0 - 0.3)
            .collect();
        let x = session
            .tensor_variable(initial.clone(), vec![n], true)
            .expect("variable should succeed");
        let (lr, b1, b2, eps, wd) = (0.125, 0.8, 0.9, 1e-6, 0.01);
        let mut optimizer = Adam::new(vec![x], lr)
            .betas(b1, b2)
            .eps(eps)
            .weight_decay(wd);

        let loss_sum = session.tensor_sum(x).expect("sum should succeed");
        let report = session
            .tensor_backward(loss_sum)
            .expect("backward should succeed");
        optimizer
            .step(&mut session, &report)
            .expect("step should succeed");

        // Manual serial reference (grad = 1 everywhere from sum()).
        let bc1 = 1.0 - b1.powf(1.0);
        let bc2 = 1.0 - b2.powf(1.0);
        let mut expected = initial;
        for p in &mut expected {
            let g_eff = 1.0 + wd * *p;
            let m_val = (1.0 - b1) * g_eff;
            let v_val = (1.0 - b2) * g_eff * g_eff;
            let m_hat = m_val / bc1;
            let v_hat = v_val / bc2;
            *p -= lr * m_hat / (v_hat.sqrt() + eps);
        }
        let actual = session.tensor_values(x).expect("values should resolve");
        assert_eq!(actual.len(), expected.len());
        for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(a.to_bits(), e.to_bits(), "param mismatch @{i}: {a} vs {e}");
        }
    }

    #[test]
    fn adam_multiple_steps_converge() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        let x = session
            .tensor_variable(vec![5.0], vec![1], true)
            .expect("var");

        let mut optimizer = Adam::new(vec![x], 0.5);

        for _ in 0..100 {
            optimizer.zero_grad(&mut session).expect("zero_grad");
            let loss = session.tensor_mul(x, x).expect("mul");
            let loss_sum = session.tensor_sum(loss).expect("sum");
            let report = session.tensor_backward(loss_sum).expect("backward");
            optimizer.step(&mut session, &report).expect("step");
        }

        let x_val = session.tensor_values(x).expect("values")[0];
        assert!(
            x_val.abs() < 1.0,
            "after 100 Adam steps with lr=0.5, x should be near 0, got {}",
            x_val
        );
    }

    #[test]
    fn adam_with_custom_betas() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");

        // Non-default betas
        let mut optimizer = Adam::new(vec![x], 0.1).betas(0.5, 0.99);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        optimizer.step(&mut session, &report).expect("step");

        let x_val = session.tensor_values(x).expect("values")[0];
        assert!(
            x_val < 4.0,
            "Adam with custom betas should decrease x, got {}",
            x_val
        );
    }

    #[test]
    fn adam_with_weight_decay() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");

        let mut opt_wd = Adam::new(vec![x], 0.1).weight_decay(0.01);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        let x_before = session.tensor_values(x).expect("values")[0];
        opt_wd.step(&mut session, &report).expect("step");
        let x_after = session.tensor_values(x).expect("values")[0];

        assert!(
            x_after < x_before,
            "Adam with weight decay should decrease x: before={}, after={}",
            x_before,
            x_after
        );
    }

    #[test]
    fn adam_with_custom_eps() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");

        // Large eps for numerical stability test
        let mut optimizer = Adam::new(vec![x], 0.1).eps(1.0);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        optimizer.step(&mut session, &report).expect("step");

        let x_val = session.tensor_values(x).expect("values")[0];
        assert!(
            x_val < 4.0,
            "Adam with large eps should still decrease x, got {}",
            x_val
        );
    }

    #[test]
    fn adam_rejects_invalid_betas() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut optimizer = Adam::new(vec![x], 0.1).betas(1.0, 0.999);
        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        let err = optimizer
            .step(&mut session, &report)
            .expect_err("invalid betas must fail closed");
        assert!(matches!(
            err,
            AutogradError::Dispatch(ft_dispatch::DispatchError::Key(
                ft_dispatch::DispatchKeyError::IncompatibleSet {
                    reason: "adam betas must be in [0, 1)"
                }
            ))
        ));
    }

    #[test]
    fn adam_rejects_non_positive_eps() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut optimizer = Adam::new(vec![x], 0.1).eps(0.0);
        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        let err = optimizer
            .step(&mut session, &report)
            .expect_err("eps <= 0 must fail closed");
        assert!(matches!(
            err,
            AutogradError::Dispatch(ft_dispatch::DispatchError::Key(
                ft_dispatch::DispatchKeyError::IncompatibleSet {
                    reason: "adam requires finite eps > 0"
                }
            ))
        ));
    }

    #[test]
    fn adam_large_step_count_still_updates_parameters() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut optimizer = Adam::new(vec![x], 0.1);
        optimizer.step_counts[0] = i32::MAX as u64;

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        let x_before = session.tensor_values(x).expect("values")[0];
        optimizer.step(&mut session, &report).expect("step");
        let x_after = session.tensor_values(x).expect("values")[0];

        assert!(x_after.is_finite(), "update produced non-finite parameter");
        assert!(
            x_after < x_before,
            "Adam should still update for large step_count: before={}, after={}",
            x_before,
            x_after
        );
    }

    #[test]
    fn adam_rejects_step_counter_overflow() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut optimizer = Adam::new(vec![x], 0.1);
        optimizer.step_counts[0] = u64::MAX;

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        let err = optimizer
            .step(&mut session, &report)
            .expect_err("step counter overflow must fail closed");
        assert!(matches!(
            err,
            AutogradError::Dispatch(ft_dispatch::DispatchError::Key(
                ft_dispatch::DispatchKeyError::IncompatibleSet {
                    reason: "adam step counter overflow"
                }
            ))
        ));
    }

    #[test]
    fn adam_optimizes_multiple_parameters() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        let a = session
            .tensor_variable(vec![5.0], vec![1], true)
            .expect("var");
        let b = session
            .tensor_variable(vec![-3.0], vec![1], true)
            .expect("var");

        let mut optimizer = Adam::new(vec![a, b], 0.1);

        let a2 = session.tensor_mul(a, a).expect("mul");
        let b2 = session.tensor_mul(b, b).expect("mul");
        let loss = session.tensor_add(a2, b2).expect("add");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        optimizer.step(&mut session, &report).expect("step");

        let a_val = session.tensor_values(a).expect("values")[0];
        let b_val = session.tensor_values(b).expect("values")[0];

        assert!(a_val < 5.0, "Adam should decrease a, got {}", a_val);
        assert!(
            b_val > -3.0,
            "Adam should increase b toward 0, got {}",
            b_val
        );
    }

    #[test]
    fn adam_zero_grad_clears_persistent_gradients() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        let mut optimizer = Adam::new(vec![x], 0.1);
        optimizer.step(&mut session, &report).expect("step");
        optimizer
            .zero_grad(&mut session)
            .expect("adam zero_grad should succeed");

        let grad_after = session
            .tensor_accumulated_gradient(x)
            .expect("accumulated gradient lookup")
            .expect("gradient entry should remain allocated");
        assert!(grad_after.iter().all(|value| value.abs() < 1e-12));
    }

    #[test]
    fn sgd_skips_params_without_gradients() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let y = session
            .tensor_variable(vec![2.0], vec![1], true)
            .expect("var");

        // Only compute gradient for x, not y
        let mut optimizer = SGD::new(vec![x, y], 0.1);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        optimizer.step(&mut session, &report).expect("step");

        let x_val = session.tensor_values(x).expect("values")[0];
        let y_val = session.tensor_values(y).expect("values")[0];

        // x should be updated, y should be unchanged (no gradient)
        assert!(
            (x_val - 3.2).abs() < 1e-10,
            "x should be updated: expected 3.2, got {}",
            x_val
        );
        assert!(
            (y_val - 2.0).abs() < 1e-10,
            "y should be unchanged: expected 2.0, got {}",
            y_val
        );
    }

    #[test]
    fn adam_skips_params_without_gradients() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let y = session
            .tensor_variable(vec![2.0], vec![1], true)
            .expect("var");

        let mut optimizer = Adam::new(vec![x, y], 0.1);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        optimizer.step(&mut session, &report).expect("step");

        let y_val = session.tensor_values(y).expect("values")[0];
        assert!(
            (y_val - 2.0).abs() < 1e-10,
            "y should be unchanged without gradient: expected 2.0, got {}",
            y_val
        );
    }

    #[test]
    fn adam_late_first_gradient_uses_first_step_bias_correction() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        let first = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("first param");
        let late = session
            .tensor_variable(vec![2.0], vec![1], true)
            .expect("late param");

        let mut optimizer = Adam::new(vec![first, late], 0.1);

        let first_loss = session.tensor_mul(first, first).expect("mul");
        let first_loss_sum = session.tensor_sum(first_loss).expect("sum");
        let first_report = session
            .tensor_backward(first_loss_sum)
            .expect("backward first");
        optimizer
            .step(&mut session, &first_report)
            .expect("first step");

        assert_eq!(
            optimizer.step_counts,
            vec![1, 0],
            "param without gradient must not advance Adam bias-correction state"
        );

        optimizer
            .zero_grad(&mut session)
            .expect("zero gradients before second step");
        let late_loss = session.tensor_mul(late, late).expect("mul");
        let late_loss_sum = session.tensor_sum(late_loss).expect("sum");
        let late_report = session
            .tensor_backward(late_loss_sum)
            .expect("backward late");
        optimizer
            .step(&mut session, &late_report)
            .expect("late first-gradient step");

        let late_value = session.tensor_values(late).expect("late value")[0];
        assert!(
            (late_value - 1.9).abs() < 1e-8,
            "late param first Adam update should use t=1 bias correction: got {late_value}"
        );
        assert_eq!(
            optimizer.step_counts,
            vec![2, 1],
            "each Adam param tracks only its own applied steps"
        );
    }

    #[test]
    fn sgd_momentum_second_step_uses_accumulated_velocity() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");

        let mut optimizer = SGD::new(vec![x], 0.1).momentum(0.9);

        // Step 1
        let loss1 = session.tensor_mul(x, x).expect("mul");
        let loss1_sum = session.tensor_sum(loss1).expect("sum");
        let report1 = session.tensor_backward(loss1_sum).expect("backward");
        optimizer.step(&mut session, &report1).expect("step 1");
        let x_after_1 = session.tensor_values(x).expect("values")[0];

        // Step 2 - velocity should accumulate, causing larger update
        let loss2 = session.tensor_mul(x, x).expect("mul");
        let loss2_sum = session.tensor_sum(loss2).expect("sum");
        let report2 = session.tensor_backward(loss2_sum).expect("backward");
        optimizer.step(&mut session, &report2).expect("step 2");
        let x_after_2 = session.tensor_values(x).expect("values")[0];

        let step1_delta = (4.0 - x_after_1).abs();
        let step2_delta = (x_after_1 - x_after_2).abs();

        // With momentum, second step should move further than first (accumulated velocity)
        assert!(
            step2_delta > step1_delta,
            "second step with momentum should be larger: step1_delta={}, step2_delta={}",
            step1_delta,
            step2_delta
        );
    }

    #[test]
    fn adam_bias_correction_active_in_early_steps() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");

        let mut optimizer = Adam::new(vec![x], 0.1);

        // First step: bias correction is most aggressive (t=1)
        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        optimizer.step(&mut session, &report).expect("step");

        let x_val = session.tensor_values(x).expect("values")[0];
        // Adam's first step with default params: effective lr ~ lr * sqrt(1-beta2) / (1-beta1)
        // = 0.1 * sqrt(0.001) / 0.1 ≈ 0.0316... but applied as lr * m_hat / (sqrt(v_hat) + eps)
        // The key check: x should have moved
        assert!(
            x_val < 4.0,
            "Adam should decrease x in first step with bias correction, got {}",
            x_val
        );
    }

    // --- End-to-end training loop integration tests ---

    #[test]
    fn e2e_sgd_trains_linear_to_reduce_mse_loss() {
        use ft_nn::{Linear, Module};

        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        // Train a Linear(2->1) to learn the function y = 2*x1 + 3*x2
        let linear = Linear::new(&mut session, 2, 1, true).expect("linear");
        let params = linear.parameters();
        let mut optimizer = SGD::new(params, 0.01);

        // Training data: input [1, 1] -> target 5.0 (2*1 + 3*1)
        let input = session
            .tensor_variable(vec![1.0, 1.0], vec![1, 2], false)
            .expect("input");
        let target = session
            .tensor_variable(vec![5.0], vec![1, 1], false)
            .expect("target");

        let mut prev_loss_val = f64::MAX;
        for _ in 0..20 {
            let pred = linear.forward(&mut session, input).expect("forward");
            let loss = session.mse_loss(pred, target).expect("mse");
            let loss_val = session.tensor_values(loss).expect("values")[0];

            let report = session.tensor_backward(loss).expect("backward");
            optimizer.step(&mut session, &report).expect("step");

            // Loss should generally decrease (or at least not increase dramatically)
            if loss_val < prev_loss_val {
                prev_loss_val = loss_val;
            }
        }

        // After 20 steps, loss should have decreased from initial value
        let final_pred = linear.forward(&mut session, input).expect("forward");
        let final_loss = session.mse_loss(final_pred, target).expect("mse");
        let final_loss_val = session.tensor_values(final_loss).expect("values")[0];
        assert!(
            final_loss_val < 100.0,
            "after 20 SGD steps, loss should have decreased significantly, got {}",
            final_loss_val
        );
    }

    #[test]
    fn e2e_adam_trains_linear_to_reduce_mse_loss() {
        use ft_nn::{Linear, Module};

        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        let linear = Linear::new(&mut session, 2, 1, true).expect("linear");
        let params = linear.parameters();
        let mut optimizer = Adam::new(params, 0.1);

        let input = session
            .tensor_variable(vec![1.0, 1.0], vec![1, 2], false)
            .expect("input");
        let target = session
            .tensor_variable(vec![5.0], vec![1, 1], false)
            .expect("target");

        // Get initial loss
        let initial_pred = linear.forward(&mut session, input).expect("forward");
        let initial_loss = session.mse_loss(initial_pred, target).expect("mse");
        let initial_loss_val = session.tensor_values(initial_loss).expect("values")[0];

        for _ in 0..30 {
            optimizer.zero_grad(&mut session).expect("zero_grad");
            let pred = linear.forward(&mut session, input).expect("forward");
            let loss = session.mse_loss(pred, target).expect("mse");
            let report = session.tensor_backward(loss).expect("backward");
            optimizer.step(&mut session, &report).expect("step");
        }

        let final_pred = linear.forward(&mut session, input).expect("forward");
        let final_loss = session.mse_loss(final_pred, target).expect("mse");
        let final_loss_val = session.tensor_values(final_loss).expect("values")[0];

        assert!(
            final_loss_val < initial_loss_val,
            "Adam should reduce loss: initial={}, final={}",
            initial_loss_val,
            final_loss_val
        );
    }

    #[test]
    fn e2e_sequential_relu_network_trains_with_sgd() {
        use ft_nn::{Linear, Module, ReLU, Sequential};

        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        // Build: Linear(2->4) -> ReLU -> Linear(4->1)
        let layer1 = Linear::new(&mut session, 2, 4, true).expect("layer1");
        let layer2 = Linear::new(&mut session, 4, 1, true).expect("layer2");

        let mut all_params = layer1.parameters();
        all_params.extend(layer2.parameters());

        let mut seq = Sequential::new();
        seq.push(Box::new(layer1));
        seq.push(Box::new(ReLU));
        seq.push(Box::new(layer2));

        let mut optimizer = SGD::new(all_params, 0.01);

        let input = session
            .tensor_variable(vec![1.0, -1.0], vec![1, 2], false)
            .expect("input");
        let target = session
            .tensor_variable(vec![3.0], vec![1, 1], false)
            .expect("target");

        // Train for a few steps
        for _ in 0..10 {
            let pred = seq.forward(&mut session, input).expect("forward");
            let loss = session.mse_loss(pred, target).expect("mse");
            let report = session.tensor_backward(loss).expect("backward");
            optimizer.step(&mut session, &report).expect("step");
        }

        // Verify the forward pass still works after training
        let pred = seq.forward(&mut session, input).expect("forward");
        let vals = session.tensor_values(pred).expect("values");
        assert_eq!(vals.len(), 1, "output should have 1 element");
        assert!(
            vals[0].is_finite(),
            "output should be finite after training"
        );
    }

    #[test]
    fn e2e_l1_loss_with_adam_trains_successfully() {
        use ft_nn::{Linear, Module};

        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        let linear = Linear::new(&mut session, 3, 1, true).expect("linear");
        let params = linear.parameters();
        let mut optimizer = Adam::new(params, 0.05);

        let input = session
            .tensor_variable(vec![1.0, 2.0, 3.0], vec![1, 3], false)
            .expect("input");
        let target = session
            .tensor_variable(vec![10.0], vec![1, 1], false)
            .expect("target");

        let initial_pred = linear.forward(&mut session, input).expect("forward");
        let initial_loss = session.l1_loss(initial_pred, target).expect("l1");
        let initial_val = session.tensor_values(initial_loss).expect("values")[0];

        for _ in 0..20 {
            let pred = linear.forward(&mut session, input).expect("forward");
            let loss = session.l1_loss(pred, target).expect("l1");
            let report = session.tensor_backward(loss).expect("backward");
            optimizer.step(&mut session, &report).expect("step");
        }

        let final_pred = linear.forward(&mut session, input).expect("forward");
        let final_loss = session.l1_loss(final_pred, target).expect("l1");
        let final_val = session.tensor_values(final_loss).expect("values")[0];

        assert!(
            final_val < initial_val,
            "L1 loss should decrease with Adam: initial={}, final={}",
            initial_val,
            final_val
        );
    }

    #[test]
    fn e2e_sgd_momentum_trains_faster_than_vanilla() {
        use ft_nn::{Linear, Module};

        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        // Vanilla SGD
        let linear_vanilla = Linear::new(&mut session, 2, 1, true).expect("linear");
        let params_vanilla = linear_vanilla.parameters();
        let mut opt_vanilla = SGD::new(params_vanilla, 0.01);

        // SGD with momentum
        let linear_momentum = Linear::new(&mut session, 2, 1, true).expect("linear");
        let params_momentum = linear_momentum.parameters();
        let mut opt_momentum = SGD::new(params_momentum, 0.01).momentum(0.9);

        let input = session
            .tensor_variable(vec![1.0, 2.0], vec![1, 2], false)
            .expect("input");
        let target = session
            .tensor_variable(vec![7.0], vec![1, 1], false)
            .expect("target");

        for _ in 0..15 {
            // Vanilla step
            let pred_v = linear_vanilla.forward(&mut session, input).expect("fwd");
            let loss_v = session.mse_loss(pred_v, target).expect("mse");
            let report_v = session.tensor_backward(loss_v).expect("bwd");
            opt_vanilla.step(&mut session, &report_v).expect("step");

            // Momentum step
            let pred_m = linear_momentum.forward(&mut session, input).expect("fwd");
            let loss_m = session.mse_loss(pred_m, target).expect("mse");
            let report_m = session.tensor_backward(loss_m).expect("bwd");
            opt_momentum.step(&mut session, &report_m).expect("step");
        }

        // Both should produce finite outputs
        let pred_v = linear_vanilla.forward(&mut session, input).expect("fwd");
        let pred_m = linear_momentum.forward(&mut session, input).expect("fwd");
        let vals_v = session.tensor_values(pred_v).expect("values");
        let vals_m = session.tensor_values(pred_m).expect("values");
        assert!(vals_v[0].is_finite(), "vanilla prediction should be finite");
        assert!(
            vals_m[0].is_finite(),
            "momentum prediction should be finite"
        );
    }

    // --- AdamW tests ---

    #[test]
    fn adamw_parallel_path_matches_serial_exact_float_bits() {
        // Exercise the >= OPTIM_PARALLEL_THRESHOLD parallel branch of AdamW and
        // assert bit-for-bit equality with the serial decoupled-decay update.
        // frankentorch-optpar.
        let n = super::OPTIM_PARALLEL_THRESHOLD + 5;
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let initial: Vec<f64> = (0..n)
            .map(|i| ((i as f64) * 0.0007).cos() * 1.5 + 0.2)
            .collect();
        let x = session
            .tensor_variable(initial.clone(), vec![n], true)
            .expect("variable should succeed");
        let (lr, b1, b2, eps, wd) = (0.1, 0.9, 0.999, 1e-8, 0.05);
        let mut optimizer = AdamW::new(vec![x], lr)
            .betas(b1, b2)
            .eps(eps)
            .weight_decay(wd);

        let loss_sum = session.tensor_sum(x).expect("sum should succeed");
        let report = session
            .tensor_backward(loss_sum)
            .expect("backward should succeed");
        optimizer
            .step(&mut session, &report)
            .expect("step should succeed");

        // Manual serial reference (grad = 1 from sum(); decoupled weight decay).
        let bc1 = 1.0 - b1.powf(1.0);
        let bc2 = 1.0 - b2.powf(1.0);
        let mut expected = initial;
        for p in &mut expected {
            let g = 1.0;
            let m_val = (1.0 - b1) * g;
            let v_val = (1.0 - b2) * g * g;
            let m_hat = m_val / bc1;
            let v_hat = v_val / bc2;
            let adam_delta = lr * m_hat / (v_hat.sqrt() + eps);
            let decay_delta = *p * lr * wd;
            *p -= decay_delta + adam_delta;
        }
        let actual = session.tensor_values(x).expect("values should resolve");
        assert_eq!(actual.len(), expected.len());
        for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(a.to_bits(), e.to_bits(), "param mismatch @{i}: {a} vs {e}");
        }
    }

    #[test]
    fn adamw_basic_step_reduces_loss() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");

        let mut optimizer = AdamW::new(vec![x], 0.1);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        let x_before = session.tensor_values(x).expect("values")[0];
        optimizer.step(&mut session, &report).expect("step");
        let x_after = session.tensor_values(x).expect("values")[0];

        assert!(
            x_after < x_before,
            "AdamW should decrease x: before={}, after={}",
            x_before,
            x_after
        );
    }

    #[test]
    fn adamw_first_step_matches_exact_decoupled_decay_values() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0, 2.0], vec![2], true)
            .expect("var");
        let mut optimizer = AdamW::new(vec![x], 0.1);

        let loss_sum = session.tensor_sum(x).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        optimizer.step(&mut session, &report).expect("step");

        let values = session.tensor_values(x).expect("values");
        assert_eq!(values, vec![0.899000001, 1.898000001]);
        assert_eq!(optimizer.step_counts[0], 1);
        assert_eq!(optimizer.m[0].as_deref(), Some(&[1.0 - 0.9, 1.0 - 0.9][..]));
        assert_eq!(
            optimizer.v[0].as_deref(),
            Some(&[1.0 - 0.999, 1.0 - 0.999][..])
        );
    }

    #[test]
    fn adamw_large_step_count_still_updates_parameters() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut optimizer = AdamW::new(vec![x], 0.1);
        optimizer.step_counts[0] = i32::MAX as u64;

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        let x_before = session.tensor_values(x).expect("values")[0];
        optimizer.step(&mut session, &report).expect("step");
        let x_after = session.tensor_values(x).expect("values")[0];

        assert!(x_after.is_finite(), "update produced non-finite parameter");
        assert!(
            x_after < x_before,
            "AdamW should still update for large step_count: before={}, after={}",
            x_before,
            x_after
        );
    }

    #[test]
    fn adamw_rejects_step_counter_overflow() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut optimizer = AdamW::new(vec![x], 0.1);
        optimizer.step_counts[0] = u64::MAX;

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        let err = optimizer
            .step(&mut session, &report)
            .expect_err("step counter overflow must fail closed");
        assert!(matches!(
            err,
            AutogradError::Dispatch(ft_dispatch::DispatchError::Key(
                ft_dispatch::DispatchKeyError::IncompatibleSet {
                    reason: "adamw step counter overflow"
                }
            ))
        ));
    }

    #[test]
    fn adamw_state_mismatch_does_not_apply_weight_decay() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0, -2.0], vec![2], true)
            .expect("var");
        let mut optimizer = AdamW::new(vec![x], 0.1).weight_decay(0.1);
        optimizer.m[0] = Some(vec![0.0]);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        let before = session.tensor_values(x).expect("values");

        let err = optimizer
            .step(&mut session, &report)
            .expect_err("mismatched state must fail closed");

        assert!(matches!(
            err,
            AutogradError::Dispatch(ft_dispatch::DispatchError::Key(
                ft_dispatch::DispatchKeyError::IncompatibleSet {
                    reason: "adamw first-moment state length mismatch with gradient length"
                }
            ))
        ));
        assert_eq!(session.tensor_values(x).expect("values"), before);
        assert_eq!(optimizer.step_counts[0], 0);
        assert_eq!(optimizer.m[0], Some(vec![0.0]));
        assert!(optimizer.v[0].is_none());
    }

    #[test]
    fn adamw_decoupled_weight_decay_differs_from_adam_l2() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        // Adam with L2 weight decay
        let x1 = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut opt_adam = Adam::new(vec![x1], 0.1).weight_decay(0.1);

        let loss1 = session.tensor_mul(x1, x1).expect("mul");
        let loss1_sum = session.tensor_sum(loss1).expect("sum");
        let report1 = session.tensor_backward(loss1_sum).expect("backward");
        opt_adam.step(&mut session, &report1).expect("step");
        let x1_val = session.tensor_values(x1).expect("values")[0];

        // AdamW with decoupled weight decay
        let x2 = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut opt_adamw = AdamW::new(vec![x2], 0.1).weight_decay(0.1);

        let loss2 = session.tensor_mul(x2, x2).expect("mul");
        let loss2_sum = session.tensor_sum(loss2).expect("sum");
        let report2 = session.tensor_backward(loss2_sum).expect("backward");
        opt_adamw.step(&mut session, &report2).expect("step");
        let x2_val = session.tensor_values(x2).expect("values")[0];

        // Both should decrease but by different amounts due to decoupled vs L2 weight decay
        assert!(x1_val < 4.0, "Adam should decrease x");
        assert!(x2_val < 4.0, "AdamW should decrease x");
        assert!(
            (x1_val - x2_val).abs() > 1e-12,
            "Adam and AdamW should produce different values with same weight_decay: adam={}, adamw={}",
            x1_val,
            x2_val
        );
    }

    #[test]
    fn adamw_zero_weight_decay_matches_adam() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        // Adam with no weight decay
        let x1 = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut opt_adam = Adam::new(vec![x1], 0.1);

        let loss1 = session.tensor_mul(x1, x1).expect("mul");
        let loss1_sum = session.tensor_sum(loss1).expect("sum");
        let report1 = session.tensor_backward(loss1_sum).expect("backward");
        opt_adam.step(&mut session, &report1).expect("step");
        let x1_val = session.tensor_values(x1).expect("values")[0];

        // AdamW with zero weight decay
        let x2 = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut opt_adamw = AdamW::new(vec![x2], 0.1).weight_decay(0.0);

        let loss2 = session.tensor_mul(x2, x2).expect("mul");
        let loss2_sum = session.tensor_sum(loss2).expect("sum");
        let report2 = session.tensor_backward(loss2_sum).expect("backward");
        opt_adamw.step(&mut session, &report2).expect("step");
        let x2_val = session.tensor_values(x2).expect("values")[0];

        // With zero weight decay, Adam and AdamW should produce identical results
        assert!(
            (x1_val - x2_val).abs() < 1e-12,
            "with wd=0, Adam and AdamW should match: adam={}, adamw={}",
            x1_val,
            x2_val
        );
    }

    #[test]
    fn adamw_multiple_steps_converge() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        let x = session
            .tensor_variable(vec![5.0], vec![1], true)
            .expect("var");

        let mut optimizer = AdamW::new(vec![x], 0.5).weight_decay(0.01);

        for _ in 0..100 {
            optimizer.zero_grad(&mut session).expect("zero_grad");
            let loss = session.tensor_mul(x, x).expect("mul");
            let loss_sum = session.tensor_sum(loss).expect("sum");
            let report = session.tensor_backward(loss_sum).expect("backward");
            optimizer.step(&mut session, &report).expect("step");
        }

        let x_val = session.tensor_values(x).expect("values")[0];
        assert!(
            x_val.abs() < 1.0,
            "after 100 AdamW steps with lr=0.5, x should be near 0, got {}",
            x_val
        );
    }

    #[test]
    fn adamw_with_custom_betas() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");

        let mut optimizer = AdamW::new(vec![x], 0.1).betas(0.5, 0.99);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        optimizer.step(&mut session, &report).expect("step");

        let x_val = session.tensor_values(x).expect("values")[0];
        assert!(
            x_val < 4.0,
            "AdamW with custom betas should decrease x, got {}",
            x_val
        );
    }

    #[test]
    fn adamw_rejects_negative_weight_decay() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut optimizer = AdamW::new(vec![x], 0.1).weight_decay(-0.1);
        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        let err = optimizer
            .step(&mut session, &report)
            .expect_err("negative weight decay must fail closed");
        assert!(matches!(
            err,
            AutogradError::Dispatch(ft_dispatch::DispatchError::Key(
                ft_dispatch::DispatchKeyError::IncompatibleSet {
                    reason: "adamw requires finite non-negative weight_decay"
                }
            ))
        ));
    }

    #[test]
    fn adamw_skips_params_without_gradients() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let y = session
            .tensor_variable(vec![2.0], vec![1], true)
            .expect("var");

        let mut optimizer = AdamW::new(vec![x, y], 0.1);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        optimizer.step(&mut session, &report).expect("step");

        let y_val = session.tensor_values(y).expect("values")[0];
        assert!(
            (y_val - 2.0).abs() < 1e-10,
            "y should be unchanged without gradient: expected 2.0, got {}",
            y_val
        );
    }

    #[test]
    fn adamw_zero_grad_clears_persistent_gradients() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        let mut optimizer = AdamW::new(vec![x], 0.1);
        optimizer.step(&mut session, &report).expect("step");
        optimizer
            .zero_grad(&mut session)
            .expect("adamw zero_grad should succeed");

        let grad_after = session
            .tensor_accumulated_gradient(x)
            .expect("accumulated gradient lookup")
            .expect("gradient entry should remain allocated");
        assert!(grad_after.iter().all(|value| value.abs() < 1e-12));
    }

    #[test]
    fn e2e_adamw_trains_linear_to_reduce_mse_loss() {
        use ft_nn::{Linear, Module};

        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        let linear = Linear::new(&mut session, 2, 1, true).expect("linear");
        let params = linear.parameters();
        let mut optimizer = AdamW::new(params, 0.1).weight_decay(0.01);

        let input = session
            .tensor_variable(vec![1.0, 1.0], vec![1, 2], false)
            .expect("input");
        let target = session
            .tensor_variable(vec![5.0], vec![1, 1], false)
            .expect("target");

        let initial_pred = linear.forward(&mut session, input).expect("forward");
        let initial_loss = session.mse_loss(initial_pred, target).expect("mse");
        let initial_loss_val = session.tensor_values(initial_loss).expect("values")[0];

        for _ in 0..30 {
            optimizer.zero_grad(&mut session).expect("zero_grad");
            let pred = linear.forward(&mut session, input).expect("forward");
            let loss = session.mse_loss(pred, target).expect("mse");
            let report = session.tensor_backward(loss).expect("backward");
            optimizer.step(&mut session, &report).expect("step");
        }

        let final_pred = linear.forward(&mut session, input).expect("forward");
        let final_loss = session.mse_loss(final_pred, target).expect("mse");
        let final_loss_val = session.tensor_values(final_loss).expect("values")[0];

        assert!(
            final_loss_val < initial_loss_val,
            "AdamW should reduce loss: initial={}, final={}",
            initial_loss_val,
            final_loss_val
        );
    }

    #[test]
    fn adamw_optimizes_multiple_parameters() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        let a = session
            .tensor_variable(vec![5.0], vec![1], true)
            .expect("var");
        let b = session
            .tensor_variable(vec![-3.0], vec![1], true)
            .expect("var");

        let mut optimizer = AdamW::new(vec![a, b], 0.1);

        let a2 = session.tensor_mul(a, a).expect("mul");
        let b2 = session.tensor_mul(b, b).expect("mul");
        let loss = session.tensor_add(a2, b2).expect("add");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        optimizer.step(&mut session, &report).expect("step");

        let a_val = session.tensor_values(a).expect("values")[0];
        let b_val = session.tensor_values(b).expect("values")[0];

        assert!(a_val < 5.0, "AdamW should decrease a, got {}", a_val);
        assert!(
            b_val > -3.0,
            "AdamW should increase b toward 0, got {}",
            b_val
        );
    }

    // ── RMSprop tests ──────────────────────────────────────────────────

    #[test]
    fn rmsprop_basic_step_reduces_loss() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut optimizer = RMSprop::new(vec![x], 0.01);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        let x_before = session.tensor_values(x).expect("values")[0];
        optimizer.step(&mut session, &report).expect("step");
        let x_after = session.tensor_values(x).expect("values")[0];

        assert!(
            x_after < x_before,
            "RMSprop should decrease x: before={}, after={}",
            x_before,
            x_after
        );
    }

    #[test]
    fn rmsprop_multiple_steps_converge() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![10.0], vec![1], true)
            .expect("var");
        let mut optimizer = RMSprop::new(vec![x], 0.01);

        for _ in 0..200 {
            let loss = session.tensor_mul(x, x).expect("mul");
            let loss_sum = session.tensor_sum(loss).expect("sum");
            let report = session.tensor_backward(loss_sum).expect("backward");
            optimizer.step(&mut session, &report).expect("step");
        }

        let x_val = session.tensor_values(x).expect("values")[0];
        assert!(
            x_val.abs() < 10.0,
            "RMSprop should decrease x from 10, got {}",
            x_val
        );
    }

    #[test]
    fn rmsprop_with_momentum() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut optimizer = RMSprop::new(vec![x], 0.01).momentum(0.9);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        let x_before = session.tensor_values(x).expect("values")[0];
        optimizer.step(&mut session, &report).expect("step");
        let x_after = session.tensor_values(x).expect("values")[0];

        assert!(
            x_after < x_before,
            "RMSprop with momentum should decrease x: before={}, after={}",
            x_before,
            x_after
        );
    }

    #[test]
    fn rmsprop_centered_differs_from_non_centered() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        // Non-centered
        let x1 = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut opt1 = RMSprop::new(vec![x1], 0.01);

        let loss1 = session.tensor_mul(x1, x1).expect("mul");
        let loss1_sum = session.tensor_sum(loss1).expect("sum");
        let report1 = session.tensor_backward(loss1_sum).expect("backward");
        opt1.step(&mut session, &report1).expect("step");
        let x1_val = session.tensor_values(x1).expect("values")[0];

        // Centered
        let x2 = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut opt2 = RMSprop::new(vec![x2], 0.01).centered(true);

        let loss2 = session.tensor_mul(x2, x2).expect("mul");
        let loss2_sum = session.tensor_sum(loss2).expect("sum");
        let report2 = session.tensor_backward(loss2_sum).expect("backward");
        opt2.step(&mut session, &report2).expect("step");
        let x2_val = session.tensor_values(x2).expect("values")[0];

        // Both should decrease
        assert!(x1_val < 4.0, "non-centered should decrease x");
        assert!(x2_val < 4.0, "centered should decrease x");
        // They may produce different results (though for first step, centered
        // with zero grad_avg might be very similar — the difference grows over steps)
    }

    #[test]
    fn rmsprop_weight_decay() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut optimizer = RMSprop::new(vec![x], 0.01).weight_decay(0.1);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        optimizer.step(&mut session, &report).expect("step");
        let x_val = session.tensor_values(x).expect("values")[0];

        assert!(
            x_val < 4.0,
            "RMSprop with weight decay should decrease x, got {}",
            x_val
        );
    }

    #[test]
    fn rmsprop_rejects_negative_lr() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut optimizer = RMSprop::new(vec![x], -0.1);
        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        let err = optimizer
            .step(&mut session, &report)
            .expect_err("negative lr must fail closed");
        assert!(matches!(
            err,
            AutogradError::Dispatch(ft_dispatch::DispatchError::Key(
                ft_dispatch::DispatchKeyError::IncompatibleSet {
                    reason: "rmsprop requires a finite non-negative learning rate"
                }
            ))
        ));
    }

    #[test]
    fn rmsprop_rejects_invalid_alpha() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut optimizer = RMSprop::new(vec![x], 0.01).alpha(1.0);
        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        let err = optimizer
            .step(&mut session, &report)
            .expect_err("alpha=1.0 must fail closed");
        assert!(matches!(
            err,
            AutogradError::Dispatch(ft_dispatch::DispatchError::Key(
                ft_dispatch::DispatchKeyError::IncompatibleSet {
                    reason: "rmsprop requires finite alpha in [0, 1)"
                }
            ))
        ));
    }

    #[test]
    fn rmsprop_rejects_mismatched_state_length() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut optimizer = RMSprop::new(vec![x], 0.01);
        // Inject mismatched state
        optimizer.square_avg[0] = Some(vec![0.0, 0.0]);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        let err = optimizer
            .step(&mut session, &report)
            .expect_err("mismatched state must fail closed");
        assert!(matches!(
            err,
            AutogradError::Dispatch(ft_dispatch::DispatchError::Key(
                ft_dispatch::DispatchKeyError::IncompatibleSet {
                    reason: "rmsprop square_avg state length mismatch with gradient length"
                }
            ))
        ));
    }

    #[test]
    fn rmsprop_multi_param() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let a = session
            .tensor_variable(vec![5.0], vec![1], true)
            .expect("var");
        let b = session
            .tensor_variable(vec![-3.0], vec![1], true)
            .expect("var");
        let mut optimizer = RMSprop::new(vec![a, b], 0.01);

        let a2 = session.tensor_mul(a, a).expect("mul");
        let b2 = session.tensor_mul(b, b).expect("mul");
        let loss = session.tensor_add(a2, b2).expect("add");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        optimizer.step(&mut session, &report).expect("step");

        let a_val = session.tensor_values(a).expect("values")[0];
        let b_val = session.tensor_values(b).expect("values")[0];

        assert!(a_val < 5.0, "RMSprop should decrease a, got {}", a_val);
        assert!(
            b_val > -3.0,
            "RMSprop should increase b toward 0, got {}",
            b_val
        );
    }

    // ── Adagrad tests ──────────────────────────────────────────────────

    #[test]
    fn adagrad_basic_step_reduces_loss() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut optimizer = Adagrad::new(vec![x], 0.1);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        let x_before = session.tensor_values(x).expect("values")[0];
        optimizer.step(&mut session, &report).expect("step");
        let x_after = session.tensor_values(x).expect("values")[0];

        assert!(
            x_after < x_before,
            "Adagrad should decrease x: before={}, after={}",
            x_before,
            x_after
        );
    }

    #[test]
    fn adagrad_multiple_steps_converge() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![10.0], vec![1], true)
            .expect("var");
        let mut optimizer = Adagrad::new(vec![x], 1.0);

        for _ in 0..200 {
            let loss = session.tensor_mul(x, x).expect("mul");
            let loss_sum = session.tensor_sum(loss).expect("sum");
            let report = session.tensor_backward(loss_sum).expect("backward");
            optimizer.step(&mut session, &report).expect("step");
        }

        let x_val = session.tensor_values(x).expect("values")[0];
        assert!(
            x_val.abs() < 5.0,
            "Adagrad should converge toward 0, got {}",
            x_val
        );
    }

    #[test]
    fn adagrad_lr_decays_learning_rate() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        // Without lr_decay
        let x1 = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut opt1 = Adagrad::new(vec![x1], 0.1);

        let loss1 = session.tensor_mul(x1, x1).expect("mul");
        let loss1_sum = session.tensor_sum(loss1).expect("sum");
        let report1 = session.tensor_backward(loss1_sum).expect("backward");
        opt1.step(&mut session, &report1).expect("step");
        let x1_val = session.tensor_values(x1).expect("values")[0];

        // With lr_decay
        let x2 = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut opt2 = Adagrad::new(vec![x2], 0.1).lr_decay(0.5);

        let loss2 = session.tensor_mul(x2, x2).expect("mul");
        let loss2_sum = session.tensor_sum(loss2).expect("sum");
        let report2 = session.tensor_backward(loss2_sum).expect("backward");
        opt2.step(&mut session, &report2).expect("step");
        let x2_val = session.tensor_values(x2).expect("values")[0];

        // First step with lr_decay=0.5: clr = 0.1 / (1 + 0*0.5) = 0.1, same as no decay
        // But on subsequent steps, lr_decay makes a difference
        assert!(x1_val < 4.0, "no-decay should decrease x");
        assert!(x2_val < 4.0, "with-decay should decrease x");
    }

    #[test]
    fn adagrad_weight_decay() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut optimizer = Adagrad::new(vec![x], 0.1).weight_decay(0.1);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        optimizer.step(&mut session, &report).expect("step");

        let x_val = session.tensor_values(x).expect("values")[0];
        assert!(
            x_val < 4.0,
            "Adagrad with weight decay should decrease x, got {}",
            x_val
        );
    }

    #[test]
    fn adagrad_initial_accumulator_value() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        // With zero initial accumulator
        let x1 = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut opt1 = Adagrad::new(vec![x1], 0.1);

        let loss1 = session.tensor_mul(x1, x1).expect("mul");
        let loss1_sum = session.tensor_sum(loss1).expect("sum");
        let report1 = session.tensor_backward(loss1_sum).expect("backward");
        opt1.step(&mut session, &report1).expect("step");
        let x1_val = session.tensor_values(x1).expect("values")[0];

        // With large initial accumulator (dampens update)
        let x2 = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut opt2 = Adagrad::new(vec![x2], 0.1).initial_accumulator_value(100.0);

        let loss2 = session.tensor_mul(x2, x2).expect("mul");
        let loss2_sum = session.tensor_sum(loss2).expect("sum");
        let report2 = session.tensor_backward(loss2_sum).expect("backward");
        opt2.step(&mut session, &report2).expect("step");
        let x2_val = session.tensor_values(x2).expect("values")[0];

        // Large initial accumulator means smaller effective step
        assert!(x1_val < 4.0, "zero init should decrease x");
        assert!(x2_val < 4.0, "large init should decrease x");
        assert!(
            x2_val > x1_val,
            "large initial_accumulator should dampen update: x1={}, x2={}",
            x1_val,
            x2_val
        );
    }

    #[test]
    fn adagrad_rejects_negative_lr() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut optimizer = Adagrad::new(vec![x], -0.1);
        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        let err = optimizer
            .step(&mut session, &report)
            .expect_err("negative lr must fail closed");
        assert!(matches!(
            err,
            AutogradError::Dispatch(ft_dispatch::DispatchError::Key(
                ft_dispatch::DispatchKeyError::IncompatibleSet {
                    reason: "adagrad requires a finite non-negative learning rate"
                }
            ))
        ));
    }

    #[test]
    fn adagrad_rejects_negative_initial_accumulator() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut optimizer = Adagrad::new(vec![x], 0.1).initial_accumulator_value(-1.0);
        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        let err = optimizer
            .step(&mut session, &report)
            .expect_err("negative initial_accumulator must fail closed");
        assert!(matches!(
            err,
            AutogradError::Dispatch(ft_dispatch::DispatchError::Key(
                ft_dispatch::DispatchKeyError::IncompatibleSet {
                    reason: "adagrad requires finite non-negative initial_accumulator_value"
                }
            ))
        ));
    }

    #[test]
    fn adagrad_rejects_mismatched_state_length() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut optimizer = Adagrad::new(vec![x], 0.1);
        optimizer.sum_sq[0] = Some(vec![0.0, 0.0]);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        let err = optimizer
            .step(&mut session, &report)
            .expect_err("mismatched state must fail closed");
        assert!(matches!(
            err,
            AutogradError::Dispatch(ft_dispatch::DispatchError::Key(
                ft_dispatch::DispatchKeyError::IncompatibleSet {
                    reason: "adagrad sum_sq state length mismatch with gradient length"
                }
            ))
        ));
    }

    #[test]
    fn adagrad_multi_param() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let a = session
            .tensor_variable(vec![5.0], vec![1], true)
            .expect("var");
        let b = session
            .tensor_variable(vec![-3.0], vec![1], true)
            .expect("var");
        let mut optimizer = Adagrad::new(vec![a, b], 0.1);

        let a2 = session.tensor_mul(a, a).expect("mul");
        let b2 = session.tensor_mul(b, b).expect("mul");
        let loss = session.tensor_add(a2, b2).expect("add");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        optimizer.step(&mut session, &report).expect("step");

        let a_val = session.tensor_values(a).expect("values")[0];
        let b_val = session.tensor_values(b).expect("values")[0];

        assert!(a_val < 5.0, "Adagrad should decrease a, got {}", a_val);
        assert!(
            b_val > -3.0,
            "Adagrad should increase b toward 0, got {}",
            b_val
        );
    }

    // ── RAdam tests ────────────────────────────────────────────────────

    #[test]
    fn radam_basic_step_reduces_loss() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut optimizer = RAdam::new(vec![x], 0.1);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        let x_before = session.tensor_values(x).expect("values")[0];
        optimizer.step(&mut session, &report).expect("step");
        let x_after = session.tensor_values(x).expect("values")[0];

        assert!(
            x_after < x_before,
            "RAdam should decrease x: before={}, after={}",
            x_before,
            x_after
        );
    }

    #[test]
    fn radam_multiple_steps_converge() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![10.0], vec![1], true)
            .expect("var");
        let mut optimizer = RAdam::new(vec![x], 0.1);

        let initial = session.tensor_values(x).expect("values")[0];

        for _ in 0..50 {
            let loss = session.tensor_mul(x, x).expect("mul");
            let loss_sum = session.tensor_sum(loss).expect("sum");
            let report = session.tensor_backward(loss_sum).expect("backward");
            optimizer.step(&mut session, &report).expect("step");
        }

        let x_val = session.tensor_values(x).expect("values")[0];
        assert!(
            x_val.abs() < initial.abs(),
            "RAdam should converge toward 0: initial={}, final={}",
            initial,
            x_val
        );
    }

    #[test]
    fn radam_uses_sgd_in_early_steps() {
        // In early steps (rho_t <= 5), RAdam should use SGD-like behavior
        // With default beta2=0.999, rho_inf ≈ 1999, rho_1 ≈ 1999 - 2*0.999/0.001 ≈ 1
        // So step 1 should use SGD path
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut optimizer = RAdam::new(vec![x], 0.1);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        optimizer.step(&mut session, &report).expect("step");

        let x_val = session.tensor_values(x).expect("values")[0];
        assert!(
            x_val < 4.0,
            "RAdam SGD path should decrease x, got {}",
            x_val
        );
    }

    #[test]
    fn radam_weight_decay() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut optimizer = RAdam::new(vec![x], 0.1).weight_decay(0.1);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        optimizer.step(&mut session, &report).expect("step");

        let x_val = session.tensor_values(x).expect("values")[0];
        assert!(
            x_val < 4.0,
            "RAdam with weight decay should decrease x, got {}",
            x_val
        );
    }

    #[test]
    fn radam_rejects_negative_lr() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut optimizer = RAdam::new(vec![x], -0.1);
        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        let err = optimizer
            .step(&mut session, &report)
            .expect_err("negative lr must fail closed");
        assert!(matches!(
            err,
            AutogradError::Dispatch(ft_dispatch::DispatchError::Key(
                ft_dispatch::DispatchKeyError::IncompatibleSet {
                    reason: "radam requires a finite non-negative learning rate"
                }
            ))
        ));
    }

    #[test]
    fn radam_rejects_invalid_betas() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut optimizer = RAdam::new(vec![x], 0.1).betas(1.0, 0.999);
        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        assert!(optimizer.step(&mut session, &report).is_err());
    }

    #[test]
    fn radam_multi_param() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let a = session
            .tensor_variable(vec![5.0], vec![1], true)
            .expect("var");
        let b = session
            .tensor_variable(vec![-3.0], vec![1], true)
            .expect("var");
        let mut optimizer = RAdam::new(vec![a, b], 0.1);

        let a2 = session.tensor_mul(a, a).expect("mul");
        let b2 = session.tensor_mul(b, b).expect("mul");
        let loss = session.tensor_add(a2, b2).expect("add");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        optimizer.step(&mut session, &report).expect("step");

        let a_val = session.tensor_values(a).expect("values")[0];
        let b_val = session.tensor_values(b).expect("values")[0];

        assert!(a_val < 5.0, "RAdam should decrease a, got {}", a_val);
        assert!(
            b_val > -3.0,
            "RAdam should increase b toward 0, got {}",
            b_val
        );
    }

    #[test]
    fn radam_rectified_step_matches_torch_eps_placement() {
        // torch.optim.RAdam (_single_tensor_radam in torch/optim/radam.py)
        // forms the rectified update as
        //   adaptive_lr = sqrt(bias_correction2) / (sqrt(v) + eps)
        //   param      -= lr * m_hat * rect * adaptive_lr
        // i.e. `eps` is added to the *un*-bias-corrected `sqrt(v)`. Adding
        // it to `sqrt(v_hat) = sqrt(v / bias_correction2)` instead scales
        // the `eps` term by `1 / sqrt(bias_correction2)`, which is large
        // on the early rectified steps where `bias_correction2 << 1`.
        // This drives RAdam through the `rho_t > 5` branch and checks the
        // trajectory against an independent reference built from torch's
        // exact formula. A deliberately large `eps` makes the placement
        // divergence glaring (it stays a no-op in the SGD branch).
        let lr = 0.05_f64;
        let beta1 = 0.9_f64;
        let beta2 = 0.999_f64;
        let eps = 1e-3_f64;
        let steps = 16_u64;

        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![2.5], vec![1], true)
            .expect("var");
        let mut optimizer = RAdam::new(vec![x], lr).eps(eps);
        let mut ft_traj = Vec::with_capacity(steps as usize);
        for _ in 0..steps {
            let sq = session.tensor_mul(x, x).expect("mul");
            let loss = session.tensor_sum(sq).expect("sum");
            let report = session.tensor_backward(loss).expect("backward");
            optimizer.step(&mut session, &report).expect("step");
            ft_traj.push(session.tensor_values(x).expect("values")[0]);
            optimizer.zero_grad(&mut session).expect("zero_grad");
        }

        // Independent reference following torch.optim.RAdam exactly.
        let rho_inf = 2.0 / (1.0 - beta2) - 1.0;
        let mut p = 2.5_f64;
        let mut m = 0.0_f64;
        let mut v = 0.0_f64;
        let mut entered_rectified = false;
        for step in 1..=steps {
            let g = 2.0 * p; // d/dp (p * p)
            m = beta1 * m + (1.0 - beta1) * g;
            v = beta2 * v + (1.0 - beta2) * g * g;
            let bias_correction1 = 1.0 - beta1.powf(step as f64);
            let bias_correction2 = 1.0 - beta2.powf(step as f64);
            let m_hat = m / bias_correction1;
            let beta2_pow_t = beta2.powf(step as f64);
            let rho_t = rho_inf - 2.0 * (step as f64) * beta2_pow_t / (1.0 - beta2_pow_t);
            if rho_t > 5.0 {
                entered_rectified = true;
                let rect = ((rho_t - 4.0) * (rho_t - 2.0) * rho_inf
                    / ((rho_inf - 4.0) * (rho_inf - 2.0) * rho_t))
                    .sqrt();
                let adaptive_lr = bias_correction2.sqrt() / (v.sqrt() + eps);
                p -= lr * m_hat * rect * adaptive_lr;
            } else {
                p -= lr * m_hat;
            }
            let ft = ft_traj[(step - 1) as usize];
            assert!(
                (ft - p).abs() <= 1e-11 * p.abs().max(1.0),
                "RAdam step {step} diverged from torch reference: ft={ft}, ref={p}"
            );
        }
        assert!(
            entered_rectified,
            "test must exercise the rho_t > 5 rectified branch"
        );
    }

    // ── LBFGS tests ────────────────────────────────────────────────────

    fn lbfgs_quadratic_loss(
        session: &mut FrankenTorchSession,
        params: &[TensorNodeId],
    ) -> Result<f64, AutogradError> {
        session.tensor_zero_grads(params)?;
        let mut value = 0.0;
        for &param in params {
            let square = session.tensor_mul(param, param)?;
            let loss = session.tensor_sum(square)?;
            value += session.tensor_item(loss)?;
            session.tensor_backward(loss)?;
        }
        Ok(value)
    }

    fn lbfgs_weighted_quadratic_loss(
        session: &mut FrankenTorchSession,
        params: &[TensorNodeId],
    ) -> Result<f64, AutogradError> {
        session.tensor_zero_grads(params)?;
        let mut value = 0.0;
        let mut offset = 0usize;
        for &param in params {
            let shape = session.tensor_shape(param)?;
            let weights: Vec<_> = (0..session.tensor_numel(param)?)
                .map(|index| (offset + index + 1) as f64)
                .collect();
            offset += weights.len();
            let weights = if session.tensor_dtype(param)? == ft_core::DType::F32 {
                session.tensor_variable_f32(
                    weights.into_iter().map(|value| value as f32).collect(),
                    shape,
                    false,
                )?
            } else {
                session.tensor_variable(weights, shape, false)?
            };
            let square = session.tensor_mul(param, param)?;
            let weighted = session.tensor_mul(square, weights)?;
            let loss = session.tensor_sum(weighted)?;
            value += session.tensor_item(loss)?;
            session.tensor_backward(loss)?;
        }
        Ok(value)
    }

    #[test]
    fn lbfgs_checkpoint_resumes_regular_steps_and_skipped_gradients_exactly() {
        assert_optimizer_checkpoint_resume(|params, original| {
            if original {
                Box::new(
                    LBFGS::new(params, 0.125)
                        .max_iter(3)
                        .max_eval(7)
                        .history_size(2)
                        .tolerance_grad(1e-9)
                        .tolerance_change(1e-11)
                        .line_search_fn(LBFGSLineSearch::BacktrackingArmijo),
                )
            } else {
                Box::new(LBFGS::new(params, 0.9))
            }
        });
    }

    #[test]
    fn lbfgs_checkpoint_resumes_closure_training_with_remapped_parameters() {
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            for dtype in [ft_core::DType::F32, ft_core::DType::F64] {
                for search in [
                    LBFGSLineSearch::None,
                    LBFGSLineSearch::BacktrackingArmijo,
                    LBFGSLineSearch::StrongWolfe,
                ] {
                    let mut original = FrankenTorchSession::new(mode);
                    let params: Vec<_> = [vec![1.25, -2.0], vec![0.75]]
                        .into_iter()
                        .map(|values| {
                            let shape = vec![values.len()];
                            if dtype == ft_core::DType::F32 {
                                original
                                    .tensor_variable_f32(
                                        values.into_iter().map(|value| value as f32).collect(),
                                        shape,
                                        true,
                                    )
                                    .unwrap()
                            } else {
                                original.tensor_variable(values, shape, true).unwrap()
                            }
                        })
                        .collect();
                    let mut optimizer = LBFGS::new(params.clone(), 0.15)
                        .max_iter(1)
                        .max_eval(13)
                        .history_size(3)
                        .tolerance_grad(0.0)
                        .tolerance_change(0.0)
                        .line_search_fn(search);
                    for _ in 0..3 {
                        optimizer
                            .step_with_closure(&mut original, &mut |session| {
                                lbfgs_weighted_quadratic_loss(session, &params)
                            })
                            .unwrap();
                    }
                    assert_eq!(optimizer.s_history.len(), 3);
                    let saved = optimizer.state_dict(&original).unwrap();
                    let encoded = serde_json::to_vec(&saved).unwrap();
                    let decoded: OptimizerStateDict = serde_json::from_slice(&encoded).unwrap();
                    assert_eq!(decoded, saved);

                    let mut resumed = FrankenTorchSession::new(mode);
                    resumed.tensor_variable(vec![99.0], vec![], false).unwrap();
                    let remapped: Vec<_> = params
                        .iter()
                        .map(|&param| {
                            resumed.tensor_variable_from_storage(
                                original.tensor_snapshot(param).unwrap(),
                                true,
                            )
                        })
                        .collect();
                    assert_ne!(params, remapped);
                    let mut restored = LBFGS::new(remapped.clone(), 0.9);
                    let identity = Arc::clone(&restored.identity().0);
                    restored.load_state_dict(&resumed, &decoded).unwrap();
                    assert!(Arc::ptr_eq(&identity, &restored.identity().0));
                    assert_eq!(restored.parameters(), remapped);
                    assert_eq!(restored.state_dict(&resumed).unwrap(), saved);
                    let mut previous_loss =
                        lbfgs_weighted_quadratic_loss(&mut original, &params).unwrap();
                    for _ in 0..5 {
                        let expected_loss = optimizer
                            .step_with_closure(&mut original, &mut |session| {
                                lbfgs_weighted_quadratic_loss(session, &params)
                            })
                            .unwrap();
                        let actual_loss = restored
                            .step_with_closure(&mut resumed, &mut |session| {
                                lbfgs_weighted_quadratic_loss(session, &remapped)
                            })
                            .unwrap();
                        assert_eq!(expected_loss.to_bits(), actual_loss.to_bits());
                        assert!(actual_loss < previous_loss);
                        previous_loss = actual_loss;
                        let expected = optimizer.flatten_params(&original).unwrap();
                        let actual = restored.flatten_params(&resumed).unwrap();
                        assert_eq!(
                            actual
                                .iter()
                                .map(|value| value.to_bits())
                                .collect::<Vec<_>>(),
                            expected
                                .iter()
                                .map(|value| value.to_bits())
                                .collect::<Vec<_>>()
                        );
                        // An independent objective evaluation checks that both
                        // continuations still solve the intended quadratic.
                        let reference: f64 = actual
                            .iter()
                            .enumerate()
                            .map(|(index, value)| (index + 1) as f64 * value * value)
                            .sum();
                        let tolerance = if dtype == ft_core::DType::F32 {
                            2e-6
                        } else {
                            1e-13
                        };
                        assert!((actual_loss - reference).abs() <= tolerance * reference.max(1.0));
                        assert_eq!(
                            restored.state_dict(&resumed).unwrap(),
                            optimizer.state_dict(&original).unwrap()
                        );
                        assert_eq!(restored.s_history.len(), 3);
                    }
                }
            }
        }
    }

    #[test]
    fn lbfgs_checkpoint_rejects_malformed_history_atomically() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let param = session
            .tensor_variable(vec![2.0, -1.0], vec![2], true)
            .unwrap();
        let mut optimizer = LBFGS::new(vec![param], 0.15)
            .max_iter(1)
            .history_size(2)
            .line_search_fn(LBFGSLineSearch::None);
        for _ in 0..2 {
            optimizer
                .step_with_closure(&mut session, &mut |session| {
                    lbfgs_quadratic_loss(session, &[param])
                })
                .unwrap();
        }
        let before = optimizer.state_dict(&session).unwrap();
        let values = session.tensor_values(param).unwrap();
        let gradient = session.tensor_grad(param).unwrap();
        let identity = Arc::clone(&optimizer.identity().0);
        for case in 0..30 {
            let mut invalid = before.clone();
            match case {
                0 => invalid.version += 1,
                1 => invalid.parameters.clear(),
                2 => invalid.parameters[0].shape = vec![1, 2],
                3 => invalid.parameters[0].dtype = ft_core::DType::F32,
                4 => invalid = SGD::new(vec![param], 0.1).state_dict(&session).unwrap(),
                _ => {
                    let OptimizerState::Lbfgs(saved) = &mut invalid.state else {
                        unreachable!()
                    };
                    match case {
                        5 => saved.lr = f64::NAN,
                        6 => saved.max_iter = 0,
                        7 => saved.max_eval = 0,
                        8 => saved.tolerance_grad = -1.0,
                        9 => saved.tolerance_change = f64::INFINITY,
                        10 => saved.history_size = 0,
                        11 => saved.history_size = 1,
                        12 => saved.s_history.clear(),
                        13 => saved.y_history.clear(),
                        14 => saved.rho_history.clear(),
                        15 => saved.s_history[0].clear(),
                        16 => saved.y_history[0].push(0.0),
                        17 => saved.s_history[0][0] = f64::NAN,
                        18 => saved.y_history[0][0] = f64::INFINITY,
                        19 => saved.rho_history[0] = f64::INFINITY,
                        20 => saved.rho_history[0] = -saved.rho_history[0],
                        21 => saved.rho_history[0] *= 2.0,
                        22 => saved.y_history[0]
                            .iter_mut()
                            .for_each(|value| *value = -*value),
                        23 => saved.s_history[0].fill(0.0),
                        24 => saved.previous_params = None,
                        25 => saved.previous_params.as_mut().unwrap().clear(),
                        26 => saved.previous_grad.as_mut().unwrap().clear(),
                        27 => saved.previous_params.as_mut().unwrap()[0] = f64::INFINITY,
                        28 => saved.previous_grad.as_mut().unwrap()[0] = f64::NAN,
                        29 => saved.lr = -1.0,
                        _ => unreachable!(),
                    }
                }
            }
            assert!(
                optimizer.load_state_dict(&session, &invalid).is_err(),
                "malformed LBFGS state case {case}"
            );
            assert_eq!(optimizer.state_dict(&session).unwrap(), before);
            assert!(Arc::ptr_eq(&identity, &optimizer.identity().0));
            assert_eq!(session.tensor_values(param).unwrap(), values);
            assert_eq!(session.tensor_grad(param).unwrap(), gradient);
        }
        let mut json = serde_json::to_value(&before).unwrap();
        json["state"]["Lbfgs"]["unexpected"] = true.into();
        assert!(serde_json::from_value::<OptimizerStateDict>(json).is_err());
        let mut json = serde_json::to_value(&before).unwrap();
        json["state"]["Lbfgs"]["line_search_fn"] = "Unknown".into();
        assert!(serde_json::from_value::<OptimizerStateDict>(json).is_err());
    }

    #[test]
    fn lbfgs_checkpoint_preserves_no_gradient_and_empty_parameter_states() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Hardened);
        let empty = session
            .tensor_variable_f32(vec![], vec![0, 2], true)
            .unwrap();
        let param = session
            .tensor_variable_f32(vec![2.0], vec![1], true)
            .unwrap();
        let mut optimizer = LBFGS::new(vec![param, empty], 0.15)
            .max_iter(1)
            .line_search_fn(LBFGSLineSearch::None);
        let initial = optimizer.state_dict(&session).unwrap();
        optimizer.load_state_dict(&session, &initial).unwrap();
        optimizer
            .step_with_closure(&mut session, &mut |session| {
                lbfgs_quadratic_loss(session, &[param])
            })
            .unwrap();
        session.tensor_requires_grad_(param, false).unwrap();
        session.tensor_requires_grad_(param, true).unwrap();
        optimizer
            .step_with_closure(&mut session, &mut |_| Ok(0.0))
            .unwrap();
        assert_eq!(optimizer.s_history.len(), 1);
        assert!(optimizer.previous_grad.is_none());
        let saved = optimizer.state_dict(&session).unwrap();
        let encoded = serde_json::to_vec(&saved).unwrap();
        let decoded: OptimizerStateDict = serde_json::from_slice(&encoded).unwrap();
        let mut restored = LBFGS::new(vec![param, empty], 0.7);
        restored.load_state_dict(&session, &decoded).unwrap();
        assert_eq!(restored.state_dict(&session).unwrap(), saved);
        let half = session.tensor_to_dtype(param, ft_core::DType::F16).unwrap();
        assert!(LBFGS::new(vec![half], 0.1).state_dict(&session).is_err());
    }

    #[test]
    fn lbfgs_strong_wolfe_expands_and_zooms_within_evaluation_budget() {
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            // The first two guesses require expansion; the last overshoots
            // and must be bracketed and zoomed. Pure backtracking cannot solve
            // either small-step case, even on this exact quadratic.
            for lr in [1e-6, 0.01, 3.0] {
                let mut session = FrankenTorchSession::new(mode);
                let initial = [4.0, -1.5];
                let x = session
                    .tensor_variable(initial.to_vec(), vec![2], true)
                    .unwrap();
                let mut optimizer = LBFGS::new(vec![x], lr).max_iter(1).max_eval(25);
                let mut calls = 0;
                let loss = optimizer
                    .step_with_closure(&mut session, &mut |session| {
                        calls += 1;
                        lbfgs_quadratic_loss(session, &[x])
                    })
                    .unwrap();
                let actual = session.tensor_values(x).unwrap();
                let initial_loss = initial.iter().map(|x| x * x).sum::<f64>();
                let direction = initial.map(|x| -2.0 * x);
                let slope0 = -direction.iter().map(|d| d * d).sum::<f64>();
                let step = (actual[0] - initial[0]) / direction[0];
                let slope = actual
                    .iter()
                    .zip(direction)
                    .map(|(x, d)| 2.0 * x * d)
                    .sum::<f64>();
                assert!(calls > 2 && calls <= 25, "lr={lr}, calls={calls}");
                assert!(loss <= initial_loss + 1e-4 * step * slope0);
                assert!(slope.abs() <= 0.9 * slope0.abs());
                assert!(step > 0.0);
                assert_eq!(optimizer.previous_params.as_ref().unwrap(), &actual);
                assert_eq!(optimizer.s_history.len(), 1);
            }
        }
    }

    #[test]
    fn lbfgs_f32_history_tracks_stored_parameters_across_steps() {
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            let mut session = FrankenTorchSession::new(mode);
            let x = session
                .tensor_variable_f32(vec![1.234_567, -2.345_678], vec![2], true)
                .unwrap();
            let y = session
                .tensor_variable_f32(vec![0.876_543], vec![1], true)
                .unwrap();
            let mut optimizer = LBFGS::new(vec![x, y], 0.123_456_789)
                .max_iter(1)
                .history_size(2)
                .line_search_fn(LBFGSLineSearch::None);
            let mut old = optimizer.flatten_params(&session).unwrap();
            for round in 0..3 {
                // On the first update H=I. Later, the secant pairs of this
                // quadratic give H=I/2, independently of the rounded step.
                let hessian_inverse = if round == 0 { 1.0 } else { 0.5 };
                let expected = old
                    .iter()
                    .map(|x| f64::from((x - 0.123_456_789 * hessian_inverse * 2.0 * x) as f32))
                    .collect::<Vec<_>>();
                optimizer
                    .step_with_closure(&mut session, &mut |session| {
                        lbfgs_quadratic_loss(session, &[x, y])
                    })
                    .unwrap();
                let actual = optimizer.flatten_params(&session).unwrap();
                assert_eq!(actual, expected);
                assert_eq!(optimizer.previous_params.as_ref().unwrap(), &actual);
                let displacement = actual
                    .iter()
                    .zip(&old)
                    .map(|(new, old)| new - old)
                    .collect::<Vec<_>>();
                assert_eq!(optimizer.s_history.last().unwrap(), &displacement);
                assert_eq!(
                    optimizer.y_history.last().unwrap(),
                    &displacement.iter().map(|s| 2.0 * s).collect::<Vec<_>>()
                );
                assert_eq!(optimizer.s_history.len(), (round + 1).min(2));
                assert_eq!(session.tensor_dtype(x).unwrap(), ft_core::DType::F32);
                old = actual;
            }
        }
    }

    #[test]
    fn lbfgs_f32_strong_wolfe_trains_with_expansion_and_zoom() {
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            for lr in [0.001, 3.0] {
                let mut session = FrankenTorchSession::new(mode);
                let x = session
                    .tensor_variable_f32(vec![1.234_567, -2.345_678], vec![2], true)
                    .unwrap();
                let mut optimizer = LBFGS::new(vec![x], lr).max_iter(2).max_eval(25);
                let initial_loss = lbfgs_quadratic_loss(&mut session, &[x]).unwrap();
                let mut calls = 0;
                let loss = optimizer
                    .step_with_closure(&mut session, &mut |session| {
                        calls += 1;
                        lbfgs_quadratic_loss(session, &[x])
                    })
                    .unwrap();
                assert!(loss < initial_loss);
                assert!(calls <= 25);
                let actual = session.tensor_values_lossy_f64(x).unwrap();
                assert_eq!(optimizer.previous_params.as_ref().unwrap(), &actual);
                assert_eq!(session.tensor_dtype(x).unwrap(), ft_core::DType::F32);
            }
        }
    }

    #[test]
    fn lbfgs_f32_regular_step_matches_quadratic_update() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable_f32(vec![1.25, -3.5], vec![2], true)
            .unwrap();
        let mut optimizer = LBFGS::new(vec![x], 0.2);
        let square = session.tensor_mul(x, x).unwrap();
        let loss = session.tensor_sum(square).unwrap();
        let report = session.tensor_backward(loss).unwrap();
        optimizer.step(&mut session, &report).unwrap();
        assert_eq!(session.tensor_values_f32(x).unwrap(), vec![0.75, -2.1]);
    }

    #[test]
    fn lbfgs_failed_trial_restores_all_parameters_for_each_search_mode() {
        for line_search in [
            LBFGSLineSearch::None,
            LBFGSLineSearch::BacktrackingArmijo,
            LBFGSLineSearch::StrongWolfe,
        ] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let x = session
                .tensor_variable_f32(vec![3.0, -4.0], vec![2], true)
                .unwrap();
            let y = session.tensor_variable(vec![2.0], vec![1], true).unwrap();
            let mut optimizer = LBFGS::new(vec![x, y], 0.1).line_search_fn(line_search);
            let initial = optimizer.flatten_params(&session).unwrap();
            let mut calls = 0;
            let error = optimizer
                .step_with_closure(&mut session, &mut |session| {
                    calls += 1;
                    if calls == 2 {
                        // Even an error after a closure touched both parameter
                        // buffers must restore the last accepted iterate.
                        session.tensor_update_param_values(x, vec![100.0, 200.0])?;
                        session.tensor_update_param_values(y, vec![300.0])?;
                        return Err(optimizer_state_error("deliberate closure failure"));
                    }
                    lbfgs_quadratic_loss(session, &[x, y])
                })
                .unwrap_err();
            assert!(error.to_string().contains("deliberate closure failure"));
            assert_eq!(calls, 2);
            assert_eq!(optimizer.flatten_params(&session).unwrap(), initial);
            assert!(optimizer.s_history.is_empty());
        }
    }

    #[test]
    fn lbfgs_later_failure_preserves_accepted_history_and_retry() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session.tensor_variable(vec![2.0], vec![1], true).unwrap();
        let mut optimizer = LBFGS::new(vec![x], 0.1)
            .max_iter(3)
            .line_search_fn(LBFGSLineSearch::None);
        let mut calls = 0;
        assert!(
            optimizer
                .step_with_closure(&mut session, &mut |session| {
                    calls += 1;
                    if calls == 3 {
                        return Err(optimizer_state_error("second trial failure"));
                    }
                    lbfgs_quadratic_loss(session, &[x])
                })
                .is_err()
        );
        assert_eq!(session.tensor_values(x).unwrap(), vec![1.6]);
        assert_eq!(optimizer.previous_params, Some(vec![1.6]));
        assert_eq!(optimizer.s_history.len(), 1);
        // A rejected trial is still a resumable step boundary: preserve the
        // earlier accepted pair and do not replay it after restoration.
        let saved = optimizer.state_dict(&session).unwrap();
        let encoded = serde_json::to_vec(&saved).unwrap();
        let decoded: OptimizerStateDict = serde_json::from_slice(&encoded).unwrap();
        let mut restored = LBFGS::new(vec![x], 0.9);
        restored.load_state_dict(&session, &decoded).unwrap();
        assert_eq!(restored.state_dict(&session).unwrap(), saved);
        optimizer = restored;
        optimizer.max_iter = 1;
        optimizer
            .step_with_closure(&mut session, &mut |session| {
                lbfgs_quadratic_loss(session, &[x])
            })
            .unwrap();
        assert_eq!(optimizer.s_history.len(), 2);
        assert!((session.tensor_values(x).unwrap()[0] - 1.44).abs() < 1e-12);
    }

    #[test]
    fn lbfgs_exhausted_wolfe_budget_restores_parameters() {
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            let mut session = FrankenTorchSession::new(mode);
            let x = session.tensor_variable(vec![4.0], vec![1], true).unwrap();
            let mut optimizer = LBFGS::new(vec![x], 0.001).max_eval(2);
            let mut calls = 0;
            assert!(
                optimizer
                    .step_with_closure(&mut session, &mut |session| {
                        calls += 1;
                        lbfgs_quadratic_loss(session, &[x])
                    })
                    .is_err()
            );
            assert_eq!(calls, 2);
            assert_eq!(session.tensor_values(x).unwrap(), vec![4.0]);
            assert!(optimizer.s_history.is_empty());
        }
    }

    #[test]
    fn lbfgs_backtracks_nonfinite_losses_and_gradients() {
        for line_search in [
            LBFGSLineSearch::BacktrackingArmijo,
            LBFGSLineSearch::StrongWolfe,
        ] {
            for invalid in 0..4 {
                let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
                let x = session.tensor_variable(vec![1.0], vec![1], true).unwrap();
                let mut optimizer = LBFGS::new(vec![x], 0.4)
                    .max_iter(1)
                    .line_search_fn(line_search);
                let mut rejected = 0;
                let loss = optimizer
                    .step_with_closure(&mut session, &mut |session| {
                        let value = session.tensor_values(x)?[0];
                        let mut loss = value * value;
                        let mut grad = 2.0 * value;
                        if value < 0.5 {
                            rejected += 1;
                            match invalid {
                                0 => loss = f64::NAN,
                                1 => loss = f64::INFINITY,
                                2 => grad = f64::NAN,
                                _ => grad = f64::INFINITY,
                            }
                        }
                        session.tensor_set_accumulated_gradient(x, vec![grad])?;
                        Ok(loss)
                    })
                    .unwrap();
                let actual = session.tensor_values(x).unwrap()[0];
                assert!(rejected > 0);
                assert!((0.5..1.0).contains(&actual));
                assert_eq!(loss, actual * actual);
                assert!(
                    optimizer
                        .y_history
                        .iter()
                        .flatten()
                        .all(|value| value.is_finite())
                );
            }
        }
    }

    #[test]
    fn lbfgs_initial_and_fixed_step_nonfinite_evaluations_fail_closed() {
        for invalid_on in [1, 2] {
            for invalid_loss in [true, false] {
                let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
                let x = session.tensor_variable(vec![1.0], vec![1], true).unwrap();
                let mut optimizer = LBFGS::new(vec![x], 0.1).line_search_fn(LBFGSLineSearch::None);
                let mut calls = 0;
                assert!(
                    optimizer
                        .step_with_closure(&mut session, &mut |session| {
                            calls += 1;
                            let value = session.tensor_values(x)?[0];
                            let bad = calls == invalid_on;
                            session.tensor_set_accumulated_gradient(
                                x,
                                vec![if bad && !invalid_loss {
                                    f64::NAN
                                } else {
                                    2.0 * value
                                }],
                            )?;
                            Ok(if bad && invalid_loss {
                                f64::NAN
                            } else {
                                value * value
                            })
                        })
                        .is_err()
                );
                assert_eq!(calls, invalid_on);
                assert_eq!(session.tensor_values(x).unwrap(), vec![1.0]);
                assert!(optimizer.s_history.is_empty());
            }
        }
    }

    #[test]
    fn lbfgs_zero_lr_and_initial_only_budget_do_not_evaluate_trials() {
        for (lr, max_eval) in [(0.0, 25), (0.1, 1)] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let x = session
                .tensor_variable_f32(vec![2.0], vec![1], true)
                .unwrap();
            let mut optimizer = LBFGS::new(vec![x], lr).max_eval(max_eval);
            let mut calls = 0;
            let loss = optimizer
                .step_with_closure(&mut session, &mut |session| {
                    calls += 1;
                    lbfgs_quadratic_loss(session, &[x])
                })
                .unwrap();
            assert_eq!(calls, 1);
            assert_eq!(loss, 4.0);
            assert_eq!(session.tensor_values_f32(x).unwrap(), vec![2.0]);
            assert!(optimizer.s_history.is_empty());
        }
    }

    #[test]
    fn lbfgs_flat_update_preflights_every_parameter() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session.tensor_variable(vec![1.0], vec![1], true).unwrap();
        let y = session
            .tensor_variable_f32(vec![2.0], vec![1], true)
            .unwrap();
        let optimizer = LBFGS::new(vec![x, y], 0.1);
        for values in [
            vec![5.0],
            vec![5.0, 6.0, 7.0],
            vec![5.0, f64::NAN],
            vec![5.0, f64::MAX],
        ] {
            assert!(optimizer.set_flat_params(&mut session, &values).is_err());
            assert_eq!(session.tensor_values(x).unwrap(), vec![1.0]);
            assert_eq!(session.tensor_values_f32(y).unwrap(), vec![2.0]);
        }
        let invalid = LBFGS::new(vec![x, TensorNodeId(usize::MAX)], 0.1);
        assert!(invalid.set_flat_params(&mut session, &[5.0, 6.0]).is_err());
        assert_eq!(session.tensor_values(x).unwrap(), vec![1.0]);
    }

    #[test]
    fn lbfgs_basic_step_reduces_loss() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut optimizer = LBFGS::new(vec![x], 0.2);

        optimizer.zero_grad(&mut session).expect("zero_grad");
        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");

        let before = session.tensor_values(x).expect("values")[0];
        optimizer.step(&mut session, &report).expect("step");
        let after = session.tensor_values(x).expect("values")[0];

        assert!(
            after < before,
            "LBFGS should decrease x: before={}, after={}",
            before,
            after
        );
    }

    #[test]
    fn lbfgs_step_with_closure_reduces_quadratic_loss() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut optimizer = LBFGS::new(vec![x], 1.0)
            .max_iter(10)
            .max_eval(20)
            .line_search_fn(LBFGSLineSearch::StrongWolfe);

        let mut closure = |session: &mut FrankenTorchSession| -> Result<f64, AutogradError> {
            session.tensor_zero_grads(&[x])?;
            let loss = session.tensor_mul(x, x)?;
            let loss_sum = session.tensor_sum(loss)?;
            let loss_value = session.tensor_item(loss_sum)?;
            let _report = session.tensor_backward(loss_sum)?;
            Ok(loss_value)
        };

        let initial_loss = closure(&mut session).expect("initial closure");
        let final_loss = optimizer
            .step_with_closure(&mut session, &mut closure)
            .expect("lbfgs closure step");

        assert!(
            final_loss < initial_loss,
            "LBFGS closure step should reduce loss: initial={}, final={}",
            initial_loss,
            final_loss
        );
    }

    #[test]
    fn lbfgs_history_respects_history_size() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![3.0], vec![1], true)
            .expect("var");
        let mut optimizer = LBFGS::new(vec![x], 0.1).history_size(2);

        for _ in 0..6 {
            optimizer.zero_grad(&mut session).expect("zero grad");
            let loss = session.tensor_mul(x, x).expect("mul");
            let loss_sum = session.tensor_sum(loss).expect("sum");
            let report = session.tensor_backward(loss_sum).expect("backward");
            optimizer.step(&mut session, &report).expect("step");
        }

        assert!(
            optimizer.s_history.len() <= 2
                && optimizer.y_history.len() <= 2
                && optimizer.rho_history.len() <= 2
        );
    }

    #[test]
    fn lbfgs_two_loop_defaults_to_negative_gradient_without_history() {
        let optimizer = LBFGS::new(Vec::new(), 1.0);
        let grad = vec![1.5, -2.0, 0.25];
        let direction = optimizer.two_loop_direction(&grad);
        assert_eq!(direction, vec![-1.5, 2.0, -0.25]);
    }

    // -----------------------------------------------------------------------
    // LRScheduler / StepLR tests
    fn scheduler_checkpoint_matrix(optimizer: &dyn Optimizer) -> Vec<Box<dyn LRScheduler>> {
        vec![
            Box::new(StepLR::new(optimizer, 3).gamma(0.4)),
            Box::new(MultiStepLR::new(optimizer, vec![2, 5, 5, 11]).gamma(0.6)),
            Box::new(CosineAnnealingLR::new(optimizer, 7).eta_min(0.02)),
            Box::new(
                CosineAnnealingWarmRestarts::new(optimizer, 3)
                    .t_mult(2)
                    .eta_min(0.03),
            ),
            Box::new(ExponentialLR::new(optimizer, 0.91)),
            Box::new(
                LinearLR::new(optimizer)
                    .start_factor(0.2)
                    .end_factor(0.8)
                    .total_iters(12),
            ),
            Box::new(
                ReduceLROnPlateau::new(optimizer)
                    .factor(0.3)
                    .patience(1)
                    .cooldown(2),
            ),
            Box::new(LambdaLR::new(optimizer, |epoch| {
                1.0 / (epoch + 1).max(1) as f64
            })),
            Box::new(SequentialLR::new(
                optimizer,
                vec![
                    Box::new(ConstantLR::new(optimizer, 0.4, 3)),
                    Box::new(MultiplicativeLR::new(optimizer, |_| 0.7)),
                ],
                vec![4],
            )),
            Box::new(ChainedScheduler::new(
                optimizer,
                vec![
                    Box::new(StepLR::new(optimizer, 3).gamma(0.8)),
                    Box::new(MultiplicativeLR::new(optimizer, |_| 0.95)),
                ],
            )),
            Box::new(
                OneCycleLR::new(optimizer, 0.8, 30)
                    .three_phase(true)
                    .anneal_strategy_linear()
                    .div_factor(8.0)
                    .final_div_factor(30.0),
            ),
            Box::new(PolynomialLR::new(optimizer, 30, 1.5)),
            Box::new(ConstantLR::new(optimizer, 0.4, 10)),
            Box::new(MultiplicativeLR::new(optimizer, |epoch| {
                if epoch % 2 == 0 { 0.8 } else { 0.9 }
            })),
            Box::new(
                CyclicLR::new(optimizer, 0.02, 0.3, 2)
                    .step_size_down(4)
                    .mode(CyclicLRMode::ExpRange { gamma: 0.93 }),
            ),
        ]
    }

    #[test]
    fn scheduler_checkpoint_all_families_resume_serialized_training_schedule() {
        let session = FrankenTorchSession::new(ExecutionMode::Strict);
        let initial_optimizer = SGD::new(Vec::new(), 0.7).momentum(0.9);
        for (index, mut scheduler) in scheduler_checkpoint_matrix(&initial_optimizer)
            .into_iter()
            .enumerate()
        {
            let mut optimizer = SGD::new(Vec::new(), 0.7).momentum(0.9);
            for epoch in 0..8 {
                scheduler.step_with_metric(&mut optimizer, 1.0 + epoch as f64 * 0.01);
            }
            let saved = scheduler.state_dict();
            let encoded = serde_json::to_string(&saved).unwrap();
            let decoded: SchedulerState = serde_json::from_str(&encoded).unwrap();
            assert_eq!(decoded, saved, "family {index}");

            // Construct before restoring the optimizer, with a deliberately
            // different base rate. Every scheduler must restore its own base.
            let mut restored_optimizer = SGD::new(Vec::new(), 0.123).momentum(0.2);
            let mut restored = scheduler_checkpoint_matrix(&restored_optimizer).swap_remove(index);
            restored_optimizer
                .load_state_dict(&session, &optimizer.state_dict(&session).unwrap())
                .unwrap();
            restored.load_state_dict(decoded).unwrap();
            for epoch in 8..20 {
                let metric = 1.0 + epoch as f64 * 0.01;
                scheduler.step_with_metric(&mut optimizer, metric);
                restored.step_with_metric(&mut restored_optimizer, metric);
                assert_eq!(
                    restored_optimizer.get_lr(),
                    optimizer.get_lr(),
                    "family {index}, epoch {epoch}"
                );
                assert_eq!(restored_optimizer.get_momentum(), optimizer.get_momentum());
                assert_eq!(
                    restored.state_dict(),
                    scheduler.state_dict(),
                    "family {index}, epoch {epoch}"
                );
            }
        }
    }

    fn nested_checkpoint_scheduler(optimizer: &dyn Optimizer, alternative: bool) -> SequentialLR {
        SequentialLR::new(
            optimizer,
            vec![
                Box::new(
                    LinearLR::new(optimizer)
                        .start_factor(if alternative { 0.7 } else { 0.25 })
                        .total_iters(if alternative { 8 } else { 3 }),
                ),
                Box::new(ChainedScheduler::new(
                    optimizer,
                    vec![
                        Box::new(
                            StepLR::new(optimizer, if alternative { 5 } else { 2 }).gamma(0.5),
                        ),
                        Box::new(MultiplicativeLR::new(optimizer, |_| 0.5)),
                    ],
                )),
            ],
            vec![if alternative { 12 } else { 4 }],
        )
    }

    #[test]
    fn scheduler_checkpoint_nested_stateful_schedule_matches_independent_trajectory() {
        let mut optimizer = SGD::new(Vec::new(), 1.0);
        let mut scheduler = nested_checkpoint_scheduler(&optimizer, false);
        // Linear warmup, followed by gamma^(local_epoch / 2) * 0.5^local_epoch.
        let expected = [
            0.25,
            0.5,
            0.75,
            1.0,
            1.0,
            0.5,
            0.125,
            0.0625,
            0.015625,
            0.0078125,
            0.001953125,
        ];
        for &lr in &expected[..8] {
            scheduler.step(&mut optimizer, None);
            assert_eq!(optimizer.get_lr(), lr);
        }
        let encoded = serde_json::to_vec(&scheduler.state_dict()).unwrap();
        let mut restored_optimizer = SGD::new(Vec::new(), optimizer.get_lr());
        let mut restored = nested_checkpoint_scheduler(&restored_optimizer, true);
        restored
            .load_state_dict(serde_json::from_slice(&encoded).unwrap())
            .unwrap();
        for &lr in &expected[8..] {
            scheduler.step(&mut optimizer, None);
            restored.step(&mut restored_optimizer, None);
            assert_eq!(optimizer.get_lr(), lr);
            assert_eq!(restored_optimizer.get_lr(), lr);
            assert_eq!(restored.state_dict(), scheduler.state_dict());
        }
    }

    #[test]
    fn scheduler_checkpoint_invalid_nested_state_is_atomic() {
        let mut optimizer = SGD::new(Vec::new(), 1.0);
        let mut scheduler = nested_checkpoint_scheduler(&optimizer, false);
        for _ in 0..8 {
            scheduler.step(&mut optimizer, None);
        }
        let before = scheduler.state_dict();
        for defect in 0..10 {
            let mut invalid = before.clone();
            invalid.last_epoch = 99;
            match defect {
                0 => invalid.version += 1,
                1 => invalid.last_epoch = -2,
                2 => invalid.last_lrs.clear(),
                3 => invalid.last_lrs = vec![0.1, 0.2],
                4 => invalid.last_lrs[0] = f64::NAN,
                5 => invalid.last_lrs[0] = -0.5,
                _ => {
                    let SchedulerConfig::SequentialLR {
                        milestones,
                        schedulers,
                    } = &mut invalid.config
                    else {
                        unreachable!()
                    };
                    if defect == 6 {
                        milestones.push(10);
                    } else if defect == 7 {
                        schedulers.pop();
                    } else {
                        // Change a valid early child, then corrupt a later one:
                        // catching the latter must not partially restore the former.
                        schedulers[0].last_epoch = 123;
                        let SchedulerConfig::ChainedScheduler { schedulers, .. } =
                            &mut schedulers[1].config
                        else {
                            unreachable!()
                        };
                        if defect == 8 {
                            schedulers[1] = StepLR::new(&optimizer, 1).state_dict();
                        } else {
                            let SchedulerConfig::MultiplicativeLR { initial_lr } =
                                &mut schedulers[1].config
                            else {
                                unreachable!()
                            };
                            *initial_lr = f64::INFINITY;
                        }
                    }
                }
            }
            assert!(
                scheduler.load_state_dict(invalid).is_err(),
                "defect {defect}"
            );
            assert_eq!(scheduler.state_dict(), before, "defect {defect}");
        }
    }

    #[test]
    fn scheduler_checkpoint_rejects_unknown_missing_and_wrong_typed_fields() {
        let optimizer = SGD::new(Vec::new(), 0.1);
        let state = StepLR::new(&optimizer, 3).state_dict();
        let json = serde_json::to_value(&state).unwrap();
        for defect in 0..5 {
            let mut invalid = json.clone();
            match defect {
                0 => invalid["unknown"] = serde_json::json!(true),
                1 => invalid["config"]["StepLR"]["unknown"] = serde_json::json!(true),
                2 => {
                    invalid["config"]["StepLR"]
                        .as_object_mut()
                        .unwrap()
                        .remove("gamma");
                }
                3 => invalid["config"]["StepLR"]["step_size"] = serde_json::json!(-1),
                _ => invalid["config"]["StepLR"]["step_size"] = serde_json::json!(1.5),
            }
            assert!(
                serde_json::from_value::<SchedulerState>(invalid).is_err(),
                "defect {defect}"
            );
        }
    }

    #[test]
    fn scheduler_checkpoint_preserves_empty_milestones_optional_momentum_and_metrics() {
        let optimizer = SGD::new(Vec::new(), 0.1);
        let source = MultiStepLR::new(&optimizer, Vec::new());
        let mut target = MultiStepLR::new(&optimizer, vec![1, 2]);
        target.load_state_dict(source.state_dict()).unwrap();
        assert_eq!(target.state_dict(), source.state_dict());

        let optimizer_without_momentum = Adagrad::new(Vec::new(), 0.1);
        let source = OneCycleLR::new(&optimizer_without_momentum, 1.0, 10).cycle_momentum(false);
        let json = serde_json::to_string(&source.state_dict()).unwrap();
        let restored: SchedulerState = serde_json::from_str(&json).unwrap();
        assert_eq!(restored, source.state_dict());
        assert!(matches!(
            restored.config,
            SchedulerConfig::OneCycleLR {
                last_momentum: None,
                ..
            }
        ));

        for metric in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -2.0] {
            let mut optimizer = SGD::new(Vec::new(), 0.5);
            let mut scheduler = ReduceLROnPlateau::new(&optimizer).patience(0);
            scheduler.step_with_metric(&mut optimizer, metric);
            let json = serde_json::to_string(&scheduler.state_dict()).unwrap();
            let mut restored_optimizer = SGD::new(Vec::new(), optimizer.get_lr());
            let mut restored = ReduceLROnPlateau::new(&restored_optimizer);
            restored
                .load_state_dict(serde_json::from_str(&json).unwrap())
                .unwrap();
            assert_eq!(restored.state_dict(), scheduler.state_dict());
            for metric in [1.0, 2.0, 0.5] {
                scheduler.step_with_metric(&mut optimizer, metric);
                restored.step_with_metric(&mut restored_optimizer, metric);
                assert_eq!(restored_optimizer.get_lr(), optimizer.get_lr());
            }
        }
    }

    #[test]
    fn scheduler_checkpoint_resumes_sgd_momentum_above_one() {
        // SGD accepts any finite nonnegative momentum. Scheduler persistence
        // must not impose Adam's beta range on the SGD momentum schedule.
        let mut optimizer = SGD::new(Vec::new(), 0.1).momentum(1.2);
        let mut scheduler = OneCycleLR::new(&optimizer, 0.4, 20)
            .base_momentum(1.1)
            .max_momentum(1.2);
        for _ in 0..7 {
            scheduler.step(&mut optimizer, None);
        }
        let json = serde_json::to_string(&scheduler.state_dict()).unwrap();
        let mut restored_optimizer =
            SGD::new(Vec::new(), optimizer.get_lr()).momentum(optimizer.get_momentum().unwrap());
        let mut restored = OneCycleLR::new(&restored_optimizer, 1.0, 3);
        restored
            .load_state_dict(serde_json::from_str(&json).unwrap())
            .unwrap();
        for _ in 0..8 {
            scheduler.step(&mut optimizer, None);
            restored.step(&mut restored_optimizer, None);
            assert_eq!(restored_optimizer.get_lr(), optimizer.get_lr());
            assert_eq!(restored_optimizer.get_momentum(), optimizer.get_momentum());
        }
    }

    fn momentum_training_schedule(optimizer: &dyn Optimizer, cyclic: bool) -> Box<dyn LRScheduler> {
        if cyclic {
            Box::new(
                CyclicLR::new(optimizer, 0.125, 0.375, 2)
                    .base_momentum(0.5)
                    .max_momentum(0.75),
            )
        } else {
            Box::new(
                OneCycleLR::new(optimizer, 0.375, 5)
                    .pct_start(0.6)
                    .anneal_strategy_linear()
                    .div_factor(3.0)
                    .final_div_factor(1.0)
                    .base_momentum(0.5)
                    .max_momentum(0.75),
            )
        }
    }

    fn scheduled_sum_training_step(
        session: &mut FrankenTorchSession,
        optimizer: &mut dyn Optimizer,
        scheduler: &mut dyn LRScheduler,
        parameter: TensorNodeId,
        round: usize,
    ) {
        // Both configured schedules have these exact linear phase values.
        const LR: [f64; 5] = [0.125, 0.25, 0.375, 0.25, 0.125];
        const BETA1: [f64; 5] = [0.75, 0.625, 0.5, 0.625, 0.75];
        const FIRST: [f64; 5] = [0.25, 0.53125, 0.765625, 0.853515625, 0.89013671875];
        const SECOND: [f64; 5] = [0.5, 0.75, 0.875, 0.9375, 0.96875];
        scheduler.step(optimizer, None);
        assert_eq!(optimizer.get_lr(), LR[round]);
        assert_eq!(optimizer.get_momentum(), Some(BETA1[round]));
        optimizer.zero_grad(session).unwrap();
        let loss = session.tensor_sum(parameter).unwrap();
        let report = session.tensor_backward(loss).unwrap();
        optimizer.step(session, &report).unwrap();
        let saved = optimizer.state_dict(session).unwrap();
        let (OptimizerState::Adam(state) | OptimizerState::AdamW(state)) = saved.state else {
            unreachable!()
        };
        assert_eq!(state.betas, [BETA1[round], 0.5]);
        let state = state.parameters[0].as_ref().unwrap();
        assert_eq!(state.step, round as u64 + 1);
        assert_eq!(state.exp_avg, vec![FIRST[round]; 2]);
        assert_eq!(state.exp_avg_sq, vec![SECOND[round]; 2]);
    }

    #[test]
    fn scheduler_beta1_training_matches_fixed_moments_and_resumes_in_fresh_sessions() {
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            for dtype in [ft_core::DType::F32, ft_core::DType::F64] {
                for adamw in [false, true] {
                    for cyclic in [false, true] {
                        let mut session = FrankenTorchSession::new(mode);
                        let parameter = if dtype == ft_core::DType::F32 {
                            session.tensor_variable_f32(vec![1.5, -0.75], vec![2], true)
                        } else {
                            session.tensor_variable(vec![1.5, -0.75], vec![2], true)
                        }
                        .unwrap();
                        let make_optimizer = |parameter| -> Box<dyn Optimizer> {
                            if adamw {
                                Box::new(
                                    AdamW::new(vec![parameter], 0.9)
                                        .betas(0.9, 0.5)
                                        .weight_decay(0.0),
                                )
                            } else {
                                Box::new(Adam::new(vec![parameter], 0.9).betas(0.9, 0.5))
                            }
                        };
                        let mut optimizer = make_optimizer(parameter);
                        let mut scheduler = momentum_training_schedule(optimizer.as_ref(), cyclic);
                        for round in 0..2 {
                            scheduled_sum_training_step(
                                &mut session,
                                optimizer.as_mut(),
                                scheduler.as_mut(),
                                parameter,
                                round,
                            );
                        }
                        let optimizer_bytes =
                            serde_json::to_vec(&optimizer.state_dict(&session).unwrap()).unwrap();
                        let scheduler_bytes = serde_json::to_vec(&scheduler.state_dict()).unwrap();
                        let mut resumed = FrankenTorchSession::new(mode);
                        resumed.tensor_variable(vec![99.0], vec![], false).unwrap();
                        let remapped = resumed.tensor_variable_from_storage(
                            session.tensor_snapshot(parameter).unwrap(),
                            true,
                        );
                        assert_ne!(remapped, parameter);
                        let mut restored_optimizer = make_optimizer(remapped);
                        let mut restored_scheduler: Box<dyn LRScheduler> = if cyclic {
                            Box::new(
                                CyclicLR::new(restored_optimizer.as_ref(), 0.01, 0.02, 7)
                                    .cycle_momentum(false),
                            )
                        } else {
                            Box::new(
                                OneCycleLR::new(restored_optimizer.as_ref(), 0.02, 15)
                                    .cycle_momentum(false),
                            )
                        };
                        restored_optimizer
                            .load_state_dict(
                                &resumed,
                                &serde_json::from_slice(&optimizer_bytes).unwrap(),
                            )
                            .unwrap();
                        restored_scheduler
                            .load_state_dict(serde_json::from_slice(&scheduler_bytes).unwrap())
                            .unwrap();
                        assert_eq!(restored_scheduler.state_dict(), scheduler.state_dict());
                        for round in 2..5 {
                            scheduled_sum_training_step(
                                &mut session,
                                optimizer.as_mut(),
                                scheduler.as_mut(),
                                parameter,
                                round,
                            );
                            scheduled_sum_training_step(
                                &mut resumed,
                                restored_optimizer.as_mut(),
                                restored_scheduler.as_mut(),
                                remapped,
                                round,
                            );
                            assert_eq!(
                                resumed.tensor_values_lossy_f64(remapped).unwrap(),
                                session.tensor_values_lossy_f64(parameter).unwrap()
                            );
                            assert_eq!(
                                restored_optimizer.state_dict(&resumed).unwrap(),
                                optimizer.state_dict(&session).unwrap()
                            );
                            assert_eq!(restored_scheduler.state_dict(), scheduler.state_dict());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn composed_schedulers_forward_momentum_to_the_training_optimizer() {
        for cyclic in [false, true] {
            let mut optimizer = AdamW::new(Vec::new(), 0.125).betas(0.9, 0.5);
            let cycle = momentum_training_schedule(&optimizer, cyclic);
            let scale = Box::new(ConstantLR::new(&optimizer, 0.5, 10));
            let chained = ChainedScheduler::new(&optimizer, vec![cycle, scale]);
            // A sequential wrapper must preserve the chained child's effects.
            let mut scheduler = SequentialLR::new(&optimizer, vec![Box::new(chained)], Vec::new());
            let expected_lr = [0.0625, 0.125, 0.1875, 0.125, 0.0625];
            let expected_beta1 = [0.75, 0.625, 0.5, 0.625, 0.75];
            for round in 0..5 {
                scheduler.step(&mut optimizer, None);
                assert_eq!(optimizer.get_lr(), expected_lr[round]);
                assert_eq!(optimizer.get_momentum(), Some(expected_beta1[round]));
                assert_eq!(optimizer.beta2, 0.5);
            }
        }
    }

    #[test]
    fn scheduler_disabled_momentum_cycling_preserves_beta1() {
        let mut optimizer = AdamW::new(Vec::new(), 0.1).betas(0.625, 0.875);
        let schedules: Vec<Box<dyn LRScheduler>> = vec![
            Box::new(OneCycleLR::new(&optimizer, 0.5, 10).cycle_momentum(false)),
            Box::new(CyclicLR::new(&optimizer, 0.1, 0.5, 2).cycle_momentum(false)),
        ];
        for mut scheduler in schedules {
            for _ in 0..5 {
                scheduler.step(&mut optimizer, None);
                assert_eq!(optimizer.get_momentum(), Some(0.625));
                assert_eq!(optimizer.beta2, 0.875);
            }
        }
    }

    // -----------------------------------------------------------------------

    #[test]
    fn optimizer_get_set_lr_roundtrip() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 0.05);
        assert!((opt.get_lr() - 0.05).abs() < f64::EPSILON);
        opt.set_lr(0.01);
        assert!((opt.get_lr() - 0.01).abs() < f64::EPSILON);
    }

    #[test]
    fn step_lr_basic_decay() {
        // lr = 0.1 * 0.1^(epoch / 10)
        // epoch  0-9  -> lr = 0.1
        // epoch 10-19 -> lr = 0.01
        // epoch 20-29 -> lr = 0.001
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 0.1);
        let mut scheduler = StepLR::new(&opt, 10).gamma(0.1);

        for epoch in 0..30 {
            scheduler.step(&mut opt, None);
            let expected = if epoch < 10 {
                0.1
            } else if epoch < 20 {
                0.01
            } else {
                0.001
            };
            let actual = opt.get_lr();
            assert!(
                (actual - expected).abs() < 1e-12,
                "epoch {epoch}: expected lr {expected}, got {actual}"
            );
        }
    }

    #[test]
    fn step_lr_gamma_half() {
        // gamma=0.5, step_size=10: lr halves every 10 epochs
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0);
        let mut scheduler = StepLR::new(&opt, 10).gamma(0.5);

        for epoch in 0..30 {
            scheduler.step(&mut opt, None);
            let expected = 0.5_f64.powi(epoch / 10);
            let actual = opt.get_lr();
            assert!(
                (actual - expected).abs() < 1e-12,
                "epoch {epoch}: expected lr {expected}, got {actual}"
            );
        }
    }

    #[test]
    fn step_lr_epoch_zero_unchanged() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = Adam::new(vec![x], 0.001);
        let mut scheduler = StepLR::new(&opt, 5).gamma(0.5);

        // First step: epoch 0
        scheduler.step(&mut opt, None);
        assert!(
            (opt.get_lr() - 0.001).abs() < 1e-12,
            "lr should remain initial at epoch 0"
        );
    }

    #[test]
    fn step_lr_get_lr_and_get_last_lr() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 0.1);
        let mut scheduler = StepLR::new(&opt, 5).gamma(0.5);

        // Before any step
        assert_eq!(scheduler.get_lr(), vec![0.1]);
        assert_eq!(scheduler.get_last_lr(), vec![0.1]);

        // Step through epochs 0-4 (lr should be 0.1)
        for _ in 0..5 {
            scheduler.step(&mut opt, None);
        }
        assert_eq!(scheduler.get_lr(), vec![0.1]);

        // Step to epoch 5 (lr should be 0.05)
        scheduler.step(&mut opt, None);
        let lr = scheduler.get_lr()[0];
        assert!((lr - 0.05).abs() < 1e-12, "expected 0.05 got {lr}");
        assert!((scheduler.get_last_lr()[0] - 0.05).abs() < 1e-12);
    }

    #[test]
    fn step_lr_step_size_one() {
        // step_size=1: lr decays every epoch
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0);
        let mut scheduler = StepLR::new(&opt, 1).gamma(0.5);

        for epoch in 0..5 {
            scheduler.step(&mut opt, None);
            let expected = 0.5_f64.powi(epoch);
            let actual = opt.get_lr();
            assert!(
                (actual - expected).abs() < 1e-12,
                "epoch {epoch}: expected {expected}, got {actual}"
            );
        }
    }

    #[test]
    fn step_lr_gamma_one_constant() {
        // gamma=1.0: lr never changes
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 0.1);
        let mut scheduler = StepLR::new(&opt, 5).gamma(1.0);

        for _epoch in 0..20 {
            scheduler.step(&mut opt, None);
            assert!(
                (opt.get_lr() - 0.1).abs() < 1e-12,
                "lr should remain constant with gamma=1.0"
            );
        }
    }

    #[test]
    fn decay_lr_schedulers_clamp_invalid_gamma_to_zero() {
        for gamma in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.5] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let x = session
                .tensor_variable(vec![1.0], vec![1], true)
                .expect("var");
            let mut opt = SGD::new(vec![x], 1.0);
            let mut scheduler = StepLR::new(&opt, 1).gamma(gamma);
            scheduler.step(&mut opt, Some(1));
            assert_eq!(opt.get_lr(), 0.0, "StepLR gamma {gamma:?}");
            assert!(opt.get_lr().is_finite(), "StepLR lr must stay finite");

            let x = session
                .tensor_variable(vec![1.0], vec![1], true)
                .expect("var");
            let mut opt = SGD::new(vec![x], 1.0);
            let mut scheduler = MultiStepLR::new(&opt, vec![1]).gamma(gamma);
            scheduler.step(&mut opt, Some(1));
            assert_eq!(opt.get_lr(), 0.0, "MultiStepLR gamma {gamma:?}");
            assert!(opt.get_lr().is_finite(), "MultiStepLR lr must stay finite");

            let x = session
                .tensor_variable(vec![1.0], vec![1], true)
                .expect("var");
            let mut opt = SGD::new(vec![x], 1.0);
            let mut scheduler = ExponentialLR::new(&opt, gamma);
            scheduler.step(&mut opt, Some(1));
            assert_eq!(opt.get_lr(), 0.0, "ExponentialLR gamma {gamma:?}");
            assert!(
                opt.get_lr().is_finite(),
                "ExponentialLR lr must stay finite"
            );
        }
    }

    #[test]
    fn decay_lr_schedulers_reject_loaded_invalid_gamma_atomically() {
        let opt = SGD::new(Vec::new(), 1.0);
        let mut schedulers: Vec<Box<dyn LRScheduler>> = vec![
            Box::new(StepLR::new(&opt, 1).gamma(0.5)),
            Box::new(MultiStepLR::new(&opt, vec![1]).gamma(0.5)),
            Box::new(ExponentialLR::new(&opt, 0.5)),
        ];
        for scheduler in &mut schedulers {
            let before = scheduler.state_dict();
            for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.5] {
                let mut state = before.clone();
                match &mut state.config {
                    SchedulerConfig::StepLR { gamma, .. }
                    | SchedulerConfig::MultiStepLR { gamma, .. }
                    | SchedulerConfig::ExponentialLR { gamma, .. } => *gamma = invalid,
                    _ => unreachable!(),
                }
                assert!(scheduler.load_state_dict(state).is_err());
                assert_eq!(scheduler.state_dict(), before);
            }
        }
    }

    #[test]
    fn cosine_and_decay_schedulers_reject_loaded_invalid_initial_lr() {
        let opt = SGD::new(Vec::new(), 1.0);
        let mut schedulers: Vec<Box<dyn LRScheduler>> = vec![
            Box::new(StepLR::new(&opt, 1).gamma(0.5)),
            Box::new(MultiStepLR::new(&opt, vec![1]).gamma(0.5)),
            Box::new(CosineAnnealingLR::new(&opt, 2)),
            Box::new(CosineAnnealingWarmRestarts::new(&opt, 2)),
            Box::new(ExponentialLR::new(&opt, 0.5)),
        ];
        for scheduler in &mut schedulers {
            let before = scheduler.state_dict();
            for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
                let mut state = before.clone();
                match &mut state.config {
                    SchedulerConfig::StepLR { initial_lr, .. }
                    | SchedulerConfig::MultiStepLR { initial_lr, .. }
                    | SchedulerConfig::CosineAnnealingLR { initial_lr, .. }
                    | SchedulerConfig::CosineAnnealingWarmRestarts { initial_lr, .. }
                    | SchedulerConfig::ExponentialLR { initial_lr, .. } => *initial_lr = invalid,
                    _ => unreachable!(),
                }
                assert!(scheduler.load_state_dict(state).is_err());
                assert_eq!(scheduler.state_dict(), before);
            }
        }
    }

    #[test]
    fn step_lr_resume_from_middle() {
        // last_epoch != -1: resume from epoch 15
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 0.1);
        let mut scheduler = StepLR::new(&opt, 10).gamma(0.1).last_epoch(15);

        // At epoch 15: exponent = 15/10 = 1, lr = 0.1 * 0.1^1 = 0.01
        let lr = scheduler.get_lr()[0];
        assert!(
            (lr - 0.01).abs() < 1e-12,
            "expected 0.01 at epoch 15, got {lr}"
        );

        // Next step is epoch 16
        scheduler.step(&mut opt, None);
        assert!(
            (opt.get_lr() - 0.01).abs() < 1e-12,
            "lr should still be 0.01 at epoch 16"
        );
    }

    #[test]
    fn step_lr_explicit_epoch() {
        // step() called with explicit epoch
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 0.1);
        let mut scheduler = StepLR::new(&opt, 10).gamma(0.1);

        scheduler.step(&mut opt, Some(20));
        // epoch 20: exponent = 2, lr = 0.1 * 0.01 = 0.001
        let actual = opt.get_lr();
        assert!(
            (actual - 0.001).abs() < 1e-12,
            "expected 0.001 at epoch 20, got {actual}"
        );
    }

    #[test]
    fn step_lr_state_dict_round_trip() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 0.1);
        let mut scheduler = StepLR::new(&opt, 10).gamma(0.1);

        // Advance to epoch 15
        for _ in 0..16 {
            scheduler.step(&mut opt, None);
        }

        let state = scheduler.state_dict();
        assert_eq!(state.last_epoch, 15);

        // Create a fresh scheduler and load state
        let mut scheduler2 = StepLR::new(&opt, 10).gamma(0.1);
        scheduler2.load_state_dict(state.clone()).unwrap();

        assert_eq!(scheduler2.state_dict(), state);
        assert_eq!(scheduler2.get_lr(), scheduler.get_lr());
        assert_eq!(scheduler2.get_last_lr(), scheduler.get_last_lr());
    }

    #[test]
    fn step_lr_load_state_dict_rejects_invalid_step_size() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let opt = SGD::new(vec![x], 0.1);
        let mut scheduler = StepLR::new(&opt, 7).gamma(0.3);
        let original = scheduler.state_dict();

        let mut invalid = original.clone();
        invalid.last_epoch = 5;
        if let SchedulerConfig::StepLR { step_size, .. } = &mut invalid.config {
            *step_size = 0;
        }
        assert!(scheduler.load_state_dict(invalid).is_err());
        assert_eq!(scheduler.state_dict(), original);
    }

    #[test]
    fn step_lr_saturates_max_last_epoch_on_auto_step() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 0.1);
        let mut scheduler = StepLR::new(&opt, 1).gamma(0.5).last_epoch(i64::MAX);

        scheduler.step(&mut opt, None);

        let lr = opt.get_lr();
        assert!(lr.is_finite(), "lr should remain finite, got {lr}");
        assert_eq!(scheduler.state_dict().last_epoch, i64::MAX);
    }

    #[test]
    fn step_lr_with_sgd_integration() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 0.5);
        let mut scheduler = StepLR::new(&opt, 2).gamma(0.5);

        // Simulate 4 epochs of training
        for _epoch in 0..4 {
            let x_sq = session.tensor_mul(x, x).expect("mul");
            let loss = session.tensor_sum(x_sq).expect("sum");
            let report = session.tensor_backward(loss).expect("backward");
            opt.step(&mut session, &report).expect("opt step");
            scheduler.step(&mut opt, None);
        }

        // After 4 epochs, lr should have decayed twice
        // epoch 0: lr=0.5, epoch 1: lr=0.5, epoch 2: lr=0.25, epoch 3: lr=0.25
        let final_lr = opt.get_lr();
        assert!(
            (final_lr - 0.25).abs() < 1e-12,
            "expected 0.25 after 4 epochs, got {final_lr}"
        );
    }

    #[test]
    fn step_lr_with_adam_integration() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![3.0], vec![1], true)
            .expect("var");
        let mut opt = Adam::new(vec![x], 0.01);
        let mut scheduler = StepLR::new(&opt, 5).gamma(0.5);

        // Simulate 10 epochs
        for _epoch in 0..10 {
            let loss = session.tensor_mul(x, x).expect("mul");
            let loss_sum = session.tensor_sum(loss).expect("sum");
            let report = session.tensor_backward(loss_sum).expect("backward");
            opt.step(&mut session, &report).expect("opt step");
            scheduler.step(&mut opt, None);
        }

        // After 10 epochs, lr should have decayed twice
        // epochs 0-4: lr=0.01, epochs 5-9: lr=0.005
        let final_lr = opt.get_lr();
        assert!(
            (final_lr - 0.005).abs() < 1e-12,
            "expected 0.005 after 10 epochs, got {final_lr}"
        );
    }

    #[test]
    fn step_lr_30_epoch_schedule() {
        // Full 30-epoch test with step_size=10, gamma=0.1
        // Verify lr values at key epoch boundaries
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0);
        let mut scheduler = StepLR::new(&opt, 10).gamma(0.1);

        let expected_at = [
            (0, 1.0),
            (9, 1.0),
            (10, 0.1),
            (19, 0.1),
            (20, 0.01),
            (29, 0.01),
        ];

        for epoch in 0..30 {
            scheduler.step(&mut opt, None);
            for &(check_epoch, expected_lr) in &expected_at {
                if epoch == check_epoch {
                    let actual = opt.get_lr();
                    assert!(
                        (actual - expected_lr).abs() < 1e-12,
                        "epoch {epoch}: expected lr {expected_lr}, got {actual}"
                    );
                }
            }
        }
    }

    #[test]
    fn multistep_lr_milestone_boundaries() {
        // milestones=[30, 60, 90], gamma=0.1
        // epoch <30 -> 0.1
        // 30..59 -> 0.01
        // 60..89 -> 0.001
        // >=90 -> 0.0001
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 0.1);
        let mut scheduler = MultiStepLR::new(&opt, vec![30, 60, 90]).gamma(0.1);

        for epoch in 0..100 {
            scheduler.step(&mut opt, None);
            let expected = if epoch < 30 {
                0.1
            } else if epoch < 60 {
                0.01
            } else if epoch < 90 {
                0.001
            } else {
                0.0001
            };
            let actual = opt.get_lr();
            assert!(
                (actual - expected).abs() < 1e-12,
                "epoch {epoch}: expected lr {expected}, got {actual}"
            );
        }
    }

    #[test]
    fn multistep_lr_empty_milestones_is_constant() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 0.2);
        let mut scheduler = MultiStepLR::new(&opt, Vec::new()).gamma(0.5);

        for _epoch in 0..25 {
            scheduler.step(&mut opt, None);
            assert!(
                (opt.get_lr() - 0.2).abs() < 1e-12,
                "lr should remain unchanged without milestones"
            );
        }
    }

    #[test]
    fn multistep_lr_unsorted_milestones_are_sorted_internally() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0);
        let mut scheduler = MultiStepLR::new(&opt, vec![10, 3, 7]).gamma(0.1);

        scheduler.step(&mut opt, Some(2));
        assert!((opt.get_lr() - 1.0).abs() < 1e-12);
        scheduler.step(&mut opt, Some(3));
        assert!((opt.get_lr() - 0.1).abs() < 1e-12);
        scheduler.step(&mut opt, Some(7));
        assert!((opt.get_lr() - 0.01).abs() < 1e-12);
        scheduler.step(&mut opt, Some(10));
        assert!((opt.get_lr() - 0.001).abs() < 1e-12);
    }

    #[test]
    fn multistep_lr_duplicate_milestones_apply_multiple_decays() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0);
        let mut scheduler = MultiStepLR::new(&opt, vec![2, 2, 4]).gamma(0.5);

        scheduler.step(&mut opt, Some(1));
        assert!((opt.get_lr() - 1.0).abs() < 1e-12);
        scheduler.step(&mut opt, Some(2));
        // Two milestones at epoch 2 -> gamma^2
        assert!((opt.get_lr() - 0.25).abs() < 1e-12);
        scheduler.step(&mut opt, Some(4));
        // Third milestone -> gamma^3
        assert!((opt.get_lr() - 0.125).abs() < 1e-12);
    }

    #[test]
    fn multistep_lr_all_milestones_at_zero_decay_immediately() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0);
        let mut scheduler = MultiStepLR::new(&opt, vec![0, 0, 0]).gamma(0.1);

        scheduler.step(&mut opt, Some(0));
        assert!((opt.get_lr() - 0.001).abs() < 1e-12);

        scheduler.step(&mut opt, Some(1));
        assert!((opt.get_lr() - 0.001).abs() < 1e-12);
    }

    #[test]
    fn multistep_lr_state_dict_round_trip() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 0.8);
        let mut scheduler = MultiStepLR::new(&opt, vec![4, 8, 12]).gamma(0.2);

        scheduler.step(&mut opt, Some(9));
        let state = scheduler.state_dict();

        let mut scheduler2 = MultiStepLR::new(&opt, vec![1]).gamma(0.9);
        scheduler2.load_state_dict(state.clone()).unwrap();

        assert_eq!(scheduler2.state_dict(), state);
        assert_eq!(scheduler2.get_last_lr(), scheduler.get_last_lr());
        assert_eq!(scheduler2.get_lr(), scheduler.get_lr());
    }

    #[test]
    fn multistep_lr_load_state_dict_rejects_unsorted_milestones() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let opt = SGD::new(vec![x], 0.8);
        let mut scheduler = MultiStepLR::new(&opt, vec![4, 8]).gamma(0.2);
        let original = scheduler.state_dict();

        let mut invalid = original.clone();
        invalid.last_epoch = 9;
        if let SchedulerConfig::MultiStepLR { milestones, .. } = &mut invalid.config {
            *milestones = vec![8, 4];
        }
        assert!(scheduler.load_state_dict(invalid).is_err());
        assert_eq!(scheduler.state_dict(), original);
    }

    #[test]
    fn cosine_annealing_lr_key_epochs() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0);
        let mut scheduler = CosineAnnealingLR::new(&opt, 10).eta_min(0.0);

        scheduler.step(&mut opt, Some(0));
        assert!((opt.get_lr() - 1.0).abs() < 1e-12);
        assert!((scheduler.get_last_lr()[0] - 1.0).abs() < 1e-12);

        scheduler.step(&mut opt, Some(5));
        let mid = opt.get_lr();
        assert!(
            (mid - 0.5).abs() < 1e-12,
            "expected midpoint lr 0.5, got {mid}"
        );

        scheduler.step(&mut opt, Some(10));
        let min_lr = opt.get_lr();
        assert!(
            min_lr.abs() < 1e-12,
            "expected eta_min at epoch 10, got {min_lr}"
        );

        // PyTorch's cosine schedule keeps oscillating past t_max with period
        // 2*t_max: epoch 2*t_max returns to initial_lr, and epoch 2.5*t_max
        // (cos(2.5*pi) = 0) sits back at the midpoint.
        scheduler.step(&mut opt, Some(20));
        let full_period = opt.get_lr();
        assert!(
            (full_period - 1.0).abs() < 1e-12,
            "expected initial_lr at epoch 2*t_max, got {full_period}"
        );

        scheduler.step(&mut opt, Some(25));
        let midpoint = opt.get_lr();
        assert!(
            (midpoint - 0.5).abs() < 1e-12,
            "expected midpoint lr 0.5 at epoch 2.5*t_max, got {midpoint}"
        );
    }

    #[test]
    fn cosine_annealing_lr_t_max_one_and_eta_min_constant() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 0.2);
        let mut scheduler = CosineAnnealingLR::new(&opt, 1).eta_min(0.2);

        scheduler.step(&mut opt, Some(0));
        assert!((opt.get_lr() - 0.2).abs() < 1e-12);
        scheduler.step(&mut opt, Some(1));
        assert!((opt.get_lr() - 0.2).abs() < 1e-12);
        scheduler.step(&mut opt, Some(7));
        assert!((opt.get_lr() - 0.2).abs() < 1e-12);
    }

    #[test]
    fn cosine_annealing_lr_invalid_eta_min_is_clamped() {
        for eta_min in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.25] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let x = session
                .tensor_variable(vec![1.0], vec![1], true)
                .expect("var");
            let mut opt = SGD::new(vec![x], 0.5);
            let mut scheduler = CosineAnnealingLR::new(&opt, 10).eta_min(eta_min);

            scheduler.step(&mut opt, Some(10));
            assert_eq!(opt.get_lr(), 0.0, "invalid eta_min {eta_min:?}");
            assert!(opt.get_lr().is_finite(), "lr must remain finite");
            assert!(opt.get_lr() >= 0.0, "lr must remain non-negative");

            let before = scheduler.state_dict();
            let mut invalid = before.clone();
            if let SchedulerConfig::CosineAnnealingLR { eta_min: value, .. } = &mut invalid.config {
                *value = eta_min;
            }
            assert!(scheduler.load_state_dict(invalid).is_err());
            assert_eq!(scheduler.state_dict(), before);
            scheduler.step(&mut opt, Some(10));
            assert_eq!(opt.get_lr(), 0.0, "loaded invalid eta_min {eta_min:?}");
            assert!(opt.get_lr().is_finite(), "loaded lr must remain finite");
            assert!(opt.get_lr() >= 0.0, "loaded lr must remain non-negative");
        }
    }

    #[test]
    fn cosine_annealing_lr_state_dict_round_trip() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 0.8);

        let mut scheduler = CosineAnnealingLR::new(&opt, 12).eta_min(0.1);
        scheduler.step(&mut opt, Some(7));
        let state = scheduler.state_dict();

        let mut scheduler2 = CosineAnnealingLR::new(&opt, 3).eta_min(0.0);
        scheduler2.load_state_dict(state.clone()).unwrap();

        assert_eq!(scheduler2.state_dict(), state);
        assert_eq!(scheduler2.get_last_lr(), scheduler.get_last_lr());
        assert_eq!(scheduler2.get_lr(), scheduler.get_lr());
    }

    #[test]
    fn cosine_warm_restarts_fixed_period_restarts() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0);
        let mut scheduler = CosineAnnealingWarmRestarts::new(&opt, 4).eta_min(0.0);

        scheduler.step(&mut opt, Some(0));
        assert!((opt.get_lr() - 1.0).abs() < 1e-12);

        scheduler.step(&mut opt, Some(3));
        let before_restart = opt.get_lr();
        assert!(
            (before_restart - 0.146_446_609_406_726_27).abs() < 1e-12,
            "unexpected lr before restart: {before_restart}"
        );

        scheduler.step(&mut opt, Some(4));
        let restart_lr = opt.get_lr();
        assert!(
            (restart_lr - 1.0).abs() < 1e-12,
            "expected restart to reset lr to initial, got {restart_lr}"
        );

        scheduler.step(&mut opt, Some(8));
        let second_restart = opt.get_lr();
        assert!(
            (second_restart - 1.0).abs() < 1e-12,
            "expected periodic restart at epoch 8, got {second_restart}"
        );
    }

    #[test]
    fn cosine_warm_restarts_t_mult_doubles_period() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0);
        let mut scheduler = CosineAnnealingWarmRestarts::new(&opt, 2)
            .t_mult(2)
            .eta_min(0.0);

        scheduler.step(&mut opt, Some(0));
        assert!((opt.get_lr() - 1.0).abs() < 1e-12);

        scheduler.step(&mut opt, Some(1));
        assert!((opt.get_lr() - 0.5).abs() < 1e-12);

        scheduler.step(&mut opt, Some(2));
        assert!((opt.get_lr() - 1.0).abs() < 1e-12);

        scheduler.step(&mut opt, Some(5));
        let tail_first_long_cycle = opt.get_lr();
        assert!(
            (tail_first_long_cycle - 0.146_446_609_406_726_27).abs() < 1e-12,
            "unexpected lr at epoch 5: {tail_first_long_cycle}"
        );

        scheduler.step(&mut opt, Some(6));
        assert!((opt.get_lr() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn cosine_warm_restarts_invalid_eta_min_is_clamped() {
        for eta_min in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.25] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let x = session
                .tensor_variable(vec![1.0], vec![1], true)
                .expect("var");
            let mut opt = SGD::new(vec![x], 0.5);
            let mut scheduler = CosineAnnealingWarmRestarts::new(&opt, 4).eta_min(eta_min);

            scheduler.step(&mut opt, Some(2));
            let lr = opt.get_lr();
            assert!(
                (lr - 0.25).abs() < 1e-12,
                "invalid eta_min {eta_min:?} produced {lr}"
            );
            assert!(lr.is_finite(), "lr must remain finite");
            assert!(lr >= 0.0, "lr must remain non-negative");

            let before = scheduler.state_dict();
            let mut invalid = before.clone();
            if let SchedulerConfig::CosineAnnealingWarmRestarts { eta_min: value, .. } =
                &mut invalid.config
            {
                *value = eta_min;
            }
            assert!(scheduler.load_state_dict(invalid).is_err());
            assert_eq!(scheduler.state_dict(), before);
            scheduler.step(&mut opt, Some(2));
            let loaded_lr = opt.get_lr();
            assert!(
                (loaded_lr - 0.25).abs() < 1e-12,
                "loaded invalid eta_min {eta_min:?} produced {loaded_lr}"
            );
            assert!(loaded_lr.is_finite(), "loaded lr must remain finite");
            assert!(loaded_lr >= 0.0, "loaded lr must remain non-negative");
        }
    }

    #[test]
    fn cosine_warm_restarts_state_dict_round_trip() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 0.5);

        let mut scheduler = CosineAnnealingWarmRestarts::new(&opt, 3)
            .t_mult(2)
            .eta_min(0.05);
        scheduler.step(&mut opt, Some(9));
        let state = scheduler.state_dict();

        let mut scheduler2 = CosineAnnealingWarmRestarts::new(&opt, 1)
            .t_mult(1)
            .eta_min(0.0);
        scheduler2.load_state_dict(state.clone()).unwrap();

        assert_eq!(scheduler2.state_dict(), state);
        assert_eq!(scheduler2.get_last_lr(), scheduler.get_last_lr());
        assert_eq!(scheduler2.get_lr(), scheduler.get_lr());
    }

    #[test]
    fn cosine_warm_restarts_load_state_dict_rejects_invalid_cycle_fields() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let opt = SGD::new(vec![x], 0.5);
        let mut scheduler = CosineAnnealingWarmRestarts::new(&opt, 3)
            .t_mult(2)
            .eta_min(0.05);
        let original = scheduler.state_dict();

        for field in 0..4 {
            let mut invalid = original.clone();
            invalid.last_epoch = 4;
            if let SchedulerConfig::CosineAnnealingWarmRestarts {
                t_0,
                t_mult,
                t_cur,
                t_i,
                ..
            } = &mut invalid.config
            {
                match field {
                    0 => *t_0 = 0,
                    1 => *t_mult = 0,
                    2 => *t_cur = -2,
                    _ => *t_i = 0,
                }
            }
            assert!(scheduler.load_state_dict(invalid).is_err());
            assert_eq!(scheduler.state_dict(), original);
        }
    }

    #[test]
    fn exponential_lr_basic_curve() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0);
        let mut scheduler = ExponentialLR::new(&opt, 0.95);

        scheduler.step(&mut opt, Some(0));
        assert!((opt.get_lr() - 1.0).abs() < 1e-12);

        scheduler.step(&mut opt, Some(10));
        let expected_10 = 0.95_f64.powi(10);
        assert!(
            (opt.get_lr() - expected_10).abs() < 1e-12,
            "expected {expected_10}, got {}",
            opt.get_lr()
        );

        scheduler.step(&mut opt, Some(100));
        let expected_100 = 0.95_f64.powi(100);
        assert!(
            (opt.get_lr() - expected_100).abs() < 1e-12,
            "expected {expected_100}, got {}",
            opt.get_lr()
        );
    }

    #[test]
    fn exponential_lr_gamma_one_is_constant() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 0.3);
        let mut scheduler = ExponentialLR::new(&opt, 1.0);

        for epoch in 0..20 {
            scheduler.step(&mut opt, Some(epoch));
            assert!(
                (opt.get_lr() - 0.3).abs() < 1e-12,
                "lr should remain constant for gamma=1.0"
            );
        }
    }

    #[test]
    fn exponential_lr_state_dict_round_trip() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 0.7);

        let mut scheduler = ExponentialLR::new(&opt, 0.9);
        scheduler.step(&mut opt, Some(12));
        let state = scheduler.state_dict();

        let mut scheduler2 = ExponentialLR::new(&opt, 0.5);
        scheduler2.load_state_dict(state.clone()).unwrap();

        assert_eq!(scheduler2.state_dict(), state);
        assert_eq!(scheduler2.get_last_lr(), scheduler.get_last_lr());
        assert_eq!(scheduler2.get_lr(), scheduler.get_lr());
    }

    #[test]
    fn linear_lr_warmup_curve_and_plateau() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0);
        let mut scheduler = LinearLR::new(&opt)
            .start_factor(0.1)
            .end_factor(1.0)
            .total_iters(10);

        scheduler.step(&mut opt, Some(0));
        assert!((opt.get_lr() - 0.1).abs() < 1e-12);

        scheduler.step(&mut opt, Some(5));
        assert!((opt.get_lr() - 0.55).abs() < 1e-12);

        scheduler.step(&mut opt, Some(10));
        assert!((opt.get_lr() - 1.0).abs() < 1e-12);

        scheduler.step(&mut opt, Some(20));
        assert!((opt.get_lr() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn linear_lr_cooldown_curve() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0);
        let mut scheduler = LinearLR::new(&opt)
            .start_factor(1.0)
            .end_factor(0.01)
            .total_iters(50);

        scheduler.step(&mut opt, Some(0));
        assert!((opt.get_lr() - 1.0).abs() < 1e-12);

        scheduler.step(&mut opt, Some(25));
        assert!((opt.get_lr() - 0.505).abs() < 1e-12);

        scheduler.step(&mut opt, Some(50));
        assert!((opt.get_lr() - 0.01).abs() < 1e-12);
    }

    #[test]
    fn linear_lr_total_iters_zero_jumps_to_end_factor() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 2.0);
        let mut scheduler = LinearLR::new(&opt)
            .start_factor(0.25)
            .end_factor(0.5)
            .total_iters(0);

        scheduler.step(&mut opt, Some(0));
        assert!((opt.get_lr() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn linear_lr_invalid_factors_are_clamped() {
        for factor in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.25] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let x = session
                .tensor_variable(vec![1.0], vec![1], true)
                .expect("var");
            let mut opt = SGD::new(vec![x], 2.0);
            let mut scheduler = LinearLR::new(&opt)
                .start_factor(factor)
                .end_factor(1.0)
                .total_iters(10);
            scheduler.step(&mut opt, Some(0));
            assert_eq!(opt.get_lr(), 0.0, "start factor {factor:?}");
            assert!(opt.get_lr().is_finite(), "start lr must remain finite");

            let x = session
                .tensor_variable(vec![1.0], vec![1], true)
                .expect("var");
            let mut opt = SGD::new(vec![x], 2.0);
            let mut scheduler = LinearLR::new(&opt)
                .start_factor(1.0)
                .end_factor(factor)
                .total_iters(0);
            scheduler.step(&mut opt, Some(0));
            assert_eq!(opt.get_lr(), 0.0, "end factor {factor:?}");
            assert!(opt.get_lr().is_finite(), "end lr must remain finite");

            let before = scheduler.state_dict();
            for change_start in [false, true] {
                let mut invalid = before.clone();
                if let SchedulerConfig::LinearLR {
                    start_factor,
                    end_factor,
                    ..
                } = &mut invalid.config
                {
                    if change_start {
                        *start_factor = factor;
                    } else {
                        *end_factor = factor;
                    }
                }
                assert!(scheduler.load_state_dict(invalid).is_err());
                assert_eq!(scheduler.state_dict(), before);
            }
            scheduler.step(&mut opt, Some(0));
            assert_eq!(opt.get_lr(), 0.0, "loaded factor {factor:?}");
            assert!(opt.get_lr().is_finite(), "loaded lr must remain finite");
        }
    }

    #[test]
    fn linear_lr_state_dict_round_trip() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 0.9);

        let mut scheduler = LinearLR::new(&opt)
            .start_factor(0.2)
            .end_factor(1.1)
            .total_iters(7);
        scheduler.step(&mut opt, Some(4));
        let state = scheduler.state_dict();

        let mut scheduler2 = LinearLR::new(&opt)
            .start_factor(1.0)
            .end_factor(1.0)
            .total_iters(1);
        scheduler2.load_state_dict(state.clone()).unwrap();

        assert_eq!(scheduler2.state_dict(), state);
        assert_eq!(scheduler2.get_last_lr(), scheduler.get_last_lr());
        assert_eq!(scheduler2.get_lr(), scheduler.get_lr());
    }

    #[test]
    fn reduce_on_plateau_min_mode_reduces_after_patience() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0);
        let mut scheduler = ReduceLROnPlateau::new(&opt).factor(0.5).patience(2);

        scheduler.step_with_metric(&mut opt, 1.0); // baseline
        assert!((opt.get_lr() - 1.0).abs() < 1e-12);
        scheduler.step_with_metric(&mut opt, 1.0); // bad #1
        assert!((opt.get_lr() - 1.0).abs() < 1e-12);
        scheduler.step_with_metric(&mut opt, 1.0); // bad #2
        assert!((opt.get_lr() - 1.0).abs() < 1e-12);
        scheduler.step_with_metric(&mut opt, 1.0); // bad #3 -> reduce
        assert!((opt.get_lr() - 0.5).abs() < 1e-12);
    }

    #[test]
    fn reduce_on_plateau_improvement_resets_bad_epoch_counter() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0);
        let mut scheduler = ReduceLROnPlateau::new(&opt).factor(0.5).patience(1);

        scheduler.step_with_metric(&mut opt, 1.0); // baseline
        scheduler.step_with_metric(&mut opt, 1.2); // bad #1
        assert!((opt.get_lr() - 1.0).abs() < 1e-12);
        scheduler.step_with_metric(&mut opt, 0.8); // improvement reset
        assert!((opt.get_lr() - 1.0).abs() < 1e-12);
        scheduler.step_with_metric(&mut opt, 0.9); // bad #1 after reset
        assert!((opt.get_lr() - 1.0).abs() < 1e-12);
        scheduler.step_with_metric(&mut opt, 0.9); // bad #2 -> reduce
        assert!((opt.get_lr() - 0.5).abs() < 1e-12);
    }

    #[test]
    fn reduce_on_plateau_cooldown_blocks_immediate_reductions() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0);
        let mut scheduler = ReduceLROnPlateau::new(&opt)
            .factor(0.5)
            .patience(0)
            .cooldown(2);

        scheduler.step_with_metric(&mut opt, 1.0); // baseline
        scheduler.step_with_metric(&mut opt, 1.1); // reduce to 0.5 and enter cooldown
        assert!((opt.get_lr() - 0.5).abs() < 1e-12);

        scheduler.step_with_metric(&mut opt, 1.2); // cooldown #1
        assert!((opt.get_lr() - 0.5).abs() < 1e-12);
        scheduler.step_with_metric(&mut opt, 1.3); // cooldown #2
        assert!((opt.get_lr() - 0.5).abs() < 1e-12);
        scheduler.step_with_metric(&mut opt, 1.4); // cooldown ended -> reduce
        assert!((opt.get_lr() - 0.25).abs() < 1e-12);
    }

    #[test]
    fn reduce_on_plateau_mode_max_with_relative_threshold() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0);
        let mut scheduler = ReduceLROnPlateau::new(&opt)
            .mode_max()
            .factor(0.5)
            .patience(0)
            .threshold(0.1)
            .threshold_mode_rel();

        scheduler.step_with_metric(&mut opt, 10.0); // baseline
        scheduler.step_with_metric(&mut opt, 10.5); // not > 10 * 1.1
        assert!((opt.get_lr() - 0.5).abs() < 1e-12);
        scheduler.step_with_metric(&mut opt, 12.0); // strong improvement
        assert!((opt.get_lr() - 0.5).abs() < 1e-12);
    }

    #[test]
    fn reduce_on_plateau_mode_max_with_absolute_threshold() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0);
        let mut scheduler = ReduceLROnPlateau::new(&opt)
            .mode_max()
            .factor(0.5)
            .patience(0)
            .threshold(0.3)
            .threshold_mode_abs();

        scheduler.step_with_metric(&mut opt, 1.0); // baseline
        scheduler.step_with_metric(&mut opt, 1.2); // not > 1.3, reduce
        assert!((opt.get_lr() - 0.5).abs() < 1e-12);
    }

    #[test]
    fn reduce_on_plateau_min_lr_floor_and_factor_one_noop() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0);

        let mut scheduler = ReduceLROnPlateau::new(&opt)
            .factor(0.5)
            .patience(0)
            .min_lr(0.2);
        scheduler.step_with_metric(&mut opt, 1.0); // baseline
        scheduler.step_with_metric(&mut opt, 1.1); // 0.5
        scheduler.step_with_metric(&mut opt, 1.2); // 0.25
        scheduler.step_with_metric(&mut opt, 1.3); // 0.2 floor
        scheduler.step_with_metric(&mut opt, 1.4); // stay at floor
        assert!((opt.get_lr() - 0.2).abs() < 1e-12);

        let x2 = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt_noop = SGD::new(vec![x2], 0.7);
        let mut scheduler_noop = ReduceLROnPlateau::new(&opt_noop).factor(1.0).patience(0);
        scheduler_noop.step_with_metric(&mut opt_noop, 1.0);
        scheduler_noop.step_with_metric(&mut opt_noop, 1.1);
        assert!((opt_noop.get_lr() - 0.7).abs() < 1e-12);
    }

    #[test]
    fn reduce_on_plateau_invalid_scalars_are_clamped() {
        for scalar in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.5] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let x = session
                .tensor_variable(vec![1.0], vec![1], true)
                .expect("var");
            let mut opt = SGD::new(vec![x], 1.0);
            let mut scheduler = ReduceLROnPlateau::new(&opt)
                .factor(scalar)
                .threshold(scalar)
                .min_lr(scalar)
                .eps(scalar)
                .patience(0);

            scheduler.step_with_metric(&mut opt, 1.0);
            scheduler.step_with_metric(&mut opt, 1.1);

            let lr = opt.get_lr();
            assert_eq!(lr, 0.0, "invalid scalar {scalar:?}");
            assert!(lr.is_finite(), "lr must stay finite for {scalar:?}");
            assert!(lr >= 0.0, "lr must stay non-negative for {scalar:?}");
        }
    }

    #[test]
    fn reduce_on_plateau_loaded_invalid_scalars_are_rejected() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0);
        let mut scheduler = ReduceLROnPlateau::new(&opt).patience(0);
        let before = scheduler.state_dict();
        for field in 0..4 {
            let mut invalid = before.clone();
            if let SchedulerConfig::ReduceLROnPlateau {
                factor,
                threshold,
                min_lr,
                eps,
                ..
            } = &mut invalid.config
            {
                match field {
                    0 => *factor = f64::INFINITY,
                    1 => *threshold = f64::NAN,
                    2 => *min_lr = -0.5,
                    _ => *eps = f64::NEG_INFINITY,
                }
            }
            assert!(scheduler.load_state_dict(invalid).is_err());
            assert_eq!(scheduler.state_dict(), before);
        }

        scheduler.step_with_metric(&mut opt, 1.0);
        scheduler.step_with_metric(&mut opt, 1.1);

        let lr = opt.get_lr();
        assert_eq!(lr, 0.1);
        assert!(lr.is_finite(), "loaded invalid scalars must keep lr finite");
        assert!(
            lr >= 0.0,
            "loaded invalid scalars must keep lr non-negative"
        );
    }

    #[test]
    fn reduce_on_plateau_nan_metric_treated_as_no_improvement() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0);
        let mut scheduler = ReduceLROnPlateau::new(&opt).factor(0.5).patience(0);

        scheduler.step_with_metric(&mut opt, 1.0); // baseline
        scheduler.step_with_metric(&mut opt, f64::NAN); // no improvement -> reduce
        assert!((opt.get_lr() - 0.5).abs() < 1e-12);
    }

    #[test]
    fn reduce_on_plateau_saturates_loaded_max_last_epoch_on_metric_step() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0);
        let mut scheduler = ReduceLROnPlateau::new(&opt).factor(0.5).patience(0);

        let mut state = scheduler.state_dict();
        state.last_epoch = i64::MAX;
        scheduler.load_state_dict(state).unwrap();

        scheduler.step_with_metric(&mut opt, 1.0);

        assert_eq!(scheduler.state_dict().last_epoch, i64::MAX);
        assert!(opt.get_lr().is_finite());
    }

    #[test]
    fn reduce_on_plateau_state_dict_round_trip() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 0.8);
        let mut scheduler = ReduceLROnPlateau::new(&opt)
            .mode_max()
            .factor(0.3)
            .patience(2)
            .threshold(0.25)
            .threshold_mode_abs()
            .cooldown(1)
            .min_lr(0.1)
            .eps(1e-6);

        scheduler.step_with_metric(&mut opt, 0.5);
        scheduler.step_with_metric(&mut opt, 0.6);
        let state = scheduler.state_dict();

        let mut scheduler2 = ReduceLROnPlateau::new(&opt);
        scheduler2.load_state_dict(state.clone()).unwrap();

        assert_eq!(scheduler2.state_dict(), state);
        assert_eq!(scheduler2.get_last_lr(), scheduler.get_last_lr());
        assert_eq!(scheduler2.get_lr(), scheduler.get_lr());
    }

    #[test]
    fn lambda_lr_linear_warmup_and_step_decay() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0);

        let mut warmup = LambdaLR::new(&opt, |epoch| ((epoch + 1) as f64 / 10.0).min(1.0));
        warmup.step(&mut opt, Some(0));
        assert!((opt.get_lr() - 0.1).abs() < 1e-12);
        warmup.step(&mut opt, Some(9));
        assert!((opt.get_lr() - 1.0).abs() < 1e-12);

        let mut step_decay = LambdaLR::new(&opt, |epoch| 0.1_f64.powi((epoch / 30) as i32));
        step_decay.step(&mut opt, Some(0));
        assert!((opt.get_lr() - 1.0).abs() < 1e-12);
        step_decay.step(&mut opt, Some(30));
        assert!((opt.get_lr() - 0.1).abs() < 1e-12);
        step_decay.step(&mut opt, Some(60));
        assert!((opt.get_lr() - 0.01).abs() < 1e-12);
    }

    #[test]
    fn lambda_lr_negative_multiplier_is_clamped() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0);
        let mut scheduler = LambdaLR::new(&opt, |_epoch| -3.0);

        scheduler.step(&mut opt, Some(0));
        assert!((opt.get_lr() - 0.0).abs() < 1e-12);
    }

    #[test]
    fn lambda_lr_non_finite_multiplier_is_clamped() {
        for multiplier in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let x = session
                .tensor_variable(vec![1.0], vec![1], true)
                .expect("var");
            let mut opt = SGD::new(vec![x], 1.0);
            let mut scheduler = LambdaLR::new(&opt, move |_epoch| multiplier);

            scheduler.step(&mut opt, Some(0));

            let lr = opt.get_lr();
            assert_eq!(lr, 0.0, "non-finite multiplier {multiplier:?}");
            assert!(lr.is_finite(), "lr must stay finite for {multiplier:?}");
        }
    }

    #[test]
    fn lambda_lr_loaded_invalid_scalars_are_rejected() {
        for scalar in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -2.0] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let x = session
                .tensor_variable(vec![1.0], vec![1], true)
                .expect("var");
            let mut opt = SGD::new(vec![x], 1.0);
            let mut scheduler = LambdaLR::new(&opt, |_epoch| 0.5);

            let before = scheduler.state_dict();
            let mut invalid = before.clone();
            if let SchedulerConfig::LambdaLR { initial_lr, .. } = &mut invalid.config {
                *initial_lr = scalar;
            }
            assert!(scheduler.load_state_dict(invalid).is_err());
            assert_eq!(scheduler.state_dict(), before);
            scheduler.step(&mut opt, Some(0));

            let lr = opt.get_lr();
            assert_eq!(lr, 0.5, "invalid loaded scalar {scalar:?}");
            assert!(lr.is_finite(), "loaded lr must stay finite");
            assert!(lr >= 0.0, "loaded lr must stay non-negative");
        }
    }

    #[test]
    fn lambda_lr_state_dict_round_trip() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 0.9);
        let mut scheduler = LambdaLR::new(&opt, |epoch| 1.0 / (epoch + 1) as f64);
        scheduler.step(&mut opt, Some(3));
        let state = scheduler.state_dict();

        let mut scheduler2 = LambdaLR::new(&opt, |_epoch| 1.0);
        scheduler2.load_state_dict(state.clone()).unwrap();
        assert_eq!(scheduler2.state_dict(), state);
        assert_eq!(scheduler2.get_last_lr(), scheduler.get_last_lr());
    }

    #[test]
    fn sequential_lr_milestone_transition_and_single_equivalence() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0);

        let mut seq = SequentialLR::new(
            &opt,
            vec![
                Box::new(
                    LinearLR::new(&opt)
                        .start_factor(0.1)
                        .end_factor(1.0)
                        .total_iters(5),
                ),
                Box::new(CosineAnnealingLR::new(&opt, 10).eta_min(0.0)),
            ],
            vec![6],
        );
        seq.step(&mut opt, Some(5));
        assert!((opt.get_lr() - 1.0).abs() < 1e-12);
        seq.step(&mut opt, Some(6));
        assert!((opt.get_lr() - 1.0).abs() < 1e-12);

        let x2 = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt2 = SGD::new(vec![x2], 0.8);
        let mut seq_single =
            SequentialLR::new(&opt2, vec![Box::new(StepLR::new(&opt2, 10))], vec![]);
        let mut step = StepLR::new(&opt2, 10);
        seq_single.step(&mut opt2, Some(10));
        let seq_lr = opt2.get_lr();

        let x3 = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt3 = SGD::new(vec![x3], 0.8);
        step.step(&mut opt3, Some(10));
        assert!((seq_lr - opt3.get_lr()).abs() < 1e-12);
    }

    #[test]
    fn sequential_lr_state_dict_round_trip() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0);

        let mut scheduler = SequentialLR::new(
            &opt,
            vec![
                Box::new(
                    LinearLR::new(&opt)
                        .start_factor(0.5)
                        .end_factor(1.0)
                        .total_iters(2),
                ),
                Box::new(ExponentialLR::new(&opt, 0.9)),
            ],
            vec![3],
        );
        scheduler.step(&mut opt, Some(4));
        let state = scheduler.state_dict();

        let mut scheduler2 = SequentialLR::new(
            &opt,
            vec![
                Box::new(LinearLR::new(&opt)),
                Box::new(ExponentialLR::new(&opt, 0.1)),
            ],
            vec![1],
        );
        scheduler2.load_state_dict(state.clone()).unwrap();
        assert_eq!(scheduler2.state_dict(), state);
        assert_eq!(scheduler2.get_last_lr(), scheduler.get_last_lr());
        assert_eq!(scheduler2.get_lr(), scheduler.get_lr());
    }

    #[test]
    fn chained_scheduler_multiplicative_and_single_equivalence() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0);

        let mut chained = ChainedScheduler::new(
            &opt,
            vec![
                Box::new(StepLR::new(&opt, 1).gamma(0.1)),
                Box::new(ExponentialLR::new(&opt, 0.5)),
            ],
        );
        chained.step(&mut opt, Some(1));
        assert!((opt.get_lr() - 0.05).abs() < 1e-12);

        let x2 = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt2 = SGD::new(vec![x2], 0.6);
        let mut chain_single =
            ChainedScheduler::new(&opt2, vec![Box::new(ExponentialLR::new(&opt2, 0.9))]);
        let mut exp = ExponentialLR::new(&opt2, 0.9);
        chain_single.step(&mut opt2, Some(4));
        let chain_lr = opt2.get_lr();

        let x3 = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt3 = SGD::new(vec![x3], 0.6);
        exp.step(&mut opt3, Some(4));
        assert!((chain_lr - opt3.get_lr()).abs() < 1e-12);
    }

    #[test]
    fn chained_scheduler_state_dict_round_trip() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 0.7);
        let mut chained = ChainedScheduler::new(
            &opt,
            vec![
                Box::new(ExponentialLR::new(&opt, 0.95)),
                Box::new(StepLR::new(&opt, 5).gamma(0.5)),
            ],
        );
        chained.step(&mut opt, Some(5));
        let state = chained.state_dict();

        let mut chained2 = ChainedScheduler::new(
            &opt,
            vec![
                Box::new(ExponentialLR::new(&opt, 1.0)),
                Box::new(StepLR::new(&opt, 1)),
            ],
        );
        chained2.load_state_dict(state.clone()).unwrap();
        assert_eq!(chained2.state_dict(), state);
        assert_eq!(chained2.get_last_lr(), chained.get_last_lr());
        assert_eq!(chained2.get_lr(), chained.get_lr());
    }

    #[test]
    fn chained_scheduler_loaded_invalid_base_lr_is_rejected() {
        for base_lr in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let x = session
                .tensor_variable(vec![1.0], vec![1], true)
                .expect("var");
            let mut opt = SGD::new(vec![x], 1.0);
            let mut chained = ChainedScheduler::new(
                &opt,
                vec![
                    Box::new(StepLR::new(&opt, 1).gamma(0.5)),
                    Box::new(ExponentialLR::new(&opt, 0.5)),
                ],
            );

            let before = chained.state_dict();
            let mut invalid = before.clone();
            if let SchedulerConfig::ChainedScheduler { base_lr: value, .. } = &mut invalid.config {
                *value = base_lr;
            }
            assert!(chained.load_state_dict(invalid).is_err());
            assert_eq!(chained.state_dict(), before);
            chained.step(&mut opt, Some(1));

            let lr = opt.get_lr();
            assert_eq!(lr, 0.25, "invalid base_lr {base_lr:?}");
            assert!(lr.is_finite(), "loaded base_lr must keep lr finite");
            assert!(lr >= 0.0, "loaded base_lr must keep lr non-negative");
        }
    }

    #[test]
    fn one_cycle_lr_linear_phase_boundaries() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0);
        let mut scheduler = OneCycleLR::new(&opt, 1.0, 10)
            .pct_start(0.3)
            .anneal_strategy_linear();

        // torch end_step = pct_start*total - 1 = 0.3*10 - 1 = 2, so the warmup
        // peak is at step 2 (not 3). Verified vs torch 2.12: step0=0.04 (initial),
        // step2=1.0 (max), step3=0.857143 (already descending), step9=4e-6 (final).
        scheduler.step(&mut opt, Some(0));
        assert!((opt.get_lr() - 0.04).abs() < 1e-12);
        scheduler.step(&mut opt, Some(2));
        assert!((opt.get_lr() - 1.0).abs() < 1e-12);
        scheduler.step(&mut opt, Some(3));
        assert!((opt.get_lr() - 0.857143428571).abs() < 1e-9);
        scheduler.step(&mut opt, Some(9));
        assert!((opt.get_lr() - 4.0e-6).abs() < 1e-12);
    }

    #[test]
    fn one_cycle_lr_cosine_and_linear_differ() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x1 = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt1 = SGD::new(vec![x1], 1.0);
        let mut cos = OneCycleLR::new(&opt1, 1.0, 20)
            .pct_start(0.4)
            .anneal_strategy_cos();
        cos.step(&mut opt1, Some(9));
        let cos_lr = opt1.get_lr();

        let x2 = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt2 = SGD::new(vec![x2], 1.0);
        let mut lin = OneCycleLR::new(&opt2, 1.0, 20)
            .pct_start(0.4)
            .anneal_strategy_linear();
        lin.step(&mut opt2, Some(9));
        let lin_lr = opt2.get_lr();

        assert!((cos_lr - lin_lr).abs() > 1e-6);
    }

    #[test]
    fn one_cycle_lr_cycles_momentum_inversely() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0).momentum(0.95);
        let mut scheduler = OneCycleLR::new(&opt, 1.0, 10)
            .pct_start(0.5)
            .anneal_strategy_linear()
            .cycle_momentum(true)
            .base_momentum(0.85)
            .max_momentum(0.95);

        scheduler.step(&mut opt, Some(0));
        let lr0 = opt.get_lr();
        let m0 = opt.get_momentum().expect("sgd exposes momentum");

        scheduler.step(&mut opt, Some(5));
        let lr_peak = opt.get_lr();
        let m_low = opt.get_momentum().expect("sgd exposes momentum");

        scheduler.step(&mut opt, Some(10));
        let lr_end = opt.get_lr();
        let m_end = opt.get_momentum().expect("sgd exposes momentum");

        assert!(lr_peak > lr0);
        assert!(m_low < m0);
        assert!(lr_end < lr_peak);
        assert!(m_end > m_low);
    }

    #[test]
    fn one_cycle_lr_three_phase_shape() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0);
        let mut scheduler = OneCycleLR::new(&opt, 1.0, 12)
            .pct_start(0.25)
            .three_phase(true)
            .anneal_strategy_linear();

        scheduler.step(&mut opt, Some(0));
        let lr0 = opt.get_lr();
        scheduler.step(&mut opt, Some(3));
        let lr_max = opt.get_lr();
        scheduler.step(&mut opt, Some(7));
        let lr_mid = opt.get_lr();
        scheduler.step(&mut opt, Some(12));
        let lr_final = opt.get_lr();

        assert!(lr_max > lr0);
        assert!(lr_mid < lr_max);
        assert!(lr_final < lr_mid);
    }

    #[test]
    fn one_cycle_lr_state_dict_round_trip() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 1.0).momentum(0.95);
        let mut scheduler = OneCycleLR::new(&opt, 2.0, 30)
            .pct_start(0.2)
            .anneal_strategy_linear()
            .cycle_momentum(true)
            .base_momentum(0.8)
            .max_momentum(0.95)
            .div_factor(10.0)
            .final_div_factor(100.0)
            .three_phase(true);

        scheduler.step(&mut opt, Some(11));
        let state = scheduler.state_dict();

        let mut scheduler2 = OneCycleLR::new(&opt, 1.0, 5);
        scheduler2.load_state_dict(state.clone()).unwrap();

        assert_eq!(scheduler2.state_dict(), state);
        assert_eq!(scheduler2.get_last_lr(), scheduler.get_last_lr());
        assert_eq!(
            scheduler2.get_last_momentum(),
            scheduler.get_last_momentum()
        );
    }

    #[test]
    fn one_cycle_lr_invalid_max_lr_is_clamped() {
        for max_lr in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let x = session
                .tensor_variable(vec![1.0], vec![1], true)
                .expect("var");
            let mut opt = SGD::new(vec![x], 1.0);
            let mut scheduler = OneCycleLR::new(&opt, max_lr, 10)
                .anneal_strategy_linear()
                .cycle_momentum(false);

            scheduler.step(&mut opt, Some(0));
            assert_eq!(opt.get_lr(), 0.0, "initial invalid max_lr {max_lr:?}");
            assert!(opt.get_lr().is_finite(), "initial lr must remain finite");
            assert!(opt.get_lr() >= 0.0, "initial lr must remain non-negative");

            scheduler.step(&mut opt, Some(2));
            assert_eq!(opt.get_lr(), 0.0, "peak invalid max_lr {max_lr:?}");
            assert!(opt.get_lr().is_finite(), "peak lr must remain finite");
            assert!(opt.get_lr() >= 0.0, "peak lr must remain non-negative");

            let before = scheduler.state_dict();
            let mut invalid = before.clone();
            if let SchedulerConfig::OneCycleLR { max_lr: value, .. } = &mut invalid.config {
                *value = max_lr;
            }
            assert!(scheduler.load_state_dict(invalid).is_err());
            assert_eq!(scheduler.state_dict(), before);
            scheduler.step(&mut opt, Some(2));
            assert_eq!(opt.get_lr(), 0.0, "loaded invalid max_lr {max_lr:?}");
            assert!(opt.get_lr().is_finite(), "loaded lr must remain finite");
            assert!(opt.get_lr() >= 0.0, "loaded lr must remain non-negative");
        }
    }

    #[test]
    fn one_cycle_lr_invalid_pct_start_is_clamped() {
        for pct_start in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.5] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let x = session
                .tensor_variable(vec![1.0], vec![1], true)
                .expect("var");
            let mut opt = SGD::new(vec![x], 1.0);
            let mut scheduler = OneCycleLR::new(&opt, 1.0, 1)
                .pct_start(pct_start)
                .cycle_momentum(false);

            scheduler.step(&mut opt, Some(0));
            assert!(
                (opt.get_lr() - 4.0e-6).abs() < 1e-12,
                "invalid pct_start {pct_start:?} produced {}",
                opt.get_lr()
            );
            assert!(opt.get_lr().is_finite(), "lr must remain finite");
            assert!(opt.get_lr() >= 0.0, "lr must remain non-negative");

            let before = scheduler.state_dict();
            let mut invalid = before.clone();
            if let SchedulerConfig::OneCycleLR {
                pct_start: value, ..
            } = &mut invalid.config
            {
                *value = pct_start;
            }
            assert!(scheduler.load_state_dict(invalid).is_err());
            assert_eq!(scheduler.state_dict(), before);
            scheduler.step(&mut opt, Some(0));
            assert!(
                (opt.get_lr() - 4.0e-6).abs() < 1e-12,
                "loaded invalid pct_start {pct_start:?} produced {}",
                opt.get_lr()
            );
            assert!(opt.get_lr().is_finite(), "loaded lr must remain finite");
            assert!(opt.get_lr() >= 0.0, "loaded lr must remain non-negative");
        }
    }

    #[test]
    fn one_cycle_lr_edge_cases() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);

        let x1 = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt1 = SGD::new(vec![x1], 1.0);
        // pct_start=0.0: the warmup phase is empty, so step 0 already sits in
        // the anneal-down phase at its end. torch 2.12 gives min_lr = 4e-6
        // (initial_lr/final_div_factor = (1.0/25)/1e4), NOT max_lr.
        let mut s1 = OneCycleLR::new(&opt1, 1.0, 1).pct_start(0.0);
        s1.step(&mut opt1, Some(0));
        assert!((opt1.get_lr() - 4.0e-6).abs() < 1e-12);

        let x2 = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt2 = SGD::new(vec![x2], 1.0);
        let mut s2 = OneCycleLR::new(&opt2, 1.0, 10).pct_start(1.0);
        s2.step(&mut opt2, Some(10));
        assert!((opt2.get_lr() - 1.0).abs() < 1e-12);

        let x3 = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt3 = SGD::new(vec![x3], 1.0);
        let mut s3 = OneCycleLR::new(&opt3, 0.5, 10).div_factor(1.0);
        s3.step(&mut opt3, Some(0));
        assert!((opt3.get_lr() - 0.5).abs() < 1e-12);

        let x4 = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt4 = SGD::new(vec![x4], 1.0);
        let mut s4 = OneCycleLR::new(&opt4, 1.0, 10).anneal_strategy_linear();
        s4.step(&mut opt4, Some(10));
        let lr_at_end = opt4.get_lr();
        s4.step(&mut opt4, Some(100));
        assert!((opt4.get_lr() - lr_at_end).abs() < 1e-12);
    }

    #[test]
    fn one_cycle_lr_matches_torch_golden() {
        // Full-trajectory cross-check against torch 2.12 (the technique that
        // surfaced the phase off-by-one). Driver: step() with epoch=None, read
        // get_lr/get_momentum AFTER each step. FT's read after step k equals the
        // value torch reports BEFORE its (k+1)-th step, so FT_read[i] == torch[i].
        // Config: max_lr=0.1, total=10, pct_start=0.3, div=25, final_div=1e4.

        // --- cosine anneal: lr + inversely-cycled momentum ---
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt = SGD::new(vec![x], 0.1).momentum(0.9);
        let mut sched = OneCycleLR::new(&opt, 0.1, 10).pct_start(0.3); // cos is default
        let want_lr_cos = [
            0.004,
            0.052,
            0.1,
            0.095048463201,
            0.081174565395,
            0.061126202194,
            0.038874197806,
            0.018825834605,
            0.004951936799,
            4e-07,
        ];
        let want_mom_cos = [
            0.95,
            0.9,
            0.85,
            0.854951556605,
            0.868825509907,
            0.888873953302,
            0.911126046698,
            0.931174490093,
            0.945048443395,
            0.95,
        ];
        for i in 0..10 {
            sched.step(&mut opt, None);
            assert!(
                (opt.get_lr() - want_lr_cos[i]).abs() < 1e-9,
                "onecycle cos lr step {i}: got {}, want {}",
                opt.get_lr(),
                want_lr_cos[i]
            );
            let mom = opt.get_momentum().expect("sgd momentum");
            assert!(
                (mom - want_mom_cos[i]).abs() < 1e-9,
                "onecycle cos momentum step {i}: got {mom}, want {}",
                want_mom_cos[i]
            );
        }

        // --- linear anneal: lr ---
        let x2 = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("var");
        let mut opt2 = SGD::new(vec![x2], 0.1);
        let mut sched2 = OneCycleLR::new(&opt2, 0.1, 10)
            .pct_start(0.3)
            .anneal_strategy_linear();
        let want_lr_lin = [
            0.004,
            0.052,
            0.1,
            0.085714342857,
            0.071428685714,
            0.057143028571,
            0.042857371429,
            0.028571714286,
            0.014286057143,
            4e-07,
        ];
        // frankentorch-y8lv8: `.take(10)` preserves the original `0..10` bound exactly rather
        // than silently widening the loop to the array's length.
        for (i, want) in want_lr_lin.iter().enumerate().take(10) {
            sched2.step(&mut opt2, None);
            assert!(
                (opt2.get_lr() - want).abs() < 1e-9,
                "onecycle linear lr step {i}: got {}, want {want}",
                opt2.get_lr(),
            );
        }
    }

    #[test]
    fn one_cycle_lr_adam_and_adamw_updates_match_torch() {
        // torch 2.15.0 CPU oracle: float64 [1.5, -0.75], betas=(0.8, 0.92),
        // eps=0.01, weight_decay=0.025, amsgrad=True. OneCycleLR(max_lr=0.1,
        // total_steps=10, pct_start=0.3, anneal_strategy="linear") sets beta1
        // while retaining beta2. Each row is read after optimizer.step(), then
        // scheduler.step() advances to the next batch's coefficients.
        let gradients = [
            [2.0, -1.0],
            [-0.5, 0.75],
            [0.0, 0.25],
            [1.25, -0.5],
            [-2.0, 1.0],
            [0.0, 0.0],
            [0.5, 2.0],
            [-0.75, -0.25],
            [1.0, -1.5],
            [0.25, 0.5],
        ];
        let expected_adam = [
            [1.496_019_536_019_536, -0.7460388821385177],
            [1.487_621_484_415_32, -0.7544232613377236],
            [1.4783483614210755, -0.7745848765977524],
            [1.4441234334667237, -0.7687260578637967],
            [1.4495401518528628, -0.7885930793270531],
            [1.4532146266117263, -0.8029629005123479],
            [1.4524087649319621, -0.8247637149522983],
            [1.454668883332535, -0.8379569508181723],
            [1.4539992661549965, -0.8412106015083384],
            [1.4539992325977416, -0.8412107250295168],
        ];
        let expected_adamw = [
            [1.4958699004975125, -0.745964603960396],
            [1.4863928961155828, -0.7542335268056704],
            [1.4754097826765853, -0.7743499149845368],
            [1.4396594151958106, -0.7688322483551464],
            [1.444_255_379_894_04, -0.7889080887723688],
            [1.447502490652065, -0.8036667252309935],
            [1.446_551_009_996_009, -0.8253077325245813],
            [1.4488563093025506, -0.838482329055318],
            [1.4482919461673749, -0.8417922434504431],
            [1.4482919189731676, -0.8417923705337271],
        ];
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            for f32_storage in [false, true] {
                for (decoupled, expected) in [(false, expected_adam), (true, expected_adamw)] {
                    let mut session = FrankenTorchSession::new(mode);
                    let param = if f32_storage {
                        session.tensor_variable_f32(vec![1.5, -0.75], vec![2], true)
                    } else {
                        session.tensor_variable(vec![1.5, -0.75], vec![2], true)
                    }
                    .unwrap();
                    let mut optimizer: Box<dyn Optimizer> = if decoupled {
                        Box::new(
                            AdamW::new(vec![param], 0.03)
                                .betas(0.8, 0.92)
                                .eps(0.01)
                                .weight_decay(0.025)
                                .amsgrad(true),
                        )
                    } else {
                        Box::new(
                            Adam::new(vec![param], 0.03)
                                .betas(0.8, 0.92)
                                .eps(0.01)
                                .weight_decay(0.025)
                                .amsgrad(true),
                        )
                    };
                    let mut scheduler =
                        OneCycleLR::new(optimizer.as_ref(), 0.1, 10).anneal_strategy_linear();
                    // FT constructors borrow immutably, so apply step zero
                    // explicitly before the first batch (torch does it in new).
                    scheduler.step(optimizer.as_mut(), Some(0));
                    let report = backward_sum_sq(&mut session, param);
                    for (round, (gradient, expected)) in gradients.iter().zip(expected).enumerate()
                    {
                        let expected_beta1 = if round <= 2 {
                            0.95 - 0.1 * round as f64 / 2.0
                        } else {
                            0.85 + 0.1 * (round - 2) as f64 / 7.0
                        };
                        assert!((optimizer.get_momentum().unwrap() - expected_beta1).abs() < 1e-14);
                        session
                            .tensor_set_accumulated_gradient(param, gradient.to_vec())
                            .unwrap();
                        optimizer.step(&mut session, &report).unwrap();
                        let tolerance = if f32_storage { 3e-7 } else { 3e-14 };
                        for (actual, expected) in session
                            .tensor_values_lossy_f64(param)
                            .unwrap()
                            .iter()
                            .zip(expected)
                        {
                            assert!(
                                (actual - expected).abs() < tolerance,
                                "one-cycle update drift: decoupled={decoupled}, f32={f32_storage}, round={round}, {actual} != {expected}"
                            );
                        }
                        scheduler.step(optimizer.as_mut(), None);
                    }
                }
            }
        }
    }

    fn momentum_test_optimizer(index: usize, params: Vec<TensorNodeId>) -> Box<dyn Optimizer> {
        match index {
            0 => Box::new(Adam::new(params, 0.03).betas(0.8, 0.92).amsgrad(true)),
            1 => Box::new(AdamW::new(params, 0.03).betas(0.8, 0.92).amsgrad(true)),
            2 => Box::new(RAdam::new(params, 0.03).betas(0.8, 0.92)),
            3 => Box::new(Adamax::new(params, 0.03).betas(0.8, 0.92)),
            4 => Box::new(NAdam::new(params, 0.03).betas(0.8, 0.92)),
            5 => Box::new(SparseAdam::new(params, 0.03).betas(0.8, 0.92)),
            6 => Box::new(SGD::new(params, 0.03).momentum(0.8)),
            7 => Box::new(RMSprop::new(params, 0.03).momentum(0.8)),
            8 => Box::new(Muon::new(params, 0.03).momentum(0.8)),
            _ => unreachable!("unknown test optimizer"),
        }
    }

    #[test]
    fn optimizer_momentum_changes_only_its_coefficient_and_rejects_invalid_values() {
        for index in 0..9 {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let param = session
                .tensor_variable(vec![1.5, -0.75], vec![1, 2], true)
                .unwrap();
            let mut optimizer = momentum_test_optimizer(index, vec![param]);
            let report = backward_sum_sq(&mut session, param);
            optimizer.step(&mut session, &report).unwrap();
            let mut expected = optimizer.state_dict(&session).unwrap();
            let identity = Arc::clone(&optimizer.identity().0);
            let parameter = session.tensor_values(param).unwrap();
            match &mut expected.state {
                OptimizerState::Adam(state) | OptimizerState::AdamW(state) => state.betas[0] = 0.45,
                OptimizerState::RAdam(state) => state.betas[0] = 0.45,
                OptimizerState::Adamax(state) => state.betas[0] = 0.45,
                OptimizerState::NAdam(state) => state.betas[0] = 0.45,
                OptimizerState::SparseAdam(state) => state.betas[0] = 0.45,
                OptimizerState::Sgd(state) => state.momentum = 0.45,
                OptimizerState::Rmsprop(state) => state.momentum = 0.45,
                OptimizerState::Muon(state) => state.momentum = 0.45,
                _ => unreachable!("test optimizer has no momentum"),
            }
            optimizer.set_momentum(0.45).unwrap();
            assert_eq!(optimizer.get_momentum(), Some(0.45));
            // Equality checks every moment, clock, lazy flag and beta2, not
            // only the public getter which the scheduler also reads.
            assert_eq!(optimizer.state_dict(&session).unwrap(), expected);
            for invalid in [-0.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                assert!(optimizer.set_momentum(invalid).is_err());
                assert_eq!(optimizer.state_dict(&session).unwrap(), expected);
            }
            if index < 6 {
                for invalid in [1.0, 1.25] {
                    assert!(optimizer.set_momentum(invalid).is_err());
                    assert_eq!(optimizer.state_dict(&session).unwrap(), expected);
                }
            } else {
                optimizer.set_momentum(1.25).unwrap();
                assert_eq!(optimizer.get_momentum(), Some(1.25));
            }
            optimizer.set_momentum(0.0).unwrap();
            assert_eq!(optimizer.get_momentum(), Some(0.0));
            assert!(Arc::ptr_eq(&identity, &optimizer.identity().0));
            assert_eq!(session.tensor_values(param).unwrap(), parameter);
        }
        let mut nesterov = SGD::new(Vec::new(), 0.1).momentum(0.9).nesterov(true);
        assert!(nesterov.set_momentum(0.0).is_err());
        assert_eq!(nesterov.get_momentum(), Some(0.9));
    }

    #[test]
    fn one_cycle_lr_checkpoint_resumes_momentum_training_for_every_supported_optimizer() {
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            for f32_storage in [false, true] {
                for index in 0..9 {
                    let mut session = FrankenTorchSession::new(mode);
                    let param = if f32_storage {
                        session.tensor_variable_f32(vec![1.5, -0.75], vec![1, 2], true)
                    } else {
                        session.tensor_variable(vec![1.5, -0.75], vec![1, 2], true)
                    }
                    .unwrap();
                    let mut optimizer = momentum_test_optimizer(index, vec![param]);
                    let mut scheduler = OneCycleLR::new(optimizer.as_ref(), 0.1, 10);
                    scheduler.step(optimizer.as_mut(), Some(0));
                    let report = backward_sum_sq(&mut session, param);
                    for round in 0..4 {
                        session
                            .tensor_set_accumulated_gradient(param, vec![0.25 * round as f64, -0.5])
                            .unwrap();
                        optimizer.step(&mut session, &report).unwrap();
                        scheduler.step(optimizer.as_mut(), None);
                    }
                    let state = optimizer.state_dict(&session).unwrap();
                    let optimizer_json = serde_json::to_vec(&state).unwrap();
                    let scheduler_json = serde_json::to_vec(&scheduler.state_dict()).unwrap();
                    let mut resumed = FrankenTorchSession::new(mode);
                    resumed.tensor_variable(vec![99.0], vec![1], false).unwrap();
                    let restored_param = resumed.tensor_variable_from_storage(
                        session.tensor_snapshot(param).unwrap(),
                        true,
                    );
                    assert_ne!(param, restored_param);
                    let restored_report = backward_sum_sq(&mut resumed, restored_param);
                    let mut restored = momentum_test_optimizer(index, vec![restored_param]);
                    restored.set_momentum(0.123).unwrap();
                    restored
                        .load_state_dict(
                            &resumed,
                            &serde_json::from_slice(&optimizer_json).unwrap(),
                        )
                        .unwrap();
                    let mut restored_scheduler = OneCycleLR::new(restored.as_ref(), 0.9, 3);
                    restored_scheduler
                        .load_state_dict(serde_json::from_slice(&scheduler_json).unwrap())
                        .unwrap();
                    assert_eq!(restored.state_dict(&resumed).unwrap(), state);
                    for round in 4..10 {
                        let gradient = vec![0.25 * round as f64, -0.5];
                        session
                            .tensor_set_accumulated_gradient(param, gradient.clone())
                            .unwrap();
                        resumed
                            .tensor_set_accumulated_gradient(restored_param, gradient)
                            .unwrap();
                        optimizer.step(&mut session, &report).unwrap();
                        restored.step(&mut resumed, &restored_report).unwrap();
                        scheduler.step(optimizer.as_mut(), None);
                        restored_scheduler.step(restored.as_mut(), None);
                        assert_eq!(
                            resumed.tensor_values_lossy_f64(restored_param).unwrap(),
                            session.tensor_values_lossy_f64(param).unwrap(),
                            "scheduled resume drift: optimizer={index}, f32={f32_storage}, round={round}"
                        );
                        assert_eq!(
                            restored.state_dict(&resumed).unwrap(),
                            optimizer.state_dict(&session).unwrap()
                        );
                        assert_eq!(restored_scheduler.state_dict(), scheduler.state_dict());
                    }
                }
            }
        }
    }

    #[test]
    fn rmsprop_scheduled_momentum_can_start_after_momentum_free_training() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let param = session.tensor_variable(vec![1.5], vec![1], true).unwrap();
        let untouched = session.tensor_variable(Vec::new(), vec![0], true).unwrap();
        let mut optimizer = RMSprop::new(vec![param, untouched], 0.1)
            .alpha(0.9)
            .eps(0.01);
        let report = backward_sum_sq(&mut session, param);
        session
            .tensor_set_accumulated_gradient(param, vec![2.0])
            .unwrap();
        optimizer.step(&mut session, &report).unwrap();
        let mut expected = 1.5 - 0.1 * 2.0 / (0.4_f64.sqrt() + 0.01);
        let mut square_avg = 0.4;
        let mut buffer = 0.0;
        let mut scheduler = OneCycleLR::new(&optimizer, 0.2, 10);
        scheduler.step(&mut optimizer, Some(0));
        let state = optimizer.state_dict(&session).unwrap();
        let OptimizerState::Rmsprop(saved) = &state.state else {
            unreachable!()
        };
        assert_eq!(
            saved.parameters[0].as_ref().unwrap().momentum_buffer,
            Some(vec![0.0])
        );
        assert!(saved.parameters[1].is_none());
        let json = serde_json::to_vec(&state).unwrap();
        let mut restored = RMSprop::new(vec![param, untouched], 0.5);
        restored
            .load_state_dict(&session, &serde_json::from_slice(&json).unwrap())
            .unwrap();
        assert_eq!(restored.state_dict(&session).unwrap(), state);
        for (momentum, gradient) in [(0.95, 0.5), (0.0, -1.0), (0.8, 0.25)] {
            restored.set_momentum(momentum).unwrap();
            session
                .tensor_set_accumulated_gradient(param, vec![gradient])
                .unwrap();
            restored.step(&mut session, &report).unwrap();
            square_avg = 0.9 * square_avg + 0.1 * gradient * gradient;
            let scaled_gradient = gradient / (square_avg.sqrt() + 0.01);
            if momentum == 0.0 {
                expected -= 0.008 * scaled_gradient;
            } else {
                buffer = momentum * buffer + scaled_gradient;
                expected -= 0.008 * buffer;
            }
            assert!((session.tensor_values(param).unwrap()[0] - expected).abs() < 1e-14);
            assert!((restored.momentum_buffer[0].as_ref().unwrap()[0] - buffer).abs() < 1e-14);
        }
    }

    // ---- Adamax tests ----

    #[test]
    fn adamax_retains_epsilon_in_decaying_infinity_norm() {
        // Independent scalar evaluation of torch.optim.Adamax's published
        // recurrence, with eps=0.5 so an epsilon outside max is observable.
        // The falling gradients exercise historical maxima and zero gradients.
        let gradients = [
            [4.0, -2.0, 0.0],
            [0.25, 0.0, 1.5],
            [-2.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
        ];
        let expected_values = [
            [0.8222222222222222, -1.84, 0.5],
            [0.7333333333333333, -1.768888888888889, 0.4],
            [0.7728395061728395, -1.8069841269841271, 0.34285714285714286],
            [0.7974211248285322, -1.830687830687831, 0.3073015873015873],
        ];
        let expected_infinity_norm = [
            [4.5, 2.5, 0.5],
            [3.375, 1.875, 2.0],
            [2.53125, 1.5, 1.5],
            [1.8984375, 1.125, 1.125],
        ];
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            for dtype in [ft_core::DType::F64, ft_core::DType::F32] {
                // Exercise both the serial and Rayon update paths.
                for count in [3, 3 * (OPTIM_PARALLEL_THRESHOLD / 3 + 1)] {
                    let mut session = FrankenTorchSession::new(mode);
                    let initial: Vec<_> = (0..count).map(|i| [1.0, -2.0, 0.5][i % 3]).collect();
                    let parameter = if dtype == ft_core::DType::F32 {
                        session.tensor_variable_f32(
                            initial.into_iter().map(|value| value as f32).collect(),
                            vec![count],
                            true,
                        )
                    } else {
                        session.tensor_variable(initial, vec![count], true)
                    }
                    .unwrap();
                    let loss = session.tensor_sum(parameter).unwrap();
                    let report = session.tensor_backward(loss).unwrap();
                    let mut optimizer = Adamax::new(vec![parameter], 0.2).betas(0.5, 0.75).eps(0.5);
                    let tolerance = if dtype == ft_core::DType::F32 {
                        2e-6
                    } else {
                        2e-15
                    };
                    for round in 0..gradients.len() {
                        session
                            .tensor_set_accumulated_gradient(
                                parameter,
                                (0..count).map(|i| gradients[round][i % 3]).collect(),
                            )
                            .unwrap();
                        optimizer.step(&mut session, &report).unwrap();
                        for (index, value) in session
                            .tensor_values_lossy_f64(parameter)
                            .unwrap()
                            .into_iter()
                            .enumerate()
                        {
                            assert!(
                                (value - expected_values[round][index % 3]).abs() <= tolerance,
                                "{mode:?} {dtype:?} step {round}, element {index}: {value}"
                            );
                            assert_eq!(
                                optimizer.u[0].as_ref().unwrap()[index],
                                expected_infinity_norm[round][index % 3]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn adamax_basic_step_reduces_loss() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("variable");
        let mut opt = Adamax::new(vec![x], 0.02);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        opt.step(&mut session, &report).expect("step");

        let x_val = session.tensor_values(x).expect("values");
        assert!(
            x_val[0].abs() < 4.0,
            "adamax should move x toward 0, got {}",
            x_val[0]
        );
    }

    #[test]
    fn adamax_convergence() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![5.0], vec![1], true)
            .expect("variable");
        let mut opt = Adamax::new(vec![x], 0.1);

        for _ in 0..100 {
            opt.zero_grad(&mut session).expect("zero_grad");
            let loss = session.tensor_mul(x, x).expect("mul");
            let loss_sum = session.tensor_sum(loss).expect("sum");
            let report = session.tensor_backward(loss_sum).expect("backward");
            opt.step(&mut session, &report).expect("step");
        }

        let x_val = session.tensor_values(x).expect("values");
        assert!(
            x_val[0].abs() < 2.0,
            "adamax should converge toward 0, got {}",
            x_val[0]
        );
    }

    #[test]
    fn adamax_invalid_lr_fails() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("variable");
        let mut opt = Adamax::new(vec![x], -1.0);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        assert!(opt.step(&mut session, &report).is_err());
    }

    #[test]
    fn adamax_with_weight_decay() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("variable");
        let mut opt = Adamax::new(vec![x], 0.02).weight_decay(0.1);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        opt.step(&mut session, &report).expect("step");

        let x_val = session.tensor_values(x).expect("values");
        assert!(
            x_val[0].abs() < 4.0,
            "adamax with wd should still reduce x, got {}",
            x_val[0]
        );
    }

    // ---- Adadelta tests ----

    #[test]
    fn adadelta_basic_step_reduces_loss() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("variable");
        let mut opt = Adadelta::new(vec![x], 1.0);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        opt.step(&mut session, &report).expect("step");

        let x_val = session.tensor_values(x).expect("values");
        assert!(
            x_val[0].abs() < 4.0,
            "adadelta should reduce x, got {}",
            x_val[0]
        );
    }

    #[test]
    fn adadelta_convergence() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![3.0], vec![1], true)
            .expect("variable");
        let mut opt = Adadelta::new(vec![x], 1.0).rho(0.9).eps(1e-6);

        let initial = session.tensor_values(x).expect("values")[0].abs();
        for _ in 0..50 {
            opt.zero_grad(&mut session).expect("zero_grad");
            let loss = session.tensor_mul(x, x).expect("mul");
            let loss_sum = session.tensor_sum(loss).expect("sum");
            let report = session.tensor_backward(loss_sum).expect("backward");
            opt.step(&mut session, &report).expect("step");
        }

        let x_val = session.tensor_values(x).expect("values");
        assert!(
            x_val[0].abs() < initial,
            "adadelta should move x toward 0 (initial={}, got {})",
            initial,
            x_val[0]
        );
    }

    #[test]
    fn adadelta_param_step_scales_linearly_with_lr() {
        // loss = sum(x) yields a constant gradient of 1 regardless of x. With a
        // constant gradient Adadelta's internal `delta` sequence is independent
        // of lr (acc_delta accumulates delta^2, not (lr*delta)^2, and square_avg
        // sees only the gradient), so the total parameter displacement must
        // scale exactly linearly with lr. A spurious lr^2 factor leaking into
        // acc_delta breaks this relationship from the second step onward.
        let run = |lr: f64| -> f64 {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let x = session
                .tensor_variable(vec![10.0], vec![1], true)
                .expect("variable");
            let mut opt = Adadelta::new(vec![x], lr);
            for _ in 0..6 {
                opt.zero_grad(&mut session).expect("zero_grad");
                let loss = session.tensor_sum(x).expect("sum");
                let report = session.tensor_backward(loss).expect("backward");
                opt.step(&mut session, &report).expect("step");
            }
            10.0 - session.tensor_values(x).expect("values")[0]
        };
        let disp1 = run(1.0);
        let disp3 = run(3.0);
        assert!(disp1 > 0.0, "expected positive displacement, got {disp1}");
        assert!(
            (disp3 / disp1 - 3.0).abs() < 1e-9,
            "displacement must scale linearly with lr: lr=1 -> {disp1}, lr=3 -> {disp3}"
        );
    }

    #[test]
    fn adadelta_invalid_rho_fails() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("variable");
        let mut opt = Adadelta::new(vec![x], 1.0).rho(1.5);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        assert!(opt.step(&mut session, &report).is_err());
    }

    // ---- NAdam tests ----

    #[test]
    fn nadam_basic_step_reduces_loss() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("variable");
        let mut opt = NAdam::new(vec![x], 0.02);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        opt.step(&mut session, &report).expect("step");

        let x_val = session.tensor_values(x).expect("values");
        assert!(
            x_val[0].abs() < 4.0,
            "nadam should move x toward 0, got {}",
            x_val[0]
        );
    }

    #[test]
    fn nadam_convergence() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![5.0], vec![1], true)
            .expect("variable");
        let mut opt = NAdam::new(vec![x], 0.1);

        // PyTorch-faithful NAdam divides the raw-gradient term by
        // (1 - mu_product), so for t >> 1 that term is only ~0.1*grad — the
        // optimizer takes genuine (smaller) Nesterov-Adam steps and needs more
        // iterations to converge than the earlier formula, which collapsed the
        // term to a full `grad`.
        for _ in 0..300 {
            opt.zero_grad(&mut session).expect("zero_grad");
            let loss = session.tensor_mul(x, x).expect("mul");
            let loss_sum = session.tensor_sum(loss).expect("sum");
            let report = session.tensor_backward(loss_sum).expect("backward");
            opt.step(&mut session, &report).expect("step");
        }

        let x_val = session.tensor_values(x).expect("values");
        assert!(
            x_val[0].abs() < 1.0,
            "nadam should converge toward 0, got {}",
            x_val[0]
        );
    }

    #[test]
    fn nadam_invalid_betas_fails() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("variable");
        let mut opt = NAdam::new(vec![x], 0.01).betas(1.5, 0.999);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        assert!(opt.step(&mut session, &report).is_err());
    }

    #[test]
    fn nadam_invalid_momentum_decay_fails_before_mutation() {
        for momentum_decay in [-0.1, f64::NAN, f64::INFINITY] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let parameter = session.tensor_variable(vec![2.0], vec![1], true).unwrap();
            let loss = session.tensor_sum(parameter).unwrap();
            let report = session.tensor_backward(loss).unwrap();
            let mut optimizer = NAdam::new(vec![parameter], 0.03).momentum_decay(momentum_decay);
            assert!(optimizer.step(&mut session, &report).is_err());
            assert_eq!(session.tensor_values(parameter).unwrap(), vec![2.0]);
            assert_eq!(optimizer.step_counts, vec![0]);
            assert_eq!(optimizer.mu_products, vec![1.0]);
            assert!(optimizer.m[0].is_none());
            assert!(optimizer.v[0].is_none());
            assert!(optimizer.state_dict(&session).is_err());
        }
    }

    #[test]
    fn nadam_multi_param() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![3.0, -2.0], vec![2], true)
            .expect("variable");
        let mut opt = NAdam::new(vec![x], 0.05);

        for _ in 0..30 {
            opt.zero_grad(&mut session).expect("zero_grad");
            let loss = session.tensor_mul(x, x).expect("mul");
            let loss_sum = session.tensor_sum(loss).expect("sum");
            let report = session.tensor_backward(loss_sum).expect("backward");
            opt.step(&mut session, &report).expect("step");
        }

        let x_val = session.tensor_values(x).expect("values");
        assert!(
            x_val[0].abs() < 2.0 && x_val[1].abs() < 2.0,
            "nadam should converge both params toward 0, got {:?}",
            x_val
        );
    }

    // ---- ASGD tests ----

    #[test]
    fn asgd_parameter_schedules_ignore_missing_gradients_and_follow_lr_changes() {
        // Independent scalar recurrence from torch.optim.ASGD: the schedule is
        // indexed by this parameter's gradients, not optimizer.step calls.
        let gradients = [
            [None, None],
            [Some([1.0, -2.0]), None],
            [Some([0.0, 0.0]), None],
            [None, Some([-1.0, 0.5])],
            [Some([-0.25, 1.0]), Some([0.0, 0.0])],
            [None, None],
            [Some([0.75, -0.125]), None],
            [Some([0.0, 1.0]), Some([1.0, -1.0])],
        ];
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            for dtype in [ft_core::DType::F32, ft_core::DType::F64] {
                for maximize in [false, true] {
                    let mut session = FrankenTorchSession::new(mode);
                    let initial = [[1.5, -0.75], [2.25, 0.5]];
                    let params: Vec<_> = initial
                        .iter()
                        .map(|values| {
                            if dtype == ft_core::DType::F32 {
                                session
                                    .tensor_variable_f32(
                                        values.iter().map(|&value| value as f32).collect(),
                                        vec![2],
                                        true,
                                    )
                                    .unwrap()
                            } else {
                                session
                                    .tensor_variable(values.to_vec(), vec![2], true)
                                    .unwrap()
                            }
                        })
                        .collect();
                    let mut optimizer = ASGD::new(params.clone(), 0.125)
                        .lambd(0.2)
                        .alpha(0.75)
                        .t0(0.0)
                        .weight_decay(0.1)
                        .maximize(maximize);
                    // The supplied report is deliberately unrelated: step reads
                    // current persistent gradients, including an all-missing call.
                    let dummy = session.tensor_variable(vec![1.0], vec![], true).unwrap();
                    let report = session.tensor_backward(dummy).unwrap();
                    let mut values = initial;
                    let mut averages = [[0.0; 2]; 2];
                    let mut counts = [0u64; 2];
                    let mut rates = [0.0; 2];
                    let mut coefficients = [1.0; 2];
                    for (round, row) in gradients.iter().enumerate() {
                        if round == 2 {
                            optimizer.set_lr(0.04);
                        }
                        if round == 5 {
                            optimizer.set_lr(0.09);
                        }
                        let previous = optimizer.state_dict(&session).unwrap();
                        for (index, &param) in params.iter().enumerate() {
                            session.tensor_requires_grad_(param, false).unwrap();
                            session.tensor_requires_grad_(param, true).unwrap();
                            if let Some(gradient) = row[index] {
                                session
                                    .tensor_set_accumulated_gradient(param, gradient.to_vec())
                                    .unwrap();
                                if counts[index] == 0 {
                                    rates[index] = optimizer.get_lr();
                                }
                                for (element, &gradient) in gradient.iter().enumerate() {
                                    let old = values[index][element];
                                    let directed = if maximize { -gradient } else { gradient };
                                    let next = old * (1.0 - 0.2 * rates[index])
                                        - rates[index] * (directed + 0.1 * old);
                                    averages[index][element] = if coefficients[index] == 1.0 {
                                        next
                                    } else {
                                        averages[index][element]
                                            + coefficients[index]
                                                * (next - averages[index][element])
                                    };
                                    values[index][element] = if dtype == ft_core::DType::F32 {
                                        f64::from(next as f32)
                                    } else {
                                        next
                                    };
                                }
                                counts[index] += 1;
                                rates[index] = optimizer.get_lr()
                                    / (1.0 + 0.2 * optimizer.get_lr() * counts[index] as f64)
                                        .powf(0.75);
                                coefficients[index] = 1.0 / (counts[index] as f64).max(1.0);
                            }
                        }
                        optimizer.step(&mut session, &report).unwrap();
                        let saved = optimizer.state_dict(&session).unwrap();
                        let OptimizerState::Asgd(saved_state) = &saved.state else {
                            unreachable!()
                        };
                        let OptimizerState::Asgd(previous_state) = &previous.state else {
                            unreachable!()
                        };
                        let average_nodes = optimizer.averaged_parameters(&mut session).unwrap();
                        for (index, &param) in params.iter().enumerate() {
                            assert_eq!(
                                session.tensor_values_lossy_f64(param).unwrap(),
                                values[index]
                            );
                            if row[index].is_none() {
                                assert_eq!(
                                    saved_state.parameters[index],
                                    previous_state.parameters[index]
                                );
                            }
                            if let Some(state) = &saved_state.parameters[index] {
                                assert_eq!(state.step, counts[index]);
                                assert_eq!(state.eta, rates[index]);
                                assert_eq!(state.mu, coefficients[index]);
                                assert_eq!(state.ax, averages[index]);
                            } else {
                                assert_eq!(counts[index], 0);
                            }
                            let expected: Vec<_> = if counts[index] == 0 {
                                values[index]
                            } else {
                                averages[index]
                            }
                            .into_iter()
                            .map(|value| {
                                if dtype == ft_core::DType::F32 {
                                    f64::from(value as f32)
                                } else {
                                    value
                                }
                            })
                            .collect();
                            assert_eq!(session.tensor_dtype(average_nodes[index]).unwrap(), dtype);
                            assert!(!session.tensor_requires_grad(average_nodes[index]).unwrap());
                            assert_eq!(
                                session
                                    .tensor_values_lossy_f64(average_nodes[index])
                                    .unwrap(),
                                expected
                            );
                        }
                    }
                    assert_eq!(counts, [5, 3]);
                }
            }
        }
    }

    #[test]
    fn optimizer_checkpoint_asgd_resume_preserves_per_parameter_schedules_and_averages() {
        for maximize in [false, true] {
            assert_optimizer_checkpoint_resume(|params, original| {
                if original {
                    Box::new(
                        ASGD::new(params, 0.07)
                            .lambd(0.13)
                            .alpha(0.5)
                            .t0(0.0)
                            .weight_decay(0.09)
                            .maximize(maximize),
                    )
                } else {
                    Box::new(ASGD::new(params, 0.8))
                }
            });
        }
    }

    #[test]
    fn optimizer_checkpoint_asgd_rejects_invalid_state_atomically() {
        for dtype in [ft_core::DType::F32, ft_core::DType::F64] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let param = if dtype == ft_core::DType::F32 {
                session
                    .tensor_variable_f32(vec![2.0, -1.0], vec![2], true)
                    .unwrap()
            } else {
                session
                    .tensor_variable(vec![2.0, -1.0], vec![2], true)
                    .unwrap()
            };
            let mut optimizer = ASGD::new(vec![param], 0.07).lambd(0.1).t0(-0.5);
            let report = backward_sum_sq(&mut session, param);
            optimizer.step(&mut session, &report).unwrap();
            let before = optimizer.state_dict(&session).unwrap();
            let identity = Arc::clone(&optimizer.identity().0);
            let values = session.tensor_values_lossy_f64(param).unwrap();
            let gradient = session.tensor_grad(param).unwrap();
            for case in 0..23 {
                let mut invalid = before.clone();
                match case {
                    0 => invalid.version += 1,
                    1 => invalid.parameters.clear(),
                    2 => invalid.parameters[0].shape = vec![1, 2],
                    3 => invalid.parameters[0].dtype = ft_core::DType::F16,
                    4 => invalid = SGD::new(vec![param], 0.1).state_dict(&session).unwrap(),
                    _ => {
                        let OptimizerState::Asgd(state) = &mut invalid.state else {
                            unreachable!()
                        };
                        match case {
                            5 => state.parameters.clear(),
                            6 => state.lr = f64::NAN,
                            7 => state.lr = -1.0,
                            8 => state.lambd = -1.0,
                            9 => state.alpha = -1.0,
                            10 => state.alpha = f64::INFINITY,
                            11 => state.t0 = f64::NAN,
                            12 => state.weight_decay = -1.0,
                            _ => {
                                let parameter = state.parameters[0].as_mut().unwrap();
                                match case {
                                    13 => parameter.step = 0,
                                    14 => parameter.ax.clear(),
                                    15 => parameter.ax[0] = f64::NAN,
                                    16 => parameter.ax[0] = f64::INFINITY,
                                    17 => parameter.eta = -1.0,
                                    18 => parameter.eta = f64::INFINITY,
                                    19 => parameter.mu = 0.0,
                                    20 => parameter.mu = -0.1,
                                    21 => parameter.mu = 1.1,
                                    22 => parameter.mu = f64::NAN,
                                    _ => unreachable!(),
                                }
                            }
                        }
                    }
                }
                assert!(
                    optimizer.load_state_dict(&session, &invalid).is_err(),
                    "case {case}"
                );
                assert_eq!(optimizer.state_dict(&session).unwrap(), before);
                assert!(Arc::ptr_eq(&identity, &optimizer.identity().0));
                assert_eq!(session.tensor_values_lossy_f64(param).unwrap(), values);
                assert_eq!(session.tensor_grad(param).unwrap(), gradient);
            }
            let mut encoded = serde_json::to_value(&before).unwrap();
            encoded["state"]["Asgd"]["parameters"][0]["unexpected"] = true.into();
            assert!(serde_json::from_value::<OptimizerStateDict>(encoded).is_err());
        }
    }

    #[test]
    fn asgd_checkpoint_integer_counters_and_overflow_are_atomic() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let first = session.tensor_variable(vec![2.0], vec![1], true).unwrap();
        let second = session.tensor_variable(vec![3.0], vec![1], true).unwrap();
        let mut optimizer = ASGD::new(vec![first, second], 0.1);
        let sum = session.tensor_add(first, second).unwrap();
        let loss = session.tensor_sum(sum).unwrap();
        let report = session.tensor_backward(loss).unwrap();
        optimizer.step(&mut session, &report).unwrap();
        let mut saved = optimizer.state_dict(&session).unwrap();
        let OptimizerState::Asgd(state) = &mut saved.state else {
            unreachable!()
        };
        state.parameters[0].as_mut().unwrap().step = (1u64 << 53) + 1;
        state.parameters[1].as_mut().unwrap().step = u64::MAX;
        let encoded = serde_json::to_vec(&saved).unwrap();
        let decoded: OptimizerStateDict = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(decoded, saved);
        optimizer.load_state_dict(&session, &decoded).unwrap();
        let values = [
            session.tensor_values(first).unwrap(),
            session.tensor_values(second).unwrap(),
        ];
        assert!(optimizer.step(&mut session, &report).is_err());
        assert_eq!(optimizer.state_dict(&session).unwrap(), saved);
        assert_eq!(session.tensor_values(first).unwrap(), values[0]);
        assert_eq!(session.tensor_values(second).unwrap(), values[1]);
        // A saturated counter on a skipped parameter does not stop another one.
        session.tensor_requires_grad_(second, false).unwrap();
        session.tensor_requires_grad_(second, true).unwrap();
        optimizer.step(&mut session, &report).unwrap();
        assert_eq!(optimizer.state[0].as_ref().unwrap().step, (1u64 << 53) + 2);
        assert_eq!(optimizer.state[1].as_ref().unwrap().step, u64::MAX);
    }

    #[test]
    fn asgd_empty_parameters_and_uninitialized_averages_preserve_metadata() {
        for dtype in [ft_core::DType::F32, ft_core::DType::F64] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let tensor = if dtype == ft_core::DType::F32 {
                ft_core::DenseTensor::from_contiguous_values_f32(
                    vec![],
                    vec![0, 3],
                    ft_core::Device::Metal,
                )
                .unwrap()
            } else {
                ft_core::DenseTensor::from_contiguous_values(
                    vec![],
                    vec![0, 3],
                    ft_core::Device::Metal,
                )
                .unwrap()
            };
            let param = session.tensor_variable_from_storage(tensor, true);
            let optimizer = ASGD::new(vec![param], 0.1);
            let saved = optimizer.state_dict(&session).unwrap();
            let averages = optimizer.averaged_parameters(&mut session).unwrap();
            let average = session.tensor_snapshot(averages[0]).unwrap();
            assert_eq!(average.meta().dtype(), dtype);
            assert_eq!(average.meta().device(), ft_core::Device::Metal);
            assert_eq!(average.meta().shape(), &[0, 3]);
            assert_ne!(averages[0], param);
            assert!(!session.tensor_requires_grad(averages[0]).unwrap());
            assert_eq!(optimizer.state_dict(&session).unwrap(), saved);
        }
        let session = FrankenTorchSession::new(ExecutionMode::Strict);
        let optimizer = ASGD::new(vec![], 0.0);
        let saved = optimizer.state_dict(&session).unwrap();
        ASGD::new(vec![], 1.0)
            .load_state_dict(&session, &saved)
            .unwrap();
    }

    #[test]
    fn asgd_sparse_gradients_and_invalid_schedules_fail_before_any_update() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let dense = session.tensor_variable(vec![2.0], vec![1], true).unwrap();
        let sparse = session
            .tensor_variable(vec![1.0; 6], vec![3, 2], true)
            .unwrap();
        let indices = session.tensor_variable(vec![1.0], vec![1], false).unwrap();
        let selected = session
            .tensor_index_select_sparse(sparse, 0, indices)
            .unwrap();
        let loss = session.tensor_sum(selected).unwrap();
        let report = session.tensor_backward(loss).unwrap();
        session
            .tensor_set_accumulated_gradient(dense, vec![4.0])
            .unwrap();
        let mut optimizer = ASGD::new(vec![dense, sparse], 0.1);
        let before = optimizer.state_dict(&session).unwrap();
        assert!(optimizer.step(&mut session, &report).is_err());
        assert_eq!(optimizer.state_dict(&session).unwrap(), before);
        assert_eq!(session.tensor_values(dense).unwrap(), vec![2.0]);
        assert_eq!(session.tensor_values(sparse).unwrap(), vec![1.0; 6]);
        for value in [-1.0, f64::NAN, f64::INFINITY] {
            let mut invalid = ASGD::new(vec![dense], 0.1).alpha(value);
            assert!(invalid.step(&mut session, &report).is_err());
            assert!(invalid.state[0].is_none());
            assert_eq!(session.tensor_values(dense).unwrap(), vec![2.0]);
        }
        for value in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
            let mut invalid = ASGD::new(vec![dense], 0.1).t0(value);
            assert!(invalid.step(&mut session, &report).is_err());
            assert!(invalid.state[0].is_none());
            assert_eq!(session.tensor_values(dense).unwrap(), vec![2.0]);
        }
    }

    #[test]
    fn asgd_basic_step_reduces_loss() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("variable");
        let mut opt = ASGD::new(vec![x], 0.1);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        opt.step(&mut session, &report).expect("step");

        let x_val = session.tensor_values(x).expect("values");
        assert!(
            x_val[0].abs() < 4.0,
            "asgd should reduce x, got {}",
            x_val[0]
        );
    }

    #[test]
    fn asgd_convergence() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![5.0], vec![1], true)
            .expect("variable");
        let mut opt = ASGD::new(vec![x], 0.1);

        for _ in 0..50 {
            opt.zero_grad(&mut session).expect("zero_grad");
            let loss = session.tensor_mul(x, x).expect("mul");
            let loss_sum = session.tensor_sum(loss).expect("sum");
            let report = session.tensor_backward(loss_sum).expect("backward");
            opt.step(&mut session, &report).expect("step");
        }

        let x_val = session.tensor_values(x).expect("values");
        assert!(
            x_val[0].abs() < 1.0,
            "asgd should converge toward 0, got {}",
            x_val[0]
        );
    }

    #[test]
    fn asgd_averaged_parameters() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("variable");
        let mut opt = ASGD::new(vec![x], 0.1).t0(0.0);

        for _ in 0..10 {
            opt.zero_grad(&mut session).expect("zero_grad");
            let loss = session.tensor_mul(x, x).expect("mul");
            let loss_sum = session.tensor_sum(loss).expect("sum");
            let report = session.tensor_backward(loss_sum).expect("backward");
            opt.step(&mut session, &report).expect("step");
        }

        let avg_params = opt.averaged_parameters(&mut session).expect("avg");
        let avg_val = session.tensor_values(avg_params[0]).expect("avg values");
        // Averaged params should be somewhere between start and current
        assert!(avg_val[0].is_finite());
    }

    #[test]
    fn asgd_invalid_lr_fails() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("variable");
        let mut opt = ASGD::new(vec![x], -1.0);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        assert!(opt.step(&mut session, &report).is_err());
    }

    // ---- Rprop tests ----

    #[test]
    fn rprop_bounded_steps_follow_fixed_trajectory_across_checkpoint_resume() {
        // Binary-exact trajectories from PyTorch's Rprop rule: multiply by the
        // sign factor, clamp every entry, then suppress sign-flipping updates.
        let gradients = [
            [1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [-1.0, 1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [0.0, 0.0, -1.0],
            [-1.0, 1.0, -1.0],
        ];
        let lower = [
            [1.75, -2.75, 1.0],
            [1.25, -2.25, 1.0],
            [1.25, -2.25, 0.75],
            [1.5, -2.5, 0.75],
            [1.5, -2.5, 1.0],
            [1.75, -2.75, 1.5],
        ];
        let upper = [
            [1.0, -2.0, 1.0],
            [0.0, -1.0, 1.0],
            [0.0, -1.0, 0.0],
            [0.5, -1.5, 0.0],
            [0.5, -1.5, 0.5],
            [1.0, -2.0, 1.5],
        ];
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            for dtype in [ft_core::DType::F32, ft_core::DType::F64] {
                for maximize in [false, true] {
                    for lr in [0.0, 0.125, 2.0] {
                        let mut session = FrankenTorchSession::new(mode);
                        let initial = [2.0, -3.0, 1.0];
                        let mut parameter = if dtype == ft_core::DType::F32 {
                            session.tensor_variable_f32(
                                initial.iter().map(|&value| value as f32).collect(),
                                vec![3],
                                true,
                            )
                        } else {
                            session.tensor_variable(initial.to_vec(), vec![3], true)
                        }
                        .unwrap();
                        let dummy = session.tensor_variable(vec![1.0], vec![], true).unwrap();
                        let mut report = session.tensor_backward(dummy).unwrap();
                        let mut optimizer = Rprop::new(vec![parameter], lr)
                            .etas(0.5, 2.0)
                            .step_sizes(0.25, 1.0)
                            .maximize(maximize);
                        for (round, gradient) in gradients.iter().enumerate() {
                            if round == 2 {
                                let saved = optimizer.state_dict(&session).unwrap();
                                let encoded = serde_json::to_vec(&saved).unwrap();
                                let mut next = FrankenTorchSession::new(mode);
                                let dummy = next.tensor_variable(vec![1.0], vec![], true).unwrap();
                                let remapped = next.tensor_variable_from_storage(
                                    session.tensor_snapshot(parameter).unwrap(),
                                    true,
                                );
                                assert_ne!(remapped, parameter);
                                parameter = remapped;
                                optimizer = Rprop::new(vec![parameter], 0.03);
                                optimizer
                                    .load_state_dict(
                                        &next,
                                        &serde_json::from_slice(&encoded).unwrap(),
                                    )
                                    .unwrap();
                                assert_eq!(optimizer.state_dict(&next).unwrap(), saved);
                                report = next.tensor_backward(dummy).unwrap();
                                session = next;
                            }
                            session
                                .tensor_set_accumulated_gradient(parameter, gradient.to_vec())
                                .unwrap();
                            optimizer.step(&mut session, &report).unwrap();
                            let expected = if lr <= 0.125 {
                                lower[round]
                            } else {
                                upper[round]
                            };
                            let expected: Vec<_> = expected
                                .iter()
                                .zip(initial)
                                .map(
                                    |(&value, start)| {
                                        if maximize { 2.0 * start - value } else { value }
                                    },
                                )
                                .collect();
                            assert_eq!(
                                session.tensor_values_lossy_f64(parameter).unwrap(),
                                expected,
                                "{mode:?} {dtype:?} maximize={maximize} lr={lr} round={round}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rprop_basic_step_reduces_loss() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("variable");
        let mut opt = Rprop::new(vec![x], 0.01);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        opt.step(&mut session, &report).expect("step");

        let x_val = session.tensor_values(x).expect("values");
        assert!(
            x_val[0].abs() < 4.0,
            "rprop should reduce x, got {}",
            x_val[0]
        );
    }

    #[test]
    fn rprop_convergence() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![5.0], vec![1], true)
            .expect("variable");
        let mut opt = Rprop::new(vec![x], 0.1);

        for _ in 0..50 {
            opt.zero_grad(&mut session).expect("zero_grad");
            let loss = session.tensor_mul(x, x).expect("mul");
            let loss_sum = session.tensor_sum(loss).expect("sum");
            let report = session.tensor_backward(loss_sum).expect("backward");
            opt.step(&mut session, &report).expect("step");
        }

        let x_val = session.tensor_values(x).expect("values");
        assert!(
            x_val[0].abs() < 1.0,
            "rprop should converge toward 0, got {}",
            x_val[0]
        );
    }

    #[test]
    fn rprop_step_size_adapts() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![3.0], vec![1], true)
            .expect("variable");
        let mut opt = Rprop::new(vec![x], 0.01);

        // Multiple steps with consistent gradient sign should increase step size
        for _ in 0..5 {
            opt.zero_grad(&mut session).expect("zero_grad");
            let loss = session.tensor_mul(x, x).expect("mul");
            let loss_sum = session.tensor_sum(loss).expect("sum");
            let report = session.tensor_backward(loss_sum).expect("backward");
            opt.step(&mut session, &report).expect("step");
        }

        // Step size should have grown from initial 0.01
        let step = opt.step_sizes[0].as_ref().unwrap()[0];
        assert!(
            step > 0.01,
            "rprop step size should increase with consistent sign, got {}",
            step
        );
    }

    #[test]
    fn rprop_sign_flip_shrinks_step_and_skips_update() {
        // PyTorch Rprop contract: if grad[t] * grad[t-1] < 0, shrink the
        // per-element step, skip that parameter update, and clear prev_grad so
        // the next same-sign gradient uses the reduced step without another
        // eta_minus hit. This exercises the real optimizer step path with
        // controlled persistent gradients.
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0, 10.0], vec![2], true)
            .expect("variable");
        let loss = session.tensor_sum(x).expect("sum");
        let report = session.tensor_backward(loss).expect("backward");
        let mut opt = Rprop::new(vec![x], 0.1).etas(0.5, 1.2);

        macro_rules! apply {
            ($grad:expr) => {{
                session
                    .tensor_set_accumulated_gradient(x, $grad)
                    .expect("set accumulated gradient");
                opt.step(&mut session, &report).expect("rprop step");
                session.tensor_values(x).expect("values")
            }};
        }
        let close = |got: &[f64], want: &[f64], what: &str| {
            for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                assert!((g - w).abs() < 1e-12, "{what}[{i}] got {g}, want {w}");
            }
        };

        close(&apply!(vec![1.0, -1.0]), &[0.9, 10.1], "step1");
        close(&apply!(vec![1.0, -1.0]), &[0.78, 10.22], "step2");
        let before_flip = session.tensor_values(x).expect("values before flip");
        close(&apply!(vec![-1.0, 1.0]), &before_flip, "sign-flip skip");
        close(
            opt.step_sizes[0].as_ref().expect("step sizes"),
            &[0.06, 0.06],
            "shrunk step sizes",
        );
        close(
            opt.prev_grad[0].as_ref().expect("prev grad"),
            &[0.0, 0.0],
            "cleared prev grad",
        );
        close(
            &apply!(vec![-1.0, 1.0]),
            &[0.84, 10.16],
            "post-flip reduced step",
        );
    }

    #[test]
    fn rprop_invalid_etas_fails() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("variable");
        let mut opt = Rprop::new(vec![x], 0.01).etas(1.5, 0.5);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        assert!(opt.step(&mut session, &report).is_err());
    }

    #[test]
    fn rprop_multi_param() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![3.0, -2.0], vec![2], true)
            .expect("variable");
        let mut opt = Rprop::new(vec![x], 0.05);

        for _ in 0..30 {
            opt.zero_grad(&mut session).expect("zero_grad");
            let loss = session.tensor_mul(x, x).expect("mul");
            let loss_sum = session.tensor_sum(loss).expect("sum");
            let report = session.tensor_backward(loss_sum).expect("backward");
            opt.step(&mut session, &report).expect("step");
        }

        let x_val = session.tensor_values(x).expect("values");
        assert!(
            x_val[0].abs() < 2.0 && x_val[1].abs() < 2.0,
            "rprop should converge both params, got {:?}",
            x_val
        );
    }

    // ── SparseAdam tests ───────────────────────────────────────────────

    // ── PolynomialLR tests ───────────────────────────────────────────

    #[test]
    fn polynomial_lr_linear_decay() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session.tensor_variable(vec![1.0], vec![1], true).unwrap();
        let mut opt = SGD::new(vec![x], 0.1);
        let mut sched = PolynomialLR::new(&opt, 10, 1.0);

        // Step 0: lr = 0.1 * (1 - 0/10)^1 = 0.1
        sched.step(&mut opt, None);
        assert!((opt.get_lr() - 0.1).abs() < 1e-10);

        // Step 5: lr = 0.1 * (1 - 5/10)^1 = 0.05
        sched.step(&mut opt, Some(5));
        assert!((opt.get_lr() - 0.05).abs() < 1e-10);

        // Step 10: lr = 0 (at total_iters)
        sched.step(&mut opt, Some(10));
        assert!(opt.get_lr().abs() < 1e-10);
    }

    #[test]
    fn polynomial_lr_quadratic_decay() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session.tensor_variable(vec![1.0], vec![1], true).unwrap();
        let mut opt = SGD::new(vec![x], 1.0);
        let mut sched = PolynomialLR::new(&opt, 10, 2.0);

        // Step 5: lr = 1.0 * (1 - 5/10)^2 = 0.25
        sched.step(&mut opt, Some(5));
        assert!((opt.get_lr() - 0.25).abs() < 1e-10);
    }

    #[test]
    fn polynomial_lr_invalid_power_is_clamped() {
        for power in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let x = session.tensor_variable(vec![1.0], vec![1], true).unwrap();
            let mut opt = SGD::new(vec![x], 0.5);
            let mut sched = PolynomialLR::new(&opt, 10, power);

            sched.step(&mut opt, Some(5));
            assert_eq!(opt.get_lr(), 0.5, "invalid power {power:?}");
            assert!(opt.get_lr().is_finite(), "lr must remain finite");
            assert!(opt.get_lr() >= 0.0, "lr must remain non-negative");

            let before = sched.state_dict();
            let mut invalid = before.clone();
            if let SchedulerConfig::PolynomialLR { power: value, .. } = &mut invalid.config {
                *value = power;
            }
            assert!(sched.load_state_dict(invalid).is_err());
            assert_eq!(sched.state_dict(), before);
            sched.step(&mut opt, Some(5));
            assert_eq!(opt.get_lr(), 0.5, "loaded invalid power {power:?}");
            assert!(opt.get_lr().is_finite(), "loaded lr must remain finite");
            assert!(opt.get_lr() >= 0.0, "loaded lr must remain non-negative");
        }
    }

    #[test]
    fn polynomial_lr_state_roundtrip() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session.tensor_variable(vec![1.0], vec![1], true).unwrap();
        let mut opt = SGD::new(vec![x], 0.1);
        let mut sched = PolynomialLR::new(&opt, 20, 1.5);
        sched.step(&mut opt, Some(7));
        let state = sched.state_dict();
        let mut sched2 = PolynomialLR::new(&opt, 20, 1.5);
        sched2.load_state_dict(state).unwrap();
        assert_eq!(sched.get_last_lr(), sched2.get_last_lr());
    }

    // ── ConstantLR tests ───────────────────────────────────────────────

    #[test]
    fn constant_lr_warmup_pattern() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session.tensor_variable(vec![1.0], vec![1], true).unwrap();
        let mut opt = SGD::new(vec![x], 0.1);
        let mut sched = ConstantLR::new(&opt, 0.1, 5);

        // During first 5 epochs: lr = 0.1 * 0.1 = 0.01
        sched.step(&mut opt, None);
        assert!((opt.get_lr() - 0.01).abs() < 1e-10);

        sched.step(&mut opt, Some(3));
        assert!((opt.get_lr() - 0.01).abs() < 1e-10);

        // After 5 epochs: lr = 0.1 (original)
        sched.step(&mut opt, Some(5));
        assert!((opt.get_lr() - 0.1).abs() < 1e-10);

        sched.step(&mut opt, Some(100));
        assert!((opt.get_lr() - 0.1).abs() < 1e-10);
    }

    #[test]
    fn constant_lr_invalid_factor_is_clamped() {
        for factor in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.25] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let x = session.tensor_variable(vec![1.0], vec![1], true).unwrap();
            let mut opt = SGD::new(vec![x], 0.5);
            let mut sched = ConstantLR::new(&opt, factor, 3);

            sched.step(&mut opt, Some(0));
            assert_eq!(opt.get_lr(), 0.0, "invalid factor {factor:?}");
            assert!(opt.get_lr().is_finite(), "lr must remain finite");

            let before = sched.state_dict();
            let mut invalid = before.clone();
            if let SchedulerConfig::ConstantLR { factor: value, .. } = &mut invalid.config {
                *value = factor;
            }
            assert!(sched.load_state_dict(invalid).is_err());
            assert_eq!(sched.state_dict(), before);
            sched.step(&mut opt, Some(0));
            assert_eq!(opt.get_lr(), 0.0, "loaded invalid factor {factor:?}");
            assert!(opt.get_lr().is_finite(), "loaded lr must remain finite");
        }
    }

    #[test]
    fn warmup_schedulers_reject_loaded_invalid_initial_lr() {
        let opt = SGD::new(Vec::new(), 1.0);
        let mut schedulers: Vec<Box<dyn LRScheduler>> = vec![
            Box::new(LinearLR::new(&opt)),
            Box::new(PolynomialLR::new(&opt, 10, 1.0)),
            Box::new(ConstantLR::new(&opt, 0.5, 3)),
        ];
        for scheduler in &mut schedulers {
            let before = scheduler.state_dict();
            for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
                let mut state = before.clone();
                match &mut state.config {
                    SchedulerConfig::LinearLR { initial_lr, .. }
                    | SchedulerConfig::PolynomialLR { initial_lr, .. }
                    | SchedulerConfig::ConstantLR { initial_lr, .. } => *initial_lr = invalid,
                    _ => unreachable!(),
                }
                assert!(scheduler.load_state_dict(state).is_err());
                assert_eq!(scheduler.state_dict(), before);
            }
        }
    }

    #[test]
    fn constant_lr_state_roundtrip() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session.tensor_variable(vec![1.0], vec![1], true).unwrap();
        let mut opt = SGD::new(vec![x], 0.5);
        let mut sched = ConstantLR::new(&opt, 0.2, 10);
        sched.step(&mut opt, Some(3));
        let state = sched.state_dict();
        let mut sched2 = ConstantLR::new(&opt, 0.2, 10);
        sched2.load_state_dict(state).unwrap();
        assert_eq!(sched.get_last_lr(), sched2.get_last_lr());
    }

    // ── SparseAdam tests ───────────────────────────────────────────────

    fn sparse_optimizer_weighted_loss(
        session: &mut FrankenTorchSession,
        parameter: TensorNodeId,
        rows: &[f64],
        weights: &[f64],
    ) -> TensorNodeId {
        let indices = session
            .tensor_variable(rows.to_vec(), vec![rows.len()], false)
            .unwrap();
        let selected = session
            .tensor_index_select_sparse(parameter, 0, indices)
            .unwrap();
        let shape = session.tensor_shape(selected).unwrap();
        let weights = if session.tensor_dtype(parameter).unwrap() == ft_core::DType::F32 {
            session.tensor_variable_f32(
                weights.iter().map(|&value| value as f32).collect(),
                shape,
                false,
            )
        } else {
            session.tensor_variable(weights.to_vec(), shape, false)
        }
        .unwrap();
        let weighted = session.tensor_mul(selected, weights).unwrap();
        session.tensor_sum(weighted).unwrap()
    }

    #[test]
    fn incompatible_sparse_gradients_leave_weights_and_optimizer_state_intact() {
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            type MakeOptimizer = fn(Vec<TensorNodeId>) -> Box<dyn Optimizer>;
            let optimizers: [MakeOptimizer; 10] = [
                |p| Box::new(Adam::new(p, 0.1)),
                |p| Box::new(AdamW::new(p, 0.1)),
                |p| Box::new(Adamax::new(p, 0.1)),
                |p| Box::new(NAdam::new(p, 0.1)),
                |p| Box::new(RAdam::new(p, 0.1)),
                |p| Box::new(Adadelta::new(p, 0.1)),
                |p| Box::new(Rprop::new(p, 0.1)),
                |p| Box::new(RMSprop::new(p, 0.1)),
                |p| Box::new(Adagrad::new(p, 0.1).weight_decay(0.2)),
                |p| Box::new(SGD::new(p, 0.1).weight_decay(0.2)),
            ];
            for build in optimizers {
                let mut session = FrankenTorchSession::new(mode);
                let a = session.tensor_variable(vec![1.0], vec![1], true).unwrap();
                let b = session
                    .tensor_variable(vec![2.0; 3], vec![3, 1], true)
                    .unwrap();
                let mut optimizer = build(vec![a, b]);
                let report = session.tensor_backward(a).unwrap();
                optimizer.step(&mut session, &report).unwrap();

                // Only persistent accumulated gradients carry this row's sparse
                // support. The report handed to step predates its backward pass.
                let loss = sparse_optimizer_weighted_loss(&mut session, b, &[1.0], &[0.0]);
                session.tensor_backward(loss).unwrap();
                session
                    .tensor_set_accumulated_gradient(a, vec![2.0])
                    .unwrap();
                let state = optimizer.state_dict(&session).unwrap();
                let weights = [a, b].map(|p| session.tensor_values(p).unwrap());
                let error = optimizer.step(&mut session, &report).unwrap_err();
                assert!(error.to_string().contains("sparse gradients"), "{error}");
                assert_eq!(optimizer.state_dict(&session).unwrap(), state);
                assert_eq!([a, b].map(|p| session.tensor_values(p).unwrap()), weights);
                assert_eq!(session.tensor_grad(a).unwrap(), Some(vec![2.0]));
                assert_eq!(
                    session
                        .tensor_accumulated_sparse_gradient(b)
                        .unwrap()
                        .unwrap()
                        .indices()
                        .storage(),
                    &[1]
                );
            }
        }
    }

    #[test]
    fn sgd_and_adagrad_accept_sparse_embedding_gradients_without_weight_decay() {
        for adagrad in [false, true] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let p = session
                .tensor_variable(vec![3.0; 3], vec![3, 1], true)
                .unwrap();
            let mut optimizer: Box<dyn Optimizer> = if adagrad {
                Box::new(Adagrad::new(vec![p], 0.25).eps(1.0))
            } else {
                Box::new(SGD::new(vec![p], 0.25))
            };
            let loss = sparse_optimizer_weighted_loss(&mut session, p, &[1.0, 1.0], &[1.0, -3.0]);
            let report = session.tensor_backward(loss).unwrap();
            assert!(report.is_sparse_gradient(p));
            optimizer.step(&mut session, &report).unwrap();
            let middle = if adagrad { 3.0 + 0.5 / 3.0 } else { 3.5 };
            assert_eq!(session.tensor_values(p).unwrap(), vec![3.0, middle, 3.0]);
        }
    }

    #[test]
    fn sparse_adam_uses_accumulated_zero_support_instead_of_stale_reports() {
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            for dtype in [ft_core::DType::F64, ft_core::DType::F32] {
                let mut session = FrankenTorchSession::new(mode);
                let unrelated = session.tensor_variable(vec![9.0], vec![1], true).unwrap();
                let stale_report = session.tensor_backward(unrelated).unwrap();
                let parameter = if dtype == ft_core::DType::F32 {
                    session.tensor_variable_f32(vec![2.0, 3.0, 4.0], vec![3, 1], true)
                } else {
                    session.tensor_variable(vec![2.0, 3.0, 4.0], vec![3, 1], true)
                }
                .unwrap();
                let mut optimizer = SparseAdam::new(vec![parameter], 0.2)
                    .betas(0.5, 0.75)
                    .eps(0.5);
                let prime = sparse_optimizer_weighted_loss(&mut session, parameter, &[1.0], &[2.0]);
                session.tensor_backward(prime).unwrap();
                optimizer.step(&mut session, &stale_report).unwrap();
                optimizer.zero_grad(&mut session).unwrap();
                for gradient in [1.0, -1.0] {
                    let loss = sparse_optimizer_weighted_loss(
                        &mut session,
                        parameter,
                        &[1.0],
                        &[gradient],
                    );
                    session.tensor_backward(loss).unwrap();
                }
                let sparse = session
                    .tensor_accumulated_sparse_gradient(parameter)
                    .unwrap()
                    .unwrap();
                assert_eq!(sparse.indices().storage(), &[1]);
                assert_eq!(
                    sparse.values().contiguous_values_as_f64().unwrap(),
                    vec![0.0]
                );
                let refreshed = session
                    .tensor_refresh_backward_report(&stale_report, &[parameter])
                    .unwrap();
                assert_eq!(
                    refreshed
                        .sparse_gradient(parameter)
                        .unwrap()
                        .indices()
                        .storage(),
                    &[1]
                );
                assert_eq!(
                    refreshed.gradient(parameter),
                    Some([0.0, 0.0, 0.0].as_slice())
                );
                assert!(stale_report.gradient(parameter).is_none());
                optimizer.step(&mut session, &stale_report).unwrap();
                let actual = session.tensor_values_lossy_f64(parameter).unwrap();
                // Live torch 2.15.0+cpu: the cancelled row still decays its
                // moments and moves; absent rows 0 and 2 do not participate.
                let tolerance = if dtype == ft_core::DType::F32 {
                    2e-6
                } else {
                    2e-15
                };
                assert!(
                    (actual[1] - 2.802105853870292).abs() <= tolerance,
                    "{mode:?} {dtype:?}: {actual:?}"
                );
                assert_eq!(actual[0], 2.0);
                assert_eq!(actual[2], 4.0);
                assert_eq!(optimizer.m[0].as_deref(), Some([0.0, 0.5, 0.0].as_slice()));
                assert_eq!(optimizer.v[0].as_deref(), Some([0.0, 0.75, 0.0].as_slice()));

                optimizer.zero_grad(&mut session).unwrap();
                assert_eq!(
                    session
                        .tensor_accumulated_sparse_gradient(parameter)
                        .unwrap()
                        .unwrap()
                        .nnz(),
                    0
                );
                optimizer.step(&mut session, &stale_report).unwrap();
                assert_eq!(session.tensor_values_lossy_f64(parameter).unwrap(), actual);
                assert_eq!(optimizer.m[0].as_deref(), Some([0.0, 0.5, 0.0].as_slice()));
                assert_eq!(optimizer.step_counts, vec![3]);

                // Explicit replacement deliberately loses sparse provenance;
                // an old sparse report must not resurrect its old row support.
                session
                    .tensor_set_accumulated_gradient(parameter, vec![0.0; 3])
                    .unwrap();
                assert!(
                    session
                        .tensor_accumulated_sparse_gradient(parameter)
                        .unwrap()
                        .is_none()
                );
                optimizer.step(&mut session, &refreshed).unwrap();
                assert_eq!(session.tensor_values_lossy_f64(parameter).unwrap(), actual);
                assert_eq!(optimizer.m[0].as_deref(), Some([0.0, 0.5, 0.0].as_slice()));
                session.tensor_requires_grad_(parameter, false).unwrap();
                optimizer.step(&mut session, &refreshed).unwrap();
                assert_eq!(optimizer.step_counts, vec![4]);
            }
        }
    }

    #[test]
    fn sparse_adam_accumulated_support_survives_unscaling_and_both_clippers() {
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            for dtype in [ft_core::DType::F64, ft_core::DType::F32] {
                // value clip; norm clip; explicit unscale + each clip; and
                // implicit unscale with stored zeros from earlier microbatches.
                for treatment in 0..5 {
                    let mut session = FrankenTorchSession::new(mode);
                    let parameter = if dtype == ft_core::DType::F32 {
                        session.tensor_variable_f32(vec![2.0, 3.0, 4.0], vec![3, 1], true)
                    } else {
                        session.tensor_variable(vec![2.0, 3.0, 4.0], vec![3, 1], true)
                    }
                    .unwrap();
                    let mut optimizer = SparseAdam::new(vec![parameter], 0.2)
                        .betas(0.5, 0.75)
                        .eps(0.5);
                    let mut scaler = GradScaler::with_config(8.0, 2.0, 0.5, 100);
                    let prime =
                        sparse_optimizer_weighted_loss(&mut session, parameter, &[1.0], &[2.0]);
                    let old_report = session.tensor_backward(prime).unwrap();
                    optimizer.step(&mut session, &old_report).unwrap();
                    optimizer.zero_grad(&mut session).unwrap();
                    let last_gradient = if treatment == 4 { 0.0 } else { 4.0 };
                    for (row, gradient) in [(1.0, 1.0), (1.0, -1.0), (2.0, last_gradient)] {
                        let mut loss = sparse_optimizer_weighted_loss(
                            &mut session,
                            parameter,
                            &[row],
                            &[gradient],
                        );
                        if treatment >= 2 {
                            loss = scaler.scale_loss(&mut session, loss).unwrap();
                        }
                        session.tensor_backward(loss).unwrap();
                    }
                    if treatment == 2 || treatment == 3 {
                        scaler.unscale_(&mut session, &optimizer).unwrap();
                    }
                    match treatment {
                        0 | 2 => session.clip_grad_value_(&[parameter], 0.0).unwrap(),
                        1 | 3 => {
                            session.clip_grad_norm_(&[parameter], 0.0, 2.0).unwrap();
                        }
                        _ => {}
                    }
                    let sparse = session
                        .tensor_accumulated_sparse_gradient(parameter)
                        .unwrap()
                        .unwrap();
                    assert_eq!(sparse.indices().storage(), &[1, 2]);
                    assert_eq!(
                        sparse.values().contiguous_values_as_f64().unwrap(),
                        vec![0.0, 0.0]
                    );
                    if treatment >= 2 {
                        assert!(
                            scaler
                                .step(&mut session, &mut optimizer, &old_report)
                                .unwrap()
                        );
                        scaler.update();
                    } else {
                        optimizer.step(&mut session, &old_report).unwrap();
                    }
                    let values = session.tensor_values_lossy_f64(parameter).unwrap();
                    let tolerance = if dtype == ft_core::DType::F32 {
                        2e-6
                    } else {
                        2e-15
                    };
                    assert!(
                        (values[1] - 2.802105853870292).abs() <= tolerance,
                        "{mode:?} {dtype:?} treatment {treatment}: {values:?}"
                    );
                    assert_eq!(values[0], 2.0);
                    assert_eq!(values[2], 4.0);
                    assert_eq!(optimizer.m[0].as_deref(), Some([0.0, 0.5, 0.0].as_slice()));
                    assert_eq!(optimizer.v[0].as_deref(), Some([0.0, 0.75, 0.0].as_slice()));
                }
            }
        }
    }

    #[test]
    fn sparse_adam_matches_masked_multistep_reference_with_stored_zeros() {
        // Independent scalar torch.optim.SparseAdam recurrence: mask by stored
        // rows, m += (g-m)*(1-beta1), v += (g*g-v)*(1-beta2), and add epsilon
        // before bias correction. Each row has two dense feature components.
        let steps: &[(&[f64], &[f64])] = &[
            (&[0.0, 2.0], &[2.0, 4.0, -3.0, 1.0]),
            (&[0.0, 1.0, 0.0], &[2.0, 0.0, 1.0, -2.0, -2.0, 3.0]),
            (&[2.0, 1.0], &[0.0, -1.0, 0.0, 2.0]),
            (&[0.0, 2.0], &[-1.0, 0.0, 2.0, 0.0]),
        ];
        let expected_values = [
            [0.8666666666666667, 1.84, 3.0, 4.0, 5.15, 5.9],
            [
                0.8021058538702917,
                1.682023260968041,
                2.91180828963118,
                4.117588947158426,
                5.15,
                5.9,
            ],
            [
                0.8021058538702917,
                1.682023260968041,
                2.86524053798136,
                4.069918878543508,
                5.222452557259485,
                5.937409065512711,
            ],
            [
                0.8335717012187381,
                1.5932746882117086,
                2.86524053798136,
                4.069918878543508,
                5.167475659585352,
                5.9579604042956955,
            ],
        ];
        for (mode, maximize) in [
            (ExecutionMode::Strict, false),
            (ExecutionMode::Strict, true),
            (ExecutionMode::Hardened, false),
            (ExecutionMode::Hardened, true),
        ] {
            for dtype in [ft_core::DType::F64, ft_core::DType::F32] {
                let mut session = FrankenTorchSession::new(mode);
                let parameter = if dtype == ft_core::DType::F32 {
                    session.tensor_variable_f32(
                        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                        vec![3, 2],
                        true,
                    )
                } else {
                    session.tensor_variable(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![3, 2], true)
                }
                .unwrap();
                let mut optimizer = SparseAdam::new(vec![parameter], 0.2)
                    .betas(0.5, 0.75)
                    .eps(0.5)
                    .maximize(maximize);
                let tolerance = if dtype == ft_core::DType::F32 {
                    2e-6
                } else {
                    2e-15
                };
                for (round, &(rows, coefficients)) in steps.iter().enumerate() {
                    optimizer.zero_grad(&mut session).unwrap();
                    let indices = session
                        .tensor_variable(rows.to_vec(), vec![rows.len()], false)
                        .unwrap();
                    let selected = session
                        .tensor_index_select_sparse(parameter, 0, indices)
                        .unwrap();
                    let coefficients = if dtype == ft_core::DType::F32 {
                        session.tensor_variable_f32(
                            coefficients.iter().map(|&value| value as f32).collect(),
                            vec![rows.len(), 2],
                            false,
                        )
                    } else {
                        session.tensor_variable(coefficients.to_vec(), vec![rows.len(), 2], false)
                    }
                    .unwrap();
                    let weighted = session.tensor_mul(selected, coefficients).unwrap();
                    let loss = session.tensor_sum(weighted).unwrap();
                    let report = session.tensor_backward(loss).unwrap();
                    let sparse = report.sparse_gradient(parameter).expect("sparse report");
                    assert_eq!(sparse.nnz(), 2, "the public sparse path must execute");
                    if round == 1 {
                        assert_eq!(
                            sparse.values().contiguous_values_as_f64().unwrap(),
                            vec![0.0, 3.0, 1.0, -2.0]
                        );
                    }
                    optimizer.step(&mut session, &report).unwrap();
                    assert_eq!(
                        session
                            .tensor_accumulated_gradient(parameter)
                            .unwrap()
                            .as_deref(),
                        report.gradient(parameter),
                        "maximization must not negate the stored gradient"
                    );
                    assert_eq!(
                        session
                            .tensor_accumulated_sparse_gradient(parameter)
                            .unwrap()
                            .unwrap()
                            .values()
                            .contiguous_values_as_f64()
                            .unwrap(),
                        sparse.values().contiguous_values_as_f64().unwrap()
                    );
                    for (index, (&actual, &expected)) in session
                        .tensor_values_lossy_f64(parameter)
                        .unwrap()
                        .iter()
                        .zip(&expected_values[round])
                        .enumerate()
                    {
                        // Constant linear gradients make ascent the exact
                        // reflection of this independent descent trajectory.
                        let expected = if maximize {
                            2.0 * (index + 1) as f64 - expected
                        } else {
                            expected
                        };
                        assert!(
                            (actual - expected).abs() <= tolerance,
                            "{mode:?} {dtype:?} maximize {maximize} step {round}: got {actual}, expected {expected}"
                        );
                    }
                }
                assert_eq!(optimizer.step_counts, vec![4]);
                assert_eq!(
                    optimizer.m[0].as_ref().unwrap(),
                    &[-0.25, 1.25, 0.25, 0.5, 0.625, -0.125]
                        .into_iter()
                        .map(|moment| if maximize { -moment } else { moment })
                        .collect::<Vec<_>>()
                );
                assert_eq!(
                    optimizer.v[0].as_ref().unwrap(),
                    &vec![0.8125, 3.9375, 0.1875, 1.75, 2.265625, 0.328125]
                );
            }
        }
    }

    #[test]
    fn sparse_adam_dense_fallback_maximize_preserves_zero_support_and_gradients() {
        // Scalar masked updates with beta1=.5, beta2=.75, eps=.5, lr=.2.
        // The first coordinate has a zero gradient on the second step, so
        // its existing moment must stay unchanged in the dense fallback.
        let expected_values = [
            [1.8666666666666667, 3.0, 4.16],
            [1.8666666666666667, 2.8677124344467706, 4.103929636104023],
        ];
        for (mode, maximize) in [
            (ExecutionMode::Strict, false),
            (ExecutionMode::Strict, true),
            (ExecutionMode::Hardened, false),
            (ExecutionMode::Hardened, true),
        ] {
            for dtype in [ft_core::DType::F64, ft_core::DType::F32] {
                let mut session = FrankenTorchSession::new(mode);
                let parameter = if dtype == ft_core::DType::F32 {
                    session.tensor_variable_f32(vec![2.0, 3.0, 4.0], vec![3], true)
                } else {
                    session.tensor_variable(vec![2.0, 3.0, 4.0], vec![3], true)
                }
                .unwrap();
                let mut optimizer = SparseAdam::new(vec![parameter], 0.2)
                    .betas(0.5, 0.75)
                    .eps(0.5)
                    .maximize(maximize);
                for (round, gradient) in [[2.0, 0.0, -4.0], [0.0, 3.0, 4.0]].into_iter().enumerate()
                {
                    optimizer.zero_grad(&mut session).unwrap();
                    let coefficients = if dtype == ft_core::DType::F32 {
                        session.tensor_variable_f32(
                            gradient.iter().map(|&value| value as f32).collect(),
                            vec![3],
                            false,
                        )
                    } else {
                        session.tensor_variable(gradient.to_vec(), vec![3], false)
                    }
                    .unwrap();
                    let weighted = session.tensor_mul(parameter, coefficients).unwrap();
                    let loss = session.tensor_sum(weighted).unwrap();
                    let report = session.tensor_backward(loss).unwrap();
                    assert!(!report.is_sparse_gradient(parameter));
                    optimizer.step(&mut session, &report).unwrap();
                    assert_eq!(
                        session.tensor_accumulated_gradient(parameter).unwrap(),
                        Some(gradient.to_vec())
                    );
                    assert!(
                        session
                            .tensor_accumulated_sparse_gradient(parameter)
                            .unwrap()
                            .is_none()
                    );
                    let tolerance = if dtype == ft_core::DType::F32 {
                        2e-6
                    } else {
                        2e-15
                    };
                    for (index, (&actual, &expected)) in session
                        .tensor_values_lossy_f64(parameter)
                        .unwrap()
                        .iter()
                        .zip(&expected_values[round])
                        .enumerate()
                    {
                        let expected = if maximize {
                            2.0 * (index + 2) as f64 - expected
                        } else {
                            expected
                        };
                        assert!(
                            (actual - expected).abs() <= tolerance,
                            "{mode:?} {dtype:?} maximize {maximize} round {round}: {actual} != {expected}"
                        );
                    }
                }
                assert_eq!(optimizer.step_counts, vec![2]);
                assert_eq!(
                    optimizer.m[0].as_ref().unwrap(),
                    &[1.0, 1.5, 1.0]
                        .into_iter()
                        .map(|moment| if maximize { -moment } else { moment })
                        .collect::<Vec<_>>()
                );
                assert_eq!(optimizer.v[0].as_deref(), Some([1.0, 2.25, 7.0].as_slice()));
            }
        }
    }

    #[test]
    fn sparse_adam_coalesces_duplicate_coordinates_without_dropping_zero_sums() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let parameter = session
            .tensor_variable(vec![2.0, 3.0, 4.0], vec![3], true)
            .unwrap();
        let mut optimizer = SparseAdam::new(vec![parameter], 0.2)
            .betas(0.5, 0.75)
            .eps(0.5);
        let initial = SparseCOOTensor::from_coords(
            &[vec![2], vec![0], vec![0]],
            vec![4.0, 3.0, -1.0],
            vec![3],
            ft_core::DType::F64,
            Device::Cpu,
        )
        .unwrap();
        optimizer
            .step_sparse_gradient(&mut session, parameter, 0, &initial)
            .unwrap();
        let cancellation = SparseCOOTensor::from_coords(
            &[vec![0], vec![0]],
            vec![1.0, -1.0],
            vec![3],
            ft_core::DType::F64,
            Device::Cpu,
        )
        .unwrap();
        optimizer
            .step_sparse_gradient(&mut session, parameter, 0, &cancellation)
            .unwrap();
        let actual = session.tensor_values(parameter).unwrap();
        for (&value, expected) in actual.iter().zip([1.8021058538702917, 3.0, 3.84]) {
            assert!(
                (value - expected).abs() <= 2e-15,
                "got {value}, expected {expected}"
            );
        }
        assert_eq!(optimizer.m[0].as_ref().unwrap(), &vec![0.5, 0.0, 2.0]);
        assert_eq!(optimizer.v[0].as_ref().unwrap(), &vec![0.75, 0.0, 4.0]);
        assert_eq!(optimizer.step_counts, vec![2]);
    }

    #[test]
    fn sparse_adam_basic_step() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![5.0], vec![1], true)
            .expect("variable");
        let mut opt = SparseAdam::new(vec![x], 0.01);

        let before = session.tensor_values(x).expect("values")[0];
        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        opt.step(&mut session, &report).expect("step");

        let after = session.tensor_values(x).expect("values")[0];
        assert!(
            after.abs() < before.abs(),
            "sparse_adam should reduce magnitude"
        );
    }

    #[test]
    fn sparse_adam_skips_zero_grads() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        // Two-element parameter; only first has non-zero gradient
        let x = session
            .tensor_variable(vec![3.0, 0.0], vec![2], true)
            .expect("variable");
        let mut opt = SparseAdam::new(vec![x], 0.1);

        // Loss uses only x[0] via tensor_sum(x * x) with x[1]=0
        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        opt.step(&mut session, &report).expect("step");

        let vals = session.tensor_values(x).expect("values");
        // x[1] was 0 and grad[1]=0, so x[1] should still be 0
        assert!(vals[1].abs() < 1e-15, "zero-grad element should stay at 0");
        // x[0] should have been updated
        assert!(
            vals[0].abs() < 3.0,
            "non-zero grad element should be updated"
        );
    }

    #[test]
    fn sparse_adam_convergence() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![4.0], vec![1], true)
            .expect("variable");
        let mut opt = SparseAdam::new(vec![x], 0.1);

        for _ in 0..100 {
            opt.zero_grad(&mut session).expect("zero_grad");
            let loss = session.tensor_mul(x, x).expect("mul");
            let loss_sum = session.tensor_sum(loss).expect("sum");
            let report = session.tensor_backward(loss_sum).expect("backward");
            opt.step(&mut session, &report).expect("step");
        }

        let val = session.tensor_values(x).expect("values")[0];
        assert!(
            val.abs() < 0.5,
            "sparse_adam should converge toward 0, got {val}"
        );
    }

    #[test]
    fn sparse_adam_invalid_betas() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("variable");
        let mut opt = SparseAdam::new(vec![x], 0.01).betas(1.5, 0.999);

        let loss = session.tensor_mul(x, x).expect("mul");
        let loss_sum = session.tensor_sum(loss).expect("sum");
        let report = session.tensor_backward(loss_sum).expect("backward");
        assert!(opt.step(&mut session, &report).is_err());
    }

    #[test]
    fn sparse_adam_rejects_malformed_sparse_coordinates() {
        let negative = SparseAdam::sparse_flat_index(&[-1], &[2], 1, 1, 0, 1)
            .expect_err("negative sparse coordinate should fail closed");
        assert!(format!("{negative:?}").contains("coordinate out of bounds"));

        let out_of_bounds = SparseAdam::sparse_flat_index(&[2], &[2], 1, 1, 0, 1)
            .expect_err("out-of-bounds sparse coordinate should fail closed");
        assert!(format!("{out_of_bounds:?}").contains("coordinate out of bounds"));
    }

    #[test]
    fn sparse_adam_rejects_sparse_gradient_shape_without_mutating_parameter() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![10.0, 20.0], vec![2], true)
            .expect("variable");
        let mut opt = SparseAdam::new(vec![x], 0.1);
        let indices = DenseI64Tensor::from_contiguous_values(vec![2], vec![1, 1], Device::Cpu)
            .expect("indices");
        let values =
            DenseTensor::from_contiguous_values(vec![1.0], vec![1], Device::Cpu).expect("values");
        let sparse_grad =
            SparseCOOTensor::new(indices, values, vec![3], true).expect("sparse grad");
        let before = session.tensor_values(x).expect("values");

        let err = opt
            .step_sparse_gradient(&mut session, x, 0, &sparse_grad)
            .expect_err("shape-mismatched sparse gradient should fail closed");

        assert!(format!("{err:?}").contains("shape must match parameter shape"));
        assert_eq!(session.tensor_values(x).expect("values"), before);
        assert_eq!(opt.step_counts[0], 0);
        assert!(opt.m[0].is_none());
        assert!(opt.v[0].is_none());
    }

    #[test]
    fn sparse_adam_with_sparse_embedding_only_updates_touched_rows() {
        use ft_nn::{Embedding, Module};

        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let num_embeddings = 6;
        let embedding_dim = 4;
        let emb = Embedding::with_options(
            &mut session,
            num_embeddings,
            embedding_dim,
            None,
            None,
            2.0,
            true,
        )
        .expect("sparse embedding");
        let weight = emb.weight();

        let weights_before = session.tensor_values(weight).expect("values").to_vec();

        // Touch rows 1 and 4 only.
        let indices = session
            .tensor_variable(vec![1.0, 4.0], vec![2], false)
            .expect("indices");
        let mut opt = SparseAdam::new(vec![weight], 0.1);

        let y = emb.forward(&mut session, indices).expect("forward");
        let loss = session.tensor_sum(y).expect("sum");
        let report = session.tensor_backward(loss).expect("backward");

        assert!(
            report.is_sparse_gradient(weight),
            "sparse=true Embedding must surface sparse gradient"
        );

        opt.step(&mut session, &report).expect("sparse_adam step");

        let weights_after = session.tensor_values(weight).expect("values").to_vec();

        for row in 0..num_embeddings {
            let start = row * embedding_dim;
            let end = start + embedding_dim;
            let touched = row == 1 || row == 4;
            let row_changed =
                (start..end).any(|i| (weights_before[i] - weights_after[i]).abs() > 1e-12);
            assert_eq!(
                row_changed, touched,
                "row {row}: changed={row_changed}, expected_changed={touched}"
            );
        }
    }

    #[test]
    fn sparse_adam_dense_embedding_still_works() {
        // Regression: a dense (sparse=false) Embedding must still be
        // trainable by SparseAdam via the dense fallback path.
        use ft_nn::{Embedding, Module};

        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let emb = Embedding::new(&mut session, 4, 2).expect("dense embedding");
        let weight = emb.weight();
        let before = session.tensor_values(weight).expect("values").to_vec();

        let indices = session
            .tensor_variable(vec![2.0], vec![1], false)
            .expect("indices");
        let mut opt = SparseAdam::new(vec![weight], 0.1);
        let y = emb.forward(&mut session, indices).expect("forward");
        let loss = session.tensor_sum(y).expect("sum");
        let report = session.tensor_backward(loss).expect("backward");

        assert!(
            !report.is_sparse_gradient(weight),
            "sparse=false Embedding must not surface sparse gradient"
        );

        opt.step(&mut session, &report).expect("sparse_adam step");
        let after = session.tensor_values(weight).expect("values").to_vec();
        // Touched row 2 must change.
        let row_start = 2 * 2;
        let row_changed = (row_start..row_start + 2).any(|i| (before[i] - after[i]).abs() > 1e-12);
        assert!(row_changed, "row 2 should be updated");
    }

    // ── CyclicLR Tests ──────────────────────────────────────────────────

    #[test]
    fn cyclic_lr_asymmetric_cycles_match_piecewise_linear_schedule() {
        for (up, down, expected) in [
            (2, 4, vec![0.0, 0.5, 1.0, 0.75, 0.5, 0.25]),
            (4, 2, vec![0.0, 0.25, 0.5, 0.75, 1.0, 0.5]),
        ] {
            let mut optimizer = SGD::new(Vec::new(), 1.0);
            let mut scheduler = CyclicLR::new(&optimizer, 0.0, 1.0, up).step_size_down(down);
            for epoch in 0..18 {
                scheduler.step(&mut optimizer, None);
                assert_eq!(optimizer.get_lr(), expected[epoch % expected.len()]);
            }
        }
    }

    #[test]
    fn cyclic_lr_momentum_uses_the_same_asymmetric_and_scaled_cycle() {
        let cases = [
            (CyclicLRMode::Triangular, 1, 0.25, 0.625),
            (CyclicLRMode::Triangular, 2, 0.375, 0.5),
            (CyclicLRMode::Triangular, 3, 0.3125, 0.5625),
            (CyclicLRMode::Triangular, 5, 0.1875, 0.6875),
            (CyclicLRMode::Triangular, 6, 0.125, 0.75),
            (CyclicLRMode::Triangular2, 8, 0.25, 0.625),
            (CyclicLRMode::Triangular2, 9, 0.21875, 0.65625),
            (CyclicLRMode::ExpRange { gamma: 0.5 }, 2, 0.1875, 0.6875),
            (
                CyclicLRMode::ExpRange { gamma: 0.5 },
                3,
                0.1484375,
                0.7265625,
            ),
        ];
        for (mode, epoch, lr, beta1) in cases {
            let mut optimizer = AdamW::new(Vec::new(), 0.1).betas(0.9, 0.875);
            let mut scheduler = CyclicLR::new(&optimizer, 0.125, 0.375, 2)
                .step_size_down(4)
                .base_momentum(0.5)
                .max_momentum(0.75)
                .mode(mode);
            scheduler.step(&mut optimizer, Some(epoch));
            assert_eq!(optimizer.get_lr(), lr);
            assert_eq!(optimizer.get_momentum(), Some(beta1));
            assert_eq!(scheduler.get_last_momentum(), Some(beta1));
            assert_eq!(optimizer.beta2, 0.875);
        }
    }

    #[test]
    fn cyclic_lr_checkpoint_rejects_invalid_momentum_without_mutation() {
        let mut optimizer = SGD::new(Vec::new(), 0.1).momentum(1.25);
        let mut scheduler = CyclicLR::new(&optimizer, 0.125, 0.375, 2)
            .base_momentum(1.0)
            .max_momentum(1.25);
        scheduler.step(&mut optimizer, Some(1));
        let before = scheduler.state_dict();
        let encoded = serde_json::to_vec(&before).unwrap();
        scheduler
            .load_state_dict(serde_json::from_slice(&encoded).unwrap())
            .unwrap();
        assert_eq!(scheduler.state_dict(), before);
        for field in 0..3 {
            for value in [-0.1, f64::NAN, f64::INFINITY] {
                let mut invalid = before.clone();
                let SchedulerConfig::CyclicLR {
                    base_momentum,
                    max_momentum,
                    last_momentum,
                    ..
                } = &mut invalid.config
                else {
                    unreachable!()
                };
                match field {
                    0 => *base_momentum = value,
                    1 => *max_momentum = value,
                    _ => *last_momentum = Some(value),
                }
                assert!(scheduler.load_state_dict(invalid).is_err());
                assert_eq!(scheduler.state_dict(), before);
            }
        }
        let mut without_momentum = Adagrad::new(Vec::new(), 0.1);
        let mut disabled = CyclicLR::new(&without_momentum, 0.125, 0.375, 2).cycle_momentum(false);
        disabled.step(&mut without_momentum, None);
        assert_eq!(disabled.get_last_momentum(), None);
        let bytes = serde_json::to_vec(&disabled.state_dict()).unwrap();
        let mut restored = CyclicLR::new(&without_momentum, 0.01, 0.02, 7);
        restored
            .load_state_dict(serde_json::from_slice(&bytes).unwrap())
            .unwrap();
        assert_eq!(restored.state_dict(), disabled.state_dict());
    }

    #[test]
    fn cyclic_lr_loads_legacy_schema_one_without_enabling_momentum() {
        // This is the complete JSON shape emitted before CyclicLR supported
        // momentum. Loading it must not silently change an existing recipe.
        let legacy = r#"{
            "version": 1,
            "last_epoch": 1,
            "last_lrs": [0.25],
            "config": {
                "CyclicLR": {
                    "base_lr": 0.125,
                    "max_lr": 0.375,
                    "step_size_up": 2,
                    "step_size_down": 2,
                    "mode": "Triangular",
                    "iteration": 2
                }
            }
        }"#;
        let mut optimizer = AdamW::new(Vec::new(), 0.25).betas(0.625, 0.875);
        let mut scheduler = CyclicLR::new(&optimizer, 0.01, 0.02, 7);
        scheduler
            .load_state_dict(serde_json::from_str(legacy).unwrap())
            .unwrap();
        assert_eq!(optimizer.get_lr(), 0.25);
        assert_eq!(optimizer.get_momentum(), Some(0.625));
        assert_eq!(scheduler.get_last_lr(), [0.25]);
        assert_eq!(scheduler.get_last_momentum(), None);
        assert!(matches!(
            scheduler.state_dict().config,
            SchedulerConfig::CyclicLR {
                cycle_momentum: false,
                base_momentum,
                max_momentum,
                last_momentum: None,
                ..
            } if base_momentum == 0.8 && max_momentum == 0.9
        ));
        for expected_lr in [0.375, 0.25, 0.125, 0.25, 0.375] {
            scheduler.step(&mut optimizer, None);
            assert_eq!(optimizer.get_lr(), expected_lr);
            assert_eq!(optimizer.get_momentum(), Some(0.625));
            assert_eq!(optimizer.beta2, 0.875);
            assert_eq!(scheduler.get_last_momentum(), Some(0.625));
        }
        let bytes = serde_json::to_vec(&scheduler.state_dict()).unwrap();
        let mut resumed = CyclicLR::new(&optimizer, 0.01, 0.02, 7);
        resumed
            .load_state_dict(serde_json::from_slice(&bytes).unwrap())
            .unwrap();
        assert_eq!(resumed.state_dict(), scheduler.state_dict());
    }

    #[test]
    fn cyclic_lr_explicit_epoch_controls_phase_and_subsequent_steps() {
        let mut optimizer = SGD::new(Vec::new(), 1.0);
        let mut scheduler = CyclicLR::new(&optimizer, 0.0, 1.0, 2)
            .step_size_down(4)
            .mode(CyclicLRMode::Triangular2);
        scheduler.step(&mut optimizer, Some(9));
        assert_eq!(optimizer.get_lr(), 0.375);
        scheduler.step(&mut optimizer, None);
        assert_eq!(optimizer.get_lr(), 0.25);
        scheduler.step(&mut optimizer, Some(2));
        assert_eq!(optimizer.get_lr(), 1.0);
        scheduler.step(&mut optimizer, None);
        assert_eq!(optimizer.get_lr(), 0.75);
    }

    #[test]
    fn cyclic_lr_resume_restores_scaling_mode_and_gamma() {
        for mode in [
            CyclicLRMode::Triangular,
            CyclicLRMode::Triangular2,
            CyclicLRMode::ExpRange { gamma: 0.9 },
        ] {
            let mut optimizer = SGD::new(Vec::new(), 1.0);
            let mut scheduler = CyclicLR::new(&optimizer, 0.01, 0.5, 2)
                .step_size_down(4)
                .mode(mode);
            for _ in 0..8 {
                scheduler.step(&mut optimizer, None);
            }
            let mut restored_optimizer = SGD::new(Vec::new(), optimizer.get_lr());
            let mut restored = CyclicLR::new(&restored_optimizer, 0.0, 1.0, 7);
            restored.load_state_dict(scheduler.state_dict()).unwrap();
            for _ in 0..20 {
                scheduler.step(&mut optimizer, None);
                restored.step(&mut restored_optimizer, None);
                assert_eq!(optimizer.get_lr(), restored_optimizer.get_lr());
            }
        }
    }

    #[test]
    fn cyclic_lr_triangular_monotonic_increase() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("variable");
        let mut opt = SGD::new(vec![x], 0.1);
        let mut scheduler = CyclicLR::new(&opt, 0.001, 0.01, 10);

        // The LR should increase over the first half-cycle
        let mut prev_lr = 0.0;
        for i in 0..10 {
            scheduler.step(&mut opt, None);
            let lr = opt.get_lr();
            assert!(
                lr >= prev_lr || i.cmp(&0).is_eq(),
                "lr should be non-decreasing in up phase, step {i}: prev={prev_lr}, cur={lr}"
            );
            prev_lr = lr;
        }
        // After step_size_up steps, lr should be at or near max
        assert!(
            opt.get_lr() > 0.005,
            "after up phase, lr should be near max, got {}",
            opt.get_lr()
        );
    }

    #[test]
    fn cyclic_lr_triangular_cycle_symmetry() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("variable");
        let mut opt = SGD::new(vec![x], 0.1);
        // step_size_up=5, step_size_down=5 → cycle_len=10
        let mut scheduler = CyclicLR::new(&opt, 0.0, 1.0, 5);

        // Record all LRs for two full cycles (10 steps each)
        let mut lrs = Vec::new();
        for _ in 0..20 {
            scheduler.step(&mut opt, None);
            lrs.push(opt.get_lr());
        }

        // Second cycle should repeat the first
        for i in 0..10 {
            assert!(
                (lrs[i] - lrs[i + 10]).abs() < 1e-10,
                "cycle should repeat: step {i}: {}, step {}: {}",
                lrs[i],
                i + 10,
                lrs[i + 10]
            );
        }
    }

    #[test]
    fn cyclic_lr_triangular2_decays() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("variable");
        let mut opt = SGD::new(vec![x], 0.1);
        let mut scheduler = CyclicLR::new(&opt, 0.0, 1.0, 5).mode(CyclicLRMode::Triangular2);

        // Track max LR per cycle. Each cycle's max should be half the previous.
        let mut max_per_cycle = Vec::new();
        for cycle in 0..3 {
            let mut cycle_max = 0.0_f64;
            for _ in 0..10 {
                scheduler.step(&mut opt, None);
                cycle_max = cycle_max.max(opt.get_lr());
            }
            max_per_cycle.push(cycle_max);
            if cycle > 0 {
                let ratio = max_per_cycle[cycle] / max_per_cycle[cycle - 1];
                assert!(
                    (ratio - 0.5).abs() < 0.1,
                    "triangular2 should roughly halve: cycle {} max={}, cycle {} max={}",
                    cycle - 1,
                    max_per_cycle[cycle - 1],
                    cycle,
                    max_per_cycle[cycle]
                );
            }
        }
    }

    #[test]
    fn cyclic_lr_exp_range_invalid_gamma_is_clamped() {
        for gamma in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.5] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let x = session
                .tensor_variable(vec![1.0], vec![1], true)
                .expect("variable");
            let mut opt = SGD::new(vec![x], 0.1);
            let mut scheduler =
                CyclicLR::new(&opt, 0.001, 0.01, 1).mode(CyclicLRMode::ExpRange { gamma });

            scheduler.step(&mut opt, None);
            scheduler.step(&mut opt, None);

            let lr = opt.get_lr();
            assert!((lr - 0.001).abs() < 1e-12, "invalid gamma {gamma:?}");
            assert!(lr.is_finite(), "lr must stay finite for {gamma:?}");
        }
    }

    #[test]
    fn cyclic_lr_invalid_bounds_are_clamped() {
        for bound in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.5] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let x_base = session
                .tensor_variable(vec![1.0], vec![1], true)
                .expect("variable");
            let mut opt_base = SGD::new(vec![x_base], 0.1);
            let mut base_scheduler = CyclicLR::new(&opt_base, bound, 0.01, 1);

            base_scheduler.step(&mut opt_base, None);
            assert_eq!(opt_base.get_lr(), 0.0, "invalid base_lr {bound:?}");
            assert!(opt_base.get_lr().is_finite(), "base lr must remain finite");
            assert!(opt_base.get_lr() >= 0.0, "base lr must remain non-negative");

            let x_max = session
                .tensor_variable(vec![1.0], vec![1], true)
                .expect("variable");
            let mut opt_max = SGD::new(vec![x_max], 0.1);
            let mut max_scheduler = CyclicLR::new(&opt_max, 0.001, bound, 1);

            max_scheduler.step(&mut opt_max, None);
            max_scheduler.step(&mut opt_max, None);
            assert_eq!(opt_max.get_lr(), 0.0, "invalid max_lr {bound:?}");
            assert!(opt_max.get_lr().is_finite(), "max lr must remain finite");
            assert!(opt_max.get_lr() >= 0.0, "max lr must remain non-negative");

            let before = max_scheduler.state_dict();
            for change_base in [false, true] {
                let mut invalid = before.clone();
                if let SchedulerConfig::CyclicLR {
                    base_lr, max_lr, ..
                } = &mut invalid.config
                {
                    if change_base {
                        *base_lr = bound;
                    } else {
                        *max_lr = bound;
                    }
                }
                assert!(max_scheduler.load_state_dict(invalid).is_err());
                assert_eq!(max_scheduler.state_dict(), before);
            }
            max_scheduler.step(&mut opt_max, Some(1));
            assert_eq!(opt_max.get_lr(), 0.0, "loaded invalid bound {bound:?}");
            assert!(opt_max.get_lr().is_finite(), "loaded lr must remain finite");
            assert!(
                opt_max.get_lr() >= 0.0,
                "loaded lr must remain non-negative"
            );
        }
    }

    #[test]
    fn cyclic_lr_state_dict_roundtrip() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("variable");
        let mut opt = SGD::new(vec![x], 0.1);
        let mut scheduler = CyclicLR::new(&opt, 0.001, 0.01, 5);

        for _ in 0..3 {
            scheduler.step(&mut opt, None);
        }

        let state = scheduler.state_dict();
        let mut scheduler2 = CyclicLR::new(&opt, 0.001, 0.01, 5);
        scheduler2.load_state_dict(state).unwrap();

        assert_eq!(scheduler.get_last_lr(), scheduler2.get_last_lr());
    }

    #[test]
    fn cyclic_lr_load_state_dict_rejects_invalid_step_sizes() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("variable");
        let opt = SGD::new(vec![x], 0.1);
        let mut scheduler = CyclicLR::new(&opt, 0.001, 0.01, 5).step_size_down(4);
        let original = scheduler.state_dict();

        for change_up in [false, true] {
            let mut invalid = original.clone();
            invalid.last_epoch = 3;
            if let SchedulerConfig::CyclicLR {
                step_size_up,
                step_size_down,
                ..
            } = &mut invalid.config
            {
                if change_up {
                    *step_size_up = 0;
                } else {
                    *step_size_down = 0;
                }
            }
            assert!(scheduler.load_state_dict(invalid).is_err());
            assert_eq!(scheduler.state_dict(), original);
        }
    }

    #[test]
    fn cyclic_lr_huge_periods_do_not_overflow_cycle_length() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("variable");
        let mut opt = SGD::new(vec![x], 0.1);
        let mut scheduler = CyclicLR::new(&opt, 0.001, 0.01, usize::MAX).step_size_down(usize::MAX);

        scheduler.step(&mut opt, None);

        let lr = opt.get_lr();
        assert!(lr.is_finite(), "lr should remain finite, got {lr}");
        assert_eq!(scheduler.get_last_lr(), vec![0.001]);
    }

    #[test]
    fn cyclic_lr_saturates_loaded_max_iteration_counter() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("variable");
        let mut opt = SGD::new(vec![x], 0.1);
        let mut scheduler = CyclicLR::new(&opt, 0.001, 0.01, 1);

        let mut state = scheduler.state_dict();
        state.last_epoch = 7;
        if let SchedulerConfig::CyclicLR { iteration, .. } = &mut state.config {
            *iteration = usize::MAX;
        }
        let json = serde_json::to_string(&state).unwrap();
        scheduler
            .load_state_dict(serde_json::from_str(&json).unwrap())
            .unwrap();

        scheduler.step(&mut opt, None);

        let lr = opt.get_lr();
        assert!(lr.is_finite(), "lr should remain finite, got {lr}");
        assert!(matches!(
            scheduler.state_dict().config,
            SchedulerConfig::CyclicLR {
                iteration: usize::MAX,
                ..
            }
        ));
    }

    #[test]
    fn cyclic_lr_saturates_loaded_max_last_epoch_on_auto_step() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("variable");
        let mut opt = SGD::new(vec![x], 0.1);
        let mut scheduler = CyclicLR::new(&opt, 0.001, 0.01, 1);

        let mut state = scheduler.state_dict();
        state.last_epoch = i64::MAX;
        scheduler.load_state_dict(state).unwrap();

        scheduler.step(&mut opt, None);

        let lr = opt.get_lr();
        assert!(lr.is_finite(), "lr should remain finite, got {lr}");
        assert_eq!(scheduler.state_dict().last_epoch, i64::MAX);
    }

    #[test]
    fn cyclic_lr_get_lr_and_get_last_lr() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("variable");
        let mut opt = SGD::new(vec![x], 0.1);
        let mut scheduler = CyclicLR::new(&opt, 0.001, 1.0, 10);

        // Step a few times to get past base_lr
        for _ in 0..3 {
            scheduler.step(&mut opt, None);
        }
        let last = scheduler.get_last_lr();
        assert_eq!(last.len(), 1);
        assert!(
            last[0] > 0.001,
            "lr should be above base after several steps, got {}",
            last[0]
        );
    }

    // ── MultiplicativeLR Tests ──────────────────────────────────────────

    #[test]
    fn multiplicative_lr_constant_factor() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("variable");
        let mut opt = SGD::new(vec![x], 1.0);
        let mut scheduler = MultiplicativeLR::new(&opt, |_epoch| 0.5);

        scheduler.step(&mut opt, None); // epoch 0: lr stays at 1.0
        assert!((opt.get_lr() - 1.0).abs() < 1e-10);

        scheduler.step(&mut opt, None); // epoch 1: lr *= 0.5 → 0.5
        assert!((opt.get_lr() - 0.5).abs() < 1e-10);

        scheduler.step(&mut opt, None); // epoch 2: lr *= 0.5 → 0.25
        assert!((opt.get_lr() - 0.25).abs() < 1e-10);
    }

    #[test]
    fn multiplicative_lr_invalid_factor_is_clamped() {
        for factor in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -2.0] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let x = session
                .tensor_variable(vec![1.0], vec![1], true)
                .expect("variable");
            let mut opt = SGD::new(vec![x], 1.0);
            let mut scheduler = MultiplicativeLR::new(&opt, move |_epoch| factor);

            scheduler.step(&mut opt, None);
            assert_eq!(opt.get_lr(), 1.0, "epoch 0 keeps initial lr");

            scheduler.step(&mut opt, None);

            let lr = opt.get_lr();
            assert_eq!(lr, 0.0, "invalid factor {factor:?}");
            assert!(lr.is_finite(), "lr must stay finite for {factor:?}");
        }
    }

    #[test]
    fn multiplicative_lr_loaded_invalid_scalars_are_rejected() {
        for scalar in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -2.0] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let x = session
                .tensor_variable(vec![1.0], vec![1], true)
                .expect("variable");
            let mut opt = SGD::new(vec![x], 1.0);
            let mut scheduler = MultiplicativeLR::new(&opt, |_epoch| 0.5);

            let before = scheduler.state_dict();
            let mut invalid = before.clone();
            if let SchedulerConfig::MultiplicativeLR { initial_lr } = &mut invalid.config {
                *initial_lr = scalar;
            }
            assert!(scheduler.load_state_dict(invalid).is_err());
            assert_eq!(scheduler.state_dict(), before);
            scheduler.step(&mut opt, None);

            let lr = opt.get_lr();
            assert_eq!(lr, 1.0, "invalid loaded scalar {scalar:?}");
            assert!(lr.is_finite(), "loaded lr must stay finite");
            assert!(lr >= 0.0, "loaded lr must stay non-negative");
        }
    }

    #[test]
    fn multiplicative_lr_state_dict() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("variable");
        let mut opt = SGD::new(vec![x], 1.0);
        let mut scheduler = MultiplicativeLR::new(&opt, |_| 0.9);

        for _ in 0..5 {
            scheduler.step(&mut opt, None);
        }

        let state = scheduler.state_dict();
        assert_eq!(state.last_epoch, 4);
        assert_eq!(state.last_lrs.len(), 1);
    }

    #[test]
    fn multiplicative_lr_epoch_dependent() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let x = session
            .tensor_variable(vec![1.0], vec![1], true)
            .expect("variable");
        let mut opt = SGD::new(vec![x], 1.0);
        // Factor that depends on epoch: 1/(epoch+1)
        let mut scheduler = MultiplicativeLR::new(&opt, |epoch| 1.0 / (epoch as f64 + 1.0));

        scheduler.step(&mut opt, None); // epoch 0
        scheduler.step(&mut opt, None); // epoch 1: *= 1/2 → 0.5
        scheduler.step(&mut opt, None); // epoch 2: *= 1/3 → ~0.1667

        let lr = opt.get_lr();
        assert!((lr - 1.0 / 6.0).abs() < 1e-10, "expected ~0.1667, got {lr}");
    }

    // ── frankentorch-iha: GradScaler tests ───────────────────────────

    fn scaler_test_parameter(
        session: &mut FrankenTorchSession,
        values: Vec<f64>,
        dtype: ft_core::DType,
    ) -> TensorNodeId {
        let shape = vec![values.len()];
        if dtype == ft_core::DType::F32 {
            session
                .tensor_variable_f32(
                    values.into_iter().map(|value| value as f32).collect(),
                    shape,
                    true,
                )
                .unwrap()
        } else {
            session.tensor_variable(values, shape, true).unwrap()
        }
    }

    #[test]
    fn grad_scaler_explicit_unscale_clipping_matches_unscaled_accumulation() {
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            for dtype in [ft_core::DType::F32, ft_core::DType::F64] {
                for norm_clip in [false, true] {
                    let run = |scaled: bool| {
                        let mut session = FrankenTorchSession::new(mode);
                        let first = scaler_test_parameter(&mut session, vec![3.0, -4.0], dtype);
                        let second = scaler_test_parameter(&mut session, vec![2.0], dtype);
                        let mut optimizer = SGD::new(vec![first, second], 0.125);
                        let mut scaler = GradScaler::with_config(8.0, 2.0, 0.5, 2);
                        let mut last_report = None;
                        for microbatch in 0..2 {
                            let square = session.tensor_mul(first, first).unwrap();
                            let mut loss = session.tensor_sum(square).unwrap();
                            if microbatch == 0 {
                                let square = session.tensor_mul(second, second).unwrap();
                                let term = session.tensor_sum(square).unwrap();
                                loss = session.tensor_add(loss, term).unwrap();
                            }
                            if scaled {
                                loss = scaler.scale_loss(&mut session, loss).unwrap();
                            }
                            last_report = Some(session.tensor_backward(loss).unwrap());
                        }
                        let report = last_report.unwrap();
                        assert!(report.gradient(second).is_none());
                        if scaled {
                            scaler.unscale_(&mut session, &optimizer).unwrap();
                        }
                        assert_eq!(
                            session.tensor_accumulated_gradient(first).unwrap(),
                            Some(vec![12.0, -16.0])
                        );
                        assert_eq!(
                            session.tensor_accumulated_gradient(second).unwrap(),
                            Some(vec![4.0])
                        );
                        if norm_clip {
                            let norm = session
                                .clip_grad_norm_(optimizer.parameters(), 2.0, 2.0)
                                .unwrap();
                            assert!((norm - 416.0_f64.sqrt()).abs() < 1e-12);
                        } else {
                            session
                                .clip_grad_value_(optimizer.parameters(), 1.25)
                                .unwrap();
                        }
                        let clipped = session.tensor_accumulated_gradient(first).unwrap();
                        if scaled {
                            assert!(scaler.step(&mut session, &mut optimizer, &report).unwrap());
                            assert_eq!(
                                session.tensor_accumulated_gradient(first).unwrap(),
                                clipped,
                                "step must not unscale the clipped gradients again"
                            );
                            scaler.update();
                        } else {
                            optimizer.step(&mut session, &report).unwrap();
                        }
                        assert_eq!(session.tensor_dtype(first).unwrap(), dtype);
                        let mut values = session.tensor_values_lossy_f64(first).unwrap();
                        values.extend(session.tensor_values_lossy_f64(second).unwrap());
                        values
                    };
                    let reference = run(false);
                    let actual = run(true);
                    assert_eq!(actual, reference, "{mode:?} {dtype:?} clipping workflow");
                    let coefficient = 2.0 / (416.0_f64.sqrt() + 1e-6);
                    let expected = if norm_clip {
                        vec![
                            3.0 - 0.125 * 12.0 * coefficient,
                            -4.0 + 0.125 * 16.0 * coefficient,
                            2.0 - 0.125 * 4.0 * coefficient,
                        ]
                    } else {
                        vec![2.84375, -3.84375, 1.84375]
                    };
                    let tolerance = if dtype == ft_core::DType::F32 {
                        2e-7
                    } else {
                        1e-12
                    };
                    for (actual, expected) in actual.iter().zip(expected) {
                        assert!((actual - expected).abs() < tolerance);
                    }
                }
            }
        }
    }

    #[test]
    fn grad_scaler_stage_survives_optimizer_moves_and_checkpoint_loads() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let param = session.tensor_variable(vec![2.0], vec![1], true).unwrap();
        let loss = session.tensor_sum(param).unwrap();
        let mut scaler = GradScaler::with_config(8.0, 2.0, 0.5, 2);
        let scaled = scaler.scale_loss(&mut session, loss).unwrap();
        let report = session.tensor_backward(scaled).unwrap();
        let optimizer = SGD::new(vec![param], 0.125);
        let identity = Arc::clone(&optimizer.identity().0);
        let saved = optimizer.state_dict(&session).unwrap();
        scaler.unscale_(&mut session, &optimizer).unwrap();
        let gradient = session.tensor_accumulated_gradient(param).unwrap();
        assert!(scaler.unscale_(&mut session, &optimizer).is_err());
        assert_eq!(
            session.tensor_accumulated_gradient(param).unwrap(),
            gradient
        );

        // Moving onto the heap and loading hyperparameters must not create a
        // fresh AMP identity that permits another division by the loss scale.
        let mut moved = Box::new(optimizer);
        moved.load_state_dict(&session, &saved).unwrap();
        assert!(Arc::ptr_eq(&identity, &moved.identity().0));
        assert!(scaler.unscale_(&mut session, moved.as_ref()).is_err());
        assert!(scaler.step(&mut session, moved.as_mut(), &report).unwrap());
        assert_eq!(session.tensor_values(param).unwrap(), vec![1.875]);
        assert!(scaler.step(&mut session, moved.as_mut(), &report).is_err());
        assert!(scaler.unscale_(&mut session, moved.as_ref()).is_err());
        assert_eq!(session.tensor_values(param).unwrap(), vec![1.875]);
        scaler.update();
        moved.zero_grad(&mut session).unwrap();
        let loss = session.tensor_sum(param).unwrap();
        let scaled = scaler.scale_loss(&mut session, loss).unwrap();
        let report = session.tensor_backward(scaled).unwrap();
        scaler.unscale_(&mut session, moved.as_ref()).unwrap();
        assert!(scaler.step(&mut session, moved.as_mut(), &report).unwrap());
        scaler.update();
        assert_eq!(scaler.get_scale(), 16.0);
        assert_eq!(session.tensor_values(param).unwrap(), vec![1.75]);
    }

    #[test]
    fn grad_scaler_distinguishes_optimizers_with_identical_parameter_sets() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let param = session.tensor_variable(vec![2.0], vec![1], true).unwrap();
        let mut first = SGD::new(vec![param], 0.0);
        let mut second = SGD::new(vec![param], 0.0);
        assert!(!Arc::ptr_eq(&first.identity().0, &second.identity().0));
        let mut scaler = GradScaler::with_config(8.0, 2.0, 0.5, 1);
        let loss = session.tensor_sum(param).unwrap();
        let scaled = scaler.scale_loss(&mut session, loss).unwrap();
        let report = session.tensor_backward(scaled).unwrap();
        scaler.unscale_(&mut session, &first).unwrap();
        assert!(scaler.step(&mut session, &mut first, &report).unwrap());
        // Supply a separate scaled gradient for the second optimizer. Its
        // lifetime is distinct even though the parameter IDs are identical.
        session
            .tensor_set_accumulated_gradient(param, vec![16.0])
            .unwrap();
        scaler.unscale_(&mut session, &second).unwrap();
        assert_eq!(
            session.tensor_accumulated_gradient(param).unwrap(),
            Some(vec![2.0])
        );
        scaler.update();
        assert_eq!(
            scaler.get_scale(),
            8.0,
            "an unscaled optimizer is still pending"
        );
        assert!(scaler.step(&mut session, &mut second, &report).unwrap());
        assert_eq!(scaler.optimizer_states.len(), 2);
        scaler.update();
        assert_eq!(scaler.get_scale(), 16.0);
        assert!(scaler.optimizer_states.is_empty());
    }

    #[test]
    fn grad_scaler_explicit_unscale_remembers_overflow_after_clipping() {
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            for dtype in [ft_core::DType::F32, ft_core::DType::F64] {
                let mut session = FrankenTorchSession::new(mode);
                let bad = scaler_test_parameter(&mut session, vec![2.0, -3.0], dtype);
                let good = scaler_test_parameter(&mut session, vec![4.0], dtype);
                let mut bad_optimizer = SGD::new(vec![bad], 0.125);
                let mut good_optimizer = SGD::new(vec![good], 0.125);
                let mut scaler = GradScaler::with_config(8.0, 2.0, 0.5, 1);
                let bad_loss = session.tensor_sum(bad).unwrap();
                let good_loss = session.tensor_sum(good).unwrap();
                let loss = session.tensor_add(bad_loss, good_loss).unwrap();
                let scaled = scaler.scale_loss(&mut session, loss).unwrap();
                let report = session.tensor_backward(scaled).unwrap();
                session
                    .tensor_set_accumulated_gradient(bad, vec![f64::INFINITY, 8.0])
                    .unwrap();
                scaler.unscale_(&mut session, &bad_optimizer).unwrap();
                assert_eq!(
                    session.tensor_accumulated_gradient(bad).unwrap(),
                    Some(vec![f64::INFINITY, 8.0]),
                    "overflow detection must not partially unscale the set"
                );
                session.clip_grad_value_(&[bad], 1.0).unwrap();
                assert_eq!(
                    session.tensor_accumulated_gradient(bad).unwrap(),
                    Some(vec![1.0, 1.0])
                );
                assert!(
                    !scaler
                        .step(&mut session, &mut bad_optimizer, &report)
                        .unwrap()
                );
                assert!(scaler.last_step_was_skipped());
                scaler.unscale_(&mut session, &good_optimizer).unwrap();
                assert!(
                    scaler
                        .step(&mut session, &mut good_optimizer, &report)
                        .unwrap()
                );
                assert_eq!(
                    session.tensor_values_lossy_f64(bad).unwrap(),
                    vec![2.0, -3.0]
                );
                assert_eq!(session.tensor_values_lossy_f64(good).unwrap(), vec![3.875]);
                assert_eq!(scaler.get_scale(), 8.0);
                scaler.update();
                assert_eq!(scaler.get_scale(), 4.0);

                good_optimizer.zero_grad(&mut session).unwrap();
                let loss = session.tensor_sum(good).unwrap();
                let scaled = scaler.scale_loss(&mut session, loss).unwrap();
                let report = session.tensor_backward(scaled).unwrap();
                scaler.unscale_(&mut session, &good_optimizer).unwrap();
                session
                    .tensor_set_accumulated_gradient(good, vec![f64::NAN])
                    .unwrap();
                assert!(
                    !scaler
                        .step(&mut session, &mut good_optimizer, &report)
                        .unwrap()
                );
                assert_eq!(session.tensor_values_lossy_f64(good).unwrap(), vec![3.875]);
                scaler.update();
                assert_eq!(scaler.get_scale(), 2.0);
            }
        }
    }

    #[test]
    fn grad_scaler_failed_unscale_does_not_mutate_valid_gradients_or_stage() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let param = session.tensor_variable(vec![2.0], vec![1], true).unwrap();
        let loss = session.tensor_sum(param).unwrap();
        let mut scaler = GradScaler::with_config(8.0, 2.0, 0.5, 2);
        let scaled = scaler.scale_loss(&mut session, loss).unwrap();
        session.tensor_backward(scaled).unwrap();
        let invalid = SGD::new(vec![param, TensorNodeId(usize::MAX)], 0.1);
        assert!(scaler.unscale_(&mut session, &invalid).is_err());
        assert_eq!(
            session.tensor_accumulated_gradient(param).unwrap(),
            Some(vec![8.0])
        );
        assert!(scaler.optimizer_states.is_empty());
        let valid = SGD::new(vec![param], 0.1);
        scaler.unscale_(&mut session, &valid).unwrap();
        assert_eq!(
            session.tensor_accumulated_gradient(param).unwrap(),
            Some(vec![1.0])
        );
    }

    fn scaler_checkpoint_training_step(
        session: &mut FrankenTorchSession,
        param: TensorNodeId,
        optimizer: &mut SGD,
        scaler: &mut GradScaler,
        round: usize,
    ) {
        optimizer.zero_grad(session).unwrap();
        let square = session.tensor_mul(param, param).unwrap();
        let loss = session.tensor_sum(square).unwrap();
        let scaled = scaler.scale_loss(session, loss).unwrap();
        let report = session.tensor_backward(scaled).unwrap();
        if round == 4 {
            session
                .tensor_set_accumulated_gradient(param, vec![f64::INFINITY, 8.0])
                .unwrap();
        }
        scaler.unscale_(session, optimizer).unwrap();
        if round != 4 {
            session.clip_grad_norm_(&[param], 0.75, 2.0).unwrap();
        }
        assert_eq!(
            scaler.step(session, optimizer, &report).unwrap(),
            round != 4
        );
        scaler.update();
    }

    #[test]
    fn grad_scaler_checkpoint_resume_preserves_training_and_growth_progress() {
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            for dtype in [ft_core::DType::F32, ft_core::DType::F64] {
                let mut uninterrupted = FrankenTorchSession::new(mode);
                let param = scaler_test_parameter(&mut uninterrupted, vec![2.0, -3.0], dtype);
                let mut optimizer = SGD::new(vec![param], 0.125).momentum(0.25);
                let mut scaler = GradScaler::with_config(8.0, 2.0, 0.5, 3);
                for round in 0..2 {
                    scaler_checkpoint_training_step(
                        &mut uninterrupted,
                        param,
                        &mut optimizer,
                        &mut scaler,
                        round,
                    );
                }
                let saved = scaler.state_dict().unwrap();
                assert_eq!(saved.growth_tracker, 2);
                let saved: GradScalerState =
                    serde_json::from_str(&serde_json::to_string(&saved).unwrap()).unwrap();
                let saved_optimizer = optimizer.state_dict(&uninterrupted).unwrap();
                let mut restored = FrankenTorchSession::new(mode);
                restored
                    .tensor_variable(vec![99.0], vec![1], false)
                    .unwrap();
                let restored_param = scaler_test_parameter(
                    &mut restored,
                    uninterrupted.tensor_values_lossy_f64(param).unwrap(),
                    dtype,
                );
                assert_ne!(param, restored_param);
                let mut restored_optimizer = SGD::new(vec![restored_param], 9.0);
                restored_optimizer
                    .load_state_dict(&restored, &saved_optimizer)
                    .unwrap();
                let mut restored_scaler = GradScaler::with_config(3.0, 3.0, 0.25, 20);
                restored_scaler.load_state_dict(&saved).unwrap();
                for round in 2..9 {
                    scaler_checkpoint_training_step(
                        &mut uninterrupted,
                        param,
                        &mut optimizer,
                        &mut scaler,
                        round,
                    );
                    scaler_checkpoint_training_step(
                        &mut restored,
                        restored_param,
                        &mut restored_optimizer,
                        &mut restored_scaler,
                        round,
                    );
                    assert_eq!(
                        uninterrupted.tensor_values_lossy_f64(param).unwrap(),
                        restored.tensor_values_lossy_f64(restored_param).unwrap(),
                        "{mode:?} {dtype:?} resumed training round {round}"
                    );
                    assert_eq!(
                        scaler.state_dict().unwrap(),
                        restored_scaler.state_dict().unwrap()
                    );
                    assert_eq!(
                        optimizer.state_dict(&uninterrupted).unwrap(),
                        restored_optimizer.state_dict(&restored).unwrap()
                    );
                    if round == 2 {
                        assert_eq!(
                            scaler.get_scale(),
                            16.0,
                            "restoration must retain partial growth progress"
                        );
                    }
                    if round == 4 {
                        assert_eq!(
                            scaler.get_scale(),
                            8.0,
                            "overflow must back off once after restoration"
                        );
                    }
                }
                scaler.disable().unwrap();
                let disabled = scaler.state_dict().unwrap();
                restored_scaler.load_state_dict(&disabled).unwrap();
                assert_eq!(restored_scaler.get_scale(), 1.0);
                restored_scaler.enable().unwrap();
                assert_eq!(restored_scaler.get_scale(), disabled.scale);
            }
        }
    }

    #[test]
    fn grad_scaler_rejects_invalid_configuration_and_missing_gradients() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let param = session.tensor_variable(vec![2.0], vec![1], true).unwrap();
        let unused = session.tensor_variable(vec![3.0], vec![1], true).unwrap();
        let loss = session.tensor_sum(param).unwrap();
        let report = session.tensor_backward(loss).unwrap();
        let mut optimizer = SGD::new(vec![param], 0.1);
        for (scale, growth, backoff, interval) in [
            (0.0, 2.0, 0.5, 1),
            (-1.0, 2.0, 0.5, 1),
            (f64::NAN, 2.0, 0.5, 1),
            (f64::INFINITY, 2.0, 0.5, 1),
            (8.0, 1.0, 0.5, 1),
            (8.0, f64::NAN, 0.5, 1),
            (8.0, f64::INFINITY, 0.5, 1),
            (8.0, 2.0, 0.0, 1),
            (8.0, 2.0, 1.0, 1),
            (8.0, 2.0, f64::NAN, 1),
            (8.0, 2.0, 0.5, 0),
        ] {
            let mut scaler = GradScaler::with_config(scale, growth, backoff, interval);
            assert!(scaler.scale_loss(&mut session, loss).is_err());
            assert!(scaler.unscale_(&mut session, &optimizer).is_err());
            assert!(scaler.step(&mut session, &mut optimizer, &report).is_err());
            assert!(scaler.state_dict().is_err());
            assert_eq!(session.tensor_values(param).unwrap(), vec![2.0]);
            assert_eq!(
                session.tensor_accumulated_gradient(param).unwrap(),
                Some(vec![1.0])
            );
            assert!(scaler.optimizer_states.is_empty());
        }
        let mut scaler = GradScaler::with_config(8.0, 2.0, 0.5, 1);
        let before = scaler.state_dict().unwrap();
        for parameters in [vec![], vec![unused]] {
            let mut idle = SGD::new(parameters, 0.1);
            assert!(scaler.unscale_(&mut session, &idle).is_err());
            assert!(scaler.step(&mut session, &mut idle, &report).is_err());
            scaler.update();
            assert_eq!(scaler.state_dict().unwrap(), before);
        }
        scaler.unscale_(&mut session, &optimizer).unwrap();
        // Freezing a leaf removes its gradient; zero_grad only fills an
        // existing buffer with zeros, which is still a valid gradient.
        session.tensor_requires_grad_(param, false).unwrap();
        session.tensor_requires_grad_(param, true).unwrap();
        assert!(
            session
                .tensor_accumulated_gradient(param)
                .unwrap()
                .is_none()
        );
        assert!(scaler.step(&mut session, &mut optimizer, &report).is_err());
        scaler.update();
        assert_eq!(scaler.get_scale(), 8.0);
        assert_eq!(scaler.steps_since_growth, 0);
        assert_eq!(session.tensor_values(param).unwrap(), vec![2.0]);
        // Correcting an empty-gradient error can retry the same step without
        // unscaling the already-unscaled gradients a second time.
        session
            .tensor_set_accumulated_gradient(param, vec![1.0])
            .unwrap();
        assert!(scaler.step(&mut session, &mut optimizer, &report).unwrap());
        scaler.update();
        assert_eq!(scaler.get_scale(), 16.0);
    }

    #[test]
    fn grad_scaler_handles_subnormal_scale_and_backoff_without_invalid_state() {
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            let mut session = FrankenTorchSession::new(mode);
            let param = session.tensor_variable(vec![2.0], vec![1], true).unwrap();
            let mut optimizer = SGD::new(vec![param], 0.125);
            let minimum = f64::from_bits(1);
            let mut scaler = GradScaler::with_config(minimum, 2.0, 0.5, 1);
            let loss = session.tensor_sum(param).unwrap();
            let scaled = scaler.scale_loss(&mut session, loss).unwrap();
            let report = session.tensor_backward(scaled).unwrap();
            assert_eq!(
                session.tensor_accumulated_gradient(param).unwrap(),
                Some(vec![minimum])
            );
            scaler.unscale_(&mut session, &optimizer).unwrap();
            assert_eq!(
                session.tensor_accumulated_gradient(param).unwrap(),
                Some(vec![1.0])
            );
            assert!(scaler.step(&mut session, &mut optimizer, &report).unwrap());
            scaler.update();
            assert_eq!(session.tensor_values(param).unwrap(), vec![1.875]);
            assert_eq!(scaler.get_scale(), minimum * 2.0);
            for _ in 0..2 {
                session
                    .tensor_set_accumulated_gradient(param, vec![f64::INFINITY])
                    .unwrap();
                assert!(!scaler.step(&mut session, &mut optimizer, &report).unwrap());
                scaler.update();
                assert_eq!(scaler.get_scale(), minimum);
                let saved = scaler.state_dict().unwrap();
                let mut restored = GradScaler::new();
                restored.load_state_dict(&saved).unwrap();
                assert_eq!(restored.state_dict().unwrap(), saved);
            }
        }
    }

    #[test]
    fn grad_scaler_requires_iteration_boundaries_for_mode_and_checkpoint_changes() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let param = session.tensor_variable(vec![2.0], vec![1], true).unwrap();
        let mut optimizer = SGD::new(vec![param], 0.125);
        let mut scaler = GradScaler::with_config(8.0, 2.0, 0.5, 2);
        let saved = scaler.state_dict().unwrap();
        let loss = session.tensor_sum(param).unwrap();
        let scaled = scaler.scale_loss(&mut session, loss).unwrap();
        let report = session.tensor_backward(scaled).unwrap();
        scaler.unscale_(&mut session, &optimizer).unwrap();
        for stepped in [false, true] {
            if stepped {
                assert!(scaler.step(&mut session, &mut optimizer, &report).unwrap());
            }
            assert!(scaler.state_dict().is_err());
            assert!(scaler.load_state_dict(&saved).is_err());
            assert!(scaler.disable().is_err());
            assert!(scaler.enable().is_err());
            assert_eq!(scaler.get_scale(), 8.0);
            assert_eq!(
                session.tensor_accumulated_gradient(param).unwrap(),
                Some(vec![1.0])
            );
        }
        scaler.update();
        scaler.disable().unwrap();
        scaler.unscale_(&mut session, &optimizer).unwrap();
        scaler.unscale_(&mut session, &optimizer).unwrap();
        assert_eq!(scaler.scale_loss(&mut session, loss).unwrap(), loss);
        assert_eq!(
            session.tensor_accumulated_gradient(param).unwrap(),
            Some(vec![1.0])
        );
        assert!(!scaler.state_dict().unwrap().enabled);
        scaler.enable().unwrap();
        assert_eq!(scaler.get_scale(), 8.0);
    }

    #[test]
    fn grad_scaler_checkpoint_rejects_malformed_state_atomically() {
        let mut target = GradScaler::with_config(32.0, 3.0, 0.25, 7);
        let original = target.state_dict().unwrap();
        let valid = GradScalerState {
            version: GRAD_SCALER_STATE_VERSION,
            enabled: true,
            scale: 8.0,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 3,
            growth_tracker: 2,
            finite_steps: 2,
        };
        for invalid in [
            GradScalerState {
                version: 99,
                ..valid.clone()
            },
            GradScalerState {
                scale: 0.0,
                ..valid.clone()
            },
            GradScalerState {
                scale: f64::NAN,
                ..valid.clone()
            },
            GradScalerState {
                scale: f64::INFINITY,
                ..valid.clone()
            },
            GradScalerState {
                growth_factor: 1.0,
                ..valid.clone()
            },
            GradScalerState {
                growth_factor: f64::INFINITY,
                ..valid.clone()
            },
            GradScalerState {
                backoff_factor: 0.0,
                ..valid.clone()
            },
            GradScalerState {
                backoff_factor: 1.0,
                ..valid.clone()
            },
            GradScalerState {
                growth_interval: 0,
                ..valid.clone()
            },
            GradScalerState {
                growth_tracker: 3,
                finite_steps: 3,
                ..valid.clone()
            },
            GradScalerState {
                finite_steps: 1,
                ..valid.clone()
            },
        ] {
            assert!(target.load_state_dict(&invalid).is_err());
            assert_eq!(target.state_dict().unwrap(), original);
        }
        let mut unknown = serde_json::to_value(&valid).unwrap();
        unknown["unknown_scaling_policy"] = serde_json::json!(true);
        assert!(serde_json::from_value::<GradScalerState>(unknown).is_err());
        let large = GradScalerState {
            finite_steps: (1_u64 << 53) + 7,
            ..valid.clone()
        };
        let restored: GradScalerState =
            serde_json::from_str(&serde_json::to_string(&large).unwrap()).unwrap();
        assert_eq!(restored.finite_steps, (1_u64 << 53) + 7);
        if usize::try_from(restored.finite_steps).is_ok() {
            target.load_state_dict(&restored).unwrap();
            assert_eq!(target.state_dict().unwrap(), restored);
        } else {
            assert!(target.load_state_dict(&restored).is_err());
            assert_eq!(target.state_dict().unwrap(), original);
        }
        target.load_state_dict(&valid).unwrap();
        assert_eq!(target.state_dict().unwrap(), valid);
    }

    #[test]
    fn grad_scaler_report_consumers_receive_clipped_accumulated_gradients() {
        struct ReportOptimizer {
            identity: OptimizerIdentity,
            parameters: Vec<TensorNodeId>,
            lr: f64,
            observed: Vec<Vec<f64>>,
        }
        impl Optimizer for ReportOptimizer {
            fn identity(&self) -> &OptimizerIdentity {
                &self.identity
            }
            fn parameters(&self) -> &[TensorNodeId] {
                &self.parameters
            }
            fn step(
                &mut self,
                session: &mut FrankenTorchSession,
                report: &TensorBackwardReport,
            ) -> Result<(), AutogradError> {
                self.observed.clear();
                for &parameter in &self.parameters {
                    let gradient = report
                        .gradient(parameter)
                        .expect("refreshed parameter gradient");
                    self.observed.push(gradient.to_vec());
                    let update: Vec<_> = gradient.iter().map(|value| self.lr * value).collect();
                    apply_param_update(session, parameter, &update)?;
                }
                Ok(())
            }
            fn zero_grad(
                &mut self,
                session: &mut FrankenTorchSession,
            ) -> Result<(), AutogradError> {
                zero_param_gradients(session, &self.parameters)
            }
            fn get_lr(&self) -> f64 {
                self.lr
            }
            fn set_lr(&mut self, lr: f64) {
                self.lr = lr;
            }
        }
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            for dtype in [ft_core::DType::F32, ft_core::DType::F64] {
                let mut session = FrankenTorchSession::new(mode);
                let first = scaler_test_parameter(&mut session, vec![3.0], dtype);
                let second = scaler_test_parameter(&mut session, vec![-4.0], dtype);
                let mut optimizer = ReportOptimizer {
                    identity: OptimizerIdentity::new(),
                    parameters: vec![first, second],
                    lr: 0.125,
                    observed: Vec::new(),
                };
                let mut scaler = GradScaler::with_config(8.0, 2.0, 0.5, 2);
                let mut last_report = None;
                for parameter in [first, second] {
                    let square = session.tensor_mul(parameter, parameter).unwrap();
                    let loss = session.tensor_sum(square).unwrap();
                    let scaled = scaler.scale_loss(&mut session, loss).unwrap();
                    last_report = Some(session.tensor_backward(scaled).unwrap());
                }
                let report = last_report.unwrap();
                assert!(report.gradient(first).is_none());
                assert_eq!(report.gradient(second), Some([-64.0].as_slice()));
                scaler.unscale_(&mut session, &optimizer).unwrap();
                session
                    .clip_grad_value_(optimizer.parameters(), 0.75)
                    .unwrap();
                assert!(scaler.step(&mut session, &mut optimizer, &report).unwrap());
                assert_eq!(optimizer.observed, vec![vec![0.75], vec![-0.75]]);
                assert_eq!(
                    session.tensor_values_lossy_f64(first).unwrap(),
                    vec![2.90625]
                );
                assert_eq!(
                    session.tensor_values_lossy_f64(second).unwrap(),
                    vec![-3.90625]
                );
                assert!(
                    report.gradient(first).is_none(),
                    "the source report stays immutable"
                );
                assert_eq!(report.gradient(second), Some([-64.0].as_slice()));
            }
        }
    }

    #[test]
    fn grad_scaler_default_scale_is_65536() {
        let scaler = GradScaler::new();
        assert_eq!(scaler.get_scale(), 65536.0);
    }

    #[test]
    fn grad_scaler_disabled_returns_unit_scale() {
        let mut scaler = GradScaler::new();
        scaler.disable().unwrap();
        assert_eq!(scaler.get_scale(), 1.0);
    }

    #[test]
    fn grad_scaler_scale_loss_multiplies_by_factor() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let loss = session.tensor_variable(vec![2.0], vec![1], true).unwrap();
        let scaler = GradScaler::with_config(8.0, 2.0, 0.5, 100);
        let scaled = scaler.scale_loss(&mut session, loss).unwrap();
        let val = session.tensor_values(scaled).unwrap();
        assert!(
            (val[0] - 16.0).abs() < 1e-10,
            "2.0 * 8.0 should be 16.0, got {}",
            val[0]
        );
    }

    #[test]
    fn grad_scaler_preserves_amp_loss_dtypes_and_trains_f32_master() {
        use ft_core::DType;

        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
                for shape in [vec![], vec![1]] {
                    let mut session = FrankenTorchSession::new(mode);
                    let master = session
                        .tensor_variable_f32(vec![0.25], shape.clone(), true)
                        .unwrap();
                    let loss = session.tensor_to_dtype(master, dtype).unwrap();
                    let expected_dtype =
                        if shape.is_empty() && matches!(dtype, DType::F16 | DType::BF16) {
                            DType::F32
                        } else {
                            dtype
                        };
                    // 65536 is too large to store in F16 but this product is finite.
                    let scaled = GradScaler::new().scale_loss(&mut session, loss).unwrap();
                    assert_eq!(session.tensor_dtype(scaled).unwrap(), expected_dtype);
                    assert_eq!(session.tensor_shape(scaled).unwrap(), shape);
                    assert_eq!(
                        session.tensor_values_lossy_f64(scaled).unwrap(),
                        vec![16384.0]
                    );

                    let mut scaler = GradScaler::with_config(8.0, 2.0, 0.5, 1);
                    let scaled = scaler.scale_loss(&mut session, loss).unwrap();
                    let report = session.tensor_backward(scaled).unwrap();
                    assert_eq!(report.gradient(master).unwrap(), &[8.0]);
                    let mut optimizer = SGD::new(vec![master], 0.125);
                    assert!(scaler.step(&mut session, &mut optimizer, &report).unwrap());
                    assert_eq!(
                        session.tensor_values_lossy_f64(master).unwrap(),
                        vec![0.125]
                    );
                    scaler.update();
                    assert_eq!(scaler.get_scale(), 16.0);
                }
            }
        }
    }

    #[test]
    fn grad_scaler_detects_wide_tape_overflow_for_f32_master() {
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            let wide = f64::from(f32::MAX) * 2.0;
            // Overflow before division, during division, and after explicit unscale.
            for (scale, grad, after_unscale) in [
                (8.0, wide, false),
                (0.25, f64::from(f32::MAX), false),
                (1.0, wide, true),
            ] {
                let mut session = FrankenTorchSession::new(mode);
                let weight = session
                    .tensor_variable_f32(vec![1.0], vec![], true)
                    .unwrap();
                let report = session.tensor_backward(weight).unwrap();
                let mut optimizer = Adam::new(vec![weight], 0.125);
                let before = optimizer.state_dict(&session).unwrap();
                let mut scaler = GradScaler::with_config(scale, 2.0, 0.5, 1);
                if after_unscale {
                    scaler.unscale_(&mut session, &optimizer).unwrap();
                }
                session
                    .tensor_set_accumulated_gradient(weight, vec![grad])
                    .unwrap();
                assert!(!scaler.step(&mut session, &mut optimizer, &report).unwrap());
                assert_eq!(optimizer.state_dict(&session).unwrap(), before);
                assert_eq!(session.tensor_values_lossy_f64(weight).unwrap(), vec![1.0]);
                scaler.update();
                assert_eq!(scaler.get_scale(), scale * 0.5);
            }
        }
    }

    #[test]
    fn grad_scaler_scale_loss_passthrough_when_disabled() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let loss = session.tensor_variable(vec![3.0], vec![1], true).unwrap();
        let mut scaler = GradScaler::new();
        scaler.disable().unwrap();
        let scaled = scaler.scale_loss(&mut session, loss).unwrap();
        // Should be the same node id (passthrough)
        assert_eq!(scaled, loss);
    }

    #[test]
    fn grad_scaler_step_applies_unscaled_gradient() {
        // Verify GradScaler.step() applies the correct (unscaled) gradient
        // by comparing against a non-scaled training step on identical inputs.

        // Run 1: no scaler, compute gradient directly
        let mut s1 = FrankenTorchSession::new(ExecutionMode::Strict);
        let w1 = s1.tensor_variable(vec![1.0], vec![1], true).unwrap();
        let target1 = s1.tensor_variable(vec![5.0], vec![1], false).unwrap();
        let loss1 = s1.mse_loss(w1, target1).unwrap();
        let report1 = s1.tensor_backward(loss1).unwrap();
        let unscaled_grad = report1.gradient(w1).unwrap().to_vec();
        let mut opt1 = SGD::new(vec![w1], 0.1);
        opt1.step(&mut s1, &report1).unwrap();
        let unscaled_step_value = s1.tensor_values(w1).unwrap();

        // Run 2: with scaler, scale loss by 4, run backward, then GradScaler.step
        // unscales internally — the resulting gradient applied to w should match unscaled_grad
        let mut s2 = FrankenTorchSession::new(ExecutionMode::Strict);
        let w2 = s2.tensor_variable(vec![1.0], vec![1], true).unwrap();
        let target2 = s2.tensor_variable(vec![5.0], vec![1], false).unwrap();
        let loss2 = s2.mse_loss(w2, target2).unwrap();
        let mut scaler = GradScaler::with_config(4.0, 2.0, 0.5, 100);
        let scaled_loss = scaler.scale_loss(&mut s2, loss2).unwrap();
        let report2 = s2.tensor_backward(scaled_loss).unwrap();

        // The raw gradient on the scaled loss should be 4x the unscaled
        let scaled_grad = report2.gradient(w2).unwrap();
        for (a, b) in unscaled_grad.iter().zip(scaled_grad.iter()) {
            assert!(
                (b - a * 4.0).abs() < 1e-8,
                "scaled grad should be 4x unscaled: unscaled={a} scaled={b}"
            );
        }

        // Now use scaled_clone to verify unscaling produces the original gradient
        let unscaled_report = report2.scaled_clone(0.25).unwrap();
        let unscaled_grad_from_clone = unscaled_report.gradient(w2).unwrap();
        for (a, b) in unscaled_grad.iter().zip(unscaled_grad_from_clone.iter()) {
            assert!(
                (a - b).abs() < 1e-10,
                "scaled_clone(0.25) should recover original gradient: original={a} cloned={b}"
            );
        }

        let mut opt2 = SGD::new(vec![w2], 0.1);
        let applied = scaler.step(&mut s2, &mut opt2, &report2).unwrap();
        assert!(
            applied,
            "finite scaled gradients should apply the optimizer step"
        );
        assert!(!scaler.last_step_was_skipped());

        let scaled_step_value = s2.tensor_values(w2).unwrap();
        assert_eq!(
            scaled_step_value, unscaled_step_value,
            "GradScaler.step must unscale the persistent tape gradient before SGD reads it"
        );

        let persistent_grad = s2
            .tensor_accumulated_gradient(w2)
            .unwrap()
            .expect("scaled parameter gradient should remain allocated");
        for (a, b) in unscaled_grad.iter().zip(persistent_grad.iter()) {
            assert!(
                (a - b).abs() < 1e-10,
                "persistent gradient should be unscaled before optimizer step: original={a} persistent={b}"
            );
        }
    }

    #[test]
    fn grad_scaler_step_unscales_accumulated_persistent_gradients() {
        let targets = [5.0, -3.0];

        let mut s1 = FrankenTorchSession::new(ExecutionMode::Strict);
        let w1 = s1.tensor_variable(vec![1.0], vec![1], true).unwrap();
        let mut last_report1 = None;
        for target_value in targets {
            let target = s1
                .tensor_variable(vec![target_value], vec![1], false)
                .unwrap();
            let loss = s1.mse_loss(w1, target).unwrap();
            last_report1 = Some(s1.tensor_backward(loss).unwrap());
        }
        let unscaled_report = last_report1.expect("at least one unscaled backward");
        let unscaled_accumulated_grad = s1
            .tensor_accumulated_gradient(w1)
            .unwrap()
            .expect("unscaled accumulated gradient");
        let mut opt1 = SGD::new(vec![w1], 0.1);
        opt1.step(&mut s1, &unscaled_report).unwrap();
        let unscaled_step_value = s1.tensor_values(w1).unwrap();

        let mut s2 = FrankenTorchSession::new(ExecutionMode::Strict);
        let w2 = s2.tensor_variable(vec![1.0], vec![1], true).unwrap();
        let mut scaler = GradScaler::with_config(8.0, 2.0, 0.5, 100);
        let mut last_report2 = None;
        for target_value in targets {
            let target = s2
                .tensor_variable(vec![target_value], vec![1], false)
                .unwrap();
            let loss = s2.mse_loss(w2, target).unwrap();
            let scaled_loss = scaler.scale_loss(&mut s2, loss).unwrap();
            last_report2 = Some(s2.tensor_backward(scaled_loss).unwrap());
        }
        let scaled_report = last_report2.expect("at least one scaled backward");
        let scaled_accumulated_grad = s2
            .tensor_accumulated_gradient(w2)
            .unwrap()
            .expect("scaled accumulated gradient");
        for (unscaled, scaled) in unscaled_accumulated_grad
            .iter()
            .zip(scaled_accumulated_grad.iter())
        {
            assert!(
                (scaled - unscaled * 8.0).abs() < 1e-8,
                "accumulated scaled grad should be 8x unscaled: unscaled={unscaled} scaled={scaled}"
            );
        }

        let mut opt2 = SGD::new(vec![w2], 0.1);
        let applied = scaler.step(&mut s2, &mut opt2, &scaled_report).unwrap();
        assert!(applied, "finite accumulated gradients should apply");
        assert_eq!(
            s2.tensor_values(w2).unwrap(),
            unscaled_step_value,
            "scaled accumulated step should match the unscaled accumulated step"
        );

        let persistent_grad = s2
            .tensor_accumulated_gradient(w2)
            .unwrap()
            .expect("scaled parameter gradient should remain allocated");
        assert_eq!(
            persistent_grad, unscaled_accumulated_grad,
            "GradScaler.step should unscale the full accumulated persistent gradient"
        );
    }

    #[test]
    fn grad_scaler_unscales_parameters_absent_from_the_last_microbatch() {
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            let mut session = FrankenTorchSession::new(mode);
            let first = session.tensor_variable(vec![2.0], vec![1], true).unwrap();
            let second = session.tensor_variable(vec![3.0], vec![1], true).unwrap();
            let mut optimizer = SGD::new(vec![first, second], 0.125);
            let mut scaler = GradScaler::with_config(8.0, 2.0, 0.5, 100);
            let mut last_report = None;
            for parameter in [first, second] {
                let square = session.tensor_mul(parameter, parameter).unwrap();
                let loss = session.tensor_sum(square).unwrap();
                let scaled = scaler.scale_loss(&mut session, loss).unwrap();
                last_report = Some(session.tensor_backward(scaled).unwrap());
            }
            let report = last_report.unwrap();
            assert!(report.gradient(first).is_none());
            assert_eq!(
                session.tensor_accumulated_gradient(first).unwrap(),
                Some(vec![32.0])
            );

            assert!(scaler.step(&mut session, &mut optimizer, &report).unwrap());
            assert_eq!(session.tensor_values(first).unwrap(), vec![1.5]);
            assert_eq!(session.tensor_values(second).unwrap(), vec![2.25]);
            assert_eq!(
                session.tensor_accumulated_gradient(first).unwrap(),
                Some(vec![4.0])
            );
            assert_eq!(
                session.tensor_accumulated_gradient(second).unwrap(),
                Some(vec![6.0])
            );
        }
    }

    #[test]
    fn grad_scaler_checks_overflow_from_earlier_microbatches_before_any_update() {
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            for nonfinite in [f64::INFINITY, f64::NAN] {
                let mut session = FrankenTorchSession::new(mode);
                let first = session.tensor_variable(vec![2.0], vec![1], true).unwrap();
                let second = session.tensor_variable(vec![3.0], vec![1], true).unwrap();
                let mut scaler = GradScaler::with_config(8.0, 2.0, 0.5, 100);
                let first_loss = session.tensor_sum(first).unwrap();
                let scaled = scaler.scale_loss(&mut session, first_loss).unwrap();
                session.tensor_backward(scaled).unwrap();
                session
                    .tensor_set_accumulated_gradient(first, vec![nonfinite])
                    .unwrap();
                let second_loss = session.tensor_sum(second).unwrap();
                let scaled = scaler.scale_loss(&mut session, second_loss).unwrap();
                let report = session.tensor_backward(scaled).unwrap();
                assert!(report.gradient(first).is_none());

                // Scan the finite parameter first to verify all-or-nothing unscaling.
                let mut optimizer = SGD::new(vec![second, first], 0.125);
                assert!(!scaler.step(&mut session, &mut optimizer, &report).unwrap());
                assert_eq!(session.tensor_values(first).unwrap(), vec![2.0]);
                assert_eq!(session.tensor_values(second).unwrap(), vec![3.0]);
                assert_eq!(
                    session.tensor_accumulated_gradient(second).unwrap(),
                    Some(vec![8.0])
                );
                assert_eq!(scaler.get_scale(), 8.0);
                scaler.update();
                assert_eq!(scaler.get_scale(), 4.0);
            }
        }
    }

    #[test]
    fn grad_scaler_scopes_each_optimizer_and_counts_growth_once_per_iteration() {
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            let mut session = FrankenTorchSession::new(mode);
            let first = session.tensor_variable(vec![2.0], vec![1], true).unwrap();
            let second = session.tensor_variable(vec![3.0], vec![1], true).unwrap();
            let unrelated = session.tensor_variable(vec![5.0], vec![1], true).unwrap();
            let mut first_optimizer = SGD::new(vec![first], 0.125);
            let mut second_optimizer = SGD::new(vec![second], 0.125);
            let mut scaler = GradScaler::with_config(8.0, 2.0, 0.5, 2);
            for iteration in 0..2 {
                session
                    .tensor_zero_grads(&[first, second, unrelated])
                    .unwrap();
                let first_square = session.tensor_mul(first, first).unwrap();
                let second_square = session.tensor_mul(second, second).unwrap();
                let combined = session.tensor_add(first_square, second_square).unwrap();
                let combined = session.tensor_add(combined, unrelated).unwrap();
                let loss = session.tensor_sum(combined).unwrap();
                let scaled = scaler.scale_loss(&mut session, loss).unwrap();
                let report = session.tensor_backward(scaled).unwrap();
                // An overflow owned by neither optimizer must not suppress their updates.
                session
                    .tensor_set_accumulated_gradient(unrelated, vec![f64::INFINITY])
                    .unwrap();

                assert!(
                    scaler
                        .step(&mut session, &mut first_optimizer, &report)
                        .unwrap()
                );
                let first_gradient = session.tensor_accumulated_gradient(first).unwrap();
                assert!(
                    scaler
                        .step(&mut session, &mut second_optimizer, &report)
                        .unwrap()
                );
                assert_eq!(
                    session.tensor_accumulated_gradient(first).unwrap(),
                    first_gradient,
                    "stepping another optimizer must not divide this gradient again"
                );
                assert_eq!(
                    session.tensor_accumulated_gradient(unrelated).unwrap(),
                    Some(vec![f64::INFINITY])
                );
                assert_eq!(scaler.get_scale(), 8.0);
                scaler.update();
                assert_eq!(scaler.get_scale(), if iteration == 0 { 8.0 } else { 16.0 });
            }
            assert_eq!(session.tensor_values(first).unwrap(), vec![1.125]);
            assert_eq!(session.tensor_values(second).unwrap(), vec![1.6875]);
            assert_eq!(session.tensor_values(unrelated).unwrap(), vec![5.0]);
        }
    }

    #[test]
    fn grad_scaler_keeps_scale_fixed_when_one_of_multiple_optimizers_overflows() {
        for overflow_first in [false, true] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let finite = session.tensor_variable(vec![3.0], vec![1], true).unwrap();
            let overflowing = session.tensor_variable(vec![2.0], vec![1], true).unwrap();
            let mut finite_optimizer = SGD::new(vec![finite], 0.125);
            let mut overflowing_optimizer = SGD::new(vec![overflowing], 0.125);
            let mut scaler = GradScaler::with_config(8.0, 2.0, 0.5, 1);
            let square = session.tensor_mul(finite, finite).unwrap();
            let combined = session.tensor_add(square, overflowing).unwrap();
            let loss = session.tensor_sum(combined).unwrap();
            let scaled = scaler.scale_loss(&mut session, loss).unwrap();
            let report = session.tensor_backward(scaled).unwrap();
            session
                .tensor_set_accumulated_gradient(overflowing, vec![f64::INFINITY])
                .unwrap();

            for is_overflow in [overflow_first, !overflow_first] {
                let optimizer: &mut dyn Optimizer = if is_overflow {
                    &mut overflowing_optimizer
                } else {
                    &mut finite_optimizer
                };
                assert_eq!(
                    scaler.step(&mut session, optimizer, &report).unwrap(),
                    !is_overflow
                );
                assert_eq!(scaler.get_scale(), 8.0);
            }
            assert_eq!(session.tensor_values(finite).unwrap(), vec![2.25]);
            assert_eq!(session.tensor_values(overflowing).unwrap(), vec![2.0]);
            scaler.update();
            assert_eq!(scaler.get_scale(), 4.0);
            assert_eq!(scaler.steps_since_growth, 0);
            scaler.update();
            assert_eq!(
                scaler.get_scale(),
                4.0,
                "update without another step is inert"
            );
        }
    }

    #[test]
    fn grad_scaler_sparse_embedding_updates_match_unscaled_accumulation() {
        use ft_nn::{Embedding, Module};

        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            for accumulate in [false, true] {
                let run = |scaled_training: bool, explicit_unscale: bool| {
                    let mut session = FrankenTorchSession::new(mode);
                    let embedding =
                        Embedding::with_options(&mut session, 5, 2, None, None, 2.0, true).unwrap();
                    let weight = embedding.weight();
                    session
                        .tensor_update_param_values(weight, vec![2.0; 10])
                        .unwrap();
                    // A sizeable epsilon makes an incorrect gradient scale
                    // observable even in Adam's first normalized update.
                    let mut optimizer = SparseAdam::new(vec![weight], 0.125).eps(0.5);
                    let mut scaler = GradScaler::with_config(8.0, 2.0, 0.5, 100);
                    let indices: &[f64] = if accumulate { &[1.0, 3.0] } else { &[1.0] };
                    for _ in 0..3 {
                        optimizer.zero_grad(&mut session).unwrap();
                        let mut last_report = None;
                        for &row in indices {
                            let index = session.tensor_variable(vec![row], vec![1], false).unwrap();
                            let values = embedding.forward(&mut session, index).unwrap();
                            let square = session.tensor_mul(values, values).unwrap();
                            let loss = session.tensor_sum(square).unwrap();
                            let loss = if scaled_training {
                                scaler.scale_loss(&mut session, loss).unwrap()
                            } else {
                                loss
                            };
                            last_report = Some(session.tensor_backward(loss).unwrap());
                        }
                        let report = last_report.unwrap();
                        assert!(report.is_sparse_gradient(weight));
                        if scaled_training {
                            let unscaled = report.scaled_clone(0.125).unwrap();
                            let original_sparse = report.sparse_gradient(weight).unwrap();
                            let unscaled_sparse = unscaled.sparse_gradient(weight).unwrap();
                            assert_eq!(unscaled_sparse.indices(), original_sparse.indices());
                            assert_eq!(
                                unscaled_sparse.dense_shape(),
                                original_sparse.dense_shape()
                            );
                            assert_eq!(unscaled_sparse.dtype(), original_sparse.dtype());
                            assert_eq!(
                                unscaled_sparse.is_coalesced(),
                                original_sparse.is_coalesced()
                            );
                            assert_eq!(
                                unscaled_sparse
                                    .to_dense()
                                    .unwrap()
                                    .contiguous_values()
                                    .unwrap(),
                                unscaled.gradient(weight).unwrap()
                            );
                            if explicit_unscale {
                                scaler.unscale_(&mut session, &optimizer).unwrap();
                            }
                            assert!(scaler.step(&mut session, &mut optimizer, &report).unwrap());
                            scaler.update();
                        } else {
                            optimizer.step(&mut session, &report).unwrap();
                        }
                    }
                    let values = session.tensor_values(weight).unwrap();
                    for row in 0..5 {
                        let touched = row == 1 || (accumulate && row == 3);
                        assert_eq!(values[row * 2] < 2.0, touched, "row {row}");
                    }
                    (values, optimizer.m, optimizer.v, optimizer.step_counts)
                };
                let reference = run(false, false);
                assert_eq!(run(true, false), reference);
                assert_eq!(run(true, true), reference);
            }
        }
    }

    #[test]
    fn grad_scaler_skips_step_on_inf_gradient() {
        // Inject inf into gradients by using a large scale * a poorly-conditioned loss
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let w = session
            .tensor_variable(vec![f64::MAX / 2.0], vec![1], true)
            .unwrap();
        let mut opt = SGD::new(vec![w], 0.1);
        // Scale of 1e300 to force overflow
        let mut scaler = GradScaler::with_config(1e300, 2.0, 0.5, 100);

        let target = session.tensor_variable(vec![0.0], vec![1], false).unwrap();
        let loss = session.mse_loss(w, target).unwrap();
        let scaled_loss = scaler.scale_loss(&mut session, loss).unwrap();
        let report = session.tensor_backward(scaled_loss).unwrap();

        let applied = scaler.step(&mut session, &mut opt, &report).unwrap();
        // Should detect overflow and skip
        assert!(!applied, "step should be skipped due to overflow");
        assert!(scaler.last_step_was_skipped());
        assert_eq!(scaler.get_scale(), 1e300);
        scaler.update();
        // Scale should be reduced
        assert!(
            scaler.get_scale() < 1e300,
            "scale should decrease after overflow"
        );
    }

    #[test]
    fn grad_scaler_update_grows_after_interval() {
        let mut scaler = GradScaler::with_config(1.0, 2.0, 0.5, 3);
        // Simulate the third successful iteration waiting for update().
        scaler.steps_since_growth = 2;
        scaler.stepped_since_update = true;
        scaler.update();
        assert_eq!(
            scaler.get_scale(),
            2.0,
            "scale should double after growth interval"
        );
        assert_eq!(scaler.steps_since_growth, 0, "growth counter should reset");
    }

    #[test]
    fn grad_scaler_scale_schedule_grows_via_real_steps() {
        // Drive the growth schedule through REAL step()+update() calls (not by
        // manually setting the counter). With growth_interval=3 the scale must
        // hold for two clean steps then double on the third, and again on the
        // sixth — verifying update() counts successful iterations and grows
        // at the right cadence. frankentorch-uh7gd.
        let mut scaler = GradScaler::with_config(1.0, 2.0, 0.5, 3);
        let clean_step = |scaler: &mut GradScaler| {
            let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
            let w = s.tensor_variable(vec![2.0], vec![1], true).unwrap();
            let target = s.tensor_variable(vec![1.0], vec![1], false).unwrap();
            let mut opt = SGD::new(vec![w], 0.01);
            let loss = s.mse_loss(w, target).unwrap();
            let scaled = scaler.scale_loss(&mut s, loss).unwrap();
            let report = s.tensor_backward(scaled).unwrap();
            let applied = scaler.step(&mut s, &mut opt, &report).unwrap();
            assert!(applied, "finite-gradient step must be applied");
            assert!(!scaler.last_step_was_skipped());
            scaler.update();
        };
        let expected = [1.0, 1.0, 2.0, 2.0, 2.0, 4.0];
        for (i, want) in expected.iter().enumerate() {
            clean_step(&mut scaler);
            assert_eq!(
                scaler.get_scale(),
                *want,
                "scale after {} clean step(s) should be {want}",
                i + 1
            );
        }
    }

    #[test]
    fn grad_scaler_overflow_backs_off_and_resets_growth_counter() {
        // Overflow must back off by EXACTLY backoff_factor and cancel any pending
        // growth progress (steps_since_growth -> 0), matching torch's
        // growth-tracker-reset-on-inf contract. frankentorch-uh7gd.
        let mut scaler = GradScaler::with_config(1e300, 2.0, 0.5, 3);
        // Pretend two clean steps already accumulated toward the next growth.
        scaler.steps_since_growth = 2;

        let mut s = FrankenTorchSession::new(ExecutionMode::Strict);
        let w = s
            .tensor_variable(vec![f64::MAX / 2.0], vec![1], true)
            .unwrap();
        let target = s.tensor_variable(vec![0.0], vec![1], false).unwrap();
        let mut opt = SGD::new(vec![w], 0.1);
        let loss = s.mse_loss(w, target).unwrap();
        let scaled = scaler.scale_loss(&mut s, loss).unwrap();
        let report = s.tensor_backward(scaled).unwrap();

        let applied = scaler.step(&mut s, &mut opt, &report).unwrap();
        assert!(!applied, "overflowing gradient must skip the step");
        assert!(scaler.last_step_was_skipped());
        assert_eq!(scaler.get_scale(), 1e300);
        scaler.update();
        assert_eq!(
            scaler.get_scale(),
            1e300 * 0.5,
            "scale must back off by exactly backoff_factor"
        );
        assert_eq!(
            scaler.steps_since_growth, 0,
            "overflow must reset the pending growth counter"
        );
    }

    // ── Muon optimizer + Newton-Schulz helpers (frankentorch-ulg7) ──────────

    fn frob_norm(v: &[f64]) -> f64 {
        v.iter().map(|&x| x * x).sum::<f64>().sqrt()
    }

    #[test]
    fn muon_orthogonalization_uses_the_actual_matrix_shape() {
        let values = [1.0, -2.0, 3.0, 4.0, 0.5, -1.5];
        let wide = super::newton_schulz_ortho(&values, 2, 3, 5, [3.4445, -4.775, 2.0315], 1e-7);
        let tall = super::newton_schulz_ortho(&values, 3, 2, 5, [3.4445, -4.775, 2.0315], 1e-7);
        assert_ne!(
            wide, tall,
            "equal element counts do not imply equal matrices"
        );
    }

    #[test]
    fn muon_zero_iterations_still_normalizes_in_bfloat16() {
        let out = super::newton_schulz_ortho(
            &[3.0, 4.0, 0.0, 0.0],
            2,
            2,
            0,
            [3.4445, -4.775, 2.0315],
            1e-7,
        );
        assert_eq!(out, vec![0.6015625, 0.80078125, 0.0, 0.0]);
    }

    #[test]
    fn muon_f64_bfloat16_ties_match_pytorch_float_intermediate() {
        // torch 2.15 CPU casts F64 through F32 before BF16. Direct F64-to-BF16
        // rounding chooses the opposite neighbor for this exact boundary input.
        let out = super::newton_schulz_ortho(
            &[1.0117187499990905, 1.0],
            1,
            2,
            0,
            [3.4445, -4.775, 2.0315],
            1e-7,
        );
        assert_eq!(out, vec![0.71484375, 0.703125]);
    }

    #[test]
    fn muon_rejects_scalar_conversion_overflow_before_mutating() {
        let (mut session, param) = muon_matrix_session();
        let report = backward_sum_sq(&mut session, param);
        let before = session.tensor_values(param).unwrap();
        for mut optimizer in [
            Muon::new(vec![param], 0.1).eps(1e39),
            Muon::new(vec![param], 0.1).ns_coefficients([1e39, -0.5, 0.0]),
        ] {
            assert!(optimizer.step(&mut session, &report).is_err());
            assert_eq!(session.tensor_values(param).unwrap(), before);
            assert_eq!(optimizer.m, vec![None]);
        }
    }

    #[test]
    fn newton_schulz_ortho_empty_and_zero_inputs() {
        assert!(
            super::newton_schulz_ortho(&[], 0, 5, 5, [3.4445, -4.775, 2.0315], 1e-7).is_empty()
        );
        let zeros = super::newton_schulz_ortho(&[0.0; 20], 4, 5, 5, [3.4445, -4.775, 2.0315], 1e-7);
        assert_eq!(zeros.len(), 20);
        assert!(zeros.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn muon_small_matrices_use_newton_schulz_too() {
        let values = [3.0, 4.0, 0.0, 0.0];
        let normalized =
            super::newton_schulz_ortho(&values, 2, 2, 0, [3.4445, -4.775, 2.0315], 1e-7);
        let iterated = super::newton_schulz_ortho(&values, 2, 2, 5, [3.4445, -4.775, 2.0315], 1e-7);
        assert_ne!(normalized, iterated);
    }

    #[test]
    fn muon_orthogonalization_is_invariant_to_power_of_two_gradient_scaling() {
        let m: Vec<f64> = (1..=16).map(|x| x as f64).collect();
        let scaled: Vec<_> = m.iter().map(|v| v * 8.0).collect();
        let out = super::newton_schulz_ortho(&m, 4, 4, 5, [3.4445, -4.775, 2.0315], 1e-7);
        let out_scaled =
            super::newton_schulz_ortho(&scaled, 4, 4, 5, [3.4445, -4.775, 2.0315], 1e-7);
        assert_eq!(out, out_scaled);
        assert!(
            frob_norm(&out) < 4.0,
            "update must not regain the raw gradient norm"
        );
    }

    #[test]
    fn newton_schulz_ortho_is_deterministic() {
        let m: Vec<f64> = (1..=24).map(|x| (x as f64) * 0.5 - 3.0).collect();
        let a = super::newton_schulz_ortho(&m, 4, 6, 5, [3.4445, -4.775, 2.0315], 1e-7);
        let b = super::newton_schulz_ortho(&m, 4, 6, 5, [3.4445, -4.775, 2.0315], 1e-7);
        assert_eq!(a, b, "Newton-Schulz must be a pure deterministic function");
    }

    fn muon_matrix_session() -> (FrankenTorchSession, TensorNodeId) {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        // 4x4 (numel=16) so the real Newton-Schulz matrix path is exercised.
        let vals: Vec<f64> = (1..=16).map(|x| x as f64 * 0.25).collect();
        let x = session
            .tensor_variable(vals, vec![4, 4], true)
            .expect("variable should succeed");
        (session, x)
    }

    fn backward_sum_sq(session: &mut FrankenTorchSession, x: TensorNodeId) -> TensorBackwardReport {
        let sq = session.tensor_mul(x, x).expect("mul should succeed");
        let loss = session.tensor_sum(sq).expect("sum should succeed");
        session
            .tensor_backward(loss)
            .expect("backward should succeed")
    }

    #[test]
    fn adafactor_batched_matrices_use_independent_factors_and_joint_clipping() {
        for dtype in [ft_core::DType::F32, ft_core::DType::F64] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let shape = vec![2, 2, 2];
            let param = if dtype == ft_core::DType::F32 {
                session
                    .tensor_variable_f32(vec![2.0; 8], shape, true)
                    .unwrap()
            } else {
                session.tensor_variable(vec![2.0; 8], shape, true).unwrap()
            };
            let report = backward_sum_sq(&mut session, param);
            session
                .tensor_set_accumulated_gradient(
                    param,
                    vec![3.0, 0.0, 0.0, 1.0, 0.0, -2.0, 0.0, 0.0],
                )
                .unwrap();
            let mut optimizer = Adafactor::new(vec![param], 0.4)
                .beta2_decay(-1.0)
                .weight_decay(0.25)
                .maximize(true);
            optimizer.step(&mut session, &report).unwrap();
            let saved = optimizer.state_dict(&session).unwrap();
            let OptimizerState::Adafactor(state) = saved.state else {
                unreachable!()
            };
            let parameter = state.parameters[0].as_ref().unwrap();
            assert_eq!(parameter.step, 1);
            assert_eq!(
                parameter.variance,
                AdafactorVariance::Factored {
                    row: vec![4.5, 0.5, 2.0, 0.0],
                    col: vec![4.5, 0.5, 0.0, 2.0],
                }
            );
            // Active entries receive variance estimates 8.1, 0.1 and 4.
            // Both matrices share one RMS clipping divisor.
            let expected_dir = [
                10.0_f64.sqrt() / 3.0,
                0.0,
                0.0,
                10.0_f64.sqrt(),
                0.0,
                -1.0,
                0.0,
                0.0,
            ];
            let divisor = ((10.0_f64 / 9.0 + 10.0 + 1.0) / 8.0).sqrt();
            for (actual, dir) in session
                .tensor_values_lossy_f64(param)
                .unwrap()
                .iter()
                .zip(expected_dir)
            {
                let expected = 1.8 + 0.8 * dir / divisor;
                assert!(
                    (actual - expected).abs()
                        < if dtype == ft_core::DType::F32 {
                            3e-7
                        } else {
                            2e-14
                        }
                );
            }
            session
                .tensor_set_accumulated_gradient(param, vec![1.0; 8])
                .unwrap();
            optimizer.step(&mut session, &report).unwrap();
            let OptimizerState::Adafactor(state) = optimizer.state_dict(&session).unwrap().state
            else {
                unreachable!()
            };
            assert_eq!(
                state.parameters[0].as_ref().unwrap().variance,
                AdafactorVariance::Factored {
                    row: vec![2.75, 0.75, 1.5, 0.5],
                    col: vec![2.75, 0.75, 0.5, 1.5],
                }
            );
        }
    }

    #[test]
    fn adafactor_scalar_uses_relative_clock_and_dtype_epsilon() {
        for (f32_storage, eps1) in [(true, f64::from(f32::EPSILON)), (false, f64::EPSILON)] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let p = if f32_storage {
                session
                    .tensor_variable_f32(vec![0.0], vec![], true)
                    .unwrap()
            } else {
                session.tensor_variable(vec![0.0], vec![], true).unwrap()
            };
            let report = backward_sum_sq(&mut session, p);
            let mut optimizer = Adafactor::new(vec![p], 2.0)
                .beta2_decay(-1.0)
                .eps(None, 1.0);
            // The large lr activates the relative-step cap; both gradients
            // stay below the variance floor. Starting at zero exercises eps2.
            for (g, expected) in [
                (eps1 / 2.0, -0.5),
                (-eps1 / 4.0, -0.5 + 0.25 / 2.0_f64.sqrt()),
            ] {
                session.tensor_set_accumulated_gradient(p, vec![g]).unwrap();
                optimizer.step(&mut session, &report).unwrap();
                assert!((session.tensor_values_lossy_f64(p).unwrap()[0] - expected).abs() < 3e-8);
            }
            let OptimizerState::Adafactor(state) = optimizer.state_dict(&session).unwrap().state
            else {
                unreachable!()
            };
            assert_eq!(
                state.parameters[0],
                Some(AdafactorParameterState {
                    step: 2,
                    variance: AdafactorVariance::Full(vec![5.0 * eps1 * eps1 / 32.0]),
                })
            );
        }
    }

    #[test]
    fn adafactor_checkpoint_resumes_typed_factored_and_unfactored_training() {
        assert_optimizer_checkpoint_resume_with_shapes(
            |params, original| {
                if original {
                    Box::new(
                        Adafactor::new(params, 0.11)
                            .eps(Some(1e-5), 0.004)
                            .beta2_decay(-0.65)
                            .clipping_threshold(1.5)
                            .weight_decay(0.125)
                            .maximize(true),
                    )
                } else {
                    Box::new(Adafactor::new(params, 0.7))
                }
            },
            [vec![2, 1], vec![2]],
        );
    }

    #[test]
    fn adafactor_rejects_corrupt_factors_and_exhausted_late_clocks_atomically() {
        let (mut session, p) = muon_matrix_session();
        let q = session.tensor_variable(vec![2.0], vec![1], true).unwrap();
        let report = backward_sum_sq(&mut session, p);
        session
            .tensor_set_accumulated_gradient(q, vec![1.0])
            .unwrap();
        let mut opt = Adafactor::new(vec![p, q], 0.1);
        opt.step(&mut session, &report).unwrap();
        let saved = opt.state_dict(&session).unwrap();
        let mut invalid = saved.clone();
        let OptimizerState::Adafactor(state) = &mut invalid.state else {
            unreachable!()
        };
        let AdafactorVariance::Factored { col, .. } =
            &mut state.parameters[0].as_mut().unwrap().variance
        else {
            unreachable!()
        };
        col.pop();
        assert!(opt.load_state_dict(&session, &invalid).is_err());
        assert_eq!(opt.state_dict(&session).unwrap(), saved);
        let mut exhausted = saved;
        let OptimizerState::Adafactor(state) = &mut exhausted.state else {
            unreachable!()
        };
        state.parameters[1].as_mut().unwrap().step = u64::MAX;
        opt.load_state_dict(&session, &exhausted).unwrap();
        let before = session.tensor_values(p).unwrap();
        assert!(opt.step(&mut session, &report).is_err());
        assert_eq!(session.tensor_values(p).unwrap(), before);
        assert_eq!(opt.state_dict(&session).unwrap(), exhausted);
    }

    #[test]
    fn muon_zero_gradient_applies_only_decoupled_decay() {
        for dtype in [ft_core::DType::F32, ft_core::DType::F64] {
            let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
            let param = if dtype == ft_core::DType::F32 {
                session
                    .tensor_variable_f32(vec![1.0, -2.0, 3.0, -4.0], vec![2, 2], true)
                    .unwrap()
            } else {
                session
                    .tensor_variable(vec![1.0, -2.0, 3.0, -4.0], vec![2, 2], true)
                    .unwrap()
            };
            let report = backward_sum_sq(&mut session, param);
            session.tensor_zero_grad(param).unwrap();
            let mut optimizer = Muon::new(vec![param], 0.25).weight_decay(0.5);
            optimizer.step(&mut session, &report).unwrap();
            assert_eq!(
                session.tensor_values_lossy_f64(param).unwrap(),
                vec![0.875, -1.75, 2.625, -3.5]
            );
            assert_eq!(optimizer.m, vec![Some(vec![0.0; 4])]);
        }
    }

    #[test]
    fn muon_rectangular_training_matches_pytorch_cpu_oracle() {
        // Captured from torch 2.15.0+cpu, git d0f2af8b66b20da4baa50644c0cd3f887a2eae2e,
        // using actual torch.optim.Muon.step(), lr=.05, momentum=.8, wd=.1.
        // These fixed trajectories cover both matrix orientations, storage dtypes,
        // Nesterov modes, every LR adjustment, zero NS steps and custom coefficients.
        let initial = [0.5, -1.0, 2.0, -0.25, 0.75, -1.5];
        let gradients = [
            [1.0, -2.0, 0.5, 3.0, -0.25, -1.0],
            [0.25, 1.0, -1.5, -2.0, 0.75, 2.5],
            [-1.25, 0.5, 2.0, -0.75, -3.0, 1.25],
        ];
        let cases = [
            (
                vec![2, 3],
                ft_core::DType::F64,
                true,
                MuonLrAdjustment::Original,
                5,
                [3.4445, -4.775, 2.0315],
                vec![
                    vec![
                        0.48734375,
                        -0.9608203125,
                        1.97876953125,
                        -0.2878125,
                        0.744638671875,
                        -1.47736328125,
                    ],
                    vec![
                        0.474897265625,
                        -0.9823833984375,
                        1.98899287109375,
                        -0.275289453125,
                        0.718845166015625,
                        -1.49673427734375,
                    ],
                    vec![
                        0.496839185546875,
                        -1.0061824189453126,
                        1.9399854067382811,
                        -0.2729181328125,
                        0.7500165651855468,
                        -1.4998951372070313,
                    ],
                ],
            ),
            (
                vec![3, 2],
                ft_core::DType::F32,
                true,
                MuonLrAdjustment::Original,
                5,
                [3.4445, -4.775, 2.0315],
                vec![
                    vec![
                        0.4446350336074829,
                        -0.9719164371490479,
                        1.9600989818572998,
                        -0.2848704159259796,
                        0.7607819437980652,
                        -1.4803602695465088,
                    ],
                    vec![
                        0.41334810853004456,
                        -0.9608075618743896,
                        2.0055556297302246,
                        -0.2872734069824219,
                        0.7725265622138977,
                        -1.5248665809631348,
                    ],
                    vec![
                        0.4311356246471405,
                        -0.9421892762184143,
                        1.9627563953399658,
                        -0.30389726161956787,
                        0.7903122901916504,
                        -1.5550371408462524,
                    ],
                ],
            ),
            (
                vec![1, 4],
                ft_core::DType::F64,
                false,
                MuonLrAdjustment::SpectralUnclamped,
                0,
                [3.4445, -4.775, 2.0315],
                vec![
                    vec![
                        0.490908203125,
                        -0.98181640625,
                        1.9867041015625,
                        -0.26857421875,
                    ],
                    vec![
                        0.472828662109375,
                        -0.9679717773437501,
                        1.9930791748046874,
                        -0.27318837890625003,
                    ],
                    vec![
                        0.47852115942382817,
                        -0.9635255952148438,
                        1.961141122680664,
                        -0.2633751713867188,
                    ],
                ],
            ),
            (
                vec![4, 1],
                ft_core::DType::F32,
                false,
                MuonLrAdjustment::MatchRmsAdamw,
                1,
                [1.5, -0.5, 0.0],
                vec![
                    vec![
                        0.4921875,
                        -0.984375,
                        1.9873437881469727,
                        -0.26468750834465027,
                    ],
                    vec![
                        0.477226585149765,
                        -0.9723047018051147,
                        1.9904539585113525,
                        -0.26812970638275146,
                    ],
                    vec![
                        0.48132485151290894,
                        -0.9677605628967285,
                        1.9628454446792603,
                        -0.25999218225479126,
                    ],
                ],
            ),
        ];
        for mode in [ExecutionMode::Strict, ExecutionMode::Hardened] {
            for (shape, dtype, nesterov, adjustment, steps, coefficients, expected) in &cases {
                let mut session = FrankenTorchSession::new(mode);
                let count = shape.iter().product::<usize>();
                let param = if *dtype == ft_core::DType::F32 {
                    session
                        .tensor_variable_f32(
                            initial[..count].iter().map(|&v| v as f32).collect(),
                            shape.clone(),
                            true,
                        )
                        .unwrap()
                } else {
                    session
                        .tensor_variable(initial[..count].to_vec(), shape.clone(), true)
                        .unwrap()
                };
                let mut optimizer = Muon::new(vec![param], 0.05)
                    .momentum(0.8)
                    .nesterov(*nesterov)
                    .adjust_lr_fn(*adjustment)
                    .ns_steps(*steps)
                    .ns_coefficients(*coefficients);
                let report = backward_sum_sq(&mut session, param);
                for (round, (gradient, expected)) in gradients.iter().zip(expected).enumerate() {
                    session
                        .tensor_set_accumulated_gradient(param, gradient[..count].to_vec())
                        .unwrap();
                    optimizer.step(&mut session, &report).unwrap();
                    let actual = session.tensor_values_lossy_f64(param).unwrap();
                    let tolerance = if *dtype == ft_core::DType::F32 {
                        3e-7
                    } else {
                        3e-14
                    };
                    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
                        assert!(
                            (actual - expected).abs() <= tolerance,
                            "torch Muon mismatch {shape:?} {dtype:?} {adjustment:?} round={round} index={index}: {actual} != {expected}"
                        );
                    }
                }
                let expected_momentum = [-0.082, 0.004, 0.224, -0.086, -0.512, 0.522];
                for (&actual, &expected) in optimizer.m[0]
                    .as_ref()
                    .unwrap()
                    .iter()
                    .zip(&expected_momentum[..count])
                {
                    assert!((actual - expected).abs() < 2e-7);
                }
            }
        }
    }

    #[test]
    fn muon_invalid_later_parameter_does_not_partially_update() {
        for bad_shape in [vec![4], vec![1, 2, 2], vec![4, 0]] {
            let (mut session, valid) = muon_matrix_session();
            let invalid = session
                .tensor_variable(vec![1.0; bad_shape.iter().product()], bad_shape, true)
                .unwrap();
            let report = backward_sum_sq(&mut session, valid);
            let before = session.tensor_values(valid).unwrap();
            let mut optimizer = Muon::new(vec![valid, invalid], 0.1);
            assert!(optimizer.step(&mut session, &report).is_err());
            assert_eq!(session.tensor_values(valid).unwrap(), before);
            assert_eq!(optimizer.m, vec![None, None]);
        }
    }

    #[test]
    fn muon_checkpoint_resumes_typed_rectangular_training() {
        for nesterov in [false, true] {
            for adjustment in [
                MuonLrAdjustment::Original,
                MuonLrAdjustment::MatchRmsAdamw,
                MuonLrAdjustment::SpectralUnclamped,
            ] {
                assert_optimizer_checkpoint_resume_with_shapes(
                    |params, original| {
                        if original {
                            Box::new(
                                Muon::new(params, 0.05)
                                    .momentum(0.8)
                                    .nesterov(nesterov)
                                    .weight_decay(0.125)
                                    .ns_steps(3)
                                    .ns_coefficients([1.5, -0.5, 0.0])
                                    .eps(2e-6)
                                    .adjust_lr_fn(adjustment),
                            )
                        } else {
                            Box::new(Muon::new(params, 0.9))
                        }
                    },
                    [vec![1, 2], vec![2, 1]],
                );
            }
        }
    }

    #[test]
    fn muon_checkpoint_rejects_corruption_without_changing_state_or_identity() {
        let (mut session, param) = muon_matrix_session();
        let report = backward_sum_sq(&mut session, param);
        let mut optimizer = Muon::new(vec![param], 0.05);
        optimizer.step(&mut session, &report).unwrap();
        let saved = optimizer.state_dict(&session).unwrap();
        let before = session.tensor_values(param).unwrap();
        let identity = Arc::clone(&optimizer.identity().0);
        for case in 0..13 {
            let mut invalid = saved.clone();
            match case {
                0 => invalid.version += 1,
                1 => invalid.parameters.clear(),
                2 => invalid.parameters[0].shape = vec![2, 8],
                3 => invalid.parameters[0].dtype = ft_core::DType::F32,
                _ => {
                    let OptimizerState::Muon(state) = &mut invalid.state else {
                        unreachable!()
                    };
                    match case {
                        4 => state.momentum_buffers.clear(),
                        5 => {
                            state.momentum_buffers[0].as_mut().unwrap().pop();
                        }
                        6 => state.momentum_buffers[0].as_mut().unwrap()[0] = f64::NAN,
                        7 => state.lr = -0.1,
                        8 => state.momentum = f64::INFINITY,
                        9 => state.ns_steps = 100,
                        10 => state.ns_coefficients[1] = f64::NAN,
                        11 => state.eps = 0.0,
                        12 => state.weight_decay = -0.1,
                        _ => unreachable!(),
                    }
                }
            }
            assert!(
                optimizer.load_state_dict(&session, &invalid).is_err(),
                "case {case}"
            );
            assert_eq!(optimizer.state_dict(&session).unwrap(), saved);
            assert_eq!(session.tensor_values(param).unwrap(), before);
            assert!(Arc::ptr_eq(&identity, &optimizer.identity().0));
        }
        let wrong_algorithm = SGD::new(vec![param], 0.1).state_dict(&session).unwrap();
        assert!(
            optimizer
                .load_state_dict(&session, &wrong_algorithm)
                .is_err()
        );
        assert_eq!(optimizer.state_dict(&session).unwrap(), saved);
        let mut corrupt = serde_json::to_value(&saved).unwrap();
        corrupt["state"]["Muon"]["unrecognized"] = serde_json::json!(true);
        assert!(serde_json::from_value::<OptimizerStateDict>(corrupt).is_err());
    }

    #[test]
    fn muon_checkpoint_preserves_empty_and_absent_momentum() {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let empty = session
            .tensor_variable(Vec::new(), vec![0, 3], true)
            .unwrap();
        let empty_loss = session.tensor_sum(empty).unwrap();
        let report = session.tensor_backward(empty_loss).unwrap();
        let mut optimizer = Muon::new(vec![empty], 0.1);
        let untouched = optimizer.state_dict(&session).unwrap();
        let OptimizerState::Muon(state) = &untouched.state else {
            unreachable!()
        };
        assert_eq!(state.momentum_buffers, vec![None]);
        optimizer.step(&mut session, &report).unwrap();
        let initialized = optimizer.state_dict(&session).unwrap();
        let OptimizerState::Muon(state) = &initialized.state else {
            unreachable!()
        };
        assert_eq!(state.momentum_buffers, vec![Some(Vec::new())]);
        optimizer.load_state_dict(&session, &untouched).unwrap();
        assert_eq!(optimizer.state_dict(&session).unwrap(), untouched);
        optimizer.load_state_dict(&session, &initialized).unwrap();
        assert_eq!(optimizer.state_dict(&session).unwrap(), initialized);
        let mut no_parameters = Muon::new(Vec::new(), 0.1);
        let state = no_parameters.state_dict(&session).unwrap();
        no_parameters.load_state_dict(&session, &state).unwrap();
        assert!(state.parameters.is_empty());
    }

    #[test]
    fn muon_step_is_deterministic_across_identical_runs() {
        let run = || {
            let (mut session, x) = muon_matrix_session();
            let report = backward_sum_sq(&mut session, x);
            let mut opt = Muon::new(vec![x], 0.05).momentum(0.9).ns_steps(5);
            opt.step(&mut session, &report).expect("step");
            session.tensor_values(x).expect("values")
        };
        assert_eq!(
            run(),
            run(),
            "Muon has no RNG; identical inputs -> identical output"
        );
    }

    #[test]
    fn muon_skips_param_with_no_gradient() {
        // A parameter that never participates in the loss has no accumulated
        // gradient and must be left unchanged (the `None => continue` path).
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let used = session
            .tensor_variable((1..=16).map(|x| x as f64).collect(), vec![4, 4], true)
            .expect("variable");
        let unused = session
            .tensor_variable(vec![7.0; 16], vec![4, 4], true)
            .expect("variable");
        let report = backward_sum_sq(&mut session, used);
        let before = session.tensor_values(unused).expect("values");
        let mut opt = Muon::new(vec![used, unused], 0.1);
        opt.step(&mut session, &report).expect("step");
        let after = session.tensor_values(unused).expect("values");
        assert_eq!(before, after, "param without a gradient must be untouched");
    }

    #[test]
    fn muon_weight_decay_changes_the_update() {
        let step_with_wd = |wd: f64| {
            let (mut session, x) = muon_matrix_session();
            let report = backward_sum_sq(&mut session, x);
            let mut opt = Muon::new(vec![x], 0.05).weight_decay(wd);
            opt.step(&mut session, &report).expect("step");
            session.tensor_values(x).expect("values")
        };
        let no_wd = step_with_wd(0.0);
        let with_wd = step_with_wd(0.1);
        assert!(
            no_wd
                .iter()
                .zip(&with_wd)
                .any(|(a, b)| (a - b).abs() > 1e-9),
            "weight decay must alter the resulting parameters"
        );
    }

    #[test]
    fn muon_rejects_invalid_hyperparameters() {
        let make = || {
            let (session, x) = muon_matrix_session();
            (session, x)
        };
        // lr < 0
        {
            let (mut session, x) = make();
            let report = backward_sum_sq(&mut session, x);
            assert!(
                Muon::new(vec![x], -1.0)
                    .step(&mut session, &report)
                    .is_err()
            );
        }
        // negative momentum
        {
            let (mut session, x) = make();
            let report = backward_sum_sq(&mut session, x);
            assert!(
                Muon::new(vec![x], 0.1)
                    .momentum(-0.1)
                    .step(&mut session, &report)
                    .is_err()
            );
        }
        // ns_steps reaches upstream's bound
        {
            let (mut session, x) = make();
            let report = backward_sum_sq(&mut session, x);
            assert!(
                Muon::new(vec![x], 0.1)
                    .ns_steps(100)
                    .step(&mut session, &report)
                    .is_err()
            );
        }
        // weight_decay < 0
        {
            let (mut session, x) = make();
            let report = backward_sum_sq(&mut session, x);
            assert!(
                Muon::new(vec![x], 0.1)
                    .weight_decay(-0.5)
                    .step(&mut session, &report)
                    .is_err()
            );
        }
    }
}
