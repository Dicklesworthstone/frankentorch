use super::{
    AutogradError, FrankenTorchSession, Optimizer, OptimizerIdentity, OptimizerParameterMetadata,
    OptimizerState, OptimizerStateDict, TensorBackwardReport, TensorNodeId,
    build_optimizer_state_dict, checked_next_step_count, ensure_state_len, optimizer_hparam_error,
    optimizer_state_error, preflight_optimizer_updates, validate_nonnegative_optimizer_buffer,
    validate_optimizer_state_targets, zero_param_gradients,
};
use ft_core::DType;
use serde::{Deserialize, Serialize};

/// The second moment for a vector/scalar, or its two factors for each matrix
/// in a tensor with at least two dimensions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum AdafactorVariance {
    Full(Vec<f64>),
    Factored { row: Vec<f64>, col: Vec<f64> },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdafactorParameterState {
    pub step: u64,
    pub variance: AdafactorVariance,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdafactorState {
    pub lr: f64,
    pub beta2_decay: f64,
    pub eps1: Option<f64>,
    pub eps2: f64,
    pub d: f64,
    pub weight_decay: f64,
    pub maximize: bool,
    pub parameters: Vec<Option<AdafactorParameterState>>,
}

impl AdafactorState {
    fn validate_hyperparams(&self) -> Result<(), AutogradError> {
        for v in [
            Some(self.lr),
            self.eps1,
            Some(self.eps2),
            Some(self.weight_decay),
        ]
        .into_iter()
        .flatten()
        {
            if !v.is_finite() || v < 0.0 {
                return Err(optimizer_hparam_error(
                    "adafactor requires finite nonnegative lr, epsilons and weight decay",
                ));
            }
        }
        if !self.beta2_decay.is_finite() || self.beta2_decay > 0.0 {
            return Err(optimizer_hparam_error(
                "adafactor beta2_decay must be finite and nonpositive",
            ));
        }
        if !self.d.is_finite() || self.d < 1.0 {
            return Err(optimizer_hparam_error(
                "adafactor clipping threshold must be finite and at least one",
            ));
        }
        Ok(())
    }

    pub(super) fn validate(
        &self,
        metadata: &[OptimizerParameterMetadata],
        sizes: &[usize],
    ) -> Result<(), AutogradError> {
        self.validate_hyperparams()?;
        ensure_state_len(
            metadata.len(),
            self.parameters.len(),
            "adafactor parameter count mismatch",
        )?;
        for ((parameter, meta), &numel) in self.parameters.iter().zip(metadata).zip(sizes) {
            let Some(parameter) = parameter else { continue };
            if !matches!(meta.dtype, DType::F32 | DType::F64) || numel == 0 || parameter.step == 0 {
                return Err(optimizer_state_error(
                    "invalid initialized adafactor parameter",
                ));
            }
            match (&parameter.variance, meta.shape.as_slice()) {
                (AdafactorVariance::Factored { row, col }, [.., rows, cols]) => {
                    validate_nonnegative_optimizer_buffer(row, numel / cols)?;
                    validate_nonnegative_optimizer_buffer(col, numel / rows)?;
                }
                (AdafactorVariance::Full(variance), [] | [_]) => {
                    validate_nonnegative_optimizer_buffer(variance, numel)?;
                }
                _ => {
                    return Err(optimizer_state_error(
                        "adafactor variance kind does not match parameter rank",
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Adaptive relative-step optimizer with a factored second moment.
///
/// Mirrors the PyTorch variant: the learning rate caps the relative step and
/// controls decoupled weight decay. Each trailing `rows × cols` matrix keeps
/// only `rows + cols` persistent second-moment values.
pub struct Adafactor {
    identity: OptimizerIdentity,
    params: Vec<TensorNodeId>,
    state: AdafactorState,
}

impl Adafactor {
    /// Create an optimizer (PyTorch's default learning rate is 0.01).
    pub fn new(params: Vec<TensorNodeId>, lr: f64) -> Self {
        let parameters = vec![None; params.len()];
        Self {
            identity: OptimizerIdentity::new(),
            params,
            state: AdafactorState {
                lr,
                beta2_decay: -0.8,
                eps1: None,
                eps2: 1e-3,
                d: 1.0,
                weight_decay: 0.0,
                maximize: false,
                parameters,
            },
        }
    }

    #[must_use]
    pub fn beta2_decay(mut self, exponent: f64) -> Self {
        self.state.beta2_decay = exponent;
        self
    }

    /// Set the variance and parameter-scale floors. None uses the parameter dtype's epsilon.
    #[must_use]
    pub fn eps(mut self, eps1: Option<f64>, eps2: f64) -> Self {
        self.state.eps1 = eps1;
        self.state.eps2 = eps2;
        self
    }

    #[must_use]
    pub fn clipping_threshold(mut self, d: f64) -> Self {
        self.state.d = d;
        self
    }

    #[must_use]
    pub fn weight_decay(mut self, weight_decay: f64) -> Self {
        self.state.weight_decay = weight_decay;
        self
    }

    #[must_use]
    pub fn maximize(mut self, maximize: bool) -> Self {
        self.state.maximize = maximize;
        self
    }
}

impl Optimizer for Adafactor {
    fn identity(&self) -> &OptimizerIdentity {
        &self.identity
    }
    fn parameters(&self) -> &[TensorNodeId] {
        &self.params
    }
    fn get_lr(&self) -> f64 {
        self.state.lr
    }
    fn set_lr(&mut self, lr: f64) {
        self.state.lr = lr;
    }
    fn zero_grad(&mut self, session: &mut FrankenTorchSession) -> Result<(), AutogradError> {
        zero_param_gradients(session, &self.params)
    }
    fn state_dict(
        &self,
        session: &FrankenTorchSession,
    ) -> Result<OptimizerStateDict, AutogradError> {
        build_optimizer_state_dict(
            session,
            &self.params,
            OptimizerState::Adafactor(self.state.clone()),
        )
    }
    fn load_state_dict(
        &mut self,
        session: &FrankenTorchSession,
        state: &OptimizerStateDict,
    ) -> Result<(), AutogradError> {
        let sizes = validate_optimizer_state_targets(session, &self.params, state)?;
        let OptimizerState::Adafactor(saved) = &state.state else {
            return Err(optimizer_state_error("optimizer state algorithm mismatch"));
        };
        saved.validate(&state.parameters, &sizes)?;
        self.state = saved.clone();
        Ok(())
    }

    fn step(
        &mut self,
        session: &mut FrankenTorchSession,
        _report: &TensorBackwardReport,
    ) -> Result<(), AutogradError> {
        self.state.validate_hyperparams()?;
        preflight_optimizer_updates(
            session,
            &self.params,
            &[],
            None,
            Some("adafactor does not support sparse gradients"),
        )?;
        let mut active = Vec::new();
        for (index, &param) in self.params.iter().enumerate() {
            let Some(numel) = session.tensor_accumulated_gradient_len(param)? else {
                continue;
            };
            if numel == 0 {
                return Err(optimizer_state_error(
                    "adafactor requires a nonempty active parameter to compute RMS",
                ));
            }
            let step = checked_next_step_count(
                self.state.parameters[index].as_ref().map_or(0, |p| p.step),
                "adafactor step counter overflow",
            )?;
            let shape = session.tensor_shape(param)?;
            let axes = match shape.as_slice() {
                [.., rows, cols] => Some((*rows, *cols)),
                _ => None,
            };
            active.push((
                index,
                param,
                numel,
                axes,
                session.tensor_dtype(param)?,
                step,
            ));
        }
        for (index, param, numel, axes, dtype, step) in active {
            let state = &mut self.state;
            let eps1 = state.eps1.unwrap_or(if dtype == DType::F32 {
                f64::from(f32::EPSILON)
            } else {
                f64::EPSILON
            });
            let relative_step = state.lr.min(1.0 / (step as f64).sqrt());
            let weight = (step as f64).powf(state.beta2_decay);
            let decay = 1.0 - state.lr * state.weight_decay;
            let direction = if state.maximize { 1.0 } else { -1.0 };
            let entry = state.parameters[index].get_or_insert_with(|| AdafactorParameterState {
                step: 0,
                variance: match axes {
                    Some((rows, cols)) => AdafactorVariance::Factored {
                        row: vec![0.0; numel / cols],
                        col: vec![0.0; numel / rows],
                    },
                    None => AdafactorVariance::Full(vec![0.0; numel]),
                },
            });
            session.tensor_update_param_values_f64_with_accumulated_gradient(
                param,
                |grad, values| {
                    let updates =
                        precondition(grad, &mut entry.variance, axes, weight, eps1, dtype);
                    let alpha = state.eps2.max(rms(values)) * relative_step;
                    let scale = direction * alpha / (rms(&updates) / state.d).max(1.0);
                    for (value, update) in values.iter_mut().zip(updates) {
                        *value = rounded(*value * decay, dtype) + scale * update;
                    }
                },
            )?;
            entry.step = step;
        }
        Ok(())
    }
}

fn rounded(x: f64, dtype: DType) -> f64 {
    if dtype == DType::F32 {
        f64::from(x as f32)
    } else {
        x
    }
}

fn rms(values: &[f64]) -> f64 {
    (values.iter().map(|x| x * x).sum::<f64>() / values.len() as f64).sqrt()
}

fn precondition(
    grad: &[f64],
    variance: &mut AdafactorVariance,
    axes: Option<(usize, usize)>,
    weight: f64,
    eps: f64,
    dtype: DType,
) -> Vec<f64> {
    let lerp = |old: f64, mean: f64| {
        // Preserve the freshly observed mean exactly at step one.
        let mean = rounded(mean, dtype);
        rounded(
            if weight >= 0.5 {
                mean + (1.0 - weight) * (old - mean)
            } else {
                old + weight * (mean - old)
            },
            dtype,
        )
    };
    let normalized = |g: f64, estimate: f64| {
        // clamp_min propagates NaN. Rust's f64::max would hide a NaN estimate.
        let floor = eps * eps;
        let clamped = if estimate < floor { floor } else { estimate };
        rounded(g / clamped.sqrt(), dtype)
    };
    match variance {
        AdafactorVariance::Full(v) => grad
            .iter()
            .zip(v)
            .map(|(&g, v)| {
                *v = lerp(*v, g * g);
                normalized(g, *v)
            })
            .collect(),
        AdafactorVariance::Factored { row, col } => {
            let (rows, cols) = axes.expect("factored variance requires matrix axes");
            let mut updates = Vec::with_capacity(grad.len());
            let mut sums = vec![0.0; cols];
            for ((matrix, row), col) in grad
                .chunks_exact(rows * cols)
                .zip(row.chunks_exact_mut(rows))
                .zip(col.chunks_exact_mut(cols))
            {
                sums.fill(0.0);
                for (r, values) in row.iter_mut().zip(matrix.chunks_exact(cols)) {
                    let mut sum = 0.0;
                    for (&g, col_sum) in values.iter().zip(&mut sums) {
                        let square = g * g;
                        sum += square;
                        *col_sum += square;
                    }
                    *r = lerp(*r, sum / cols as f64);
                }
                for (c, sum) in col.iter_mut().zip(&sums) {
                    *c = lerp(*c, sum / rows as f64);
                }
                let mean = row.iter().sum::<f64>() / rows as f64;
                let denom = if mean < eps { eps } else { mean };
                for (&r, values) in row.iter().zip(matrix.chunks_exact(cols)) {
                    updates.extend(
                        values
                            .iter()
                            .zip(col.iter())
                            .map(|(&g, &c)| normalized(g, (r * c) / denom)),
                    );
                }
            }
            updates
        }
    }
}
