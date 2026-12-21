#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use ft_api::FrankenTorchSession;
use ft_autograd::{TensorBackwardReport, TensorNodeId};
use ft_core::{DType, ExecutionMode};
use ft_optim::{
    Adam, AdamParameterState, AdamState, AdamW, OPTIMIZER_STATE_VERSION, Optimizer,
    OptimizerParameterMetadata, OptimizerState, OptimizerStateDict, SGD, SgdState,
};

use crate::autograd::{TensorInner, inc_ft_api_calls, inc_ft_optim_steps};
use crate::error::{FtPyError, FtPyResult};
use crate::ops;
use crate::storage::StorageData;

#[derive(Debug, Clone, Copy)]
pub struct SgdConfig {
    pub lr: f64,
    pub momentum: f64,
    pub dampening: f64,
    pub weight_decay: f64,
    pub nesterov: bool,
    pub maximize: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct AdamConfig {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub amsgrad: bool,
    pub maximize: bool,
    pub decoupled_weight_decay: bool,
}

enum RustOptImpl {
    Sgd(SGD),
    Adam(Adam),
    AdamW(AdamW),
}

struct OptGroupState {
    session: FrankenTorchSession,
    dummy_report: TensorBackwardReport,
    param_nodes: Vec<TensorNodeId>,
    params: Vec<Arc<TensorInner>>,
    had_grad_set: Vec<bool>,
    opt: RustOptImpl,
}

impl OptGroupState {
    fn build_session(
        params: &[Arc<TensorInner>],
    ) -> FtPyResult<(FrankenTorchSession, TensorBackwardReport, Vec<TensorNodeId>)> {
        let mut session = FrankenTorchSession::new(ExecutionMode::Strict);
        let dummy = session.tensor_variable(vec![0.0], vec![1], true)?;
        let dummy_report = session.tensor_backward(dummy)?;
        let mut nodes = Vec::with_capacity(params.len());
        for p in params {
            if !p.dtype.is_floating_point() {
                return Err(FtPyError::runtime(format!(
                    "optimizer parameters must be floating-point tensors, got {:?}",
                    p.dtype
                )));
            }
            let node = match p.dtype {
                DType::F64 => {
                    let vals = p.to_f64_vec()?;
                    session.tensor_variable(vals, p.shape.clone(), true)?
                }
                DType::F32 | DType::F16 | DType::BF16 => {
                    let vals = p.to_f32_vec()?;
                    session.tensor_variable_f32(vals, p.shape.clone(), true)?
                }
                _ => unreachable!(),
            };
            nodes.push(node);
        }
        inc_ft_api_calls();
        Ok((session, dummy_report, nodes))
    }

    fn new_sgd(params: Vec<Arc<TensorInner>>, cfg: SgdConfig) -> FtPyResult<Self> {
        let (session, dummy_report, param_nodes) = Self::build_session(&params)?;
        let sgd = SGD::new(param_nodes.clone(), cfg.lr)
            .momentum(cfg.momentum)
            .dampening(cfg.dampening)
            .weight_decay(cfg.weight_decay)
            .nesterov(cfg.nesterov)
            .maximize(cfg.maximize);
        // Validate hyperparams eagerly matching PyTorch constructor checks
        let _ = sgd.state_dict(&session)?;
        let n = params.len();
        Ok(Self {
            session,
            dummy_report,
            param_nodes,
            params,
            had_grad_set: vec![false; n],
            opt: RustOptImpl::Sgd(sgd),
        })
    }

    fn new_adam(params: Vec<Arc<TensorInner>>, cfg: AdamConfig) -> FtPyResult<Self> {
        let (session, dummy_report, param_nodes) = Self::build_session(&params)?;
        let opt = if cfg.decoupled_weight_decay {
            let adamw = AdamW::new(param_nodes.clone(), cfg.lr)
                .betas(cfg.beta1, cfg.beta2)
                .eps(cfg.eps)
                .weight_decay(cfg.weight_decay)
                .amsgrad(cfg.amsgrad)
                .maximize(cfg.maximize);
            let _ = adamw.state_dict(&session)?;
            RustOptImpl::AdamW(adamw)
        } else {
            let adam = Adam::new(param_nodes.clone(), cfg.lr)
                .betas(cfg.beta1, cfg.beta2)
                .eps(cfg.eps)
                .weight_decay(cfg.weight_decay)
                .amsgrad(cfg.amsgrad)
                .maximize(cfg.maximize);
            let _ = adam.state_dict(&session)?;
            RustOptImpl::Adam(adam)
        };
        let n = params.len();
        Ok(Self {
            session,
            dummy_report,
            param_nodes,
            params,
            had_grad_set: vec![false; n],
            opt,
        })
    }

    fn state_dict(&self) -> FtPyResult<OptimizerStateDict> {
        match &self.opt {
            RustOptImpl::Sgd(o) => o.state_dict(&self.session).map_err(Into::into),
            RustOptImpl::Adam(o) => o.state_dict(&self.session).map_err(Into::into),
            RustOptImpl::AdamW(o) => o.state_dict(&self.session).map_err(Into::into),
        }
    }

    fn load_state_dict(&mut self, state: &OptimizerStateDict) -> FtPyResult<()> {
        match &mut self.opt {
            RustOptImpl::Sgd(o) => o.load_state_dict(&self.session, state).map_err(Into::into),
            RustOptImpl::Adam(o) => o.load_state_dict(&self.session, state).map_err(Into::into),
            RustOptImpl::AdamW(o) => o.load_state_dict(&self.session, state).map_err(Into::into),
        }
    }

    fn rebuild_clean_session_preserving_state(&mut self) -> FtPyResult<()> {
        let saved = self.state_dict()?;
        let (session, dummy_report, param_nodes) = Self::build_session(&self.params)?;
        let mut new_opt = match &self.opt {
            RustOptImpl::Sgd(o) => RustOptImpl::Sgd(SGD::new(param_nodes.clone(), o.get_lr())),
            RustOptImpl::Adam(o) => RustOptImpl::Adam(Adam::new(param_nodes.clone(), o.get_lr())),
            RustOptImpl::AdamW(o) => {
                RustOptImpl::AdamW(AdamW::new(param_nodes.clone(), o.get_lr()))
            }
        };
        match &mut new_opt {
            RustOptImpl::Sgd(o) => o.load_state_dict(&session, &saved)?,
            RustOptImpl::Adam(o) => o.load_state_dict(&session, &saved)?,
            RustOptImpl::AdamW(o) => o.load_state_dict(&session, &saved)?,
        }
        self.session = session;
        self.dummy_report = dummy_report;
        self.param_nodes = param_nodes;
        self.had_grad_set.fill(false);
        self.opt = new_opt;
        Ok(())
    }

    fn set_lr(&mut self, lr: f64) {
        match &mut self.opt {
            RustOptImpl::Sgd(o) => o.set_lr(lr),
            RustOptImpl::Adam(o) => o.set_lr(lr),
            RustOptImpl::AdamW(o) => o.set_lr(lr),
        }
    }

    fn step(&mut self) -> FtPyResult<()> {
        // Snapshot gradients from live Python Tensor objects.
        let mut live_grads: Vec<Option<Vec<f64>>> = Vec::with_capacity(self.params.len());
        let mut need_clean_session = false;
        for (i, p) in self.params.iter().enumerate() {
            let g_opt = p
                .grad
                .read()
                .map_err(|_| FtPyError::runtime("grad lock poisoned"))?
                .clone();
            if let Some(g) = g_opt {
                if g.shape != p.shape {
                    return Err(FtPyError::runtime(format!(
                        "gradient shape {:?} does not match parameter shape {:?}",
                        g.shape, p.shape
                    )));
                }
                live_grads.push(Some(g.to_f64_vec()?));
            } else {
                if self.had_grad_set[i] {
                    need_clean_session = true;
                }
                live_grads.push(None);
            }
        }

        if need_clean_session {
            self.rebuild_clean_session_preserving_state()?;
        }

        // Sync live parameter values and gradients into the FrankenTorchSession
        for (i, ((p, &node), g_opt)) in self
            .params
            .iter()
            .zip(self.param_nodes.iter())
            .zip(live_grads)
            .enumerate()
        {
            let p_vals = p.to_f64_vec()?;
            self.session.tensor_update_param_values(node, p_vals)?;
            if let Some(g_vals) = g_opt {
                self.session.tensor_set_accumulated_gradient(node, g_vals)?;
                self.had_grad_set[i] = true;
            }
        }

        // Execute the actual `ft-optim` step!
        match &mut self.opt {
            RustOptImpl::Sgd(o) => o.step(&mut self.session, &self.dummy_report)?,
            RustOptImpl::Adam(o) => o.step(&mut self.session, &self.dummy_report)?,
            RustOptImpl::AdamW(o) => o.step(&mut self.session, &self.dummy_report)?,
        }
        inc_ft_optim_steps();

        // Write updated parameters back into live shared storages (bumping storage version!)
        for (i, (p, &node)) in self.params.iter().zip(self.param_nodes.iter()).enumerate() {
            if self.had_grad_set[i] {
                let updated: Vec<f64> = match p.dtype {
                    DType::F64 => self.session.tensor_values(node)?,
                    DType::F32 | DType::F16 | DType::BF16 => self
                        .session
                        .tensor_values_f32(node)?
                        .into_iter()
                        .map(f64::from)
                        .collect(),
                    other => {
                        return Err(FtPyError::runtime(format!(
                            "optimizer parameter must be floating-point, got {other:?}"
                        )));
                    }
                };
                ops::optimizer_write_param_f64(p, &updated)?;
            }
        }

        Ok(())
    }

    fn zero_grad(&mut self, set_to_none: bool) -> FtPyResult<()> {
        for p in &self.params {
            let mut guard = p
                .grad
                .write()
                .map_err(|_| FtPyError::runtime("grad lock poisoned"))?;
            if set_to_none {
                *guard = None;
            } else if let Some(ref existing) = *guard {
                let prev = crate::autograd::set_grad_enabled(false);
                let res = ops::fill_inplace(existing, 0.0);
                crate::autograd::set_grad_enabled(prev);
                res?;
            }
        }
        Ok(())
    }
}

pub type LoadedAdamParamState = (u64, Vec<f64>, Vec<f64>, Option<Vec<f64>>);

/// Exported per-parameter state snapshot for Python `state_dict()`.
#[derive(Debug, Clone)]
pub enum ExportedParamState {
    Sgd {
        momentum_buffer: Option<Arc<TensorInner>>,
    },
    Adam {
        step: u64,
        exp_avg: Arc<TensorInner>,
        exp_avg_sq: Arc<TensorInner>,
        max_exp_avg_sq: Option<Arc<TensorInner>>,
    },
}

/// Thread-safe Rust optimizer handle driving `ft-optim`.
pub struct RustOptimizerHandle {
    groups: Mutex<Vec<OptGroupState>>,
}

impl RustOptimizerHandle {
    pub fn new_sgd(groups_in: Vec<(Vec<Arc<TensorInner>>, SgdConfig)>) -> FtPyResult<Self> {
        let mut groups = Vec::with_capacity(groups_in.len());
        for (params, cfg) in groups_in {
            groups.push(OptGroupState::new_sgd(params, cfg)?);
        }
        Ok(Self {
            groups: Mutex::new(groups),
        })
    }

    pub fn new_adam(groups_in: Vec<(Vec<Arc<TensorInner>>, AdamConfig)>) -> FtPyResult<Self> {
        let mut groups = Vec::with_capacity(groups_in.len());
        for (params, cfg) in groups_in {
            groups.push(OptGroupState::new_adam(params, cfg)?);
        }
        Ok(Self {
            groups: Mutex::new(groups),
        })
    }

    pub fn set_group_lr(&self, group_idx: usize, lr: f64) -> FtPyResult<()> {
        let mut guard = self
            .groups
            .lock()
            .map_err(|_| FtPyError::runtime("optimizer lock poisoned"))?;
        let group = guard
            .get_mut(group_idx)
            .ok_or_else(|| FtPyError::index("param group index out of range"))?;
        group.set_lr(lr);
        Ok(())
    }

    pub fn step(&self) -> FtPyResult<()> {
        let mut guard = self
            .groups
            .lock()
            .map_err(|_| FtPyError::runtime("optimizer lock poisoned"))?;
        for group in guard.iter_mut() {
            group.step()?;
        }
        Ok(())
    }

    pub fn zero_grad(&self, set_to_none: bool) -> FtPyResult<()> {
        let mut guard = self
            .groups
            .lock()
            .map_err(|_| FtPyError::runtime("optimizer lock poisoned"))?;
        for group in guard.iter_mut() {
            group.zero_grad(set_to_none)?;
        }
        Ok(())
    }

    /// Export per-parameter state in global parameter index order.
    #[allow(clippy::cast_possible_truncation)]
    pub fn export_states(&self) -> FtPyResult<Vec<(usize, ExportedParamState)>> {
        let guard = self
            .groups
            .lock()
            .map_err(|_| FtPyError::runtime("optimizer lock poisoned"))?;
        let mut out = Vec::new();
        let mut global_idx = 0usize;
        for group in guard.iter() {
            let sd = group.state_dict()?;
            match sd.state {
                OptimizerState::Sgd(s) => {
                    for (local_i, buf_opt) in s.momentum_buffers.into_iter().enumerate() {
                        if let Some(buf) = buf_opt {
                            let p = &group.params[local_i];
                            let t = vec_f64_to_tensor(buf, p.shape.clone(), p.dtype)?;
                            out.push((
                                global_idx,
                                ExportedParamState::Sgd {
                                    momentum_buffer: Some(t),
                                },
                            ));
                        }
                        global_idx += 1;
                    }
                }
                OptimizerState::Adam(a) | OptimizerState::AdamW(a) => {
                    for (local_i, p_state_opt) in a.parameters.into_iter().enumerate() {
                        if let Some(ps) = p_state_opt {
                            let p = &group.params[local_i];
                            let exp_avg = vec_f64_to_tensor(ps.exp_avg, p.shape.clone(), p.dtype)?;
                            let exp_avg_sq =
                                vec_f64_to_tensor(ps.exp_avg_sq, p.shape.clone(), p.dtype)?;
                            let max_exp_avg_sq = match ps.max_exp_avg_sq {
                                Some(m) => Some(vec_f64_to_tensor(m, p.shape.clone(), p.dtype)?),
                                None => None,
                            };
                            out.push((
                                global_idx,
                                ExportedParamState::Adam {
                                    step: ps.step,
                                    exp_avg,
                                    exp_avg_sq,
                                    max_exp_avg_sq,
                                },
                            ));
                        }
                        global_idx += 1;
                    }
                }
                _ => unreachable!(),
            }
        }
        Ok(out)
    }

    pub fn load_sgd_group(
        &self,
        group_idx: usize,
        cfg: SgdConfig,
        momentum_buffers: Vec<Option<Vec<f64>>>,
    ) -> FtPyResult<()> {
        let mut guard = self
            .groups
            .lock()
            .map_err(|_| FtPyError::runtime("optimizer lock poisoned"))?;
        let group = guard
            .get_mut(group_idx)
            .ok_or_else(|| FtPyError::index("param group index out of range"))?;
        let params_meta: Vec<OptimizerParameterMetadata> = group
            .params
            .iter()
            .map(|p| OptimizerParameterMetadata {
                shape: p.shape.clone(),
                dtype: p.dtype,
            })
            .collect();
        let sd = OptimizerStateDict {
            version: OPTIMIZER_STATE_VERSION,
            parameters: params_meta,
            state: OptimizerState::Sgd(SgdState {
                lr: cfg.lr,
                momentum: cfg.momentum,
                dampening: cfg.dampening,
                weight_decay: cfg.weight_decay,
                nesterov: cfg.nesterov,
                maximize: cfg.maximize,
                momentum_buffers,
            }),
        };
        group.load_state_dict(&sd)
    }

    pub fn load_adam_group(
        &self,
        group_idx: usize,
        cfg: AdamConfig,
        param_states: Vec<Option<LoadedAdamParamState>>,
    ) -> FtPyResult<()> {
        let mut guard = self
            .groups
            .lock()
            .map_err(|_| FtPyError::runtime("optimizer lock poisoned"))?;
        let group = guard
            .get_mut(group_idx)
            .ok_or_else(|| FtPyError::index("param group index out of range"))?;
        let params_meta: Vec<OptimizerParameterMetadata> = group
            .params
            .iter()
            .map(|p| OptimizerParameterMetadata {
                shape: p.shape.clone(),
                dtype: p.dtype,
            })
            .collect();
        let converted: Vec<Option<AdamParameterState>> = param_states
            .into_iter()
            .map(|opt| {
                opt.map(
                    |(step, exp_avg, exp_avg_sq, max_exp_avg_sq)| AdamParameterState {
                        step,
                        exp_avg,
                        exp_avg_sq,
                        max_exp_avg_sq,
                    },
                )
            })
            .collect();
        let adam_state = AdamState {
            lr: cfg.lr,
            betas: [cfg.beta1, cfg.beta2],
            eps: cfg.eps,
            weight_decay: cfg.weight_decay,
            amsgrad: cfg.amsgrad,
            maximize: cfg.maximize,
            parameters: converted,
        };
        let state = if cfg.decoupled_weight_decay {
            OptimizerState::AdamW(adam_state)
        } else {
            OptimizerState::Adam(adam_state)
        };
        let sd = OptimizerStateDict {
            version: OPTIMIZER_STATE_VERSION,
            parameters: params_meta,
            state,
        };
        group.load_state_dict(&sd)
    }
}

#[allow(clippy::cast_possible_truncation)]
fn vec_f64_to_tensor(
    vals: Vec<f64>,
    shape: Vec<usize>,
    dtype: DType,
) -> FtPyResult<Arc<TensorInner>> {
    let data = match dtype {
        DType::F64 => StorageData::F64(vals),
        DType::F32 => StorageData::F32(vals.into_iter().map(|v| v as f32).collect()),
        DType::F16 => StorageData::F16(
            vals.into_iter()
                .map(|v| ft_core::Float16::from_f32(v as f32))
                .collect(),
        ),
        DType::BF16 => StorageData::BF16(
            vals.into_iter()
                .map(|v| ft_core::BFloat16::from_f32(v as f32))
                .collect(),
        ),
        other => {
            return Err(FtPyError::runtime(format!(
                "unsupported optimizer state dtype {other:?}"
            )));
        }
    };
    TensorInner::new_contiguous(data, shape, false)
}
