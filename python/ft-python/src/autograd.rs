#![forbid(unsafe_code)]

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use ft_api::FrankenTorchSession;
use ft_core::{DType, ExecutionMode, contiguous_strides};

use crate::error::{FtPyError, FtPyResult};
use crate::ops;
use crate::storage::{
    SharedStorage, StorageData, checked_numel, gather_bool, gather_f32, gather_f64, gather_i32,
    gather_i64, is_view_contiguous, validate_view_bounds,
};

static NEXT_TENSOR_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_NODE_ID: AtomicU64 = AtomicU64::new(1);

// Live runtime dispatch counters proving real FrankenTorch Rust crates execute.
static FT_CORE_CALLS: AtomicU64 = AtomicU64::new(0);
static FT_KERNEL_CPU_CALLS: AtomicU64 = AtomicU64::new(0);
static FT_API_CALLS: AtomicU64 = AtomicU64::new(0);
static FT_OPTIM_STEPS: AtomicU64 = AtomicU64::new(0);
static AUTOGRAD_BACKWARD_CALLS: AtomicU64 = AtomicU64::new(0);

pub fn inc_ft_core_calls() {
    FT_CORE_CALLS.fetch_add(1, Ordering::Relaxed);
}

pub fn inc_ft_kernel_cpu_calls() {
    FT_KERNEL_CPU_CALLS.fetch_add(1, Ordering::Relaxed);
}

pub fn inc_ft_api_calls() {
    FT_API_CALLS.fetch_add(1, Ordering::Relaxed);
}

pub fn inc_ft_optim_steps() {
    FT_OPTIM_STEPS.fetch_add(1, Ordering::Relaxed);
}

pub fn inc_autograd_backward_calls() {
    AUTOGRAD_BACKWARD_CALLS.fetch_add(1, Ordering::Relaxed);
}

#[derive(Debug, Clone, Copy)]
pub struct DispatchCounters {
    pub ft_core_calls: u64,
    pub ft_kernel_cpu_calls: u64,
    pub ft_api_calls: u64,
    pub ft_optim_steps: u64,
    pub autograd_backward_calls: u64,
}

#[must_use]
pub fn snapshot_dispatch_counters() -> DispatchCounters {
    DispatchCounters {
        ft_core_calls: FT_CORE_CALLS.load(Ordering::Relaxed),
        ft_kernel_cpu_calls: FT_KERNEL_CPU_CALLS.load(Ordering::Relaxed),
        ft_api_calls: FT_API_CALLS.load(Ordering::Relaxed),
        ft_optim_steps: FT_OPTIM_STEPS.load(Ordering::Relaxed),
        autograd_backward_calls: AUTOGRAD_BACKWARD_CALLS.load(Ordering::Relaxed),
    }
}

pub fn reset_dispatch_counters() {
    FT_CORE_CALLS.store(0, Ordering::Relaxed);
    FT_KERNEL_CPU_CALLS.store(0, Ordering::Relaxed);
    FT_API_CALLS.store(0, Ordering::Relaxed);
    FT_OPTIM_STEPS.store(0, Ordering::Relaxed);
    AUTOGRAD_BACKWARD_CALLS.store(0, Ordering::Relaxed);
}

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
}

static DEFAULT_DTYPE: RwLock<DType> = RwLock::new(DType::F32);
static GLOBAL_RNG_SESSION: OnceLock<Mutex<FrankenTorchSession>> = OnceLock::new();

pub fn global_rng_session() -> &'static Mutex<FrankenTorchSession> {
    GLOBAL_RNG_SESSION.get_or_init(|| Mutex::new(FrankenTorchSession::new(ExecutionMode::Strict)))
}

#[must_use]
pub fn is_grad_enabled() -> bool {
    GRAD_ENABLED.with(Cell::get)
}

pub fn set_grad_enabled(enabled: bool) -> bool {
    GRAD_ENABLED.with(|cell| cell.replace(enabled))
}

#[must_use]
pub fn get_default_dtype() -> DType {
    DEFAULT_DTYPE.read().map(|g| *g).unwrap_or(DType::F32)
}

pub fn set_default_dtype(dtype: DType) -> FtPyResult<()> {
    if !dtype.is_floating_point() {
        return Err(FtPyError::type_err(
            "only floating-point types are supported as the default type",
        ));
    }
    if let Ok(mut guard) = DEFAULT_DTYPE.write() {
        *guard = dtype;
    }
    Ok(())
}

/// Indexing step recorded for backward through basic indexing (`__getitem__`).
#[derive(Debug, Clone)]
pub enum SliceStep {
    Int(usize),
    Range {
        start: usize,
        step: usize,
        len: usize,
    },
    NewAxis,
}

#[derive(Debug, Clone)]
pub enum BackwardOp {
    Add {
        lhs_shape: Vec<usize>,
        rhs_shape: Vec<usize>,
        lhs_dtype: DType,
        rhs_dtype: DType,
        alpha: f64,
    },
    Sub {
        lhs_shape: Vec<usize>,
        rhs_shape: Vec<usize>,
        lhs_dtype: DType,
        rhs_dtype: DType,
        alpha: f64,
    },
    Mul {
        lhs_shape: Vec<usize>,
        rhs_shape: Vec<usize>,
        lhs_dtype: DType,
        rhs_dtype: DType,
    },
    Div {
        lhs_shape: Vec<usize>,
        rhs_shape: Vec<usize>,
        lhs_dtype: DType,
        rhs_dtype: DType,
    },
    Neg,
    Abs,
    Exp,
    Log,
    Sqrt,
    PowScalar {
        exponent: f64,
    },
    PowTensor {
        lhs_shape: Vec<usize>,
        rhs_shape: Vec<usize>,
        lhs_dtype: DType,
        rhs_dtype: DType,
    },
    Clamp {
        min_val: Option<f64>,
        max_val: Option<f64>,
    },
    Relu,
    Tanh,
    Sigmoid,
    Gelu {
        approximate_tanh: bool,
    },
    MatMul {
        lhs_shape: Vec<usize>,
        rhs_shape: Vec<usize>,
        lhs_dtype: DType,
        rhs_dtype: DType,
    },
    Addmm {
        input_shape: Vec<usize>,
        mat1_shape: Vec<usize>,
        mat2_shape: Vec<usize>,
        input_dtype: DType,
        mat1_dtype: DType,
        mat2_dtype: DType,
        beta: f64,
        alpha: f64,
    },
    Linear {
        input_shape: Vec<usize>,
        weight_shape: Vec<usize>,
        bias_shape: Option<Vec<usize>>,
        input_dtype: DType,
    },
    Sum {
        input_shape: Vec<usize>,
        dims: Option<Vec<usize>>,
        keepdim: bool,
        input_dtype: DType,
    },
    Mean {
        input_shape: Vec<usize>,
        dims: Option<Vec<usize>>,
        keepdim: bool,
        count: usize,
        input_dtype: DType,
    },
    Softmax {
        dim: usize,
    },
    LogSoftmax {
        dim: usize,
    },
    LayerNorm {
        normalized_shape: Vec<usize>,
        eps: f64,
        has_weight: bool,
        has_bias: bool,
    },
    MseLoss {
        input_shape: Vec<usize>,
        target_shape: Vec<usize>,
        input_dtype: DType,
        target_dtype: DType,
        reduction: String,
    },
    CrossEntropy {
        input_shape: Vec<usize>,
        classes: usize,
        target_indices: Option<Vec<usize>>,
        keep_mask: Option<Vec<f64>>,
        class_weights: Option<Vec<f64>>,
        reduction: String,
        label_smoothing: f64,
    },
    Cat {
        dim: usize,
        sizes: Vec<usize>,
        input_dtypes: Vec<DType>,
    },
    Stack {
        dim: usize,
        input_dtypes: Vec<DType>,
    },
    View {
        input_shape: Vec<usize>,
    },
    Transpose {
        dim0: usize,
        dim1: usize,
    },
    Permute {
        dims: Vec<usize>,
    },
    Narrow {
        input_shape: Vec<usize>,
        dim: usize,
        start: usize,
    },
    Slice {
        input_shape: Vec<usize>,
        steps: Vec<SliceStep>,
    },
    AsStrided {
        input_shape: Vec<usize>,
        input_strides: Vec<usize>,
        input_offset: usize,
        view_shape: Vec<usize>,
        view_strides: Vec<usize>,
        view_offset: usize,
        storage_len: usize,
    },
    Squeeze {
        input_shape: Vec<usize>,
    },
    Unsqueeze {
        dim: usize,
    },
    Expand {
        input_shape: Vec<usize>,
    },
    Identity,
    ToDType {
        input_dtype: DType,
    },
    Zero,
    CopyFrom {
        src_shape: Vec<usize>,
        src_dtype: DType,
    },
}

impl BackwardOp {
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self {
            Self::Add { .. } => "AddBackward0",
            Self::Sub { .. } => "SubBackward0",
            Self::Mul { .. } => "MulBackward0",
            Self::Div { .. } => "DivBackward0",
            Self::Neg => "NegBackward0",
            Self::Abs => "AbsBackward0",
            Self::Exp => "ExpBackward0",
            Self::Log => "LogBackward0",
            Self::Sqrt => "SqrtBackward0",
            Self::PowScalar { .. } | Self::PowTensor { .. } => "PowBackward0",
            Self::Clamp { .. } => "ClampBackward0",
            Self::Relu => "ReluBackward0",
            Self::Tanh => "TanhBackward0",
            Self::Sigmoid => "SigmoidBackward0",
            Self::Gelu { .. } => "GeluBackward0",
            Self::MatMul { .. } => "MmBackward0",
            Self::Addmm { .. } => "AddmmBackward0",
            Self::Linear { .. } => "AddmmBackward0",
            Self::Sum { .. } => "SumBackward0",
            Self::Mean { .. } => "MeanBackward0",
            Self::Softmax { .. } => "SoftmaxBackward0",
            Self::LogSoftmax { .. } => "LogSoftmaxBackward0",
            Self::LayerNorm { .. } => "NativeLayerNormBackward0",
            Self::MseLoss { .. } => "MseLossBackward0",
            Self::CrossEntropy { .. } => "NllLossBackward0",
            Self::Cat { .. } => "CatBackward0",
            Self::Stack { .. } => "StackBackward0",
            Self::View { .. } => "ViewBackward0",
            Self::Transpose { .. } => "TransposeBackward0",
            Self::Permute { .. } => "PermuteBackward0",
            Self::Narrow { .. } => "SliceBackward0",
            Self::Slice { .. } => "SliceBackward0",
            Self::AsStrided { .. } => "AsStridedBackward0",
            Self::Squeeze { .. } => "SqueezeBackward0",
            Self::Unsqueeze { .. } => "UnsqueezeBackward0",
            Self::Expand { .. } => "ExpandBackward0",
            Self::Identity => "CloneBackward0",
            Self::ToDType { .. } => "ToCopyBackward0",
            Self::Zero => "ZeroBackward0",
            Self::CopyFrom { .. } => "CopyBackwards",
        }
    }
}

#[derive(Debug)]
pub struct SavedTensor {
    pub tensor: Arc<TensorInner>,
    pub saved_version: u64,
}

impl SavedTensor {
    #[must_use]
    pub fn capture(tensor: &Arc<TensorInner>) -> Self {
        Self {
            saved_version: tensor.version(),
            tensor: Arc::clone(tensor),
        }
    }

    pub fn verify_version(&self) -> FtPyResult<()> {
        let current = self.tensor.version();
        if current != self.saved_version {
            return Err(FtPyError::runtime(format!(
                "one of the variables needed for gradient computation has been modified by an inplace operation: tensor of shape {:?} ({:?}) is at version {}; expected version {} instead",
                self.tensor.shape, self.tensor.dtype, current, self.saved_version
            )));
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct Edge {
    pub target: Arc<TensorInner>,
    pub grad_fn: Option<Arc<GradNode>>,
}

impl Edge {
    #[must_use]
    pub fn to_tensor(target: &Arc<TensorInner>) -> Self {
        Self {
            grad_fn: target.current_grad_fn(),
            target: Arc::clone(target),
        }
    }
}

#[derive(Debug)]
pub struct GradNode {
    pub id: u64,
    pub name: &'static str,
    pub inputs: Vec<Edge>,
    pub saved_tensors: Vec<SavedTensor>,
    pub op: BackwardOp,
    pub consumed: AtomicBool,
}

impl GradNode {
    #[must_use]
    pub fn new(op: BackwardOp, inputs: Vec<Edge>, saved_tensors: Vec<SavedTensor>) -> Arc<Self> {
        let name = op.name();
        Arc::new(Self {
            id: NEXT_NODE_ID.fetch_add(1, Ordering::Relaxed),
            name,
            inputs,
            saved_tensors,
            op,
            consumed: AtomicBool::new(false),
        })
    }
}

#[derive(Debug)]
pub struct TensorInner {
    pub id: u64,
    pub storage: Arc<RwLock<SharedStorage>>,
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
    pub storage_offset: usize,
    pub dtype: DType,
    pub requires_grad: AtomicBool,
    pub is_leaf: AtomicBool,
    pub retain_grad: AtomicBool,
    pub grad: RwLock<Option<Arc<TensorInner>>>,
    pub grad_fn: RwLock<Option<Arc<GradNode>>>,
    /// Weak link to root base tensor if this tensor is a view. Holding `Weak`
    /// ensures deleting the base Python Tensor releases it while the view's
    /// own `Arc<RwLock<SharedStorage>>` keeps the backing memory alive.
    pub base: Option<Weak<TensorInner>>,
    pub base_was_leaf_with_grad: bool,
}

impl TensorInner {
    pub fn new_contiguous(
        data: StorageData,
        shape: Vec<usize>,
        requires_grad: bool,
    ) -> FtPyResult<Arc<Self>> {
        let dtype = data.dtype();
        if requires_grad && !dtype.is_floating_point() {
            return Err(FtPyError::runtime(
                "Only Tensors of floating point and complex dtype can require gradients",
            ));
        }
        let numel = checked_numel(&shape)?;
        if data.len() != numel {
            return Err(FtPyError::runtime(format!(
                "data length {} does not match shape {shape:?} (numel={numel})",
                data.len()
            )));
        }
        let strides = contiguous_strides(&shape);
        let _ = validate_view_bounds(&shape, &strides, 0, dtype, data.len())?;
        inc_ft_core_calls();
        Ok(Arc::new(Self {
            id: NEXT_TENSOR_ID.fetch_add(1, Ordering::Relaxed),
            storage: SharedStorage::new(data),
            shape,
            strides,
            storage_offset: 0,
            dtype,
            requires_grad: AtomicBool::new(requires_grad),
            is_leaf: AtomicBool::new(true),
            retain_grad: AtomicBool::new(false),
            grad: RwLock::new(None),
            grad_fn: RwLock::new(None),
            base: None,
            base_was_leaf_with_grad: false,
        }))
    }

    pub fn new_with_grad_fn(
        data: StorageData,
        shape: Vec<usize>,
        grad_fn: Option<Arc<GradNode>>,
    ) -> FtPyResult<Arc<Self>> {
        let dtype = data.dtype();
        let has_fn = grad_fn.is_some();
        if has_fn && !dtype.is_floating_point() {
            return Err(FtPyError::runtime(
                "Only Tensors of floating point and complex dtype can require gradients",
            ));
        }
        let numel = checked_numel(&shape)?;
        if data.len() != numel {
            return Err(FtPyError::runtime(format!(
                "data length {} does not match shape {shape:?} (numel={numel})",
                data.len()
            )));
        }
        let strides = contiguous_strides(&shape);
        let _ = validate_view_bounds(&shape, &strides, 0, dtype, data.len())?;
        inc_ft_core_calls();
        Ok(Arc::new(Self {
            id: NEXT_TENSOR_ID.fetch_add(1, Ordering::Relaxed),
            storage: SharedStorage::new(data),
            shape,
            strides,
            storage_offset: 0,
            dtype,
            requires_grad: AtomicBool::new(has_fn),
            is_leaf: AtomicBool::new(!has_fn),
            retain_grad: AtomicBool::new(false),
            grad: RwLock::new(None),
            grad_fn: RwLock::new(grad_fn),
            base: None,
            base_was_leaf_with_grad: false,
        }))
    }

    pub fn new_view(
        parent: &Arc<Self>,
        shape: Vec<usize>,
        strides: Vec<usize>,
        storage_offset: usize,
        grad_fn: Option<Arc<GradNode>>,
        detached: bool,
    ) -> FtPyResult<Arc<Self>> {
        let storage_len = parent
            .storage
            .read()
            .map_err(|_| FtPyError::runtime("storage lock poisoned"))?
            .data
            .len();
        let _ = validate_view_bounds(&shape, &strides, storage_offset, parent.dtype, storage_len)?;
        inc_ft_core_calls();

        let (base_weak, base_was_leaf_with_grad) = if detached {
            (None, false)
        } else if let Some(ref existing_base) = parent.base {
            (
                Some(Weak::clone(existing_base)),
                parent.base_was_leaf_with_grad
                    || existing_base
                        .upgrade()
                        .is_some_and(|b| b.is_leaf() && b.requires_grad()),
            )
        } else {
            (
                Some(Arc::downgrade(parent)),
                parent.is_leaf() && parent.requires_grad(),
            )
        };

        let requires_grad = if detached {
            false
        } else {
            grad_fn.is_some() || parent.requires_grad()
        };
        let is_leaf = detached || (!requires_grad && grad_fn.is_none());

        Ok(Arc::new(Self {
            id: NEXT_TENSOR_ID.fetch_add(1, Ordering::Relaxed),
            storage: Arc::clone(&parent.storage),
            shape,
            strides,
            storage_offset,
            dtype: parent.dtype,
            requires_grad: AtomicBool::new(requires_grad),
            is_leaf: AtomicBool::new(is_leaf),
            retain_grad: AtomicBool::new(false),
            grad: RwLock::new(None),
            grad_fn: RwLock::new(if detached { None } else { grad_fn }),
            base: base_weak,
            base_was_leaf_with_grad,
        }))
    }

    #[must_use]
    pub fn numel(&self) -> usize {
        checked_numel(&self.shape).unwrap_or(0)
    }

    #[must_use]
    pub fn is_contiguous(&self) -> bool {
        is_view_contiguous(&self.shape, &self.strides, self.storage_offset, self.dtype)
    }

    #[must_use]
    pub fn storage_id(&self) -> u64 {
        self.storage.read().map(|s| s.id).unwrap_or(0)
    }

    #[must_use]
    pub fn version(&self) -> u64 {
        self.storage.read().map(|s| s.version).unwrap_or(0)
    }

    #[must_use]
    pub fn requires_grad(&self) -> bool {
        self.requires_grad.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn is_leaf(&self) -> bool {
        self.is_leaf.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn is_view(&self) -> bool {
        self.base.is_some()
    }

    #[must_use]
    pub fn is_view_of_leaf_requiring_grad(&self) -> bool {
        if !self.is_view() {
            return false;
        }
        if let Some(ref w) = self.base
            && let Some(b) = w.upgrade()
        {
            return b.is_leaf() && b.requires_grad();
        }
        self.base_was_leaf_with_grad
    }

    #[must_use]
    pub fn current_grad_fn(&self) -> Option<Arc<GradNode>> {
        self.grad_fn.read().ok().and_then(|g| g.clone())
    }

    #[must_use]
    pub fn grad_fn_name(&self) -> Option<&'static str> {
        self.current_grad_fn().map(|n| n.name)
    }

    pub fn set_requires_grad(&self, req: bool) -> FtPyResult<()> {
        if req && !self.dtype.is_floating_point() {
            return Err(FtPyError::runtime(
                "only Tensors of floating point dtype can require gradients",
            ));
        }
        if !self.is_leaf() {
            return Err(FtPyError::runtime(
                "you can only change requires_grad flags of leaf variables.",
            ));
        }
        self.requires_grad.store(req, Ordering::Release);
        Ok(())
    }

    pub fn set_retain_grad(&self) -> FtPyResult<()> {
        if !self.requires_grad() {
            return Err(FtPyError::runtime(
                "can't retain_grad on Tensor that has requires_grad=False",
            ));
        }
        self.retain_grad.store(true, Ordering::Release);
        Ok(())
    }

    pub fn to_f64_vec(&self) -> FtPyResult<Vec<f64>> {
        let guard = self
            .storage
            .read()
            .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
        gather_f64(&guard.data, &self.shape, &self.strides, self.storage_offset)
    }

    pub fn to_f32_vec(&self) -> FtPyResult<Vec<f32>> {
        let guard = self
            .storage
            .read()
            .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
        gather_f32(&guard.data, &self.shape, &self.strides, self.storage_offset)
    }

    pub fn to_i64_vec(&self) -> FtPyResult<Vec<i64>> {
        let guard = self
            .storage
            .read()
            .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
        gather_i64(&guard.data, &self.shape, &self.strides, self.storage_offset)
    }

    pub fn to_i32_vec(&self) -> FtPyResult<Vec<i32>> {
        let guard = self
            .storage
            .read()
            .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
        gather_i32(&guard.data, &self.shape, &self.strides, self.storage_offset)
    }

    pub fn to_bool_vec(&self) -> FtPyResult<Vec<bool>> {
        let guard = self
            .storage
            .read()
            .map_err(|_| FtPyError::runtime("storage lock poisoned"))?;
        gather_bool(&guard.data, &self.shape, &self.strides, self.storage_offset)
    }
}

/// Run reverse-mode automatic differentiation starting from `outputs` with `grad_outputs`.
///
/// When `accumulate_leaf_grads` is true (`Tensor.backward()`), leaf `.grad` and
/// `retain_grad` tensors accumulate gradients in-place.
/// When `accumulate_leaf_grads` is false (`autograd.grad(...)`), leaf `.grad` buffers
/// are untouched and gradients for `requested_inputs` are returned directly.
pub fn run_backward(
    outputs: &[Arc<TensorInner>],
    grad_outputs: Option<&[Arc<TensorInner>]>,
    requested_inputs: Option<&[Arc<TensorInner>]>,
    retain_graph: bool,
    allow_unused: bool,
    accumulate_leaf_grads: bool,
) -> FtPyResult<Vec<Option<Arc<TensorInner>>>> {
    inc_autograd_backward_calls();

    if outputs.is_empty() {
        return Err(FtPyError::runtime(
            "grad requires at least one output tensor",
        ));
    }

    // Prepare root gradients
    let mut initial_grads: Vec<Arc<TensorInner>> = Vec::with_capacity(outputs.len());
    if let Some(g_outs) = grad_outputs {
        if g_outs.len() != outputs.len() {
            return Err(FtPyError::runtime(format!(
                "got {} grad_outputs for {} outputs",
                g_outs.len(),
                outputs.len()
            )));
        }
        for (out, g) in outputs.iter().zip(g_outs.iter()) {
            if out.shape != g.shape {
                return Err(FtPyError::runtime(format!(
                    "Mismatch in shape: grad_output[0] has a shape of {:?} and output[0] has a shape of {:?}.",
                    g.shape, out.shape
                )));
            }
            let g_cast = if g.dtype != out.dtype {
                ops::cast_no_grad(g, out.dtype)?
            } else {
                Arc::clone(g)
            };
            initial_grads.push(g_cast);
        }
    } else {
        for out in outputs {
            if out.numel() != 1 {
                return Err(FtPyError::runtime(
                    "grad can be implicitly created only for scalar outputs",
                ));
            }
            if !out.dtype.is_floating_point() {
                return Err(FtPyError::runtime(
                    "Only Tensors of floating point dtype can require gradients",
                ));
            }
            initial_grads.push(ops::ones_like_no_grad(out)?);
        }
    }

    // Ensure at least one output requires grad
    if outputs.iter().all(|o| !o.requires_grad()) {
        return Err(FtPyError::runtime(
            "element 0 of tensors does not require grad and does not have a grad_fn",
        ));
    }

    // Discover all reachable GradNodes from outputs
    let mut reachable: BTreeMap<u64, Arc<GradNode>> = BTreeMap::new();
    let mut stack: Vec<Arc<GradNode>> = Vec::new();
    for out in outputs {
        if let Some(node) = out.current_grad_fn()
            && !reachable.contains_key(&node.id)
        {
            reachable.insert(node.id, Arc::clone(&node));
            stack.push(node);
        }
    }
    while let Some(node) = stack.pop() {
        for edge in &node.inputs {
            if let Some(ref parent) = edge.grad_fn
                && !reachable.contains_key(&parent.id)
            {
                reachable.insert(parent.id, Arc::clone(parent));
                stack.push(Arc::clone(parent));
            }
        }
    }

    // Check none of the reachable nodes were already consumed
    for node in reachable.values() {
        if node.consumed.load(Ordering::Acquire) {
            return Err(FtPyError::runtime(
                "Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed). Specify retain_graph=True if you need to backward through the graph a second time.",
            ));
        }
    }

    // Compute in-degrees (number of child nodes pointing into each reachable node)
    let mut in_degree: HashMap<u64, usize> = HashMap::with_capacity(reachable.len());
    for &id in reachable.keys() {
        in_degree.insert(id, 0);
    }
    for node in reachable.values() {
        // Count unique child->parent references (each edge contributes 1)
        for edge in &node.inputs {
            if let Some(ref parent) = edge.grad_fn
                && let Some(deg) = in_degree.get_mut(&parent.id)
            {
                *deg += 1;
            }
        }
    }

    // Build deterministic topological execution queue (highest node id first when ready)
    let mut ready: BTreeSet<u64> = BTreeSet::new();
    for (&id, &deg) in &in_degree {
        if deg == 0 {
            ready.insert(id);
        }
    }

    // Incoming gradients indexed by GradNode id, plus tensor-level gradients indexed by tensor id
    let mut node_grads: HashMap<u64, Arc<TensorInner>> = HashMap::new();
    let mut tensor_grads: HashMap<u64, Arc<TensorInner>> = HashMap::new();
    let mut leaf_targets: HashMap<u64, Arc<TensorInner>> = HashMap::new();
    let mut retained_targets: HashMap<u64, Arc<TensorInner>> = HashMap::new();

    for (out, init_g) in outputs.iter().zip(initial_grads) {
        if !out.requires_grad() {
            continue;
        }
        accumulate_into_map(&mut tensor_grads, out.id, &init_g)?;
        if let Some(node) = out.current_grad_fn() {
            accumulate_into_map(&mut node_grads, node.id, &init_g)?;
            if out.retain_grad.load(Ordering::Acquire) {
                retained_targets.insert(out.id, Arc::clone(out));
            }
        } else if out.is_leaf() {
            leaf_targets.insert(out.id, Arc::clone(out));
        }
    }

    let mut visited_order: VecDeque<Arc<GradNode>> = VecDeque::with_capacity(reachable.len());

    // Run reverse-mode traversal in strict no-grad context
    let prev_grad = set_grad_enabled(false);
    let exec_result: FtPyResult<()> = (|| {
        while let Some(node_id) = ready.pop_last() {
            let Some(node) = reachable.get(&node_id).cloned() else {
                continue;
            };
            visited_order.push_back(Arc::clone(&node));

            if let Some(grad_out) = node_grads.remove(&node_id) {
                // Verify ALL saved tensors' version counters BEFORE computing VJP
                for saved in &node.saved_tensors {
                    saved.verify_version()?;
                }

                let input_grads = ops::compute_vjp(&node.op, &grad_out, &node.saved_tensors)?;
                if input_grads.len() != node.inputs.len() {
                    return Err(FtPyError::runtime(format!(
                        "internal autograd error: {} returned {} grads for {} inputs",
                        node.name,
                        input_grads.len(),
                        node.inputs.len()
                    )));
                }

                for (edge, maybe_g) in node.inputs.iter().zip(input_grads) {
                    if let Some(g) = maybe_g
                        && edge.target.requires_grad()
                    {
                        let g_typed = if g.dtype != edge.target.dtype {
                            ops::cast_no_grad(&g, edge.target.dtype)?
                        } else {
                            g
                        };
                        accumulate_into_map(&mut tensor_grads, edge.target.id, &g_typed)?;
                        if let Some(ref parent) = edge.grad_fn {
                            accumulate_into_map(&mut node_grads, parent.id, &g_typed)?;
                            if edge.target.retain_grad.load(Ordering::Acquire) {
                                retained_targets.insert(edge.target.id, Arc::clone(&edge.target));
                            }
                        } else if edge.target.is_leaf() {
                            leaf_targets.insert(edge.target.id, Arc::clone(&edge.target));
                        }
                    }
                }
            }

            // Decrement in-degrees for all parents of this node
            for edge in &node.inputs {
                if let Some(ref parent) = edge.grad_fn
                    && let Some(deg) = in_degree.get_mut(&parent.id)
                {
                    *deg = deg.saturating_sub(1);
                    if *deg == 0 {
                        ready.insert(parent.id);
                    }
                }
            }
        }
        Ok(())
    })();
    set_grad_enabled(prev_grad);

    exec_result?;

    // Mark consumed if retain_graph == false
    if !retain_graph {
        for node in visited_order {
            node.consumed.store(true, Ordering::Release);
        }
    }

    if accumulate_leaf_grads {
        let prev = set_grad_enabled(false);
        let acc_res: FtPyResult<()> = (|| {
            for (tid, target) in leaf_targets.into_iter().chain(retained_targets) {
                if let Some(new_g) = tensor_grads.get(&tid) {
                    let mut guard = target
                        .grad
                        .write()
                        .map_err(|_| FtPyError::runtime("grad lock poisoned"))?;
                    if let Some(existing) = guard.as_ref() {
                        let summed = ops::add_no_grad(existing, new_g, 1.0)?;
                        *guard = Some(summed);
                    } else {
                        *guard = Some(Arc::clone(new_g));
                    }
                }
            }
            Ok(())
        })();
        set_grad_enabled(prev);
        acc_res?;
        return Ok(Vec::new());
    }

    // autograd.grad return path
    let mut results = Vec::new();
    if let Some(inputs) = requested_inputs {
        for inp in inputs {
            if let Some(g) = tensor_grads.get(&inp.id) {
                results.push(Some(Arc::clone(g)));
            } else if allow_unused {
                results.push(None);
            } else {
                return Err(FtPyError::runtime(
                    "One of the differentiated Tensors appears to not have been used in the graph. Set allow_unused=True if this is the desired behavior.",
                ));
            }
        }
    }
    Ok(results)
}

fn accumulate_into_map(
    map: &mut HashMap<u64, Arc<TensorInner>>,
    key: u64,
    grad: &Arc<TensorInner>,
) -> FtPyResult<()> {
    if let Some(existing) = map.get(&key).cloned() {
        let summed = ops::add_no_grad(&existing, grad, 1.0)?;
        map.insert(key, summed);
    } else {
        map.insert(key, Arc::clone(grad));
    }
    Ok(())
}
