//! Nondifferentiable token IDs and offsets accepted by embedding modules.

use super::incompatible_error;
use ft_api::FrankenTorchSession;
use ft_autograd::{AutogradError, TensorNodeId};
use ft_core::{DenseI32Tensor, DenseI64Tensor, Device, TensorMeta};

/// Native integer tokens or offsets, or an existing F64 tape index tensor.
#[derive(Clone, Copy)]
pub enum EmbeddingIndices<'a> {
    I32(&'a DenseI32Tensor),
    I64(&'a DenseI64Tensor),
    Tensor(TensorNodeId),
}

impl<'a> From<&'a DenseI32Tensor> for EmbeddingIndices<'a> {
    fn from(value: &'a DenseI32Tensor) -> Self {
        Self::I32(value)
    }
}

impl<'a> From<&'a DenseI64Tensor> for EmbeddingIndices<'a> {
    fn from(value: &'a DenseI64Tensor) -> Self {
        Self::I64(value)
    }
}

impl From<TensorNodeId> for EmbeddingIndices<'_> {
    fn from(value: TensorNodeId) -> Self {
        Self::Tensor(value)
    }
}

impl EmbeddingIndices<'_> {
    pub(super) fn read(
        self,
        session: &FrankenTorchSession,
        device: Device,
    ) -> Result<(Vec<usize>, Vec<usize>), AutogradError> {
        let invalid =
            || incompatible_error("embedding indices and offsets must be non-negative integers");
        let shape = |meta: &TensorMeta| {
            if meta.device() != device {
                return Err(incompatible_error(
                    "embedding indices and offsets must be on the weight device",
                ));
            }
            Ok(meta.shape().to_vec())
        };
        let checked = |v: i64| usize::try_from(v).map_err(|_| invalid());
        match self {
            Self::I32(t) => Ok((
                shape(t.meta())?,
                t.contiguous_values()?
                    .iter()
                    .map(|&v| checked(i64::from(v)))
                    .collect::<Result<_, _>>()?,
            )),
            Self::I64(t) => Ok((
                shape(t.meta())?,
                t.contiguous_values()?
                    .iter()
                    .map(|&v| checked(v))
                    .collect::<Result<_, _>>()?,
            )),
            Self::Tensor(id) => {
                let t = session.tensor_snapshot(id)?;
                let shape = shape(t.meta())?;
                let t = if t.meta().is_contiguous() {
                    t
                } else {
                    t.to_contiguous()?
                };
                let values = t
                    .contiguous_values()?
                    .iter()
                    .map(|&v| {
                        if v < 0.0 || v.fract() != 0.0 || v >= 2.0f64.powi(usize::BITS as i32) {
                            Err(invalid())
                        } else {
                            Ok(v as usize)
                        }
                    })
                    .collect::<Result<_, _>>()?;
                Ok((shape, values))
            }
        }
    }
}
