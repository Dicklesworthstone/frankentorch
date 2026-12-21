#![forbid(unsafe_code)]

use std::fmt;

use pyo3::PyErr;
use pyo3::exceptions::{
    PyIndexError, PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError,
};

#[derive(Debug, Clone)]
pub enum FtPyError {
    Runtime(String),
    Value(String),
    Type(String),
    Index(String),
    NotImplemented(String),
}

impl FtPyError {
    pub fn runtime(msg: impl Into<String>) -> Self {
        Self::Runtime(msg.into())
    }

    pub fn value(msg: impl Into<String>) -> Self {
        Self::Value(msg.into())
    }

    pub fn type_err(msg: impl Into<String>) -> Self {
        Self::Type(msg.into())
    }

    pub fn index(msg: impl Into<String>) -> Self {
        Self::Index(msg.into())
    }

    pub fn not_implemented(msg: impl Into<String>) -> Self {
        Self::NotImplemented(msg.into())
    }
}

impl fmt::Display for FtPyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Runtime(m)
            | Self::Value(m)
            | Self::Type(m)
            | Self::Index(m)
            | Self::NotImplemented(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for FtPyError {}

impl From<FtPyError> for PyErr {
    fn from(err: FtPyError) -> Self {
        match err {
            FtPyError::Runtime(m) => PyRuntimeError::new_err(m),
            FtPyError::Value(m) => PyValueError::new_err(m),
            FtPyError::Type(m) => PyTypeError::new_err(m),
            FtPyError::Index(m) => PyIndexError::new_err(m),
            FtPyError::NotImplemented(m) => PyNotImplementedError::new_err(m),
        }
    }
}

impl From<ft_core::TensorMetaError> for FtPyError {
    fn from(err: ft_core::TensorMetaError) -> Self {
        Self::Runtime(err.to_string())
    }
}

impl From<ft_core::DenseTensorError> for FtPyError {
    fn from(err: ft_core::DenseTensorError) -> Self {
        Self::Runtime(err.to_string())
    }
}

impl From<ft_kernel_cpu::KernelError> for FtPyError {
    fn from(err: ft_kernel_cpu::KernelError) -> Self {
        match err {
            ft_kernel_cpu::KernelError::InvalidDimension { dim, ndim } => Self::Index(format!(
                "Dimension out of range (expected to be in range of [-{}, {}], but got {})",
                ndim.max(1),
                ndim.saturating_sub(1),
                dim
            )),
            other => Self::Runtime(other.to_string()),
        }
    }
}

impl From<ft_autograd::AutogradError> for FtPyError {
    fn from(err: ft_autograd::AutogradError) -> Self {
        Self::Runtime(err.to_string())
    }
}

pub type FtPyResult<T> = Result<T, FtPyError>;
