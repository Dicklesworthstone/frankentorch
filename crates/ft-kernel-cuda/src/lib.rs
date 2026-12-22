//! CUDA Driver API gateway. The CUDA library is loaded at runtime, so callers
//! compile on systems without an NVIDIA driver or CUDA toolkit.
//!
//! This crate is the sole unsafe boundary for probing CUDA. It does not create
//! a driver context until a future compute backend can own its full lifecycle.
#![allow(unsafe_code)]

pub mod compute;
pub use compute::{
    AsKernelArg, ComputeContext, DeviceBuffer, Event, Function, Grid, KernelArg, MathMode, Module,
    PinnedBuffer, Stream,
};

use std::ffi::{CStr, c_char, c_int};
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Unavailable,
    Driver(String),
    Kernel(String),
    SizeOverflow(&'static str),
    OutOfBounds {
        offset: usize,
        len: usize,
        capacity: usize,
    },
    BufferTooLarge { requested: usize, maximum: usize },
    Launch(String),
    Context(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable => f.write_str("CUDA driver or usable device unavailable"),
            Self::Driver(message) => write!(f, "CUDA driver: {message}"),
            Self::Kernel(message) => write!(f, "CUDA kernel: {message}"),
            Self::SizeOverflow(name) => write!(f, "CUDA {name} size overflow"),
            Self::OutOfBounds {
                offset,
                len,
                capacity,
            } => write!(
                f,
                "CUDA buffer range [{offset}..{offset}+{len}] exceeds capacity {capacity}"
            ),
            Self::BufferTooLarge { requested, maximum } => {
                write!(f, "CUDA allocation {requested} exceeds maximum {maximum}")
            }
            Self::Launch(message) => write!(f, "CUDA launch: {message}"),
            Self::Context(message) => write!(f, "CUDA context: {message}"),
        }
    }
}

impl std::error::Error for Error {}

type Init = unsafe extern "C" fn(u32) -> c_int;
type DeviceGetCount = unsafe extern "C" fn(*mut c_int) -> c_int;
type DeviceGet = unsafe extern "C" fn(*mut c_int, c_int) -> c_int;
type DeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int;
type DeviceTotalMem = unsafe extern "C" fn(*mut usize, c_int) -> c_int;
type DeviceComputeCapability = unsafe extern "C" fn(*mut c_int, *mut c_int, c_int) -> c_int;
type DeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;

struct Driver {
    _library: libloading::Library,
    init: Init,
    device_get_count: DeviceGetCount,
    device_get: DeviceGet,
    device_get_name: DeviceGetName,
    device_total_mem: DeviceTotalMem,
    compute_capability: DeviceComputeCapability,
    device_get_attribute: DeviceGetAttribute,
}

impl Driver {
    fn load() -> Result<Self, Error> {
        #[cfg(target_os = "windows")]
        const NAMES: &[&str] = &["nvcuda.dll"];
        #[cfg(target_os = "linux")]
        const NAMES: &[&str] = &["libcuda.so.1", "libcuda.so"];
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        const NAMES: &[&str] = &[];
        let library = NAMES
            .iter()
            .find_map(|name| {
                // SAFETY: The CUDA driver library is held in Driver for as long
                // as any obtained function pointer can be called.
                unsafe { libloading::Library::new(name).ok() }
            })
            .ok_or(Error::Unavailable)?;
        // SAFETY: Every symbol has the signature defined in the CUDA Driver
        // API. We copy function pointers and retain the library handle.
        unsafe {
            let init = *library
                .get::<Init>(b"cuInit\0")
                .map_err(|_| Error::Unavailable)?;
            let device_get_count = *library
                .get::<DeviceGetCount>(b"cuDeviceGetCount\0")
                .map_err(|_| Error::Unavailable)?;
            let device_get = *library
                .get::<DeviceGet>(b"cuDeviceGet\0")
                .map_err(|_| Error::Unavailable)?;
            let device_get_name = *library
                .get::<DeviceGetName>(b"cuDeviceGetName\0")
                .map_err(|_| Error::Unavailable)?;
            let device_total_mem = *library
                .get::<DeviceTotalMem>(b"cuDeviceTotalMem_v2\0")
                .map_err(|_| Error::Unavailable)?;
            let compute_capability = *library
                .get::<DeviceComputeCapability>(b"cuDeviceComputeCapability\0")
                .map_err(|_| Error::Unavailable)?;
            let device_get_attribute = *library
                .get::<DeviceGetAttribute>(b"cuDeviceGetAttribute\0")
                .map_err(|_| Error::Unavailable)?;
            Ok(Self {
                _library: library,
                init,
                device_get_count,
                device_get,
                device_get_name,
                device_total_mem,
                compute_capability,
                device_get_attribute,
            })
        }
    }

    fn count(&self) -> Result<usize, Error> {
        // SAFETY: CUDA writes to the supplied initialized integer pointer.
        if unsafe { (self.init)(0) } != 0 {
            return Err(Error::Unavailable);
        }
        let mut count = 0;
        // SAFETY: Driver initialized and output pointer valid for one integer.
        if unsafe { (self.device_get_count)(&mut count) } != 0 || count < 0 {
            return Err(Error::Unavailable);
        }
        Ok(count as usize)
    }

    fn get(&self, ordinal: usize) -> Result<c_int, Error> {
        if ordinal >= self.count()? {
            return Err(Error::Unavailable);
        }
        let ordinal = c_int::try_from(ordinal).map_err(|_| Error::Unavailable)?;
        let mut device = 0;
        // SAFETY: The ordinal was checked and output pointer is valid.
        let result = unsafe { (self.device_get)(&mut device, ordinal) };
        check_driver(result, "cuDeviceGet")?;
        Ok(device)
    }
}

fn check_driver(code: c_int, operation: &str) -> Result<(), Error> {
    if code == 0 {
        Ok(())
    } else {
        Err(Error::Driver(format!(
            "{operation} failed with CUDA error {code}"
        )))
    }
}

/// A device probe and its dynamically loaded driver functions.
/// This is not a CUDA context; execution APIs must establish a context first.
pub struct Gateway {
    _driver: Driver,
    _device: c_int,
    name: String,
    total_memory: usize,
    capability: (u32, u32),
    max_threads: usize,
    shared_memory: usize,
}

impl Gateway {
    #[must_use]
    pub fn is_available() -> bool {
        Self::device_count().is_ok_and(|count| count > 0)
    }

    pub fn device_count() -> Result<usize, Error> {
        Driver::load()?.count()
    }

    pub fn open() -> Result<Self, Error> {
        Self::open_device(0)
    }

    pub fn open_device(ordinal: usize) -> Result<Self, Error> {
        let driver = Driver::load()?;
        let device = driver.get(ordinal)?;
        let mut name = [0 as c_char; 256];
        // SAFETY: CUDA writes no more than 256 bytes to the bounded name buffer.
        check_driver(
            unsafe { (driver.device_get_name)(name.as_mut_ptr(), 256, device) },
            "cuDeviceGetName",
        )?;
        // SAFETY: CUDA writes a NUL-terminated name on success.
        let name = unsafe { CStr::from_ptr(name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let mut total_memory = 0usize;
        // SAFETY: Valid output pointer for the device memory query.
        check_driver(
            unsafe { (driver.device_total_mem)(&mut total_memory, device) },
            "cuDeviceTotalMem_v2",
        )?;
        let (mut major, mut minor) = (0, 0);
        // SAFETY: Valid pointers for two integers.
        check_driver(
            unsafe { (driver.compute_capability)(&mut major, &mut minor, device) },
            "cuDeviceComputeCapability",
        )?;
        // CUDA_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 1,
        // CUDA_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK = 8.
        let attribute = |key| -> Result<usize, Error> {
            let mut value = 0;
            // SAFETY: A valid device and output pointer are provided.
            check_driver(
                unsafe { (driver.device_get_attribute)(&mut value, key, device) },
                "cuDeviceGetAttribute",
            )?;
            usize::try_from(value).map_err(|_| Error::Driver("negative device attribute".into()))
        };
        let max_threads = attribute(1)?;
        let shared_memory = attribute(8)?;
        Ok(Self {
            _driver: driver,
            _device: device,
            name,
            total_memory,
            capability: (major as u32, minor as u32),
            max_threads,
            shared_memory,
        })
    }

    pub fn device_name(&self) -> &str {
        &self.name
    }

    pub fn total_memory_bytes(&self) -> usize {
        self.total_memory
    }

    pub fn compute_capability(&self) -> (u32, u32) {
        self.capability
    }

    pub fn max_threads_per_block(&self) -> usize {
        self.max_threads
    }

    pub fn shared_memory_per_block(&self) -> usize {
        self.shared_memory
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_driver_is_a_typed_error() {
        match Gateway::open() {
            Ok(gateway) => {
                assert!(!gateway.device_name().is_empty());
                assert!(gateway.total_memory_bytes() > 0);
                assert!(gateway.max_threads_per_block() > 0);
            }
            Err(Error::Unavailable | Error::Driver(_)) => {}
            Err(error) => panic!("unexpected CUDA probe error: {error}"),
        }
    }

    #[test]
    fn out_of_range_device_is_unavailable() {
        assert!(matches!(
            Gateway::open_device(usize::MAX),
            Err(Error::Unavailable)
        ));
    }

    #[test]
    fn errors_have_actionable_messages() {
        assert!(Error::Driver("test".into()).to_string().contains("test"));
        assert!(Error::Unavailable.to_string().contains("unavailable"));
    }
}
