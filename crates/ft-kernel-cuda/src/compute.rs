//! Context-owned CUDA allocations and explicit, bounds-checked transfers.
//! The Driver API is loaded dynamically; no CUDA toolkit is needed to compile.
use std::{ffi::{c_int, c_void}, marker::PhantomData, mem::size_of, ops::{Deref,DerefMut}, ptr::NonNull, sync::Arc};
use crate::{Error, Gateway};

type CuContext = *mut c_void;
type Init = unsafe extern "C" fn(u32) -> c_int;
type CtxCreate = unsafe extern "C" fn(*mut CuContext, u32, c_int) -> c_int;
type CtxDestroy = unsafe extern "C" fn(CuContext) -> c_int;
type CtxPush = unsafe extern "C" fn(CuContext) -> c_int;
type CtxPop = unsafe extern "C" fn(*mut CuContext) -> c_int;
type MemAlloc = unsafe extern "C" fn(*mut u64, usize) -> c_int;
type MemFree = unsafe extern "C" fn(u64) -> c_int;
type MemAllocHost = unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int;
type MemFreeHost = unsafe extern "C" fn(*mut c_void) -> c_int;
type MemcpyHtoD = unsafe extern "C" fn(u64, *const c_void, usize) -> c_int;
type MemcpyDtoH = unsafe extern "C" fn(*mut c_void, u64, usize) -> c_int;

struct Api {
    _library: libloading::Library,
    ctx_create: CtxCreate,
    ctx_destroy: CtxDestroy,
    ctx_push: CtxPush,
    ctx_pop: CtxPop,
    mem_alloc: MemAlloc,
    mem_free: MemFree,
    mem_alloc_host: MemAllocHost,
    mem_free_host: MemFreeHost,
    h_to_d: MemcpyHtoD,
    d_to_h: MemcpyDtoH,
}

fn check(code: c_int, operation: &'static str) -> Result<(), Error> {
    if code == 0 { Ok(()) } else {
        Err(Error::Driver(format!("{operation} failed with CUDA error {code}")))
    }
}

impl Api {
    fn load() -> Result<Self, Error> {
        #[cfg(target_os = "windows")]
        const NAMES: &[&str] = &["nvcuda.dll"];
        #[cfg(target_os = "linux")]
        const NAMES: &[&str] = &["libcuda.so.1", "libcuda.so"];
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        const NAMES: &[&str] = &[];
        let library = NAMES.iter().find_map(|name| {
            // SAFETY: The library remains alive in Api for every copied function pointer.
            unsafe { libloading::Library::new(name).ok() }
        }).ok_or(Error::Unavailable)?;
        // SAFETY: All signatures match the CUDA Driver API; the library is retained.
        unsafe {
            macro_rules! sym {
                ($ty:ty, $name:literal) => {
                    *library.get::<$ty>($name).map_err(|_| Error::Unavailable)?
                };
            }
            let init = sym!(Init, b"cuInit\0");
            check(init(0), "cuInit")?;
            Ok(Self {
                ctx_create: sym!(CtxCreate, b"cuCtxCreate_v2\0"),
                ctx_destroy: sym!(CtxDestroy, b"cuCtxDestroy_v2\0"),
                ctx_push: sym!(CtxPush, b"cuCtxPushCurrent_v2\0"),
                ctx_pop: sym!(CtxPop, b"cuCtxPopCurrent_v2\0"),
                mem_alloc: sym!(MemAlloc, b"cuMemAlloc_v2\0"),
                mem_free: sym!(MemFree, b"cuMemFree_v2\0"),
                mem_alloc_host: sym!(MemAllocHost, b"cuMemAllocHost_v2\0"),
                mem_free_host: sym!(MemFreeHost, b"cuMemFreeHost\0"),
                h_to_d: sym!(MemcpyHtoD, b"cuMemcpyHtoD_v2\0"),
                d_to_h: sym!(MemcpyDtoH, b"cuMemcpyDtoH_v2\0"),
                _library: library,
            })
        }
    }
}

struct Inner {
    api: Api,
    context: CuContext,
}

// CUDA contexts can be pushed onto any host thread. Each operation pushes and
// restores the prior context, rather than leaking thread-local CUDA state.
unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

struct Current<'a>(&'a Inner);
impl Drop for Current<'_> {
    fn drop(&mut self) {
        let mut popped = std::ptr::null_mut();
        // SAFETY: A successful push is paired with exactly one pop.
        let status = unsafe { (self.0.api.ctx_pop)(&mut popped) };
        debug_assert_eq!(status, 0, "cuCtxPopCurrent_v2 failed");
        debug_assert_eq!(popped, self.0.context);
    }
}
impl Inner {
    fn current(&self) -> Result<Current<'_>, Error> {
        // SAFETY: The owned CUDA context remains live through this guard.
        check(unsafe { (self.api.ctx_push)(self.context) }, "cuCtxPushCurrent_v2")?;
        Ok(Current(self))
    }
}
impl Drop for Inner {
    fn drop(&mut self) {
        // SAFETY: All buffers hold an Arc to Inner, so destruction is last.
        let status = unsafe { (self.api.ctx_destroy)(self.context) };
        debug_assert_eq!(status, 0, "cuCtxDestroy_v2 failed");
    }
}

/// An owned CUDA context. Buffers keep it alive independently of this handle.
#[derive(Clone)]
pub struct ComputeContext(Arc<Inner>);

impl Gateway {
    /// Create an execution context on the probed device.
    pub fn create_context(&self) -> Result<ComputeContext, Error> {
        ComputeContext::open(self._device)
    }
}
impl ComputeContext {
    fn open(device: c_int) -> Result<Self, Error> {
        let api = Api::load()?;
        let mut context = std::ptr::null_mut();
        // SAFETY: Initialized driver and a device ordinal returned by cuDeviceGet.
        check(unsafe { (api.ctx_create)(&mut context, 0, device) }, "cuCtxCreate_v2")?;
        if context.is_null() {
            return Err(Error::Context("cuCtxCreate_v2 returned null".into()));
        }
        // cuCtxCreate makes the context current on this thread. Restore the
        // caller's previous current context by removing our new one.
        let mut popped = std::ptr::null_mut();
        // SAFETY: cuCtxCreate succeeded and made this context current.
        let result = unsafe { (api.ctx_pop)(&mut popped) };
        if result != 0 || popped != context {
            // SAFETY: Context creation succeeded; clean up on pop failure.
            unsafe { (api.ctx_destroy)(context) };
            return Err(Error::Context("failed to detach new CUDA context".into()));
        }
        Ok(Self(Arc::new(Inner { api, context })))
    }

    /// Allocate a device-resident buffer; length is measured in elements.
    pub fn alloc<T: bytemuck::Pod>(&self, len: usize) -> Result<DeviceBuffer<T>, Error> {
        let bytes = byte_count::<T>(len)?;
        let mut ptr = 0u64;
        if bytes != 0 {
            let _current = self.0.current()?;
            // SAFETY: Valid current context; driver initializes ptr on success.
            check(unsafe { (self.0.api.mem_alloc)(&mut ptr, bytes) }, "cuMemAlloc_v2")?;
        }
        Ok(DeviceBuffer { owner: self.0.clone(), ptr, len, _type: PhantomData })
    }

    /// Allocate page-locked, CPU-addressable staging memory.
    pub fn pinned<T: bytemuck::Pod>(&self, len: usize) -> Result<PinnedBuffer<T>, Error> {
        let bytes = byte_count::<T>(len)?;
        let mut ptr = std::ptr::null_mut();
        if bytes != 0 {
            let _current = self.0.current()?;
            // SAFETY: Driver initializes ptr to an aligned page-locked allocation.
            check(unsafe { (self.0.api.mem_alloc_host)(&mut ptr, bytes) }, "cuMemAllocHost_v2")?;
        }
        let ptr = NonNull::new(ptr.cast::<T>()).unwrap_or_else(NonNull::dangling);
        // CUDA memory is uninitialized: initialize every element before
        // exposing it through a safe Rust slice.
        if bytes != 0 {
            // SAFETY: Page-locked allocation covers exactly bytes writable bytes.
            unsafe { std::ptr::write_bytes(ptr.as_ptr(), 0, len) };
        }
        Ok(PinnedBuffer { owner: self.0.clone(), ptr, len })
    }
}

fn byte_count<T>(len: usize) -> Result<usize, Error> {
    if size_of::<T>() == 0 {
        return Err(Error::SizeOverflow("zero-sized element"));
    }
    len.checked_mul(size_of::<T>()).ok_or(Error::SizeOverflow("buffer"))
}
fn checked_range(len: usize, offset: usize, count: usize) -> Result<(), Error> {
    if offset > len || count > len - offset {
        return Err(Error::SizeOverflow("buffer range"));
    }
    Ok(())
}

/// Explicitly resident device memory. Data is not accessible as a host slice.
pub struct DeviceBuffer<T: bytemuck::Pod> {
    owner: Arc<Inner>,
    ptr: u64,
    len: usize,
    _type: PhantomData<T>,
}
impl<T: bytemuck::Pod> DeviceBuffer<T> {
    pub fn from_slice(context: &ComputeContext, data: &[T]) -> Result<Self, Error> {
        let mut buffer = context.alloc(data.len())?;
        buffer.upload(data)?;
        Ok(buffer)
    }
    pub fn len(&self) -> usize { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }
    pub fn len_bytes(&self) -> usize { self.len * size_of::<T>() }
    pub fn device_ptr(&self) -> u64 { self.ptr }
    pub fn upload(&mut self, data: &[T]) -> Result<(), Error> {
        if data.len() != self.len { return Err(Error::SizeOverflow("full upload length")); }
        self.upload_sub(0, data)
    }
    pub fn upload_sub(&mut self, offset: usize, data: &[T]) -> Result<(), Error> {
        checked_range(self.len, offset, data.len())?;
        if data.is_empty() { return Ok(()); }
        let _current = self.owner.current()?;
        let address = self.ptr + (offset * size_of::<T>()) as u64;
        // SAFETY: Checked range and POD host slice remain valid for synchronous copy.
        check(unsafe { (self.owner.api.h_to_d)(address, data.as_ptr().cast(), data.len() * size_of::<T>()) }, "cuMemcpyHtoD_v2")
    }
    pub fn readback(&self, data: &mut [T]) -> Result<(), Error> {
        if data.len() != self.len { return Err(Error::SizeOverflow("full readback length")); }
        self.readback_sub(0, data)
    }
    pub fn readback_sub(&self, offset: usize, data: &mut [T]) -> Result<(), Error> {
        checked_range(self.len, offset, data.len())?;
        if data.is_empty() { return Ok(()); }
        let _current = self.owner.current()?;
        let address = self.ptr + (offset * size_of::<T>()) as u64;
        // SAFETY: Checked range and mutable POD slice is valid for synchronous copy.
        check(unsafe { (self.owner.api.d_to_h)(data.as_mut_ptr().cast(), address, data.len() * size_of::<T>()) }, "cuMemcpyDtoH_v2")
    }
}
impl<T: bytemuck::Pod> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        if self.ptr == 0 { return; }
        if let Ok(_current) = self.owner.current() {
            // SAFETY: Allocation belongs to the still-live context and is freed once.
            let result = unsafe { (self.owner.api.mem_free)(self.ptr) };
            debug_assert_eq!(result, 0, "cuMemFree_v2 failed");
        }
    }
}

/// Page-locked staging memory. All elements are zero-initialized.
pub struct PinnedBuffer<T: bytemuck::Pod> {
    owner: Arc<Inner>,
    ptr: NonNull<T>,
    len: usize,
}
impl<T: bytemuck::Pod> Deref for PinnedBuffer<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: Allocation is live, initialized, and precisely len elements.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}
impl<T: bytemuck::Pod> DerefMut for PinnedBuffer<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: Exclusive &mut self and initialized allocation.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}
impl<T: bytemuck::Pod> Drop for PinnedBuffer<T> {
    fn drop(&mut self) {
        if self.len == 0 { return; }
        if let Ok(_current) = self.owner.current() {
            // SAFETY: Allocation is owned, live, and freed exactly once.
            let result = unsafe { (self.owner.api.mem_free_host)(self.ptr.as_ptr().cast()) };
            debug_assert_eq!(result, 0, "cuMemFreeHost failed");
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn range_guards_reject_overflow_without_touching_cuda() {
        assert!(checked_range(8, 4, 4).is_ok());
        assert!(checked_range(8, 8, 0).is_ok());
        assert!(checked_range(8, 9, 0).is_err());
        assert!(checked_range(8, usize::MAX, 2).is_err());
        assert!(checked_range(8, 7, 2).is_err());
        assert!(byte_count::<u64>(usize::MAX).is_err());
    }
    #[test]
    fn resident_buffer_and_delta_upload_roundtrip_if_available() {
        let Ok(gateway) = Gateway::open() else { return };
        let context = gateway.create_context().expect("CUDA context");
        let mut buffer = DeviceBuffer::from_slice(&context, &[1u32, 2, 3, 4]).unwrap();
        buffer.upload_sub(1, &[10, 20]).unwrap();
        let mut result = [0; 4];
        buffer.readback(&mut result).unwrap();
        assert_eq!(result, [1, 10, 20, 4]);
        assert!(buffer.upload_sub(4, &[1]).is_err());
        assert!(buffer.readback_sub(usize::MAX, &mut result[..1]).is_err());
        let mut pinned = context.pinned::<u32>(4).unwrap();
        assert_eq!(&*pinned, &[0, 0, 0, 0]);
        buffer.readback(&mut pinned).unwrap();
        assert_eq!(&*pinned, &result);
    }
}
