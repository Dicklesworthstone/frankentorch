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


type ModuleLoad = unsafe extern "C" fn(*mut *mut c_void, *const c_void, u32, *mut c_int, *mut *mut c_void) -> c_int;
type ModuleUnload = unsafe extern "C" fn(*mut c_void) -> c_int;
type ModuleFunction = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const std::ffi::c_char) -> c_int;
type LaunchKernel = unsafe extern "C" fn(*mut c_void, u32, u32, u32, u32, u32, u32, u32, *mut c_void, *mut *mut c_void, *mut *mut c_void) -> c_int;
type CtxSync = unsafe extern "C" fn() -> c_int;
type FuncAttribute = unsafe extern "C" fn(*mut c_int, c_int, *mut c_void) -> c_int;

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
    module_load: ModuleLoad,
    module_unload: ModuleUnload,
    module_function: ModuleFunction,
    launch_kernel: LaunchKernel,
    ctx_sync: CtxSync,
    func_attribute: FuncAttribute,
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
                module_load: sym!(ModuleLoad, b"cuModuleLoadDataEx\0"),
                module_unload: sym!(ModuleUnload, b"cuModuleUnload\0"),
                module_function: sym!(ModuleFunction, b"cuModuleGetFunction\0"),
                launch_kernel: sym!(LaunchKernel, b"cuLaunchKernel\0"),
                ctx_sync: sym!(CtxSync, b"cuCtxSynchronize\0"),
                func_attribute: sym!(FuncAttribute, b"cuFuncGetAttribute\0"),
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
        if bytes != 0 && ptr == 0 {
            return Err(Error::Context("cuMemAlloc_v2 returned null pointer".into()));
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
        if bytes != 0 && ptr.is_null() {
            return Err(Error::Context("cuMemAllocHost_v2 returned null pointer".into()));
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

/// PTX JIT policy. PTX instruction-level arithmetic semantics remain the
/// responsibility of the author; optimization level alone cannot guarantee IEEE behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MathMode { #[default] Safe, Fast }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid {
    pub blocks: (u32, u32, u32),
    pub threads: (u32, u32, u32),
}
impl Grid {
    pub fn new(blocks: (u32, u32, u32), threads: (u32, u32, u32)) -> Result<Self, Error> {
        if [blocks.0, blocks.1, blocks.2, threads.0, threads.1, threads.2].contains(&0) {
            return Err(Error::Launch("grid dimensions must be nonzero".into()));
        }
        Ok(Self { blocks, threads })
    }
}
#[derive(Debug, Clone, Copy)]
pub enum KernelArg {
    DevicePtr(u64), U32(u32), I32(i32), U64(u64), F32(f32), F64(f64),
}
impl KernelArg {
    fn bits(self) -> u64 {
        match self {
            Self::DevicePtr(v) | Self::U64(v) => v,
            Self::U32(v) => v.into(),
            Self::I32(v) => u64::from(v as u32),
            Self::F32(v) => u64::from(v.to_bits()),
            Self::F64(v) => v.to_bits(),
        }
    }
}
struct ModuleInner {
    owner: Arc<Inner>,
    raw: *mut c_void,
}
impl Drop for ModuleInner {
    fn drop(&mut self) {
        if let Ok(_guard) = self.owner.current() {
            // SAFETY: The module is live and remains owned by this context.
            let result = unsafe { (self.owner.api.module_unload)(self.raw) };
            debug_assert_eq!(result, 0, "cuModuleUnload failed");
        }
    }
}
pub struct Module(Arc<ModuleInner>);
pub struct Function {
    module: Arc<ModuleInner>,
    raw: *mut c_void,
}
impl Function {
    pub fn max_threads_per_block(&self) -> Result<u32, Error> {
        let _guard = self.module.owner.current()?;
        let mut threads = 0;
        // SAFETY: Function is retained by module Arc and the output is valid.
        check(unsafe { (self.module.owner.api.func_attribute)(&mut threads, 0, self.raw) }, "cuFuncGetAttribute")?;
        u32::try_from(threads).map_err(|_| Error::Kernel("negative thread capacity".into()))
    }
}
impl Module {
    pub fn function(&self, name: &str) -> Result<Function, Error> {
        let name = std::ffi::CString::new(name)
            .map_err(|_| Error::Kernel("entry point name contains NUL".into()))?;
        let _guard = self.0.owner.current()?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: Live module and valid NUL-terminated function name.
        check(unsafe { (self.0.owner.api.module_function)(&mut raw, self.0.raw, name.as_ptr()) }, "cuModuleGetFunction")?;
        if raw.is_null() { return Err(Error::Kernel("null kernel entry point".into())); }
        Ok(Function { module: self.0.clone(), raw })
    }
}
impl ComputeContext {
    /// JIT compile PTX. The driver error-log buffer is returned on compilation failure.
    pub fn load_ptx(&self, source: &str, mode: MathMode) -> Result<Module, Error> {
        let source = std::ffi::CString::new(source)
            .map_err(|_| Error::Kernel("PTX source contains NUL".into()))?;
        let _guard = self.0.current()?;
        let mut log = vec![0u8; 8192];
        let mut length = u32::try_from(log.len()).map_err(|_| Error::SizeOverflow("JIT log"))?;
        let mut optimization = match mode { MathMode::Safe => 0u32, MathMode::Fast => 4 };
        // CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        // CU_JIT_OPTIMIZATION_LEVEL.
        let mut options = [5i32, 6, 7];
        let mut values = [
            log.as_mut_ptr().cast::<c_void>(),
            (&mut length as *mut u32).cast::<c_void>(),
            (&mut optimization as *mut u32).cast::<c_void>(),
        ];
        let mut raw = std::ptr::null_mut();
        // SAFETY: The C string and all JIT option allocations remain valid.
        let status = unsafe {
            (self.0.api.module_load)(&mut raw, source.as_ptr().cast(), 3, options.as_mut_ptr(), values.as_mut_ptr())
        };
        if status != 0 {
            let end = log.iter().position(|v| *v == 0).unwrap_or(log.len());
            return Err(Error::Kernel(format!("cuModuleLoadDataEx error {status}: {}", String::from_utf8_lossy(&log[..end]))));
        }
        if raw.is_null() { return Err(Error::Kernel("null compiled module".into())); }
        Ok(Module(Arc::new(ModuleInner { owner: self.0.clone(), raw })))
    }

    /// Launch a kernel and wait for its completion before returning.
    ///
    /// # Safety
    /// The caller must ensure PTX argument types, device pointers, memory
    /// bounds and concurrent device accesses are valid for this context.
    pub unsafe fn launch(&self, function: &Function, grid: Grid, args: &[KernelArg]) -> Result<(), Error> {
        if !Arc::ptr_eq(&self.0, &function.module.owner) {
            return Err(Error::Context("kernel belongs to another context".into()));
        }
        Grid::new(grid.blocks, grid.threads)?;
        let count = u64::from(grid.threads.0) * u64::from(grid.threads.1) * u64::from(grid.threads.2);
        if count > u64::from(function.max_threads_per_block()?) {
            return Err(Error::Launch("block exceeds kernel thread capacity".into()));
        }
        let _guard = self.0.current()?;
        let mut values: Vec<u64> = args.iter().copied().map(KernelArg::bits).collect();
        let mut pointers: Vec<*mut c_void> = values.iter_mut()
            .map(|v| (v as *mut u64).cast::<c_void>()).collect();
        // SAFETY: Kernel validity is a caller obligation, and argument
        // storage stays live until synchronization finishes.
        check(unsafe {
            (self.0.api.launch_kernel)(function.raw, grid.blocks.0, grid.blocks.1, grid.blocks.2,
                grid.threads.0, grid.threads.1, grid.threads.2, 0,
                std::ptr::null_mut(), pointers.as_mut_ptr(), std::ptr::null_mut())
        }, "cuLaunchKernel")?;
        // SAFETY: Context is current, and all device work must complete.
        check(unsafe { (self.0.api.ctx_sync)() }, "cuCtxSynchronize")
    }
}
#[cfg(test)]
mod ptx_tests {
    use super::*;
    const PTX: &str = r#"
.version 6.0
.target sm_50
.address_size 64
.visible .entry increment(.param .u64 ptr, .param .u32 count) {
    .reg .pred %p;
    .reg .b32 %r<5>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [ptr];
    ld.param.u32 %r1, [count];
    mov.u32 %r2, %tid.x;
    setp.ge.u32 %p, %r2, %r1;
    @%p bra done;
    mul.wide.u32 %rd2, %r2, 4;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.u32 %r3, [%rd3];
    add.u32 %r4, %r3, 1;
    st.global.u32 [%rd3], %r4;
done:
    ret;
}
"#;
    #[test]
    fn jit_launch_and_readback_if_cuda_present() {
        let Ok(gateway) = Gateway::open() else { return };
        let context = gateway.create_context().unwrap();
        let module = context.load_ptx(PTX, MathMode::Safe).unwrap();
        let function = module.function("increment").unwrap();
        assert!(function.max_threads_per_block().unwrap() >= 4);
        let buffer = DeviceBuffer::from_slice(&context, &[1u32, 2, 3, 4]).unwrap();
        let grid = Grid::new((1, 1, 1), (4, 1, 1)).unwrap();
        // SAFETY: Exactly four live u32 elements, each written by one thread.
        unsafe { context.launch(&function, grid, &[KernelArg::DevicePtr(buffer.device_ptr()), KernelArg::U32(4)]).unwrap(); }
        let mut result = [0u32; 4];
        buffer.readback(&mut result).unwrap();
        assert_eq!(result, [2, 3, 4, 5]);
    }
    #[test]
    fn rejects_invalid_grid_and_argument_encoding() {
        assert!(Grid::new((0, 1, 1), (1, 1, 1)).is_err());
        assert_eq!(KernelArg::F32(1.0).bits(), u64::from(1.0f32.to_bits()));
    }
}
