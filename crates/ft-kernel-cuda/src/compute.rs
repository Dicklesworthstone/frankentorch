//! Context-owned CUDA allocations, non-default streams/events, dynamic
//! PTX/CUBIN module loading with [`MathMode`] controls, and explicit
//! bounds-checked synchronous and asynchronous transfers.
//!
//! The CUDA Driver API is loaded dynamically at runtime via `libloading`;
//! no NVIDIA driver or CUDA toolkit is required to compile or run CPU-side
//! validation tests.
use crate::{Error, Gateway};
use std::ffi::{c_char, c_int, c_void};
use std::marker::PhantomData;
use std::mem::size_of;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::Arc;

type CuContext = *mut c_void;
type CuStream = *mut c_void;
type CuEvent = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;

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
type MemcpyHtoDAsync = unsafe extern "C" fn(u64, *const c_void, usize, CuStream) -> c_int;
type MemcpyDtoHAsync = unsafe extern "C" fn(*mut c_void, u64, usize, CuStream) -> c_int;

type StreamCreate = unsafe extern "C" fn(*mut CuStream, u32) -> c_int;
type StreamDestroy = unsafe extern "C" fn(CuStream) -> c_int;
type StreamSynchronize = unsafe extern "C" fn(CuStream) -> c_int;
type StreamQuery = unsafe extern "C" fn(CuStream) -> c_int;
type StreamWaitEvent = unsafe extern "C" fn(CuStream, CuEvent, u32) -> c_int;

type EventCreate = unsafe extern "C" fn(*mut CuEvent, u32) -> c_int;
type EventDestroy = unsafe extern "C" fn(CuEvent) -> c_int;
type EventRecord = unsafe extern "C" fn(CuEvent, CuStream) -> c_int;
type EventSynchronize = unsafe extern "C" fn(CuEvent) -> c_int;
type EventQuery = unsafe extern "C" fn(CuEvent) -> c_int;

type ModuleLoad =
    unsafe extern "C" fn(*mut CuModule, *const c_void, u32, *mut c_int, *mut *mut c_void) -> c_int;
type ModuleUnload = unsafe extern "C" fn(CuModule) -> c_int;
type ModuleFunction = unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> c_int;
type LaunchKernel = unsafe extern "C" fn(
    CuFunction,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    CuStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> c_int;
type CtxSync = unsafe extern "C" fn() -> c_int;
type FuncAttribute = unsafe extern "C" fn(*mut c_int, c_int, CuFunction) -> c_int;

/// CUDA Driver API constants.
const CUDA_SUCCESS: c_int = 0;
const CUDA_ERROR_NOT_READY: c_int = 600;
const CU_STREAM_NON_BLOCKING: u32 = 0x01;
const CU_EVENT_DISABLE_TIMING: u32 = 0x02;

const CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 0;
const CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: c_int = 1;
const CU_FUNC_ATTRIBUTE_NUM_REGS: c_int = 4;

const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;
const CU_JIT_OPTIMIZATION_LEVEL: c_int = 7;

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
    h_to_d_async: MemcpyHtoDAsync,
    d_to_h_async: MemcpyDtoHAsync,
    stream_create: StreamCreate,
    stream_destroy: StreamDestroy,
    stream_sync: StreamSynchronize,
    stream_query: StreamQuery,
    stream_wait_event: StreamWaitEvent,
    event_create: EventCreate,
    event_destroy: EventDestroy,
    event_record: EventRecord,
    event_sync: EventSynchronize,
    event_query: EventQuery,
    module_load: ModuleLoad,
    module_unload: ModuleUnload,
    module_function: ModuleFunction,
    launch_kernel: LaunchKernel,
    ctx_sync: CtxSync,
    func_attribute: FuncAttribute,
}

fn check(code: c_int, operation: &'static str) -> Result<(), Error> {
    if code == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(Error::Driver(format!(
            "{operation} failed with CUDA error {code}"
        )))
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
        let library = NAMES
            .iter()
            .find_map(|name| {
                // SAFETY: The library remains alive in Api for every copied function pointer.
                unsafe { libloading::Library::new(name).ok() }
            })
            .ok_or(Error::Unavailable)?;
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
                h_to_d_async: sym!(MemcpyHtoDAsync, b"cuMemcpyHtoDAsync_v2\0"),
                d_to_h_async: sym!(MemcpyDtoHAsync, b"cuMemcpyDtoHAsync_v2\0"),
                stream_create: sym!(StreamCreate, b"cuStreamCreate\0"),
                stream_destroy: sym!(StreamDestroy, b"cuStreamDestroy_v2\0"),
                stream_sync: sym!(StreamSynchronize, b"cuStreamSynchronize\0"),
                stream_query: sym!(StreamQuery, b"cuStreamQuery\0"),
                stream_wait_event: sym!(StreamWaitEvent, b"cuStreamWaitEvent\0"),
                event_create: sym!(EventCreate, b"cuEventCreate\0"),
                event_destroy: sym!(EventDestroy, b"cuEventDestroy_v2\0"),
                event_record: sym!(EventRecord, b"cuEventRecord\0"),
                event_sync: sym!(EventSynchronize, b"cuEventSynchronize\0"),
                event_query: sym!(EventQuery, b"cuEventQuery\0"),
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
        debug_assert_eq!(status, CUDA_SUCCESS, "cuCtxPopCurrent_v2 failed");
        debug_assert_eq!(popped, self.0.context);
    }
}
impl Inner {
    fn current(&self) -> Result<Current<'_>, Error> {
        // SAFETY: The owned CUDA context remains live through this guard.
        check(
            unsafe { (self.api.ctx_push)(self.context) },
            "cuCtxPushCurrent_v2",
        )?;
        Ok(Current(self))
    }
}
impl Drop for Inner {
    fn drop(&mut self) {
        // SAFETY: All buffers, streams, events, and modules hold an Arc to
        // Inner, so context destruction runs strictly last.
        let status = unsafe { (self.api.ctx_destroy)(self.context) };
        debug_assert_eq!(status, CUDA_SUCCESS, "cuCtxDestroy_v2 failed");
    }
}

/// An owned CUDA context. Allocations, streams, events, and modules keep it
/// alive independently of this handle.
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
        check(
            unsafe { (api.ctx_create)(&mut context, 0, device) },
            "cuCtxCreate_v2",
        )?;
        if context.is_null() {
            return Err(Error::Context("cuCtxCreate_v2 returned null".into()));
        }
        // cuCtxCreate makes the context current on this thread. Restore the
        // caller's previous current context by removing our new one.
        let mut popped = std::ptr::null_mut();
        // SAFETY: cuCtxCreate succeeded and made this context current.
        let result = unsafe { (api.ctx_pop)(&mut popped) };
        if result != CUDA_SUCCESS || popped != context {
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
            check(
                unsafe { (self.0.api.mem_alloc)(&mut ptr, bytes) },
                "cuMemAlloc_v2",
            )?;
        }
        if bytes != 0 && ptr == 0 {
            return Err(Error::Context("cuMemAlloc_v2 returned null pointer".into()));
        }
        Ok(DeviceBuffer {
            owner: self.0.clone(),
            ptr,
            len,
            _type: PhantomData,
        })
    }

    /// Allocate page-locked, CPU-addressable staging memory (zero-initialized).
    pub fn pinned<T: bytemuck::Pod>(&self, len: usize) -> Result<PinnedBuffer<T>, Error> {
        let bytes = byte_count::<T>(len)?;
        let mut ptr = std::ptr::null_mut();
        if bytes != 0 {
            let _current = self.0.current()?;
            // SAFETY: Driver initializes ptr to an aligned page-locked allocation.
            check(
                unsafe { (self.0.api.mem_alloc_host)(&mut ptr, bytes) },
                "cuMemAllocHost_v2",
            )?;
        }
        if bytes != 0 && ptr.is_null() {
            return Err(Error::Context(
                "cuMemAllocHost_v2 returned null pointer".into(),
            ));
        }
        let ptr = NonNull::new(ptr.cast::<T>()).unwrap_or_else(NonNull::dangling);
        // CUDA memory is uninitialized: initialize every element before
        // exposing it through a safe Rust slice.
        if bytes != 0 {
            // SAFETY: Page-locked allocation covers exactly `bytes` writable bytes.
            unsafe { std::ptr::write_bytes(ptr.as_ptr(), 0, len) };
        }
        Ok(PinnedBuffer {
            owner: self.0.clone(),
            ptr,
            len,
        })
    }

    /// Create a non-default (`CU_STREAM_NON_BLOCKING`) CUDA execution stream.
    pub fn create_stream(&self) -> Result<Stream, Error> {
        Stream::new(self)
    }

    /// Create a timing-disabled (`CU_EVENT_DISABLE_TIMING`) inter-stream event.
    pub fn create_event(&self) -> Result<Event, Error> {
        Event::new(self)
    }
}

fn byte_count<T>(len: usize) -> Result<usize, Error> {
    if size_of::<T>() == 0 {
        return Err(Error::SizeOverflow("zero-sized element"));
    }
    len.checked_mul(size_of::<T>())
        .ok_or(Error::SizeOverflow("buffer"))
}

fn checked_range(capacity: usize, offset: usize, count: usize) -> Result<(), Error> {
    let end = offset.checked_add(count).ok_or(Error::OutOfBounds {
        offset,
        len: count,
        capacity,
    })?;
    if end > capacity {
        return Err(Error::OutOfBounds {
            offset,
            len: count,
            capacity,
        });
    }
    Ok(())
}

/// Non-default (`CU_STREAM_NON_BLOCKING`) CUDA execution stream with RAII
/// destruction.
pub struct Stream {
    owner: Arc<Inner>,
    raw: CuStream,
}

// SAFETY: CUDA stream handles may be synchronized, queried, or submitted to
// from any host thread once the owning context is pushed current.
unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}

impl Stream {
    /// Create a non-blocking CUDA stream owned by `context`.
    pub fn new(context: &ComputeContext) -> Result<Self, Error> {
        let _current = context.0.current()?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: Context is current and output pointer is valid.
        check(
            unsafe { (context.0.api.stream_create)(&mut raw, CU_STREAM_NON_BLOCKING) },
            "cuStreamCreate",
        )?;
        if raw.is_null() {
            return Err(Error::Context("cuStreamCreate returned null".into()));
        }
        Ok(Self {
            owner: context.0.clone(),
            raw,
        })
    }

    /// Block the calling host thread until all queued work on this stream finishes.
    pub fn synchronize(&self) -> Result<(), Error> {
        let _current = self.owner.current()?;
        // SAFETY: Live stream owned by this current context.
        check(
            unsafe { (self.owner.api.stream_sync)(self.raw) },
            "cuStreamSynchronize",
        )
    }

    /// Non-blocking check whether all operations queued on this stream have completed.
    pub fn is_complete(&self) -> Result<bool, Error> {
        let _current = self.owner.current()?;
        // SAFETY: Live stream owned by this current context.
        match unsafe { (self.owner.api.stream_query)(self.raw) } {
            CUDA_SUCCESS => Ok(true),
            CUDA_ERROR_NOT_READY => Ok(false),
            code => check(code, "cuStreamQuery").map(|()| true),
        }
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if self.raw.is_null() {
            return;
        }
        if let Ok(_current) = self.owner.current() {
            // SAFETY: Stream belongs to this live context and is destroyed once.
            let result = unsafe { (self.owner.api.stream_destroy)(self.raw) };
            debug_assert_eq!(result, CUDA_SUCCESS, "cuStreamDestroy_v2 failed");
        }
    }
}

/// Lightweight (`CU_EVENT_DISABLE_TIMING`) CUDA event for zero-CPU-stall
/// inter-stream synchronization.
pub struct Event {
    owner: Arc<Inner>,
    raw: CuEvent,
}

// SAFETY: CUDA events are safe to record/wait/query across host threads under
// their owning context.
unsafe impl Send for Event {}
unsafe impl Sync for Event {}

impl Event {
    /// Create a timing-disabled CUDA event owned by `context`.
    pub fn new(context: &ComputeContext) -> Result<Self, Error> {
        let _current = context.0.current()?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: Context is current and output pointer is valid.
        check(
            unsafe { (context.0.api.event_create)(&mut raw, CU_EVENT_DISABLE_TIMING) },
            "cuEventCreate",
        )?;
        if raw.is_null() {
            return Err(Error::Context("cuEventCreate returned null".into()));
        }
        Ok(Self {
            owner: context.0.clone(),
            raw,
        })
    }

    /// Record this event on `stream` after all previously queued operations on `stream`.
    pub fn record(&self, stream: &Stream) -> Result<(), Error> {
        if !Arc::ptr_eq(&self.owner, &stream.owner) {
            return Err(Error::Context(
                "event and stream belong to different CUDA contexts".into(),
            ));
        }
        let _current = self.owner.current()?;
        // SAFETY: Event and stream belong to the same live current context.
        check(
            unsafe { (self.owner.api.event_record)(self.raw, stream.raw) },
            "cuEventRecord",
        )
    }

    /// Make all future work submitted to `stream` wait until this event completes,
    /// without blocking the host CPU thread.
    pub fn wait(&self, stream: &Stream) -> Result<(), Error> {
        if !Arc::ptr_eq(&self.owner, &stream.owner) {
            return Err(Error::Context(
                "event and stream belong to different CUDA contexts".into(),
            ));
        }
        let _current = self.owner.current()?;
        // SAFETY: Event and stream belong to the same live current context.
        check(
            unsafe { (self.owner.api.stream_wait_event)(stream.raw, self.raw, 0) },
            "cuStreamWaitEvent",
        )
    }

    /// Block the calling host thread until the recorded event completes.
    pub fn synchronize(&self) -> Result<(), Error> {
        let _current = self.owner.current()?;
        // SAFETY: Live event owned by this current context.
        check(
            unsafe { (self.owner.api.event_sync)(self.raw) },
            "cuEventSynchronize",
        )
    }

    /// Non-blocking completion check for the recorded event.
    pub fn is_complete(&self) -> Result<bool, Error> {
        let _current = self.owner.current()?;
        // SAFETY: Live event owned by this current context.
        match unsafe { (self.owner.api.event_query)(self.raw) } {
            CUDA_SUCCESS => Ok(true),
            CUDA_ERROR_NOT_READY => Ok(false),
            code => check(code, "cuEventQuery").map(|()| true),
        }
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if self.raw.is_null() {
            return;
        }
        if let Ok(_current) = self.owner.current() {
            // SAFETY: Event belongs to this live context and is destroyed once.
            let result = unsafe { (self.owner.api.event_destroy)(self.raw) };
            debug_assert_eq!(result, CUDA_SUCCESS, "cuEventDestroy_v2 failed");
        }
    }
}

/// Explicitly resident device memory. Data is not accessible as a host slice;
/// updates cross PCIe explicitly via full or delta (`*_sub`) transfers.
pub struct DeviceBuffer<T: bytemuck::Pod> {
    owner: Arc<Inner>,
    ptr: u64,
    len: usize,
    _type: PhantomData<T>,
}

// SAFETY: Device allocations are context-owned integer addresses (`CUdeviceptr`)
// synchronized via explicit stream/context operations.
unsafe impl<T: bytemuck::Pod + Send> Send for DeviceBuffer<T> {}
unsafe impl<T: bytemuck::Pod + Sync> Sync for DeviceBuffer<T> {}

impl<T: bytemuck::Pod> DeviceBuffer<T> {
    /// Allocate a device-resident buffer of `len` elements.
    pub fn new(context: &ComputeContext, len: usize) -> Result<Self, Error> {
        context.alloc(len)
    }

    /// Allocate a device-resident buffer initialized from `data`.
    pub fn from_slice(context: &ComputeContext, data: &[T]) -> Result<Self, Error> {
        let mut buffer = context.alloc(data.len())?;
        buffer.upload(data)?;
        Ok(buffer)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[must_use]
    pub fn len_bytes(&self) -> usize {
        self.len * size_of::<T>()
    }

    #[must_use]
    pub fn device_ptr(&self) -> u64 {
        self.ptr
    }

    /// Synchronously upload a full host slice (length must match `self.len()`).
    pub fn upload(&mut self, data: &[T]) -> Result<(), Error> {
        if data.len() != self.len {
            return Err(Error::OutOfBounds {
                offset: 0,
                len: data.len(),
                capacity: self.len,
            });
        }
        self.upload_sub(0, data)
    }

    /// Synchronously upload a delta sub-slice at element `offset`.
    pub fn upload_sub(&mut self, offset: usize, data: &[T]) -> Result<(), Error> {
        checked_range(self.len, offset, data.len())?;
        if data.is_empty() {
            return Ok(());
        }
        let _current = self.owner.current()?;
        let address = self.ptr + (offset * size_of::<T>()) as u64;
        // SAFETY: Checked range and POD host slice remain valid for synchronous copy.
        check(
            unsafe {
                (self.owner.api.h_to_d)(address, data.as_ptr().cast(), std::mem::size_of_val(data))
            },
            "cuMemcpyHtoD_v2",
        )
    }

    /// Asynchronously upload a full host slice on `stream`.
    ///
    /// # Safety
    /// The caller must keep `data` alive and unmodified until `stream`
    /// synchronizes past this transfer (or pass a [`PinnedBuffer`] kept alive
    /// past completion).
    pub unsafe fn upload_async(&mut self, stream: &Stream, data: &[T]) -> Result<(), Error> {
        if data.len() != self.len {
            return Err(Error::OutOfBounds {
                offset: 0,
                len: data.len(),
                capacity: self.len,
            });
        }
        // SAFETY: Caller upholds lifetime of `data` until `stream` completes.
        unsafe { self.upload_sub_async(stream, 0, data) }
    }

    /// Asynchronously upload a delta sub-slice at element `offset` on `stream`.
    ///
    /// # Safety
    /// The caller must keep `data` alive and unmodified until `stream`
    /// synchronizes past this transfer.
    pub unsafe fn upload_sub_async(
        &mut self,
        stream: &Stream,
        offset: usize,
        data: &[T],
    ) -> Result<(), Error> {
        if !Arc::ptr_eq(&self.owner, &stream.owner) {
            return Err(Error::Context(
                "buffer and stream belong to different CUDA contexts".into(),
            ));
        }
        checked_range(self.len, offset, data.len())?;
        if data.is_empty() {
            return Ok(());
        }
        let _current = self.owner.current()?;
        let address = self.ptr + (offset * size_of::<T>()) as u64;
        // SAFETY: Range checked and caller guarantees host buffer stays live
        // until stream completion.
        check(
            unsafe {
                (self.owner.api.h_to_d_async)(
                    address,
                    data.as_ptr().cast(),
                    std::mem::size_of_val(data),
                    stream.raw,
                )
            },
            "cuMemcpyHtoDAsync_v2",
        )
    }

    /// Synchronously read back the full device buffer into `data`.
    pub fn readback(&self, data: &mut [T]) -> Result<(), Error> {
        if data.len() != self.len {
            return Err(Error::OutOfBounds {
                offset: 0,
                len: data.len(),
                capacity: self.len,
            });
        }
        self.readback_sub(0, data)
    }

    /// Synchronously read back a sub-slice starting at element `offset`.
    pub fn readback_sub(&self, offset: usize, data: &mut [T]) -> Result<(), Error> {
        checked_range(self.len, offset, data.len())?;
        if data.is_empty() {
            return Ok(());
        }
        let _current = self.owner.current()?;
        let address = self.ptr + (offset * size_of::<T>()) as u64;
        // SAFETY: Checked range and mutable POD slice is valid for synchronous copy.
        check(
            unsafe {
                (self.owner.api.d_to_h)(
                    data.as_mut_ptr().cast(),
                    address,
                    std::mem::size_of_val(data),
                )
            },
            "cuMemcpyDtoH_v2",
        )
    }

    /// Asynchronously read back the full device buffer into `data` on `stream`.
    ///
    /// # Safety
    /// The caller must keep `data` alive and unaccessed until `stream`
    /// synchronizes past this transfer.
    pub unsafe fn readback_async(&self, stream: &Stream, data: &mut [T]) -> Result<(), Error> {
        if data.len() != self.len {
            return Err(Error::OutOfBounds {
                offset: 0,
                len: data.len(),
                capacity: self.len,
            });
        }
        // SAFETY: Caller upholds lifetime of `data` until `stream` completes.
        unsafe { self.readback_sub_async(stream, 0, data) }
    }

    /// Asynchronously read back a sub-slice starting at element `offset` on `stream`.
    ///
    /// # Safety
    /// The caller must keep `data` alive and unaccessed until `stream`
    /// synchronizes past this transfer.
    pub unsafe fn readback_sub_async(
        &self,
        stream: &Stream,
        offset: usize,
        data: &mut [T],
    ) -> Result<(), Error> {
        if !Arc::ptr_eq(&self.owner, &stream.owner) {
            return Err(Error::Context(
                "buffer and stream belong to different CUDA contexts".into(),
            ));
        }
        checked_range(self.len, offset, data.len())?;
        if data.is_empty() {
            return Ok(());
        }
        let _current = self.owner.current()?;
        let address = self.ptr + (offset * size_of::<T>()) as u64;
        // SAFETY: Range checked and caller guarantees host buffer stays live
        // until stream completion.
        check(
            unsafe {
                (self.owner.api.d_to_h_async)(
                    data.as_mut_ptr().cast(),
                    address,
                    std::mem::size_of_val(data),
                    stream.raw,
                )
            },
            "cuMemcpyDtoHAsync_v2",
        )
    }
}

impl<T: bytemuck::Pod> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        if self.ptr == 0 {
            return;
        }
        if let Ok(_current) = self.owner.current() {
            // SAFETY: Allocation belongs to the still-live context and is freed once.
            let result = unsafe { (self.owner.api.mem_free)(self.ptr) };
            debug_assert_eq!(result, CUDA_SUCCESS, "cuMemFree_v2 failed");
        }
    }
}

/// Page-locked host staging memory. All elements are zero-initialized.
pub struct PinnedBuffer<T: bytemuck::Pod> {
    owner: Arc<Inner>,
    ptr: NonNull<T>,
    len: usize,
}

// SAFETY: Owned page-locked buffer with exclusive Rust aliasing discipline.
unsafe impl<T: bytemuck::Pod + Send> Send for PinnedBuffer<T> {}
unsafe impl<T: bytemuck::Pod + Sync> Sync for PinnedBuffer<T> {}

impl<T: bytemuck::Pod> PinnedBuffer<T> {
    /// Allocate a zero-initialized page-locked staging buffer of `len` elements.
    pub fn new(context: &ComputeContext, len: usize) -> Result<Self, Error> {
        context.pinned(len)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[must_use]
    pub fn len_bytes(&self) -> usize {
        self.len * size_of::<T>()
    }
}

impl<T: bytemuck::Pod> Deref for PinnedBuffer<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: Allocation is live, initialized, and precisely `len` elements.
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
        if self.len == 0 {
            return;
        }
        if let Ok(_current) = self.owner.current() {
            // SAFETY: Allocation is owned, live, and freed exactly once.
            let result = unsafe { (self.owner.api.mem_free_host)(self.ptr.as_ptr().cast()) };
            debug_assert_eq!(result, CUDA_SUCCESS, "cuMemFreeHost failed");
        }
    }
}

/// PTX JIT floating-point optimization policy (mirrors `ft-kernel-metal::compute::MathMode`).
///
/// PTX instruction-level arithmetic semantics remain the responsibility of the
/// PTX author; `Safe` disables aggressive JIT optimization (`CU_JIT_OPTIMIZATION_LEVEL = 0`)
/// while `Fast` enables full JIT optimization (`CU_JIT_OPTIMIZATION_LEVEL = 4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MathMode {
    /// IEEE-754 conservative JIT setting (`CU_JIT_OPTIMIZATION_LEVEL = 0`).
    #[default]
    Safe,
    /// Aggressive JIT optimization setting (`CU_JIT_OPTIMIZATION_LEVEL = 4`).
    Fast,
}

impl MathMode {
    /// Returns the CUDA Driver API `CU_JIT_OPTIMIZATION_LEVEL` integer for this mode.
    #[must_use]
    pub const fn jit_optimization_level(self) -> usize {
        match self {
            Self::Safe => 0,
            Self::Fast => 4,
        }
    }
}

/// 3D CUDA grid / thread-block launch dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid {
    pub blocks: (u32, u32, u32),
    pub threads: (u32, u32, u32),
}

impl Grid {
    pub fn new(blocks: (u32, u32, u32), threads: (u32, u32, u32)) -> Result<Self, Error> {
        if [
            blocks.0, blocks.1, blocks.2, threads.0, threads.1, threads.2,
        ]
        .contains(&0)
        {
            return Err(Error::Launch("grid dimensions must be nonzero".into()));
        }
        Ok(Self { blocks, threads })
    }
}

/// Typed kernel parameter value passed to `cuLaunchKernel`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KernelArg {
    DevicePtr(u64),
    U32(u32),
    I32(i32),
    U64(u64),
    F32(f32),
    F64(f64),
}

impl KernelArg {
    #[must_use]
    pub fn bits(self) -> u64 {
        match self {
            Self::DevicePtr(v) | Self::U64(v) => v,
            Self::U32(v) => u64::from(v),
            Self::I32(v) => u64::from(v as u32),
            Self::F32(v) => u64::from(v.to_bits()),
            Self::F64(v) => v.to_bits(),
        }
    }
}

/// Safe conversion from primitives and [`DeviceBuffer`] handles into [`KernelArg`].
pub trait AsKernelArg {
    fn as_kernel_arg(&self) -> KernelArg;
}

impl AsKernelArg for KernelArg {
    fn as_kernel_arg(&self) -> KernelArg {
        *self
    }
}

impl AsKernelArg for u32 {
    fn as_kernel_arg(&self) -> KernelArg {
        KernelArg::U32(*self)
    }
}

impl AsKernelArg for i32 {
    fn as_kernel_arg(&self) -> KernelArg {
        KernelArg::I32(*self)
    }
}

impl AsKernelArg for u64 {
    fn as_kernel_arg(&self) -> KernelArg {
        KernelArg::U64(*self)
    }
}

impl AsKernelArg for f32 {
    fn as_kernel_arg(&self) -> KernelArg {
        KernelArg::F32(*self)
    }
}

impl AsKernelArg for f64 {
    fn as_kernel_arg(&self) -> KernelArg {
        KernelArg::F64(*self)
    }
}

impl<T: bytemuck::Pod> AsKernelArg for DeviceBuffer<T> {
    fn as_kernel_arg(&self) -> KernelArg {
        KernelArg::DevicePtr(self.device_ptr())
    }
}

struct ModuleInner {
    owner: Arc<Inner>,
    raw: CuModule,
}

// SAFETY: CUDA module handles are context-owned and unloaded under their owning context.
unsafe impl Send for ModuleInner {}
unsafe impl Sync for ModuleInner {}

impl Drop for ModuleInner {
    fn drop(&mut self) {
        if let Ok(_guard) = self.owner.current() {
            // SAFETY: The module is live and remains owned by this context.
            let result = unsafe { (self.owner.api.module_unload)(self.raw) };
            debug_assert_eq!(result, CUDA_SUCCESS, "cuModuleUnload failed");
        }
    }
}

/// Loaded CUDA module (from PTX JIT or precompiled CUBIN).
pub struct Module(Arc<ModuleInner>);

/// Kernel entry point resolved from a [`Module`].
pub struct Function {
    module: Arc<ModuleInner>,
    raw: CuFunction,
    name: String,
}

// SAFETY: `CUfunction` is immutable after `cuModuleGetFunction` and keeps its
// owning `ModuleInner` alive via `Arc`.
unsafe impl Send for Function {}
unsafe impl Sync for Function {}

impl Function {
    /// Entry-point symbol name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    fn query_attr(&self, attr: c_int, label: &'static str) -> Result<u32, Error> {
        let _guard = self.module.owner.current()?;
        let mut value = 0;
        // SAFETY: Function is retained by module Arc and the output pointer is valid.
        check(
            unsafe { (self.module.owner.api.func_attribute)(&mut value, attr, self.raw) },
            "cuFuncGetAttribute",
        )?;
        u32::try_from(value).map_err(|_| Error::Kernel(format!("negative {label} attribute")))
    }

    /// Maximum threads per block supported by this kernel (`CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK`).
    pub fn max_threads_per_block(&self) -> Result<u32, Error> {
        self.query_attr(
            CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
            "max_threads_per_block",
        )
    }

    /// Number of registers allocated per thread (`CU_FUNC_ATTRIBUTE_NUM_REGS`).
    pub fn num_regs(&self) -> Result<u32, Error> {
        self.query_attr(CU_FUNC_ATTRIBUTE_NUM_REGS, "num_regs")
    }

    /// Statically allocated shared memory per block in bytes (`CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES`).
    pub fn shared_size_bytes(&self) -> Result<u32, Error> {
        self.query_attr(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, "shared_size_bytes")
    }
}

impl Module {
    /// Resolve a kernel entry point by symbol name.
    pub fn function(&self, name: &str) -> Result<Function, Error> {
        let c_name = std::ffi::CString::new(name)
            .map_err(|_| Error::Kernel("entry point name contains NUL".into()))?;
        let _guard = self.0.owner.current()?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: Live module and valid NUL-terminated function name.
        check(
            unsafe { (self.0.api_ref().module_function)(&mut raw, self.0.raw, c_name.as_ptr()) },
            "cuModuleGetFunction",
        )?;
        if raw.is_null() {
            return Err(Error::Kernel("null kernel entry point".into()));
        }
        Ok(Function {
            module: self.0.clone(),
            raw,
            name: name.to_owned(),
        })
    }
}

impl ModuleInner {
    fn api_ref(&self) -> &Api {
        &self.owner.api
    }
}

fn format_jit_log(log: &[u8], written_hint: usize) -> String {
    let bounded = written_hint.min(log.len());
    let slice = if bounded > 0 { &log[..bounded] } else { log };
    let end = slice.iter().position(|b| *b == 0).unwrap_or(slice.len());
    String::from_utf8_lossy(&slice[..end]).trim().to_owned()
}

impl ComputeContext {
    /// JIT-compile PTX source text using `cuModuleLoadDataEx` with the given
    /// [`MathMode`]. Captures and surfaces the driver JIT error log on failure.
    pub fn load_ptx(&self, source: &str, mode: MathMode) -> Result<Module, Error> {
        if source.trim().is_empty() {
            return Err(Error::Kernel("PTX source is empty".into()));
        }
        let c_source = std::ffi::CString::new(source)
            .map_err(|_| Error::Kernel("PTX source contains NUL".into()))?;
        let _guard = self.0.current()?;
        let mut log = vec![0u8; 8192];
        let mut options = [
            CU_JIT_ERROR_LOG_BUFFER,
            CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_OPTIMIZATION_LEVEL,
        ];
        // Per CUDA Driver API `cuModuleLoadDataEx`, scalar integer JIT options
        // (`CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES`, `CU_JIT_OPTIMIZATION_LEVEL`)
        // are passed as values cast directly to `*mut c_void`, NOT pointers to
        // stack integers.
        let mut values = [
            log.as_mut_ptr().cast::<c_void>(),
            log.len() as *mut c_void,
            mode.jit_optimization_level() as *mut c_void,
        ];
        let mut raw = std::ptr::null_mut();
        // SAFETY: The C string, log buffer, and option arrays stay valid for
        // the synchronous `cuModuleLoadDataEx` call.
        let status = unsafe {
            (self.0.api.module_load)(
                &mut raw,
                c_source.as_ptr().cast(),
                3,
                options.as_mut_ptr(),
                values.as_mut_ptr(),
            )
        };
        if status != CUDA_SUCCESS {
            let written = values[1] as usize;
            let detail = format_jit_log(&log, written);
            return Err(Error::Kernel(format!(
                "cuModuleLoadDataEx (PTX, {mode:?}) error {status}: {detail}"
            )));
        }
        if raw.is_null() {
            return Err(Error::Kernel("null compiled module".into()));
        }
        Ok(Module(Arc::new(ModuleInner {
            owner: self.0.clone(),
            raw,
        })))
    }

    /// Load a precompiled binary CUBIN image using `cuModuleLoadDataEx`.
    pub fn load_cubin(&self, cubin_bytes: &[u8]) -> Result<Module, Error> {
        if cubin_bytes.is_empty() {
            return Err(Error::Kernel("CUBIN payload is empty".into()));
        }
        let _guard = self.0.current()?;
        let mut log = vec![0u8; 8192];
        let mut options = [CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES];
        let mut values = [log.as_mut_ptr().cast::<c_void>(), log.len() as *mut c_void];
        let mut raw = std::ptr::null_mut();
        // SAFETY: `cubin_bytes` and error log buffer remain live for the call.
        let status = unsafe {
            (self.0.api.module_load)(
                &mut raw,
                cubin_bytes.as_ptr().cast(),
                2,
                options.as_mut_ptr(),
                values.as_mut_ptr(),
            )
        };
        if status != CUDA_SUCCESS {
            let written = values[1] as usize;
            let detail = format_jit_log(&log, written);
            return Err(Error::Kernel(format!(
                "cuModuleLoadDataEx (CUBIN) error {status}: {detail}"
            )));
        }
        if raw.is_null() {
            return Err(Error::Kernel("null CUBIN module".into()));
        }
        Ok(Module(Arc::new(ModuleInner {
            owner: self.0.clone(),
            raw,
        })))
    }

    unsafe fn launch_on_raw_stream(
        &self,
        raw_stream: CuStream,
        function: &Function,
        grid: Grid,
        args: &[KernelArg],
    ) -> Result<(), Error> {
        if !Arc::ptr_eq(&self.0, &function.module.owner) {
            return Err(Error::Context("kernel belongs to another context".into()));
        }
        Grid::new(grid.blocks, grid.threads)?;
        let count =
            u64::from(grid.threads.0) * u64::from(grid.threads.1) * u64::from(grid.threads.2);
        if count > u64::from(function.max_threads_per_block()?) {
            return Err(Error::Launch("block exceeds kernel thread capacity".into()));
        }
        let _guard = self.0.current()?;
        let mut values: Vec<u64> = args.iter().copied().map(KernelArg::bits).collect();
        let mut pointers: Vec<*mut c_void> = values
            .iter_mut()
            .map(|v| (v as *mut u64).cast::<c_void>())
            .collect();
        // SAFETY: Kernel validity is a caller obligation; `cuLaunchKernel`
        // copies the parameter values synchronously before returning.
        check(
            unsafe {
                (self.0.api.launch_kernel)(
                    function.raw,
                    grid.blocks.0,
                    grid.blocks.1,
                    grid.blocks.2,
                    grid.threads.0,
                    grid.threads.1,
                    grid.threads.2,
                    0,
                    raw_stream,
                    pointers.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            "cuLaunchKernel",
        )
    }

    /// Launch a kernel on the default stream and synchronize the context before returning.
    ///
    /// # Safety
    /// The caller must ensure PTX argument types, device pointers, memory
    /// bounds, and concurrent device accesses are valid for this context.
    pub unsafe fn launch(
        &self,
        function: &Function,
        grid: Grid,
        args: &[KernelArg],
    ) -> Result<(), Error> {
        // SAFETY: Caller guarantees kernel argument and memory validity.
        unsafe {
            self.launch_on_raw_stream(std::ptr::null_mut(), function, grid, args)?;
        }
        let _guard = self.0.current()?;
        // SAFETY: Context is current, and all device work must complete.
        check(unsafe { (self.0.api.ctx_sync)() }, "cuCtxSynchronize")
    }

    /// Launch a kernel asynchronously on a non-default [`Stream`] without
    /// stalling the host CPU thread.
    ///
    /// # Safety
    /// The caller must ensure PTX argument types, device pointers, and memory
    /// lifetimes remain valid until `stream` completes.
    pub unsafe fn launch_async(
        &self,
        stream: &Stream,
        function: &Function,
        grid: Grid,
        args: &[KernelArg],
    ) -> Result<(), Error> {
        if !Arc::ptr_eq(&self.0, &stream.owner) {
            return Err(Error::Context("stream belongs to another context".into()));
        }
        // SAFETY: Stream and function context ownership validated; caller
        // guarantees argument and device-memory validity through completion.
        unsafe { self.launch_on_raw_stream(stream.raw, function, grid, args) }
    }

    /// Ergonomic stream-aware dispatch accepting heterogeneous `&dyn AsKernelArg`
    /// arguments (primitives and [`DeviceBuffer`]s).
    ///
    /// # Safety
    /// Same safety contract as [`Self::launch_async`].
    pub unsafe fn dispatch_async(
        &self,
        stream: &Stream,
        function: &Function,
        grid: Grid,
        args: &[&dyn AsKernelArg],
    ) -> Result<(), Error> {
        let marshalled: Vec<KernelArg> = args.iter().map(|a| a.as_kernel_arg()).collect();
        // SAFETY: Marshalled args preserve exact caller contract.
        unsafe { self.launch_async(stream, function, grid, &marshalled) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_guards_reject_out_of_bounds_and_overflow_without_touching_cuda() {
        assert!(checked_range(8, 4, 4).is_ok());
        assert!(checked_range(8, 8, 0).is_ok());
        assert!(matches!(
            checked_range(8, 9, 0),
            Err(Error::OutOfBounds {
                offset: 9,
                len: 0,
                capacity: 8
            })
        ));
        assert!(matches!(
            checked_range(8, usize::MAX, 2),
            Err(Error::OutOfBounds {
                offset: usize::MAX,
                len: 2,
                capacity: 8
            })
        ));
        assert!(matches!(
            checked_range(8, 7, 2),
            Err(Error::OutOfBounds {
                offset: 7,
                len: 2,
                capacity: 8
            })
        ));
        assert!(matches!(
            byte_count::<u64>(usize::MAX),
            Err(Error::SizeOverflow("buffer"))
        ));
        assert!(matches!(
            byte_count::<()>(1),
            Err(Error::SizeOverflow("zero-sized element"))
        ));
    }

    #[test]
    fn math_mode_jit_levels_and_arg_marshalling_verified_offline() {
        assert_eq!(MathMode::default(), MathMode::Safe);
        assert_eq!(MathMode::Safe.jit_optimization_level(), 0);
        assert_eq!(MathMode::Fast.jit_optimization_level(), 4);

        assert_eq!(42u32.as_kernel_arg(), KernelArg::U32(42));
        assert_eq!((-7i32).as_kernel_arg(), KernelArg::I32(-7));
        assert_eq!(1.5f32.as_kernel_arg().bits(), u64::from(1.5f32.to_bits()));
        assert_eq!(2.25f64.as_kernel_arg().bits(), 2.25f64.to_bits());
        assert_eq!(format_jit_log(b"ptxas error line 4\0trailing", 64), "ptxas error line 4");
    }

    #[test]
    fn rejects_invalid_grid_and_argument_encoding() {
        assert!(Grid::new((0, 1, 1), (1, 1, 1)).is_err());
        assert!(Grid::new((1, 1, 1), (1, 0, 1)).is_err());
        assert!(Grid::new((1, 1, 1), (16, 16, 1)).is_ok());
        assert_eq!(KernelArg::F32(1.0).bits(), u64::from(1.0f32.to_bits()));
    }

    #[test]
    fn resident_buffer_and_delta_upload_roundtrip_if_available() {
        let Ok(gateway) = Gateway::open() else { return };
        let context = gateway.create_context().expect("CUDA context");
        let mut buffer = DeviceBuffer::from_slice(&context, &[1u32, 2, 3, 4]).unwrap();
        buffer.upload_sub(1, &[10, 20]).unwrap();
        let mut result = [0u32; 4];
        buffer.readback(&mut result).unwrap();
        assert_eq!(result, [1, 10, 20, 4]);
        assert!(matches!(
            buffer.upload_sub(4, &[1]),
            Err(Error::OutOfBounds { .. })
        ));
        assert!(matches!(
            buffer.readback_sub(usize::MAX, &mut result[..1]),
            Err(Error::OutOfBounds { .. })
        ));
        let mut pinned = PinnedBuffer::<u32>::new(&context, 4).unwrap();
        assert_eq!(&*pinned, &[0, 0, 0, 0]);
        buffer.readback(&mut pinned).unwrap();
        assert_eq!(&*pinned, &result);
    }

    const INCREMENT_PTX: &str = r#"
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
    fn jit_launch_streams_events_and_jit_error_if_cuda_present() {
        let Ok(gateway) = Gateway::open() else { return };
        let context = gateway.create_context().unwrap();

        // Invalid PTX must surface an actionable JIT error log.
        let bad_err = context.load_ptx(".version 6.0\n.target sm_50\ninvalid_op;", MathMode::Safe);
        assert!(bad_err.is_err());

        // Safe & Fast modes both compile and introspect.
        let module_safe = context.load_ptx(INCREMENT_PTX, MathMode::Safe).unwrap();
        let _module_fast = context.load_ptx(INCREMENT_PTX, MathMode::Fast).unwrap();
        let function = module_safe.function("increment").unwrap();
        assert_eq!(function.name(), "increment");
        assert!(function.max_threads_per_block().unwrap() >= 4);
        assert!(function.num_regs().unwrap() > 0);

        // Multi-stream chained execution via Event::record + Event::wait.
        let upload_stream = context.create_stream().unwrap();
        let compute_stream = context.create_stream().unwrap();
        let readback_stream = context.create_stream().unwrap();
        let upload_done = context.create_event().unwrap();
        let compute_done = context.create_event().unwrap();

        let mut staging_in = PinnedBuffer::<u32>::new(&context, 4).unwrap();
        staging_in.copy_from_slice(&[10, 20, 30, 40]);
        let mut staging_out = PinnedBuffer::<u32>::new(&context, 4).unwrap();
        let mut dev = DeviceBuffer::<u32>::new(&context, 4).unwrap();

        let grid = Grid::new((1, 1, 1), (4, 1, 1)).unwrap();
        // SAFETY: Pinned staging buffers stay alive until `readback_stream.synchronize()`.
        unsafe {
            dev.upload_async(&upload_stream, &staging_in).unwrap();
            upload_done.record(&upload_stream).unwrap();
            upload_done.wait(&compute_stream).unwrap();
            let count = 4u32;
            context
                .dispatch_async(&compute_stream, &function, grid, &[&dev, &count])
                .unwrap();
            compute_done.record(&compute_stream).unwrap();
            compute_done.wait(&readback_stream).unwrap();
            dev.readback_async(&readback_stream, &mut staging_out)
                .unwrap();
        }
        readback_stream.synchronize().unwrap();
        assert!(readback_stream.is_complete().unwrap());
        assert!(compute_done.is_complete().unwrap());
        assert_eq!(&*staging_out, &[11, 21, 31, 41]);
    }
}
