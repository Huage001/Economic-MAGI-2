//! Direct C FFI to CANN libascendcl.so and pure-C++ Ascend C / aclnn bridge libmagi2_ascendc_c.so.

use std::ffi::c_void;
use std::ptr;

pub type AclError = i32;
pub type AclStreamRaw = *mut c_void;
pub type AclEventRaw = *mut c_void;

pub const ACL_MEM_MALLOC_HUGE_FIRST: i32 = 0;
pub const ACL_MEMCPY_HOST_TO_DEVICE: i32 = 1;
pub const ACL_MEMCPY_DEVICE_TO_HOST: i32 = 2;
pub const ACL_MEMCPY_DEVICE_TO_DEVICE: i32 = 3;

extern "C" {
    pub fn aclInit(config_path: *const i8) -> AclError;
    pub fn aclFinalize() -> AclError;
    pub fn aclrtSetDevice(device_id: i32) -> AclError;
    pub fn aclrtResetDevice(device_id: i32) -> AclError;
    pub fn aclrtGetMemInfo(attr: i32, free: *mut usize, total: *mut usize) -> AclError;

    pub fn aclrtMalloc(dev_ptr: *mut *mut c_void, size: usize, policy: i32) -> AclError;
    pub fn aclrtFree(dev_ptr: *mut c_void) -> AclError;
    pub fn aclrtMallocHost(host_ptr: *mut *mut c_void, size: usize) -> AclError;
    pub fn aclrtFreeHost(host_ptr: *mut c_void) -> AclError;

    pub fn aclrtMemcpy(
        dst: *mut c_void,
        dest_max: usize,
        src: *const c_void,
        count: usize,
        kind: i32,
    ) -> AclError;
    pub fn aclrtMemcpyAsync(
        dst: *mut c_void,
        dest_max: usize,
        src: *const c_void,
        count: usize,
        kind: i32,
        stream: AclStreamRaw,
    ) -> AclError;
    pub fn aclrtMemset(
        dev_ptr: *mut c_void,
        max_count: usize,
        value: i32,
        count: usize,
    ) -> AclError;

    pub fn aclrtCreateStream(stream: *mut AclStreamRaw) -> AclError;
    pub fn aclrtDestroyStream(stream: AclStreamRaw) -> AclError;
    pub fn aclrtSynchronizeStream(stream: AclStreamRaw) -> AclError;
    pub fn aclrtSynchronizeDevice() -> AclError;

    pub fn aclrtCreateEvent(event: *mut AclEventRaw) -> AclError;
    pub fn aclrtDestroyEvent(event: AclEventRaw) -> AclError;
    pub fn aclrtRecordEvent(event: AclEventRaw, stream: AclStreamRaw) -> AclError;
    pub fn aclrtStreamWaitEvent(stream: AclStreamRaw, event: AclEventRaw) -> AclError;
    pub fn aclrtSynchronizeEvent(event: AclEventRaw) -> AclError;

    // Pure-C++ Ascend C + aclnn C-ABI bridge (libmagi2_ascendc_c.so)
    pub fn magi2_c_get_aiv_cores() -> i32;
    pub fn magi2_c_unpack_nz(
        stream: *mut c_void,
        grid: u32,
        q: *mut c_void,
        s_rel: *mut c_void,
        codebook: *mut c_void,
        fp8_lut: *mut c_void,
        out: *mut c_void,
        e: u32,
        n: u32,
        k: u32,
        mode: u32,
    ) -> i32;
    pub fn magi2_c_fused_swiglu_convrot_quant(
        stream: *mut c_void,
        grid: u32,
        x: *mut c_void,
        q_out: *mut c_void,
        s_out: *mut c_void,
        m: u32,
        d: u32,
        mode: u32,
    ) -> i32;
    pub fn magi2_c_aclnn_dynamic_quant(
        stream: *mut c_void,
        workspace: *mut c_void,
        workspace_cap: u64,
        req_workspace: *mut u64,
        x_bf16: *mut c_void,
        q_int8: *mut c_void,
        s_f32: *mut c_void,
        m: i64,
        k: i64,
    ) -> i32;
    pub fn magi2_c_aclnn_gmm_weight_nz(
        stream: *mut c_void,
        workspace: *mut c_void,
        workspace_cap: u64,
        req_workspace: *mut u64,
        x_int8: *mut c_void,
        w_nz_int8: *mut c_void,
        w_scale_f32: *mut c_void,
        x_scale_f32: *mut c_void,
        group_ends_i64: *mut c_void,
        out_bf16: *mut c_void,
        m: i64,
        e: i64,
        k: i64,
        n: i64,
        group_list_type: i64,
    ) -> i32;
}

#[inline]
pub fn check_acl(rc: AclError, ctx: &str) -> Result<(), String> {
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("ACL error {} in {}", rc, ctx))
    }
}

pub struct AclStream {
    pub raw: AclStreamRaw,
}
unsafe impl Send for AclStream {}
unsafe impl Sync for AclStream {}

impl AclStream {
    pub fn new() -> Result<Self, String> {
        let mut s = ptr::null_mut();
        check_acl(unsafe { aclrtCreateStream(&mut s) }, "aclrtCreateStream")?;
        Ok(Self { raw: s })
    }
    #[inline]
    pub fn sync(&self) -> Result<(), String> {
        check_acl(unsafe { aclrtSynchronizeStream(self.raw) }, "aclrtSynchronizeStream")
    }
    #[inline]
    pub fn wait_event(&self, ev: &AclEvent) -> Result<(), String> {
        check_acl(unsafe { aclrtStreamWaitEvent(self.raw, ev.raw) }, "aclrtStreamWaitEvent")
    }
    #[inline]
    pub fn record_event(&self, ev: &AclEvent) -> Result<(), String> {
        check_acl(unsafe { aclrtRecordEvent(ev.raw, self.raw) }, "aclrtRecordEvent")
    }
}
impl Drop for AclStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { aclrtDestroyStream(self.raw); }
        }
    }
}

pub struct AclEvent {
    pub raw: AclEventRaw,
}
unsafe impl Send for AclEvent {}
unsafe impl Sync for AclEvent {}

impl AclEvent {
    pub fn new() -> Result<Self, String> {
        let mut e = ptr::null_mut();
        check_acl(unsafe { aclrtCreateEvent(&mut e) }, "aclrtCreateEvent")?;
        Ok(Self { raw: e })
    }
    #[inline]
    pub fn sync(&self) -> Result<(), String> {
        check_acl(unsafe { aclrtSynchronizeEvent(self.raw) }, "aclrtSynchronizeEvent")
    }
}
impl Drop for AclEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { aclrtDestroyEvent(self.raw); }
        }
    }
}

pub struct HbmBuf {
    pub ptr: *mut u8,
    pub size: usize,
}
unsafe impl Send for HbmBuf {}
unsafe impl Sync for HbmBuf {}

impl HbmBuf {
    pub fn alloc(size: usize) -> Result<Self, String> {
        let mut p = ptr::null_mut();
        check_acl(unsafe { aclrtMalloc(&mut p, size, ACL_MEM_MALLOC_HUGE_FIRST) }, "aclrtMalloc")?;
        Ok(Self { ptr: p as *mut u8, size })
    }
    pub fn zero(&self) -> Result<(), String> {
        check_acl(unsafe { aclrtMemset(self.ptr as *mut c_void, self.size, 0, self.size) }, "aclrtMemset")
    }
}
impl Drop for HbmBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { aclrtFree(self.ptr as *mut c_void); }
        }
    }
}

pub struct PinnedHostBuf {
    pub ptr: *mut u8,
    pub size: usize,
}
unsafe impl Send for PinnedHostBuf {}
unsafe impl Sync for PinnedHostBuf {}

impl PinnedHostBuf {
    pub fn alloc_on_numa(size: usize, numa_node: i32) -> Result<Self, String> {
        crate::numa::set_thread_mempolicy_bind(numa_node);
        let mut p = ptr::null_mut();
        let rc = unsafe { aclrtMallocHost(&mut p, size) };
        crate::numa::reset_thread_mempolicy();
        if rc != 0 {
            return Err(format!("ACL error {} in aclrtMallocHost(size={} MiB, numa_node={})", rc, size / (1024*1024), numa_node));
        }
        Ok(Self { ptr: p as *mut u8, size })
    }
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.size) }
    }
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.size) }
    }
}
impl Drop for PinnedHostBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { aclrtFreeHost(self.ptr as *mut c_void); }
        }
    }
}

pub fn query_hbm_info() -> Result<(usize, usize), String> {
    let mut free = 0usize;
    let mut total = 0usize;
    // ACL_HBM_MEM = 1
    check_acl(unsafe { aclrtGetMemInfo(1, &mut free, &mut total) }, "aclrtGetMemInfo")?;
    Ok((free, total))
}
