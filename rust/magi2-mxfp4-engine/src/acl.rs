use std::ffi::c_void;

pub const ACL_MEM_MALLOC_HUGE_FIRST: i32 = 0;
pub const ACL_MEMCPY_HOST_TO_DEVICE: i32 = 1;
pub const ACL_MEMCPY_DEVICE_TO_HOST: i32 = 2;
pub const ACL_MEMCPY_DEVICE_TO_DEVICE: i32 = 3;
pub const ACL_HBM_MEM: i32 = 1;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Mxfp4ScratchPtrs {
    pub ids_f32: *mut c_void,
    pub perm_i64: *mut c_void,
    pub tok_i64: *mut c_void,
    pub probs_f32: *mut c_void,
    pub probs_sorted: *mut c_void,
    pub ids_i64: *mut c_void,
    pub cnt_i64: *mut c_void,
    pub gl0_i64: *mut c_void,
    pub x_scaled: *mut c_void,
    pub qx_pre: *mut c_void,
    pub sx_pre: *mut c_void,
    pub qx1: *mut c_void,
    pub sx1: *mut c_void,
    pub y1: *mut c_void,
    pub hid: *mut c_void,
    pub qx2: *mut c_void,
    pub sx2: *mut c_void,
    pub out_f32: *mut c_void,
}

extern "C" {
    pub fn aclInit(config_path: *const u8) -> i32;
    pub fn aclrtSetDevice(dev_id: i32) -> i32;
    pub fn aclrtMalloc(dev_ptr: *mut *mut c_void, size: usize, policy: i32) -> i32;
    pub fn aclrtFree(dev_ptr: *mut c_void) -> i32;
    pub fn aclrtMallocHost(host_ptr: *mut *mut c_void, size: usize) -> i32;
    pub fn aclrtFreeHost(host_ptr: *mut c_void) -> i32;
    pub fn aclrtMemcpy(dst: *mut c_void, dest_max: usize, src: *const c_void, count: usize, kind: i32) -> i32;
    pub fn aclrtMemcpyAsync(dst: *mut c_void, dest_max: usize, src: *const c_void, count: usize, kind: i32, stream: *mut c_void) -> i32;
    pub fn aclrtCreateStream(stream: *mut *mut c_void) -> i32;
    pub fn aclrtDestroyStream(stream: *mut c_void) -> i32;
    pub fn aclrtSynchronizeStream(stream: *mut c_void) -> i32;
    pub fn aclrtSynchronizeDevice() -> i32;
    pub fn aclrtCreateEvent(event: *mut *mut c_void) -> i32;
    pub fn aclrtDestroyEvent(event: *mut c_void) -> i32;
    pub fn aclrtRecordEvent(event: *mut c_void, stream: *mut c_void) -> i32;
    pub fn aclrtStreamWaitEvent(stream: *mut c_void, event: *mut c_void) -> i32;
    pub fn aclrtGetMemInfo(attr: i32, free: *mut usize, total: *mut usize) -> i32;

    pub fn magi2_mx_c_ws_create() -> *mut c_void;
    pub fn magi2_mx_c_ws_destroy(ws: *mut c_void);
    pub fn magi2_mx_c_ws_release(ws: *mut c_void);
    pub fn magi2_mx_c_exec_chunk(
        stream: *mut c_void,
        ws: *mut c_void,
        sc: *const Mxfp4ScratchPtrs,
        x_bf16: *mut c_void,
        probs_ptr: *mut c_void,
        ids_ptr: *mut c_void,
        h32_bf16: *mut c_void,
        gu_qw: *mut c_void,
        gu_sw: *mut c_void,
        gu_inv: *mut c_void,
        dn_qw: *mut c_void,
        dn_sw: *mut c_void,
        out_bf16: *mut c_void,
        tc: i64,
        k_top: i64,
        num_experts: i64,
        probs_is_f32: i32,
        ids_is_i64: i32,
    ) -> i32;
}

pub fn dev_malloc(size: usize) -> Result<*mut c_void, String> {
    let mut ptr: *mut c_void = std::ptr::null_mut();
    let rc = unsafe { aclrtMalloc(&mut ptr, size, ACL_MEM_MALLOC_HUGE_FIRST) };
    if rc != 0 || ptr.is_null() {
        Err(format!("aclrtMalloc({}) failed rc={}", size, rc))
    } else {
        Ok(ptr)
    }
}

pub fn host_malloc_pinned(size: usize) -> Result<*mut c_void, String> {
    let mut ptr: *mut c_void = std::ptr::null_mut();
    let rc = unsafe { aclrtMallocHost(&mut ptr, size) };
    if rc != 0 || ptr.is_null() {
        Err(format!("aclrtMallocHost({}) failed rc={}", size, rc))
    } else {
        Ok(ptr)
    }
}

pub fn free_hbm_bytes() -> usize {
    let mut free: usize = 0;
    let mut total: usize = 0;
    let rc = unsafe { aclrtGetMemInfo(ACL_HBM_MEM, &mut free, &mut total) };
    if rc == 0 { free } else { 0 }
}
