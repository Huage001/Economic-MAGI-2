//! C-ABI exports for calling the Rust NUMA 3-Stream Engine directly from MAGI-2 Python (ctypes / zero GIL!).

use std::ffi::{c_char, c_void, CStr};
use std::ptr;

use crate::engine::Magi2MoEEngine;

#[no_mangle]
pub extern "C" fn magi2_rust_engine_create_sharded(
    ckpt_dir: *const c_char,
    dev_id: i32,
    head_start: usize,
    local_heads: usize,
    max_heads: usize,
    hbm_budget_mib: usize,
    unpack_mode: u32,
    max_chunk_m: usize,
    load_threads: usize,
) -> *mut Magi2MoEEngine {
    if ckpt_dir.is_null() {
        return ptr::null_mut();
    }
    let dir = match unsafe { CStr::from_ptr(ckpt_dir) }.to_str() {
        Ok(s) => s,
        Err(_) => return ptr::null_mut(),
    };
    match Magi2MoEEngine::new(dir, dev_id, head_start, local_heads, max_heads, hbm_budget_mib, unpack_mode, max_chunk_m, false, load_threads) {
        Ok(eng) => Box::into_raw(Box::new(eng)),
        Err(e) => {
            eprintln!("[magi2-rust] create_sharded failed: {}", e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn magi2_rust_engine_create(
    ckpt_dir: *const c_char,
    dev_id: i32,
    max_heads: usize,
    hbm_budget_mib: usize,
    unpack_mode: u32,
    max_chunk_m: usize,
    load_threads: usize,
) -> *mut Magi2MoEEngine {
    magi2_rust_engine_create_sharded(ckpt_dir, dev_id, 0, 16, max_heads, hbm_budget_mib, unpack_mode, max_chunk_m, load_threads)
}

#[no_mangle]
pub extern "C" fn magi2_rust_engine_begin_step(eng: *mut Magi2MoEEngine) -> i32 {
    if eng.is_null() { return -1; }
    match unsafe { &mut *eng }.begin_step() {
        Ok(()) => 0,
        Err(msg) => { eprintln!("[magi2-rust] begin_step failed: {}", msg); -1 }
    }
}

#[no_mangle]
pub extern "C" fn magi2_rust_engine_acquire_head(
    eng: *mut Magi2MoEEngine,
    head_idx: usize,
    compute_stream: *mut c_void,
) -> i32 {
    if eng.is_null() { return -1; }
    match unsafe { &mut *eng }.acquire_head(head_idx, compute_stream) {
        Ok(()) => 0,
        Err(msg) => { eprintln!("[magi2-rust] acquire_head({}) failed: {}", head_idx, msg); -1 }
    }
}

#[no_mangle]
pub extern "C" fn magi2_rust_engine_exec_chunk_q(
    eng: *mut Magi2MoEEngine,
    head_idx: usize,
    compute_stream: *mut c_void,
    x_q_i8: *mut c_void,
    x_s_f32: *mut c_void,
    group_ends_i64: *mut c_void,
    out_bf16: *mut c_void,
    m: usize,
    group_list_type: i64,
) -> i32 {
    if eng.is_null() { return -1; }
    match unsafe { &mut *eng }.exec_head_chunk_q(head_idx, compute_stream, x_q_i8, x_s_f32, group_ends_i64, out_bf16, m, group_list_type) {
        Ok(()) => 0,
        Err(msg) => { eprintln!("[magi2-rust] exec_chunk_q({}) failed: {}", head_idx, msg); -1 }
    }
}

#[no_mangle]
pub extern "C" fn magi2_rust_engine_exec_chunk_bf16(
    eng: *mut Magi2MoEEngine,
    head_idx: usize,
    compute_stream: *mut c_void,
    x_bf16: *mut c_void,
    group_ends_i64: *mut c_void,
    out_bf16: *mut c_void,
    m: usize,
    group_list_type: i64,
) -> i32 {
    if eng.is_null() { return -1; }
    match unsafe { &mut *eng }.exec_head_chunk_bf16(head_idx, compute_stream, x_bf16, group_ends_i64, out_bf16, m, group_list_type) {
        Ok(()) => 0,
        Err(msg) => { eprintln!("[magi2-rust] exec_chunk_bf16({}) failed: {}", head_idx, msg); -1 }
    }
}

#[no_mangle]
pub extern "C" fn magi2_rust_engine_release_head(
    eng: *mut Magi2MoEEngine,
    head_idx: usize,
    compute_stream: *mut c_void,
) -> i32 {
    if eng.is_null() { return -1; }
    match unsafe { &mut *eng }.release_head(head_idx, compute_stream) {
        Ok(()) => 0,
        Err(msg) => { eprintln!("[magi2-rust] release_head({}) failed: {}", head_idx, msg); -1 }
    }
}

#[no_mangle]
pub extern "C" fn magi2_rust_engine_hbm_heads(eng: *const Magi2MoEEngine) -> usize {
    if eng.is_null() { return 0; }
    unsafe { (&*eng).weights.hbm_count }
}

#[no_mangle]
pub extern "C" fn magi2_rust_engine_host_heads(eng: *const Magi2MoEEngine) -> usize {
    if eng.is_null() { return 0; }
    unsafe { (&*eng).weights.host_count }
}

#[no_mangle]
pub extern "C" fn magi2_rust_engine_numa_node(eng: *const Magi2MoEEngine) -> i32 {
    if eng.is_null() { return -1; }
    unsafe { (&*eng).numa_info.numa_node }
}

#[no_mangle]
pub extern "C" fn magi2_rust_engine_destroy(eng: *mut Magi2MoEEngine) {
    if !eng.is_null() {
        unsafe { drop(Box::from_raw(eng)); }
    }
}
