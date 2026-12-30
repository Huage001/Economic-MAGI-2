//! C-ABI exports for calling the RedRoman W4A16 Rust NUMA 3-Stream Engine directly from MAGI-2 Python.

use std::ffi::{c_char, c_void, CStr};
use std::ptr;

use crate::rr_engine::RedRomanW4A16Engine;

#[no_mangle]
pub extern "C" fn magi2_rr_engine_create_sharded(
    ckpt_dir: *const c_char,
    dev_id: i32,
    head_start: usize,
    local_heads: usize,
    max_heads: usize,
    hbm_budget_mib: usize,
    max_chunk_m: usize,
    load_threads: usize,
) -> *mut RedRomanW4A16Engine {
    if ckpt_dir.is_null() {
        return ptr::null_mut();
    }
    let dir = match unsafe { CStr::from_ptr(ckpt_dir) }.to_str() {
        Ok(s) => s,
        Err(_) => return ptr::null_mut(),
    };
    match RedRomanW4A16Engine::new(dir, dev_id, head_start, local_heads, max_heads, hbm_budget_mib, max_chunk_m, false, load_threads) {
        Ok(eng) => Box::into_raw(Box::new(eng)),
        Err(e) => {
            eprintln!("[magi2-rust-rr] create_sharded failed: {}", e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn magi2_rr_engine_begin_step(eng: *mut RedRomanW4A16Engine) -> i32 {
    if eng.is_null() { return -1; }
    match unsafe { &mut *eng }.begin_step() {
        Ok(()) => 0,
        Err(msg) => { eprintln!("[magi2-rust-rr] begin_step failed: {}", msg); -1 }
    }
}

#[no_mangle]
pub extern "C" fn magi2_rr_engine_acquire_head(
    eng: *mut RedRomanW4A16Engine,
    head_idx: usize,
    compute_stream: *mut c_void,
) -> i32 {
    if eng.is_null() { return -1; }
    match unsafe { &mut *eng }.acquire_head(head_idx, compute_stream) {
        Ok(()) => 0,
        Err(msg) => { eprintln!("[magi2-rust-rr] acquire_head({}) failed: {}", head_idx, msg); -1 }
    }
}

#[no_mangle]
pub extern "C" fn magi2_rr_engine_exec_chunk_f16(
    eng: *mut RedRomanW4A16Engine,
    head_idx: usize,
    compute_stream: *mut c_void,
    x_f16: *mut c_void,
    group_list_i64: *mut c_void,
    out_f16: *mut c_void,
    m: usize,
    group_list_type: i64,
) -> i32 {
    if eng.is_null() { return -1; }
    match unsafe { &mut *eng }.exec_head_chunk_f16(head_idx, compute_stream, x_f16, group_list_i64, out_f16, m, group_list_type) {
        Ok(()) => 0,
        Err(msg) => { eprintln!("[magi2-rust-rr] exec_chunk_f16({}) failed: {}", head_idx, msg); -1 }
    }
}

#[no_mangle]
pub extern "C" fn magi2_rr_engine_release_head(
    eng: *mut RedRomanW4A16Engine,
    head_idx: usize,
    compute_stream: *mut c_void,
) -> i32 {
    if eng.is_null() { return -1; }
    match unsafe { &mut *eng }.release_head(head_idx, compute_stream) {
        Ok(()) => 0,
        Err(msg) => { eprintln!("[magi2-rust-rr] release_head({}) failed: {}", head_idx, msg); -1 }
    }
}

#[no_mangle]
pub extern "C" fn magi2_rr_engine_hbm_heads(eng: *const RedRomanW4A16Engine) -> usize {
    if eng.is_null() { return 0; }
    unsafe { (&*eng).weights.hbm_count }
}

#[no_mangle]
pub extern "C" fn magi2_rr_engine_host_heads(eng: *const RedRomanW4A16Engine) -> usize {
    if eng.is_null() { return 0; }
    unsafe { (&*eng).weights.host_count }
}

#[no_mangle]
pub extern "C" fn magi2_rr_engine_numa_node(eng: *const RedRomanW4A16Engine) -> i32 {
    if eng.is_null() { return -1; }
    unsafe { (&*eng).numa_info.numa_node }
}

#[no_mangle]
pub extern "C" fn magi2_rr_engine_destroy(eng: *mut RedRomanW4A16Engine) {
    if !eng.is_null() {
        unsafe { drop(Box::from_raw(eng)); }
    }
}
