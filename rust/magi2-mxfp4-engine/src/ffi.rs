use std::ffi::{c_char, c_void, CStr};
use std::ptr;
use crate::engine::{Mxfp4RustEngine, HEAD_BLOCK_BYTES};

#[no_mangle]
pub extern "C" fn magi2_mxfp4_engine_create(
    ckpt_dir: *const c_char,
    dev_id: i32,
    head_start: usize,
    local_heads: usize,
    hbm_budget_mib: usize,
    max_chunk_tc: usize,
    load_threads: usize,
) -> *mut Mxfp4RustEngine {
    if ckpt_dir.is_null() { return ptr::null_mut(); }
    let dir = match unsafe { CStr::from_ptr(ckpt_dir) }.to_str() {
        Ok(s) => s,
        Err(_) => return ptr::null_mut(),
    };
    match Mxfp4RustEngine::new(dir, dev_id, head_start, local_heads, hbm_budget_mib, max_chunk_tc, load_threads, false) {
        Ok(eng) => Box::into_raw(Box::new(eng)),
        Err(e) => {
            eprintln!("[magi2-rust-mxfp4] create failed: {}", e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn magi2_mxfp4_exec_head(
    eng: *mut Mxfp4RustEngine,
    layer_idx: usize,
    local_head: usize,
    stream: *mut c_void,
    x_bf16: *mut c_void,
    probs_ptr: *mut c_void,
    ids_ptr: *mut c_void,
    out_bf16: *mut c_void,
    n_tok: usize,
    k_top: usize,
    probs_is_f32: i32,
    ids_is_i64: i32,
) -> i32 {
    if eng.is_null() { return -1; }
    match unsafe { &mut *eng }.exec_head(layer_idx, local_head, stream, x_bf16, probs_ptr, ids_ptr, out_bf16, n_tok, k_top, probs_is_f32, ids_is_i64) {
        Ok(()) => 0,
        Err(e) => { eprintln!("[magi2-rust-mxfp4] exec_head failed: {}", e); -1 }
    }
}

#[no_mangle]
pub extern "C" fn magi2_mxfp4_exec_layer(
    eng: *mut Mxfp4RustEngine,
    layer_idx: usize,
    stream: *mut c_void,
    x_heads_bf16: *mut c_void,
    probs_ptr: *mut c_void,
    ids_ptr: *mut c_void,
    out_heads_bf16: *mut c_void,
    n_tok: usize,
    k_top: usize,
    probs_is_f32: i32,
    ids_is_i64: i32,
) -> i32 {
    if eng.is_null() { return -1; }
    match unsafe { &mut *eng }.exec_layer(layer_idx, stream, x_heads_bf16, probs_ptr, ids_ptr, out_heads_bf16, n_tok, k_top, probs_is_f32, ids_is_i64) {
        Ok(()) => 0,
        Err(e) => { eprintln!("[magi2-rust-mxfp4] exec_layer failed: {}", e); -1 }
    }
}

#[no_mangle]
pub extern "C" fn magi2_mxfp4_park_heads(eng: *mut Mxfp4RustEngine, target_free_gib: f64, out_free_gib: *mut f64) -> i32 {
    if eng.is_null() { return -1; }
    match unsafe { &mut *eng }.park_heads(target_free_gib) {
        Ok(free) => {
            if !out_free_gib.is_null() { unsafe { *out_free_gib = free; } }
            0
        }
        Err(e) => { eprintln!("[magi2-rust-mxfp4] park_heads failed: {}", e); -1 }
    }
}

#[no_mangle]
pub extern "C" fn magi2_mxfp4_restore_heads(eng: *mut Mxfp4RustEngine, floor_gib: f64) -> i32 {
    if eng.is_null() { return -1; }
    match unsafe { &mut *eng }.restore_heads(floor_gib) {
        Ok(n) => n as i32,
        Err(e) => { eprintln!("[magi2-rust-mxfp4] restore_heads failed: {}", e); -1 }
    }
}

#[no_mangle]
pub extern "C" fn magi2_mxfp4_total_heads(eng: *const Mxfp4RustEngine) -> usize {
    if eng.is_null() { return 0; }
    unsafe { (&*eng).slots.len() }
}

#[no_mangle]
pub extern "C" fn magi2_mxfp4_resident_heads(eng: *const Mxfp4RustEngine) -> usize {
    if eng.is_null() { return 0; }
    unsafe { (&*eng).resident_heads() }
}

#[no_mangle]
pub extern "C" fn magi2_mxfp4_host_mirror_heads(eng: *const Mxfp4RustEngine) -> usize {
    if eng.is_null() { return 0; }
    unsafe { (&*eng).host_mirror_heads() }
}

#[no_mangle]
pub extern "C" fn magi2_mxfp4_head_bytes() -> usize { HEAD_BLOCK_BYTES }

#[no_mangle]
pub extern "C" fn magi2_mxfp4_load_ms(eng: *const Mxfp4RustEngine) -> f64 {
    if eng.is_null() { return 0.0; }
    unsafe { (&*eng).load_ms }
}

#[no_mangle]
pub extern "C" fn magi2_mxfp4_engine_destroy(eng: *mut Mxfp4RustEngine) {
    if !eng.is_null() {
        unsafe { drop(Box::from_raw(eng)); }
    }
}
