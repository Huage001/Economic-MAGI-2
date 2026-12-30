//! Standalone 100% PyTorch-free / Python-free Rust MXFP4+H32 MoE benchmark for Ascend 950DT.

use std::ffi::c_void;
use std::time::Instant;
use magi2_rust_mxfp4::acl::*;
use magi2_rust_mxfp4::engine::{Mxfp4RustEngine, D_IN, NUM_EXPERTS};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let ckpt = args.get(1).cloned().or_else(|| std::env::var("MAGI2_MXFP4_DIR").ok())
        .expect("usage: magi2-mxfp4-bench WEIGHTS [device_id [local_heads [load_threads]]]");
    let dev_id: i32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
    let local_heads: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(4);
    let threads: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(16);

    println!("[magi2-mxfp4-bench] PURE RUST (zero PyTorch/Python) ckpt={} dev={} local_heads={} threads={}", ckpt, dev_id, local_heads, threads);
    let mut eng = Mxfp4RustEngine::new(&ckpt, dev_id, 0, local_heads, 0, 40960, threads, true)
        .expect("Failed to create Mxfp4RustEngine");
    println!("[magi2-mxfp4-bench] Loaded {}/{} resident heads in {:.2}s", eng.resident_heads(), eng.slots.len(), eng.load_ms / 1000.0);

    let mut stream: *mut c_void = std::ptr::null_mut();
    assert_eq!(unsafe { aclrtCreateStream(&mut stream) }, 0);

    let max_tok = 115660usize;
    let k_top = 8usize;
    let x_dev = dev_malloc(local_heads * max_tok * D_IN * 2).unwrap();
    let out_dev = dev_malloc(local_heads * max_tok * D_IN * 2).unwrap();
    let pr_dev = dev_malloc(local_heads * max_tok * k_top * 4).unwrap();
    let id_dev = dev_malloc(local_heads * max_tok * k_top * 8).unwrap();

    // Deterministic non-zero inputs on host -> upload once
    let mut x_host = vec![0x3C00u16; local_heads * max_tok * D_IN];
    for (i, v) in x_host.iter_mut().enumerate() {
        *v = if (i & 1) == 0 { 0x3E40 } else { 0xBE40 }; // +-0.1875 bf16
    }
    let pr_host = vec![0.645f32; local_heads * max_tok * k_top];
    let mut id_host = vec![0i64; local_heads * max_tok * k_top];
    for (i, v) in id_host.iter_mut().enumerate() {
        *v = ((i * 131 + 7) % NUM_EXPERTS) as i64;
    }
    unsafe {
        assert_eq!(aclrtMemcpy(x_dev, x_host.len() * 2, x_host.as_ptr() as *const c_void, x_host.len() * 2, ACL_MEMCPY_HOST_TO_DEVICE), 0);
        assert_eq!(aclrtMemcpy(pr_dev, pr_host.len() * 4, pr_host.as_ptr() as *const c_void, pr_host.len() * 4, ACL_MEMCPY_HOST_TO_DEVICE), 0);
        assert_eq!(aclrtMemcpy(id_dev, id_host.len() * 8, id_host.as_ptr() as *const c_void, id_host.len() * 8, ACL_MEMCPY_HOST_TO_DEVICE), 0);
    }

    for &(tag, n_tok) in &[("256p (14796)", 14796usize), ("512p (57808)", 57808usize), ("720p (115660)", 115660usize)] {
        // Warmup 2 layers
        for l in 2..4 {
            eng.exec_layer(l, stream, x_dev, pr_dev, id_dev, out_dev, n_tok, k_top, 1, 1).unwrap();
        }
        unsafe { aclrtSynchronizeStream(stream); }

        let heads = 36 * local_heads;
        let t0 = Instant::now();
        for l in 2..38 {
            eng.exec_layer(l, stream, x_dev, pr_dev, id_dev, out_dev, n_tok, k_top, 1, 1).unwrap();
        }
        unsafe { aclrtSynchronizeStream(stream); }
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!("[magi2-mxfp4-bench] {}: 36 layers ({heads} heads) = {:.1} ms ({:.2} ms/layer, {:.2} ms/head)",
                 tag, dt_ms, dt_ms / 36.0, dt_ms / heads as f64);
    }

    // Verify park & restore for SR handoff.
    let t_pk = Instant::now();
    let free_after = eng.park_heads(40.0).unwrap();
    let pk_s = t_pk.elapsed().as_secs_f64();
    println!("[magi2-mxfp4-bench] park_heads(40 GiB): resident={}/{} free={:.2} GiB in {:.2}s",
             eng.resident_heads(), eng.slots.len(), free_after, pk_s);
    let t_rs = Instant::now();
    let restored = eng.restore_heads(10.0).unwrap();
    let rs_s = t_rs.elapsed().as_secs_f64();
    println!("[magi2-mxfp4-bench] restore_heads(10 GiB): restored={} resident={}/{} in {:.2}s",
             restored, eng.resident_heads(), eng.slots.len(), rs_s);

    unsafe {
        aclrtFree(x_dev);
        aclrtFree(out_dev);
        aclrtFree(pr_dev);
        aclrtFree(id_dev);
        aclrtDestroyStream(stream);
    }
}
