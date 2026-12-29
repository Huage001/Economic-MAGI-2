//! Standalone ZERO-Python Rust Benchmark for MAGI-2 482B Single-Card Ascend 910B3 Engine!

use std::ffi::c_void;
use std::time::Instant;

use magi2_rust_engine::acl::*;
use magi2_rust_engine::arena::*;
use magi2_rust_engine::engine::Magi2MoEEngine;

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn main() -> Result<(), String> {
    let ckpt = std::env::var("MAGI2_W4A8_DIR")
        .or_else(|_| std::env::var("MAGI2_W4A8_CKPT"))
        .unwrap_or_else(|_| "ckpt/w4a8".to_string());
    let dev_id = env_usize("MAGI2_DEV_ID", 0) as i32;
    let max_heads = env_usize("MAGI2_MAX_HEADS", 576);
    let hbm_budget_mib = env_usize("MAGI2_HBM_BUDGET_MIB", 46000);
    let unpack_mode = env_usize("MAGI2_UNPACK_MODE", 2) as u32;
    let load_threads = env_usize("MAGI2_LOAD_THREADS", 16);
    let max_chunk_m = env_usize("MAGI2_MAX_CHUNK_M", 131072);

    println!("==========================================================================");
    println!(" MAGI-2 Pure-Rust Single-Card Ascend 910B3 Engine (ZERO Python / PyTorch)");
    println!("==========================================================================");

    let mut eng = Magi2MoEEngine::new(
        &ckpt,
        dev_id,
        0,
        16,
        max_heads,
        hbm_budget_mib,
        unpack_mode,
        max_chunk_m,
        true,
        load_threads,
    )?;

    // 1) Measure raw NUMA-local vs remote H2D PCIe bandwidth on a real 436.5 MiB Head Slab!
    {
        let h_local = PinnedHostBuf::alloc_on_numa(HEAD_SLAB_BYTES, eng.numa_info.numa_node)?;
        let remote_node = if eng.numa_info.numa_node == 0 { 6 } else { 0 };
        let h_remote = PinnedHostBuf::alloc_on_numa(HEAD_SLAB_BYTES, remote_node)?;
        let d_dst = HbmBuf::alloc(HEAD_SLAB_BYTES)?;
        for (label, buf) in [
            (format!("NUMA-LOCAL  (node {})", eng.numa_info.numa_node), &h_local),
            (format!("NUMA-REMOTE (node {})", remote_node), &h_remote),
        ] {
            for _ in 0..3 {
                check_acl(
                    unsafe {
                        aclrtMemcpyAsync(
                            d_dst.ptr as *mut c_void, HEAD_SLAB_BYTES,
                            buf.ptr as *const c_void, HEAD_SLAB_BYTES,
                            ACL_MEMCPY_HOST_TO_DEVICE, eng.h2d_stream.raw,
                        )
                    },
                    "h2d warmup",
                )?;
            }
            eng.h2d_stream.sync()?;
            let iters = 20usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                check_acl(
                    unsafe {
                        aclrtMemcpyAsync(
                            d_dst.ptr as *mut c_void, HEAD_SLAB_BYTES,
                            buf.ptr as *const c_void, HEAD_SLAB_BYTES,
                            ACL_MEMCPY_HOST_TO_DEVICE, eng.h2d_stream.raw,
                        )
                    },
                    "h2d bench",
                )?;
            }
            eng.h2d_stream.sync()?;
            let dt = t0.elapsed().as_secs_f64() / iters as f64;
            let gbps = (HEAD_SLAB_BYTES as f64 / 1e9) / dt;
            println!(
                "[PCIe H2D 436.5 MiB Slab] {} : {:6.2} ms/head ({:5.2} GB/s)",
                label, dt * 1000.0, gbps
            );
        }
    }

    // 2) Benchmark full 576-head MoE step across realistic MAGI-2 10s workloads:
    //    256p 10s: M=92,160 routed tokens/head (1 chunk)
    //    540p 10s: M=231,152 routed tokens/head (2 chunks x 115,576)
    //    720p 10s: M=400,000 routed tokens/head (4 chunks x 100,000)
    let x_buf = HbmBuf::alloc(max_chunk_m * GU_K * 2)?;
    x_buf.zero()?;
    let out_buf = HbmBuf::alloc(max_chunk_m * DN_N * 2)?;
    let ends_buf = HbmBuf::alloc(NUM_EXPERTS * 8)?;

    let cases: &[(&str, usize, usize)] = &[
        ("256p_10s (1x92160/head)", 92160, 1),
        ("540p_10s (2x115576/head)", 115576, 2),
        ("720p_10s (4x100000/head)", 100000, 4),
    ];

    let n_heads = eng.num_heads();
    for &(name, m_chunk, n_chunks) in cases {
        if m_chunk > max_chunk_m { continue; }
        let mut ends_host = [0i64; NUM_EXPERTS];
        let base = m_chunk / NUM_EXPERTS;
        let rem = m_chunk % NUM_EXPERTS;
        let mut acc = 0i64;
        for e in 0..NUM_EXPERTS {
            acc += (base + if e < rem { 1 } else { 0 }) as i64;
            ends_host[e] = acc;
        }
        check_acl(
            unsafe {
                aclrtMemcpy(
                    ends_buf.ptr as *mut c_void, NUM_EXPERTS * 8,
                    ends_host.as_ptr() as *const c_void, NUM_EXPERTS * 8,
                    ACL_MEMCPY_HOST_TO_DEVICE,
                )
            },
            "upload ends",
        )?;

        // Warmup 8 heads
        eng.begin_step()?;
        for h in 0..n_heads.min(8) {
            eng.acquire_head(h, std::ptr::null_mut())?;
            for _ in 0..n_chunks {
                eng.exec_head_chunk_bf16(
                    h, std::ptr::null_mut(),
                    x_buf.ptr as *mut c_void, ends_buf.ptr as *mut c_void,
                    out_buf.ptr as *mut c_void, m_chunk, 0,
                )?;
            }
            eng.release_head(h, std::ptr::null_mut())?;
        }
        eng.sync_all()?;

        let t0 = Instant::now();
        eng.begin_step()?;
        for h in 0..n_heads {
            eng.acquire_head(h, std::ptr::null_mut())?;
            for _ in 0..n_chunks {
                eng.exec_head_chunk_bf16(
                    h, std::ptr::null_mut(),
                    x_buf.ptr as *mut c_void, ends_buf.ptr as *mut c_void,
                    out_buf.ptr as *mut c_void, m_chunk, 0,
                )?;
            }
            eng.release_head(h, std::ptr::null_mut())?;
        }
        eng.sync_all()?;
        let dt = t0.elapsed().as_secs_f64();
        let ms_per_head = dt * 1000.0 / n_heads as f64;
        let scaled_576 = dt * (576.0 / n_heads as f64);
        println!(
            "[RUST 3-STREAM MoE] {:26} | {:3} heads in {:6.3}s ({:5.2} ms/head) | 576-head step = {:5.2}s | 16-step MoE = {:5.1}s",
            name, n_heads, dt, ms_per_head, scaled_576, scaled_576 * 16.0
        );
    }

    let (free_b, total_b) = query_hbm_info()?;
    println!(
        "[HBM] Free={:.2} GiB / Total={:.2} GiB (Arena used={:.2} GiB)",
        free_b as f64 / (1024.0 * 1024.0 * 1024.0),
        total_b as f64 / (1024.0 * 1024.0 * 1024.0),
        eng._arena.used_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    Ok(())
}
