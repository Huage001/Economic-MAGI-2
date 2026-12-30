use std::collections::HashMap;
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::acl::*;
use crate::safetensors::{parse_mxfp4_manifest, SafeTensorsView};

pub const NUM_EXPERTS: usize = 256;
pub const D_IN: usize = 512;
pub const D_MID: usize = 2048;
pub const D_GU: usize = 4096;

pub const GU_QW_BYTES: usize = NUM_EXPERTS * D_IN * (D_GU / 2);          // 256 MiB
pub const GU_SW_BYTES: usize = NUM_EXPERTS * (D_IN / 64) * D_GU * 2;     //  16 MiB
pub const DN_QW_BYTES: usize = NUM_EXPERTS * D_MID * (D_IN / 2);         // 128 MiB
pub const DN_SW_BYTES: usize = NUM_EXPERTS * (D_MID / 64) * D_IN * 2;    //   8 MiB
pub const GU_INV_BYTES: usize = D_IN * 2;                                //   1 KiB (bf16)

// Align each sub-buffer to 512 bytes inside a single contiguous per-head block (~408.001 MiB)
const fn align512(x: usize) -> usize { (x + 511) & !511 }
pub const OFF_GU_QW: usize = 0;
pub const OFF_GU_SW: usize = align512(OFF_GU_QW + GU_QW_BYTES);
pub const OFF_DN_QW: usize = align512(OFF_GU_SW + GU_SW_BYTES);
pub const OFF_DN_SW: usize = align512(OFF_DN_QW + DN_QW_BYTES);
pub const OFF_GU_INV: usize = align512(OFF_DN_SW + DN_SW_BYTES);
pub const HEAD_BLOCK_BYTES: usize = align512(OFF_GU_INV + GU_INV_BYTES);

pub struct HeadSlot {
    pub layer_idx: usize,
    pub global_head: usize,
    pub local_head: usize,
    pub has_inv: bool,
    pub hbm_ptr: *mut c_void,   // non-null when resident in HBM
    pub host_ptr: *mut c_void,  // non-null when mirrored/parked in pinned host RAM
}

unsafe impl Send for HeadSlot {}
unsafe impl Sync for HeadSlot {}

impl HeadSlot {
    #[inline]
    pub fn gu_qw(&self, base: *mut c_void) -> *mut c_void { unsafe { (base as *mut u8).add(OFF_GU_QW) as *mut c_void } }
    #[inline]
    pub fn gu_sw(&self, base: *mut c_void) -> *mut c_void { unsafe { (base as *mut u8).add(OFF_GU_SW) as *mut c_void } }
    #[inline]
    pub fn dn_qw(&self, base: *mut c_void) -> *mut c_void { unsafe { (base as *mut u8).add(OFF_DN_QW) as *mut c_void } }
    #[inline]
    pub fn dn_sw(&self, base: *mut c_void) -> *mut c_void { unsafe { (base as *mut u8).add(OFF_DN_SW) as *mut c_void } }
    #[inline]
    pub fn gu_inv(&self, base: *mut c_void) -> *mut c_void {
        if self.has_inv { unsafe { (base as *mut u8).add(OFF_GU_INV) as *mut c_void } } else { std::ptr::null_mut() }
    }
}

pub struct ScratchArena {
    pub base: *mut c_void,
    pub max_tc: usize,
    pub max_k: usize,
    pub bytes: usize,
    pub ptrs: Mxfp4ScratchPtrs,
}

unsafe impl Send for ScratchArena {}

impl ScratchArena {
    pub fn empty() -> Self {
        Self {
            base: std::ptr::null_mut(),
            max_tc: 0,
            max_k: 0,
            bytes: 0,
            ptrs: Mxfp4ScratchPtrs {
                ids_f32: std::ptr::null_mut(), perm_i64: std::ptr::null_mut(), tok_i64: std::ptr::null_mut(),
                probs_f32: std::ptr::null_mut(), probs_sorted: std::ptr::null_mut(), ids_i64: std::ptr::null_mut(),
                cnt_i64: std::ptr::null_mut(), gl0_i64: std::ptr::null_mut(), x_scaled: std::ptr::null_mut(),
                qx_pre: std::ptr::null_mut(), sx_pre: std::ptr::null_mut(), qx1: std::ptr::null_mut(),
                sx1: std::ptr::null_mut(), y1: std::ptr::null_mut(), hid: std::ptr::null_mut(),
                qx2: std::ptr::null_mut(), sx2: std::ptr::null_mut(), out_f32: std::ptr::null_mut(),
            },
        }
    }

    pub fn ensure(&mut self, tc: usize, k_top: usize) -> Result<(), String> {
        if !self.base.is_null() && tc <= self.max_tc && k_top <= self.max_k {
            return Ok(());
        }
        self.release();
        let mc = tc * k_top;
        let mut off = 0usize;
        let mut next = |sz: usize| -> usize {
            let o = off;
            off = align512(off + sz);
            o
        };
        // Routing region (separate so dual-stream routing never aliases Stage 1 inputs)
        let o_ids_f32 = next(mc * 4);
        let o_perm_i64 = next(mc * 8);
        let o_tok_i64 = next(mc * 8);
        let o_probs_f32 = next(mc * 4);
        let o_probs_sorted = next(mc * 4);
        let o_ids_i64 = next(mc * 8);
        let o_cnt_i64 = next(NUM_EXPERTS * 8);
        let o_gl0_i64 = next(NUM_EXPERTS * 8);

        // Region B: Stage 1 (x_scaled, qx_pre, sx_pre, qx1, sx1) aliases Stage 3 (hid)
        let b_base = off;
        let o_x_scaled = b_base;
        let o_qx_pre = align512(o_x_scaled + tc * D_IN * 2);
        let o_sx_pre = align512(o_qx_pre + tc * (D_IN / 2));
        let o_qx1 = align512(o_sx_pre + tc * (D_IN / 32));
        let o_sx1 = align512(o_qx1 + mc * (D_IN / 2));
        let b_end_s1 = align512(o_sx1 + mc * (D_IN / 32));
        let o_hid = b_base;
        let b_end_s3 = align512(o_hid + mc * D_MID * 2);
        off = b_end_s1.max(b_end_s3);

        // Region A: Stage 2 (y1) aliases Stage 4/5 (qx2, sx2, out_f32)
        let a_base = off;
        let o_y1 = a_base;
        let a_end_s2 = align512(o_y1 + mc * D_GU * 2);
        let o_qx2 = a_base;
        let o_sx2 = align512(o_qx2 + mc * (D_MID / 2));
        let o_out_f32 = align512(o_sx2 + mc * (D_MID / 32));
        let a_end_s45 = align512(o_out_f32 + tc * D_IN * 4);
        off = a_end_s2.max(a_end_s45);

        let base = dev_malloc(off)?;
        let at = |o: usize| unsafe { (base as *mut u8).add(o) as *mut c_void };
        self.base = base;
        self.max_tc = tc;
        self.max_k = k_top;
        self.bytes = off;
        self.ptrs = Mxfp4ScratchPtrs {
            ids_f32: at(o_ids_f32), perm_i64: at(o_perm_i64), tok_i64: at(o_tok_i64),
            probs_f32: at(o_probs_f32), probs_sorted: at(o_probs_sorted), ids_i64: at(o_ids_i64),
            cnt_i64: at(o_cnt_i64), gl0_i64: at(o_gl0_i64), x_scaled: at(o_x_scaled),
            qx_pre: at(o_qx_pre), sx_pre: at(o_sx_pre), qx1: at(o_qx1),
            sx1: at(o_sx1), y1: at(o_y1), hid: at(o_hid),
            qx2: at(o_qx2), sx2: at(o_sx2), out_f32: at(o_out_f32),
        };
        Ok(())
    }

    pub fn release(&mut self) {
        if !self.base.is_null() {
            unsafe { aclrtFree(self.base); }
            self.base = std::ptr::null_mut();
            self.max_tc = 0;
            self.max_k = 0;
            self.bytes = 0;
        }
    }
}

impl Drop for ScratchArena {
    fn drop(&mut self) { self.release(); }
}

fn build_h32_bf16() -> [u16; 32 * 32] {
    let mut h = [[0.0f32; 32]; 32];
    h[0][0] = 1.0;
    let mut n = 1usize;
    while n < 32 {
        for r in 0..n {
            for c in 0..n {
                let v = h[r][c];
                h[r][c + n] = v;
                h[r + n][c] = v;
                h[r + n][c + n] = -v;
            }
        }
        n *= 2;
    }
    let inv = 1.0f32 / (32.0f32).sqrt();
    let mut out = [0u16; 32 * 32];
    for r in 0..32 {
        for c in 0..32 {
            let bits = (h[r][c] * inv).to_bits();
            // Round to nearest even BF16
            let lsb = (bits >> 16) & 1;
            let rounded = bits.wrapping_add(0x7FFF + lsb);
            out[r * 32 + c] = (rounded >> 16) as u16;
        }
    }
    out
}

pub struct Mxfp4RustEngine {
    pub dev_id: i32,
    pub head_start: usize,
    pub local_heads: usize,
    pub max_chunk_tc: usize,
    pub slots: Vec<HeadSlot>,
    pub prio_order: Vec<usize>, // interleaved (local_head ASC, layer_idx ASC) for balanced residency!
    pub layer_map: HashMap<(usize, usize), usize>,
    pub h32_dev: *mut c_void,
    pub scratch: ScratchArena,
    pub ws_ctx: *mut c_void,
    pub stream_slots: [*mut c_void; 2], // double-buffered 2x 408 MiB async H2D staging slots
    pub h2d_done: [*mut c_void; 2],
    pub comp_done: [*mut c_void; 2],
    pub comp_recorded: [bool; 2],
    pub h2d_stream: *mut c_void,
    pub load_ms: f64,
}

unsafe impl Send for Mxfp4RustEngine {}

impl Mxfp4RustEngine {
    pub fn new(
        ckpt_dir: &str,
        dev_id: i32,
        head_start: usize,
        local_heads: usize,
        hbm_budget_mib: usize,
        max_chunk_tc: usize,
        load_threads: usize,
        standalone_acl_init: bool,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        if standalone_acl_init {
            let rc = unsafe { aclInit(std::ptr::null()) };
            if rc != 0 && rc != 100002 {
                return Err(format!("aclInit failed rc={}", rc));
            }
        }
        let rc = unsafe { aclrtSetDevice(dev_id) };
        if rc != 0 {
            return Err(format!("aclrtSetDevice({}) failed rc={}", dev_id, rc));
        }

        let dir = PathBuf::from(ckpt_dir);
        let head_files = parse_mxfp4_manifest(&dir, head_start, local_heads, NUM_EXPERTS)?;
        let n_heads = head_files.len();

        // Build interleaved residency priority order: (local_head ASC, layer_idx ASC).
        // Ensures EVERY layer keeps balanced HBM-resident heads to overlap async H2D prefetch of streamed heads!
        let mut prio_order: Vec<usize> = (0..n_heads).collect();
        prio_order.sort_by_key(|&i| (head_files[i].local_head, head_files[i].layer_idx));

        // Decide how many heads fit in HBM budget (0 = auto based on live free HBM minus safety reserve!)
        let per_head_mib = (HEAD_BLOCK_BYTES + (1 << 20) - 1) >> 20;
        let max_hbm_heads = if hbm_budget_mib > 0 {
            (hbm_budget_mib / per_head_mib).min(n_heads)
        } else {
            let free_now = free_hbm_bytes();
            let default_res_gib = if n_heads <= 144 { 12.0f64 } else { 16.0f64 };
            let res_gib: f64 = std::env::var("MAGI2_RUST_LOAD_RESERVE_GIB")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(default_res_gib);
            let res_bytes = (res_gib * (1024.0 * 1024.0 * 1024.0)) as usize;
            let avail = free_now.saturating_sub(res_bytes);
            (avail / HEAD_BLOCK_BYTES).min(n_heads)
        };

        let mut is_hbm_slot = vec![false; n_heads];
        for &idx in prio_order.iter().take(max_hbm_heads) {
            is_hbm_slot[idx] = true;
        }

        // Pre-allocate HBM blocks (resident heads) & pinned host blocks (streamed heads) on main thread.
        // Fall back to pinned host seamlessly if any dev_malloc fails near HBM capacity.
        let mut slots: Vec<HeadSlot> = Vec::with_capacity(n_heads);
        let mut layer_map = HashMap::with_capacity(n_heads);
        for (idx, hf) in head_files.iter().enumerate() {
            let (hbm_ptr, host_ptr) = if is_hbm_slot[idx] {
                match dev_malloc(HEAD_BLOCK_BYTES) {
                    Ok(dp) => (dp, std::ptr::null_mut()),
                    Err(_) => (std::ptr::null_mut(), host_malloc_pinned(HEAD_BLOCK_BYTES)?),
                }
            } else {
                (std::ptr::null_mut(), host_malloc_pinned(HEAD_BLOCK_BYTES)?)
            };
            layer_map.insert((hf.layer_idx, hf.local_head), idx);
            slots.push(HeadSlot {
                layer_idx: hf.layer_idx,
                global_head: hf.global_head,
                local_head: hf.local_head,
                has_inv: false,
                hbm_ptr,
                host_ptr,
            });
        }

        // Parallel mmap reader pool with per-worker pinned staging buffer + serialized fast H2D DMA!
        let n_threads = load_threads.max(1).min(16).min(n_heads);
        let cursor = Arc::new(AtomicUsize::new(0));
        let h2d_lock = Arc::new(Mutex::new(()));
        let err_slot: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let files_arc = Arc::new(head_files);

        struct Dest { hbm: usize, host: usize }
        let dests: Arc<Vec<Dest>> = Arc::new(
            slots.iter().map(|s| Dest { hbm: s.hbm_ptr as usize, host: s.host_ptr as usize }).collect()
        );
        let has_inv_flags: Arc<Vec<AtomicUsize>> = Arc::new((0..n_heads).map(|_| AtomicUsize::new(0)).collect());

        std::thread::scope(|scope| {
            for _ in 0..n_threads {
                let cursor = Arc::clone(&cursor);
                let h2d_lock = Arc::clone(&h2d_lock);
                let err_slot = Arc::clone(&err_slot);
                let files_arc = Arc::clone(&files_arc);
                let dests = Arc::clone(&dests);
                let has_inv_flags = Arc::clone(&has_inv_flags);
                let dir_ref = &dir;
                scope.spawn(move || {
                    if unsafe { aclrtSetDevice(dev_id) } != 0 {
                        let mut e = err_slot.lock().unwrap();
                        if e.is_none() { *e = Some(format!("worker aclrtSetDevice({}) failed", dev_id)); }
                        return;
                    }
                    let stage_ptr = match host_malloc_pinned(HEAD_BLOCK_BYTES) {
                        Ok(p) => p,
                        Err(msg) => {
                            let mut e = err_slot.lock().unwrap();
                            if e.is_none() { *e = Some(msg); }
                            return;
                        }
                    };
                    loop {
                        if err_slot.lock().unwrap().is_some() { break; }
                        let idx = cursor.fetch_add(1, Ordering::Relaxed);
                        if idx >= n_heads { break; }
                        let hf = &files_arc[idx];
                        let dst = &dests[idx];
                        let target_host = if dst.host != 0 { dst.host as *mut u8 } else { stage_ptr as *mut u8 };

                        let res: Result<bool, String> = (|| {
                            let gu = SafeTensorsView::open(&dir_ref.join(&hf.gu_file))?;
                            let dn = SafeTensorsView::open(&dir_ref.join(&hf.dn_file))?;
                            let gu_qw = gu.tensor_bytes("qw").ok_or_else(|| format!("missing qw in {}", hf.gu_file))?;
                            let gu_sw = gu.tensor_bytes("sw").ok_or_else(|| format!("missing sw in {}", hf.gu_file))?;
                            let dn_qw = dn.tensor_bytes("qw").ok_or_else(|| format!("missing qw in {}", hf.dn_file))?;
                            let dn_sw = dn.tensor_bytes("sw").ok_or_else(|| format!("missing sw in {}", hf.dn_file))?;
                            if gu_qw.len() != GU_QW_BYTES || gu_sw.len() != GU_SW_BYTES
                                || dn_qw.len() != DN_QW_BYTES || dn_sw.len() != DN_SW_BYTES {
                                return Err(format!("unexpected MXFP4 tensor sizes in {} / {}", hf.gu_file, hf.dn_file));
                            }
                            unsafe {
                                std::ptr::copy_nonoverlapping(gu_qw.as_ptr(), target_host.add(OFF_GU_QW), GU_QW_BYTES);
                                std::ptr::copy_nonoverlapping(gu_sw.as_ptr(), target_host.add(OFF_GU_SW), GU_SW_BYTES);
                                std::ptr::copy_nonoverlapping(dn_qw.as_ptr(), target_host.add(OFF_DN_QW), DN_QW_BYTES);
                                std::ptr::copy_nonoverlapping(dn_sw.as_ptr(), target_host.add(OFF_DN_SW), DN_SW_BYTES);
                            }
                            let has_inv = if let Some(inv) = gu.tensor_bytes("inv") {
                                if inv.len() != GU_INV_BYTES {
                                    return Err(format!("unexpected inv bytes {} in {}", inv.len(), hf.gu_file));
                                }
                                unsafe { std::ptr::copy_nonoverlapping(inv.as_ptr(), target_host.add(OFF_GU_INV), GU_INV_BYTES); }
                                true
                            } else {
                                false
                            };
                            Ok(has_inv)
                        })();

                        match res {
                            Ok(has_inv) => {
                                has_inv_flags[idx].store(if has_inv { 1 } else { 0 }, Ordering::Relaxed);
                                if dst.hbm != 0 {
                                    let _g = h2d_lock.lock().unwrap();
                                    let rc = unsafe {
                                        aclrtMemcpy(
                                            dst.hbm as *mut c_void,
                                            HEAD_BLOCK_BYTES,
                                            target_host as *const c_void,
                                            HEAD_BLOCK_BYTES,
                                            ACL_MEMCPY_HOST_TO_DEVICE,
                                        )
                                    };
                                    if rc != 0 {
                                        let mut e = err_slot.lock().unwrap();
                                        if e.is_none() { *e = Some(format!("aclrtMemcpy H2D head {} failed rc={}", idx, rc)); }
                                        break;
                                    }
                                }
                            }
                            Err(msg) => {
                                let mut e = err_slot.lock().unwrap();
                                if e.is_none() { *e = Some(msg); }
                                break;
                            }
                        }
                    }
                    unsafe { aclrtFreeHost(stage_ptr); }
                });
            }
        });

        if let Some(msg) = err_slot.lock().unwrap().take() {
            for s in &mut slots {
                if !s.hbm_ptr.is_null() { unsafe { aclrtFree(s.hbm_ptr); } }
                if !s.host_ptr.is_null() { unsafe { aclrtFreeHost(s.host_ptr); } }
            }
            return Err(msg);
        }

        for (i, s) in slots.iter_mut().enumerate() {
            s.has_inv = has_inv_flags[i].load(Ordering::Relaxed) != 0;
        }

        let h32_host = build_h32_bf16();
        let h32_dev = dev_malloc(h32_host.len() * 2)?;
        let rc = unsafe {
            aclrtMemcpy(h32_dev, h32_host.len() * 2, h32_host.as_ptr() as *const c_void, h32_host.len() * 2, ACL_MEMCPY_HOST_TO_DEVICE)
        };
        if rc != 0 {
            unsafe { aclrtFree(h32_dev); }
            return Err(format!("H32 upload failed rc={}", rc));
        }

        let mut h2d_stream: *mut c_void = std::ptr::null_mut();
        unsafe { aclrtCreateStream(&mut h2d_stream); }
        let mut h2d_done = [std::ptr::null_mut(); 2];
        let mut comp_done = [std::ptr::null_mut(); 2];
        for i in 0..2 {
            unsafe {
                aclrtCreateEvent(&mut h2d_done[i]);
                aclrtCreateEvent(&mut comp_done[i]);
            }
        }
        let ws_ctx = unsafe { magi2_mx_c_ws_create() };
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let resident = slots.iter().filter(|s| !s.hbm_ptr.is_null()).count();
        let hbm_gib = (resident * HEAD_BLOCK_BYTES) as f64 / (1024.0 * 1024.0 * 1024.0);
        let host_gib = ((n_heads - resident) * HEAD_BLOCK_BYTES) as f64 / (1024.0 * 1024.0 * 1024.0);
        if head_start == 0 {
            eprintln!(
                "[magi2-rust-mxfp4] loaded {}/{} resident heads ({:.2} GiB HBM, {} host = {:.2} GiB pinned, interleaved) in {:.2}s ({:.2} GB/s, threads={})",
                resident, n_heads, hbm_gib, n_heads - resident, host_gib, load_ms / 1000.0,
                ((n_heads * HEAD_BLOCK_BYTES) as f64 / 1e9) / (load_ms / 1000.0).max(1e-6),
                n_threads
            );
        }

        Ok(Self {
            dev_id,
            head_start,
            local_heads,
            max_chunk_tc: if max_chunk_tc == 0 { 24576 } else { max_chunk_tc },
            slots,
            prio_order,
            layer_map,
            h32_dev,
            scratch: ScratchArena::empty(),
            ws_ctx,
            stream_slots: [std::ptr::null_mut(); 2],
            h2d_done,
            comp_done,
            comp_recorded: [false; 2],
            h2d_stream,
            load_ms,
        })
    }

    pub fn resident_heads(&self) -> usize {
        self.slots.iter().filter(|s| !s.hbm_ptr.is_null()).count()
    }

    pub fn host_mirror_heads(&self) -> usize {
        self.slots.iter().filter(|s| !s.host_ptr.is_null()).count()
    }

    fn ensure_stream_slot(&mut self, idx: usize) -> Result<*mut c_void, String> {
        if self.stream_slots[idx].is_null() {
            self.stream_slots[idx] = dev_malloc(HEAD_BLOCK_BYTES)?;
        }
        Ok(self.stream_slots[idx])
    }

    fn exec_slot_with_base(
        &mut self,
        slot_idx: usize,
        base_ptr: *mut c_void,
        stream: *mut c_void,
        x_bf16: *mut c_void,
        probs_ptr: *mut c_void,
        ids_ptr: *mut c_void,
        out_bf16: *mut c_void,
        n_tok: usize,
        k_top: usize,
        probs_is_f32: i32,
        ids_is_i64: i32,
    ) -> Result<(), String> {
        if n_tok == 0 { return Ok(()); }
        let mut chunk_sz = if n_tok <= self.max_chunk_tc {
            n_tok
        } else {
            let n_chunks = (n_tok + self.max_chunk_tc - 1) / self.max_chunk_tc;
            (n_tok + n_chunks - 1) / n_chunks
        };
        while let Err(e) = self.scratch.ensure(chunk_sz, k_top) {
            if chunk_sz <= 4096 {
                return Err(e);
            }
            chunk_sz = (chunk_sz / 2).max(4096);
            self.max_chunk_tc = chunk_sz;
        }

        let slot = &self.slots[slot_idx];
        let gu_qw = slot.gu_qw(base_ptr);
        let gu_sw = slot.gu_sw(base_ptr);
        let gu_inv = slot.gu_inv(base_ptr);
        let dn_qw = slot.dn_qw(base_ptr);
        let dn_sw = slot.dn_sw(base_ptr);

        let prob_elem_bytes = if probs_is_f32 != 0 { 4 } else { 2 };
        let id_elem_bytes = if ids_is_i64 != 0 { 8 } else { 4 };

        let mut start = 0usize;
        while start < n_tok {
            let tc = (n_tok - start).min(chunk_sz);
            let x_p = unsafe { (x_bf16 as *mut u8).add(start * D_IN * 2) as *mut c_void };
            let pr_p = unsafe { (probs_ptr as *mut u8).add(start * k_top * prob_elem_bytes) as *mut c_void };
            let id_p = unsafe { (ids_ptr as *mut u8).add(start * k_top * id_elem_bytes) as *mut c_void };
            let out_p = unsafe { (out_bf16 as *mut u8).add(start * D_IN * 2) as *mut c_void };
            let rc = unsafe {
                magi2_mx_c_exec_chunk(
                    stream,
                    self.ws_ctx,
                    &self.scratch.ptrs,
                    x_p, pr_p, id_p, self.h32_dev,
                    gu_qw, gu_sw, gu_inv, dn_qw, dn_sw,
                    out_p,
                    tc as i64, k_top as i64, NUM_EXPERTS as i64,
                    probs_is_f32, ids_is_i64,
                )
            };
            if rc != 0 {
                return Err(format!("magi2_mx_c_exec_chunk(slot={}, tc={}) failed rc={}", slot_idx, tc, rc));
            }
            start += tc;
        }
        Ok(())
    }

    pub fn exec_head(
        &mut self,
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
    ) -> Result<(), String> {
        if n_tok == 0 { return Ok(()); }
        let slot_idx = *self.layer_map.get(&(layer_idx, local_head))
            .ok_or_else(|| format!("unknown (layer={}, local_head={})", layer_idx, local_head))?;
        let hbm_ptr = self.slots[slot_idx].hbm_ptr;
        let base_ptr = if !hbm_ptr.is_null() {
            hbm_ptr
        } else {
            let host_ptr = self.slots[slot_idx].host_ptr;
            if host_ptr.is_null() {
                return Err(format!("head {} has neither HBM nor host weights", slot_idx));
            }
            let staging = self.ensure_stream_slot(0)?;
            if self.comp_recorded[0] {
                unsafe { aclrtStreamWaitEvent(stream, self.comp_done[0]); }
            }
            let rc = unsafe {
                aclrtMemcpyAsync(staging, HEAD_BLOCK_BYTES, host_ptr, HEAD_BLOCK_BYTES, ACL_MEMCPY_HOST_TO_DEVICE, stream)
            };
            if rc != 0 {
                return Err(format!("stream H2D head {} failed rc={}", slot_idx, rc));
            }
            staging
        };
        self.exec_slot_with_base(slot_idx, base_ptr, stream, x_bf16, probs_ptr, ids_ptr, out_bf16, n_tok, k_top, probs_is_f32, ids_is_i64)
    }

    /// Execute ALL local heads of a layer in ONE zero-GIL Rust call with double-buffered async H2D prefetch!
    /// Resident heads execute FIRST on `stream` while `h2d_stream` prefetches the first 2 host-resident heads
    /// into `stream_slots[0..2]`, then ping-pong double-buffering overlaps remaining host heads with compute!
    pub fn exec_layer(
        &mut self,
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
    ) -> Result<(), String> {
        if n_tok == 0 { return Ok(()); }
        let prob_elem_bytes = if probs_is_f32 != 0 { 4 } else { 2 };
        let id_elem_bytes = if ids_is_i64 != 0 { 8 } else { 4 };
        let x_stride = n_tok * D_IN * 2;
        let pr_stride = n_tok * k_top * prob_elem_bytes;
        let id_stride = n_tok * k_top * id_elem_bytes;

        let mut res_list: Vec<(usize, usize)> = Vec::with_capacity(self.local_heads);
        let mut str_list: Vec<(usize, usize)> = Vec::with_capacity(self.local_heads);
        for lh in 0..self.local_heads {
            let slot_idx = *self.layer_map.get(&(layer_idx, lh))
                .ok_or_else(|| format!("unknown (layer={}, local_head={})", layer_idx, lh))?;
            if !self.slots[slot_idx].hbm_ptr.is_null() {
                res_list.push((lh, slot_idx));
            } else {
                str_list.push((lh, slot_idx));
            }
        }

        // Prime double-buffered async H2D pipeline BEFORE executing resident heads!
        let n_str = str_list.len();
        if n_str > 0 {
            let n_prime = n_str.min(2);
            for k in 0..n_prime {
                let staging = self.ensure_stream_slot(k)?;
                let slot_idx = str_list[k].1;
                let host_ptr = self.slots[slot_idx].host_ptr;
                if host_ptr.is_null() {
                    return Err(format!("streamed head {} has null host_ptr", slot_idx));
                }
                unsafe {
                    if self.comp_recorded[k] {
                        aclrtStreamWaitEvent(self.h2d_stream, self.comp_done[k]);
                    }
                    let rc = aclrtMemcpyAsync(
                        staging, HEAD_BLOCK_BYTES, host_ptr, HEAD_BLOCK_BYTES,
                        ACL_MEMCPY_HOST_TO_DEVICE, self.h2d_stream,
                    );
                    if rc != 0 {
                        return Err(format!("async prefetch H2D head {} failed rc={}", slot_idx, rc));
                    }
                    aclrtRecordEvent(self.h2d_done[k], self.h2d_stream);
                }
            }
        }

        // 1. Execute all HBM-resident heads first (hides initial H2D latency!)
        for &(lh, slot_idx) in &res_list {
            let xp = unsafe { (x_heads_bf16 as *mut u8).add(lh * x_stride) as *mut c_void };
            let pp = unsafe { (probs_ptr as *mut u8).add(lh * pr_stride) as *mut c_void };
            let ip = unsafe { (ids_ptr as *mut u8).add(lh * id_stride) as *mut c_void };
            let op = unsafe { (out_heads_bf16 as *mut u8).add(lh * x_stride) as *mut c_void };
            let base_ptr = self.slots[slot_idx].hbm_ptr;
            self.exec_slot_with_base(slot_idx, base_ptr, stream, xp, pp, ip, op, n_tok, k_top, probs_is_f32, ids_is_i64)?;
        }

        // 2. Execute streamed heads with ping-pong double-buffered async prefetch!
        for (i, &(lh, slot_idx)) in str_list.iter().enumerate() {
            let buf = i & 1;
            let staging = self.stream_slots[buf];
            unsafe { aclrtStreamWaitEvent(stream, self.h2d_done[buf]); }
            let xp = unsafe { (x_heads_bf16 as *mut u8).add(lh * x_stride) as *mut c_void };
            let pp = unsafe { (probs_ptr as *mut u8).add(lh * pr_stride) as *mut c_void };
            let ip = unsafe { (ids_ptr as *mut u8).add(lh * id_stride) as *mut c_void };
            let op = unsafe { (out_heads_bf16 as *mut u8).add(lh * x_stride) as *mut c_void };
            self.exec_slot_with_base(slot_idx, staging, stream, xp, pp, ip, op, n_tok, k_top, probs_is_f32, ids_is_i64)?;
            unsafe { aclrtRecordEvent(self.comp_done[buf], stream); }
            self.comp_recorded[buf] = true;

            if i + 2 < n_str {
                let next_slot_idx = str_list[i + 2].1;
                let next_host = self.slots[next_slot_idx].host_ptr;
                if next_host.is_null() {
                    return Err(format!("streamed head {} has null host_ptr", next_slot_idx));
                }
                unsafe {
                    aclrtStreamWaitEvent(self.h2d_stream, self.comp_done[buf]);
                    let rc = aclrtMemcpyAsync(
                        staging, HEAD_BLOCK_BYTES, next_host, HEAD_BLOCK_BYTES,
                        ACL_MEMCPY_HOST_TO_DEVICE, self.h2d_stream,
                    );
                    if rc != 0 {
                        return Err(format!("async pipeline H2D head {} failed rc={}", next_slot_idx, rc));
                    }
                    aclrtRecordEvent(self.h2d_done[buf], self.h2d_stream);
                }
            }
        }
        Ok(())
    }

    /// Release scratch + staging + workspace buffers and park whole 408 MiB heads in INTERLEAVED order
    /// (highest local_head first) so every layer retains resident heads for async prefetch overlap!
    pub fn park_heads(&mut self, target_free_gib: f64) -> Result<f64, String> {
        unsafe { aclrtSynchronizeDevice(); }
        self.scratch.release();
        unsafe { magi2_mx_c_ws_release(self.ws_ctx); }
        for i in 0..2 {
            if !self.stream_slots[i].is_null() {
                unsafe { aclrtFree(self.stream_slots[i]); }
                self.stream_slots[i] = std::ptr::null_mut();
            }
            self.comp_recorded[i] = false;
        }
        let target_bytes = (target_free_gib * (1024.0 * 1024.0 * 1024.0)) as usize;
        let mut free = free_hbm_bytes();
        // Park in reverse interleaved priority order (highest local_head first, then highest layer)
        let order: Vec<usize> = self.prio_order.iter().rev().copied().collect();
        for idx in order {
            if free >= target_bytes { break; }
            let slot = &mut self.slots[idx];
            if slot.hbm_ptr.is_null() { continue; }
            if slot.host_ptr.is_null() {
                let hp = host_malloc_pinned(HEAD_BLOCK_BYTES)?;
                let rc = unsafe {
                    aclrtMemcpy(hp, HEAD_BLOCK_BYTES, slot.hbm_ptr, HEAD_BLOCK_BYTES, ACL_MEMCPY_DEVICE_TO_HOST)
                };
                if rc != 0 {
                    unsafe { aclrtFreeHost(hp); }
                    return Err(format!("park D2H failed rc={}", rc));
                }
                slot.host_ptr = hp;
            }
            unsafe { aclrtFree(slot.hbm_ptr); }
            slot.hbm_ptr = std::ptr::null_mut();
            free = free_hbm_bytes();
        }
        Ok(free as f64 / (1024.0 * 1024.0 * 1024.0))
    }

    /// Restore parked MXFP4 heads in interleaved priority order while keeping free HBM >= floor_gib.
    pub fn restore_heads(&mut self, floor_gib: f64) -> Result<usize, String> {
        unsafe { aclrtSynchronizeDevice(); }
        let floor_bytes = (floor_gib * (1024.0 * 1024.0 * 1024.0)) as usize;
        let mut free = free_hbm_bytes();
        if free < floor_bytes {
            self.park_heads(floor_gib)?;
            return Ok(0);
        }
        let mut restored = 0usize;
        let order: Vec<usize> = self.prio_order.clone();
        for idx in order {
            let slot = &mut self.slots[idx];
            if !slot.hbm_ptr.is_null() || slot.host_ptr.is_null() { continue; }
            if free < floor_bytes + HEAD_BLOCK_BYTES + (256 << 20) { break; }
            match dev_malloc(HEAD_BLOCK_BYTES) {
                Ok(dp) => {
                    let rc = unsafe {
                        aclrtMemcpyAsync(dp, HEAD_BLOCK_BYTES, slot.host_ptr, HEAD_BLOCK_BYTES, ACL_MEMCPY_HOST_TO_DEVICE, self.h2d_stream)
                    };
                    if rc != 0 {
                        unsafe { aclrtFree(dp); }
                        return Err(format!("restore H2D failed rc={}", rc));
                    }
                    slot.hbm_ptr = dp;
                    restored += 1;
                    free = free.saturating_sub(HEAD_BLOCK_BYTES);
                }
                Err(_) => break,
            }
        }
        if restored > 0 {
            unsafe { aclrtSynchronizeStream(self.h2d_stream); }
        }
        Ok(restored)
    }
}

impl Drop for Mxfp4RustEngine {
    fn drop(&mut self) {
        unsafe { aclrtSynchronizeDevice(); }
        self.scratch.release();
        for i in 0..2 {
            if !self.stream_slots[i].is_null() { unsafe { aclrtFree(self.stream_slots[i]); } }
            if !self.h2d_done[i].is_null() { unsafe { aclrtDestroyEvent(self.h2d_done[i]); } }
            if !self.comp_done[i].is_null() { unsafe { aclrtDestroyEvent(self.comp_done[i]); } }
        }
        if !self.h32_dev.is_null() { unsafe { aclrtFree(self.h32_dev); } }
        if !self.ws_ctx.is_null() { unsafe { magi2_mx_c_ws_destroy(self.ws_ctx); } }
        if !self.h2d_stream.is_null() { unsafe { aclrtDestroyStream(self.h2d_stream); } }
        for s in &mut self.slots {
            if !s.hbm_ptr.is_null() { unsafe { aclrtFree(s.hbm_ptr); } }
            if !s.host_ptr.is_null() { unsafe { aclrtFreeHost(s.host_ptr); } }
        }
    }
}
