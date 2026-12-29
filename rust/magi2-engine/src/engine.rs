//! Lock-Free 3-Stream Async Pipeline Engine (SDMA H2D || AIV Direct-NZ Unpack || AIC Cube GMM + Fused Ascend C)
//! with Bresenham-Interleaved HBM Residency, 3-Slot Streaming H2D Ring (2-ahead PCIe lookahead),
//! 2-Slot FRACTAL_NZ Ring, and Deterministic Static HBM Arena!

use std::ffi::c_void;

use crate::acl::*;
use crate::arena::*;
use crate::loader::{build_fp8_e4m3fn_lut, load_w4a8_moe_weights, HeadLocation, LoadedMoEWeights};
use crate::numa::{detect_npu_numa, NumaInfo};

pub const NZ_RING_SLOTS: usize = 2;
pub const H2D_RING_SLOTS: usize = 3;

pub struct AclGuard {
    dev_id: i32,
}
impl Drop for AclGuard {
    fn drop(&mut self) {
        unsafe {
            aclrtResetDevice(self.dev_id);
            aclFinalize();
        }
    }
}

pub struct Magi2MoEEngine {
    pub dev_id: i32,
    pub owns_acl: bool,
    pub numa_info: NumaInfo,
    pub aiv_cores: u32,
    pub unpack_mode: u32,
    pub max_chunk_m: usize,

    pub _arena: StaticHbmArena,
    pub weights: LoadedMoEWeights,
    pub fp8_lut_hbm: ArenaSlice,

    // Precomputed streaming-head ordinal & next-2-streaming-head lookahead tables
    stream_rank: Vec<Option<usize>>,
    stream_heads: Vec<usize>,
    next_stream_pos: Vec<usize>,

    pub h2d_stream: AclStream,
    pub unpack_stream: AclStream,
    pub compute_stream: AclStream,

    pub h2d_slots: [ArenaSlice; H2D_RING_SLOTS],
    pub nz_slots: [ArenaSlice; NZ_RING_SLOTS],

    pub scratch_xq: ArenaSlice,
    pub scratch_xs: ArenaSlice,
    pub scratch_gu_out: ArenaSlice,
    pub scratch_mid_q: ArenaSlice,
    pub scratch_mid_s: ArenaSlice,
    pub aclnn_ws: ArenaSlice,

    h2d_done_ev: [AclEvent; H2D_RING_SLOTS],
    h2d_free_ev: [AclEvent; H2D_RING_SLOTS],
    nz_ready_ev: [AclEvent; NZ_RING_SLOTS],
    nz_free_ev: [AclEvent; NZ_RING_SLOTS],

    h2d_free_armed: [bool; H2D_RING_SLOTS],
    nz_free_armed: [bool; NZ_RING_SLOTS],
    h2d_scheduled_head: [isize; H2D_RING_SLOTS],
    nz_scheduled_head: [isize; NZ_RING_SLOTS],

    _acl_guard: Option<AclGuard>,
}

impl Magi2MoEEngine {
    pub fn new(
        ckpt_dir: &str,
        dev_id: i32,
        head_start: usize,
        local_heads: usize,
        max_heads: usize,
        hbm_budget_mib: usize,
        unpack_mode: u32,
        max_chunk_m: usize,
        init_acl: bool,
        load_threads: usize,
    ) -> Result<Self, String> {
        if init_acl {
            check_acl(unsafe { aclInit(std::ptr::null()) }, "aclInit")?;
            check_acl(unsafe { aclrtSetDevice(dev_id) }, "aclrtSetDevice")?;
        }
        let numa_info = detect_npu_numa(dev_id);
        let aiv_cores = unsafe { magi2_c_get_aiv_cores() }.max(1) as u32;

        let xq_bytes = align_up(max_chunk_m * GU_K, ALIGN);
        let xs_bytes = align_up(max_chunk_m * 4, ALIGN);
        let gu_out_bytes = align_up(max_chunk_m * GU_N * 2, ALIGN);
        let mid_q_bytes = align_up(max_chunk_m * DN_K, ALIGN);
        let mid_s_bytes = align_up(max_chunk_m * 4, ALIGN);
        let aclnn_ws_bytes = 256usize * 1024 * 1024;
        let base_overhead = NZ_RING_SLOTS * NZ_SLOT_BYTES
            + xq_bytes + xs_bytes + gu_out_bytes + mid_q_bytes + mid_s_bytes
            + aclnn_ws_bytes
            + 4096;
        let budget_bytes = hbm_budget_mib * 1024 * 1024;
        // If ALL local heads fit in HBM, skip allocating the 3 H2D staging slots (+1.30 GiB saved!)
        let all_hbm_needed = base_overhead + max_heads * HEAD_SLAB_BYTES;
        let need_h2d_slots = budget_bytes < all_hbm_needed;
        let h2d_overhead = if need_h2d_slots { H2D_RING_SLOTS * HEAD_SLAB_BYTES } else { 0 };
        let fixed_overhead = base_overhead + h2d_overhead;
        let hbm_heads = if budget_bytes > fixed_overhead {
            ((budget_bytes - fixed_overhead) / HEAD_SLAB_BYTES).min(max_heads)
        } else {
            0
        };
        let total_arena_bytes = fixed_overhead + hbm_heads * HEAD_SLAB_BYTES + 16 * 1024 * 1024;

        let mut arena = StaticHbmArena::new(total_arena_bytes)?;

        let fp8_lut_hbm = arena.alloc(256 * 4)?;
        let lut_host = build_fp8_e4m3fn_lut();
        check_acl(
            unsafe {
                aclrtMemcpy(
                    fp8_lut_hbm.ptr as *mut c_void,
                    256 * 4,
                    lut_host.as_ptr() as *const c_void,
                    256 * 4,
                    ACL_MEMCPY_HOST_TO_DEVICE,
                )
            },
            "upload fp8_lut",
        )?;

        let h2d_slots = if need_h2d_slots {
            [arena.alloc(HEAD_SLAB_BYTES)?, arena.alloc(HEAD_SLAB_BYTES)?, arena.alloc(HEAD_SLAB_BYTES)?]
        } else {
            let empty = ArenaSlice { ptr: std::ptr::null_mut(), size: 0 };
            [empty, empty, empty]
        };
        let nz_slots = [arena.alloc(NZ_SLOT_BYTES)?, arena.alloc(NZ_SLOT_BYTES)?];
        let scratch_xq = arena.alloc(xq_bytes)?;
        let scratch_xs = arena.alloc(xs_bytes)?;
        let scratch_gu_out = arena.alloc(gu_out_bytes)?;
        let scratch_mid_q = arena.alloc(mid_q_bytes)?;
        let scratch_mid_s = arena.alloc(mid_s_bytes)?;
        let aclnn_ws = arena.alloc(aclnn_ws_bytes)?;

        let weights = load_w4a8_moe_weights(
            ckpt_dir,
            head_start,
            local_heads,
            max_heads,
            hbm_heads,
            &mut arena,
            &numa_info,
            load_threads,
        )?;

        // Precompute streaming ordinal tables for 3-slot H2D lookahead across interleaved HBM heads!
        let n_heads = weights.heads.len();
        let mut stream_rank = vec![None; n_heads];
        let mut stream_heads = Vec::with_capacity(weights.host_count);
        let mut next_stream_pos = vec![0usize; n_heads + 1];
        for h in 0..n_heads {
            next_stream_pos[h] = stream_heads.len();
            if matches!(weights.heads[h], HeadLocation::HostPinned(_)) {
                stream_rank[h] = Some(stream_heads.len());
                stream_heads.push(h);
            }
        }
        next_stream_pos[n_heads] = stream_heads.len();

        let h2d_stream = AclStream::new()?;
        let unpack_stream = AclStream::new()?;
        let compute_stream = AclStream::new()?;

        let h2d_done_ev = [AclEvent::new()?, AclEvent::new()?, AclEvent::new()?];
        let h2d_free_ev = [AclEvent::new()?, AclEvent::new()?, AclEvent::new()?];
        let nz_ready_ev = [AclEvent::new()?, AclEvent::new()?];
        let nz_free_ev = [AclEvent::new()?, AclEvent::new()?];

        eprintln!(
            "[magi2-rust] Ready: dev={} (phys={}, pci={}, numa_node={}) | slice=[{}..{}) | aiv={} | heads={} (interleaved HBM={}, NUMA-pinned={}) | arena={:.2} GiB | max_chunk_m={} | load={:.2}s | unpack_mode={}",
            dev_id,
            numa_info.dev_id,
            numa_info.pci_bdf,
            numa_info.numa_node,
            head_start,
            head_start + local_heads,
            aiv_cores,
            n_heads,
            weights.hbm_count,
            weights.host_count,
            arena.used_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            max_chunk_m,
            weights.load_secs,
            unpack_mode,
        );

        Ok(Self {
            dev_id,
            owns_acl: init_acl,
            numa_info,
            aiv_cores,
            unpack_mode,
            max_chunk_m,
            _arena: arena,
            weights,
            fp8_lut_hbm,
            stream_rank,
            stream_heads,
            next_stream_pos,
            h2d_stream,
            unpack_stream,
            compute_stream,
            h2d_slots,
            nz_slots,
            scratch_xq,
            scratch_xs,
            scratch_gu_out,
            scratch_mid_q,
            scratch_mid_s,
            aclnn_ws,
            h2d_done_ev,
            h2d_free_ev,
            nz_ready_ev,
            nz_free_ev,
            h2d_free_armed: [false; H2D_RING_SLOTS],
            nz_free_armed: [false; NZ_RING_SLOTS],
            h2d_scheduled_head: [-1; H2D_RING_SLOTS],
            nz_scheduled_head: [-1; NZ_RING_SLOTS],
            _acl_guard: if init_acl { Some(AclGuard { dev_id }) } else { None },
        })
    }

    pub fn num_heads(&self) -> usize {
        self.weights.heads.len()
    }

    fn schedule_h2d(&mut self, h: usize) -> Result<(), String> {
        if h >= self.weights.heads.len() {
            return Ok(());
        }
        let Some(sr) = self.stream_rank[h] else {
            return Ok(()); // HBM-resident head needs zero PCIe traffic!
        };
        let hs = sr % H2D_RING_SLOTS;
        if self.h2d_scheduled_head[hs] == h as isize {
            return Ok(());
        }
        if let HeadLocation::HostPinned(host_ptr) = self.weights.heads[h] {
            if self.h2d_free_armed[hs] {
                self.h2d_stream.wait_event(&self.h2d_free_ev[hs])?;
            }
            check_acl(
                unsafe {
                    aclrtMemcpyAsync(
                        self.h2d_slots[hs].ptr as *mut c_void,
                        HEAD_SLAB_BYTES,
                        host_ptr as *const c_void,
                        HEAD_SLAB_BYTES,
                        ACL_MEMCPY_HOST_TO_DEVICE,
                        self.h2d_stream.raw,
                    )
                },
                "h2d single-slab aclrtMemcpyAsync",
            )?;
            self.h2d_stream.record_event(&self.h2d_done_ev[hs])?;
        }
        self.h2d_scheduled_head[hs] = h as isize;
        Ok(())
    }

    fn schedule_unpack(&mut self, h: usize) -> Result<(), String> {
        if h >= self.weights.heads.len() {
            return Ok(());
        }
        let ns = h % NZ_RING_SLOTS;
        if self.nz_scheduled_head[ns] == h as isize {
            return Ok(());
        }
        self.schedule_h2d(h)?;

        let (src_slab, h2d_slot_opt) = match self.weights.heads[h] {
            HeadLocation::Hbm(sl) => (sl, None),
            HeadLocation::HostPinned(_) => {
                let hs = self.stream_rank[h].unwrap() % H2D_RING_SLOTS;
                (self.h2d_slots[hs], Some(hs))
            }
        };

        if let Some(hs) = h2d_slot_opt {
            self.unpack_stream.wait_event(&self.h2d_done_ev[hs])?;
        }
        if self.nz_free_armed[ns] {
            self.unpack_stream.wait_event(&self.nz_free_ev[ns])?;
        }

        let nz = self.nz_slots[ns];
        let fp8 = self.fp8_lut_hbm.ptr as *mut c_void;

        let rc1 = unsafe {
            magi2_c_unpack_nz(
                self.unpack_stream.raw,
                self.aiv_cores,
                src_slab.sub(OFF_GU_Q),
                src_slab.sub(OFF_GU_SREL),
                src_slab.sub(OFF_GU_CB),
                fp8,
                nz.sub(NZ_OFF_GU_W),
                NUM_EXPERTS as u32,
                GU_N as u32,
                GU_K as u32,
                self.unpack_mode,
            )
        };
        if rc1 != 0 {
            return Err(format!("unpack_nz(gu) head {} failed rc={}", h, rc1));
        }

        let rc2 = unsafe {
            magi2_c_unpack_nz(
                self.unpack_stream.raw,
                self.aiv_cores,
                src_slab.sub(OFF_DN_Q),
                src_slab.sub(OFF_DN_SREL),
                src_slab.sub(OFF_DN_CB),
                fp8,
                nz.sub(NZ_OFF_DN_W),
                NUM_EXPERTS as u32,
                DN_N as u32,
                DN_K as u32,
                self.unpack_mode,
            )
        };
        if rc2 != 0 {
            return Err(format!("unpack_nz(dn) head {} failed rc={}", h, rc2));
        }

        check_acl(
            unsafe {
                aclrtMemcpyAsync(
                    nz.sub(NZ_OFF_GU_S),
                    GU_SCH_BYTES,
                    src_slab.sub(OFF_GU_SCH),
                    GU_SCH_BYTES,
                    ACL_MEMCPY_DEVICE_TO_DEVICE,
                    self.unpack_stream.raw,
                )
            },
            "copy gu scale",
        )?;
        check_acl(
            unsafe {
                aclrtMemcpyAsync(
                    nz.sub(NZ_OFF_DN_S),
                    DN_SCH_BYTES,
                    src_slab.sub(OFF_DN_SCH),
                    DN_SCH_BYTES,
                    ACL_MEMCPY_DEVICE_TO_DEVICE,
                    self.unpack_stream.raw,
                )
            },
            "copy dn scale",
        )?;

        if let Some(hs) = h2d_slot_opt {
            self.unpack_stream.record_event(&self.h2d_free_ev[hs])?;
            self.h2d_free_armed[hs] = true;
        }
        self.unpack_stream.record_event(&self.nz_ready_ev[ns])?;
        self.nz_scheduled_head[ns] = h as isize;
        Ok(())
    }

    pub fn begin_step(&mut self) -> Result<(), String> {
        self.h2d_scheduled_head = [-1; H2D_RING_SLOTS];
        self.nz_scheduled_head = [-1; NZ_RING_SLOTS];
        if !self.weights.heads.is_empty() {
            // Immediately prime the first 2 streaming heads on PCIe SDMA at t=0.000ms!
            for k in 0..2.min(self.stream_heads.len()) {
                let sh = self.stream_heads[k];
                self.schedule_h2d(sh)?;
            }
            self.schedule_unpack(0)?;
        }
        Ok(())
    }

    pub fn acquire_head(&mut self, h: usize, ext_stream: AclStreamRaw) -> Result<(), String> {
        let stream = if ext_stream.is_null() { self.compute_stream.raw } else { ext_stream };
        let ns = h % NZ_RING_SLOTS;
        self.schedule_unpack(h)?;
        if h + 1 < self.weights.heads.len() {
            self.schedule_unpack(h + 1)?;
        }
        check_acl(unsafe { aclrtStreamWaitEvent(stream, self.nz_ready_ev[ns].raw) }, "wait nz_ready")?;

        // Keep up to 2 upcoming streaming heads continuously queued on h2d_stream!
        let pos = self.next_stream_pos[h + 1];
        for off in 0..2 {
            if pos + off < self.stream_heads.len() {
                let sh = self.stream_heads[pos + off];
                self.schedule_h2d(sh)?;
            }
        }
        Ok(())
    }

    pub fn exec_head_chunk_q(
        &mut self,
        h: usize,
        ext_stream: AclStreamRaw,
        x_q_i8: *mut c_void,
        x_s_f32: *mut c_void,
        group_ends_i64: *mut c_void,
        out_bf16: *mut c_void,
        m: usize,
        group_list_type: i64,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        if m > self.max_chunk_m {
            return Err(format!("m={} exceeds engine max_chunk_m={}", m, self.max_chunk_m));
        }
        let stream = if ext_stream.is_null() { self.compute_stream.raw } else { ext_stream };
        let nz = self.nz_slots[h % NZ_RING_SLOTS];
        let mut req_ws: u64 = 0;

        let rc = unsafe {
            magi2_c_aclnn_gmm_weight_nz(
                stream,
                self.aclnn_ws.ptr as *mut c_void,
                self.aclnn_ws.size as u64,
                &mut req_ws,
                x_q_i8,
                nz.sub(NZ_OFF_GU_W),
                nz.sub(NZ_OFF_GU_S),
                x_s_f32,
                group_ends_i64,
                self.scratch_gu_out.ptr as *mut c_void,
                m as i64,
                NUM_EXPERTS as i64,
                GU_K as i64,
                GU_N as i64,
                group_list_type,
            )
        };
        if rc != 0 {
            return Err(format!("aclnnGMM(gu) head {} failed rc={} (req_ws={})", h, rc, req_ws));
        }

        let rc = unsafe {
            magi2_c_fused_swiglu_convrot_quant(
                stream,
                self.aiv_cores,
                self.scratch_gu_out.ptr as *mut c_void,
                self.scratch_mid_q.ptr as *mut c_void,
                self.scratch_mid_s.ptr as *mut c_void,
                m as u32,
                DN_K as u32,
                0u32,
            )
        };
        if rc != 0 {
            return Err(format!("fused_swiglu_convrot_quant head {} failed rc={}", h, rc));
        }

        let rc = unsafe {
            magi2_c_aclnn_gmm_weight_nz(
                stream,
                self.aclnn_ws.ptr as *mut c_void,
                self.aclnn_ws.size as u64,
                &mut req_ws,
                self.scratch_mid_q.ptr as *mut c_void,
                nz.sub(NZ_OFF_DN_W),
                nz.sub(NZ_OFF_DN_S),
                self.scratch_mid_s.ptr as *mut c_void,
                group_ends_i64,
                out_bf16,
                m as i64,
                NUM_EXPERTS as i64,
                DN_K as i64,
                DN_N as i64,
                group_list_type,
            )
        };
        if rc != 0 {
            return Err(format!("aclnnGMM(dn) head {} failed rc={} (req_ws={})", h, rc, req_ws));
        }
        Ok(())
    }

    pub fn exec_head_chunk_bf16(
        &mut self,
        h: usize,
        ext_stream: AclStreamRaw,
        x_bf16: *mut c_void,
        group_ends_i64: *mut c_void,
        out_bf16: *mut c_void,
        m: usize,
        group_list_type: i64,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        if m > self.max_chunk_m {
            return Err(format!("m={} exceeds engine max_chunk_m={}", m, self.max_chunk_m));
        }
        let stream = if ext_stream.is_null() { self.compute_stream.raw } else { ext_stream };
        let mut req_ws: u64 = 0;
        let rc = unsafe {
            magi2_c_aclnn_dynamic_quant(
                stream,
                self.aclnn_ws.ptr as *mut c_void,
                self.aclnn_ws.size as u64,
                &mut req_ws,
                x_bf16,
                self.scratch_xq.ptr as *mut c_void,
                self.scratch_xs.ptr as *mut c_void,
                m as i64,
                GU_K as i64,
            )
        };
        if rc != 0 {
            return Err(format!("aclnnDynamicQuant failed rc={} (req_ws={})", rc, req_ws));
        }
        self.exec_head_chunk_q(
            h,
            stream,
            self.scratch_xq.ptr as *mut c_void,
            self.scratch_xs.ptr as *mut c_void,
            group_ends_i64,
            out_bf16,
            m,
            group_list_type,
        )
    }

    pub fn release_head(&mut self, h: usize, ext_stream: AclStreamRaw) -> Result<(), String> {
        let stream = if ext_stream.is_null() { self.compute_stream.raw } else { ext_stream };
        let ns = h % NZ_RING_SLOTS;
        check_acl(unsafe { aclrtRecordEvent(self.nz_free_ev[ns].raw, stream) }, "record nz_free")?;
        self.nz_free_armed[ns] = true;
        Ok(())
    }

    pub fn sync_all(&self) -> Result<(), String> {
        self.h2d_stream.sync()?;
        self.unpack_stream.sync()?;
        self.compute_stream.sync()?;
        Ok(())
    }
}

impl Drop for Magi2MoEEngine {
    fn drop(&mut self) {
        let _ = self.sync_all();
    }
}
