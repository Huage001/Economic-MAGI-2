//! Lock-Free 3-Stream Async Pipeline Engine for RedRoman W4A16 (magi2-int4.s4-g64-v1)
//! on Ascend 910B3 (1 / 2 / 4 / 8 cards, 100% bit-exact original W4A16 FP16 precision):
//!   Stream 1 (SDMA H2D)    : 3-slot 408 MiB contiguous Head Slab ring (skipped when 100% HBM-resident!)
//!   Stream 2 (AIV Unpack)  : 2-slot 1.50 GiB FP16 FRACTAL_NZ ring via Ascend C rr_w4a16_unpack_nz (~4.3 ms/head)
//!   Stream 3 (AIC Compute) : aclnnGroupedMatmulWeightNz(FP16 NZ) -> aclnnClippedSwiglu(FP16) -> aclnnGroupedMatmulWeightNz(FP16 NZ)

use std::ffi::c_void;

use crate::acl::*;
use crate::arena::*;
use crate::numa::{detect_npu_numa, NumaInfo};
use crate::rr_loader::{load_rr_moe_weights, HeadLocation, LoadedMoEWeights};

pub const H2D_RING_SLOTS: usize = 3;
pub const NZ_RING_SLOTS: usize = 2;

struct RrAclGuard {
    dev_id: i32,
}
impl Drop for RrAclGuard {
    fn drop(&mut self) {
        unsafe {
            aclrtResetDevice(self.dev_id);
            aclFinalize();
        }
    }
}

pub struct RedRomanW4A16Engine {
    pub dev_id: i32,
    pub numa_info: NumaInfo,
    pub aiv_cores: u32,
    pub max_chunk_m: usize,

    pub _arena: StaticHbmArena,
    pub weights: LoadedMoEWeights,

    stream_rank: Vec<Option<usize>>,
    stream_heads: Vec<usize>,
    next_stream_pos: Vec<usize>,

    pub h2d_stream: AclStream,
    pub unpack_stream: AclStream,
    pub compute_stream: AclStream,

    pub h2d_slots: [ArenaSlice; H2D_RING_SLOTS],
    pub nz_slots: [ArenaSlice; NZ_RING_SLOTS],

    pub scratch_gu_out: ArenaSlice,
    pub scratch_hid: ArenaSlice,
    pub aclnn_ws: ArenaSlice,

    h2d_done_ev: [AclEvent; H2D_RING_SLOTS],
    h2d_free_ev: [AclEvent; H2D_RING_SLOTS],
    nz_ready_ev: [AclEvent; NZ_RING_SLOTS],
    nz_free_ev: [AclEvent; NZ_RING_SLOTS],

    h2d_free_armed: [bool; H2D_RING_SLOTS],
    nz_free_armed: [bool; NZ_RING_SLOTS],
    h2d_scheduled_head: [isize; H2D_RING_SLOTS],
    nz_scheduled_head: [isize; NZ_RING_SLOTS],

    _acl_guard: Option<RrAclGuard>,
}

impl RedRomanW4A16Engine {
    pub fn new(
        ckpt_dir: &str,
        dev_id: i32,
        head_start: usize,
        local_heads: usize,
        max_heads: usize,
        hbm_budget_mib: usize,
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

        let gu_out_bytes = align_up(max_chunk_m * GU_N * 2, ALIGN);
        let hid_bytes = align_up(max_chunk_m * DN_K * 2, ALIGN);
        let aclnn_ws_bytes = 256usize * 1024 * 1024;
        let base_overhead = NZ_RING_SLOTS * RR_NZ_SLOT_BYTES
            + gu_out_bytes
            + hid_bytes
            + aclnn_ws_bytes
            + 4096;
        let budget_bytes = hbm_budget_mib * 1024 * 1024;
        let all_hbm_needed = base_overhead + max_heads * RR_HEAD_SLAB_BYTES;
        let need_h2d_slots = budget_bytes < all_hbm_needed;
        let h2d_overhead = if need_h2d_slots { H2D_RING_SLOTS * RR_HEAD_SLAB_BYTES } else { 0 };
        let fixed_overhead = base_overhead + h2d_overhead;
        let hbm_heads = if budget_bytes > fixed_overhead {
            ((budget_bytes - fixed_overhead) / RR_HEAD_SLAB_BYTES).min(max_heads)
        } else {
            0
        };
        let total_arena_bytes = fixed_overhead + hbm_heads * RR_HEAD_SLAB_BYTES + 16 * 1024 * 1024;

        let mut arena = StaticHbmArena::new(total_arena_bytes)?;

        let dummy_slice = ArenaSlice { ptr: std::ptr::null_mut(), size: 0 };
        let h2d_slots = if need_h2d_slots {
            [
                arena.alloc(RR_HEAD_SLAB_BYTES)?,
                arena.alloc(RR_HEAD_SLAB_BYTES)?,
                arena.alloc(RR_HEAD_SLAB_BYTES)?,
            ]
        } else {
            [dummy_slice; H2D_RING_SLOTS]
        };
        let nz_slots = [
            arena.alloc(RR_NZ_SLOT_BYTES)?,
            arena.alloc(RR_NZ_SLOT_BYTES)?,
        ];
        let scratch_gu_out = arena.alloc(gu_out_bytes)?;
        let scratch_hid = arena.alloc(hid_bytes)?;
        let aclnn_ws = arena.alloc(aclnn_ws_bytes)?;

        let weights = load_rr_moe_weights(
            ckpt_dir,
            head_start,
            local_heads,
            max_heads,
            hbm_heads,
            &mut arena,
            &numa_info,
            load_threads,
        )?;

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
            "[magi2-rust-rr] Ready: dev={} (phys={}, pci={}, numa_node={}) | slice=[{}..{}) | aiv={} | heads={} (interleaved HBM={}, NUMA-pinned={}) | arena={:.2} GiB | max_chunk_m={} | load={:.2}s | W4A16->FP16-NZ exact",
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
        );

        Ok(Self {
            dev_id,
            numa_info,
            aiv_cores,
            max_chunk_m,
            _arena: arena,
            weights,
            stream_rank,
            stream_heads,
            next_stream_pos,
            h2d_stream,
            unpack_stream,
            compute_stream,
            h2d_slots,
            nz_slots,
            scratch_gu_out,
            scratch_hid,
            aclnn_ws,
            h2d_done_ev,
            h2d_free_ev,
            nz_ready_ev,
            nz_free_ev,
            h2d_free_armed: [false; H2D_RING_SLOTS],
            nz_free_armed: [false; NZ_RING_SLOTS],
            h2d_scheduled_head: [-1; H2D_RING_SLOTS],
            nz_scheduled_head: [-1; NZ_RING_SLOTS],
            _acl_guard: if init_acl { Some(RrAclGuard { dev_id }) } else { None },
        })
    }

    fn schedule_h2d(&mut self, h: usize) -> Result<(), String> {
        if h >= self.weights.heads.len() {
            return Ok(());
        }
        let Some(sr) = self.stream_rank[h] else {
            return Ok(());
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
                        RR_HEAD_SLAB_BYTES,
                        host_ptr as *const c_void,
                        RR_HEAD_SLAB_BYTES,
                        ACL_MEMCPY_HOST_TO_DEVICE,
                        self.h2d_stream.raw,
                    )
                },
                "rr h2d single-slab aclrtMemcpyAsync",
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
        let rc1 = unsafe {
            magi2_c_rr_unpack_fp16_nz(
                self.unpack_stream.raw,
                self.aiv_cores,
                src_slab.sub(RR_OFF_GU_Q),
                src_slab.sub(RR_OFF_GU_S),
                nz.sub(RR_NZ_OFF_GU_W),
                NUM_EXPERTS as u32,
                GU_N as u32,
                GU_K as u32,
            )
        };
        if rc1 != 0 {
            return Err(format!("rr_unpack_fp16_nz(gu) head {} failed rc={}", h, rc1));
        }

        let rc2 = unsafe {
            magi2_c_rr_unpack_fp16_nz(
                self.unpack_stream.raw,
                self.aiv_cores,
                src_slab.sub(RR_OFF_DN_Q),
                src_slab.sub(RR_OFF_DN_S),
                nz.sub(RR_NZ_OFF_DN_W),
                NUM_EXPERTS as u32,
                DN_N as u32,
                DN_K as u32,
            )
        };
        if rc2 != 0 {
            return Err(format!("rr_unpack_fp16_nz(dn) head {} failed rc={}", h, rc2));
        }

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
        let n_pre = self.stream_heads.len().min(H2D_RING_SLOTS);
        for k in 0..n_pre {
            let h = self.stream_heads[k];
            self.schedule_h2d(h)?;
        }
        if !self.weights.heads.is_empty() {
            self.schedule_unpack(0)?;
        }
        if self.weights.heads.len() > 1 {
            self.schedule_unpack(1)?;
        }
        Ok(())
    }

    pub fn acquire_head(&mut self, h: usize, compute_stream: AclStreamRaw) -> Result<(), String> {
        if h >= self.weights.heads.len() {
            return Err(format!("head index {} out of range {}", h, self.weights.heads.len()));
        }
        let ns = h % NZ_RING_SLOTS;
        if self.nz_scheduled_head[ns] != h as isize {
            self.schedule_unpack(h)?;
        }
        let cstream = if compute_stream.is_null() { self.compute_stream.raw } else { compute_stream };
        check_acl(unsafe { aclrtStreamWaitEvent(cstream, self.nz_ready_ev[ns].raw) }, "rr compute wait nz_ready")?;
        Ok(())
    }

    /// Execute 100% bit-exact RedRoman W4A16 FFN chunk on FP16 rows:
    ///   FP16 GMM WeightNz(GateUp) -> CANN ClippedSwiGLU7 -> FP16 GMM WeightNz(Down).
    #[allow(clippy::too_many_arguments)]
    pub fn exec_head_chunk_f16(
        &mut self,
        h: usize,
        compute_stream: AclStreamRaw,
        x_f16: *mut c_void,
        group_list_i64: *mut c_void,
        out_f16: *mut c_void,
        m: usize,
        group_list_type: i64,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        if m > self.max_chunk_m {
            return Err(format!("chunk m={} exceeds max_chunk_m={}", m, self.max_chunk_m));
        }
        let ns = h % NZ_RING_SLOTS;
        let nz = self.nz_slots[ns];
        let cstream = if compute_stream.is_null() { self.compute_stream.raw } else { compute_stream };
        let mut req_ws = 0u64;

        // 1) GateUp FP16 x FP16 FRACTAL_NZ GroupedMatmul
        let rc1 = unsafe {
            magi2_c_aclnn_gmm_fp16_nz(
                cstream,
                self.aclnn_ws.ptr as *mut c_void,
                self.aclnn_ws.size as u64,
                &mut req_ws,
                x_f16,
                nz.sub(RR_NZ_OFF_GU_W),
                group_list_i64,
                self.scratch_gu_out.ptr as *mut c_void,
                m as i64,
                NUM_EXPERTS as i64,
                GU_K as i64,
                GU_N as i64,
                group_list_type,
            )
        };
        if rc1 != 0 {
            return Err(format!("gmm_fp16_nz(gu) head {} failed rc={} req_ws={}", h, rc1, req_ws));
        }

        // 2) CANN ClippedSwiGLU7 (alpha=1.702, limit=7.0, bias=1.0, FP16)
        let rc2 = unsafe {
            magi2_c_aclnn_clipped_swiglu_f16(
                cstream,
                self.aclnn_ws.ptr as *mut c_void,
                self.aclnn_ws.size as u64,
                &mut req_ws,
                self.scratch_gu_out.ptr as *mut c_void,
                self.scratch_hid.ptr as *mut c_void,
                m as i64,
                DN_K as i64,
            )
        };
        if rc2 != 0 {
            return Err(format!("clipped_swiglu_f16 head {} failed rc={} req_ws={}", h, rc2, req_ws));
        }

        // 3) Down FP16 x FP16 FRACTAL_NZ GroupedMatmul
        let rc3 = unsafe {
            magi2_c_aclnn_gmm_fp16_nz(
                cstream,
                self.aclnn_ws.ptr as *mut c_void,
                self.aclnn_ws.size as u64,
                &mut req_ws,
                self.scratch_hid.ptr as *mut c_void,
                nz.sub(RR_NZ_OFF_DN_W),
                group_list_i64,
                out_f16,
                m as i64,
                NUM_EXPERTS as i64,
                DN_K as i64,
                DN_N as i64,
                group_list_type,
            )
        };
        if rc3 != 0 {
            return Err(format!("gmm_fp16_nz(dn) head {} failed rc={} req_ws={}", h, rc3, req_ws));
        }
        Ok(())
    }

    pub fn release_head(&mut self, h: usize, compute_stream: AclStreamRaw) -> Result<(), String> {
        let ns = h % NZ_RING_SLOTS;
        let cstream = if compute_stream.is_null() { self.compute_stream.raw } else { compute_stream };
        check_acl(unsafe { aclrtRecordEvent(self.nz_free_ev[ns].raw, cstream) }, "rr compute record nz_free")?;
        self.nz_free_armed[ns] = true;

        if h + NZ_RING_SLOTS < self.weights.heads.len() {
            self.schedule_unpack(h + NZ_RING_SLOTS)?;
        }
        let next_sp = self.next_stream_pos[h + 1];
        if next_sp + 2 < self.stream_heads.len() {
            let h_ahead = self.stream_heads[next_sp + 2];
            self.schedule_h2d(h_ahead)?;
        }
        Ok(())
    }
}
