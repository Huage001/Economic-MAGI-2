//! Deterministic Static HBM Arena & Contiguous Packed-Head / Direct FP16-NZ Slot Layouts
//! for RedRoman W4A16 (magi2-int4.s4-g64-v1) on Ascend 910B3.
//! Eliminates runtime HBM fragmentation and packs each MoE head into a SINGLE contiguous
//! 408.0 MiB DMA slab so PCIe Gen4 x16 transfers run in 1 SDMA op instead of 4.

use crate::acl::HbmBuf;

pub const ALIGN: usize = 512;

#[inline]
pub const fn align_up(x: usize, a: usize) -> usize {
    (x + a - 1) & !(a - 1)
}

// MAGI-2 MoE head constants: 256 experts/head, d_head=512, d_ff=2048 -> gu_N=4096, gu_K=512, dn_N=512, dn_K=2048
pub const NUM_EXPERTS: usize = 256;
pub const GU_N: usize = 4096;
pub const GU_K: usize = 512;
pub const DN_N: usize = 512;
pub const DN_K: usize = 2048;

// RedRoman W4A16 (magi2-int4.s4-g64-v1) contiguous 408 MiB head slab layout (ZERO CPU repack!)
pub const RR_GU_Q_BYTES: usize = NUM_EXPERTS * (GU_K / 64) * GU_N * 32;   // 268,435,456 (256 MiB)
pub const RR_GU_S_BYTES: usize = NUM_EXPERTS * (GU_K / 64) * GU_N * 2;    //  16,777,216 ( 16 MiB, fp16)
pub const RR_DN_Q_BYTES: usize = NUM_EXPERTS * (DN_K / 64) * DN_N * 32;   // 134,217,728 (128 MiB)
pub const RR_DN_S_BYTES: usize = NUM_EXPERTS * (DN_K / 64) * DN_N * 2;    //   8,388,608 (  8 MiB, fp16)
pub const RR_OFF_GU_Q: usize = 0;
pub const RR_OFF_GU_S: usize = RR_OFF_GU_Q + RR_GU_Q_BYTES;
pub const RR_OFF_DN_Q: usize = RR_OFF_GU_S + RR_GU_S_BYTES;
pub const RR_OFF_DN_S: usize = RR_OFF_DN_Q + RR_DN_Q_BYTES;
pub const RR_HEAD_SLAB_BYTES: usize = align_up(RR_OFF_DN_S + RR_DN_S_BYTES, ALIGN); // 427,819,008 B (408.0 MiB)

// RedRoman unpacked FP16 FRACTAL_NZ slot layout (1.50 GiB per slot)
pub const RR_GU_NZ_F16_BYTES: usize = NUM_EXPERTS * GU_K * GU_N * 2;      // 1,073,741,824 (1.00 GiB)
pub const RR_DN_NZ_F16_BYTES: usize = NUM_EXPERTS * DN_K * DN_N * 2;      //   536,870,912 (0.50 GiB)
pub const RR_NZ_OFF_GU_W: usize = 0;
pub const RR_NZ_OFF_DN_W: usize = RR_NZ_OFF_GU_W + RR_GU_NZ_F16_BYTES;
pub const RR_NZ_SLOT_BYTES: usize = align_up(RR_NZ_OFF_DN_W + RR_DN_NZ_F16_BYTES, ALIGN); // 1.50 GiB

#[derive(Clone, Copy)]
pub struct ArenaSlice {
    pub ptr: *mut u8,
    pub size: usize,
}
unsafe impl Send for ArenaSlice {}
unsafe impl Sync for ArenaSlice {}

impl ArenaSlice {
    #[inline]
    pub fn sub(&self, off: usize) -> *mut std::ffi::c_void {
        unsafe { self.ptr.add(off) as *mut std::ffi::c_void }
    }
}

pub struct StaticHbmArena {
    _buf: HbmBuf,
    base: *mut u8,
    cap: usize,
    cursor: usize,
}
unsafe impl Send for StaticHbmArena {}
unsafe impl Sync for StaticHbmArena {}

impl StaticHbmArena {
    pub fn new(total_bytes: usize) -> Result<Self, String> {
        let cap = align_up(total_bytes, 2 * 1024 * 1024);
        let buf = HbmBuf::alloc(cap)?;
        let base = buf.ptr;
        Ok(Self { _buf: buf, base, cap, cursor: 0 })
    }

    pub fn alloc(&mut self, bytes: usize) -> Result<ArenaSlice, String> {
        let off = align_up(self.cursor, ALIGN);
        let end = off.checked_add(bytes).ok_or("arena overflow")?;
        if end > self.cap {
            return Err(format!(
                "StaticHbmArena OOM: requested {} B (cursor {} + {} > cap {})",
                bytes, off, bytes, self.cap
            ));
        }
        self.cursor = end;
        Ok(ArenaSlice { ptr: unsafe { self.base.add(off) }, size: bytes })
    }

    pub fn used_bytes(&self) -> usize { self.cursor }
    pub fn cap_bytes(&self) -> usize { self.cap }
}
