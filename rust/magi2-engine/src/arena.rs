//! Deterministic Static HBM Arena & Contiguous Packed-Head / Direct-NZ Slot Layouts.
//! Eliminates all runtime HBM fragmentation and packs each MoE head into a SINGLE contiguous
//! 436.5 MiB DMA slab so PCIe Gen4 x16 transfers run in 1 SDMA op instead of 6!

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

pub const GU_Q_BYTES: usize = NUM_EXPERTS * GU_N * (GU_K / 2);     // 268,435,456 (256 MiB)
pub const GU_SREL_BYTES: usize = NUM_EXPERTS * GU_N * (GU_K / 16); //  33,554,432 ( 32 MiB)
pub const GU_SCH_BYTES: usize = NUM_EXPERTS * GU_N * 2;            //   4,194,304 (  4 MiB, f32)
pub const DN_Q_BYTES: usize = NUM_EXPERTS * DN_N * (DN_K / 2);     // 134,217,728 (128 MiB)
pub const DN_SREL_BYTES: usize = NUM_EXPERTS * DN_N * (DN_K / 16); //  16,777,216 ( 16 MiB)
pub const DN_SCH_BYTES: usize = NUM_EXPERTS * DN_N * 2;            //     524,288 (0.5 MiB, f32)
pub const CB_BYTES: usize = 16 * 4;                                //          64 B (16 f32)

// Contiguous 512B-aligned packed W4A8 head slab layout (single 436.501 MiB DMA!)
pub const OFF_GU_Q: usize = 0;
pub const OFF_GU_SREL: usize = OFF_GU_Q + GU_Q_BYTES;
pub const OFF_GU_SCH: usize = OFF_GU_SREL + GU_SREL_BYTES;
pub const OFF_DN_Q: usize = OFF_GU_SCH + GU_SCH_BYTES;
pub const OFF_DN_SREL: usize = OFF_DN_Q + DN_Q_BYTES;
pub const OFF_DN_SCH: usize = OFF_DN_SREL + DN_SREL_BYTES;
pub const OFF_GU_CB: usize = OFF_DN_SCH + DN_SCH_BYTES;
pub const OFF_DN_CB: usize = OFF_GU_CB + ALIGN;
pub const HEAD_SLAB_BYTES: usize = align_up(OFF_DN_CB + ALIGN, ALIGN); // 457,704,448 B (~436.501 MiB)

// Unpacked FRACTAL_NZ INT8 slot layout (~772.5 MiB)
pub const GU_NZ_BYTES: usize = NUM_EXPERTS * GU_K * GU_N;          // 536,870,912 (512 MiB)
pub const DN_NZ_BYTES: usize = NUM_EXPERTS * DN_K * DN_N;          // 268,435,456 (256 MiB)
pub const NZ_OFF_GU_W: usize = 0;
pub const NZ_OFF_GU_S: usize = NZ_OFF_GU_W + GU_NZ_BYTES;
pub const NZ_OFF_DN_W: usize = NZ_OFF_GU_S + GU_SCH_BYTES;
pub const NZ_OFF_DN_S: usize = NZ_OFF_DN_W + DN_NZ_BYTES;
pub const NZ_SLOT_BYTES: usize = align_up(NZ_OFF_DN_S + DN_SCH_BYTES, ALIGN); // 810,024,960 B (~772.5 MiB)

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
