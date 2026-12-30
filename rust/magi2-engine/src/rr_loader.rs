//! Parallel zero-copy NUMA-local safetensors loader for RedRoman W4A16 (magi2-int4.s4-g64-v1).
//! Reads magi2_int4.json + experts-*.safetensors directly without CPU int4pack repacking,
//! assembling contiguous 408 MiB Head Slabs (q + fp16 scale) into HBM Arena or NUMA-pinned host RAM.

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::{self, File};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::acl::{aclrtMemcpy, PinnedHostBuf, ACL_MEMCPY_HOST_TO_DEVICE};
use crate::arena::*;
use crate::numa;

const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;
const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
}

pub(crate) struct MmapFile {
    ptr: *const u8,
    len: usize,
}
unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    pub(crate) fn open(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("open {:?}: {}", path, e))?;
        let len = f.metadata().map_err(|e| e.to_string())?.len() as usize;
        let p = unsafe { mmap(ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, f.as_raw_fd(), 0) };
        if p == MAP_FAILED {
            return Err(format!("mmap failed for {:?}", path));
        }
        Ok(Self { ptr: p as *const u8, len })
    }
    #[inline]
    pub(crate) fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}
impl Drop for MmapFile {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { munmap(self.ptr as *mut c_void, self.len); }
        }
    }
}

/// Parse tensor `data_offsets: [start, end]` from a safetensors binary header.
pub(crate) fn parse_safetensors_offsets(data: &[u8]) -> Result<(usize, HashMap<String, (usize, usize)>), String> {
    if data.len() < 8 {
        return Err("safetensors file too short".into());
    }
    let hlen = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
    let hdr = std::str::from_utf8(&data[8..8 + hlen]).map_err(|e| e.to_string())?;
    let data_base = 8 + hlen;
    let mut out = HashMap::new();
    let hb = hdr.as_bytes();
    let mut i = 0usize;
    while i < hb.len() {
        if let Some(pos) = hdr[i..].find("\"data_offsets\"") {
            let abs = i + pos;
            let prefix = &hdr[..abs];
            if let Some(ob) = prefix.rfind('{') {
                let before_brace = &hdr[..ob];
                if let Some(q2) = before_brace.rfind('"') {
                    if let Some(q1) = before_brace[..q2].rfind('"') {
                        let key = &before_brace[q1 + 1..q2];
                        let after = &hdr[abs + 14..];
                        if let (Some(lb), Some(rb)) = (after.find('['), after.find(']')) {
                            let nums = &after[lb + 1..rb];
                            if let Some((a, b)) = nums.split_once(',') {
                                if let (Ok(s), Ok(e)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
                                    out.insert(key.to_string(), (s, e));
                                }
                            }
                        }
                    }
                }
            }
            i = abs + 14;
        } else {
            break;
        }
    }
    Ok((data_base, out))
}

#[derive(Clone, Copy)]
pub enum HeadLocation {
    Hbm(ArenaSlice),
    HostPinned(*mut u8),
}
unsafe impl Send for HeadLocation {}
unsafe impl Sync for HeadLocation {}

pub struct LoadedMoEWeights {
    pub heads: Vec<HeadLocation>,
    pub host_slabs: Vec<PinnedHostBuf>,
    pub hbm_count: usize,
    pub host_count: usize,
    pub load_secs: f64,
}

#[derive(Clone)]
struct BankPart {
    start: usize,
    end: usize,
    file: String,
}

/// Exact IEEE-754 binary32 -> binary16 conversion with round-to-nearest-even (matches PyTorch .half()).
#[inline]
fn f32_to_f16_rne(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 255 {
        if frac == 0 {
            return sign | 0x7C00; // Inf
        }
        return sign | 0x7E00 | ((frac >> 13) as u16); // NaN
    }
    let exp16 = exp - 127 + 15;
    if exp16 >= 31 {
        return sign | 0x7C00; // Overflow -> Inf
    }
    if exp16 <= 0 {
        if exp16 < -10 {
            return sign; // Underflow -> 0
        }
        // Subnormal binary16
        let mant = frac | 0x0080_0000;
        let shift = (14 - exp16) as u32;
        let mut half_mant = mant >> shift;
        let rem_mask = (1u32 << shift) - 1;
        let rem = mant & rem_mask;
        let halfway = 1u32 << (shift - 1);
        if rem > halfway || (rem == halfway && (half_mant & 1) != 0) {
            half_mant += 1;
        }
        return sign | (half_mant as u16);
    }
    let mut half_bits = (sign as u32) | ((exp16 as u32) << 10) | (frac >> 13);
    let rem = frac & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (half_bits & 1) != 0) {
        half_bits += 1;
    }
    half_bits as u16
}

/// Convert BF16 byte slice to exact IEEE-754 FP16 byte slice.
fn copy_bf16_to_fp16(dst: &mut [u8], src_bf16: &[u8]) {
    debug_assert_eq!(dst.len(), src_bf16.len());
    let n = dst.len() / 2;
    for i in 0..n {
        let bf = u16::from_le_bytes([src_bf16[2 * i], src_bf16[2 * i + 1]]);
        let f = f32::from_bits((bf as u32) << 16);
        let h = f32_to_f16_rne(f).to_le_bytes();
        dst[2 * i] = h[0];
        dst[2 * i + 1] = h[1];
    }
}

/// Minimal zero-dep parser for `banks[key].parts` in `magi2_int4.json`.
fn parse_rr_manifest_banks(json: &str) -> Result<HashMap<String, Vec<BankPart>>, String> {
    let mut banks = HashMap::new();
    let banks_pos = json.find("\"banks\"").ok_or("missing \"banks\" in magi2_int4.json")?;
    let after_banks = &json[banks_pos + 7..];
    let ob = after_banks.find('{').ok_or("missing { after \"banks\"")?;
    let s = &after_banks[ob + 1..];
    let bytes = s.as_bytes();
    let mut i = 0usize;

    let skip_ws = |b: &[u8], mut p: usize| -> usize {
        while p < b.len() && b[p].is_ascii_whitespace() { p += 1; }
        p
    };
    let read_str = |b: &[u8], mut p: usize| -> Option<(String, usize)> {
        p = skip_ws(b, p);
        if p >= b.len() || b[p] != b'"' { return None; }
        p += 1;
        let start = p;
        while p < b.len() && b[p] != b'"' { p += 1; }
        if p >= b.len() { return None; }
        Some((std::str::from_utf8(&b[start..p]).ok()?.to_string(), p + 1))
    };
    let read_usize = |b: &[u8], mut p: usize| -> Option<(usize, usize)> {
        p = skip_ws(b, p);
        let start = p;
        while p < b.len() && b[p].is_ascii_digit() { p += 1; }
        if p == start { return None; }
        let v = std::str::from_utf8(&b[start..p]).ok()?.parse::<usize>().ok()?;
        Some((v, p))
    };

    loop {
        i = skip_ws(bytes, i);
        if i >= bytes.len() || bytes[i] == b'}' { break; }
        if bytes[i] == b',' { i += 1; continue; }
        let Some((bank_key, p1)) = read_str(bytes, i) else {
            return Err(format!("malformed bank key near offset {}", i));
        };
        // Find matching `{ ... }` for this bank entry
        let mut p = skip_ws(bytes, p1);
        if p >= bytes.len() || bytes[p] != b':' { return Err("expected : after bank key".into()); }
        p = skip_ws(bytes, p + 1);
        if p >= bytes.len() || bytes[p] != b'{' { return Err("expected { for bank object".into()); }
        let obj_start = p;
        let mut depth = 0i32;
        let mut in_str = false;
        while p < bytes.len() {
            let c = bytes[p];
            if c == b'"' { in_str = !in_str; }
            else if !in_str {
                if c == b'{' { depth += 1; }
                else if c == b'}' {
                    depth -= 1;
                    if depth == 0 { p += 1; break; }
                }
            }
            p += 1;
        }
        let obj_str = &s[obj_start..p];
        // Parse `"parts": [ [a, b, "file"], ... ]` inside obj_str
        let parts_pos = obj_str.find("\"parts\"").ok_or_else(|| format!("missing parts for {}", bank_key))?;
        let after_parts = &obj_str[parts_pos + 7..];
        let lb = after_parts.find('[').ok_or("missing [ after parts")?;
        let pb = after_parts[lb + 1..].as_bytes();
        let mut q = 0usize;
        let mut parts = Vec::new();
        loop {
            q = skip_ws(pb, q);
            if q >= pb.len() || pb[q] == b']' { break; }
            if pb[q] == b',' { q += 1; continue; }
            if pb[q] != b'[' { return Err(format!("expected [ in parts for {}", bank_key)); }
            q += 1;
            let (a, q1) = read_usize(pb, q).ok_or("bad part start")?;
            q = skip_ws(pb, q1);
            if q < pb.len() && pb[q] == b',' { q += 1; }
            let (b, q2) = read_usize(pb, q).ok_or("bad part end")?;
            q = skip_ws(pb, q2);
            if q < pb.len() && pb[q] == b',' { q += 1; }
            let (file, q3) = read_str(pb, q).ok_or("bad part filename")?;
            q = skip_ws(pb, q3);
            if q >= pb.len() || pb[q] != b']' { return Err("expected ] closing part tuple".into()); }
            q += 1;
            parts.push(BankPart { start: a, end: b, file });
        }
        banks.insert(bank_key, parts);
        i = p;
    }
    Ok(banks)
}

fn fill_bank_into_slab(
    ckpt_dir: &Path,
    parts: &[BankPart],
    global_head: usize,
    q_row_bytes: usize,
    s_row_bytes: usize,
    dst_q: &mut [u8],
    dst_s: &mut [u8],
) -> Result<(), String> {
    let first = global_head * NUM_EXPERTS;
    let last = first + NUM_EXPERTS;
    let mut covered = 0usize;
    for part in parts {
        let lo = part.start.max(first);
        let hi = part.end.min(last);
        if lo >= hi { continue; }
        let shard_path = ckpt_dir.join(&part.file);
        let mmap = MmapFile::open(&shard_path)?;
        let data = mmap.as_slice();
        let (base, offsets) = parse_safetensors_offsets(data)?;
        let &(q_s, q_e) = offsets.get("q").ok_or_else(|| format!("missing q in {:?}", shard_path))?;
        let &(s_s, s_e) = offsets.get("scale").ok_or_else(|| format!("missing scale in {:?}", shard_path))?;

        let cnt = hi - lo;
        let src_row0 = lo - part.start;
        let dst_row0 = lo - first;

        let q_src0 = base + q_s + src_row0 * q_row_bytes;
        let q_len = cnt * q_row_bytes;
        if q_src0 + q_len > base + q_e {
            return Err(format!("q slice out of bounds in {:?}", shard_path));
        }
        dst_q[dst_row0 * q_row_bytes .. (dst_row0 + cnt) * q_row_bytes]
            .copy_from_slice(&data[q_src0 .. q_src0 + q_len]);

        let s_src0 = base + s_s + src_row0 * s_row_bytes;
        let s_len = cnt * s_row_bytes;
        if s_src0 + s_len > base + s_e {
            return Err(format!("scale slice out of bounds in {:?}", shard_path));
        }
        copy_bf16_to_fp16(
            &mut dst_s[dst_row0 * s_row_bytes .. (dst_row0 + cnt) * s_row_bytes],
            &data[s_src0 .. s_src0 + s_len],
        );
        covered += cnt;
    }
    if covered != NUM_EXPERTS {
        return Err(format!("incomplete head {} (got {} / {} experts)", global_head, covered, NUM_EXPERTS));
    }
    Ok(())
}

/// Parallel NUMA-local RedRoman W4A16 loader with Bresenham-interleaved HBM residency!
pub fn load_rr_moe_weights(
    ckpt_dir: &str,
    head_start: usize,
    local_heads: usize,
    max_heads: usize,
    hbm_head_cap: usize,
    arena: &mut StaticHbmArena,
    numa_info: &numa::NumaInfo,
    num_threads: usize,
) -> Result<LoadedMoEWeights, String> {
    let t0 = Instant::now();
    let root = PathBuf::from(ckpt_dir);
    let manifest_str = fs::read_to_string(root.join("magi2_int4.json"))
        .map_err(|e| format!("read magi2_int4.json in {}: {}", ckpt_dir, e))?;
    if !manifest_str.contains("\"magi2-int4.s4-g64-v1\"") {
        return Err(format!("{}: expected magi2-int4.s4-g64-v1 format", ckpt_dir));
    }
    let banks = parse_rr_manifest_banks(&manifest_str)?;

    // Build ordered list of (layer, local_head) tasks: 36 MoE layers = 2..38, 16 heads/layer
    let mut head_tasks: Vec<(usize, usize)> = Vec::new();
    'outer: for layer in 2usize..38usize {
        for h in head_start..(head_start + local_heads).min(16) {
            head_tasks.push((layer, h));
            if head_tasks.len() >= max_heads {
                break 'outer;
            }
        }
    }
    let total_heads = head_tasks.len();
    let hbm_count = hbm_head_cap.min(total_heads);
    let host_count = total_heads - hbm_count;

    // Bresenham uniform interleaving of HBM-resident vs NUMA-pinned host heads!
    let mut is_hbm = vec![false; total_heads];
    if hbm_count > 0 {
        if hbm_count == total_heads {
            is_hbm.fill(true);
        } else {
            let mut placed = 0usize;
            for i in 0..total_heads {
                let target = ((i + 1) * hbm_count) / total_heads;
                if target > placed {
                    is_hbm[i] = true;
                    placed += 1;
                }
            }
        }
    }

    let mut heads: Vec<HeadLocation> = Vec::with_capacity(total_heads);
    let mut host_slabs: Vec<PinnedHostBuf> = Vec::with_capacity(host_count);
    let mut host_ptrs: Vec<(usize, usize)> = Vec::with_capacity(host_count);
    let mut hbm_slices: Vec<(usize, ArenaSlice)> = Vec::with_capacity(hbm_count);

    for i in 0..total_heads {
        if is_hbm[i] {
            let sl = arena.alloc(RR_HEAD_SLAB_BYTES)?;
            heads.push(HeadLocation::Hbm(sl));
            hbm_slices.push((i, sl));
        } else {
            let slab = PinnedHostBuf::alloc_on_numa(RR_HEAD_SLAB_BYTES, numa_info.numa_node)?;
            let p = slab.ptr;
            heads.push(HeadLocation::HostPinned(p));
            host_ptrs.push((i, p as usize));
            host_slabs.push(slab);
        }
    }

    // Parallel fill of NUMA-pinned host slabs
    let n_thr = num_threads.max(1).min(host_ptrs.len().max(1));
    if !host_ptrs.is_empty() {
        let next_idx = AtomicUsize::new(0);
        let err_slot = std::sync::Mutex::new(None::<String>);
        let cpus = &numa_info.cpu_list;
        let numa_node = numa_info.numa_node;

        std::thread::scope(|s| {
            for _ in 0..n_thr {
                s.spawn(|| {
                    numa::pin_thread_to_cpus(cpus);
                    numa::set_thread_mempolicy_bind(numa_node);
                    loop {
                        let k = next_idx.fetch_add(1, Ordering::Relaxed);
                        if k >= host_ptrs.len() { break; }
                        let (head_ord, dst_addr) = host_ptrs[k];
                        let (layer, gh) = head_tasks[head_ord];
                        let dst = unsafe { std::slice::from_raw_parts_mut(dst_addr as *mut u8, RR_HEAD_SLAB_BYTES) };
                        let gu_key = format!("block.layers.{}.mlp.moe_mlp.W_gate_up", layer);
                        let dn_key = format!("block.layers.{}.mlp.moe_mlp.W_down", layer);
                        let res = (|| -> Result<(), String> {
                            let gu_parts = banks.get(&gu_key).ok_or_else(|| format!("missing {}", gu_key))?;
                            let dn_parts = banks.get(&dn_key).ok_or_else(|| format!("missing {}", dn_key))?;
                            let (gu_q_sl, rest1) = dst.split_at_mut(RR_GU_Q_BYTES);
                            let (gu_s_sl, rest2) = rest1.split_at_mut(RR_GU_S_BYTES);
                            let (dn_q_sl, rest3) = rest2.split_at_mut(RR_DN_Q_BYTES);
                            let dn_s_sl = &mut rest3[..RR_DN_S_BYTES];
                            fill_bank_into_slab(
                                &root, gu_parts, gh,
                                (GU_K / 64) * GU_N * 32, (GU_K / 64) * GU_N * 2,
                                gu_q_sl, gu_s_sl,
                            )?;
                            fill_bank_into_slab(
                                &root, dn_parts, gh,
                                (DN_K / 64) * DN_N * 32, (DN_K / 64) * DN_N * 2,
                                dn_q_sl, dn_s_sl,
                            )?;
                            Ok(())
                        })();
                        if let Err(e) = res {
                            let mut guard = err_slot.lock().unwrap();
                            if guard.is_none() { *guard = Some(e); }
                            break;
                        }
                    }
                    numa::reset_thread_mempolicy();
                });
            }
        });
        if let Some(e) = err_slot.into_inner().unwrap() {
            return Err(e);
        }
    }

    // Parallel assembly + fast H2D upload for HBM-resident heads using a small batch of pinned staging slabs!
    if !hbm_slices.is_empty() {
        let batch_n = num_threads.max(1).min(8).min(hbm_slices.len());
        let mut stage_bufs = Vec::with_capacity(batch_n);
        for _ in 0..batch_n {
            stage_bufs.push(PinnedHostBuf::alloc_on_numa(RR_HEAD_SLAB_BYTES, numa_info.numa_node)?);
        }
        let stage_addrs: Vec<usize> = stage_bufs.iter().map(|b| b.ptr as usize).collect();
        let cpus = &numa_info.cpu_list;
        let numa_node = numa_info.numa_node;

        for chunk in hbm_slices.chunks(batch_n) {
            let err_slot = std::sync::Mutex::new(None::<String>);
            std::thread::scope(|s| {
                for (bi, &(head_ord, _)) in chunk.iter().enumerate() {
                    let dst_addr = stage_addrs[bi];
                    let (layer, gh) = head_tasks[head_ord];
                    let banks_ref = &banks;
                    let root_ref = &root;
                    let err_ref = &err_slot;
                    s.spawn(move || {
                        numa::pin_thread_to_cpus(cpus);
                        numa::set_thread_mempolicy_bind(numa_node);
                        let dst = unsafe { std::slice::from_raw_parts_mut(dst_addr as *mut u8, RR_HEAD_SLAB_BYTES) };
                        let gu_key = format!("block.layers.{}.mlp.moe_mlp.W_gate_up", layer);
                        let dn_key = format!("block.layers.{}.mlp.moe_mlp.W_down", layer);
                        let res = (|| -> Result<(), String> {
                            let gu_parts = banks_ref.get(&gu_key).ok_or_else(|| format!("missing {}", gu_key))?;
                            let dn_parts = banks_ref.get(&dn_key).ok_or_else(|| format!("missing {}", dn_key))?;
                            let (gu_q_sl, rest1) = dst.split_at_mut(RR_GU_Q_BYTES);
                            let (gu_s_sl, rest2) = rest1.split_at_mut(RR_GU_S_BYTES);
                            let (dn_q_sl, rest3) = rest2.split_at_mut(RR_DN_Q_BYTES);
                            let dn_s_sl = &mut rest3[..RR_DN_S_BYTES];
                            fill_bank_into_slab(
                                root_ref, gu_parts, gh,
                                (GU_K / 64) * GU_N * 32, (GU_K / 64) * GU_N * 2,
                                gu_q_sl, gu_s_sl,
                            )?;
                            fill_bank_into_slab(
                                root_ref, dn_parts, gh,
                                (DN_K / 64) * DN_N * 32, (DN_K / 64) * DN_N * 2,
                                dn_q_sl, dn_s_sl,
                            )?;
                            Ok(())
                        })();
                        if let Err(e) = res {
                            let mut guard = err_ref.lock().unwrap();
                            if guard.is_none() { *guard = Some(e); }
                        }
                        numa::reset_thread_mempolicy();
                    });
                }
            });
            if let Some(e) = err_slot.into_inner().unwrap() {
                return Err(e);
            }
            for (bi, &(_, dst_slice)) in chunk.iter().enumerate() {
                let rc = unsafe {
                    aclrtMemcpy(
                        dst_slice.ptr as *mut c_void,
                        RR_HEAD_SLAB_BYTES,
                        stage_addrs[bi] as *const c_void,
                        RR_HEAD_SLAB_BYTES,
                        ACL_MEMCPY_HOST_TO_DEVICE,
                    )
                };
                if rc != 0 {
                    return Err(format!("ACL error {} uploading RedRoman HBM head", rc));
                }
            }
        }
    }

    let _ = ptr::null::<u8>();
    Ok(LoadedMoEWeights {
        heads,
        host_slabs,
        hbm_count,
        host_count,
        load_secs: t0.elapsed().as_secs_f64(),
    })
}
