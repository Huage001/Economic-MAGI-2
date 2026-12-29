//! Ultra-fast parallel zero-copy safetensors loader (zero external crates!).
//! Mmaps MAGI-2-W4A8-ConvRot shards across Kunpeng-920 cores on the NPU's local NUMA node,
//! assembling contiguous 436.5 MiB Head Slabs directly into NUMA-pinned host RAM or HBM Arena.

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

struct MmapFile {
    ptr: *const u8,
    len: usize,
}
unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    fn open(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("open {:?}: {}", path, e))?;
        let len = f.metadata().map_err(|e| e.to_string())?.len() as usize;
        let p = unsafe { mmap(ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, f.as_raw_fd(), 0) };
        if p == MAP_FAILED {
            return Err(format!("mmap failed for {:?}", path));
        }
        Ok(Self { ptr: p as *const u8, len })
    }
    #[inline]
    fn as_slice(&self) -> &[u8] {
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

/// Exact 256-entry FP8 E4M3FN byte -> FP32 lookup table (matches PyTorch float8_e4m3fn + NaN->0).
pub fn build_fp8_e4m3fn_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    for b in 0u32..256u32 {
        let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = (b >> 3) & 0x0F;
        let man = b & 0x07;
        let val = if exp == 15 && man == 7 {
            0.0f32 // NaN -> 0
        } else if exp == 0 {
            sign * (man as f32 / 8.0f32) * 2.0f32.powi(-6)
        } else {
            sign * (1.0f32 + man as f32 / 8.0f32) * 2.0f32.powi((exp as i32) - 7)
        };
        lut[b as usize] = val;
    }
    lut
}

/// Parse `"weight_map": { "key": "shard.safetensors", ... }` from model.safetensors.index.json.
fn parse_weight_map(json: &str) -> Result<HashMap<String, String>, String> {
    let mut map = HashMap::new();
    let idx = json.find("\"weight_map\"").ok_or("missing weight_map in index json")?;
    let rest = &json[idx..];
    let brace = rest.find('{').ok_or("missing { after weight_map")?;
    let bytes = rest[brace + 1..].as_bytes();
    let mut i = 0usize;
    let parse_str = |b: &[u8], mut p: usize| -> Option<(String, usize)> {
        while p < b.len() && b[p] != b'"' {
            if b[p] == b'}' { return None; }
            p += 1;
        }
        if p >= b.len() { return None; }
        p += 1;
        let start = p;
        while p < b.len() && b[p] != b'"' { p += 1; }
        let s = std::str::from_utf8(&b[start..p]).ok()?.to_string();
        Some((s, p + 1))
    };
    while i < bytes.len() {
        let Some((k, p1)) = parse_str(bytes, i) else { break; };
        let Some((v, p2)) = parse_str(bytes, p1) else { break; };
        map.insert(k, v);
        i = p2;
    }
    Ok(map)
}

/// Parse tensor `data_offsets: [start, end]` from a safetensors binary header.
fn parse_safetensors_offsets(data: &[u8]) -> Result<(usize, HashMap<String, (usize, usize)>), String> {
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
        // Find `"data_offsets"`
        if let Some(pos) = hdr[i..].find("\"data_offsets\"") {
            let abs = i + pos;
            // Walk backwards to find enclosing key `"tensor_name":{`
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
    HostPinned(*mut u8), // points to HEAD_SLAB_BYTES inside a PinnedHostBuf
}
unsafe impl Send for HeadLocation {}
unsafe impl Sync for HeadLocation {}

pub struct LoadedMoEWeights {
    pub heads: Vec<HeadLocation>,
    pub host_slabs: Vec<PinnedHostBuf>, // keeps pinned host memory alive
    pub hbm_count: usize,
    pub host_count: usize,
    pub load_secs: f64,
}

/// Load real MAGI-2-W4A8-ConvRot MoE heads (layers 2..37, 16 heads/layer = 576 heads, or `max_heads`).
/// Places heads `[0..hbm_heads)` directly in StaticHbmArena and `[hbm_heads..total)` in NUMA-pinned host slabs.
pub fn load_w4a8_moe_weights(
    ckpt_dir: &str,
    head_start: usize,
    local_heads: usize,
    max_heads: usize,
    hbm_heads_req: usize,
    arena: &mut StaticHbmArena,
    numa_info: &numa::NumaInfo,
    num_threads: usize,
) -> Result<LoadedMoEWeights, String> {
    let t0 = Instant::now();
    let idx_path = Path::new(ckpt_dir).join("model.safetensors.index.json");
    let idx_str = fs::read_to_string(&idx_path)
        .map_err(|e| format!("read {:?}: {}", idx_path, e))?;
    let wmap = parse_weight_map(&idx_str)?;

    // Discover all MoE layers in sorted order (layers 2..37 -> 36 layers x 16 heads = 576 heads)
    let mut layers: Vec<usize> = Vec::new();
    for l in 0..64 {
        let k = format!("block.layers.{}.mlp.moe_mlp.W_gate_up.weight", l);
        if wmap.contains_key(&k) {
            layers.push(l);
        }
    }
    if layers.is_empty() {
        return Err(format!("No MoE W_gate_up.weight found in {}", ckpt_dir));
    }

    let valid_local = local_heads.min(16usize.saturating_sub(head_start));
    if valid_local == 0 {
        return Err(format!("Invalid head slice head_start={} local_heads={}", head_start, local_heads));
    }
    let total_avail = layers.len() * valid_local;
    let total_heads = max_heads.min(total_avail);
    let hbm_count = hbm_heads_req.min(total_heads);
    let host_count = total_heads - hbm_count;

    // Pre-allocate HBM slices from StaticHbmArena for [0..hbm_count)
    let mut hbm_slices: Vec<ArenaSlice> = Vec::with_capacity(hbm_count);
    for _ in 0..hbm_count {
        hbm_slices.push(arena.alloc(HEAD_SLAB_BYTES)?);
    }

    // Pre-allocate NUMA-local Pinned Host Slabs for [hbm_count..total_heads)
    // Group into 4-head (1.75 GiB) pinned chunks for low TLB pressure & fast aclrtMallocHost
    let mut host_slabs: Vec<PinnedHostBuf> = Vec::new();
    let mut host_ptrs: Vec<*mut u8> = Vec::with_capacity(host_count);
    let chunk_heads = 1usize;
    let mut rem = host_count;
    while rem > 0 {
        let n = rem.min(chunk_heads);
        let buf = PinnedHostBuf::alloc_on_numa(n * HEAD_SLAB_BYTES, numa_info.numa_node)?;
        for i in 0..n {
            host_ptrs.push(unsafe { buf.ptr.add(i * HEAD_SLAB_BYTES) });
        }
        host_slabs.push(buf);
        rem -= n;
    }

    // Bresenham even interleaving: spreads HBM-resident heads evenly across 0..total_heads
    // so PCIe SDMA stays 100% utilized from head 0 to head 575 (no idle PCIe window!).
    let mut is_hbm = vec![false; total_heads];
    if hbm_count > 0 {
        for k in 0..hbm_count {
            let idx = (k * total_heads) / hbm_count;
            is_hbm[idx] = true;
        }
    }

    let ckpt_root = PathBuf::from(ckpt_dir);
    let hbm_staging: Vec<PinnedHostBuf> = (0..hbm_count)
        .map(|_| PinnedHostBuf::alloc_on_numa(HEAD_SLAB_BYTES, numa_info.numa_node))
        .collect::<Result<Vec<_>, _>>()?;

    let mut heads: Vec<HeadLocation> = Vec::with_capacity(total_heads);
    let mut dst_ptrs: Vec<usize> = Vec::with_capacity(total_heads);
    let mut hbm_i = 0usize;
    let mut host_i = 0usize;
    for h in 0..total_heads {
        if is_hbm[h] {
            heads.push(HeadLocation::Hbm(hbm_slices[hbm_i]));
            dst_ptrs.push(hbm_staging[hbm_i].ptr as usize);
            hbm_i += 1;
        } else {
            heads.push(HeadLocation::HostPinned(host_ptrs[host_i]));
            dst_ptrs.push(host_ptrs[host_i] as usize);
            host_i += 1;
        }
    }

    let needed_layers = (total_heads + valid_local - 1) / valid_local;
    let layer_jobs: Vec<(usize, usize, usize)> = (0..needed_layers)
        .map(|li| {
            let l_id = layers[li];
            let h_start = li * valid_local;
            let h_cnt = (total_heads - h_start).min(valid_local);
            (l_id, h_start, h_cnt)
        })
        .collect();

    let next_job = AtomicUsize::new(0);
    let workers = num_threads.max(1).min(layer_jobs.len()).min(24);
    let err_slot: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                if !numa_info.cpu_list.is_empty() {
                    numa::pin_thread_to_cpus(&numa_info.cpu_list);
                }
                loop {
                    let ji = next_job.fetch_add(1, Ordering::Relaxed);
                    if ji >= layer_jobs.len() {
                        break;
                    }
                    let (l_id, h_start, h_cnt) = layer_jobs[ji];
                    let res = fill_layer_slabs(&ckpt_root, &wmap, l_id, head_start, h_start, h_cnt, &dst_ptrs);
                    if let Err(e) = res {
                        let mut g = err_slot.lock().unwrap();
                        if g.is_none() {
                            *g = Some(e);
                        }
                        break;
                    }
                }
            });
        }
    });
    if let Some(e) = err_slot.into_inner().unwrap() {
        return Err(e);
    }

    // Upload HBM-resident heads from NUMA-pinned staging into StaticHbmArena (fast PCIe H2D!)
    for i in 0..hbm_count {
        let rc = unsafe {
            aclrtMemcpy(
                hbm_slices[i].ptr as *mut c_void,
                HEAD_SLAB_BYTES,
                hbm_staging[i].ptr as *const c_void,
                HEAD_SLAB_BYTES,
                ACL_MEMCPY_HOST_TO_DEVICE,
            )
        };
        if rc != 0 {
            return Err(format!("aclrtMemcpy HBM resident head {} failed rc={}", i, rc));
        }
    }
    // `hbm_staging` automatically drops here, freeing temporary host staging RAM!

    let load_secs = t0.elapsed().as_secs_f64();
    Ok(LoadedMoEWeights {
        heads,
        host_slabs,
        hbm_count,
        host_count,
        load_secs,
    })
}


#[inline]
fn copy_f32_to_bf16(src_bytes: &[u8], dst: *mut u8, count: usize) {
    let src_u32 = src_bytes.as_ptr() as *const u32;
    let dst_u16 = dst as *mut u16;
    unsafe {
        for i in 0..count {
            let bits = ptr::read_unaligned(src_u32.add(i));
            let lsb = (bits >> 16) & 1;
            let rounded = bits.wrapping_add(0x7FFF + lsb);
            ptr::write_unaligned(dst_u16.add(i), (rounded >> 16) as u16);
        }
    }
}

fn fill_layer_slabs(
    ckpt_root: &Path,
    wmap: &HashMap<String, String>,
    layer_id: usize,
    head_start: usize,
    h_start: usize,
    h_cnt: usize,
    dst_ptrs: &[usize],
) -> Result<(), String> {
    let prefix = format!("block.layers.{}.mlp.moe_mlp", layer_id);
    let keys = [
        format!("{}.W_gate_up.weight", prefix),
        format!("{}.W_gate_up.weight_s_rel", prefix),
        format!("{}.W_gate_up.weight_s_channel", prefix),
        format!("{}.W_gate_up.weight_codebook", prefix),
        format!("{}.W_down.weight", prefix),
        format!("{}.W_down.weight_s_rel", prefix),
        format!("{}.W_down.weight_s_channel", prefix),
        format!("{}.W_down.weight_codebook", prefix),
    ];

    // Open unique shard files for this layer (usually just 1 shard!)
    let mut shards: HashMap<String, (MmapFile, usize, HashMap<String, (usize, usize)>)> = HashMap::new();
    for k in &keys {
        let fname = wmap.get(k).ok_or_else(|| format!("missing key {}", k))?;
        if !shards.contains_key(fname) {
            let mm = MmapFile::open(&ckpt_root.join(fname))?;
            let (base, offs) = parse_safetensors_offsets(mm.as_slice())?;
            shards.insert(fname.clone(), (mm, base, offs));
        }
    }

    let get_bytes = |k: &str| -> Result<&[u8], String> {
        let fname = wmap.get(k).ok_or_else(|| format!("missing key {}", k))?;
        let (mm, base, offs) = shards.get(fname).unwrap();
        let &(s, e) = offs.get(k).ok_or_else(|| format!("missing offset for {}", k))?;
        Ok(&mm.as_slice()[base + s..base + e])
    };

    let gu_q = get_bytes(&keys[0])?;
    let gu_sr = get_bytes(&keys[1])?;
    let gu_sc = get_bytes(&keys[2])?;
    let gu_cb = get_bytes(&keys[3])?;
    let dn_q = get_bytes(&keys[4])?;
    let dn_sr = get_bytes(&keys[5])?;
    let dn_sc = get_bytes(&keys[6])?;
    let dn_cb = get_bytes(&keys[7])?;

    for h in 0..h_cnt {
        let src_h = head_start + h;
        let dst = dst_ptrs[h_start + h] as *mut u8;
        unsafe {
            ptr::copy_nonoverlapping(gu_q[src_h * GU_Q_BYTES..].as_ptr(), dst.add(OFF_GU_Q), GU_Q_BYTES);
            ptr::copy_nonoverlapping(gu_sr[src_h * GU_SREL_BYTES..].as_ptr(), dst.add(OFF_GU_SREL), GU_SREL_BYTES);
            copy_f32_to_bf16(&gu_sc[src_h * NUM_EXPERTS * GU_N * 4..], dst.add(OFF_GU_SCH), NUM_EXPERTS * GU_N);
            ptr::copy_nonoverlapping(dn_q[src_h * DN_Q_BYTES..].as_ptr(), dst.add(OFF_DN_Q), DN_Q_BYTES);
            ptr::copy_nonoverlapping(dn_sr[src_h * DN_SREL_BYTES..].as_ptr(), dst.add(OFF_DN_SREL), DN_SREL_BYTES);
            copy_f32_to_bf16(&dn_sc[src_h * NUM_EXPERTS * DN_N * 4..], dst.add(OFF_DN_SCH), NUM_EXPERTS * DN_N);
            ptr::copy_nonoverlapping(gu_cb.as_ptr(), dst.add(OFF_GU_CB), CB_BYTES);
            ptr::copy_nonoverlapping(dn_cb.as_ptr(), dst.add(OFF_DN_CB), CB_BYTES);
        }
    }
    Ok(())
}
