//! Zero-dependency mmap SafeTensors reader + mxfp4_manifest.json parser.

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::Path;

const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;
const MAP_FAILED: *mut u8 = usize::MAX as *mut u8;

extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> i32;
}

pub struct MmapFile {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    pub fn open(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("open {:?}: {}", path, e))?;
        let len = f.metadata().map_err(|e| format!("meta {:?}: {}", path, e))?.len() as usize;
        if len < 8 {
            return Err(format!("file {:?} too small ({})", path, len));
        }
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, f.as_raw_fd(), 0) };
        if ptr == MAP_FAILED {
            return Err(format!("mmap {:?} failed", path));
        }
        Ok(Self { ptr, len })
    }

    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.ptr != MAP_FAILED {
            unsafe { munmap(self.ptr, self.len); }
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorSpan {
    pub start: usize,
    pub end: usize,
}

pub struct SafeTensorsView {
    mmap: MmapFile,
    data_offset: usize,
    pub spans: HashMap<String, TensorSpan>,
}

impl SafeTensorsView {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mmap = MmapFile::open(path)?;
        let bytes = mmap.as_bytes();
        let hdr_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        if 8 + hdr_len > bytes.len() {
            return Err(format!("corrupt safetensors header in {:?}", path));
        }
        let hdr = std::str::from_utf8(&bytes[8..8 + hdr_len])
            .map_err(|e| format!("utf8 header {:?}: {}", path, e))?;
        let spans = parse_st_header(hdr)?;
        Ok(Self { mmap, data_offset: 8 + hdr_len, spans })
    }

    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let sp = self.spans.get(name)?;
        let bytes = self.mmap.as_bytes();
        Some(&bytes[self.data_offset + sp.start .. self.data_offset + sp.end])
    }
}

/// Minimal parser for SafeTensors JSON header extracting `"name": { ..., "data_offsets": [s, e] }`.
fn parse_st_header(hdr: &str) -> Result<HashMap<String, TensorSpan>, String> {
    let mut out = HashMap::new();
    let b = hdr.as_bytes();
    let mut i = 0;
    while i < b.len() {
        // Find top-level tensor key quotes followed by `:` and `{`
        if b[i] == b'"' {
            let ks = i + 1;
            let mut ke = ks;
            while ke < b.len() && b[ke] != b'"' {
                if b[ke] == b'\\' { ke += 1; }
                ke += 1;
            }
            let key = &hdr[ks..ke];
            let mut j = ke + 1;
            while j < b.len() && b[j].is_ascii_whitespace() { j += 1; }
            if j < b.len() && b[j] == b':' {
                j += 1;
                while j < b.len() && b[j].is_ascii_whitespace() { j += 1; }
                if j < b.len() && b[j] == b'{' {
                    // Find matching `}`
                    let mut depth = 1i32;
                    let obj_s = j;
                    j += 1;
                    let mut in_str = false;
                    while j < b.len() && depth > 0 {
                        if b[j] == b'\\' && in_str { j += 2; continue; }
                        if b[j] == b'"' { in_str = !in_str; }
                        else if !in_str {
                            if b[j] == b'{' { depth += 1; }
                            else if b[j] == b'}' { depth -= 1; }
                        }
                        j += 1;
                    }
                    let obj = &hdr[obj_s..j];
                    if key != "__metadata__" {
                        if let Some(pos) = obj.find("\"data_offsets\"") {
                            let rest = &obj[pos..];
                            if let (Some(lb), Some(rb)) = (rest.find('['), rest.find(']')) {
                                let inner = &rest[lb + 1..rb];
                                let mut parts = inner.split(',');
                                if let (Some(s0), Some(s1)) = (parts.next(), parts.next()) {
                                    if let (Ok(st), Ok(en)) = (s0.trim().parse::<usize>(), s1.trim().parse::<usize>()) {
                                        out.insert(key.to_string(), TensorSpan { start: st, end: en });
                                    }
                                }
                            }
                        }
                    }
                    i = j;
                    continue;
                }
            }
            i = ke + 1;
        } else {
            i += 1;
        }
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct HeadFiles {
    pub layer_idx: usize,
    pub global_head: usize,
    pub local_head: usize,
    pub gu_file: String,
    pub dn_file: String,
}

/// Parse `mxfp4_manifest.json` and return ordered list of HeadFiles for [head_start .. head_start + local_heads).
pub fn parse_mxfp4_manifest(
    ckpt_dir: &Path,
    head_start: usize,
    local_heads: usize,
    num_experts: usize,
) -> Result<Vec<HeadFiles>, String> {
    let text = std::fs::read_to_string(ckpt_dir.join("mxfp4_manifest.json"))
        .map_err(|e| format!("read mxfp4_manifest.json: {}", e))?;

    // Map (layer_idx, is_down, expert_start) -> filename
    let mut gu_map: HashMap<(usize, usize), String> = HashMap::new();
    let mut dn_map: HashMap<(usize, usize), String> = HashMap::new();

    let mut pos = 0usize;
    let needle = "\"block.layers.";
    while let Some(rel) = text[pos..].find(needle) {
        let ks = pos + rel + 1;
        let ke = match text[ks..].find('"') {
            Some(off) => ks + off,
            None => break,
        };
        let key = &text[ks..ke];
        // Parse layer_idx & attr
        let parts: Vec<&str> = key.split('.').collect();
        if parts.len() >= 6 && parts[0] == "block" && parts[1] == "layers" {
            if let Ok(layer_idx) = parts[2].parse::<usize>() {
                let is_dn = parts[5] == "W_down";
                let is_gu = parts[5] == "W_gate_up";
                if is_dn || is_gu {
                    // Find `"parts": [` and its closing `]` (depth 2)
                    if let Some(p_off) = text[ke..].find("\"parts\"") {
                        let ps = ke + p_off;
                        if let Some(lb) = text[ps..].find('[') {
                            let mut j = ps + lb;
                            let bytes = text.as_bytes();
                            let mut depth = 0i32;
                            let start_arr = j;
                            while j < bytes.len() {
                                if bytes[j] == b'[' { depth += 1; }
                                else if bytes[j] == b']' {
                                    depth -= 1;
                                    if depth == 0 { j += 1; break; }
                                }
                                j += 1;
                            }
                            let arr_str = &text[start_arr..j];
                            // Extract each [e_start, e_stop, "file.safetensors"]
                            let mut ap = 1usize;
                            while let Some(s_off) = arr_str[ap..].find('[') {
                                let es = ap + s_off + 1;
                                let ee = match arr_str[es..].find(']') {
                                    Some(o) => es + o,
                                    None => break,
                                };
                                let item = &arr_str[es..ee];
                                let toks: Vec<&str> = item.split(',').collect();
                                if toks.len() == 3 {
                                    if let Ok(e0) = toks[0].trim().parse::<usize>() {
                                        let fname = toks[2].trim().trim_matches('"').to_string();
                                        if is_dn {
                                            dn_map.insert((layer_idx, e0), fname);
                                        } else {
                                            gu_map.insert((layer_idx, e0), fname);
                                        }
                                    }
                                }
                                ap = ee + 1;
                            }
                            pos = j;
                            continue;
                        }
                    }
                }
            }
        }
        pos = ke + 1;
    }

    let mut layers: Vec<usize> = gu_map.keys().map(|(l, _)| *l).collect();
    layers.sort_unstable();
    layers.dedup();
    if layers.is_empty() {
        return Err("No MXFP4 banks found in mxfp4_manifest.json".into());
    }

    let mut heads = Vec::with_capacity(layers.len() * local_heads);
    for l in layers {
        for lh in 0..local_heads {
            let gh = head_start + lh;
            let e0 = gh * num_experts;
            let gu_file = gu_map.get(&(l, e0))
                .ok_or_else(|| format!("Missing W_gate_up for layer {} head {} (e0={})", l, gh, e0))?
                .clone();
            let dn_file = dn_map.get(&(l, e0))
                .ok_or_else(|| format!("Missing W_down for layer {} head {} (e0={})", l, gh, e0))?
                .clone();
            heads.push(HeadFiles { layer_idx: l, global_head: gh, local_head: lh, gu_file, dn_file });
        }
    }
    Ok(heads)
}
