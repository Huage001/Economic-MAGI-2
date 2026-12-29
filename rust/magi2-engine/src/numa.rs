//! NPU PCIe NUMA topology detection + Linux aarch64 MPOL_BIND / sched_setaffinity helpers.
//! Ensures pinned host slabs live on the NPU's exact local NUMA node (e.g., NUMA node 6 for NPU 0 on 30533),
//! eliminating cross-socket HCCS/UPI hops during PCIe Gen4 x16 SDMA transfers.

use std::ffi::c_void;
use std::fs;
use std::process::Command;

const SYS_SCHED_SETAFFINITY: i64 = 122; // aarch64
const SYS_MBIND: i64 = 235;             // aarch64
const SYS_SET_MEMPOLICY: i64 = 237;     // aarch64

const MPOL_DEFAULT: i32 = 0;
const MPOL_PREFERRED: i32 = 1;
const MPOL_MF_MOVE: u32 = 1 << 1;

extern "C" {
    fn syscall(num: i64, ...) -> i64;
}

#[derive(Debug, Clone)]
pub struct NumaInfo {
    pub dev_id: i32,
    pub pci_bdf: String,
    pub numa_node: i32,
    pub cpu_list: Vec<usize>,
}

/// Resolve physical NPU index when ASCEND_RT_VISIBLE_DEVICES is set.
pub fn resolve_physical_npu_id(logical_dev: i32) -> i32 {
    if let Ok(vis) = std::env::var("ASCEND_RT_VISIBLE_DEVICES") {
        let ids: Vec<i32> = vis
            .split(',')
            .filter_map(|s| s.trim().parse::<i32>().ok())
            .collect();
        if let Some(&phys) = ids.get(logical_dev as usize) {
            return phys;
        }
    }
    logical_dev
}

fn parse_cpu_list(s: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in s.trim().split(',') {
        if let Some((a, b)) = part.split_once('-') {
            if let (Ok(lo), Ok(hi)) = (a.parse::<usize>(), b.parse::<usize>()) {
                for c in lo..=hi {
                    out.push(c);
                }
            }
        } else if let Ok(c) = part.parse::<usize>() {
            out.push(c);
        }
    }
    out
}

/// Detect the exact PCIe BDF and NUMA node for a logical NPU device id.
pub fn detect_npu_numa(logical_dev: i32) -> NumaInfo {
    let phys_id = resolve_physical_npu_id(logical_dev);
    let mut bdf = String::new();

    if let Ok(out) = Command::new("npu-smi")
        .args(["info", "-t", "board", "-i", &phys_id.to_string(), "-c", "0"])
        .output()
    {
        if out.status.success() {
            let txt = String::from_utf8_lossy(&out.stdout);
            for line in txt.lines() {
                if line.contains("PCIe Bus Info") || line.contains("Bus-Id") {
                    if let Some((_, rhs)) = line.split_once(':') {
                        bdf = rhs.trim().to_ascii_lowercase();
                        break;
                    }
                }
            }
        }
    }
    // Fallback: parse `npu-smi info` table
    if bdf.is_empty() {
        if let Ok(out) = Command::new("npu-smi").arg("info").output() {
            let txt = String::from_utf8_lossy(&out.stdout);
            let mut cur_npu: i32 = -1;
            for line in txt.lines() {
                if line.contains("910B") {
                    let cols: Vec<&str> = line.split('|').collect();
                    if cols.len() >= 2 {
                        if let Some(tok) = cols[1].split_whitespace().next() {
                            if let Ok(id) = tok.parse::<i32>() {
                                cur_npu = id;
                            }
                        }
                    }
                } else if cur_npu == phys_id && line.contains("0000:") {
                    for tok in line.split_whitespace() {
                        if tok.starts_with("0000:") {
                            bdf = tok.to_ascii_lowercase();
                            break;
                        }
                    }
                    if !bdf.is_empty() {
                        break;
                    }
                }
            }
        }
    }

    let mut numa_node = 0i32;
    let mut cpu_list = Vec::new();
    if !bdf.is_empty() {
        let base = format!("/sys/bus/pci/devices/{}", bdf);
        if let Ok(s) = fs::read_to_string(format!("{}/numa_node", base)) {
            if let Ok(n) = s.trim().parse::<i32>() {
                if n >= 0 {
                    numa_node = n;
                }
            }
        }
        if let Ok(s) = fs::read_to_string(format!("{}/local_cpulist", base)) {
            cpu_list = parse_cpu_list(&s);
        }
    }
    NumaInfo {
        dev_id: phys_id,
        pci_bdf: bdf,
        numa_node,
        cpu_list,
    }
}

/// Bind current thread's future memory allocations strictly to `numa_node`.
pub fn set_thread_mempolicy_bind(numa_node: i32) -> i64 {
    if numa_node < 0 || numa_node >= 64 {
        return -1;
    }
    let mask: u64 = 1u64 << (numa_node as u32);
    unsafe { syscall(SYS_SET_MEMPOLICY, MPOL_PREFERRED as i64, &mask as *const u64, 65i64) }
}

pub fn reset_thread_mempolicy() -> i64 {
    unsafe { syscall(SYS_SET_MEMPOLICY, MPOL_DEFAULT as i64, std::ptr::null::<u64>(), 0i64) }
}

/// Move & bind an already-allocated memory region `[ptr, ptr+len)` onto `numa_node`.
pub fn mbind_region(ptr: *mut c_void, len: usize, numa_node: i32) -> i64 {
    if ptr.is_null() || len == 0 || numa_node < 0 || numa_node >= 64 {
        return -1;
    }
    let page = 4096usize;
    let start = (ptr as usize) & !(page - 1);
    let end = ((ptr as usize) + len + page - 1) & !(page - 1);
    let mask: u64 = 1u64 << (numa_node as u32);
    unsafe {
        syscall(
            SYS_MBIND,
            start as i64,
            (end - start) as i64,
            MPOL_PREFERRED as i64,
            &mask as *const u64,
            65i64,
            MPOL_MF_MOVE as i64,
        )
    }
}

/// Pin current thread to the given CPU list (for NUMA-local memory touch & memcpy).
pub fn pin_thread_to_cpus(cpus: &[usize]) -> i64 {
    if cpus.is_empty() {
        return 0;
    }
    let mut mask = [0u64; 16]; // up to 1024 CPUs
    for &c in cpus {
        if c < 1024 {
            mask[c / 64] |= 1u64 << (c % 64);
        }
    }
    unsafe {
        syscall(
            SYS_SCHED_SETAFFINITY,
            0i64, // current thread
            std::mem::size_of_val(&mask) as i64,
            mask.as_ptr(),
        )
    }
}
