//! Read a checked packed S4 extent directly into a borrowed PyTorch CPU slab.
//! The caller owns the file descriptor and destination throughout this call.
//! No libtorch, CUDA runtime, global thread pool or extra 408 MiB allocation.
use std::ffi::{c_int, c_void};
use std::io::{Error, ErrorKind};

extern "C" {
    fn pread(fd: c_int, buf: *mut c_void, count: usize, offset: i64) -> isize;
}

/// # Safety
/// `dst` must be exclusively writable for `length` bytes. It is never retained.
#[no_mangle]
pub unsafe extern "C" fn rr_pread_v1(
    fd: c_int, offset: i64, dst: *mut u8, length: usize,
) -> c_int {
    if fd < 0 || offset < 0 || dst.is_null() || length > (i64::MAX - offset) as usize {
        return 22; // EINVAL
    }
    let mut done = 0;
    while done < length {
        let bytes = (length - done).min(8 << 20);
        let n = pread(fd, dst.add(done).cast(), bytes, offset + done as i64);
        if n < 0 {
            let e = Error::last_os_error();
            if e.kind() == ErrorKind::Interrupted {
                continue;
            }
            return e.raw_os_error().unwrap_or(5);
        }
        if n == 0 {
            return 5; // EIO: truncated shard
        }
        done += n as usize;
    }
    0
}
