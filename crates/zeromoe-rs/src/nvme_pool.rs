//! 4KB-Page-Aligned Zero-GIL Multi-Threaded NVMe SSD Slab Reader (`O_DIRECT` / `F_NOCACHE`).
//!
//! Safely handles container filesystems (e.g. Docker `overlayfs` on Colab) that reject `O_DIRECT`
//! with `EINVAL` by falling back transparently to `O_RDONLY` + `POSIX_FADV_WILLNEED`.

use rayon::prelude::*;
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::ffi::CString;
use std::io;
use std::path::Path;

pub const PAGE_ALIGN: usize = 4096;

pub struct AlignedArena {
    ptr: *mut u8,
    layout: Layout,
    slot_stride: usize,
    num_slots: usize,
}

unsafe impl Send for AlignedArena {}
unsafe impl Sync for AlignedArena {}

impl AlignedArena {
    pub fn new(num_slots: usize, record_bytes: usize) -> Self {
        let slot_stride = ((record_bytes + PAGE_ALIGN - 1) / PAGE_ALIGN) * PAGE_ALIGN;
        let total = (num_slots.max(1)) * (slot_stride.max(PAGE_ALIGN));
        let layout = Layout::from_size_align(total, PAGE_ALIGN).expect("valid 4KB layout");
        let ptr = unsafe { alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "AlignedArena allocation failed");
        Self {
            ptr,
            layout,
            slot_stride,
            num_slots,
        }
    }

    #[inline]
    pub fn as_ptr(&self) -> usize {
        self.ptr as usize
    }

    #[inline]
    pub fn slot_stride(&self) -> usize {
        self.slot_stride
    }

    #[inline]
    pub fn num_slots(&self) -> usize {
        self.num_slots
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.layout.size()
    }

    pub fn slot_slice(&self, slot: usize, len: usize) -> &[u8] {
        assert!(slot < self.num_slots && len <= self.slot_stride);
        unsafe { std::slice::from_raw_parts(self.ptr.add(slot * self.slot_stride), len) }
    }

    pub unsafe fn slot_mut_ptr(&self, slot: usize) -> *mut u8 {
        assert!(slot < self.num_slots);
        self.ptr.add(slot * self.slot_stride)
    }
}

impl Drop for AlignedArena {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                dealloc(self.ptr, self.layout);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

pub struct NvmeSlabFile {
    fd: libc::c_int,
    num_experts: usize,
    record_bytes: usize,
    stride_bytes: usize,
    direct_active: bool,
}

impl NvmeSlabFile {
    pub fn open(
        path: &Path,
        num_layers: usize,
        num_experts: usize,
        record_bytes: usize,
        nocache: bool,
    ) -> io::Result<Self> {
        let _ = num_layers;
        let stride_bytes = ((record_bytes + PAGE_ALIGN - 1) / PAGE_ALIGN) * PAGE_ALIGN;
        let c_path = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;

        let mut direct_active = false;
        #[cfg(target_os = "linux")]
        let fd = unsafe {
            if nocache {
                let d_fd = libc::open(c_path.as_ptr(), libc::O_RDONLY | libc::O_DIRECT);
                if d_fd >= 0 {
                    direct_active = true;
                    d_fd
                } else {
                    libc::open(c_path.as_ptr(), libc::O_RDONLY)
                }
            } else {
                libc::open(c_path.as_ptr(), libc::O_RDONLY)
            }
        };

        #[cfg(not(target_os = "linux"))]
        let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY) };

        if fd < 0 {
            return Err(io::Error::last_os_error());
        }

        #[cfg(target_os = "macos")]
        if nocache {
            unsafe {
                if libc::fcntl(fd, libc::F_NOCACHE, 1) == 0 {
                    direct_active = true;
                }
            }
        }

        Ok(Self {
            fd,
            num_experts,
            record_bytes,
            stride_bytes,
            direct_active,
        })
    }

    #[inline]
    pub fn direct_active(&self) -> bool {
        self.direct_active
    }

    #[inline]
    pub fn stride_bytes(&self) -> usize {
        self.stride_bytes
    }

    #[inline]
    pub fn record_bytes(&self) -> usize {
        self.record_bytes
    }

    #[inline]
    pub fn offset(&self, layer_idx: usize, expert_id: usize) -> libc::off_t {
        ((layer_idx * self.num_experts + expert_id) * self.stride_bytes) as libc::off_t
    }

    /// Issue OS kernel async read-ahead hint (`F_RDADVISE` on macOS, `posix_fadvise` on Linux).
    pub fn advise_prefetch(&self, requests: &[(usize, usize)]) {
        #[cfg(target_os = "macos")]
        for &(l, e) in requests {
            let adv = libc::radvisory {
                ra_offset: self.offset(l, e),
                ra_count: self.stride_bytes as libc::c_int,
            };
            unsafe {
                let _ = libc::fcntl(self.fd, libc::F_RDADVISE, &adv);
            }
        }

        #[cfg(target_os = "linux")]
        if !self.direct_active {
            for &(l, e) in requests {
                unsafe {
                    let _ = libc::posix_fadvise(
                        self.fd,
                        self.offset(l, e),
                        self.stride_bytes as libc::off_t,
                        libc::POSIX_FADV_WILLNEED,
                    );
                }
            }
        }
    }

    /// Zero-GIL parallel batch `pread` into 4KB-aligned `AlignedArena` slots.
    /// Each tuple is `(layer_idx, expert_id, dst_arena_slot)`.
    /// Note: For Linux `O_DIRECT`, read size must be a multiple of `PAGE_ALIGN` (`stride_bytes`).
    pub fn pread_batch_into_arena(
        &self,
        arena: &AlignedArena,
        tasks: &[(usize, usize, usize)],
    ) -> io::Result<usize> {
        assert!(arena.slot_stride() >= self.stride_bytes);
        let read_len = if self.direct_active {
            self.stride_bytes
        } else {
            self.record_bytes
        };

        let results: Vec<io::Result<usize>> = tasks
            .par_iter()
            .map(|&(layer_idx, expert_id, slot)| {
                let dst = unsafe { arena.slot_mut_ptr(slot) };
                let mut done = 0usize;
                let base_off = self.offset(layer_idx, expert_id);
                while done < read_len {
                    let n = unsafe {
                        libc::pread(
                            self.fd,
                            dst.add(done) as *mut libc::c_void,
                            read_len - done,
                            base_off + (done as libc::off_t),
                        )
                    };
                    if n < 0 {
                        let err = io::Error::last_os_error();
                        if err.kind() == io::ErrorKind::Interrupted {
                            continue;
                        }
                        return Err(err);
                    }
                    if n == 0 {
                        break;
                    }
                    done += n as usize;
                }
                Ok(done.min(self.record_bytes))
            })
            .collect();

        let mut total = 0usize;
        for r in results {
            total += r?;
        }
        Ok(total)
    }
}

impl Drop for NvmeSlabFile {
    fn drop(&mut self) {
        if self.fd >= 0 {
            unsafe {
                libc::close(self.fd);
            }
            self.fd = -1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn test_nvme_pread_batch_4kb_aligned_nocache() {
        let tmp_path = std::env::temp_dir().join("zeromoe_test_slab.bin");
        let num_layers = 2;
        let num_experts = 8;
        let record_bytes = 5000; // intentionally non-multiple of 4096 to verify 8192 stride padding
        let stride = 8192;

        {
            let mut f = std::fs::File::create(&tmp_path).unwrap();
            for l in 0..num_layers {
                for e in 0..num_experts {
                    let mut buf = vec![0u8; stride];
                    let tag = ((l * 31 + e * 7) & 0xFF) as u8;
                    for i in 0..record_bytes {
                        buf[i] = tag.wrapping_add((i & 0x7F) as u8);
                    }
                    f.write_all(&buf).unwrap();
                }
            }
            f.sync_all().unwrap();
        }

        let slab = NvmeSlabFile::open(&tmp_path, num_layers, num_experts, record_bytes, true).unwrap();
        let arena = AlignedArena::new(4, record_bytes);
        assert_eq!(arena.as_ptr() % PAGE_ALIGN, 0);

        let tasks = vec![(0, 3, 0), (1, 7, 1), (0, 6, 2), (1, 0, 3)];
        slab.advise_prefetch(&[(0, 3), (1, 7)]);
        let bytes = slab.pread_batch_into_arena(&arena, &tasks).unwrap();
        assert_eq!(bytes, 4 * record_bytes);

        for &(l, e, slot) in &tasks {
            let sl = arena.slot_slice(slot, record_bytes);
            let tag = ((l * 31 + e * 7) & 0xFF) as u8;
            assert_eq!(sl[0], tag);
            assert_eq!(sl[record_bytes - 1], tag.wrapping_add(((record_bytes - 1) & 0x7F) as u8));
        }

        let _ = std::fs::remove_file(&tmp_path);
    }
}
