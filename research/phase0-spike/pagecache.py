"""Page-cache helpers (Linux): measure and evict a file's cached pages without root.

Used to make "cold start" measurements honest: a model file that sits in the host
page cache would load instantly and would not be charged to the container's cgroup.
"""
import ctypes
import mmap
import os

_libc = ctypes.CDLL("libc.so.6", use_errno=True)
_libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_PAGE = os.sysconf("SC_PAGE_SIZE")


def cached_fraction(path: str) -> float:
    """Fraction of the file's pages currently resident in the page cache."""
    size = os.path.getsize(path)
    if size == 0:
        return 0.0
    fd = os.open(path, os.O_RDONLY)
    try:
        addr = _libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if addr in (None, ctypes.c_void_p(-1).value):
            raise OSError(ctypes.get_errno(), "mmap failed")
        pages = (size + _PAGE - 1) // _PAGE
        vec = (ctypes.c_ubyte * pages)()
        if _libc.mincore(addr, size, vec) != 0:
            raise OSError(ctypes.get_errno(), "mincore failed")
        _libc.munmap(addr, size)
        return sum(b & 1 for b in vec) / pages
    finally:
        os.close(fd)


def evict(path: str) -> float:
    """Ask the kernel to drop the file's clean pages; returns the fraction still cached."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd) if os.access(path, os.W_OK) else None
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    return cached_fraction(path)


if __name__ == "__main__":
    import sys

    for p in sys.argv[1:]:
        before = cached_fraction(p)
        after = evict(p)
        print(f"{os.path.basename(p)}: cached {before:.0%} -> {after:.0%}")
