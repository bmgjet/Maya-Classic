#!/usr/bin/env python3
"""Keeps Agnes' PLE lookup table (GGUF part 3) locked in RAM while the Maya that started this runs.

Usage: keep-ple-in-ram.py TABLE.gguf [OTHER.gguf ...] (MAYA_PORT: the server's port, default 8080)

Every prompt token reads 16 random rows of it; rows the page cache has dropped come from the SSD and stall the prompt.
Waits for the engine to be up (loading needs the memory), locks the file, lets go of the cached copies of parts 1
and 2 (the engine holds its own), and exits when its parent does, which releases the lock."""
import ctypes, mmap, os, sys, time, urllib.request

table, others, parent = sys.argv[1], sys.argv[2:], os.getppid()
alive = lambda: os.getppid() == parent
while alive():
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{os.environ.get('MAYA_PORT', '8080')}/health", timeout=2)
        break
    except Exception:
        time.sleep(2)
for p in others:
    fd = os.open(p, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)
size = os.path.getsize(table)
free = int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) * 1024
if free < size + (12 << 30):
    sys.exit(f"keep-ple-in-ram: not locked, only {free >> 30} GiB available")
fd = os.open(table, os.O_RDONLY)
libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
at = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
if at in (None, ctypes.c_void_p(-1).value) or libc.mlock(at, size) != 0:
    sys.exit(f"keep-ple-in-ram: not locked: {os.strerror(ctypes.get_errno())}")
print(f"keep-ple-in-ram: {size >> 30} GiB locked", flush=True)
while alive():
    time.sleep(3)
