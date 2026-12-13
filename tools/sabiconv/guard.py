"""Memory guards of the Python tools: the RAM watchdog every converter and golden script starts, and the reference
torch device with its VRAM cap."""

import os
import sys
import threading
import time

import torch

VRAM_HEADROOM = 4 * 2**30  # always left free for the rest of the system (Sabitori's gpu::Gpu::MIN_HEADROOM)
RAM_FLOOR = 4 * 2**30  # free physical RAM and free commit the tools never go below


def start_ram_watchdog(floor=RAM_FLOOR):
    """Stops the process (exit status 3) as soon as free physical RAM or free commit (RAM + page file) drops
    below `floor`, before Windows starts paging the machine to disk. Windows only; polls every 200 ms."""
    if sys.platform != "win32":
        return
    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total_phys", "avail_phys", "total_commit", "avail_commit",
                                              "total_virtual", "avail_virtual", "avail_extended")]

    def watch():
        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(status)
        while True:
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            low = min(status.avail_phys, status.avail_commit)
            if low < floor:
                print(f"RAM guard: {status.avail_phys / 2**30:.1f} GB RAM / {status.avail_commit / 2**30:.1f} GB commit "
                      f"free, under the {floor / 2**30:.0f} GB floor; stopping", file=sys.stderr, flush=True)
                os._exit(3)
            time.sleep(0.2)

    threading.Thread(target=watch, name="ram-watchdog", daemon=True).start()


def torch_device(name=None, threads=6):
    """Reference torch device: CUDA when available unless `name` says otherwise. CPU torch uses `threads`
    intra-op threads (keeps the desktop usable). CUDA runs plain fp32: TF32 and reduced-precision
    reductions off, so results match CPU torch to float rounding. CUDA allocations are capped at total VRAM
    minus VRAM_HEADROOM: a model that does not fit fails with an out-of-memory error instead of taking the card."""
    torch.set_num_threads(threads)
    name = name or ("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda: torch has no CUDA device")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        total = torch.cuda.get_device_properties(0).total_memory
        if total <= VRAM_HEADROOM:
            raise SystemExit(f"--device cuda: {total / 2**30:.1f} GB of VRAM leaves nothing above the 4 GB headroom")
        torch.cuda.set_per_process_memory_fraction((total - VRAM_HEADROOM) / total)
    return torch.device(name)
