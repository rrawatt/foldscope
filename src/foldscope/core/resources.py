"""Conservative resource checks. Native allocations cannot be capped in-process."""

import os
import shutil
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from typing import Any

import psutil
from threadpoolctl import threadpool_limits

from .base import ContractError, require
from .config import Budget
from .policy import HardwareWarning, settings


def hardware(gpu: bool = False) -> dict[str, Any]:
    """Probe CUDA only on explicit request. Memory is reported in bytes."""
    result: dict[str, Any] = dict(
        cpu_threads=os.cpu_count(),
        ram_available=psutil.virtual_memory().available,
        disk_available=shutil.disk_usage(Path.cwd()).free,
        cuda=None,
        vram_available=None,
    )
    if gpu:
        torch = require("torch", "deep-learning")
        result["cuda"] = torch.cuda.is_available()
        if result["cuda"]:
            result["vram_available"] = torch.cuda.mem_get_info()[0]
            result["gpu_name"] = torch.cuda.get_device_name()
    return result


def preflight(
    input_bytes: int,
    *,
    checkpoint_bytes: int = 0,
    device: str | None = None,
    budget: Budget | None = None,
) -> dict[str, Any]:
    """Screen input copies plus one set of weights. Excludes optimizer state and activations."""
    b = budget or settings().budget
    if min(input_bytes, checkpoint_bytes) < 0:
        raise ContractError("Resource sizes must be nonnegative")

    resolved = replace(b, device=device or b.device).resolve_device()
    host = hardware(resolved == "cuda")
    estimate = input_bytes * 4 + checkpoint_bytes
    available = min(b.memory_mb * 2**20, host["ram_available"])
    vram = 0 if resolved == "cpu" else input_bytes + checkpoint_bytes
    gpu_limit = min(b.vram_mb * 2**20, host["vram_available"]) if resolved == "cuda" else 0
    return dict(
        **host,
        device=resolved,
        budget=asdict(b),
        estimated_ram=estimate,
        estimated_vram=vram,
        exceeds_estimate_budget=estimate > available or vram > gpu_limit,
    )


@contextmanager
def execution(plan: dict[str, Any]) -> Iterator[None]:
    """Limit native thread pools and check elapsed time at operation boundaries."""
    if plan["exceeds_estimate_budget"]:
        raise MemoryError(
            "Input and checkpoint estimate exceeds available RAM/VRAM or budget. Reduce data or select CPU."
        )
    b = plan["budget"]
    start = perf_counter()
    if b["jobs"] > (os.cpu_count() or 1):
        warnings.warn("More jobs than visible CPUs requested", HardwareWarning, stacklevel=2)
    try:
        with threadpool_limits(limits=b["jobs"]):
            yield
    except (RuntimeError, MemoryError) as exc:
        if isinstance(exc, MemoryError) or "out of memory" in str(exc).lower():
            raise MemoryError(
                "Backend exhausted memory. Reduce batch/context size or explicitly select another device."
            ) from exc
        raise
    if b["seconds"] is not None and perf_counter() - start > b["seconds"]:
        raise TimeoutError("Operation exceeded the time budget, checked on return from the backend")
