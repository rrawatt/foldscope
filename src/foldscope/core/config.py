from dataclasses import dataclass
from math import isfinite

from .base import ContractError, require


@dataclass(frozen=True)
class Budget:
    seed: int = 42
    jobs: int = 1
    trials: int = 20
    seconds: float | None = None
    memory_mb: int = 2048
    batch_size: int = 64
    device: str = "cpu"

    vram_mb: int = 3072
    download_mb: int = 512
    allow_fallback: bool = False

    def __post_init__(self) -> None:
        if (
            any(
                type(value) is not int
                for value in (
                    self.jobs,
                    self.trials,
                    self.memory_mb,
                    self.vram_mb,
                    self.batch_size,
                    self.download_mb,
                )
            )
            or min(
                self.jobs,
                self.trials,
                self.memory_mb,
                self.vram_mb,
                self.download_mb,
                self.batch_size,
            )
            < 1
            or (self.seconds is not None and (not isfinite(self.seconds) or self.seconds <= 0))
            or self.device not in ("cpu", "cuda", "auto")
        ):
            raise ContractError("Invalid budget or device")

    def resolve_device(self) -> str:
        if self.device == "cpu":
            return "cpu"
        available = require("torch", "deep-learning").cuda.is_available()
        if self.device == "cuda" and not available:
            if not self.allow_fallback:
                raise ContractError("CUDA requested but unavailable")
            import warnings

            from .policy import HardwareWarning

            warnings.warn(
                "CUDA unavailable, using explicitly permitted CPU fallback",
                HardwareWarning,
                stacklevel=2,
            )
        return "cuda" if available else "cpu"

    def check_bytes(self, estimated: int) -> None:
        if estimated > self.memory_mb * 1024**2:
            raise MemoryError(f"Estimated {estimated} bytes exceeds {self.memory_mb} MiB budget")
