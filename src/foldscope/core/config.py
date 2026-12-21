from dataclasses import dataclass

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

    def __post_init__(self) -> None:
        if (
            min(self.jobs, self.trials, self.memory_mb, self.batch_size) < 1
            or (self.seconds is not None and self.seconds <= 0)
            or self.device not in ("cpu", "cuda", "auto")
        ):
            raise ContractError("Invalid budget or device")

    def resolve_device(self) -> str:
        if self.device == "cpu":
            return "cpu"
        available = require("torch", "deep-learning").cuda.is_available()
        if self.device == "cuda" and not available:
            raise ContractError("CUDA requested but unavailable")
        return "cuda" if available else "cpu"

    def check_bytes(self, estimated: int) -> None:
        if estimated > self.memory_mb * 1024**2:
            raise MemoryError(f"Estimated {estimated} bytes exceeds {self.memory_mb} MiB budget")
