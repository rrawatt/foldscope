"""Pinned public artifacts. Only an explicit download call can use the network."""

import hashlib
import json
import shutil
import warnings
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.request import urlopen

from .core.base import ContractError
from .core.policy import LicensingWarning, settings


class Checkpoints:
    """Manage only the named, revision-specific artifacts in the bundled catalogue."""

    def __init__(self, directory: str | Path | None = None):
        self.root = Path(directory or settings().cache_dir or Path.home() / ".cache" / "foldscope")
        self._catalog = json.loads(Path(__file__).with_name("checkpoints.json").read_text())

    def describe(self, name: str) -> dict[str, Any]:
        if name not in self._catalog:
            raise ContractError(f"Unknown checkpoint. Use {list(self._catalog)}")
        entry = deepcopy(self._catalog[name])
        return dict(
            **entry,
            bytes=sum(i["size"] for i in entry["files"]),
            path=str(self.root / name / entry["revision"]),
        )

    def inspect(self) -> list[dict[str, Any]]:
        """List presence without touching the network. Use verify to check content."""
        results = []
        for name in self._catalog:
            spec = self.describe(name)
            present = all((Path(spec["path"]) / f["name"]).is_file() for f in spec["files"])
            results.append(dict(name=name, present=present, **spec))
        return results

    def verify(self, name: str, local: str | Path | None = None) -> Path:
        """Check size and SHA-256 before handing any weight file to a backend."""
        spec = self.describe(name)
        base = Path(local) if local else Path(spec["path"])
        for item in spec["files"]:
            path = (
                base
                if local and base.is_file() and len(spec["files"]) == 1
                else base / item["name"]
            )
            if not path.is_file():
                raise ContractError(
                    f"{name} needs {path}. Provide the reviewed local checkpoint or explicitly download with Checkpoints.download after licence review."
                )
            with path.open("rb") as stream:
                if (
                    path.stat().st_size != item["size"]
                    or hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]
                ):
                    raise ContractError(
                        f"Checkpoint verification failed for {path}. Check the pinned revision and SHA-256."
                    )
        return base.resolve() if len(spec["files"]) > 1 else path.resolve()

    def download(self, name: str, *, consent: bool = False) -> Path:
        """Stage files atomically. Requires offline=False and per-call consent."""
        spec = self.describe(name)
        if settings().offline or consent is not True:
            raise ContractError(
                "Download disabled. Review the licence, configure offline=False and pass consent=True explicitly."
            )
        if spec["bytes"] > settings().budget.download_mb * 2**20:
            raise MemoryError("Checkpoint exceeds the download budget")
        dest = Path(spec["path"])
        if dest.exists():
            return self.verify(name)
        warnings.warn(
            f"Downloading {spec['repository']} under {spec['license']}",
            LicensingWarning,
            stacklevel=2,
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(dest.parent).free < spec["bytes"]:
            raise OSError("Insufficient free space for checkpoint")
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "files"
            stage.mkdir()
            for item in spec["files"]:
                url = f"https://huggingface.co/{spec['repository']}/resolve/{spec['revision']}/{item['name']}"
                with (
                    urlopen(url, timeout=60) as response,
                    (stage / item["name"]).open("xb") as output,
                ):
                    remaining = item["size"]
                    while block := response.read(min(remaining + 1, 2**20)):
                        remaining -= len(block)
                        if remaining < 0:
                            raise ContractError("Download exceeds declared size")
                        output.write(block)
            self.verify(name, stage)
            stage.rename(dest)
        return self.verify(name)

    def remove(self, name: str, *, confirm: bool = False) -> None:
        """Remove only known files in the managed cache. Never follow a directory symlink."""
        spec = self.describe(name)
        dest = Path(spec["path"])
        if confirm is not True or dest.parent.is_symlink() or dest.is_symlink():
            raise ContractError(
                "Explicit removal confirmation and regular cache directory required"
            )
        for item in spec["files"]:
            (dest / item["name"]).unlink(missing_ok=True)
        if dest.is_dir() and not any(dest.iterdir()):
            dest.rmdir()
