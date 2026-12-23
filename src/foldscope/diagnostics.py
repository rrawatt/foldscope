"""Read-only environment checks using installed distribution metadata."""

import platform
from importlib import metadata
from typing import Any

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from .core.base import ContractError
from .core.dependencies import _EXTRAS, check_dependencies
from .core.resources import hardware
from .core.results import Report


def environment(
    *extras: str, probe: bool = False, gpu: bool = False, conflicts: bool = True
) -> Report:
    """Check version ranges without importing optional backends unless probe is requested."""
    if not set(extras) <= set(_EXTRAS):
        raise ContractError(f"Unknown extra. Available: {list(_EXTRAS)}")
    rows: list[dict[str, Any]] = []
    py = platform.python_version()
    rows.append(
        dict(
            package="Python",
            installed=py,
            status="limited" if py.startswith("3.14.") else "primary",
            platform=platform.platform(),
            **hardware(gpu),
        )
    )
    packages: dict[str, metadata.Distribution] = {}
    for d in metadata.distributions():
        if d.name:
            packages.setdefault(canonicalize_name(d.name), d)

    def check(req: Requirement, source: str, only_conflict: bool = False) -> None:
        dist = packages.get(canonicalize_name(req.name))
        version = dist.version if dist else None
        status = (
            "missing"
            if not version
            else ("compatible" if req.specifier.contains(version, prereleases=True) else "conflict")
        )
        if only_conflict and status == "compatible":
            return
        hint = (
            None
            if status == "compatible"
            else (
                f'python -m pip install ".[{source}]"'
                if source in extras
                else "python -m pip check"
            )
        )
        rows.append(
            dict(
                package=req.name,
                required=str(req.specifier),
                installed=version,
                source=source,
                status=status,
                action=hint,
            )
        )

    for dep in metadata.requires("foldscope") or []:
        req = Requirement(dep)
        for extra in ("", *extras):
            if req.marker is None or req.marker.evaluate({"extra": extra}):
                if py.startswith("3.14.") and req.name == "autogluon.tabular":
                    break
                check(req, extra or "core")
                break
    for extra in extras:
        if py.startswith("3.14."):
            for name in {
                "timeseries": ["hmmlearn", "ruptures"],
                "automl": ["autogluon.tabular"],
            }.get(extra, []):
                rows.append(
                    dict(package=name, status="unsupported", action="Use Python 3.12 or 3.13")
                )
        if probe:
            for module, message in check_dependencies(extra).items():
                rows.append(
                    dict(package=module, status="unavailable", source=extra, action=message)
                )
    if conflicts:
        for dist in packages.values():
            for dep in dist.requires or []:
                req = Requirement(dep)
                if not req.marker or req.marker.evaluate({"extra": ""}):
                    check(req, dist.name, True)
    return Report(rows)
