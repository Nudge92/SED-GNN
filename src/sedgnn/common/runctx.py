"""Run context: seeding, logging, provenance manifest.

Every CLI command opens a :class:`RunContext`. It seeds the RNGs, records
library versions, the git revision if available, the config hash and the
command line, and writes ``run_manifest.json`` next to the command's outputs.
"""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import logging
import os
import platform
import random
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import Config
from .io import ensure_dir, write_json

_TRACKED_PACKAGES = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "xgboost",
    "pyarrow",
    "PyYAML",
    "rdkit",
    "MDAnalysis",
    "torch",
    "torch_geometric",
    "h5py",
    "freesasa",
    "biopython",
)

_LOG_CONFIGURED = False


def get_logger(name: str = "sedgnn") -> logging.Logger:
    global _LOG_CONFIGURED
    if not _LOG_CONFIGURED:
        handler = logging.StreamHandler(stream=sys.stderr)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s | %(message)s"))
        root = logging.getLogger("sedgnn")
        root.addHandler(handler)
        root.setLevel(os.environ.get("SEDGNN_LOGLEVEL", "INFO"))
        root.propagate = False
        _LOG_CONFIGURED = True
    return logging.getLogger(name)


def set_global_seed(seed: int) -> dict[str, Any]:
    """Seed Python, NumPy and (if importable) Torch. Returns what was seeded."""
    seeded = {"python": True, "numpy": True, "torch": False, "torch_deterministic": False}
    random.seed(seed)
    np.random.seed(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        seeded["torch"] = True
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
            seeded["torch_deterministic"] = True
        except Exception:  # pragma: no cover - torch build dependent
            pass
    except ImportError:  # pragma: no cover - torch is a hard dep but keep honest
        pass
    return seeded


def package_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for pkg in _TRACKED_PACKAGES:
        try:
            out[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            out[pkg] = "absent"
    return out


def git_revision(root: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode == 0:
            rev = res.stdout.strip()
            dirty = subprocess.run(
                ["git", "-C", str(root), "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            suffix = "-dirty" if dirty.stdout.strip() else ""
            return rev + suffix
    except Exception:  # pragma: no cover
        pass
    return "unavailable"


def hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
    }
    try:
        import torch

        info["torch_cuda_available"] = bool(torch.cuda.is_available())
        info["torch_cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_capability"] = list(torch.cuda.get_device_capability(0))
    except Exception:  # pragma: no cover
        info["torch_cuda_available"] = None
    return info


@dataclass
class RunContext:
    command: str
    config: Config
    seed: int
    out_dir: Path
    started_at: float = field(default_factory=time.time)
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def open(cls, command: str, config: Config, out_dir: str | Path | None = None) -> "RunContext":
        seed = int(config.get("run.seed", 0))
        seeded = set_global_seed(seed)
        target = Path(out_dir) if out_dir is not None else config.path("paths.artifacts", "artifacts")
        ensure_dir(target)
        ctx = cls(command=command, config=config, seed=seed, out_dir=Path(target))
        ctx.extra["seeded"] = seeded
        ctx.log = get_logger(f"sedgnn.{command}")  # type: ignore[attr-defined]
        ctx.log.info(
            "command=%s seed=%d config=%s hash=%s", command, seed, config.source, config.hash[:12]
        )
        return ctx

    @property
    def logger(self) -> logging.Logger:
        return getattr(self, "log", get_logger("sedgnn"))

    def manifest(self, **results: Any) -> dict[str, Any]:
        return {
            "command": self.command,
            "config_source": str(self.config.source),
            "config_hash": self.config.hash,
            "config": self.config.data,
            "seed": self.seed,
            "seeded": self.extra.get("seeded"),
            "argv": sys.argv,
            "git_revision": git_revision(self.config.root),
            "package_versions": package_versions(),
            "hardware": hardware_info(),
            "started_at_unix": self.started_at,
            "wall_seconds": time.time() - self.started_at,
            "results": results,
        }

    def close(self, name: str | None = None, **results: Any) -> Path:
        fname = name or f"run_manifest_{self.command}.json"
        target = self.out_dir / fname
        write_json(self.manifest(**results), target)
        self.logger.info("wrote %s (%.1fs)", target, time.time() - self.started_at)
        return target
