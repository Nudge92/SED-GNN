"""Configuration loading with explicit interpolation and CLI overrides.

Configs hold no machine-specific absolute paths. Anything machine-specific is
referenced as ``${env:SEDGNN_...}`` and resolved at load time, so a config file
is portable and a missing path fails loudly instead of silently.
"""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml

from .hashing import sha256_obj

_INTERP = re.compile(r"\$\{(?P<kind>env|path):(?P<name>[^}]+)\}")


class ConfigError(ValueError):
    pass


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _resolve_str(value: str, root: Path) -> str:
    def repl(m: re.Match[str]) -> str:
        kind, name = m.group("kind"), m.group("name")
        if kind == "env":
            default = None
            if ":-" in name:
                name, default = name.split(":-", 1)
            got = os.environ.get(name, default)
            if got is None:
                raise ConfigError(
                    f"config references ${{env:{name}}} but the environment variable is unset "
                    f"and no default was given"
                )
            return got
        if kind == "path":
            return str((root / name).resolve())
        raise ConfigError(f"unknown interpolation kind {kind!r}")

    return _INTERP.sub(repl, value)


def _resolve(obj: Any, root: Path) -> Any:
    if isinstance(obj, dict):
        return {k: _resolve(v, root) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve(v, root) for v in obj]
    if isinstance(obj, str):
        return _resolve_str(obj, root)
    return obj


def _coerce(text: str) -> Any:
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


class Config:
    """Read-only dotted-path view over a nested config dict."""

    def __init__(self, data: dict, source: Path | None = None, root: Path | None = None):
        self._data = data
        self.source = source
        self.root = root or Path.cwd()

    @property
    def data(self) -> dict:
        return copy.deepcopy(self._data)

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self._data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def require(self, dotted: str) -> Any:
        sentinel = object()
        got = self.get(dotted, sentinel)
        if got is sentinel:
            raise ConfigError(f"required config key missing: {dotted} (source={self.source})")
        return got

    def path(self, dotted: str, default: str | None = None) -> Path:
        raw = self.get(dotted, default)
        if raw is None:
            raise ConfigError(f"required path key missing: {dotted}")
        p = Path(str(raw)).expanduser()
        return p if p.is_absolute() else (self.root / p).resolve()

    @property
    def hash(self) -> str:
        return sha256_obj(self._data)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Config(source={self.source}, hash={self.hash[:12]})"


def repo_root(start: Path | None = None) -> Path:
    """Locate the project root by walking up for pyproject.toml."""
    here = (start or Path(__file__)).resolve()
    for cand in [here, *here.parents]:
        if (cand / "pyproject.toml").exists():
            return cand
    return Path.cwd()


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    """Load a YAML config, apply ``key.path=value`` overrides, interpolate.

    A config may declare ``extends: other.yaml`` (relative to its own folder)
    to inherit; the child's keys win.
    """
    cfg_path = Path(path).expanduser().resolve()
    if not cfg_path.exists():
        raise ConfigError(f"config not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"config root must be a mapping: {cfg_path}")

    parent = raw.pop("extends", None)
    if parent:
        base = load_config(cfg_path.parent / parent).data
        raw = _deep_merge(base, raw)

    for item in overrides or []:
        if "=" not in item:
            raise ConfigError(f"override must look like key.path=value, got {item!r}")
        key, value = item.split("=", 1)
        node = raw
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ConfigError(f"override path {key!r} collides with a scalar")
        node[parts[-1]] = _coerce(value)

    root = repo_root(cfg_path)
    resolved = _resolve(raw, root)
    return Config(resolved, source=cfg_path, root=root)
