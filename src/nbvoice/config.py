"""YAML config loading. A train config points to a model config and a data config."""

from __future__ import annotations

from dataclasses import asdict, fields
from pathlib import Path

import yaml

from .models.gtcrn8k import ModelConfig


def load_yaml(path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def resolve(path, base: Path) -> Path:
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p
    return (base / p).resolve()


def load_train_config(path) -> dict:
    path = Path(path)
    cfg = load_yaml(path)
    root = path.parent.parent.parent if path.parent.parent.name == "configs" else Path.cwd()
    for key in ("model", "data"):
        if isinstance(cfg.get(key), str):
            cfg[key] = load_yaml(resolve(cfg[key], root))
    return cfg


def apply_overrides(cfg: dict, items: list[str]) -> dict:
    """Apply "a.b.c=value" overrides in place; the value is parsed as YAML.
    Every parent must exist, so a typo in a section name fails instead of being ignored."""
    for item in items:
        path, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"override {item!r} is not of the form key.path=value")
        *parents, last = path.split(".")
        d = cfg
        for k in parents:
            if not isinstance(d.get(k), dict):
                raise ValueError(f"override {item!r}: no section {k!r}")
            d = d[k]
        d[last] = yaml.safe_load(value)
    return cfg


def model_config_from_dict(d: dict) -> ModelConfig:
    names = {f.name for f in fields(ModelConfig)}
    unknown = set(d) - names
    if unknown:
        raise ValueError(f"unknown model config keys: {sorted(unknown)}")
    return ModelConfig(**d)


def model_config_to_dict(cfg: ModelConfig) -> dict:
    return asdict(cfg)
