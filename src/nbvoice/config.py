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


def model_config_from_dict(d: dict) -> ModelConfig:
    names = {f.name for f in fields(ModelConfig)}
    unknown = set(d) - names
    if unknown:
        raise ValueError(f"unknown model config keys: {sorted(unknown)}")
    return ModelConfig(**d)


def model_config_to_dict(cfg: ModelConfig) -> dict:
    return asdict(cfg)
