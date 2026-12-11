from __future__ import annotations

import hashlib
import json
import logging
import random
from pathlib import Path

import yaml


def load_config(path) -> dict:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["_config_dir"] = str(path.resolve().parent)
    return cfg


def apply_overrides(cfg: dict, items) -> dict:
    """--set training.epochs=2 --set training.run_name=ft_r8_e2_v1  (so experiments need no file edits)."""
    for it in items or []:
        key, _, val = it.partition("=")
        node, parts = cfg, key.strip().split(".")
        for part in parts[:-1]:
            node = node[part]
        node[parts[-1]] = yaml.safe_load(val)
    return cfg


def resolve(cfg: dict, rel) -> Path:
    """Resolve a path from config.yaml relative to the config file's folder."""
    p = Path(rel)
    return p if p.is_absolute() else (Path(cfg["_config_dir"]) / p).resolve()


def read_jsonl(path) -> list:
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def stable_hash(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def stable_int(s) -> int:
    """Deterministic integer from any string (same on every machine, unlike hash())."""
    return int(hashlib.sha256(str(s).encode()).hexdigest()[:12], 16)


class DiskCache:
    """One JSON file per key. Lets us never pay for the same API call twice."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def get(self, key):
        p = self.folder / f"{key}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def set(self, key, value) -> None:
        (self.folder / f"{key}.json").write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def get_logger(name="fine_tuning") -> logging.Logger:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return logging.getLogger(name)
