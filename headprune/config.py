"""Load configs/experiment.yaml and resolve paths against the repository root."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "experiment.yaml"


def resolve(path: str | Path) -> Path:
    """Return `path` as an absolute path; relative paths start at the repo root."""
    path = Path(path).expanduser()
    return path if path.is_absolute() else ROOT / path


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(resolve(path), encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    return load_yaml(path or DEFAULT_CONFIG)


def runs_dir(cfg: dict[str, Any], *parts: str) -> Path:
    """Folder for outputs, e.g. runs_dir(cfg, "train") -> <root>/runs/train."""
    return resolve(cfg.get("runs_dir", "runs")).joinpath(*parts)


def data_yaml(cfg: dict[str, Any]) -> Path:
    return resolve(cfg["dataset"]["data_yaml"])


def base_parser(description: str) -> argparse.ArgumentParser:
    """Argument parser with the --config option every command shares."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="experiment config file (default: configs/experiment.yaml)",
    )
    return parser
