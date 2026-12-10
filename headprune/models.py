"""Model variants and run naming.

Variants
--------
baseline  stock YOLO11, three heads: P3/8, P4/16, P5/32 (80x80, 40x40, 20x20)
dhs       one head on P3/8  -> 80x80 grid (small objects)
dhm       one head on P4/16 -> 40x40 grid (medium objects)
dhl       one head on P5/32 -> 20x20 grid (large objects)

The architecture comes from the yolo11.yaml in the installed Ultralytics
library; paste the config from configs/models/ over it before training.
"""

from __future__ import annotations

VARIANTS = ("baseline", "dhs", "dhm", "dhl")
SCALES = ("n", "s", "m", "l", "x")


def run_name(variant: str, scale: str) -> str:
    """Folder name for a training run, e.g. "yolo11x-dhs"."""
    return f"yolo11{scale}-{variant}"
