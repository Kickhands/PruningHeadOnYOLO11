"""Object counting helpers: line-crossing counter for video and count RMSE."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class LineCounter:
    """Count tracks whose centre crosses a horizontal line moving downwards.

    A track is counted on the frame where its centre moves from above the
    line (y < line_y) to on/below it (y >= line_y).
    """

    line_y: int
    count: int = 0
    _last_y: dict[int, int] = field(default_factory=dict)

    def update(self, track_id: int, center_y: int) -> bool:
        """Record a track position; return True if it just crossed the line."""
        prev_y = self._last_y.get(track_id)
        self._last_y[track_id] = center_y
        if prev_y is not None and prev_y < self.line_y <= center_y:
            self.count += 1
            return True
        return False


def count_labels(label_path: Path) -> int:
    """Number of objects in a YOLO label file (0 if the file is missing)."""
    if not label_path.is_file():
        return 0
    with open(label_path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def rmse(ground_truth: list[int], predicted: list[int]) -> float:
    """Root mean squared error between per-image object counts."""
    if not ground_truth:
        return float("nan")
    squared = [(p - g) ** 2 for g, p in zip(ground_truth, predicted)]
    return math.sqrt(sum(squared) / len(squared))
