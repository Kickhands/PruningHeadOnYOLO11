"""Count small / medium / large objects in a dataset split (COCO size bins).

    python -m headprune.object_sizes                 # train split
    python -m headprune.object_sizes --split test

Box area is measured in pixels of the original image:
  small  : area <  32*32  (1024)
  medium : 1024 <= area <= 96*96 (9216)
  large  : area >  9216
"""

from __future__ import annotations

from pathlib import Path

from .config import base_parser, data_yaml, load_config

SMALL_MAX = 32 * 32
MEDIUM_MAX = 96 * 96


def box_areas(image: Path, label: Path) -> list[float]:
    """Pixel areas of the YOLO boxes in `label`, clipped to the image."""
    from PIL import Image

    if not label.is_file():
        return []
    with Image.open(image) as img:
        width, height = img.size

    areas = []
    with open(label, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) != 5:
                continue
            xc, yc, w, h = (float(v) for v in parts[1:])
            x1, y1 = max(0.0, (xc - w / 2) * width), max(0.0, (yc - h / 2) * height)
            x2, y2 = min(width, (xc + w / 2) * width), min(height, (yc + h / 2) * height)
            areas.append(max(0.0, x2 - x1) * max(0.0, y2 - y1))
    return areas


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    args = parser.parse_args()
    cfg = load_config(args.config)

    from ultralytics.data.utils import IMG_FORMATS, check_det_dataset, img2label_paths

    data_cfg = check_det_dataset(str(data_yaml(cfg)))
    folder = Path(data_cfg[args.split])
    images = sorted(p for p in folder.rglob("*") if p.suffix.lower().lstrip(".") in IMG_FORMATS)

    areas: list[float] = []
    for image in images:
        areas += box_areas(image, Path(img2label_paths([str(image)])[0]))

    small = sum(a < SMALL_MAX for a in areas)
    medium = sum(SMALL_MAX <= a <= MEDIUM_MAX for a in areas)
    large = sum(a > MEDIUM_MAX for a in areas)
    total = len(areas) or 1

    print(f"Split '{args.split}': {len(images)} images, {len(areas)} objects")
    for label, n in (("small", small), ("medium", medium), ("large", large)):
        print(f"  {label:<7}{n:>6}  ({100 * n / total:.1f}%)")


if __name__ == "__main__":
    main()
