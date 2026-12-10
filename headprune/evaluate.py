"""Evaluate trained models on the test split: detection metrics + count RMSE.

    python -m headprune.evaluate
    python -m headprune.evaluate --models DHS Baseline

For each model listed under evaluate.models in configs/experiment.yaml:
  1. model.val() on the test split -> precision, recall, mAP50, mAP50-95, speed;
  2. predict every test image and compare the number of detections with the
     number of labelled objects -> per-image count RMSE.

Results are written to runs/eval/summary.csv, and per-image counts to
runs/eval/<model>/counts.csv.
"""

from __future__ import annotations

import csv
from pathlib import Path

from .config import base_parser, data_yaml, load_config, resolve, runs_dir
from .counting import count_labels, rmse


def test_images(data_cfg: dict, split: str) -> list[Path]:
    from ultralytics.data.utils import IMG_FORMATS

    folder = Path(data_cfg[split])
    return sorted(p for p in folder.rglob("*") if p.suffix.lower().lstrip(".") in IMG_FORMATS)


def count_on_images(model, images: list[Path], conf: float, device) -> list[tuple[str, int, int]]:
    """Return (file name, ground-truth count, predicted count) per image."""
    from ultralytics.data.utils import img2label_paths

    rows = []
    for image in images:
        result = model.predict(str(image), conf=conf, device=device, verbose=False)[0]
        predicted = len(result.boxes) if result.boxes is not None else 0
        truth = count_labels(Path(img2label_paths([str(image)])[0]))
        rows.append((image.name, truth, predicted))
    return rows


def write_csv(path: Path, header: list[str], rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", help="names from evaluate.models (default: all)")
    parser.add_argument("--device", help="override train.device, e.g. 0 or cpu")
    args = parser.parse_args()

    cfg = load_config(args.config)
    eval_cfg = cfg["evaluate"]
    device = args.device if args.device is not None else cfg["train"]["device"]
    split = eval_cfg["split"]
    out_dir = runs_dir(cfg, "eval")

    from ultralytics import YOLO
    from ultralytics.data.utils import check_det_dataset

    data_cfg = check_det_dataset(str(data_yaml(cfg)))
    images = test_images(data_cfg, split)
    print(f"{len(images)} images in the '{split}' split")

    models = eval_cfg["models"]
    names = args.models or list(models)
    summary = []
    for name in names:
        weights = resolve(models[name])
        if not weights.is_file():
            print(f"\n[skip] {name}: {weights} not found")
            continue

        print(f"\n{'=' * 60}\n{name}  ({weights})\n{'=' * 60}")
        model = YOLO(str(weights))
        metrics = model.val(
            data=str(data_yaml(cfg)),
            split=split,
            device=device,
            project=str(out_dir),
            name=name,
            exist_ok=True,
        )

        counts = count_on_images(model, images, eval_cfg["conf"], device)
        write_csv(out_dir / name / "counts.csv", ["image", "ground_truth", "predicted"], counts)
        truth = [r[1] for r in counts]
        predicted = [r[2] for r in counts]
        count_rmse = rmse(truth, predicted)
        print(f"Count: ground truth {sum(truth)}, predicted {sum(predicted)}, RMSE {count_rmse:.4f}")

        box = metrics.box
        summary.append(
            [
                name,
                round(box.mp, 4),
                round(box.mr, 4),
                round(box.map50, 4),
                round(box.map, 4),
                round(metrics.speed["inference"], 2),
                sum(truth),
                sum(predicted),
                round(count_rmse, 4),
            ]
        )

    if not summary:
        print("\nNo trained weights found. Check evaluate.models in the config.")
        return

    header = [
        "model", "precision", "recall",
        "mAP50", "mAP50-95", "inference_ms", "gt_count", "pred_count", "count_rmse",
    ]
    write_csv(out_dir / "summary.csv", header, summary)

    print(f"\n{'model':<12}{'mAP50':>8}{'mAP50-95':>10}{'ms/img':>8}{'RMSE':>8}{'params':>13}{'GFLOPs':>8}")
    for row in summary:
        print(f"{row[0]:<12}{row[6]:>8}{row[7]:>10}{row[8]:>8}{row[11]:>8}{row[2]:>13,}{row[3]:>8}")
    print(f"\nSaved {out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
