"""Search training hyperparameters with the Ultralytics genetic tuner.

    python -m headprune.tune

Settings come from the `tune` section of configs/experiment.yaml. When it
finishes, copy runs/tune/<name>/best_hyperparameters.yaml over
configs/hyp/tuned.yaml so that training uses the new values.
"""

from __future__ import annotations

from .config import base_parser, data_yaml, load_config, runs_dir


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--name", default="tune", help="output folder under runs/tune")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tune_cfg = cfg["tune"]

    from ultralytics import YOLO

    model = YOLO(tune_cfg["model"])
    model.tune(
        data=str(data_yaml(cfg)),
        iterations=tune_cfg["iterations"],
        epochs=tune_cfg["epochs"],
        batch=tune_cfg["batch"],
        optimizer=tune_cfg["optimizer"],
        workers=cfg["train"]["workers"],
        device=cfg["train"]["device"],
        project=str(runs_dir(cfg, "tune")),
        name=args.name,
        val=True,
    )
    print(
        f"\nDone. Copy {runs_dir(cfg, 'tune', args.name, 'best_hyperparameters.yaml')} "
        "over configs/hyp/tuned.yaml to train with the new values."
    )


if __name__ == "__main__":
    main()
