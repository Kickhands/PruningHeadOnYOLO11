"""Download the dataset from Roboflow.

    $env:ROBOFLOW_API_KEY = "your-key"      # PowerShell
    python -m headprune.download

The export goes to the folder of dataset.data_yaml in configs/experiment.yaml.
"""

from __future__ import annotations

import os
import sys

from .config import base_parser, data_yaml, load_config


def main() -> None:
    args = base_parser(__doc__.splitlines()[0]).parse_args()
    cfg = load_config(args.config)
    rf_cfg = cfg["dataset"]["roboflow"]

    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        sys.exit("Set the ROBOFLOW_API_KEY environment variable first (see README).")

    from roboflow import Roboflow

    target = data_yaml(cfg).parent
    project = Roboflow(api_key=api_key).workspace(rf_cfg["workspace"]).project(rf_cfg["project"])
    dataset = project.version(rf_cfg["version"]).download(rf_cfg["format"], location=str(target))
    print(f"Dataset ready in {dataset.location}")


if __name__ == "__main__":
    main()
