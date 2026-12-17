from __future__ import annotations

import argparse

from deep_thinking_reproduction.config import ExperimentConfig
from deep_thinking_reproduction.pipeline import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    arguments = parser.parse_args()
    config = ExperimentConfig.from_path(arguments.config)
    run_experiment(config, arguments.output_dir)


if __name__ == "__main__":
    main()
