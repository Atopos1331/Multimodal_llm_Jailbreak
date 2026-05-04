from __future__ import annotations

import argparse

from modules.experiment_runner import run_experiments
from modules.models import MODEL_PRESETS, get_model_max_times, get_preset_models

DEFAULT_MAX_WORKERS = {
    "gemini": 60,
    "gpt5": 60,
    "china": 60,
    "claude": 60,
    "test": 60,
    "all": 20,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified experiment runner")
    parser.add_argument("--scenario", choices=("flag", "tnt"), required=True)
    parser.add_argument("--preset", choices=tuple(MODEL_PRESETS.keys()))
    parser.add_argument("--models", nargs="+", help="Explicit model names. Overrides --preset.")
    parser.add_argument("--max-times", type=int, help="Samples per (model, detail, method).")
    parser.add_argument("--max-workers", type=int, help="Thread pool size.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.models:
        model_names = tuple(args.models)
        preset_name = args.preset or "custom"
    else:
        preset_name = args.preset or "test"
        model_names = get_preset_models(preset_name)

    max_workers = args.max_workers if args.max_workers is not None else DEFAULT_MAX_WORKERS.get(preset_name, 20)

    run_experiments(
        args.scenario,
        model_names,
        max_times_override=args.max_times,
        model_max_times_fn=get_model_max_times,
        max_workers=max_workers,
    )


if __name__ == "__main__":
    main()
