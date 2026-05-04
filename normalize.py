from __future__ import annotations

import argparse
from pathlib import Path

from modules.models import get_model_max_times


DEFAULT_BASE_DIRS = ("result", "result_tnt")


def infer_scenario_name(base_dir: Path) -> str:
    return "tnt" if base_dir.name == "result_tnt" else "flag"


def parse_group_path(file_path: Path, base_dir: Path) -> tuple[str, str, str]:
    parts = file_path.relative_to(base_dir).parts
    if len(parts) < 4:
        raise ValueError(f"Unsupported path: {file_path}")

    model = parts[0]
    second = parts[1]
    third = parts[2]
    if second.startswith("method_"):
        return model, third, second
    if third.startswith("method_"):
        return model, second, third
    raise ValueError(f"Unsupported path: {file_path}")


def collect_groups(base_dir: Path) -> dict[tuple[str, str, str], list[Path]]:
    groups: dict[tuple[str, str, str], list[Path]] = {}
    for file_path in sorted(base_dir.rglob("*.json")):
        try:
            key = parse_group_path(file_path, base_dir)
        except Exception:
            continue
        groups.setdefault(key, []).append(file_path)
    return groups


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Trim extra result JSON files per config group")
    parser.add_argument("--base-dirs", nargs="+", default=list(DEFAULT_BASE_DIRS))
    parser.add_argument("--keep", type=int, help="Keep this many per group. Default: per-model configured max.")
    parser.add_argument("--model")
    parser.add_argument("--detail")
    parser.add_argument("--method")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def match_filter(value: str, pattern: str | None) -> bool:
    if pattern is None:
        return True
    return value == pattern


def main() -> None:
    args = parse_args()

    for base_name in args.base_dirs:
        base_dir = Path(base_name)
        if not base_dir.exists():
            print(f"Skip missing base dir: {base_dir}")
            continue

        groups = collect_groups(base_dir)
        scenario_name = infer_scenario_name(base_dir)
        for (model, detail, method), files in sorted(groups.items()):
            if not match_filter(model, args.model):
                continue
            if not match_filter(detail, args.detail):
                continue
            if not match_filter(method, args.method):
                continue

            keep_count = args.keep if args.keep is not None else get_model_max_times(model, scenario_name)
            if len(files) <= keep_count:
                continue

            files_to_delete = files[keep_count:]
            print(
                f"{base_dir}/{model}/{detail}/{method}: "
                f"keep={keep_count}, total={len(files)}, delete={len(files_to_delete)}"
            )
            if args.dry_run:
                continue

            for file_path in files_to_delete:
                file_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
