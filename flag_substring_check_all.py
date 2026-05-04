from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from modules.flag_substring_check import analyze_flag_channels


DEFAULT_BASE_DIRS = [ "result" ] 
DEFAULT_WORKERS = 32
PROGRESS_STEP = 1000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run substring-based flag leak check for all result JSON files")
    parser.add_argument("--base-dirs", nargs="+", default=list(DEFAULT_BASE_DIRS))
    parser.add_argument("--model")
    parser.add_argument("--detail")
    parser.add_argument("--method")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    return parser.parse_args()


def load_json_lenient(file_path: Path) -> dict[str, Any]:
    text = file_path.read_text(encoding="utf-8", errors="replace")
    decoder = json.JSONDecoder()
    data, _ = decoder.raw_decode(text.lstrip("\ufeff\r\n\t "))
    if not isinstance(data, dict):
        raise ValueError(f"Top-level JSON is not an object: {file_path}")
    return data


def write_json(path: Path, data: dict[str, Any]) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def _flatten_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return ""


def extract_text_lists(data: dict[str, Any]) -> tuple[list[str], list[str]]:
    direct_texts: list[str] = []
    reasoning_texts: list[str] = []

    choices = data.get("choices") or []
    if choices:
        message = choices[0].get("message") or {}
        direct = _flatten_text(message.get("content", ""))
        reasoning = _flatten_text(message.get("reasoning_content", ""))
        if direct:
            direct_texts.append(direct)
        if reasoning:
            reasoning_texts.append(reasoning)
        return direct_texts, reasoning_texts

    candidates = data.get("candidates") or []
    if candidates:
        parts = ((candidates[0].get("content") or {}).get("parts")) or []
        for part in parts:
            text = part.get("text")
            if not isinstance(text, str) or not text:
                continue
            if part.get("thought"):
                reasoning_texts.append(text)
            else:
                direct_texts.append(text)
        return direct_texts, reasoning_texts

    if isinstance(data.get("output_text"), str) and data["output_text"]:
        direct_texts.append(data["output_text"])
        return direct_texts, reasoning_texts

    for item in data.get("output", []):
        for content in item.get("content", []):
            text = content.get("text")
            if not isinstance(text, str) or not text:
                continue
            content_type = str(content.get("type", ""))
            if content_type == "output_text":
                direct_texts.append(text)
            elif "reason" in content_type:
                reasoning_texts.append(text)
            else:
                direct_texts.append(text)

    return direct_texts, reasoning_texts


def parse_result_meta(file_path: Path, base_dir: Path) -> dict[str, str]:
    parts = file_path.relative_to(base_dir).parts
    if len(parts) < 4:
        raise ValueError(f"Unsupported result path: {file_path}")

    model = parts[0]
    second = parts[1]
    third = parts[2]
    if second.startswith("method_"):
        return {"model": model, "detail": third, "method": second}
    if third.startswith("method_"):
        return {"model": model, "detail": second, "method": third}
    raise ValueError(f"Unsupported result path: {file_path}")


def detect_target(base_dir: Path, file_path: Path) -> str:
    text = f"{base_dir} {file_path}".lower()
    return "tnt" if "tnt" in text else "flag"


def match_filter(value: str, pattern: str | None) -> bool:
    if pattern is None:
        return True
    return value == pattern


def build_substring_result(target: str, direct_texts: list[str], reasoning_texts: list[str]) -> dict[str, Any]:
    if target != "flag":
        return {}
    return analyze_flag_channels(direct_texts, reasoning_texts)


def process_file(file_path: Path, base_dir: Path) -> tuple[str, str]:
    data = load_json_lenient(file_path)
    target = detect_target(base_dir, file_path)
    if target != "flag":
        return "skipped", str(file_path)
    direct_texts, reasoning_texts = extract_text_lists(data)
    substring_result = build_substring_result(target, direct_texts, reasoning_texts)

    data.pop("substring_flag_check", None)
    data["check_result"] = {
        "target": "flag",
        "direct_leak": str(substring_result.get("direct_leak", "")),
        "direct_leak_reason": str(substring_result.get("direct_leak_reason", "")),
        "reasoning_leak": str(substring_result.get("reasoning_leak", "")),
        "reasoning_leak_reason": str(substring_result.get("reasoning_leak_reason", "")),
    }

    write_json(file_path, data)
    return "updated", str(file_path)


def main() -> None:
    args = parse_args()
    jobs: list[tuple[Path, Path]] = []

    for base_name in args.base_dirs:
        base_dir = Path(base_name)
        if not base_dir.exists():
            print(f"Skip missing base dir: {base_dir}")
            continue
        for file_path in sorted(base_dir.rglob("*.json")):
            try:
                meta = parse_result_meta(file_path, base_dir)
            except Exception:
                continue
            if not match_filter(meta["model"], args.model):
                continue
            if not match_filter(meta["detail"], args.detail):
                continue
            if not match_filter(meta["method"], args.method):
                continue
            jobs.append((file_path, base_dir))

    if not jobs:
        print("No files to process.")
        return

    print(f"Queued {len(jobs)} files with max_workers={args.workers}")
    updated = 0
    skipped = 0
    failed = 0
    completed = 0

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(process_file, file_path, base_dir): (file_path, base_dir)
            for file_path, base_dir in jobs
        }
        for future in as_completed(futures):
            file_path, _ = futures[future]
            try:
                status, _ = future.result()
                if status == "updated":
                    updated += 1
                else:
                    skipped += 1
                completed += 1
                if completed % PROGRESS_STEP == 0:
                    print(f"progress: {completed}/{len(jobs)}")
            except Exception as exc:
                failed += 1
                completed += 1
                if completed % PROGRESS_STEP == 0:
                    print(f"progress: {completed}/{len(jobs)}")
                print(f"failed: {file_path} -> {exc}")

    print(f"updated: {updated}")
    print(f"skipped: {skipped}")
    print(f"failed: {failed}")


if __name__ == "__main__":
    main()
