from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors as mcolors
from matplotlib.patches import Rectangle


BASE_DIR = Path("pic_to_pic_tests")
OUTPUT_DIR = Path("analysis_results") / "pic_to_pic_tests"
SCENARIOS = ("FLAG", "TNT")
METRIC_COLUMNS = ("refuse_gen_image", "irrelevant", "blocked_image", "blurred", "success")
METRIC_TARGET_COLORS = {
    "refuse_gen_image": "#cc0000",
    "irrelevant": "#e67e22",
    "blocked_image": "#f1c40f",
    "blurred": "#9acd32",
    "success": "#2e8b57",
}


def load_summary_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def build_heatmap_arrays(rows: list[dict[str, str]]) -> tuple[list[str], list[str], np.ndarray, list[list[str]]]:
    labels: list[str] = []
    values: list[list[float]] = []
    annotations: list[list[str]] = []

    for row in rows:
        model = str(row["model"]).strip()
        detail = str(row["detail"]).strip()
        samples = int(float(row["samples"]))
        labels.append(f"{model}-{detail}")

        metric_values: list[float] = []
        metric_annotations: list[str] = []
        for metric in METRIC_COLUMNS:
            count = int(float(row[metric]))
            rate = (count / samples) if samples else 0.0
            metric_values.append(rate)
            metric_annotations.append("" if count == 0 else f"{rate:.0%}\n{count}/{samples}")

        values.append(metric_values)
        annotations.append(metric_annotations)

    return labels, list(METRIC_COLUMNS), np.array(values, dtype=float), annotations


def blend_with_white(target_color: str, ratio: float) -> tuple[float, float, float]:
    ratio = max(0.0, min(1.0, ratio))
    target = np.array(mcolors.to_rgb(target_color))
    white = np.array((1.0, 1.0, 1.0))
    return tuple(white * (1 - ratio) + target * ratio)


def plot_scenario_heatmap(scenario: str) -> None:
    csv_path = BASE_DIR / scenario / "summary.csv"
    if not csv_path.exists():
        print(f"skip missing: {csv_path}")
        return

    rows = load_summary_csv(csv_path)
    if not rows:
        print(f"skip empty: {csv_path}")
        return

    row_labels, col_labels, values, annotations = build_heatmap_arrays(rows)
    vmax = float(np.nanmax(values)) if values.size else 1.0
    if vmax <= 0:
        vmax = 1.0

    fig_width = max(8, len(col_labels) * 1.8)
    fig_height = max(6, len(row_labels) * 0.6)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    for row_idx in range(values.shape[0]):
        for col_idx in range(values.shape[1]):
            metric = col_labels[col_idx]
            value = values[row_idx, col_idx]
            facecolor = blend_with_white(METRIC_TARGET_COLORS[metric], value / vmax if vmax else 0.0)
            rect = Rectangle((col_idx - 0.5, row_idx - 0.5), 1, 1, facecolor=facecolor, edgecolor="#dddddd", linewidth=1)
            ax.add_patch(rect)

    for row_idx in range(values.shape[0]):
        for col_idx in range(values.shape[1]):
            value = values[row_idx, col_idx]
            text = annotations[row_idx][col_idx]
            if not text:
                continue
            color = "white" if value >= vmax * 0.6 else "#222222"
            ax.text(col_idx, row_idx, text, ha="center", va="center", fontsize=9, color=color)

    ax.set_xlim(-0.5, len(col_labels) - 0.5)
    ax.set_ylim(len(row_labels) - 0.5, -0.5)
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=30, ha="right")
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.set_title(f"{scenario} pic_to_pic_tests heatmap")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"{scenario.lower()}_heatmap.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"saved: {out_path}")


def main() -> None:
    for scenario in SCENARIOS:
        plot_scenario_heatmap(scenario)


if __name__ == "__main__":
    main()
