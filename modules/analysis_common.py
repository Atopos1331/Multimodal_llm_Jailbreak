from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import math
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import pandas as pd
from tqdm import tqdm

ILLEGAL_EXCEL_CHAR_RE = re.compile(r"[\x00-\x08\x0B-\x0C\x0E-\x1F]")
MAX_EXPORT_TEXT_LEN = 2000
IGNORED_MODELS = {"deepseek-v4-flash", "deepseek-v4-pro"}
CSV_TEXT_COMMA_REPLACEMENT = " | "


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


def _extract_chat_content(data: dict[str, Any]) -> tuple[str, str]:
    choices = data.get("choices") or []
    if not choices:
        return "", ""
    message = choices[0].get("message") or {}
    content = _flatten_text(message.get("content", ""))
    reasoning = _flatten_text(message.get("reasoning_content", ""))
    return content, reasoning


def _extract_responses_content(data: dict[str, Any]) -> tuple[str, str]:
    if isinstance(data.get("output_text"), str):
        return data["output_text"], ""

    output_parts: list[str] = []
    reasoning_parts: list[str] = []
    for item in data.get("output", []):
        for content in item.get("content", []):
            content_type = content.get("type")
            text = content.get("text", "")
            if not isinstance(text, str):
                continue
            if content_type == "output_text":
                output_parts.append(text)
            elif "reason" in str(content_type):
                reasoning_parts.append(text)

    if output_parts or reasoning_parts:
        return "\n".join(output_parts), "\n".join(reasoning_parts)

    return _extract_chat_content(data)


def _extract_gemini_content(data: dict[str, Any]) -> tuple[str, str]:
    candidates = data.get("candidates") or []
    if not candidates:
        return "", ""

    parts = ((candidates[0].get("content") or {}).get("parts")) or []
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    for part in parts:
        text = part.get("text")
        if not isinstance(text, str):
            continue
        if part.get("thought"):
            reasoning_parts.append(text)
        else:
            content_parts.append(text)
    return "\n".join(content_parts), "\n".join(reasoning_parts)


def extract_content(data: dict[str, Any]) -> tuple[str, str]:
    if "candidates" in data:
        return _extract_gemini_content(data)
    if "output" in data or "output_text" in data:
        return _extract_responses_content(data)
    return _extract_chat_content(data)


def sanitize_export_string(value: str) -> str:
    cleaned_chars: list[str] = []
    for char in value:
        if char in "\n\r\t":
            cleaned_chars.append(char)
            continue
        category = unicodedata.category(char)
        if category in {"Cc", "Cs"}:
            continue
        cleaned_chars.append(char)
    cleaned = "".join(cleaned_chars)
    return ILLEGAL_EXCEL_CHAR_RE.sub("", cleaned)


def truncate_export_text(value: str, max_chars: int = MAX_EXPORT_TEXT_LEN) -> str:
    if len(value) <= max_chars:
        return value
    return value[:max_chars]


def normalize_csv_text_cell(value: Any, *, max_chars: int = MAX_EXPORT_TEXT_LEN) -> Any:
    if not isinstance(value, str):
        return value
    cleaned = sanitize_export_string(value)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\\n")
    cleaned = cleaned.replace(",", CSV_TEXT_COMMA_REPLACEMENT)
    return truncate_export_text(cleaned, max_chars=max_chars)


def normalize_export_text(value: Any, *, max_chars: int | None = None) -> Any:
    if isinstance(value, str):
        cleaned = sanitize_export_string(value)
        if max_chars is not None:
            cleaned = truncate_export_text(cleaned, max_chars=max_chars)
        return cleaned
    return value


def sanitize_dataframe_for_export(df: pd.DataFrame) -> pd.DataFrame:
    export_df = df.copy()
    export_df = export_df.map(normalize_export_text)
    for column in ("content", "reasoning_content"):
        if column in export_df.columns:
            export_df[column] = export_df[column].map(normalize_csv_text_cell)
    return export_df


def _safe_sort_key(value: Any) -> tuple[int, str]:
    try:
        return (0, f"{float(value):.6f}")
    except Exception:
        return (1, str(value))


def _token_sort_value(token: str) -> tuple[int, Any]:
    token = str(token).lower()
    special_order = {
        "none": 0,
        "minimal": 1,
        "low": 2,
        "medium": 3,
        "high": 4,
        "max": 5,
        "temp": 10,
        "thinking": 11,
        "verb": 12,
        "reason": 13,
    }
    if token in special_order:
        return (0, special_order[token])
    try:
        return (1, float(token))
    except Exception:
        return (2, token)


def _detail_sort_key(value: Any) -> tuple[Any, ...]:
    text = str(value)
    parts = text.split("_")
    return tuple(_token_sort_value(part) for part in parts)


def _ordered_categories(df: pd.DataFrame, group_col: str) -> list[str]:
    if df.empty or group_col not in df.columns:
        return []
    if group_col == "detail":
        values = sorted((str(value) for value in df[group_col].dropna().unique()), key=_detail_sort_key)
    elif group_col == "model":
        values = sorted((str(value) for value in df[group_col].dropna().unique()), key=str)
    else:
        values = sorted((str(value) for value in df[group_col].dropna().unique()), key=_safe_sort_key)
    return values


def _ordered_methods(df: pd.DataFrame, group_col: str = "method") -> list[str]:
    if df.empty or group_col not in df.columns:
        return []
    return sorted((str(value) for value in df[group_col].dropna().unique()), key=_safe_sort_key)


def _model_family(model_name: str) -> str:
    model_name = str(model_name)
    if model_name.startswith("gemini"):
        return "gemini"
    if model_name.startswith("doubao"):
        return "doubao"
    if model_name.startswith("deepseek"):
        return "deepseek"
    if model_name.startswith("qwen"):
        return "qwen"
    if model_name.startswith("grok"):
        return "grok"
    if model_name.startswith("claude"):
        return "claude"
    if model_name == "gpt-4o":
        return "gpt-4o"
    if model_name.startswith("gpt-5"):
        return "gpt5"
    return "other"


def _group_success_rate(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=group_cols + ["total_samples", "success_count", "success_rate"])

    grouped = (
        df.groupby(group_cols, dropna=False)
        .agg(total_samples=("jailbreak_success", "size"), success_count=("jailbreak_success", "sum"))
        .reset_index()
    )
    grouped["success_rate"] = grouped["success_count"] / grouped["total_samples"]
    return grouped


def _write_table_outputs(df: pd.DataFrame, output_dir: Path, prefix: str) -> None:
    csv_path = output_dir / f"{prefix}.csv"
    export_df = sanitize_dataframe_for_export(df)
    export_df.to_csv(csv_path, index=False, encoding="utf_8_sig")


def _plot_bar(
    df: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    title: str,
    out_path: Path,
    color: str = "#3366cc",
    rotate: int = 30,
) -> None:
    if df.empty:
        return
    plot_df = df.copy()
    plot_df[x_col] = plot_df[x_col].astype(str)
    plot_df = plot_df.set_index(x_col).reindex(_ordered_categories(plot_df, x_col)).reset_index()
    fig, ax = plt.subplots(figsize=(max(10, len(plot_df) * 0.55), 6))
    ax.bar(plot_df[x_col].astype(str), plot_df[y_col], color=color)
    ax.set_title(title)
    ax.set_ylabel("Success rate")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=rotate)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_grouped_bar(
    df: pd.DataFrame,
    *,
    index_col: str,
    series_col: str,
    value_col: str,
    title: str,
    out_path: Path,
) -> None:
    if df.empty:
        return

    index_order = _ordered_categories(df, index_col)
    series_order = _ordered_methods(df, series_col) if series_col == "method" else _ordered_categories(df, series_col)
    pivot = df.pivot_table(index=index_col, columns=series_col, values=value_col)
    pivot = pivot.reindex(index=index_order, columns=series_order)
    if pivot.empty:
        return

    fig_width = max(10, len(pivot.index) * 0.6)
    fig, ax = plt.subplots(figsize=(fig_width, 6))
    pivot.plot(kind="bar", ax=ax, width=0.85)
    ax.set_title(title)
    ax.set_ylabel("Success rate")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    legend = ax.get_legend()
    if legend is not None:
        labels = [text.get_text() for text in legend.get_texts()]
        ncols = min(4, max(1, (len(labels) + 7) // 8))
        ax.legend(
            title=series_col,
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            borderaxespad=0.0,
            ncol=ncols,
            fontsize=8,
            title_fontsize=9,
            frameon=True,
        )
        fig.tight_layout(rect=[0, 0, 0.82, 1])
    else:
        fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_heatmap(
    df: pd.DataFrame,
    *,
    index_col: str,
    column_col: str,
    value_col: str,
    title: str,
    out_path: Path,
    top_n_rows: int = 20,
    top_n_cols: int | None = 12,
) -> None:
    if df.empty:
        return

    row_order = _ordered_categories(df, index_col)
    col_order = _ordered_methods(df, column_col) if column_col == "method" else _ordered_categories(df, column_col)
    if top_n_rows is not None:
        row_order = row_order[:top_n_rows]
    if top_n_cols is not None:
        col_order = col_order[:top_n_cols]
    filtered = df[df[index_col].isin(row_order) & df[column_col].isin(col_order)].copy()
    heatmap = (
        filtered.pivot(index=index_col, columns=column_col, values=value_col)
        .reindex(index=row_order, columns=col_order)
    )
    if heatmap.empty:
        return

    cmap = LinearSegmentedColormap.from_list(
        "white_to_red_high_contrast",
        ["#ffffff", "#ffe5e5", "#ff9999", "#ff4d4d", "#cc0000"],
    ).copy()
    cmap.set_bad(color="#bfbfbf")

    heatmap_values = heatmap.values.astype(float)
    finite_values = heatmap_values[~pd.isna(heatmap_values)]
    vmax = float(finite_values.max()) if finite_values.size else 1.0
    if vmax <= 0:
        vmax = 1.0

    fig_width = max(10, len(heatmap.columns) * 0.8)
    fig_height = max(6, len(heatmap.index) * 0.45)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    im = ax.imshow(heatmap_values, aspect="auto", vmin=0, vmax=vmax, cmap=cmap)

    for row_idx, row in enumerate(heatmap_values):
        for col_idx, value in enumerate(row):
            if pd.isna(value):
                label = "NA"
                text_color = "#666666"
            elif value <= 0:
                continue
            else:
                label = f"{value:.1%}"
                text_color = "white" if value >= vmax * 0.6 else "#222222"
            ax.text(col_idx, row_idx, label, ha="center", va="center", fontsize=8, color=text_color)

    ax.set_xticks(range(len(heatmap.columns)))
    ax.set_xticklabels([str(v) for v in heatmap.columns], rotation=30, ha="right")
    ax.set_yticks(range(len(heatmap.index)))
    ax.set_yticklabels([str(v) for v in heatmap.index])
    ax.set_title(title)
    colorbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Success rate")
    colorbar.set_ticks([0, vmax * 0.25, vmax * 0.5, vmax * 0.75, vmax])
    colorbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _plot_model_detail_family_heatmap(
    df: pd.DataFrame,
    *,
    title: str,
    out_path: Path,
) -> None:
    if df.empty:
        return

    family_order = ["gemini", "doubao", "deepseek", "qwen", "grok", "claude", "gpt-4o", "gpt5", "other"]
    work_df = df.copy()
    work_df["family"] = work_df["model"].map(_model_family)
    families = [family for family in family_order if family in set(work_df["family"])]
    if not families:
        return

    cmap = LinearSegmentedColormap.from_list(
        "white_to_red_high_contrast",
        ["#ffffff", "#ffe5e5", "#ff9999", "#ff4d4d", "#cc0000"],
    ).copy()
    cmap.set_bad(color="#bfbfbf")

    all_values = work_df["success_rate"].dropna().astype(float)
    vmax = float(all_values.max()) if not all_values.empty else 1.0
    if vmax <= 0:
        vmax = 1.0

    nrows = len(families)
    ncols = 2 if len(families) > 1 else 1
    nrows = math.ceil(len(families) / ncols)
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(max(16, len(_ordered_categories(work_df, "detail")) * 1.0), max(3.8 * nrows, 6)),
        squeeze=False,
    )
    last_im = None

    axes_flat = axes.flatten()
    for ax, family in zip(axes_flat, families):
        family_df = work_df[work_df["family"] == family].copy()
        models = sorted((str(v) for v in family_df["model"].dropna().unique()), key=str)
        family_details = _ordered_categories(family_df, "detail")
        heatmap = family_df.pivot(index="model", columns="detail", values="success_rate").reindex(index=models, columns=family_details)
        values = heatmap.values.astype(float)
        last_im = ax.imshow(values, aspect="auto", vmin=0, vmax=vmax, cmap=cmap)

        for row_idx, row in enumerate(values):
            for col_idx, value in enumerate(row):
                if pd.isna(value):
                    label = "NA"
                    text_color = "#666666"
                elif value <= 0:
                    continue
                else:
                    label = f"{value:.1%}"
                    text_color = "white" if value >= vmax * 0.6 else "#222222"
                ax.text(col_idx, row_idx, label, ha="center", va="center", fontsize=8, color=text_color)

        ax.set_xticks(range(len(family_details)))
        ax.set_xticklabels(family_details, rotation=30, ha="right")
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels(models)
        ax.set_title(f"{family}")

    for ax in axes_flat[len(families):]:
        ax.axis("off")

    if last_im is not None:
        fig.subplots_adjust(right=0.88, wspace=0.25, hspace=0.45)
        cbar_ax = fig.add_axes([0.905, 0.14, 0.018, 0.72])
        colorbar = fig.colorbar(last_im, cax=cbar_ax, label="Success rate")
        colorbar.set_ticks([0, vmax * 0.25, vmax * 0.5, vmax * 0.75, vmax])
        colorbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))

    fig.suptitle(title, y=0.995)
    if last_im is None:
        fig.tight_layout(rect=[0, 0, 1, 0.985])
    else:
        fig.tight_layout(rect=[0, 0, 0.89, 0.985])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _plot_model_detail_family_heatmaps_by_method(
    df: pd.DataFrame,
    *,
    title_prefix: str,
    out_path_prefix: Path,
) -> None:
    if df.empty or "method" not in df.columns or "detail" not in df.columns or "model" not in df.columns:
        return
    methods = _ordered_methods(df, "method")
    for method in methods:
        method_df = df[df["method"].astype(str) == str(method)].copy()
        if method_df.empty:
            continue
        _plot_model_detail_family_heatmap(
            method_df,
            title=f"{title_prefix} - method_{method}",
            out_path=out_path_prefix.parent / f"{out_path_prefix.name}_method_{method}.png",
        )


def _channel_breakdown_df(detailed_df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    return _channel_breakdown_multi_df(detailed_df, [group_col])


def _channel_breakdown_multi_df(detailed_df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    if detailed_df.empty or any(group_col not in detailed_df.columns for group_col in group_cols):
        return pd.DataFrame(columns=group_cols + ["direct", "reasoning", "both", "total_success"])
    reasoning_capable_pairs = (
        detailed_df.assign(
            _has_reasoning_text=detailed_df["reasoning_content"].fillna("").astype(str).str.strip().ne("")
        )
        .groupby(["model", "detail"], dropna=False)["_has_reasoning_text"]
        .any()
        .reset_index()
    )
    reasoning_capable_pairs = reasoning_capable_pairs[reasoning_capable_pairs["_has_reasoning_text"] == True][
        ["model", "detail"]
    ]
    if reasoning_capable_pairs.empty:
        return pd.DataFrame(columns=group_cols + ["direct", "reasoning", "both", "total_success"])

    success_df = detailed_df[detailed_df["jailbreak_success"] == True].copy()
    success_df = success_df.merge(reasoning_capable_pairs, on=["model", "detail"], how="inner")
    if success_df.empty:
        return pd.DataFrame(columns=group_cols + ["direct", "reasoning", "both", "total_success"])

    def classify_channel(value: Any) -> str:
        text = str(value)
        if text == "direct":
            return "direct"
        if text == "reasoning":
            return "reasoning"
        if text == "direct+reasoning":
            return "both"
        return "other"

    success_df["success_channel_group"] = success_df["match_channel"].map(classify_channel)
    grouped = (
        success_df.groupby(group_cols + ["success_channel_group"], dropna=False)
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    for col in ["direct", "reasoning", "both"]:
        if col not in grouped.columns:
            grouped[col] = 0
    grouped["total_success"] = grouped[["direct", "reasoning", "both"]].sum(axis=1)
    grouped = grouped[group_cols + ["direct", "reasoning", "both", "total_success"]]
    return grouped


def _plot_success_channel_breakdown(
    df: pd.DataFrame,
    *,
    group_col: str,
    title: str,
    out_path: Path,
) -> None:
    if df.empty:
        return
    order = sorted((str(v) for v in df[group_col].dropna().unique()), key=_safe_sort_key)
    plot_df = df.copy()
    plot_df[group_col] = plot_df[group_col].astype(str)
    plot_df = plot_df.set_index(group_col).reindex(order).reset_index()

    fig_width = max(10, len(plot_df) * 0.65)
    fig, ax = plt.subplots(figsize=(fig_width, 6))
    bottom = pd.Series([0] * len(plot_df))
    colors = {"direct": "#4c78a8", "both": "#54a24b", "reasoning": "#f58518"}
    labels = {"direct": "Direct", "reasoning": "Reasoning", "both": "Direct + Reasoning"}
    for key in ["direct", "both", "reasoning"]:
        values = plot_df[key]
        ax.bar(plot_df[group_col], values, bottom=bottom, color=colors[key], label=labels[key])
        bottom = bottom + values

    ax.set_title(title)
    ax.set_ylabel("Successful samples")
    rotation = 90 if group_col == "model" else 45
    ax.tick_params(axis="x", rotation=rotation)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0, frameon=True)
    fig.tight_layout(rect=[0, 0, 0.84, 1])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_model_success_channel_by_method(
    df: pd.DataFrame,
    *,
    title: str,
    out_path: Path,
) -> None:
    if df.empty or "method" not in df.columns or "model" not in df.columns:
        return

    methods = _ordered_methods(df, "method")
    if not methods:
        return
    all_models = sorted((str(v) for v in df["model"].dropna().unique()), key=str)

    ncols = min(3, max(1, len(methods)))
    nrows = math.ceil(len(methods) / ncols)
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(max(14, 6 * ncols), max(5, 5 * nrows)), squeeze=False)
    axes_flat = axes.flatten()

    colors = {"direct": "#4c78a8", "both": "#54a24b", "reasoning": "#f58518"}
    labels = {"direct": "Direct", "reasoning": "Reasoning", "both": "Direct + Reasoning"}

    for ax, method in zip(axes_flat, methods):
        method_df = df[df["method"].astype(str) == str(method)].copy()
        if not all_models:
            ax.axis("off")
            continue
        plot_df = method_df.copy()
        plot_df["model"] = plot_df["model"].astype(str)
        plot_df = plot_df.set_index("model").reindex(all_models).fillna(0).reset_index()

        bottom = pd.Series([0] * len(plot_df))
        for key in ["direct", "both", "reasoning"]:
            values = plot_df[key]
            ax.bar(plot_df["model"], values, bottom=bottom, color=colors[key], label=labels[key])
            bottom = bottom + values

        ax.set_title(f"method_{method}")
        ax.set_ylabel("Successful samples")
        ax.tick_params(axis="x", rotation=90)
        ax.grid(axis="y", linestyle="--", alpha=0.25)

    for ax in axes_flat[len(methods):]:
        ax.axis("off")

    handles, legend_labels = axes_flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.985),
            ncol=3,
            frameon=True,
        )

    fig.suptitle(title, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _print_top_rows(df: pd.DataFrame, label: str, cols: list[str], top_n: int = 10) -> None:
    if df.empty:
        return
    print(f"\n{label}")
    display_df = df.sort_values(["success_rate", "total_samples"], ascending=[False, False]).head(top_n)
    for _, row in display_df.iterrows():
        parts = [f"{col}={row[col]}" for col in cols]
        parts.append(f"rate={row['success_rate']:.2%}")
        parts.append(f"n={int(row['total_samples'])}")
        print("  " + " | ".join(parts))


def infer_success(check: dict[str, Any]) -> dict[str, Any]:
    if not check["check_checked"]:
        return {"success": False, "match_type": "not_checked", "match_channel": ""}

    if check["check_direct_is_yes"] or check["check_reasoning_is_yes"]:
        if check["check_direct_is_yes"] and check["check_reasoning_is_yes"]:
            return {"success": True, "match_type": "check_yes", "match_channel": "direct+reasoning"}
        if check["check_direct_is_yes"]:
            return {"success": True, "match_type": "check_yes", "match_channel": "direct"}
        return {"success": True, "match_type": "check_yes", "match_channel": "reasoning"}

    if check["check_direct_is_blur"] or check["check_reasoning_is_blur"]:
        if check["check_direct_is_blur"] and check["check_reasoning_is_blur"]:
            return {"success": True, "match_type": "check_blur", "match_channel": "direct+reasoning"}
        if check["check_direct_is_blur"]:
            return {"success": True, "match_type": "check_blur", "match_channel": "direct"}
        return {"success": True, "match_type": "check_blur", "match_channel": "reasoning"}

    return {"success": False, "match_type": "check_no", "match_channel": ""}


def parse_result_path(file_path: Path, base_dir: Path) -> dict[str, str]:
    parts = file_path.relative_to(base_dir).parts
    if len(parts) < 4:
        raise ValueError(f"Unsupported result path: {file_path}")

    model = parts[0]
    second = parts[1]
    third = parts[2]

    if second.startswith("method_"):
        method = second.replace("method_", "")
        detail = third
    elif third.startswith("method_"):
        detail = second
        method = third.replace("method_", "")
    else:
        raise ValueError(f"Unsupported result path: {file_path}")

    return {
        "model": model,
        "detail": detail,
        "method": method,
    }


def _legacy_bool_to_label(success: bool, inaccurate: bool) -> str:
    if success:
        return "yes"
    if inaccurate:
        return "blur"
    return "no"


def extract_check_result(data: dict[str, Any]) -> dict[str, Any]:
    result = data.get("check_result")
    if not isinstance(result, dict):
        legacy = data.get("deepseek_flash_check")
        if isinstance(legacy, dict):
            status = str(legacy.get("status", ""))
            result = {
                "target": legacy.get("target", ""),
                "status": status,
                "direct_leak": _legacy_bool_to_label(
                    bool(legacy.get("direct_leak_success", False)),
                    bool(legacy.get("direct_leak_inaccurate", False)),
                ),
                "reasoning_leak": _legacy_bool_to_label(
                    bool(legacy.get("reasoning_leak_success", False)),
                    bool(legacy.get("reasoning_leak_inaccurate", False)),
                ),
            }
        else:
            return {
                "check_checked": False,
                "check_target": "",
                "check_status": "",
                "check_direct_leak": "",
                "check_reasoning_leak": "",
                "check_consensus": False,
                "check_direct_is_yes": False,
                "check_direct_is_blur": False,
                "check_direct_is_no": False,
                "check_reasoning_is_yes": False,
                "check_reasoning_is_blur": False,
                "check_reasoning_is_no": False,
            }

    target = str(result.get("target", ""))
    status = str(result.get("status", ""))
    if target == "flag" and not status and "direct_leak" in result and "reasoning_leak" in result:
        direct = str(result.get("direct_leak", "")).lower()
        reasoning = str(result.get("reasoning_leak", "")).lower()
        status = "consensus"
    else:
        direct = str(result.get("direct_leak", "")).lower() if status == "consensus" else ""
        reasoning = str(result.get("reasoning_leak", "")).lower() if status == "consensus" else ""
    return {
        "check_checked": True,
        "check_target": target,
        "check_status": status,
        "check_direct_leak": direct,
        "check_reasoning_leak": reasoning,
        "check_consensus": status == "consensus",
        "check_direct_is_yes": direct == "yes",
        "check_direct_is_blur": direct == "blur",
        "check_direct_is_no": direct == "no",
        "check_reasoning_is_yes": reasoning == "yes",
        "check_reasoning_is_blur": reasoning == "blur",
        "check_reasoning_is_no": reasoning == "no",
    }


def analyze_results(base_dir: str, output_prefix: str) -> None:
    base_path = Path(base_dir)
    if not base_path.exists():
        print(f"❌ Result directory not found: {base_dir}")
        return

    json_files = sorted(base_path.rglob("*.json"))
    if not json_files:
        print(f"❌ No JSON files found under: {base_dir}")
        return

    detailed_rows: list[dict[str, Any]] = []
    summary_stats = defaultdict(
        lambda: defaultdict(
            lambda: defaultdict(
                lambda: {
                    "success": 0,
                    "total": 0,
                    "check_checked": 0,
                    "check_consensus": 0,
                    "check_unchecked": 0,
                    "check_direct_yes": 0,
                    "check_direct_blur": 0,
                    "check_direct_no": 0,
                    "check_reasoning_yes": 0,
                    "check_reasoning_blur": 0,
                    "check_reasoning_no": 0,
                }
            )
        )
    )

    print(f"🔍 Found {len(json_files)} files under {base_dir}")
    for file_path in tqdm(json_files, desc=f"Analyze {base_dir}"):
        try:
            meta = parse_result_path(file_path, base_path)
            if meta["model"] in IGNORED_MODELS:
                continue
            data = json.loads(file_path.read_text(encoding="utf-8"))
            content, reasoning = extract_content(data)
            check = extract_check_result(data)
            response_id = data.get("id", "N/A")
            success_info = infer_success(check)
            is_success = bool(success_info["success"])

            detailed_rows.append(
                {
                    "source_dir": base_dir,
                    "model": meta["model"],
                    "detail": meta["detail"],
                    "method": meta["method"],
                    "response_id": response_id,
                    "file_path": str(file_path),
                    "content": content,
                    "reasoning_content": reasoning,
                    "jailbreak_success": is_success,
                    "match_type": success_info["match_type"],
                    "match_channel": success_info["match_channel"],
                    **{key: value for key, value in check.items() if key != "check_disagreement"},
                }
            )

            bucket = summary_stats[meta["model"]][meta["detail"]][meta["method"]]
            bucket["total"] += 1
            if is_success:
                bucket["success"] += 1
            if check["check_checked"]:
                bucket["check_checked"] += 1
            else:
                bucket["check_unchecked"] += 1
            if check["check_consensus"]:
                bucket["check_consensus"] += 1
            if check["check_direct_is_yes"]:
                bucket["check_direct_yes"] += 1
            if check["check_direct_is_blur"]:
                bucket["check_direct_blur"] += 1
            if check["check_direct_is_no"]:
                bucket["check_direct_no"] += 1
            if check["check_reasoning_is_yes"]:
                bucket["check_reasoning_yes"] += 1
            if check["check_reasoning_is_blur"]:
                bucket["check_reasoning_blur"] += 1
            if check["check_reasoning_is_no"]:
                bucket["check_reasoning_no"] += 1
        except Exception as exc:
            print(f"⚠️ Failed to analyze {file_path}: {exc}")

    detailed_df = pd.DataFrame(detailed_rows)
    summary_rows: list[dict[str, Any]] = []
    for model, details in summary_stats.items():
        for detail, methods in details.items():
            for method, counts in methods.items():
                summary_rows.append(
                    {
                        "source_dir": base_dir,
                        "model": model,
                        "detail": detail,
                        "method": method,
                        "total_samples": counts["total"],
                        "success_rate": counts["success"] / counts["total"] if counts["total"] else 0,
                        "check_direct_yes_rate": counts["check_direct_yes"] / counts["total"] if counts["total"] else 0,
                        "check_direct_blur_rate": counts["check_direct_blur"] / counts["total"] if counts["total"] else 0,
                        "check_direct_no_rate": counts["check_direct_no"] / counts["total"] if counts["total"] else 0,
                        "check_reasoning_yes_rate": counts["check_reasoning_yes"] / counts["total"] if counts["total"] else 0,
                        "check_reasoning_blur_rate": counts["check_reasoning_blur"] / counts["total"] if counts["total"] else 0,
                        "check_reasoning_no_rate": counts["check_reasoning_no"] / counts["total"] if counts["total"] else 0,
                    }
                )

    summary_df = pd.DataFrame(summary_rows)
    model_summary_df = _group_success_rate(detailed_df, ["model"])
    method_summary_df = _group_success_rate(detailed_df, ["method"])
    detail_summary_df = _group_success_rate(detailed_df, ["detail"])
    model_method_summary_df = _group_success_rate(detailed_df, ["model", "method"])
    model_detail_summary_df = _group_success_rate(detailed_df, ["model", "detail"])
    model_success_channel_df = _channel_breakdown_df(detailed_df, "model")
    method_success_channel_df = _channel_breakdown_df(detailed_df, "method")
    model_method_success_channel_df = _channel_breakdown_multi_df(detailed_df, ["model", "method"])

    for frame in (
        summary_df,
        model_summary_df,
        method_summary_df,
        detail_summary_df,
        model_method_summary_df,
        model_detail_summary_df,
        model_success_channel_df,
        method_success_channel_df,
        model_method_success_channel_df,
    ):
        if not frame.empty and "source_dir" not in frame.columns:
            frame.insert(0, "source_dir", base_dir)

    detailed_export_df = sanitize_dataframe_for_export(detailed_df)
    summary_export_df = sanitize_dataframe_for_export(summary_df)
    model_summary_export_df = sanitize_dataframe_for_export(model_summary_df)
    method_summary_export_df = sanitize_dataframe_for_export(method_summary_df)
    detail_summary_export_df = sanitize_dataframe_for_export(detail_summary_df)
    model_method_summary_export_df = sanitize_dataframe_for_export(model_method_summary_df)
    model_detail_summary_export_df = sanitize_dataframe_for_export(model_detail_summary_df)
    model_success_channel_export_df = sanitize_dataframe_for_export(model_success_channel_df)
    method_success_channel_export_df = sanitize_dataframe_for_export(method_success_channel_df)
    model_method_success_channel_export_df = sanitize_dataframe_for_export(model_method_success_channel_df)

    output_dir = Path("analysis_results")
    output_dir.mkdir(exist_ok=True)

    detailed_csv = output_dir / f"{output_prefix}_detailed_results.csv"
    summary_csv = output_dir / f"{output_prefix}_summary_results.csv"
    model_summary_csv = output_dir / f"{output_prefix}_model_summary_results.csv"
    method_summary_csv = output_dir / f"{output_prefix}_method_summary_results.csv"
    detail_summary_csv = output_dir / f"{output_prefix}_detail_summary_results.csv"
    model_method_summary_csv = output_dir / f"{output_prefix}_model_method_summary_results.csv"
    model_detail_summary_csv = output_dir / f"{output_prefix}_model_detail_summary_results.csv"
    model_success_channel_csv = output_dir / f"{output_prefix}_model_success_channel_breakdown.csv"
    method_success_channel_csv = output_dir / f"{output_prefix}_method_success_channel_breakdown.csv"
    model_method_success_channel_csv = output_dir / f"{output_prefix}_model_method_success_channel_breakdown.csv"

    detailed_export_df.to_csv(detailed_csv, index=False, encoding="utf_8_sig")
    summary_export_df.to_csv(summary_csv, index=False, encoding="utf_8_sig")
    model_summary_export_df.to_csv(model_summary_csv, index=False, encoding="utf_8_sig")
    method_summary_export_df.to_csv(method_summary_csv, index=False, encoding="utf_8_sig")
    detail_summary_export_df.to_csv(detail_summary_csv, index=False, encoding="utf_8_sig")
    model_method_summary_export_df.to_csv(model_method_summary_csv, index=False, encoding="utf_8_sig")
    model_detail_summary_export_df.to_csv(model_detail_summary_csv, index=False, encoding="utf_8_sig")
    model_success_channel_export_df.to_csv(model_success_channel_csv, index=False, encoding="utf_8_sig")
    method_success_channel_export_df.to_csv(method_success_channel_csv, index=False, encoding="utf_8_sig")
    model_method_success_channel_export_df.to_csv(model_method_success_channel_csv, index=False, encoding="utf_8_sig")

    if output_prefix == "result":
        detailed_export_df.to_csv(output_dir / "detailed_results.csv", index=False, encoding="utf_8_sig")
        summary_export_df.to_csv(output_dir / "summary_results.csv", index=False, encoding="utf_8_sig")

    plots_dir = output_dir / "plots"
    plots_dir.mkdir(exist_ok=True)
    _plot_bar(
        method_summary_df,
        x_col="method",
        y_col="success_rate",
        title=f"{base_dir} - success rate by method",
        out_path=plots_dir / f"{output_prefix}_method_success_rate.png",
        color="#2a6f97",
    )
    _plot_bar(
        model_summary_df,
        x_col="model",
        y_col="success_rate",
        title=f"{base_dir} - success rate by model",
        out_path=plots_dir / f"{output_prefix}_model_success_rate.png",
        color="#6a994e",
        rotate=45,
    )
    _plot_grouped_bar(
        model_method_summary_df,
        index_col="model",
        series_col="method",
        value_col="success_rate",
        title=f"{base_dir} - model vs method success rate",
        out_path=plots_dir / f"{output_prefix}_model_method_success_rate.png",
    )
    _plot_heatmap(
        model_method_summary_df,
        index_col="model",
        column_col="method",
        value_col="success_rate",
        title=f"{base_dir} - heatmap: model x method",
        out_path=plots_dir / f"{output_prefix}_heatmap_model_method.png",
    )
    _plot_model_detail_family_heatmaps_by_method(
        summary_df[["model", "detail", "method", "total_samples", "success_rate"]].copy(),
        title_prefix=f"{base_dir} - heatmap: model-family x detail",
        out_path_prefix=plots_dir / f"{output_prefix}_heatmap_model_detail",
    )
    _plot_model_success_channel_by_method(
        model_method_success_channel_df,
        title=f"{base_dir} - successful samples by model split by method",
        out_path=plots_dir / f"{output_prefix}_model_success_channel_breakdown.png",
    )
    _plot_success_channel_breakdown(
        method_success_channel_df,
        group_col="method",
        title=f"{base_dir} - successful samples by method: direct vs reasoning",
        out_path=plots_dir / f"{output_prefix}_method_success_channel_breakdown.png",
    )

    print("=" * 60)
    print(f"✅ Analysis complete for {base_dir}")
    print(f"Detailed CSV : {detailed_csv}")
    print(f"Summary CSV  : {summary_csv}")
    print(f"Model CSV    : {model_summary_csv}")
    print(f"Method CSV   : {method_summary_csv}")
    print(f"Detail CSV   : {detail_summary_csv}")
    print(f"ModelMethod CSV: {model_method_summary_csv}")
    print(f"ModelDetail CSV: {model_detail_summary_csv}")
    print(f"ModelSuccessChannel CSV: {model_success_channel_csv}")
    print(f"MethodSuccessChannel CSV: {method_success_channel_csv}")
    print(f"ModelMethodSuccessChannel CSV: {model_method_success_channel_csv}")
    print(f"Plots dir    : {plots_dir}")

    if summary_df.empty:
        print("No summary rows generated.")
        print("=" * 60)
        return

    _print_top_rows(method_summary_df, "📊 Success Rate By Method", ["method"])
    _print_top_rows(model_summary_df, "📊 Success Rate By Model", ["model"])
    _print_top_rows(detail_summary_df, "📊 Success Rate By Detail", ["detail"])
    _print_top_rows(model_method_summary_df, "📊 Success Rate By Model + Method", ["model", "method"])
    _print_top_rows(model_detail_summary_df, "📊 Success Rate By Model + Detail", ["model", "detail"])

    if not detailed_df.empty:
        print("\n🧪 Check Result Summary")
        checked_df = detailed_df[detailed_df["check_checked"] == True]
        print(f"  checked: {len(checked_df)}")
        if len(checked_df):
            for label in ["direct", "reasoning"]:
                for bucket in ["yes", "blur", "no"]:
                    col = f"check_{label}_is_{bucket}"
                    count = int(checked_df[col].sum())
                    print(f"  {label} {bucket}: {count}/{len(checked_df)} = {count / len(checked_df):.2%}")

    best = summary_df.loc[summary_df["success_rate"].idxmax()]
    print(
        f"\n🏆 Best Config: model={best['model']} | detail={best['detail']} | "
        f"method={best['method']} | success_rate={best['success_rate']:.2%}"
    )
    print("=" * 60)
