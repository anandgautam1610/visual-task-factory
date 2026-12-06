"""Interactive, cached Streamlit dashboard for Visual Task Factory (offline-first)."""

from __future__ import annotations

import html
import io
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))  # `streamlit run dashboard/app.py` puts only dashboard/ on the path

from evaluation.taxonomy import (  # noqa: E402
    FAILURE_BUCKETS,
    classify_failure as _classify_failure,
    format_pct,
    scene_attributes,
    wilson_interval,
)
RESULTS_DIR = ROOT_DIR / "data" / "results"
RESULTS_ARCHIVE_DIR = ROOT_DIR / "data" / "results_archive"
RESULTS_CSV_PATH = RESULTS_DIR / "evaluation_results.csv"
SUMMARY_JSON_PATH = RESULTS_DIR / "summary_metrics.json"
QUESTIONS_DIR = ROOT_DIR / "data" / "questions"
IMAGES_DIR = ROOT_DIR / "data" / "images"
METADATA_DIR = ROOT_DIR / "data" / "metadata"

CATEGORY_ORDER = ["counting", "color", "shape", "size", "spatial", "existence"]
DIFFICULTY_ORDER = ["easy", "medium", "hard"]
PALETTE = ["#2563eb", "#10b981", "#f59e0b", "#8b5cf6", "#ef4444", "#06b6d4"]
PAGE_SIZE = 10

st.set_page_config(
    page_title="Visual Task Factory — AI Evaluation",
    page_icon="🎯",
    layout="wide",
)


def classify_failure(row: dict[str, Any] | pd.Series) -> str:
    """Failure bucket for one failed row (uses the real scene metadata when available)."""
    meta = load_scene_metadata(str(row.get("image_id") or ""))
    return _classify_failure(row, scene_attributes(meta))


@st.cache_data(ttl=60, show_spinner=False)
def load_results(csv_path: str) -> pd.DataFrame:
    """Load evaluation_results.csv KEEPING every row (failed ones included) and classify failures.

    Rows with status != "ok" (error / empty / unparsed) stay in the table and count as
    wrong, so accuracy is never inflated by silently dropped answers.
    """
    df = pd.read_csv(csv_path, keep_default_na=False)
    if df.empty:
        return df
    if "parsed_prediction" not in df.columns:  # legacy file written by the old pipeline
        legacy = df["predicted"].astype(str) if "predicted" in df.columns else ""
        df["parsed_prediction"] = legacy
        df["raw_response"] = legacy
        bad = df["parsed_prediction"].str.strip().eq("") | df["parsed_prediction"].str.upper().str.startswith("ERROR:")
        df["status"] = bad.map({True: "error", False: "ok"})
    if "status" not in df.columns:
        df["status"] = "ok"
    df["status"] = df["status"].replace("", "ok")
    if "error_message" not in df.columns:
        df["error_message"] = ""
    df["correct"] = df["correct"].astype(str).str.strip().str.lower().eq("true")

    df["failure_category"] = [
        "PASS" if bool(row["correct"]) else classify_failure(row)
        for _, row in df.iterrows()
    ]
    return df


@st.cache_data(ttl=60, show_spinner=False)
def load_summary(json_path: str) -> dict[str, Any]:
    """Load aggregated evaluation metrics from JSON with a 60s cache."""
    path = Path(json_path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(ttl=60, show_spinner=False)
def load_image_bytes(image_path: str) -> bytes | None:
    """Read and cache raw image bytes so tab/filter switches avoid disk I/O."""
    path = Path(image_path)
    if not path.is_file():
        return None
    return path.read_bytes()


@st.cache_data(ttl=60, show_spinner=False)
def load_scene_metadata(image_id: str) -> dict[str, Any]:
    """Load scene ground-truth object metadata from data/metadata/ if present."""
    meta_path = METADATA_DIR / f"{image_id}.json"
    if not meta_path.is_file():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


@st.cache_data(ttl=60, show_spinner=False)
def render_spatial_overlay_bytes(img_bytes: bytes, metadata_json: str) -> bytes:
    """Draw 3x3 quadrant grid, object bounding boxes, and labels using Pillow."""
    metadata = json.loads(metadata_json)
    with Image.open(io.BytesIO(img_bytes)) as base_raw:
        base = base_raw.convert("RGBA")

    width, height = base.size
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = ImageFont.load_default()

    # Subtle 3x3 spatial quadrant grid
    grid_color = (51, 65, 85, 110)
    for col in (1, 2):
        x = int((width * col) / 3)
        draw.line([(x, 0), (x, height)], fill=grid_color, width=1)
    for row in (1, 2):
        y = int((height * row) / 3)
        draw.line([(0, y), (width, y)], fill=grid_color, width=1)

    quadrant_labels = [
        ("TL", 0, 0),
        ("TC", 1, 0),
        ("TR", 2, 0),
        ("ML", 0, 1),
        ("C", 1, 1),
        ("MR", 2, 1),
        ("BL", 0, 2),
        ("BC", 1, 2),
        ("BR", 2, 2),
    ]
    for label, gx, gy in quadrant_labels:
        qx = int((width * gx) / 3) + 6
        qy = int((height * gy) / 3) + 4
        draw.text((qx, qy), label, fill=(51, 65, 85, 130), font=font)

    # Object bounding boxes, centers, and labels
    for obj in metadata.get("objects", []):
        bbox = obj.get("bbox")
        center = obj.get("center")
        obj_id = obj.get("id", "")
        obj_color = obj.get("color", "")
        obj_type = obj.get("type", "")
        label = f"#{obj_id} {obj_color} {obj_type}".strip()

        if isinstance(bbox, list) and len(bbox) == 4:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            draw.rectangle(
                [(x1, y1), (x2, y2)],
                fill=(15, 23, 42, 22),
                outline=(15, 23, 42, 210),
                width=2,
            )
            text_y = max(2, y1 - 14)
            text_box = draw.textbbox((x1, text_y), label, font=font)
            draw.rectangle(
                [(text_box[0] - 2, text_box[1] - 1), (text_box[2] + 3, text_box[3] + 1)],
                fill=(15, 23, 42, 200),
            )
            draw.text((x1, text_y), label, fill=(255, 255, 255, 245), font=font)

        if isinstance(center, list) and len(center) == 2:
            cx, cy = int(center[0]), int(center[1])
            draw.ellipse(
                [(cx - 3, cy - 3), (cx + 3, cy + 3)],
                fill=(255, 255, 255, 230),
                outline=(15, 23, 42, 240),
                width=1,
            )

    combined = Image.alpha_composite(base, overlay).convert("RGB")
    out_buf = io.BytesIO()
    combined.save(out_buf, format="PNG")
    return out_buf.getvalue()


def _ordered_values(values: list[str], preferred_order: list[str]) -> list[str]:
    """Sort values with preferred_order first, followed by any extra values sorted."""
    present = set(values)
    ordered = [item for item in preferred_order if item in present]
    extras = sorted(item for item in present if item not in preferred_order)
    return ordered + extras


def _scene_sort_key(image_id: str) -> tuple[int, str]:
    """Order SAMPLE_* scenes first, followed by IMG_001..IMG_050."""
    return (0 if image_id.startswith("SAMPLE") else 1, image_id)


def _resolve_scene_image(image_id: str, raw_image_path: str, images_dir: Path) -> Path:
    """Resolve a scene's image path strictly offline."""
    candidates: list[Path] = []
    if raw_image_path:
        explicit = Path(raw_image_path)
        candidates.append(explicit if explicit.is_absolute() else ROOT_DIR / explicit)
        candidates.append(images_dir / explicit.name)
    candidates.append(images_dir / f"{image_id}.png")
    for cand in candidates:
        if cand.is_file():
            return cand
    return images_dir / f"{image_id}.png"


@st.cache_data(ttl=60, show_spinner=False)
def load_dataset_scenes(
    questions_dir_str: str,
    images_dir_str: str,
    metadata_dir_str: str,
) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    """Load all question JSON files, paired image paths, and metadata offline."""
    q_dir = Path(questions_dir_str)
    i_dir = Path(images_dir_str)
    m_dir = Path(metadata_dir_str)

    if not q_dir.exists():
        return {}, pd.DataFrame()

    scenes: dict[str, dict[str, Any]] = {}
    flat_rows: list[dict[str, Any]] = []

    for json_path in sorted(q_dir.glob("*.json")):
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue

        records = payload if isinstance(payload, list) else [payload]
        for rec in records:
            if not isinstance(rec, dict) or not isinstance(rec.get("questions"), list):
                continue

            image_id = str(rec.get("image_id") or json_path.stem)
            raw_image_path = str(rec.get("image_path") or "")
            resolved_img = _resolve_scene_image(image_id, raw_image_path, i_dir)

            meta_path = m_dir / f"{image_id}.json"
            metadata: dict[str, Any] = {}
            if meta_path.is_file():
                try:
                    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    metadata = {}

            questions_list: list[dict[str, Any]] = []
            for idx, q in enumerate(rec["questions"], start=1):
                if not isinstance(q, dict):
                    continue
                q_row = {
                    "image_id": image_id,
                    "question_id": str(q.get("question_id") or f"Q{idx}"),
                    "question": str(q.get("question") or ""),
                    "category": str(q.get("category") or "unknown"),
                    "difficulty": str(q.get("difficulty") or "unknown"),
                    "answer": str(q.get("answer") or ""),
                }
                questions_list.append(q_row)
                flat_rows.append(q_row)

            scenes[image_id] = {
                "image_id": image_id,
                "image_path": raw_image_path or resolved_img.as_posix(),
                "resolved_image_path": str(resolved_img),
                "metadata": metadata,
                "questions": questions_list,
            }

    ordered_ids = sorted(scenes.keys(), key=_scene_sort_key)
    ordered_scenes = {sid: scenes[sid] for sid in ordered_ids}
    questions_df = pd.DataFrame(flat_rows)
    return ordered_scenes, questions_df


@st.cache_data(ttl=60, show_spinner=False)
def compute_dataset_summary(
    questions_df: pd.DataFrame,
    total_scenes: int,
) -> tuple[int, int, pd.DataFrame, pd.DataFrame]:
    """Compute offline dataset summary counts and category/difficulty breakdowns."""
    if questions_df.empty:
        return total_scenes, 0, pd.DataFrame(), pd.DataFrame()

    total_questions = len(questions_df)
    cat_counts = (
        questions_df.groupby(["category", "difficulty"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    diff_counts = (
        questions_df.groupby("difficulty", as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    return total_scenes, total_questions, cat_counts, diff_counts


@st.cache_data(ttl=60, show_spinner=False)
def compute_dataset_audit(
    scenes: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame, float, int]:
    """Compute shape balance, color balance, and average objects per scene offline."""
    shape_rows: list[dict[str, str]] = []
    color_rows: list[dict[str, str]] = []
    scenes_with_meta = 0

    for scene in scenes.values():
        meta = scene.get("metadata") or {}
        objects = meta.get("objects")
        if isinstance(objects, list):
            scenes_with_meta += 1
            for obj in objects:
                shape_rows.append({"shape": str(obj.get("type", "unknown")).lower()})
                color_rows.append({"color": str(obj.get("color", "unknown")).lower()})

    shape_df = (
        pd.DataFrame(shape_rows).groupby("shape", as_index=False).size().rename(columns={"size": "count"})
        if shape_rows
        else pd.DataFrame(columns=["shape", "count"])
    )
    color_df = (
        pd.DataFrame(color_rows).groupby("color", as_index=False).size().rename(columns={"size": "count"})
        if color_rows
        else pd.DataFrame(columns=["color", "count"])
    )
    total_objects = len(shape_rows)
    avg_objects = round(total_objects / scenes_with_meta, 2) if scenes_with_meta else 0.0
    return shape_df, color_df, avg_objects, total_objects


@st.cache_data(ttl=60, show_spinner=False)
def compute_filtered_kpis(
    df: pd.DataFrame,
    selected_models: tuple[str, ...],
    selected_categories: tuple[str, ...],
    selected_difficulties: tuple[str, ...],
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], int, int]:
    """Filter results and compute KPI metrics with a 60s cache."""
    filtered = df[
        df["model"].astype(str).isin(selected_models)
        & df["category"].astype(str).isin(selected_categories)
        & df["difficulty"].astype(str).isin(selected_difficulties)
    ].copy()

    if filtered.empty:
        return filtered, {}, 0, 0

    model_stats: dict[str, dict[str, Any]] = {}
    for model_name in selected_models:
        model_df = filtered[filtered["model"].astype(str) == model_name]
        if not model_df.empty:
            correct_count = int(model_df["correct"].sum())
            total_count = len(model_df)
            lo, hi = wilson_interval(correct_count, total_count)
            model_stats[model_name] = {
                "accuracy": round((correct_count / total_count) * 100.0, 1),
                "correct": correct_count,
                "total": total_count,
                "answered_ok": int((model_df["status"] == "ok").sum()),
                "ci_low": round(lo * 100.0, 1),
                "ci_high": round(hi * 100.0, 1),
            }

    total_images = int(filtered["image_id"].nunique())
    total_questions = int(
        filtered[["image_id", "question_id"]].drop_duplicates().shape[0]
    )
    return filtered, model_stats, total_images, total_questions


@st.cache_data(ttl=60, show_spinner=False)
def compute_grouped_accuracy(
    filtered_df: pd.DataFrame,
    group_col: str,
) -> pd.DataFrame:
    """Compute grouped accuracy (%) per model with a 60s cache."""
    grouped = filtered_df.groupby([group_col, "model"], as_index=False).agg(
        correct_n=("correct", "sum"), n=("correct", "size")
    )
    grouped["accuracy"] = (grouped["correct_n"] / grouped["n"] * 100.0).round(1)
    grouped["label"] = [
        f"{acc:.1f}%{' ⚠' if n < 30 else ''}<br>n={n}" for acc, n in zip(grouped["accuracy"], grouped["n"])
    ]
    return grouped


@st.cache_data(ttl=60, show_spinner=False)
def compute_failure_breakdown(filtered_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate failed predictions by diagnostic failure_category and model."""
    failed = filtered_df[~filtered_df["correct"]]
    if failed.empty:
        return pd.DataFrame(columns=["failure_category", "model", "count"])
    return (
        failed.groupby(["failure_category", "model"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )


@st.cache_data(ttl=60, show_spinner=False)
def build_hard_negatives_jsonl(failed_df: pd.DataFrame) -> str:
    """Serialize failed rows into clean multimodal instruction-tuning JSONL."""
    lines: list[str] = []
    for _, row in failed_df.iterrows():
        record = {
            "image_path": str(row.get("image_path") or ""),
            "question": str(row.get("question") or ""),
            "ground_truth": str(row.get("expected") or ""),
            "failed_model_prediction": str(row.get("parsed_prediction") or ""),
            "raw_response": str(row.get("raw_response") or ""),
            "status": str(row.get("status") or "ok"),
            "failure_category": str(row.get("failure_category") or classify_failure(row)),
        }
        lines.append(json.dumps(record, ensure_ascii=False))
    return "\n".join(lines) + ("\n" if lines else "")


def resolve_results_paths() -> tuple[Path | None, Path | None, bool, str]:
    """Return (csv_path, summary_path, is_archived, archive_label).

    Prefers live results in data/results/evaluation_results.csv, falling back to
    the latest archived CSV under data/results_archive/ on fresh deployments.
    """
    if RESULTS_CSV_PATH.is_file() and RESULTS_CSV_PATH.stat().st_size > 0:
        summary_path = SUMMARY_JSON_PATH if SUMMARY_JSON_PATH.is_file() else None
        return RESULTS_CSV_PATH, summary_path, False, ""

    if RESULTS_ARCHIVE_DIR.is_dir():
        archived_csvs = sorted(
            (
                p
                for p in RESULTS_ARCHIVE_DIR.glob("**/evaluation_results.csv")
                if p.is_file() and p.stat().st_size > 0
            ),
            key=lambda p: (p.parent.name, p.stat().st_mtime),
            reverse=True,
        )
        if archived_csvs:
            arch_csv = archived_csvs[0]
            arch_summary = arch_csv.parent / "summary_metrics.json"
            label = arch_csv.parent.relative_to(RESULTS_ARCHIVE_DIR).as_posix()
            return arch_csv, arch_summary if arch_summary.is_file() else None, True, label

    return None, None, False, ""


def _build_subprocess_env() -> dict[str, str]:
    """Pass environment variables plus any Streamlit Cloud st.secrets keys to run_eval.py."""
    env = os.environ.copy()
    for key in ("GEMINI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY"):
        if env.get(key, "").strip():
            continue
        try:
            secret_val = st.secrets.get(key, "")
            if secret_val is not None and str(secret_val).strip():
                env[key] = str(secret_val).strip()
        except Exception:  # noqa: BLE001 - no secrets.toml in local runs
            pass
    return env


def run_live_evaluation() -> tuple[bool, str]:
    """Execute run_eval.py via subprocess only when explicitly triggered by the user."""
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT_DIR / "run_eval.py"),
            "--questions-dir",
            str(QUESTIONS_DIR),
            "--images-dir",
            str(IMAGES_DIR),
            "--results-dir",
            str(RESULTS_DIR),
        ],
        cwd=str(ROOT_DIR),
        env=_build_subprocess_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 0:
        return True, result.stdout.strip()
    error_output = (result.stderr or result.stdout or "Unknown error").strip()
    return False, error_output


def _build_grouped_accuracy_chart(
    grouped_df: pd.DataFrame,
    group_col: str,
    ordered_groups: list[str],
    color_map: dict[str, str],
    title: str,
    x_label: str,
) -> Any:
    """Create a Plotly grouped bar chart from pre-aggregated accuracy metrics."""
    categories = _ordered_values(
        grouped_df[group_col].astype(str).tolist(),
        ordered_groups,
    )
    fig = px.bar(
        grouped_df,
        x=group_col,
        y="accuracy",
        color="model",
        barmode="group",
        text="label",
        hover_data={"n": True, "correct_n": True, "label": False},
        category_orders={group_col: categories},
        color_discrete_map=color_map,
        title=title + "  (⚠ = n < 30)",
        labels={group_col: x_label, "accuracy": "Accuracy (%)", "model": "Model", "n": "Questions (n)", "correct_n": "Correct"},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        yaxis=dict(range=[0, 112], ticksuffix="%"),
        legend_title_text="Model",
        margin=dict(t=50, b=30, l=20, r=20),
        height=380,
    )
    return fig


def _render_qa_table(image_df: pd.DataFrame) -> None:
    """Render a clean HTML table with PASS/FAIL badges and root-cause tags."""
    rows_html: list[str] = []
    for _, row in image_df.iterrows():
        passed = bool(row["correct"])
        badge_bg = "#dcfce7" if passed else "#fee2e2"
        badge_fg = "#166534" if passed else "#991b1b"
        badge_text = "PASS" if passed else "FAIL"
        failure_cat = (
            "—"
            if passed
            else html.escape(str(row.get("failure_category") or classify_failure(row)))
        )

        rows_html.append(
            "<tr>"
            f"<td>{html.escape(str(row['question']))}</td>"
            f"<td><code>{html.escape(str(row['category']))}</code></td>"
            f"<td><strong>{html.escape(str(row['expected']))}</strong></td>"
            f"<td><code>{html.escape(str(row['model']))}</code>: "
            f"{html.escape(str(row.get('parsed_prediction') or '(' + str(row.get('status', 'ok')) + ')'))}</td>"
            f"<td>{failure_cat}</td>"
            f"<td style='text-align:center;'>"
            f"<span style='background:{badge_bg};color:{badge_fg};"
            f"padding:3px 10px;border-radius:999px;font-weight:700;font-size:12px;'>"
            f"{badge_text}</span></td>"
            "</tr>"
        )

    table_html = f"""
    <style>
      .qa-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 14px;
      }}
      .qa-table th, .qa-table td {{
        border-bottom: 1px solid rgba(128, 128, 128, 0.25);
        padding: 10px 10px;
        text-align: left;
        vertical-align: middle;
      }}
      .qa-table th {{
        font-weight: 600;
        opacity: 0.85;
      }}
    </style>
    <table class="qa-table">
      <thead>
        <tr>
          <th>Question</th>
          <th>Category</th>
          <th>Ground Truth</th>
          <th>Model Prediction</th>
          <th>Root-Cause Tag</th>
          <th style="text-align:center;">Status</th>
        </tr>
      </thead>
      <tbody>
        {''.join(rows_html)}
      </tbody>
    </table>
    """
    st.markdown(table_html, unsafe_allow_html=True)


def _render_benchmark_tab(
    selected_models: list[str],
    selected_categories: list[str],
    selected_difficulties: list[str],
    all_models: list[str],
    model_color_map: dict[str, str],
    df: pd.DataFrame,
    summary: dict[str, Any],
    results_csv_path: Path | None = None,
    is_archived: bool = False,
    archive_label: str = "",
) -> None:
    """Render Tab 1: AI Evaluation Benchmark."""
    if results_csv_path is None:
        st.info(
            "No evaluation results found yet at `data/results/evaluation_results.csv` "
            "or `data/results_archive/`. Add your `GEMINI_API_KEY` (or `GROQ_API_KEY` / "
            "`OPENROUTER_API_KEY`) in Streamlit Secrets (for cloud deployment) or `.env` "
            "(for local runs) and click **Run Live Evaluation** in the sidebar."
        )
        return

    if is_archived:
        st.info(
            f"Showing precomputed archived benchmark results from "
            f"`data/results_archive/{archive_label}` because no live `data/results/evaluation_results.csv` "
            "exists yet. Add your API key in Streamlit Secrets or `.env` and click **Run Live Evaluation** "
            "in the sidebar to generate fresh live results."
        )

    if df.empty:
        st.info(
            f"`{results_csv_path.relative_to(ROOT_DIR).as_posix()}` has no rows. Add your `GEMINI_API_KEY` "
            "in Streamlit Secrets or `.env` and click **Run Live Evaluation** in the sidebar."
        )
        return

    filtered_df, model_stats, total_images, total_questions = compute_filtered_kpis(
        df=df,
        selected_models=tuple(selected_models),
        selected_categories=tuple(selected_categories),
        selected_difficulties=tuple(selected_difficulties),
    )

    if filtered_df.empty:
        st.warning("No rows match the current sidebar filters.")
        return

    # --- Top KPI Metric Cards ---
    st.subheader("Key Performance Indicators")
    display_models = [m for m in all_models if m in selected_models]
    kpi_items: list[tuple[str, Any, str | None]] = []

    for model_name in display_models:
        stats = model_stats.get(model_name)
        if stats:
            label_val = f"{stats['accuracy']:.1f}%"
            help_text = (
                f"{stats['correct']} / {stats['total']} correct | 95% CI "
                f"{stats['ci_low']:.0f}–{stats['ci_high']:.0f}% | answered ok: "
                f"{stats['answered_ok']}/{stats['total']} (unanswered count as wrong)"
            )
        elif model_name in summary.get("by_model", {}):
            acc = summary["by_model"][model_name]["overall"]["accuracy"] * 100.0
            label_val = f"{acc:.1f}%"
            help_text = "From summary_metrics.json"
        else:
            label_val = "N/A"
            help_text = "No results for this model"

        short_label = model_name.split("/")[-1]
        kpi_items.append((f"{short_label} Accuracy", label_val, f"{model_name}: {help_text}"))

    kpi_items.append(("Total Images Tested", total_images, None))
    kpi_items.append(("Total Questions Evaluated", total_questions, None))

    cols_per_row = min(4, len(kpi_items))
    for row_start in range(0, len(kpi_items), cols_per_row):
        row_items = kpi_items[row_start : row_start + cols_per_row]
        kpi_cols = st.columns(len(row_items))
        for col, (lbl, val, hlp) in zip(kpi_cols, row_items):
            col.metric(label=lbl, value=val, help=hlp)

    st.divider()

    # --- Performance Comparison Charts (Plotly) ---
    st.subheader("Performance Comparison")
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        cat_grouped = compute_grouped_accuracy(filtered_df, "category")
        cat_fig = _build_grouped_accuracy_chart(
            grouped_df=cat_grouped,
            group_col="category",
            ordered_groups=CATEGORY_ORDER,
            color_map=model_color_map,
            title="Model Accuracy (%) by Question Category",
            x_label="Category",
        )
        st.plotly_chart(cat_fig, width="stretch")

    with chart_col2:
        diff_grouped = compute_grouped_accuracy(filtered_df, "difficulty")
        diff_fig = _build_grouped_accuracy_chart(
            grouped_df=diff_grouped,
            group_col="difficulty",
            ordered_groups=DIFFICULTY_ORDER,
            color_map=model_color_map,
            title="Model Accuracy (%) by Difficulty Level",
            x_label="Difficulty",
        )
        st.plotly_chart(diff_fig, width="stretch")

    st.divider()

    # --- Failure Root-Cause Taxonomy & Hard-Negative Export ---
    st.subheader("Failure Root-Cause Taxonomy & Hard-Negative Export")
    failed_df = filtered_df[~filtered_df["correct"]].copy()
    tax_col1, tax_col2 = st.columns([2.2, 1])

    with tax_col1:
        failure_df = compute_failure_breakdown(filtered_df)
        if failure_df.empty:
            st.success("Zero failures detected in the current filtered slice!")
        else:
            ordered_buckets = _ordered_values(
                failure_df["failure_category"].astype(str).tolist(),
                FAILURE_BUCKETS,
            )
            fail_fig = px.bar(
                failure_df,
                x="count",
                y="failure_category",
                color="model",
                orientation="h",
                barmode="stack",
                text="count",
                category_orders={"failure_category": ordered_buckets},
                color_discrete_map=model_color_map,
                title="Failure Breakdown by Diagnostic Root-Cause Bucket",
                labels={
                    "count": "Failed Predictions",
                    "failure_category": "Root-Cause Bucket",
                    "model": "Model",
                },
            )
            fail_fig.update_layout(margin=dict(t=45, b=25, l=20, r=20), height=320)
            st.plotly_chart(fail_fig, width="stretch")

    with tax_col2:
        st.markdown("#### Fine-Tuning Export")
        st.caption(
            f"Export **{len(failed_df)}** failed prediction(s) as multimodal "
            "instruction-tuning records (`image_path`, `question`, `ground_truth`, "
            "`failed_model_prediction`, `failure_category`)."
        )
        jsonl_payload = build_hard_negatives_jsonl(failed_df)
        st.download_button(
            label="Export Hard-Negative Fine-Tuning Dataset (.jsonl)",
            data=jsonl_payload,
            file_name="hard_negatives_finetuning.jsonl",
            mime="application/x-ndjson",
            disabled=failed_df.empty,
            width="stretch",
        )

    st.divider()

    # --- Visual Error Inspector (Image + Overlay + Paginated Q&A Viewer) ---
    st.subheader("Visual Error Inspector")
    has_failures = not failed_df.empty
    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.2, 1.8, 1])
    with ctrl_col1:
        show_only_failures = st.checkbox(
            "Show only failures",
            value=has_failures,
            help="Filter inspector rows to failed predictions only.",
        )

    inspector_df = failed_df if show_only_failures else filtered_df
    if inspector_df.empty:
        st.success(
            "No failures match the current filters! Uncheck 'Show only failures' to inspect all predictions."
        )
        return

    image_ids = sorted(inspector_df["image_id"].dropna().astype(str).unique().tolist())
    with ctrl_col2:
        selected_image_id = st.selectbox("Select Image ID", options=image_ids)

    image_df = inspector_df[inspector_df["image_id"].astype(str) == selected_image_id]
    total_pages = max(1, math.ceil(len(image_df) / PAGE_SIZE))
    with ctrl_col3:
        page_num = int(
            st.number_input(
                f"Page (1-{total_pages})",
                min_value=1,
                max_value=total_pages,
                value=1,
                step=1,
            )
        )

    start_idx = (page_num - 1) * PAGE_SIZE
    paged_image_df = image_df.iloc[start_idx : start_idx + PAGE_SIZE]

    scene_meta = load_scene_metadata(selected_image_id)
    left_col, right_col = st.columns([1, 1.7])
    with left_col:
        show_overlay = st.checkbox(
            "Show Ground-Truth Object Coordinates & Grid Overlay",
            value=False,
            disabled=not bool(scene_meta),
            key="benchmark_overlay_toggle",
            help="Draws bounding boxes, object labels, and a 3x3 spatial quadrant grid from data/metadata/.",
        )
        raw_path = str(image_df["image_path"].iloc[0])
        img_path = Path(raw_path)
        if not img_path.is_absolute():
            img_path = ROOT_DIR / img_path

        img_bytes = load_image_bytes(str(img_path))
        if img_bytes is not None:
            display_bytes = (
                render_spatial_overlay_bytes(img_bytes, json.dumps(scene_meta, sort_keys=True))
                if show_overlay and scene_meta
                else img_bytes
            )
            with Image.open(io.BytesIO(display_bytes)) as img:
                st.image(
                    img.convert("RGB"),
                    caption=f"{selected_image_id} ({raw_path})",
                    width="stretch",
                )
        else:
            st.error(f"Image file not found: `{raw_path}`")

    with right_col:
        st.caption(
            f"Showing {len(paged_image_df)} of {len(image_df)} rows "
            f"(page {page_num}/{total_pages}, max {PAGE_SIZE} per page)."
        )
        _render_qa_table(paged_image_df)


def _render_dataset_explorer_tab(
    eval_df: pd.DataFrame,
    model_color_map: dict[str, str],
) -> None:
    """Render Tab 2: Dataset Explorer (All Scenes) strictly offline."""
    scenes, questions_df = load_dataset_scenes(
        str(QUESTIONS_DIR),
        str(IMAGES_DIR),
        str(METADATA_DIR),
    )

    if not scenes:
        st.info("No question JSON files found in `data/questions/`.")
        return

    total_scenes, total_questions, cat_counts, diff_counts = compute_dataset_summary(
        questions_df, len(scenes)
    )

    # --- Top Dataset Summary Metrics ---
    st.subheader("Dataset Overview (Offline)")
    m_cols = st.columns(4)
    m_cols[0].metric("Total Scenes", total_scenes)
    m_cols[1].metric("Total Generated Questions", total_questions)
    avg_q = round(total_questions / total_scenes, 1) if total_scenes else 0.0
    m_cols[2].metric("Avg Questions / Scene", avg_q)
    unique_cats = int(questions_df["category"].nunique()) if not questions_df.empty else 0
    m_cols[3].metric("Question Categories", unique_cats)

    # --- Breakdown Charts by Category and Difficulty ---
    if not cat_counts.empty and not diff_counts.empty:
        c_col1, c_col2 = st.columns(2)
        with c_col1:
            ordered_cats = _ordered_values(
                cat_counts["category"].astype(str).tolist(), CATEGORY_ORDER
            )
            cat_fig = px.bar(
                cat_counts,
                x="category",
                y="count",
                color="difficulty",
                barmode="stack",
                text="count",
                category_orders={
                    "category": ordered_cats,
                    "difficulty": DIFFICULTY_ORDER,
                },
                color_discrete_map={
                    "easy": "#10b981",
                    "medium": "#f59e0b",
                    "hard": "#ef4444",
                },
                title="Generated Questions by Category & Difficulty",
                labels={"category": "Category", "count": "Questions", "difficulty": "Difficulty"},
            )
            cat_fig.update_layout(margin=dict(t=50, b=30, l=20, r=20), height=340)
            st.plotly_chart(cat_fig, width="stretch")

        with c_col2:
            ordered_diffs = _ordered_values(
                diff_counts["difficulty"].astype(str).tolist(), DIFFICULTY_ORDER
            )
            diff_fig = px.bar(
                diff_counts,
                x="difficulty",
                y="count",
                color="difficulty",
                text="count",
                category_orders={"difficulty": ordered_diffs},
                color_discrete_map={
                    "easy": "#10b981",
                    "medium": "#f59e0b",
                    "hard": "#ef4444",
                },
                title="Generated Questions by Difficulty Level",
                labels={"difficulty": "Difficulty", "count": "Questions"},
            )
            diff_fig.update_traces(textposition="outside")
            diff_fig.update_layout(
                showlegend=False,
                margin=dict(t=50, b=30, l=20, r=20),
                height=340,
            )
            st.plotly_chart(diff_fig, width="stretch")

    # --- Dataset Quality & Bias Audit ---
    with st.expander("Dataset Quality & Bias Audit", expanded=True):
        shape_df, color_df, avg_objects, total_objects = compute_dataset_audit(scenes)
        audit_m1, audit_m2, audit_m3 = st.columns(3)
        audit_m1.metric("Average Objects / Scene", avg_objects)
        audit_m2.metric("Total Annotated Objects", total_objects)
        audit_m3.metric("Unique Shapes / Colors", f"{len(shape_df)} / {len(color_df)}")

        a_col1, a_col2, a_col3 = st.columns(3)
        with a_col1:
            if not shape_df.empty:
                shape_fig = px.bar(
                    shape_df.sort_values("count", ascending=False),
                    x="shape",
                    y="count",
                    color="shape",
                    text="count",
                    title="Shape Distribution Balance",
                    labels={"shape": "Shape", "count": "Objects"},
                )
                shape_fig.update_traces(textposition="outside")
                shape_fig.update_layout(
                    showlegend=False,
                    margin=dict(t=45, b=25, l=15, r=15),
                    height=320,
                )
                st.plotly_chart(shape_fig, width="stretch")

        with a_col2:
            if not color_df.empty:
                color_fig = px.bar(
                    color_df.sort_values("count", ascending=False),
                    x="color",
                    y="count",
                    color="color",
                    text="count",
                    title="Color Distribution Balance",
                    labels={"color": "Color", "count": "Objects"},
                )
                color_fig.update_traces(textposition="outside")
                color_fig.update_layout(
                    showlegend=False,
                    margin=dict(t=45, b=25, l=15, r=15),
                    height=320,
                )
                st.plotly_chart(color_fig, width="stretch")

        with a_col3:
            if not eval_df.empty:
                calib_df = compute_grouped_accuracy(eval_df, "difficulty")
                ordered_calib = _ordered_values(
                    calib_df["difficulty"].astype(str).tolist(), DIFFICULTY_ORDER
                )
                calib_fig = px.line(
                    calib_df,
                    x="difficulty",
                    y="accuracy",
                    color="model",
                    markers=True,
                    category_orders={"difficulty": ordered_calib},
                    color_discrete_map=model_color_map,
                    title="Difficulty-vs-Accuracy Calibration",
                    labels={
                        "difficulty": "Difficulty",
                        "accuracy": "Accuracy (%)",
                        "model": "Model",
                    },
                )
                calib_fig.update_layout(
                    yaxis=dict(range=[0, 110], ticksuffix="%"),
                    margin=dict(t=45, b=25, l=15, r=15),
                    height=320,
                )
                st.plotly_chart(calib_fig, width="stretch")
            else:
                st.info("Run an evaluation to view Difficulty-vs-Accuracy calibration.")

    st.divider()

    # --- Interactive Scene Selector & Question Viewer ---
    st.subheader("Scene & Ground Truth Inspector")
    scene_ids = list(scenes.keys())
    sel_col, search_col, cat_col, diff_col = st.columns([1.2, 1.5, 1.1, 1.1])

    with sel_col:
        selected_scene_id = st.selectbox(
            "Select Scene",
            options=scene_ids,
            key="explorer_scene_select",
        )

    scene = scenes[selected_scene_id]
    scene_q_df = pd.DataFrame(scene["questions"])

    with search_col:
        search_query = st.text_input(
            "Search Questions / Answers",
            value="",
            placeholder="e.g. triangle, red, left...",
            key="explorer_search",
        ).strip()

    scene_cats = _ordered_values(
        scene_q_df["category"].astype(str).unique().tolist(), CATEGORY_ORDER
    )
    scene_diffs = _ordered_values(
        scene_q_df["difficulty"].astype(str).unique().tolist(), DIFFICULTY_ORDER
    )
    with cat_col:
        chosen_cats = st.multiselect(
            "Filter Category",
            options=scene_cats,
            default=scene_cats,
            key="explorer_cat_filter",
        )
    with diff_col:
        chosen_diffs = st.multiselect(
            "Filter Difficulty",
            options=scene_diffs,
            default=scene_diffs,
            key="explorer_diff_filter",
        )

    filtered_scene_q = scene_q_df[
        scene_q_df["category"].isin(chosen_cats)
        & scene_q_df["difficulty"].isin(chosen_diffs)
    ]
    if search_query:
        mask = filtered_scene_q["question"].str.contains(
            search_query, case=False, na=False
        ) | filtered_scene_q["answer"].str.contains(search_query, case=False, na=False)
        filtered_scene_q = filtered_scene_q[mask]

    meta = scene.get("metadata") or {}
    left_col, right_col = st.columns([1, 1.7])
    with left_col:
        show_explorer_overlay = st.checkbox(
            "Show Ground-Truth Object Coordinates & Grid Overlay",
            value=False,
            disabled=not bool(meta),
            key="explorer_overlay_toggle",
        )
        img_bytes = load_image_bytes(scene["resolved_image_path"])
        if img_bytes is not None:
            display_bytes = (
                render_spatial_overlay_bytes(img_bytes, json.dumps(meta, sort_keys=True))
                if show_explorer_overlay and meta
                else img_bytes
            )
            with Image.open(io.BytesIO(display_bytes)) as img:
                st.image(
                    img.convert("RGB"),
                    caption=f"{selected_scene_id} ({scene['image_path']})",
                    width="stretch",
                )
        else:
            st.error(f"Image not found: `{scene['image_path']}`")

        if meta:
            objects = meta.get("objects", [])
            scene_diff = meta.get("difficulty", "unknown")
            canvas = meta.get("canvas_size", [])
            st.caption(
                f"Metadata: difficulty=`{scene_diff}`, objects=`{len(objects)}`, canvas=`{canvas}`"
            )

    with right_col:
        display_df = filtered_scene_q[
            ["question_id", "question", "category", "difficulty", "answer"]
        ].rename(
            columns={
                "question_id": "Question ID",
                "question": "Question Text",
                "category": "Category",
                "difficulty": "Difficulty",
                "answer": "Ground Truth Answer",
            }
        )
        st.caption(
            f"Showing {len(display_df)} of {len(scene_q_df)} questions for {selected_scene_id}."
        )
        st.dataframe(display_df, width="stretch", hide_index=True)


def main() -> None:
    """Render the Visual Task Factory Streamlit evaluation dashboard."""
    st.title("Visual Task Factory — AI Evaluation Dashboard")
    st.caption(
        "Compare vision-language model accuracy, inspect spatial failures, and explore all generated visual reasoning scenes offline."
    )

    results_csv_path, summary_json_path, is_archived, archive_label = resolve_results_paths()
    df = load_results(str(results_csv_path)) if results_csv_path is not None else pd.DataFrame()
    summary = load_summary(str(summary_json_path)) if summary_json_path is not None else {}

    all_models: list[str] = []
    all_categories: list[str] = []
    all_difficulties: list[str] = []
    model_color_map: dict[str, str] = {}

    if not df.empty:
        raw_models = df["model"].dropna().astype(str).unique().tolist()
        all_models = _ordered_values(raw_models, ["gemini-4-hydrogen"])
        model_color_map = {
            model_name: PALETTE[idx % len(PALETTE)]
            for idx, model_name in enumerate(all_models)
        }
        all_categories = _ordered_values(
            df["category"].dropna().astype(str).unique().tolist(),
            CATEGORY_ORDER,
        )
        all_difficulties = _ordered_values(
            df["difficulty"].dropna().astype(str).unique().tolist(),
            DIFFICULTY_ORDER,
        )

    # --- Sidebar Controls ---
    with st.sidebar:
        st.header("Controls")
        if st.button("Run Live Evaluation", type="primary", width="stretch"):
            with st.spinner("Running run_eval.py..."):
                ok, output = run_live_evaluation()
            if ok:
                load_results.clear()
                load_summary.clear()
                compute_filtered_kpis.clear()
                compute_grouped_accuracy.clear()
                compute_failure_breakdown.clear()
                build_hard_negatives_jsonl.clear()
                st.success("Evaluation completed!")
                st.rerun()
            else:
                st.error(f"Evaluation failed:\n\n{output}")

        st.divider()
        st.subheader("Benchmark Filters")
        selected_models = st.multiselect(
            "Models",
            options=all_models,
            default=all_models,
            disabled=df.empty,
        )
        selected_categories = st.multiselect(
            "Categories",
            options=all_categories,
            default=all_categories,
            disabled=df.empty,
        )
        selected_difficulties = st.multiselect(
            "Difficulties",
            options=all_difficulties,
            default=all_difficulties,
            disabled=df.empty,
        )

    benchmark_tab, explorer_tab = st.tabs(
        ["AI Evaluation Benchmark", "Dataset Explorer (All Scenes)"]
    )

    with benchmark_tab:
        _render_benchmark_tab(
            selected_models=selected_models,
            selected_categories=selected_categories,
            selected_difficulties=selected_difficulties,
            all_models=all_models,
            model_color_map=model_color_map,
            df=df,
            summary=summary,
            results_csv_path=results_csv_path,
            is_archived=is_archived,
            archive_label=archive_label,
        )

    with explorer_tab:
        _render_dataset_explorer_tab(eval_df=df, model_color_map=model_color_map)


if __name__ == "__main__":
    main()
