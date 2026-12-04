"""Interactive Streamlit dashboard for the Visual Task Factory AI evaluation pipeline."""

from __future__ import annotations

import html
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_CSV_PATH = ROOT_DIR / "data" / "results" / "evaluation_results.csv"
SUMMARY_JSON_PATH = ROOT_DIR / "data" / "results" / "summary_metrics.json"

CATEGORY_ORDER = ["counting", "color", "size", "spatial"]
DIFFICULTY_ORDER = ["easy", "medium", "hard"]
PALETTE = ["#2563eb", "#10b981", "#f59e0b", "#8b5cf6", "#ef4444", "#06b6d4"]


st.set_page_config(
    page_title="Visual Task Factory — AI Evaluation",
    page_icon="🎯",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_results(csv_path: str) -> pd.DataFrame:
    """Load row-level evaluation results from CSV."""
    df = pd.read_csv(csv_path)
    if "correct" in df.columns:
        df["correct"] = df["correct"].astype(bool)
    return df


@st.cache_data(show_spinner=False)
def load_summary(json_path: str) -> dict[str, Any]:
    """Load aggregated evaluation metrics from JSON."""
    path = Path(json_path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def run_live_evaluation() -> tuple[bool, str]:
    """Execute run_eval.py via subprocess and return (success, message)."""
    result = subprocess.run(
        [sys.executable, str(ROOT_DIR / "run_eval.py")],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 0:
        return True, result.stdout.strip()
    error_output = (result.stderr or result.stdout or "Unknown error").strip()
    return False, error_output


def _ordered_values(values: list[str], preferred_order: list[str]) -> list[str]:
    """Sort values with preferred_order first, followed by any extra values sorted."""
    present = set(values)
    ordered = [item for item in preferred_order if item in present]
    extras = sorted(item for item in present if item not in preferred_order)
    return ordered + extras


def _build_grouped_accuracy_chart(
    df: pd.DataFrame,
    group_col: str,
    ordered_groups: list[str],
    color_map: dict[str, str],
    title: str,
    x_label: str,
) -> Any:
    """Create a Plotly grouped bar chart comparing model accuracy (%) across a dimension."""
    grouped = (
        df.groupby([group_col, "model"], as_index=False)["correct"]
        .mean()
        .assign(accuracy=lambda d: (d["correct"] * 100.0).round(1))
    )

    categories = _ordered_values(
        grouped[group_col].astype(str).tolist(),
        ordered_groups,
    )
    fig = px.bar(
        grouped,
        x=group_col,
        y="accuracy",
        color="model",
        barmode="group",
        text="accuracy",
        category_orders={group_col: categories},
        color_discrete_map=color_map,
        title=title,
        labels={group_col: x_label, "accuracy": "Accuracy (%)", "model": "Model"},
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(
        yaxis=dict(range=[0, 112], ticksuffix="%"),
        legend_title_text="Model",
        margin=dict(t=50, b=30, l=20, r=20),
        height=380,
    )
    return fig


def _render_qa_table(image_df: pd.DataFrame) -> None:
    """Render a clean HTML table with PASS/FAIL badges for the selected image."""
    rows_html: list[str] = []
    for _, row in image_df.iterrows():
        passed = bool(row["correct"])
        badge_bg = "#dcfce7" if passed else "#fee2e2"
        badge_fg = "#166534" if passed else "#991b1b"
        badge_text = "PASS" if passed else "FAIL"

        rows_html.append(
            "<tr>"
            f"<td>{html.escape(str(row['question']))}</td>"
            f"<td><code>{html.escape(str(row['category']))}</code></td>"
            f"<td><strong>{html.escape(str(row['expected']))}</strong></td>"
            f"<td><code>{html.escape(str(row['model']))}</code>: "
            f"{html.escape(str(row['predicted']))}</td>"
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
        padding: 10px 12px;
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
          <th>Ground Truth Answer</th>
          <th>Model Predictions</th>
          <th style="text-align:center;">Status</th>
        </tr>
      </thead>
      <tbody>
        {''.join(rows_html)}
      </tbody>
    </table>
    """
    st.markdown(table_html, unsafe_allow_html=True)


def main() -> None:
    """Render the Visual Task Factory Streamlit evaluation dashboard."""
    st.title("Visual Task Factory — AI Evaluation Dashboard")
    st.caption(
        "Compare vision-language model accuracy across task categories, difficulty levels, "
        "and individual image predictions."
    )

    # --- 1. Sidebar Controls ---
    with st.sidebar:
        st.header("Controls")
        if st.button("Run Live Evaluation", type="primary", use_container_width=True):
            with st.spinner("Running run_eval.py..."):
                ok, output = run_live_evaluation()
            if ok:
                load_results.clear()
                load_summary.clear()
                st.success("Evaluation completed!")
                st.rerun()
            else:
                st.error(f"Evaluation failed:\n\n{output}")

        st.divider()

    if not RESULTS_CSV_PATH.exists():
        st.info(
            "No evaluation results found yet at `data/results/evaluation_results.csv`. "
            "Add your `GEMINI_API_KEY` to `.env` and click **Run Live Evaluation** in the sidebar."
        )
        return

    df = load_results(str(RESULTS_CSV_PATH))
    summary = load_summary(str(SUMMARY_JSON_PATH))

    if df.empty:
        st.warning("`evaluation_results.csv` is empty. Run an evaluation to populate results.")
        return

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

    with st.sidebar:
        selected_models = st.multiselect(
            "Models",
            options=all_models,
            default=all_models,
        )
        selected_categories = st.multiselect(
            "Categories",
            options=all_categories,
            default=all_categories,
        )
        selected_difficulties = st.multiselect(
            "Difficulties",
            options=all_difficulties,
            default=all_difficulties,
        )

    filtered_df = df[
        df["model"].astype(str).isin(selected_models)
        & df["category"].astype(str).isin(selected_categories)
        & df["difficulty"].astype(str).isin(selected_difficulties)
    ].copy()

    if filtered_df.empty:
        st.warning("No rows match the current sidebar filters.")
        return

    # --- 2. Top KPI Metric Cards ---
    st.subheader("Key Performance Indicators")
    display_models = [m for m in all_models if m in selected_models]
    kpi_cols = st.columns(len(display_models) + 2)

    for idx, model_name in enumerate(display_models):
        model_df = filtered_df[filtered_df["model"] == model_name]
        if not model_df.empty:
            acc = model_df["correct"].mean() * 100.0
            label_val = f"{acc:.1f}%"
            help_text = f"{int(model_df['correct'].sum())} / {len(model_df)} correct"
        elif model_name in summary.get("by_model", {}):
            acc = summary["by_model"][model_name]["overall"]["accuracy"] * 100.0
            label_val = f"{acc:.1f}%"
            help_text = "From summary_metrics.json (filtered out)"
        else:
            label_val = "N/A"
            help_text = "No results for this model"

        kpi_cols[idx].metric(
            label=f"{model_name} Accuracy",
            value=label_val,
            help=help_text,
        )

    total_images = int(filtered_df["image_id"].nunique())
    total_questions = int(
        filtered_df[["image_id", "question_id"]].drop_duplicates().shape[0]
    )
    kpi_cols[len(display_models)].metric(label="Total Images Tested", value=total_images)
    kpi_cols[len(display_models) + 1].metric(
        label="Total Questions Evaluated", value=total_questions
    )

    st.divider()

    # --- 3. Performance Comparison Charts (Plotly) ---
    st.subheader("Performance Comparison")
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        cat_fig = _build_grouped_accuracy_chart(
            df=filtered_df,
            group_col="category",
            ordered_groups=CATEGORY_ORDER,
            color_map=model_color_map,
            title="Model Accuracy (%) by Question Category",
            x_label="Category",
        )
        st.plotly_chart(cat_fig, use_container_width=True)

    with chart_col2:
        diff_fig = _build_grouped_accuracy_chart(
            df=filtered_df,
            group_col="difficulty",
            ordered_groups=DIFFICULTY_ORDER,
            color_map=model_color_map,
            title="Model Accuracy (%) by Difficulty Level",
            x_label="Difficulty",
        )
        st.plotly_chart(diff_fig, use_container_width=True)

    st.divider()

    # --- 4. Visual Error Inspector (Image + Q&A Viewer) ---
    st.subheader("Visual Error Inspector")
    image_ids = sorted(filtered_df["image_id"].dropna().astype(str).unique().tolist())
    selected_image_id = st.selectbox("Select Image ID", options=image_ids)

    image_df = filtered_df[filtered_df["image_id"].astype(str) == selected_image_id]
    left_col, right_col = st.columns([1, 1.7])

    with left_col:
        raw_path = str(image_df["image_path"].iloc[0])
        img_path = Path(raw_path)
        if not img_path.is_absolute():
            img_path = ROOT_DIR / img_path

        if img_path.exists():
            with Image.open(img_path) as img:
                st.image(
                    img.convert("RGB"),
                    caption=f"{selected_image_id} ({raw_path})",
                    use_container_width=True,
                )
        else:
            st.error(f"Image file not found: `{raw_path}`")

    with right_col:
        _render_qa_table(image_df)


if __name__ == "__main__":
    main()
