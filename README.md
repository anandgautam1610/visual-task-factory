# Visual Task Factory — Synthetic Multimodal Visual Reasoning & Hallucination Benchmark

**Built for the Innodata Frontier AI Hackathon 2026 (Visual Task Factory Track)**

Visual Task Factory is a deterministic synthetic vision-language benchmark and interactive failure-diagnostics platform. It programmatically renders **51** controlled 2D geometric scenes (`SAMPLE_01`, `IMG_001`–`IMG_050`) with pixel-verified ground-truth coordinates, compiles **1,069** unambiguous visual QA pairs across counting, spatial, attribute, and logical negative-trap categories, and benchmarks Vision-Language Models (VLMs) with zero ground-truth leakage.

---

## Key Benchmark Results

All metrics below are computed directly from [`data/results/evaluation_results.csv`](data/results/evaluation_results.csv) and [`data/results/summary_metrics.json`](data/results/summary_metrics.json) across **51 scenes**, **1,057 unique questions**, and **1,582 total valid evaluations** (**0** API error rows).

| Model | Provider / Mode | Scenes Evaluated | Questions Evaluated | Overall Accuracy | Strongest Categories | Weakest Categories |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| `gemini-3.1-flash-lite` | Google Gemini SDK (1-Q/call) | 26 (`SAMPLE_01`, `IMG_001`–`IMG_025`) | 530 (`462` correct) | **87.17%** | `shape` (**100.00%**), `color` (**100.00%**), `counting` (**95.76%**) | `logical` (**54.55%**), `size` (**81.82%**) |
| `gemini-3.5-flash-lite` | Google Gemini SDK (1-Q/call) | 26 (`SAMPLE_01`, `IMG_001`–`IMG_025`) | 533 (`454` correct) | **85.18%** | `shape` (**100.00%**), `color` (**95.00%**), `spatial` (**93.64%**) | `size` (**54.55%**), `logical` (**54.95%**) |
| `qwen/qwen3.8-27b` | Groq Vision API (Batched JSON) | 25 (`IMG_026`–`IMG_050`) | 519 (`357` correct) | **68.79%** | `color` (**100.00%**), `shape` (**100.00%**), `spatial` (**87.04%**) | `size` (**40.00%**), `counting` (**56.28%**) |
| **Aggregate Benchmark** | **All Active Models** | **51 / 51** | **1,582 (`1,273` correct)** | **80.47%** | `shape` (**100.00%**), `color` (**98.25%**), `spatial` (**91.72%**) | `logical` (**57.01%**), `size` (**59.38%**) |

### Difficulty-vs-Accuracy Calibration

| Difficulty Tier | Total Evaluations | Correct | Aggregate Accuracy | `gemini-3.1-flash-lite` | `gemini-3.5-flash-lite` | `qwen/qwen3.8-27b` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Easy** (`counting`, `color`, `shape`) | 896 | 768 | **85.71%** | 96.68% | 94.35% | 65.65% |
| **Medium** (`size`, `spatial`) | 358 | 318 | **88.83%** | 93.28% | 90.08% | 83.05% |
| **Hard** (`logical` multi-hop & negative traps) | 328 | 187 | **57.01%** | 54.55% | 54.95% | 61.68% |

### Observed Failure-Mode Breakdown (309 Total Failures)

Every incorrect prediction is automatically classified into a diagnostic bucket in [`dashboard/app.py`](dashboard/app.py) and exportable as hard-negative fine-tuning JSONL:

- **Logical Multi-Hop Failure (`141` failures)**: Relational chaining and negative existence queries drop aggregate accuracy to **57.01%** — e.g., `gemini-3.1-flash-lite` on `IMG_002 Q20` (*"What shape is to the right of the orange square?"* — expected `square`, predicted `none`).
- **Off-by-One Counting Error (`98` failures)**: Dense multi-object scenes trigger off-by-one enumeration errors — e.g., `gemini-3.1-flash-lite` on `IMG_003 Q1` (*"How many shapes are in the image?"* — expected `11`, predicted `12`); `gemini-3.5-flash-lite` on `IMG_002 Q4` (*"How many triangles are present?"* — expected `3`, predicted `4`).
- **Format/Reasoning Drift (`29` failures)**: Multi-word or out-of-format responses and larger counting deviations.
- **Spatial Orientation Flip (`27` failures)**: Left/right/top/bottom misattribution — e.g., `gemini-3.5-flash-lite` on `IMG_007 Q16` (*"What shape is on the left?"* — expected `triangle`, predicted `square`).
- **Color-Shape Binding Mixup (`14` failures)**: Swapping object attributes or relative sizes — e.g., `gemini-3.5-flash-lite` on `IMG_004 Q10` (*"What color is the triangle?"* — expected `orange`, predicted `yellow`) and `IMG_004 Q13` (*"Which object is smaller?"* — expected `circle`, predicted `triangle`).

---

## Dataset & Question Taxonomy

- **51 Deterministic Scenes**: `SAMPLE_01.png` (`400x400`) and `IMG_001.png`–`IMG_050.png` (`512x512`) generated with non-overlapping placement guarantees (`GAP = 10px`) and pixel-validated center colors (`tests/validate_dataset.py`).
- **Ground-Truth Scene Metadata (`data/metadata/*.json`)**: Records **348** annotated objects across all 51 scenes (**6.82** objects/scene average) with exact `id`, `type` (`circle`: 129, `square`: 122, `triangle`: 97), `color` (`blue`: 67, `purple`: 67, `green`: 59, `orange`: 59, `yellow`: 53, `red`: 43), `center`, `size`, and `bbox`.
- **1,069 Grounded VQA Pairs (`data/questions/*.json`)** across **4 core reasoning pillars** (mapped into 6 schema categories):
  1. **Object Counting (`counting`: 473)**: Total shapes, shape-type counts, and color+shape intersection counts (`easy`).
  2. **Attribute Recognition (`shape`: 92, `color`: 38, `size`: 22)**: Unambiguous object color/shape identification (`easy`) and strict largest/smallest size comparisons (`medium`).
  3. **Spatial Relations (`spatial`: 222)**: Leftmost, rightmost, topmost, and bottommost object shape/color queries (`medium`).
  4. **Hallucination & Negative Traps (`logical`: 222)**: Multi-hop relative positioning (*"What shape is to the right of the `<color> <shape>`?"*) and absent color-shape existence traps (*"Is there a `<color> <shape>` in the image?"* → `no`) (`hard`).

---

## System Architecture & Pipeline

1. **Scene & Question Generation (`image_generator/`, `question_generator/`)**:
   - `image_generator/generator.py` renders reproducible scenes from fixed seeds into `data/images/` and `data/metadata/`.
   - `question_generator/questions.py` and `question_generator/validation.py` derive deduplicated, ambiguity-free VQA JSON files into `data/questions/`.
2. **Multi-Provider Batched VLM Evaluation (`evaluation/model_api.py`, `evaluation/evaluator.py`, `run_eval.py`)**:
   - **Zero Metadata Leakage**: Sends only the raw image (`PIL.Image` or resized `<=1024px` JPEG base64) and question text (`temperature=0.0`) with strict single-word/digit JSON formatting prompts.
   - **Multi-Provider + Key Rotation**: Supports Groq (`GROQ_API_KEY`), OpenRouter (`OPENROUTER_API_KEY`), and Google Gemini (`GEMINI_API_KEY`) with comma-separated multi-key rotation, `(10s, 25s, 45s)` backoff on `429`/`5xx`, and batched 1-call-per-image JSON mode (`ask_model_batch`).
   - **Resume Checkpointing**: Cleans any `ERROR:`/`429` rows, skips already-evaluated scenes across providers, and flushes `data/results/evaluation_results.csv` and `data/results/summary_metrics.json` after every scene.
3. **Deterministic Answer Normalization (`evaluation/metrics.py`)**:
   - `normalize_answer()` lowercases text, strips `.0` suffixes on whole numbers, removes punctuation and articles (`a`, `an`, `the`), maps number words (`zero`, `one`–`twenty`) to digits, and supports short-phrase key matching in `is_correct()`.
4. **Offline-First Streamlit Analytics Dashboard (`dashboard/app.py`)**:
   - **Tab 1 — AI Evaluation Benchmark**: KPI cards, category & difficulty grouped charts, Failure Root-Cause Taxonomy chart, **Hard-Negative Fine-Tuning JSONL Export** (`st.download_button`), and a paginated Visual Error Inspector with a Pillow **Ground-Truth Bounding-Box & 3x3 Spatial Grid Overlay**.
   - **Tab 2 — Dataset Explorer (All Scenes)**: Strictly offline viewer across all 51 scenes with search/category/difficulty filters and a **Dataset Quality & Bias Audit** (shape/color balance, average objects/scene, and Difficulty-vs-Accuracy calibration).

---

## Project Folder Structure

```text
Innovita/
├── dashboard/
│   └── app.py                     # Offline-first Streamlit analytics & error inspector
├── data/
│   ├── images/                    # SAMPLE_01.png + IMG_001.png .. IMG_050.png
│   ├── metadata/                  # Ground-truth object bboxes, centers, colors, sizes
│   ├── questions/                 # 51 VQA JSON files (1,069 generated questions)
│   └── results/
│       ├── evaluation_results.csv # Row-level model predictions (1,582 valid rows)
│       └── summary_metrics.json   # Aggregated accuracy metrics by model/category/tier
├── evaluation/
│   ├── __init__.py
│   ├── evaluator.py               # Multi-format loader, checkpointing, batched runner
│   ├── metrics.py                 # Answer normalization & accuracy aggregation
│   └── model_api.py               # Groq, OpenRouter, & Gemini clients + key rotation
├── image_generator/
│   ├── README.md
│   └── generator.py               # Deterministic 2D scene renderer
├── question_generator/
│   ├── __init__.py
│   ├── questions.py               # Metadata-to-VQA rule engine
│   └── validation.py              # Schema validation & deduplication
├── tests/
│   ├── test_reproducibility.py
│   └── validate_dataset.py        # Pixel & bounding-box dataset integrity checks
├── .gitignore                     # Excludes .env, __pycache__/, *.pyc, .venv/
├── README.md
├── requirements.txt
└── run_eval.py                    # CLI entrypoint for benchmark evaluation
```

---

## Quickstart & Deployment

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the Offline Streamlit Dashboard (No API Key Required)
```bash
streamlit run dashboard/app.py
```

### 3. Re-Run or Resume Evaluations (Optional)
Create a local `.env` file (excluded from Git via `.gitignore`) with one or more provider keys:
```env
GROQ_API_KEY=your_groq_key
OPENROUTER_API_KEY=your_openrouter_key
GEMINI_API_KEY=your_gemini_key
```
Run the evaluation pipeline:
```bash
python run_eval.py
```

---

## Team

- **Anand Gautam**
- **Satyam Kashyap**
- **Garvit Kabra**
