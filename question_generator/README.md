# Visual Question & Validation Engine (`question_generator`)

Deterministic Q&A generator and schema validator for the **Visual Task Factory** benchmark.

## Overview
- **`questions.py`**: Parses image metadata JSONs (`data/metadata/*.json`) and computes ground-truth answers across `counting`, `color`, `shape`, `size`, `spatial`, and `logical` categories.
- **`validation.py`**: Deduplicates questions, blocks ambiguous queries (such as tied object sizes or non-unique reference targets), enforces lowercase canonical answers, and validates output against Contract B.
- **`report.py`**: Audits all generated files in `data/questions/` and outputs `data/questions/validation_report.json`.

## Usage
```bash
# 1. Generate verified questions for all metadata files
python question_generator/questions.py

# 2. Run the validation audit report
python question_generator/report.py

# 3. Run unit & edge-case tests
python -m unittest discover -s tests -v