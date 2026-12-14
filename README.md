# Group 151 — Grammar Error Detection & Correction Web Application

**Course:** M.Tech in Artificial Intelligence & Machine Learning — NLP Applications Assignment  
**Group:** Group 151  
**Runtime:** Python 3.11 (CPU-only local execution)

---

## Overview

This project implements a modular **Grammar Error Detection & Correction (GED/GEC)** system with a Flask backend and REST API (`/` web UI, `/health`, `/api/check`, and `/api/correct`). It combines sentence segmentation and linguistic parsing (`nltk` and `spacy` with `en_core_web_sm`), edit-distance spelling correction (`symspellpy` with custom dictionary protection), rule-based error detection/classification/correction/validation modules, and transformer benchmarking (`transformers`, `sentencepiece`, `torch` CPU).

`POST /correct` returns the assignment-aligned `results` array (`original`, `error_category`, `corrected`) **and** the richer `sentences` / `corrected_text` payload used by the web UI. The primary UI action is labelled **Check Grammar**.

---

## Project Structure

Group151_NLP_Grammar_Spell_Checker/
├── app.py                        # Flask web application and REST API endpoints
├── preprocess_c4.py              # Dataset preprocessing and split generation utility
├── evaluate_pipeline.py          # Pipeline evaluation and report generator
├── requirements.txt              # Pinned runtime, NLP, testing, and CPU benchmark dependencies
├── README.md                     # Project documentation
├── nlp/
│   ├── pipeline.py               # End-to-end sentence and paragraph analysis orchestrator
│   ├── preprocessing.py          # Sentence splitting and text normalization
│   ├── spell_checker.py          # SymSpell-based spelling correction and custom allowlist
│   ├── grammar_detector.py       # Linguistic grammar error detection rules
│   ├── error_classifier.py       # Error categorization across grammar and spelling classes
│   ├── correction_engine.py      # Candidate edit application
│   └── correction_validator.py   # Overcorrection and precision guardrails
├── tests/
│   ├── test_pipeline.py          # Core grammar/spelling categories, guards, multi-sentence & Flask API tests
│   ├── test_modules_e2e.py       # Module-level and temporary-directory workflow tests
│   ├── test_edge_cases_and_io.py # Punctuation, abbreviations, HTTP status codes & report artifact checks
│   ├── test_api_schema_and_guards.py # API response schema, boundary text & payload length checks
│   └── test_security_pentest.py  # Input injection/traversal checks, payload limits & path exposure tests
├── templates/                    # HTML templates for the Flask UI
├── static/                       # Frontend static assets (CSS/JS)
└── outputs/
    ├── pytest_results.xml        # JUnit XML test execution output
    ├── pytest_report.md          # Markdown summary of automated pytest runs
    ├── evaluation_report.json    # Structured pipeline evaluation metrics
    └── evaluation_report.md      # Markdown pipeline evaluation report

---

## Setup & Execution

### 1. Create and Activate Virtual Environment (Windows PowerShell)

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m spacy download en_core_web_sm

### 2. Run the Flask Application

python app.py

### 3. Run Automated Pytest Suite and Generate Reports

python -m pytest tests -v --ignore=test_components_phase4.py --junitxml="outputs\pytest_results.xml"

Then generate `outputs\pytest_report.md` from `outputs\pytest_results.xml`:

python -c "import pathlib, xml.etree.ElementTree as ET; s = ET.parse('outputs/pytest_results.xml').getroot().find('testsuite'); t = int(s.attrib['tests']); f = int(s.attrib['failures']); e = int(s.attrib['errors']); p = t - f - e; el = float(s.attrib['time']); rows = ['| Test Case | Status | Duration (s) |', '|---|---|---:|'] + [f'| `{c.attrib[\"name\"]}` | {\"FAIL\" if c.find('failure') is not None or c.find('error') is not None else \"PASS\"} | {float(c.attrib[\"time\"]):.3f} |' for c in s.findall('testcase')]; md = '\n'.join(['# Group 151 - Automated Pytest Verification Report', '', f'- **Total Tests:** {t}', f'- **Passed:** {p}', f'- **Failures / Errors:** {f} / {e}', f'- **Total Execution Time:** {el:.2f}s', ''] + rows) + '\n'; pathlib.Path('outputs/pytest_report.md').write_text(md, encoding='utf-8')"

---

## Verification & Evaluation Artifacts

- **Automated Test Suite:** 41 passing tests across `tests/test_pipeline.py`, `tests/test_modules_e2e.py`, `tests/test_edge_cases_and_io.py`, `tests/test_api_schema_and_guards.py`, and `tests/test_security_pentest.py`.
- **Test Reports:** `outputs/pytest_results.xml` and `outputs/pytest_report.md` (ready for inclusion in the final assignment report).
- **Pipeline Evaluation:** Generated via `evaluate_pipeline.py` into `outputs/evaluation_report.json` and `outputs/evaluation_report.md`.
