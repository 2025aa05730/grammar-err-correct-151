"""
BITS Pilani – M.Tech AI & ML | NLP Applications Assignment (PS-C) | Group 151

Purpose:
    Flask web application and REST API backend for Grammar Error Detection
    and Correction (GED/GEC) with custom SymSpell spelling support.
    Provides:
      - GET  /               : Renders web UI (or JSON status if template absent)
      - GET  /health         : Health check endpoint
      - POST /check, /api/check     : Detailed spelling + grammar detection & classification
      - POST /correct, /api/correct : Full correction + summary + per-sentence breakdown
                              (includes rubric `results` array plus rich fields)
"""

import os
from typing import Any
from flask import Flask, jsonify, render_template, request
from nlp.pipeline import GrammarSpellPipeline, VALID_MODES

app = Flask(__name__, template_folder="templates", static_folder="static")

_pipeline: GrammarSpellPipeline | None = None


def get_pipeline() -> GrammarSpellPipeline:
    """Lazily initialize and cache the GrammarSpellPipeline instance."""
    global _pipeline
    if _pipeline is None:
        _pipeline = GrammarSpellPipeline()
    return _pipeline


def _extract_payload() -> tuple[str | None, str, str | None]:
    """Extract and validate 'text' and optional 'mode' from JSON or form payload."""
    mode_val = "both"
    if request.is_json:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return None, mode_val, "Request body must be a valid JSON object with a 'text' field."
        raw_text = data.get("text")
        raw_mode = data.get("mode", "both")
    else:
        raw_text = request.form.get("text")
        raw_mode = request.form.get("mode", "both")

    if not isinstance(raw_text, str) or not raw_text.strip():
        return None, mode_val, "Field 'text' is required and must be a non-empty string."

    if len(raw_text) > 10_000:
        return None, mode_val, "Input 'text' exceeds maximum allowed length of 10,000 characters."

    if raw_mode is not None and not isinstance(raw_mode, str):
        return None, mode_val, "Field 'mode' must be a string."

    normalized_mode = GrammarSpellPipeline._normalize_mode(raw_mode or "both")
    if isinstance(raw_mode, str) and raw_mode.strip():
        cleaned = raw_mode.strip().lower().replace(" ", "_").replace("+", "_")
        aliases = {
            "all": "both",
            "grammar_and_spell": "both",
            "spell_check": "spell",
            "spelling": "spell",
            "grammar_only": "grammar",
            "spell_only": "spell",
        }
        cleaned = aliases.get(cleaned, cleaned)
        if cleaned not in VALID_MODES:
            return None, mode_val, f"Invalid mode '{raw_mode}'. Choose from: both, grammar, spell."
        normalized_mode = cleaned

    return raw_text, normalized_mode, None


@app.get("/")
def index() -> Any:
    """Serve frontend UI if templates/index.html exists, else service info."""
    template_path = os.path.join(app.template_folder or "templates", "index.html")
    if os.path.exists(template_path):
        return render_template("index.html")
    return jsonify({
        "service": "Group 151 Grammar & Spell Checker API",
        "status": "running",
        "endpoints": ["GET /health", "POST /check", "POST /correct", "POST /api/check", "POST /api/correct"],
    }), 200


@app.get("/health")
def health() -> Any:
    """Return service health and model readiness."""
    pipe = get_pipeline()
    return jsonify({
        "status": "ok",
        "group": "Group 151",
        "pipeline_ready": pipe is not None,
    }), 200


def _run_check() -> Any:
    text, mode, err = _extract_payload()
    if err or text is None:
        return jsonify({"error": err}), 400

    try:
        pipe = get_pipeline()
        result = pipe.analyze_text(text, mode=mode)
        return jsonify({
            "original_text": result["original_text"],
            "mode": result["mode"],
            "sentence_count": result["sentence_count"],
            "total_spelling_errors": result["total_spelling_errors"],
            "total_grammar_errors": result["total_grammar_errors"],
            "categories": result["categories"],
            "sentences": [
                {
                    "original": s["original"],
                    "has_errors": s["has_errors"],
                    "categories": s["categories"],
                    "spelling_errors": s["spelling_errors"],
                    "grammar_errors": s["grammar_errors"],
                }
                for s in result["sentences"]
            ],
        }), 200
    except Exception as exc:
        return jsonify({"error": f"Failed to analyze text: {exc}"}), 500


def _build_rubric_results(pipeline_result: dict[str, Any]) -> list[dict[str, str]]:
    """Map pipeline sentence outputs to the assignment's sample /correct schema."""
    results: list[dict[str, str]] = []
    for sent in pipeline_result.get("sentences", []):
        categories = sent.get("categories") or []
        if categories:
            error_category = ", ".join(categories)
        elif sent.get("has_errors"):
            error_category = "Grammar error"
        else:
            error_category = "No error detected"
        results.append({
            "original": sent.get("original", ""),
            "error_category": error_category,
            "corrected": sent.get("corrected", sent.get("original", "")),
        })
    return results


def _run_correct() -> Any:
    text, mode, err = _extract_payload()
    if err or text is None:
        return jsonify({"error": err}), 400

    try:
        pipe = get_pipeline()
        result = pipe.analyze_text(text, mode=mode)
        # Keep the full rich payload and add rubric-aligned `results` array.
        payload = dict(result)
        payload["results"] = _build_rubric_results(result)
        return jsonify(payload), 200
    except Exception as exc:
        return jsonify({"error": f"Failed to correct text: {exc}"}), 500


@app.post("/api/check")
def api_check() -> Any:
    """Detect spelling and grammar issues and classify error categories."""
    return _run_check()


@app.post("/check")
def check_alias() -> Any:
    """Rubric-aligned check endpoint."""
    return _run_check()


@app.post("/api/correct")
def api_correct() -> Any:
    """Return corrected text alongside issue breakdown and categories."""
    return _run_correct()


@app.post("/correct")
def correct_alias() -> Any:
    """Rubric-aligned correction endpoint."""
    return _run_correct()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)
