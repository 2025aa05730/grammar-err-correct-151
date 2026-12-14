from pathlib import Path
import json
import pytest
from app import app
from nlp.pipeline import GrammarSpellPipeline


@pytest.fixture(scope="module")
def pipeline():
    return GrammarSpellPipeline()


@pytest.fixture(scope="module")
def client():
    return app.test_client()


@pytest.mark.parametrize(
    "text",
    [
        "Hello!",
        "What is NLP?",
        "Dr. Sharma visited Delhi yesterday.",
        "12345 67890",
    ],
)
def test_punctuation_titles_and_numbers(pipeline, text):
    res = pipeline.analyze_sentence(text)
    assert isinstance(res, dict)
    assert "corrected" in res
    assert isinstance(res["corrected"], str)
    assert len(res["corrected"].strip()) > 0


def test_repeated_punctuation_and_whitespace(pipeline):
    res = pipeline.analyze_text("She go to college every day.   They was playing cricket.")
    assert res["sentence_count"] == 2
    assert res["corrected_text"] == "She goes to college every day. They were playing cricket."


def test_flask_nonexistent_route_and_method_not_allowed(client):
    assert client.get("/api/does-not-exist").status_code == 404
    assert client.get("/api/check").status_code == 405
    assert client.get("/api/correct").status_code == 405


def test_evaluation_artifacts_valid_json_and_md():
    json_path = Path("outputs/evaluation_report.json")
    md_path = Path("outputs/evaluation_report.md")
    if json_path.exists():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        assert "curated_cases_passed" in data
        assert "latency_ms" in data
    if md_path.exists():
        content = md_path.read_text(encoding="utf-8")
        assert len(content.strip()) > 0
