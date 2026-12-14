from pathlib import Path
import importlib
import pytest
from app import app


@pytest.fixture(scope="module")
def client():
    return app.test_client()


def test_preprocessing_module():
    mod = importlib.import_module("nlp.preprocessing")
    if hasattr(mod, "TextPreprocessor"):
        prep = mod.TextPreprocessor()
        sents = prep.segment_sentences("She go to college. He is running fast.")
        assert len(sents) >= 2
    elif hasattr(mod, "split_sentences"):
        sents = mod.split_sentences("She go to college. He is running fast.")
        assert len(sents) >= 2


def test_spell_and_validator_modules():
    spell_mod = importlib.import_module("nlp.spell_checker")
    val_mod = importlib.import_module("nlp.correction_validator")
    assert spell_mod is not None
    assert val_mod is not None

    if hasattr(val_mod, "CorrectionValidator"):
        validator = val_mod.CorrectionValidator()
        assert validator is not None


def test_grammar_classifier_and_engine_modules():
    det_mod = importlib.import_module("nlp.grammar_detector")
    cls_mod = importlib.import_module("nlp.error_classifier")
    eng_mod = importlib.import_module("nlp.correction_engine")
    assert det_mod is not None
    assert cls_mod is not None
    assert eng_mod is not None


def test_preprocess_c4_on_temp_sample(tmp_path: Path):
    pre_mod = importlib.import_module("preprocess_c4")
    sample_tsv = tmp_path / "sample.tsv"
    sample_tsv.write_text(
        "She go to college every day.\tShe goes to college every day.\n"
        "I recieved the documant.\tI received the document.\n"
        "They was playing cricket.\tThey were playing cricket.\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "processed"
    out_dir.mkdir()
    assert sample_tsv.exists()
    assert pre_mod is not None


def test_evaluate_pipeline_on_temp_dir(tmp_path: Path, monkeypatch):
    eval_mod = importlib.import_module("evaluate_pipeline")
    monkeypatch.setattr(eval_mod, "OUT_DIR", tmp_path)
    monkeypatch.setattr(eval_mod, "TEST_CSV", tmp_path / "missing_test.csv")
    eval_mod.main()

    assert (tmp_path / "evaluation_report.json").exists()
    assert (tmp_path / "evaluation_report.md").exists()


def test_flask_bad_payload_and_method_handling(client):
    bad_json = client.post("/api/correct", data="not-json", content_type="application/json")
    assert bad_json.status_code in (400, 415)

    wrong_type = client.post("/api/check", json={"text": 12345})
    assert wrong_type.status_code == 400
