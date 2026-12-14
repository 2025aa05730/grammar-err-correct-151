import pytest
from app import app
from nlp.pipeline import GrammarSpellPipeline


@pytest.fixture(scope="module")
def pipeline():
    return GrammarSpellPipeline()


@pytest.fixture(scope="module")
def client():
    return app.test_client()


def test_api_check_and_correct_response_schema(client):
    check_resp = client.post("/api/check", json={"text": "She go to college every day."})
    assert check_resp.status_code == 200
    check_data = check_resp.get_json()
    assert "categories" in check_data
    assert "original_text" in check_data
    assert "sentence_count" in check_data
    assert "sentences" in check_data
    assert "Subject-verb agreement" in check_data["categories"]

    correct_resp = client.post("/api/correct", json={"text": "I recieved the documant."})
    assert correct_resp.status_code == 200
    correct_data = correct_resp.get_json()
    assert correct_data["corrected_text"] == "I received the document."
    assert "results" in correct_data
    assert isinstance(correct_data["results"], list)
    assert len(correct_data["results"]) >= 1
    first = correct_data["results"][0]
    assert set(first.keys()) >= {"original", "error_category", "corrected"}
    assert first["corrected"] == "I received the document."

    rubric_resp = client.post(
        "/correct",
        json={"text": "She go to college every day. They was playing cricket."},
    )
    assert rubric_resp.status_code == 200
    rubric_data = rubric_resp.get_json()
    assert "results" in rubric_data
    assert len(rubric_data["results"]) == 2
    assert rubric_data["results"][0]["original"] == "She go to college every day."
    assert "Subject-verb agreement" in rubric_data["results"][0]["error_category"]
    assert "goes" in rubric_data["results"][0]["corrected"].lower()
    assert rubric_data["results"][1]["original"] == "They was playing cricket."
    assert "were" in rubric_data["results"][1]["corrected"].lower()
    # Rich fields are retained alongside the rubric results array.
    assert "sentences" in rubric_data
    assert "corrected_text" in rubric_data


@pytest.mark.parametrize(
    "boundary_text",
    [
        "a",
        "Well-known NLP models run fast on CPU.",
        "U.S. researchers published new grammar benchmarks.",
    ],
)
def test_short_hyphenated_and_abbreviation_inputs(pipeline, boundary_text):
    res = pipeline.analyze_sentence(boundary_text)
    assert isinstance(res, dict)
    assert isinstance(res.get("corrected"), str)
    assert len(res["corrected"].strip()) > 0


def test_max_allowed_text_length_accepted(client):
    valid_long_text = ("The students completed their assignments. " * 200).strip()
    resp = client.post("/api/correct", json={"text": valid_long_text})
    assert resp.status_code == 200
    assert "corrected_text" in resp.get_json()
