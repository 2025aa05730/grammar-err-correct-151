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
    "sentence, expected_corrected, expected_category",
    [
        ("She go to college every day.", "She goes to college every day.", "Subject-verb agreement"),
        ("They was playing cricket.", "They were playing cricket.", "Subject-verb agreement"),
        ("I recieved the documant.", "I received the document.", "Spelling error"),
        ("She recieved two book yesterday.", "She received two books yesterday.", "Singular and plural noun errors"),
        ("I have seen him yesterday.", "I saw him yesterday.", "Verb tense and aspect"),
        ("He bought an university book.", "He bought a university book.", "Article and determiner errors"),
        ("I am interested on NLP.", "I am interested in NLP.", "Preposition errors"),
        ("They discussed about the project.", "They discussed the project.", "Preposition errors"),
    ],
)
def test_grammar_and_spelling_categories(pipeline, sentence, expected_corrected, expected_category):
    res = pipeline.analyze_sentence(sentence)
    assert res["has_errors"] is True
    assert res["corrected"] == expected_corrected
    assert expected_category in res["categories"]


@pytest.mark.parametrize(
    "valid_sentence",
    [
        "The students completed their assignments.",
        "BITS Pilani and Prayogshala support NLP research.",
        "She goes to college every day.",
    ],
)
def test_overcorrection_and_custom_dictionary_guard(pipeline, valid_sentence):
    res = pipeline.analyze_sentence(valid_sentence)
    assert res["has_errors"] is False
    assert res["corrected"] == valid_sentence
    assert res["categories"] == []


def test_multi_sentence_paragraph(pipeline):
    text = "She go to college every day. I recieved the documant. The students completed their assignments."
    res = pipeline.analyze_text(text)
    assert res["sentence_count"] == 3
    assert res["total_spelling_errors"] >= 2
    assert res["total_grammar_errors"] >= 1
    assert res["corrected_text"] == (
        "She goes to college every day. I received the document. The students completed their assignments."
    )


def test_flask_health_and_ui_routes(client):
    health = client.get("/health")
    assert health.status_code == 200
    payload = health.get_json()
    assert payload["status"] == "ok"
    assert payload["group"] == "Group 151"

    home = client.get("/")
    assert home.status_code == 200
    assert b"Grammar Error Detection" in home.data


def test_flask_api_check_and_correct_validation(client):
    assert client.post("/api/check", json={}).status_code == 400
    assert client.post("/api/check", json={"text": "   "}).status_code == 400
    assert client.post("/api/correct", json={"text": "a" * 10005}).status_code == 400

    chk = client.post("/api/check", json={"text": "I have seen him yesterday."})
    assert chk.status_code == 200
    chk_data = chk.get_json()
    assert chk_data["total_grammar_errors"] == 1
    assert "Verb tense and aspect" in chk_data["categories"]

    cor = client.post("/api/correct", json={"text": "He bought an university book."})
    assert cor.status_code == 200
    assert cor.get_json()["corrected_text"] == "He bought a university book."
