"""API tests in MOCK_MODE (no model needed). Skipped automatically if FastAPI is not installed.
Run: pytest -q"""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

os.environ["MOCK_MODE"] = "1"
from fastapi.testclient import TestClient

import main


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr("bikol_nmt.db.DEFAULT_DB", str(tmp_path / "fb.db"))
    with TestClient(main.app) as c:
        yield c


def test_translate_contract(client):
    r = client.post("/api/v1/translate", json={"source_text": "How is the weather today?",
                                                "source_lang": "eng_Latn", "target_lang": "bcl_North"})
    body = r.json()
    assert r.status_code == 200 and body["status"] == "success"
    assert set(body) >= {"translated_text", "confidence_score", "inference_latency_ms"}


def test_validation_errors(client):
    same = client.post("/api/v1/translate", json={"source_text": "x", "source_lang": "eng_Latn", "target_lang": "eng_Latn"})
    assert same.status_code == 400 and same.json()["status"] == "error"
    bad = client.post("/api/v1/translate", json={"source_text": "x", "source_lang": "fr", "target_lang": "eng_Latn"})
    assert bad.status_code == 422
    assert client.post("/api/v1/translate", json={"source_text": "", "source_lang": "eng_Latn", "target_lang": "bcl_North"}).status_code == 422


def test_unknown_word_is_rejected(client):
    r = client.post("/api/v1/translate", json={
        "source_text": "quantum",
        "source_lang": "eng_Latn",
        "target_lang": "bcl_North",
    })
    assert r.status_code == 200
    assert r.json()["status"] == "success"
    assert r.json()["translated_text"] == "No translation found"
    assert r.json()["translation_available"] is False


def test_feedback_and_pages(client):
    r = client.post("/api/v1/feedback", json={"source_text": "a", "source_lang": "eng_Latn", "target_lang": "bcl_North",
                                              "model_output": "b", "suggested_correction": "c"})
    assert r.json()["status"] == "success"
    assert client.get("/").status_code == 200
    assert client.get("/api/v1/health").json()["model_mode"] == "mock"


def test_saved_correction_is_reused(client):
    payload = {"source_text": "Where are you going?",
               "source_lang": "eng_Latn", "target_lang": "bcl_North"}
    client.post("/api/v1/feedback", json={**payload,
                                          "model_output": "wrong",
                                          "suggested_correction": "Sain ka kadtuh?"})
    r = client.post("/api/v1/translate", json={**payload, "source_text": "  WHERE ARE YOU GOING?  "})
    body = r.json()
    assert r.status_code == 200
    assert body["translated_text"] == "Sain ka kadtuh?"
    assert body["used_saved_correction"] is True


def test_verified_corpus_translation_is_reused(client):
    north = client.post("/api/v1/translate", json={"source_text": "How is the weather today?",
                                                    "source_lang": "eng_Latn",
                                                    "target_lang": "bcl_North"})
    south = client.post("/api/v1/translate", json={"source_text": "How is the weather today?",
                                                    "source_lang": "eng_Latn",
                                                    "target_lang": "bcl_South"})
    assert north.status_code == 200
    assert north.json()["translated_text"] == "Ano daw ang panahon nintuyan?"
    assert north.json()["used_verified_corpus"] is True
    assert south.json()["translated_text"] == "Inano ang panahon ngonyan?"


def test_recent_translation_is_cached(client):
    payload = {"source_text": "weather",
               "source_lang": "eng_Latn", "target_lang": "bcl_North"}
    first = client.post("/api/v1/translate", json=payload)
    second = client.post("/api/v1/translate", json=payload)
    assert first.status_code == 200
    assert second.status_code == 200
    assert second.json().get("used_translation_cache") is True
