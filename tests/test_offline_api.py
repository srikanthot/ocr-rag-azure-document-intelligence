"""End-to-end through the FastAPI app with the offline backends."""

import importlib

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import json

    from ingestion.extract_docintel import chunks_from_layout

    data = tmp_path_factory.mktemp("idx")
    chunks = chunks_from_layout(json.loads(open("tests/fixtures/layout_result.json").read()), "FF-12_inspection.pdf")
    (data / "chunks.json").write_text(json.dumps(chunks))
    mp = pytest.MonkeyPatch()
    for k, v in {
        "SEARCH_BACKEND": "local",
        "LLM_PROVIDER": "mock",
        "LOCAL_CHUNKS_PATH": str(data / "chunks.json"),
        "AUTH_MODE": "api_key",
        "API_KEY": "test-key",
        "AUDIT_ENABLED": "false",
    }.items():
        mp.setenv(k, v)
    import app.clients.openai_client as oc
    import app.clients.search_client as sc
    import app.config as cfg
    import app.services.grounding as gr
    import app.services.rag_service as rs
    import app.services.retrieval as rt

    cfg.get_settings.cache_clear()
    for mod, attr in [
        (sc, "_search_client"),
        (oc, "_openai_client"),
        (rt, "_retrieval_service"),
        (gr, "_grounding_service"),
        (rs, "_rag_service"),
    ]:
        if hasattr(mod, attr):
            setattr(mod, attr, None)
    import app.main as main

    importlib.reload(main)
    yield TestClient(main.app)
    mp.undo()
    cfg.get_settings.cache_clear()


def ask(client, q):
    return client.post("/chat", json={"question": q}, headers={"X-API-KEY": "test-key"})


def test_auth_required(client):
    assert client.post("/chat", json={"question": "x"}).status_code == 401


def test_answer_with_page_citation(client):
    r = ask(client, "What was the top-oil temperature reading?")
    body = r.json()
    assert r.status_code == 200, body
    assert "62 C" in body["answer"]
    assert body["citations"] and body["citations"][0]["page"] == 1


def test_out_of_scope_question_is_declined(client):
    body = ask(client, "What is the capital of France?").json()
    assert body["answer"] == "I don't know based on the available manuals." and not body["citations"]
