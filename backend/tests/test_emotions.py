"""Multi-emotion tagging, grounding, and archive tally."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.database import Base, get_db
from app.main import app
from app.models import Source
from app.services.emotions import normalize_emotion_tags, tally_emotion_tags


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "emotions.db"
    vault_dir = tmp_path / "vault"
    vault_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "vault_dir", vault_dir)
    monkeypatch.setattr(settings, "auto_extract", False)
    test_engine = create_engine(
        f"sqlite:///{db_path}", connect_args={"check_same_thread": False}, future=True
    )
    TestingSessionLocal = sessionmaker(
        bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    Base.metadata.create_all(bind=test_engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client, TestingSessionLocal
    app.dependency_overrides.clear()


def test_normalize_keeps_several_grounded_emotions():
    text = "I am happy the fever broke, but I am still tired and I miss home."
    tags = normalize_emotion_tags(
        {
            "emotions": [
                {"emotion": "joy", "excerpt": "I am happy", "experience": "fever broke"},
                {"emotion": "sadness", "excerpt": "I miss home", "experience": "homesick"},
                {"emotion": "surprise", "excerpt": "not in the note", "experience": "invented"},
                {"emotion": "love", "excerpt": "I am happy", "experience": "not a primary"},
            ]
        },
        text,
    )
    assert [tag["emotion"] for tag in tags] == ["joy", "sadness"]


def test_empty_capture_has_no_default_emotion():
    assert normalize_emotion_tags({"emotions": []}, "Thanks.") == []


def test_tally_counts_every_tagged_feeling():
    sources = [
        Source(
            user_id="u",
            client_id="a",
            source_type="voice",
            content_hash="1",
            emotion_tags=[
                {"emotion": "anger", "excerpt": "angry", "experience": ""},
                {"emotion": "anger", "excerpt": "furious", "experience": ""},
                {"emotion": "joy", "excerpt": "happy", "experience": ""},
            ],
        ),
        Source(
            user_id="u",
            client_id="b",
            source_type="text",
            content_hash="2",
            emotion_tags=None,
        ),
    ]
    tally = tally_emotion_tags(sources)
    assert tally["counts"]["anger"] == 2
    assert tally["counts"]["joy"] == 1
    assert tally["total"] == 3
    assert tally["distinct"] == 2
    assert tally["pending_memories"] == 1


def test_tally_endpoint_returns_counts(client, monkeypatch: pytest.MonkeyPatch):
    test_client, session_factory = client
    created = test_client.post(
        "/api/v1/memories/text",
        json={"client_id": "emo-1", "raw_text": "I am happy today and also a bit afraid."},
    )
    assert created.status_code == 201
    source_id = created.json()["id"]

    db = session_factory()
    source = db.get(Source, source_id)
    source.emotion_tags = [
        {"emotion": "joy", "excerpt": "I am happy today", "experience": "good day"},
        {"emotion": "fear", "excerpt": "a bit afraid", "experience": "worry"},
    ]
    db.commit()
    db.close()

    monkeypatch.setattr("app.services.emotions.backfill_emotion_tags", lambda db, user_id, limit=8: 0)
    tally = test_client.get("/api/v1/emotions/tally")
    assert tally.status_code == 200
    body = tally.json()
    assert body["counts"]["joy"] == 1
    assert body["counts"]["fear"] == 1
    assert body["distinct"] == 2

    memory = test_client.get(f"/api/v1/memories/{source_id}")
    assert memory.status_code == 200
    assert [tag["emotion"] for tag in memory.json()["emotion_tags"]] == ["joy", "fear"]
