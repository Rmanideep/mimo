"""Tests for Milestone 1 memory capture, preservation, search, and deletion."""

from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.database import Base, get_db
from app.main import app
from app.services import ingestion
from app.services.transcription import TranscriptionResult


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide an isolated TestClient with a temporary SQLite DB and media vault."""
    db_path = tmp_path / "test.db"
    vault_dir = tmp_path / "vault"
    vault_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(settings, "vault_dir", vault_dir)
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
    monkeypatch.setattr(ingestion, "SessionLocal", TestingSessionLocal)

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


def test_health_check(client: TestClient):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_text_capture_and_idempotency(client: TestClient):
    payload = {
        "client_id": "cli-text-1",
        "title": "Hyderabad tournament",
        "raw_text": "I met Rahul at a basketball tournament in Hyderabad. He works at Microsoft.",
    }
    with patch("app.routers.memories.run_extraction_job"):
        first = client.post("/api/v1/memories/text", json=payload)
        assert first.status_code == 201
        data = first.json()
        assert data["raw_text"] == payload["raw_text"]
        assert data["processing_status"] == "transcribed"

        # Retrying with the same client_id must not create a duplicate
        second = client.post("/api/v1/memories/text", json=payload)
        assert second.status_code == 201
        assert second.json()["id"] == data["id"]

        listing = client.get("/api/v1/memories")
        assert listing.status_code == 200
        assert listing.json()["total"] == 1


def test_voice_capture_transcribes_and_wipes_audio(client: TestClient):
    fake_audio = b"ID3-fake-m4a-binary-audio-payload"
    mock_result = TranscriptionResult(
        text="Rahul mentioned his cousin is a great cook.",
        segments=[{"start": 0.0, "end": 2.8, "text": "Rahul mentioned his cousin is a great cook."}],
        model_name="faster-whisper/small.en",
        duration_ms=120,
    )

    with (
        patch("app.services.ingestion.transcribe_audio_file", return_value=mock_result),
        patch.object(settings, "auto_extract", False),
    ):
        res = client.post(
            "/api/v1/memories/voice",
            data={"client_id": "cli-voice-1", "title": "Quick walk note", "duration_seconds": "2.8"},
            files={"file": ("note.m4a", fake_audio, "audio/m4a")},
        )

    assert res.status_code == 201
    memory = res.json()

    # Background task ran inside TestClient context: transcript saved & audio wiped
    detail = client.get(f"/api/v1/memories/{memory['id']}").json()
    assert detail["processing_status"] == "transcribed"
    assert detail["transcript_text"] == "Rahul mentioned his cousin is a great cook."
    assert detail["has_audio"] is False

    audio_res = client.get(f"/api/v1/memories/{memory['id']}/audio")
    assert audio_res.status_code == 404


def test_cannot_overwrite_voice_raw_text_and_search_works(client: TestClient):
    client.post(
        "/api/v1/memories/text",
        json={"client_id": "c1", "raw_text": "Reading Designing Data-Intensive Applications."},
    )
    with patch("app.services.ingestion.transcribe_audio_file") as mock_asr:
        mock_asr.return_value = TranscriptionResult(
            text="Planning a trip to Goa next week.",
            segments=[],
            model_name="faster-whisper/small.en",
            duration_ms=50,
        )
        voice = client.post(
            "/api/v1/memories/voice",
            data={"client_id": "c2"},
            files={"file": ("goa.m4a", b"audio-bytes", "audio/m4a")},
        ).json()

    # Reject raw_text mutation on voice source
    bad_patch = client.patch(f"/api/v1/memories/{voice['id']}", json={"raw_text": "tampered"})
    assert bad_patch.status_code == 400

    # Search finds both text and transcribed voice
    search_goa = client.get("/api/v1/search", params={"q": "Goa"}).json()
    assert search_goa["total"] == 1
    assert search_goa["items"][0]["id"] == voice["id"]


def test_soft_and_permanent_delete(client: TestClient):
    with patch("app.services.ingestion.transcribe_audio_file") as mock_asr:
        mock_asr.return_value = TranscriptionResult(
            text="Temporary test", segments=[], model_name="test", duration_ms=10
        )
        voice = client.post(
            "/api/v1/memories/voice",
            data={"client_id": "c-del"},
            files={"file": ("del.m4a", b"bytes-to-delete", "audio/m4a")},
        ).json()

    del_res = client.delete(f"/api/v1/memories/{voice['id']}", params={"permanent": "true"})
    assert del_res.status_code == 204
    assert client.get(f"/api/v1/memories/{voice['id']}").status_code == 404
    assert client.get("/api/v1/memories").json()["total"] == 0


def test_attach_and_stream_memory_photo(client: TestClient):
    mem = client.post(
        "/api/v1/memories/text",
        json={"client_id": "c-photo", "raw_text": "Sunset at the beach"},
    ).json()
    photo_ext = {
        "memory_units": [{
            "content_text": "Book cover visible in photo: Atomic Habits.",
            "knowledge_domain": "knowledge_experience",
            "entities": [{"name": "Atomic Habits", "type": "book", "is_named": True}],
            "facts": [{"subject": "SELF", "predicate": "owns", "object_value": "Atomic Habits", "epistemic_status": "stated", "confidence": 0.9}],
            "relationships": [],
            "events": [],
            "reminders": [],
        }]
    }
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_memory_from_photo", return_value=photo_ext),
    ):
        up = client.post(
            f"/api/v1/memories/{mem['id']}/photo",
            files={"file": ("sunset.jpg", b"\xff\xd8\xff\xe0fake-jpeg-bytes", "image/jpeg")},
        )
    assert up.status_code == 200
    assert up.json()["has_photo"] is True
    assert up.json()["photo_url"] == f"/api/v1/memories/{mem['id']}/photo"

    got = client.get(up.json()["photo_url"])
    assert got.status_code == 200
    assert got.content == b"\xff\xd8\xff\xe0fake-jpeg-bytes"

    books = [e["canonical_name"] for e in client.get("/api/v1/entities", params={"entity_type": "book"}).json()]
    assert "Atomic Habits" in books
