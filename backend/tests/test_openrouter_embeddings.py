"""OpenRouter embeddings and semantic links for newly stored notes."""

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.database import Base, get_db
from app.main import app
from app.models import MemoryLink, MemoryUnit, Source, User
from app.services import ingestion
from app.services.llm import embed_text
from app.services.semantic_links import semantic_neighbor_scores
from app.services.storage import compute_sha256


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "embed.db"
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
    monkeypatch.setattr(ingestion, "SessionLocal", TestingSessionLocal)
    with TestClient(app) as test_client:
        test_client.session_factory = TestingSessionLocal  # type: ignore[attr-defined]
        yield test_client
    app.dependency_overrides.clear()


def test_openrouter_embed_requests_768_dimensions():
    seen: dict[str, object] = {}
    vector = [0.01] * 768

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"data": [{"embedding": vector}]}

    def fake_post(url: str, **kwargs):
        seen["url"] = url
        seen["json"] = kwargs.get("json")
        seen["auth"] = (kwargs.get("headers") or {}).get("Authorization")
        return FakeResponse()

    with (
        patch.object(settings, "llm_provider", "openrouter"),
        patch.object(settings, "openrouter_api_key", "test-or-key"),
        patch.object(settings, "openrouter_embed_model", "google/gemini-embedding-2"),
        patch.object(settings, "gemini_api_key", "test-gem-key"),
        patch("app.services.llm.httpx.post", side_effect=fake_post),
    ):
        result = embed_text("The saffron passport is in the teak drawer.")

    assert result == vector
    assert seen["url"] == "https://openrouter.ai/api/v1/embeddings"
    assert seen["auth"] == "Bearer test-or-key"
    payload = seen["json"]
    assert isinstance(payload, dict)
    assert payload["model"] == "google/gemini-embedding-2"
    assert payload["dimensions"] == 768
    assert "saffron passport" in str(payload["input"])


def test_openrouter_provider_does_not_fall_back_to_gemini_embeddings():
    calls: list[str] = []

    def fake_post(url: str, **kwargs):
        calls.append(url)
        raise RuntimeError("openrouter unavailable")

    with (
        patch.object(settings, "llm_provider", "openrouter"),
        patch.object(settings, "openrouter_api_key", "test-or-key"),
        patch.object(settings, "gemini_api_key", "test-gem-key"),
        patch("app.services.llm.httpx.post", side_effect=fake_post),
    ):
        assert embed_text("A note that needs a vector.") is None

    assert calls == ["https://openrouter.ai/api/v1/embeddings"]


def test_new_note_links_to_the_most_similar_older_memory(client: TestClient):
    older = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "passport-old",
            "raw_text": "The saffron passport is in the teak drawer.",
            "recorded_at": "2026-01-12T10:00:00Z",
        },
    ).json()
    newer = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "passport-new",
            "raw_text": "I found the orange travel document in the wooden cabinet.",
            "recorded_at": "2027-01-01T10:00:00Z",
        },
    ).json()
    older_vec = [1.0] + [0.0] * 767
    newer_vec = [0.99, 0.01] + [0.0] * 766
    older_payload = {
        "memory_units": [{
            "content_text": "The saffron passport is in the teak drawer.",
            "entities": [],
            "facts": [],
            "relationships": [],
            "events": [],
        }]
    }
    newer_payload = {
        "memory_units": [{
            "content_text": "I found the orange travel document in the wooden cabinet.",
            "entities": [],
            "facts": [],
            "relationships": [],
            "events": [],
        }]
    }

    def fake_embed(text: str):
        if "saffron passport" in text:
            return older_vec
        if "orange travel document" in text:
            return newer_vec
        return None

    with (
        patch("app.services.extraction.embed_text", side_effect=fake_embed),
        patch("app.services.extraction.extract_structured_memory", side_effect=[older_payload, newer_payload]),
        patch("app.services.cognify.embed_text", side_effect=fake_embed),
    ):
        assert client.post(f"/api/v1/memories/{older['id']}/extract").status_code == 200
        assert client.post(f"/api/v1/memories/{newer['id']}/extract").status_code == 200

    db = client.session_factory()
    try:
        older_unit = db.query(MemoryUnit).filter(MemoryUnit.source_id == older["id"]).one()
        newer_unit = db.query(MemoryUnit).filter(MemoryUnit.source_id == newer["id"]).one()
        links = db.query(MemoryLink).all()
        matched = [
            link
            for link in links
            if {link.from_unit_id, link.to_unit_id} == {older_unit.id, newer_unit.id}
        ]
        assert matched
        assert any("meaning" in (link.connection_reason or link.reason or "").lower() or link.link_type in {"semantic_neighbor", "ASSOCIATED_WITH", "EXTENDS"} for link in matched)
        neighbors = semantic_neighbor_scores(db, settings.default_user_id, newer_unit)
        assert neighbors and neighbors[0][0] == older_unit.id
    finally:
        db.close()


def test_semantic_neighbors_ignore_unrelated_vectors(client: TestClient):
    db = client.session_factory()
    user_id = settings.default_user_id
    try:
        user = db.get(User, user_id)
        if user is None:
            db.add(User(id=user_id, email=settings.default_user_email))
            db.flush()
        close_text = "The saffron notebook is in the blue cupboard."
        far_text = "Chanikya is preparing for SSB."
        close = Source(
            id=str(uuid4()),
            user_id=user_id,
            client_id="close-1",
            source_type="text",
            raw_text=close_text,
            original_text=close_text,
            content_hash=compute_sha256(close_text.encode("utf-8")),
            recorded_at=datetime(2026, 6, 1, tzinfo=timezone.utc),
            processing_status="extracted",
        )
        far = Source(
            id=str(uuid4()),
            user_id=user_id,
            client_id="far-1",
            source_type="text",
            raw_text=far_text,
            original_text=far_text,
            content_hash=compute_sha256(far_text.encode("utf-8")),
            recorded_at=datetime(2026, 7, 1, tzinfo=timezone.utc),
            processing_status="extracted",
        )
        query_src = Source(
            id=str(uuid4()),
            user_id=user_id,
            client_id="query-1",
            source_type="text",
            raw_text="Where is my orange journal?",
            original_text="Where is my orange journal?",
            content_hash=compute_sha256(b"Where is my orange journal?"),
            recorded_at=datetime(2027, 1, 1, tzinfo=timezone.utc),
            processing_status="extracted",
        )
        db.add_all([close, far, query_src])
        db.flush()
        close_unit = MemoryUnit(
            id=str(uuid4()),
            user_id=user_id,
            source_id=close.id,
            content_text=close_text,
            embedding=[1.0] + [0.0] * 767,
        )
        far_unit = MemoryUnit(
            id=str(uuid4()),
            user_id=user_id,
            source_id=far.id,
            content_text=far_text,
            embedding=[0.0, 1.0] + [0.0] * 766,
        )
        query_unit = MemoryUnit(
            id=str(uuid4()),
            user_id=user_id,
            source_id=query_src.id,
            content_text="Where is my orange journal?",
            embedding=[0.99, 0.01] + [0.0] * 766,
        )
        db.add_all([close_unit, far_unit, query_unit])
        db.commit()
        neighbors = semantic_neighbor_scores(db, user_id, query_unit)
        neighbor_ids = [unit_id for unit_id, _score in neighbors]
        assert close_unit.id in neighbor_ids
        assert far_unit.id not in neighbor_ids
    finally:
        db.close()


def test_semantic_neighbors_skip_the_same_note(client: TestClient):
    db = client.session_factory()
    user_id = settings.default_user_id
    try:
        user = db.get(User, user_id)
        if user is None:
            db.add(User(id=user_id, email=settings.default_user_email))
            db.flush()
        text = "The saffron notebook is in the blue cupboard."
        source = Source(
            id=str(uuid4()),
            user_id=user_id,
            client_id="same-note",
            source_type="text",
            raw_text=text,
            original_text=text,
            content_hash=compute_sha256(text.encode("utf-8")),
            recorded_at=datetime(2026, 6, 1, tzinfo=timezone.utc),
            processing_status="extracted",
        )
        db.add(source)
        db.flush()
        first = MemoryUnit(
            id=str(uuid4()),
            user_id=user_id,
            source_id=source.id,
            content_text=text,
            embedding=[1.0] + [0.0] * 767,
        )
        second = MemoryUnit(
            id=str(uuid4()),
            user_id=user_id,
            source_id=source.id,
            content_text="The notebook is still in that cupboard.",
            embedding=[0.99, 0.01] + [0.0] * 766,
        )
        db.add_all([first, second])
        db.commit()
        neighbors = semantic_neighbor_scores(db, user_id, first)
        assert second.id not in [unit_id for unit_id, _score in neighbors]
    finally:
        db.close()
