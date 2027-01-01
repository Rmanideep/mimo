"""Zero-forgetting memory engine: immutability, bi-temporal edges, retrieval, delete."""

from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.database import Base, get_db
from app.main import app
from app.models import Entity, Fact, Source
from app.services import ingestion


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "engine.db"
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


def _extract(units: list[dict]) -> dict:
    return {"memory_units": units}


def test_original_text_survives_extraction_tidy(client: TestClient):
    raw = "I recieve a note about Mimo."
    created = client.post("/api/v1/memories/text", json={"client_id": "imm-1", "raw_text": raw}).json()
    payload = _extract(
        [{
            "content_text": raw,
            "entities": [{"name": "Mimo", "type": "concept", "is_named": True}],
            "facts": [],
            "relationships": [],
            "events": [],
            "reminders": [],
        }]
    )
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", return_value=payload),
    ):
        client.post(f"/api/v1/memories/{created['id']}/extract")
    got = client.get(f"/api/v1/memories/{created['id']}").json()
    assert got["original_text"] == raw
    assert got["raw_text"] == raw


def test_city_move_invalidates_old_residence_fact(client: TestClient):
    first = client.post(
        "/api/v1/memories/text",
        json={"client_id": "city-1", "raw_text": "I live in Vizag.", "recorded_at": "2024-01-01T00:00:00Z"},
    ).json()
    second = client.post(
        "/api/v1/memories/text",
        json={"client_id": "city-2", "raw_text": "I moved to Hyderabad.", "recorded_at": "2026-06-01T00:00:00Z"},
    ).json()
    ext_1 = _extract([{
        "content_text": "I live in Vizag.",
        "entities": [{"name": "Vizag", "type": "place", "is_named": True}],
        "facts": [{"subject": "SELF", "predicate": "lives_in", "object_value": "Vizag", "object_entity": "Vizag", "epistemic_status": "stated", "confidence": 0.95}],
        "relationships": [],
        "events": [],
        "reminders": [],
    }])
    ext_2 = _extract([{
        "content_text": "I moved to Hyderabad.",
        "entities": [{"name": "Hyderabad", "type": "place", "is_named": True}],
        "facts": [{"subject": "SELF", "predicate": "city", "object_value": "Hyderabad", "object_entity": "Hyderabad", "epistemic_status": "stated", "confidence": 0.95}],
        "relationships": [],
        "events": [],
        "reminders": [],
    }])
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", side_effect=[ext_1, ext_2]),
    ):
        client.post(f"/api/v1/memories/{first['id']}/extract")
        client.post(f"/api/v1/memories/{second['id']}/extract")

    db = client.session_factory()
    try:
        facts = db.scalars(select(Fact).where(Fact.predicate.in_(["lives_in", "city"]))).all()
        current = [f for f in facts if f.valid_until is None]
        historical = [f for f in facts if f.valid_until is not None]
        assert any(f.object_value == "Hyderabad" for f in current)
        assert any(f.object_value == "Vizag" for f in historical)
        assert all(f.invalid_at is not None for f in historical)
    finally:
        db.close()


def test_alias_merge_keeps_one_canonical_node(client: TestClient):
    first = client.post(
        "/api/v1/memories/text",
        json={"client_id": "alias-1", "raw_text": "Working on Mimo today."},
    ).json()
    second = client.post(
        "/api/v1/memories/text",
        json={"client_id": "alias-2", "raw_text": "The journal project needs a graph."},
    ).json()
    ext_1 = _extract([{
        "content_text": "Working on Mimo today.",
        "entities": [{"name": "Mimo", "type": "concept", "is_named": True}],
        "facts": [],
        "relationships": [],
        "events": [],
        "reminders": [],
    }])
    ext_2 = _extract([{
        "content_text": "The journal project needs a graph.",
        "entities": [{"name": "Mimo", "type": "concept", "is_named": True}],
        "facts": [],
        "relationships": [],
        "events": [],
        "reminders": [],
    }])
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", side_effect=[ext_1, ext_2]),
    ):
        client.post(f"/api/v1/memories/{first['id']}/extract")
        client.post(f"/api/v1/memories/{second['id']}/extract")
    db = client.session_factory()
    try:
        nodes = db.scalars(select(Entity).where(Entity.canonical_name == "Mimo")).all()
        assert len(nodes) == 1
    finally:
        db.close()


def test_soft_delete_hides_memory_but_keeps_graph_until_permanent(client: TestClient):
    created = client.post(
        "/api/v1/memories/text",
        json={"client_id": "del-1", "raw_text": "I bought a blue kettle."},
    ).json()
    payload = _extract([{
        "content_text": "Bought a blue kettle.",
        "entities": [],
        "facts": [{"subject": "SELF", "predicate": "owns", "object_value": "blue kettle", "epistemic_status": "stated", "confidence": 0.9}],
        "relationships": [],
        "events": [],
        "reminders": [],
    }])
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", return_value=payload),
    ):
        client.post(f"/api/v1/memories/{created['id']}/extract")

    assert client.delete(f"/api/v1/memories/{created['id']}").status_code == 204
    owned = [item["item"] for item in client.get("/api/v1/self-profile").json()["possessions"]]
    assert "blue kettle" not in owned

    db = client.session_factory()
    try:
        source = db.get(Source, created["id"])
        assert source is not None and source.deleted_at is not None
        facts = db.scalars(select(Fact).where(Fact.source_id == created["id"])).all()
        assert facts
    finally:
        db.close()

    assert client.delete(f"/api/v1/memories/{created['id']}", params={"permanent": "true"}).status_code == 404


def test_permanent_delete_cascades_graph(client: TestClient):
    created = client.post(
        "/api/v1/memories/text",
        json={"client_id": "del-2", "raw_text": "I bought a red kettle."},
    ).json()
    payload = _extract([{
        "content_text": "Bought a red kettle.",
        "entities": [],
        "facts": [{"subject": "SELF", "predicate": "owns", "object_value": "red kettle", "epistemic_status": "stated", "confidence": 0.9}],
        "relationships": [],
        "events": [],
        "reminders": [],
    }])
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", return_value=payload),
    ):
        client.post(f"/api/v1/memories/{created['id']}/extract")
    assert client.delete(f"/api/v1/memories/{created['id']}", params={"permanent": "true"}).status_code == 204
    db = client.session_factory()
    try:
        assert db.get(Source, created["id"]) is None
        assert db.scalars(select(Fact).where(Fact.source_id == created["id"])).all() == []
    finally:
        db.close()


def test_neighborhood_and_edge_inspection(client: TestClient):
    created = client.post(
        "/api/v1/memories/text",
        json={"client_id": "nb-1", "raw_text": "Rahul works at Microsoft."},
    ).json()
    payload = _extract([{
        "content_text": "Rahul works at Microsoft.",
        "entities": [
            {"name": "Rahul", "type": "person", "is_named": True},
            {"name": "Microsoft", "type": "organization", "is_named": True},
        ],
        "facts": [{"subject": "Rahul", "predicate": "works_at", "object_value": "Microsoft", "object_entity": "Microsoft", "epistemic_status": "stated", "confidence": 0.9}],
        "relationships": [{"from": "Rahul", "to": "Microsoft", "relation_type": "works_at", "epistemic_status": "stated", "confidence": 0.9}],
        "events": [],
        "reminders": [],
    }])
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", return_value=payload),
    ):
        client.post(f"/api/v1/memories/{created['id']}/extract")
    people = client.get("/api/v1/entities", params={"entity_type": "person"}).json()
    rahul = next(e for e in people if e["canonical_name"] == "Rahul")
    neighborhood = client.get(f"/api/v1/entities/{rahul['id']}/neighborhood", params={"hops": 2})
    assert neighborhood.status_code == 200
    body = neighborhood.json()
    assert body["entity"]["canonical_name"] == "Rahul"
    assert body["edges"]
    edge_id = body["edges"][0]["id"]
    inspected = client.get(f"/api/v1/edges/{edge_id}")
    assert inspected.status_code == 200
    assert inspected.json()["episode_id"] == created["id"]


def test_search_ranks_keyword_hits(client: TestClient):
    client.post("/api/v1/memories/text", json={"client_id": "s-old", "raw_text": "Bought mangoes yesterday."})
    client.post("/api/v1/memories/text", json={"client_id": "s-new", "raw_text": "Planning a trip to Goa."})
    result = client.get("/api/v1/search", params={"q": "Goa"}).json()
    assert result["total"] >= 1
    assert "Goa" in (result["items"][0]["raw_text"] or "")
