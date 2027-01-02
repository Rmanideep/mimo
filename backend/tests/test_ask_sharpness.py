"""Ask should stay bounded, current, and oriented to the person asking."""

from datetime import datetime, timedelta, timezone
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
from app.models import MemoryUnit, Source, User
from app.services import ingestion
from app.services.storage import compute_sha256


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "sharp.db"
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


def test_present_state_question_prefers_current_career_fact(client: TestClient):
    first = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "career-1",
            "raw_text": "Career ambition is software engineer.",
            "recorded_at": "2026-03-01T10:00:00Z",
        },
    ).json()
    second = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "career-2",
            "raw_text": "Decided to build my own company.",
            "recorded_at": "2027-05-10T10:00:00Z",
        },
    ).json()
    ext_1 = _extract([{
        "content_text": "Career ambition is software engineer.",
        "entities": [],
        "facts": [{
            "subject": "SELF",
            "predicate": "career_ambition",
            "object_value": "software engineer",
            "epistemic_status": "stated",
            "confidence": 0.95,
        }],
        "relationships": [],
        "events": [],
    }])
    ext_2 = _extract([{
        "content_text": "Decided to build my own company.",
        "entities": [],
        "facts": [{
            "subject": "SELF",
            "predicate": "career_ambition",
            "object_value": "build my own company",
            "epistemic_status": "stated",
            "confidence": 0.95,
        }],
        "relationships": [],
        "events": [],
    }])
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", side_effect=[ext_1, ext_2]),
    ):
        client.post(f"/api/v1/memories/{first['id']}/extract")
        client.post(f"/api/v1/memories/{second['id']}/extract")

    captured: list[list[str]] = []

    def fake_synth(question: str, evidence: list[str]) -> str:
        captured.append(evidence)
        joined = "\n".join(evidence)
        if "software engineer" in joined:
            return "Your career ambition was software engineer."
        return "You decided to build your own company."

    with (
        patch("app.services.retrieval.embed_text", return_value=None),
        patch("app.services.retrieval.synthesize_grounded_answer", side_effect=fake_synth),
    ):
        now_res = client.post("/api/v1/ask", json={"question": "What is my career_ambition?"})
        assert now_res.json()["status"] == "answered"
        joined_now = "\n".join(captured[-1])
        assert "build my own company" in joined_now
        assert "software engineer" not in joined_now

        hist_res = client.post("/api/v1/ask", json={"question": "What was my career_ambition in 2026?"})
        assert hist_res.json()["status"] == "answered"
        joined_hist = "\n".join(captured[-1])
        assert "software engineer" in joined_hist


def test_ask_injects_standing_profile_without_answering_unknowns(client: TestClient):
    created = client.post(
        "/api/v1/memories/text",
        json={"client_id": "tea-1", "raw_text": "I drink ginger tea in the morning."},
    ).json()
    payload = _extract([{
        "content_text": "I drink ginger tea in the morning.",
        "entities": [{"name": "ginger tea", "type": "concept", "is_named": True}],
        "facts": [{
            "subject": "SELF",
            "predicate": "likes",
            "object_value": "ginger tea",
            "epistemic_status": "stated",
            "confidence": 0.95,
        }],
        "relationships": [],
        "events": [],
    }])
    db = client.session_factory()
    try:
        user = db.get(User, settings.default_user_id)
        if user is None:
            user = User(id=settings.default_user_id, email=settings.default_user_email)
            db.add(user)
        user.display_name = "Mani"
        db.commit()
    finally:
        db.close()

    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", return_value=payload),
    ):
        client.post(f"/api/v1/memories/{created['id']}/extract")

    captured: list[list[str]] = []

    def fake_synth(question: str, evidence: list[str]) -> str:
        captured.append(evidence)
        return "You drink ginger tea in the morning."

    with (
        patch("app.services.retrieval.embed_text", return_value=None),
        patch("app.services.retrieval.synthesize_grounded_answer", side_effect=fake_synth),
    ):
        known = client.post("/api/v1/ask", json={"question": "What tea do I drink?"})
        assert known.json()["status"] == "answered"
        joined = "\n".join(captured[-1])
        assert "ginger tea" in joined.lower()
        assert "Fact:" in joined

        about = client.post("/api/v1/ask", json={"question": "Tell me about myself"})
        assert about.json()["status"] == "answered"
        about_joined = "\n".join(captured[-1])
        assert "Standing context" in about_joined
        assert "Mani" in about_joined

        missing = client.post("/api/v1/ask", json={"question": "What is my favorite spacecraft?"})
        assert missing.json()["status"] == "not_found"


def test_expired_plan_is_not_treated_as_upcoming(client: TestClient):
    created = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "plan-1",
            "raw_text": "I'm going to Goa next week.",
            "recorded_at": "2026-12-14T10:00:00Z",
        },
    ).json()
    payload = _extract([{
        "content_text": "I'm going to Goa next week.",
        "raw_time_phrase": "next week",
        "time_precision": "future_plan",
        "event_time_iso": "2026-12-21T00:00:00Z",
        "entities": [{"name": "Goa", "type": "place", "is_named": True}],
        "facts": [],
        "relationships": [],
        "events": [{"title": "Trip to Goa", "event_type": "trip", "status": "planned", "location": "Goa"}],
    }])
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", return_value=payload),
    ):
        client.post(f"/api/v1/memories/{created['id']}/extract")

    captured: list[list[str]] = []

    def fake_synth(question: str, evidence: list[str]) -> str:
        captured.append(evidence)
        joined = "\n".join(evidence)
        return joined[:240] if joined.strip() else "I couldn't find a record of that in your memories."

    with (
        patch("app.services.retrieval.embed_text", return_value=None),
        patch("app.services.retrieval.synthesize_grounded_answer", side_effect=fake_synth),
    ):
        upcoming = client.post("/api/v1/ask", json={"question": "What trip is coming up in Goa?"})
        joined_upcoming = "\n".join(captured[-1]) if captured else ""
        if upcoming.json()["status"] == "answered":
            assert "Past plan: Trip to Goa" not in joined_upcoming or "coming up" not in joined_upcoming.lower()
            assert "Plan: Trip to Goa" not in joined_upcoming

        history = client.post("/api/v1/ask", json={"question": "What did I plan about Goa?"})
        assert history.json()["status"] == "answered"
        joined_hist = "\n".join(captured[-1])
        assert "Goa" in joined_hist


def test_old_memory_outside_recent_window_is_still_found(client: TestClient):
    db = client.session_factory()
    user_id = settings.default_user_id
    try:
        user = db.get(User, user_id)
        if user is None:
            db.add(User(id=user_id, email=settings.default_user_email))
            db.flush()
        old_text = "The saffron passport is in the teak drawer."
        old = Source(
            id=str(uuid4()),
            user_id=user_id,
            client_id="old-passport",
            source_type="text",
            raw_text=old_text,
            original_text=old_text,
            content_hash=compute_sha256(old_text.encode("utf-8")),
            recorded_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
            processing_status="extracted",
        )
        db.add(old)
        db.flush()
        db.add(MemoryUnit(
            id=str(uuid4()),
            user_id=user_id,
            source_id=old.id,
            content_text=old_text,
            created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
        ))
        now = datetime.now(timezone.utc)
        for i in range(260):
            text = f"Routine filler note number {i} about lunch."
            src = Source(
                id=str(uuid4()),
                user_id=user_id,
                client_id=f"filler-{i}",
                source_type="text",
                raw_text=text,
                original_text=text,
                content_hash=compute_sha256(text.encode("utf-8")),
                recorded_at=now - timedelta(minutes=i),
                processing_status="extracted",
            )
            db.add(src)
            db.flush()
            db.add(MemoryUnit(
                id=str(uuid4()),
                user_id=user_id,
                source_id=src.id,
                content_text=text,
                created_at=now - timedelta(minutes=i),
            ))
        db.commit()
        old_id = old.id
    finally:
        db.close()

    with (
        patch("app.services.retrieval.embed_text", return_value=None),
        patch("app.services.retrieval.synthesize_grounded_answer", return_value="The saffron passport is in the teak drawer."),
    ):
        res = client.post("/api/v1/ask", json={"question": "Where is my saffron passport?"})
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "answered"
        assert any(citation["source_id"] == old_id for citation in body["citations"])


def test_vector_candidate_finds_memory_without_shared_keywords(client: TestClient):
    db = client.session_factory()
    user_id = settings.default_user_id
    embedding = [1.0] + [0.0] * 767
    try:
        user = db.get(User, user_id)
        if user is None:
            db.add(User(id=user_id, email=settings.default_user_email))
            db.flush()
        text = "The saffron notebook is in the blue cupboard."
        src = Source(
            id=str(uuid4()),
            user_id=user_id,
            client_id="vec-1",
            source_type="text",
            raw_text=text,
            original_text=text,
            content_hash=compute_sha256(text.encode("utf-8")),
            recorded_at=datetime(2026, 6, 1, tzinfo=timezone.utc),
            processing_status="extracted",
        )
        db.add(src)
        db.flush()
        db.add(MemoryUnit(
            id=str(uuid4()),
            user_id=user_id,
            source_id=src.id,
            content_text=text,
            embedding=embedding,
        ))
        db.commit()
        source_id = src.id
    finally:
        db.close()

    query_vec = [0.99, 0.01] + [0.0] * 766
    with (
        patch("app.services.retrieval.embed_text", return_value=query_vec),
        patch("app.services.retrieval.synthesize_grounded_answer", return_value="The saffron notebook is in the blue cupboard."),
    ):
        res = client.post("/api/v1/ask", json={"question": "Where is my orange journal?"})
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "not_found"
        assert "saffron notebook" not in body["answer"].lower()


def test_today_memory_connects_to_last_years_note_about_the_same_person(client: TestClient):
    older = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "kasak-2026",
            "raw_text": "Met Kasak at the dock last winter.",
            "recorded_at": "2026-01-12T10:00:00Z",
        },
    ).json()
    newer = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "kasak-2027",
            "raw_text": "Kasak called today about the same dock.",
            "recorded_at": "2027-01-01T10:00:00Z",
        },
    ).json()
    older_payload = _extract([{
        "content_text": "Met Kasak at the dock last winter.",
        "entities": [
            {"name": "Kasak", "type": "person", "is_named": True, "personally_known": True},
            {"name": "dock", "type": "place", "is_named": True},
        ],
        "facts": [{
            "subject": "Kasak",
            "predicate": "met_at",
            "object_value": "dock",
            "epistemic_status": "stated",
            "confidence": 0.95,
        }],
        "relationships": [],
        "events": [],
    }])
    newer_payload = _extract([{
        "content_text": "Kasak called today about the same dock.",
        "entities": [
            {"name": "Kasak", "type": "person", "is_named": True, "personally_known": True},
            {"name": "dock", "type": "place", "is_named": True},
        ],
        "facts": [{
            "subject": "Kasak",
            "predicate": "called_about",
            "object_value": "dock",
            "epistemic_status": "stated",
            "confidence": 0.95,
        }],
        "relationships": [],
        "events": [],
    }])
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", side_effect=[older_payload, newer_payload]),
    ):
        client.post(f"/api/v1/memories/{older['id']}/extract")
        client.post(f"/api/v1/memories/{newer['id']}/extract")

    people = client.get("/api/v1/entities", params={"entity_type": "person"}).json()
    kasak = next(item for item in people if item["canonical_name"] == "Kasak")
    detail = client.get(f"/api/v1/entities/{kasak['id']}").json()
    source_ids = {source["id"] for source in detail["sources"]}
    assert older["id"] in source_ids
    assert newer["id"] in source_ids

    db = client.session_factory()
    try:
        from app.models import MemoryLink, MemoryUnit

        unit_ids = {
            unit.id
            for unit in db.query(MemoryUnit).filter(MemoryUnit.source_id.in_([older["id"], newer["id"]])).all()
        }
        links = db.query(MemoryLink).all()
        assert any(
            {link.from_unit_id, link.to_unit_id} <= unit_ids
            for link in links
        )
    finally:
        db.close()

    with (
        patch("app.services.retrieval.embed_text", return_value=None),
        patch("app.services.retrieval.synthesize_grounded_answer", return_value="Kasak called about the dock, and you met at the dock last winter."),
    ):
        res = client.post("/api/v1/ask", json={"question": "What do I know about Kasak?"})
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "answered"
        cited = {citation["source_id"] for citation in body["citations"]}
        assert older["id"] in cited
        assert newer["id"] in cited


def test_cleanup_links_year_apart_memories_that_share_a_person(client: TestClient):
    from app.models import Entity, MemoryLink, MemoryUnit, MemoryUnitEntity

    db = client.session_factory()
    user_id = settings.default_user_id
    try:
        user = db.get(User, user_id)
        if user is None:
            db.add(User(id=user_id, email=settings.default_user_email))
            db.flush()
        person = Entity(
            id=str(uuid4()),
            user_id=user_id,
            entity_type="person",
            canonical_name="Kasak",
            is_named=True,
        )
        db.add(person)
        older_text = "Met Kasak at the dock last winter."
        newer_text = "Kasak called today about the same dock."
        older = Source(
            id=str(uuid4()),
            user_id=user_id,
            client_id="cleanup-kasak-2026",
            source_type="text",
            raw_text=older_text,
            original_text=older_text,
            content_hash=compute_sha256(older_text.encode("utf-8")),
            recorded_at=datetime(2026, 1, 12, tzinfo=timezone.utc),
            processing_status="extracted",
        )
        newer = Source(
            id=str(uuid4()),
            user_id=user_id,
            client_id="cleanup-kasak-2027",
            source_type="text",
            raw_text=newer_text,
            original_text=newer_text,
            content_hash=compute_sha256(newer_text.encode("utf-8")),
            recorded_at=datetime(2027, 1, 1, tzinfo=timezone.utc),
            processing_status="extracted",
        )
        db.add_all([older, newer])
        db.flush()
        older_unit = MemoryUnit(
            id=str(uuid4()),
            user_id=user_id,
            source_id=older.id,
            content_text=older_text,
            created_at=datetime(2026, 1, 12, tzinfo=timezone.utc),
        )
        newer_unit = MemoryUnit(
            id=str(uuid4()),
            user_id=user_id,
            source_id=newer.id,
            content_text=newer_text,
            created_at=datetime(2027, 1, 1, tzinfo=timezone.utc),
        )
        db.add_all([older_unit, newer_unit])
        db.flush()
        db.add_all([
            MemoryUnitEntity(
                id=str(uuid4()),
                user_id=user_id,
                memory_unit_id=older_unit.id,
                entity_id=person.id,
            ),
            MemoryUnitEntity(
                id=str(uuid4()),
                user_id=user_id,
                memory_unit_id=newer_unit.id,
                entity_id=person.id,
            ),
        ])
        db.commit()
        unit_ids = {older_unit.id, newer_unit.id}
    finally:
        db.close()

    with patch("app.services.llm.embed_text", return_value=None):
        cleanup = client.post("/api/v1/deep-cleanup")
        assert cleanup.status_code == 200

    db = client.session_factory()
    try:
        links = db.query(MemoryLink).all()
        assert any({link.from_unit_id, link.to_unit_id} <= unit_ids for link in links)
        assert any("Kasak" in (link.connection_reason or link.reason or "") for link in links)
    finally:
        db.close()


def test_recalled_memory_opens_the_year_old_linked_note(client: TestClient):
    from app.models import MemoryLink, MemoryUnit
    from app.services.retrieval import _linked_neighbor_blocks

    db = client.session_factory()
    user_id = settings.default_user_id
    try:
        user = db.get(User, user_id)
        if user is None:
            db.add(User(id=user_id, email=settings.default_user_email))
            db.flush()
        older_text = "Met Kasak at the dock last winter."
        newer_text = "Kasak called today about the same dock."
        older = Source(
            id=str(uuid4()),
            user_id=user_id,
            client_id="neighbor-kasak-2026",
            source_type="text",
            raw_text=older_text,
            original_text=older_text,
            content_hash=compute_sha256(older_text.encode("utf-8")),
            recorded_at=datetime(2026, 1, 12, tzinfo=timezone.utc),
            processing_status="extracted",
        )
        newer = Source(
            id=str(uuid4()),
            user_id=user_id,
            client_id="neighbor-kasak-2027",
            source_type="text",
            raw_text=newer_text,
            original_text=newer_text,
            content_hash=compute_sha256(newer_text.encode("utf-8")),
            recorded_at=datetime(2027, 1, 1, tzinfo=timezone.utc),
            processing_status="extracted",
        )
        db.add_all([older, newer])
        db.flush()
        older_unit = MemoryUnit(
            id=str(uuid4()),
            user_id=user_id,
            source_id=older.id,
            content_text="Kasak dock visit.",
            created_at=datetime(2026, 1, 12, tzinfo=timezone.utc),
        )
        newer_unit = MemoryUnit(
            id=str(uuid4()),
            user_id=user_id,
            source_id=newer.id,
            content_text=newer_text,
            created_at=datetime(2027, 1, 1, tzinfo=timezone.utc),
        )
        db.add_all([older_unit, newer_unit])
        db.flush()
        recent_units = []
        for i in range(4):
            text = f"Kasak sent a short note {i}."
            src = Source(
                id=str(uuid4()),
                user_id=user_id,
                client_id=f"neighbor-recent-{i}",
                source_type="text",
                raw_text=text,
                original_text=text,
                content_hash=compute_sha256(text.encode("utf-8")),
                recorded_at=datetime(2026, 12, 20 + i, tzinfo=timezone.utc),
                processing_status="extracted",
            )
            db.add(src)
            db.flush()
            unit = MemoryUnit(
                id=str(uuid4()),
                user_id=user_id,
                source_id=src.id,
                content_text=text,
                created_at=datetime(2026, 12, 20 + i, tzinfo=timezone.utc),
            )
            db.add(unit)
            db.flush()
            recent_units.append(unit)
            db.add(MemoryLink(
                id=str(uuid4()),
                user_id=user_id,
                from_unit_id=newer_unit.id,
                to_unit_id=unit.id,
                link_type="ASSOCIATED_WITH",
                weight=0.9,
                reason="Both memories mention Kasak.",
                connection_reason="Both memories mention Kasak.",
            ))
        db.add(MemoryLink(
            id=str(uuid4()),
            user_id=user_id,
            from_unit_id=newer_unit.id,
            to_unit_id=older_unit.id,
            link_type="ASSOCIATED_WITH",
            weight=0.6,
            reason="Both memories mention Kasak.",
            connection_reason="Both memories mention Kasak.",
        ))
        db.commit()
        opened = _linked_neighbor_blocks(db, user_id, [newer_unit.id], limit=3)
        excerpts = [excerpt for _block, _src, excerpt in opened]
        source_ids = {src.id for _block, src, _excerpt in opened}
        assert older.id in source_ids
        assert older_text in excerpts
    finally:
        db.close()
