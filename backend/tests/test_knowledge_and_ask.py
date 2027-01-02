"""Tests for Milestones 2-4: extraction, bitemporal facts, disambiguation, and Ask AI."""

from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.database import Base, get_db
from app.main import app
from app.models import Correction, Entity
from app.services import ingestion


def _phrase_from_records(question: str, evidence_blocks: list[str], **_kwargs: object) -> str:
    """Stand in for the model: repeat the records, never a canned Ask sentence."""
    text = " ".join(evidence_blocks)
    return text[:400] if text.strip() else "I couldn't find a record of that in your memories."


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide an isolated TestClient with a temporary SQLite DB and media vault."""
    db_path = tmp_path / "test_kg.db"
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


def test_extraction_preserves_planned_vs_occurred_and_multihop(client: TestClient):
    res = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "m-goa",
            "raw_text": "I'm going to Goa next week. Spoke to Rahul; his cousin lives there and is a great cook.",
            "recorded_at": "2026-12-14T10:00:00Z",
        },
    )
    source_id = res.json()["id"]

    mock_extraction = {
        "memory_units": [
            {
                "content_text": "Planning trip to Goa next week; Rahul's cousin lives in Goa and is a great cook.",
                "knowledge_domain": "people",
                "raw_time_phrase": "next week",
                "time_precision": "future_plan",
                "event_time_iso": "2026-12-21T00:00:00Z",
                "entities": [
                    {"name": "Goa", "type": "place", "is_named": True},
                    {"name": "Rahul", "type": "person", "is_named": True},
                    {"name": "Rahul's cousin", "type": "person", "is_named": False},
                    {"name": "cooking", "type": "skill", "is_named": True},
                ],
                "facts": [],
                "relationships": [
                    {"from": "Rahul", "to": "Rahul's cousin", "relation_type": "cousin_of", "epistemic_status": "stated", "confidence": 0.95},
                    {"from": "Rahul's cousin", "to": "Goa", "relation_type": "lives_in", "epistemic_status": "stated", "confidence": 0.9},
                    {"from": "Rahul's cousin", "to": "cooking", "relation_type": "has_skill", "epistemic_status": "stated", "confidence": 0.9},
                ],
                "events": [
                    {"title": "Trip to Goa", "event_type": "trip", "status": "planned", "location": "Goa"}
                ],
            }
        ]
    }

    with (
        patch("app.services.extraction.extract_structured_memory", return_value=mock_extraction),
        patch("app.services.extraction.embed_text", return_value=None),
    ):
        ext_res = client.post(f"/api/v1/memories/{source_id}/extract")
        assert ext_res.status_code == 200

    entities = client.get("/api/v1/entities").json()
    names = {e["canonical_name"]: e for e in entities}
    assert "Rahul" in names
    assert "Rahul's cousin" in names
    assert names["Rahul's cousin"]["is_named"] is False

    goa_detail = client.get(f"/api/v1/entities/{names['Goa']['id']}").json()
    assert goa_detail["events"][0]["status"] == "planned"

    # Ask AI multi-hop question + honest abstention
    with (
        patch("app.services.retrieval.embed_text", return_value=None),
        patch("app.services.retrieval.synthesize_grounded_answer", return_value="Rahul's cousin lives in Goa and is a great cook."),
    ):
        ask_ok = client.post("/api/v1/ask", json={"question": "Who does Rahul know in Goa who can cook?"})
        assert ask_ok.status_code == 200
        assert ask_ok.json()["status"] == "answered"
        assert len(ask_ok.json()["citations"]) >= 1

        ask_missing = client.post("/api/v1/ask", json={"question": "What is my favorite spacecraft?"})
        assert ask_missing.status_code == 200
        assert ask_missing.json()["status"] == "not_found"


def test_bitemporal_fact_evolution_and_correction(client: TestClient):
    s1 = client.post(
        "/api/v1/memories/text",
        json={"client_id": "amb-2026", "raw_text": "I want to become a software engineer.", "recorded_at": "2026-01-10T00:00:00Z"},
    ).json()["id"]
    s2 = client.post(
        "/api/v1/memories/text",
        json={"client_id": "amb-2027", "raw_text": "I decided to build my own company.", "recorded_at": "2027-03-15T00:00:00Z"},
    ).json()["id"]

    ext_1 = {
        "memory_units": [{
            "content_text": "Wants to become a software engineer.",
            "knowledge_domain": "self",
            "event_time_iso": "2026-01-10T00:00:00Z",
            "entities": [],
            "facts": [{"subject": "SELF", "predicate": "career_ambition", "object_value": "Become a software engineer", "epistemic_status": "stated", "confidence": 0.95}],
            "relationships": [],
            "events": [],
        }]
    }
    ext_2 = {
        "memory_units": [{
            "content_text": "Decided to build my own company.",
            "knowledge_domain": "self",
            "event_time_iso": "2027-03-15T00:00:00Z",
            "entities": [],
            "facts": [{"subject": "SELF", "predicate": "career_ambition", "object_value": "Build my own company", "epistemic_status": "stated", "confidence": 0.95}],
            "relationships": [],
            "events": [],
        }]
    }

    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", side_effect=[ext_1, ext_2]),
    ):
        client.post(f"/api/v1/memories/{s1}/extract")
        client.post(f"/api/v1/memories/{s2}/extract")

    all_entities = client.get("/api/v1/entities", params={"include_self": "true"}).json()
    self_ent = next(e for e in all_entities if e["is_self"])
    self_detail = client.get(f"/api/v1/entities/{self_ent['id']}").json()
    facts = self_detail["facts"]
    assert len(facts) == 2
    assert facts[0]["object_value"] == "Become a software engineer"
    assert facts[0]["valid_until"] is not None  # Closed out, not overwritten!
    assert facts[1]["object_value"] == "Build my own company"
    assert facts[1]["valid_until"] is None

    # Correct the first fact and verify Correction audit record
    patch_res = client.patch(
        f"/api/v1/facts/{facts[0]['id']}",
        json={"object_value": "Become a systems engineer", "reason": "Clarified phrasing"},
    )
    assert patch_res.status_code == 200
    assert patch_res.json()["object_value"] == "Become a systems engineer"

    with client.session_factory() as db:  # type: ignore[attr-defined]
        corrections = db.query(Correction).all()
        assert len(corrections) == 1
        assert corrections[0].previous_value["object_value"] == "Become a software engineer"


def test_ambiguous_person_triggers_clarification_in_ask(client: TestClient):
    # Seed two distinct people both named/aliased Rahul
    with client.session_factory() as db:  # type: ignore[attr-defined]
        from app.models import Fact
        from app.services.ingestion import ensure_default_user
        ensure_default_user(db, settings.default_user_id)
        db.add_all([
            Entity(id="ent-r1", user_id=settings.default_user_id, entity_type="person", canonical_name="Rahul (Microsoft)", aliases=["Rahul"]),
            Entity(id="ent-r2", user_id=settings.default_user_id, entity_type="person", canonical_name="Rahul (College)", aliases=["Rahul"]),
        ])
        db.commit()

    ask_res = client.post("/api/v1/ask", json={"question": "Where did I meet Rahul?"})
    assert ask_res.status_code == 200
    data = ask_res.json()
    assert data["status"] == "needs_clarification"
    assert len(data["clarification_options"]) == 2


def test_deterministic_consolidation_acquaintances_habits_and_evolution(client: TestClient):
    s1 = client.post(
        "/api/v1/memories/text",
        json={"client_id": "c-1", "raw_text": "Went for a morning walk and spoke with Rahul.", "recorded_at": "2026-12-01T07:00:00Z"},
    ).json()["id"]
    s2 = client.post(
        "/api/v1/memories/text",
        json={"client_id": "c-2", "raw_text": "Another morning walk; Rahul invited me to play basketball.", "recorded_at": "2026-12-08T07:00:00Z"},
    ).json()["id"]
    s3 = client.post(
        "/api/v1/memories/text",
        json={"client_id": "c-3", "raw_text": "In 2026 I wanted to be a software engineer, now I want to build my own company.", "recorded_at": "2026-12-14T09:00:00Z"},
    ).json()["id"]

    ext_1 = {
        "memory_units": [{
            "content_text": "Morning walk and spoke with Rahul.",
            "knowledge_domain": "mixed",
            "entities": [{"name": "Rahul", "type": "person", "is_named": True}],
            "facts": [
                {"subject": "SELF", "predicate": "habit", "object_value": "Morning walk", "epistemic_status": "stated", "confidence": 0.9},
                {"subject": "Rahul", "predicate": "mentioned", "object_value": "Yes", "epistemic_status": "stated", "confidence": 0.9},
            ],
            "relationships": [],
            "events": [],
        }]
    }
    ext_2 = {
        "memory_units": [{
            "content_text": "Morning walk and basketball invite from Rahul.",
            "knowledge_domain": "mixed",
            "entities": [{"name": "Rahul", "type": "person", "is_named": True}],
            "facts": [
                {"subject": "SELF", "predicate": "habit", "object_value": "Morning walk", "epistemic_status": "stated", "confidence": 0.9},
                {"subject": "Rahul", "predicate": "activity", "object_value": "Basketball", "epistemic_status": "stated", "confidence": 0.9},
            ],
            "relationships": [],
            "events": [],
        }]
    }
    ext_3 = {
        "memory_units": [{
            "content_text": "Wants to build own company.",
            "knowledge_domain": "self",
            "entities": [],
                "facts": [
                    {"subject": "SELF", "predicate": "career_ambition", "object_value": "Software engineer", "epistemic_status": "stated", "confidence": 0.9},
                    {"subject": "SELF", "predicate": "career_ambition", "object_value": "Build my own company", "epistemic_status": "stated", "confidence": 0.95},
                ],
            "relationships": [],
            "events": [],
        }]
    }

    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", side_effect=[ext_1, ext_2, ext_3]),
    ):
        client.post(f"/api/v1/memories/{s1}/extract")
        client.post(f"/api/v1/memories/{s2}/extract")
        client.post(f"/api/v1/memories/{s3}/extract")

    # Run deterministic consolidation (no LLM!)
    cons_res = client.post("/api/v1/consolidate", params={"min_sources": 2})
    assert cons_res.status_code == 200
    interps = cons_res.json()
    categories = {i["category"] for i in interps}
    assert "acquaintance_growth" in categories
    assert "recurring_habit" in categories
    assert "self_evolution" in categories

    # Confirm one interpretation and verify Ask AI can retrieve patterns
    habit = next(i for i in interps if i["category"] == "recurring_habit")
    rev_res = client.post(f"/api/v1/interpretations/{habit['id']}/review", json={"action": "confirm"})
    assert rev_res.status_code == 200
    assert rev_res.json()["epistemic_status"] == "confirmed"

    with (
        patch("app.services.retrieval.embed_text", return_value=None),
        patch("app.services.retrieval.synthesize_grounded_answer", return_value="You have a recurring habit of Morning walk."),
    ):
        ask_pat = client.post("/api/v1/ask", json={"question": "What recurring habits do you notice?"})
        assert ask_pat.status_code == 200
        assert ask_pat.json()["status"] == "answered"
        assert len(ask_pat.json()["citations"]) >= 2


def test_amem_links_temporal_scoping_and_abstention_gate(client: TestClient):
    s1 = client.post(
        "/api/v1/memories/text",
        json={"client_id": "t-2026", "raw_text": "My favorite coffee is espresso. In 2026 I wanted to become a software engineer.", "recorded_at": "2026-03-01T10:00:00Z"},
    ).json()["id"]
    s2 = client.post(
        "/api/v1/memories/text",
        json={"client_id": "t-2027", "raw_text": "In 2027 I decided to build my own company.", "recorded_at": "2027-05-10T10:00:00Z"},
    ).json()["id"]

    ext_1 = {
        "memory_units": [{
            "content_text": "Favorite coffee is espresso and career ambition is software engineer.",
            "knowledge_domain": "self",
            "event_time_iso": "2026-03-01T10:00:00Z",
            "entities": [{"name": "espresso", "type": "concept", "is_named": True}],
            "facts": [
                {"subject": "SELF", "predicate": "favorite_coffee", "object_value": "espresso", "epistemic_status": "stated", "confidence": 0.9},
                {"subject": "SELF", "predicate": "career_ambition", "object_value": "software engineer", "epistemic_status": "stated", "confidence": 0.95},
            ],
            "relationships": [],
            "events": [{"title": "Career goal set", "event_type": "milestone", "status": "occurred"}],
        }]
    }
    ext_2 = {
        "memory_units": [{
            "content_text": "Decided to build my own company.",
            "knowledge_domain": "self",
            "event_time_iso": "2027-05-10T10:00:00Z",
            "entities": [],
            "facts": [
                {"subject": "SELF", "predicate": "career_ambition", "object_value": "build my own company", "epistemic_status": "stated", "confidence": 0.95},
            ],
            "relationships": [],
            "events": [],
        }]
    }

    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", side_effect=[ext_1, ext_2]),
    ):
        client.post(f"/api/v1/memories/{s1}/extract")
        client.post(f"/api/v1/memories/{s2}/extract")

    # 1. A-Mem Zettelkasten state_update link created between s2 and s1
    related = client.get(f"/api/v1/memories/{s2}/related").json()
    assert len(related) == 1
    assert related[0]["source"]["id"] == s1
    assert related[0]["link_type"] == "state_update"

    # 2. Temporal scoping prevents chronological collapse
    captured_evidence: list[list[str]] = []

    def fake_synth(question: str, evidence: list[str]) -> str:
        captured_evidence.append(evidence)
        return _phrase_from_records(question, evidence)

    with (
        patch("app.services.retrieval.embed_text", return_value=None),
        patch("app.services.retrieval.synthesize_grounded_answer", side_effect=fake_synth),
    ):
        # Asking "right now" should not include the closed-out 2026 software engineer fact
        now_res = client.post("/api/v1/ask", json={"question": "What is my career_ambition right now?"})
        assert now_res.json()["status"] == "answered"
        joined_now = "\n".join(captured_evidence[-1])
        assert "build my own company" in joined_now
        assert "software engineer" not in joined_now

        # Asking about 2026 should retrieve the 2026 fact
        y2026_res = client.post("/api/v1/ask", json={"question": "What was my career_ambition in 2026?"})
        assert y2026_res.json()["status"] == "answered"
        joined_2026 = "\n".join(captured_evidence[-1])
        assert "software engineer" in joined_2026

        # LongMemEval abstention: single weak keyword 'favorite' should NOT trigger 'favorite coffee' for 'spacecraft'
        abs_res = client.post("/api/v1/ask", json={"question": "What is my favorite spacecraft?"})
        assert abs_res.json()["status"] == "not_found"


def test_ebbinghaus_tiering_wearable_metadata_and_deletion_purge(client: TestClient):
    # Capture an old 2020 trivial note from a watch and two recent habit notes
    s_old = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "watch-2020",
            "raw_text": "Picked up groceries on the way home.",
            "recorded_at": "2020-02-01T18:00:00Z",
            "capture_device": "watch",
            "session_group_id": "sess-2020-02",
        },
    ).json()
    assert s_old["capture_device"] == "watch"
    assert s_old["session_group_id"] == "sess-2020-02"

    s_h1 = client.post(
        "/api/v1/memories/text",
        json={"client_id": "h-1", "raw_text": "Did evening meditation.", "recorded_at": "2026-12-10T20:00:00Z"},
    ).json()["id"]
    s_h2 = client.post(
        "/api/v1/memories/text",
        json={"client_id": "h-2", "raw_text": "Did evening meditation again.", "recorded_at": "2026-12-12T20:00:00Z"},
    ).json()["id"]

    ext_old = {
        "memory_units": [{
            "content_text": "Picked up groceries on the way home.",
            "knowledge_domain": "mixed",
            "importance": 0.2,
            "event_time_iso": "2020-02-01T18:00:00Z",
            "entities": [],
            "facts": [],
            "relationships": [],
            "events": [],
        }]
    }
    ext_h1 = {
        "memory_units": [{
            "content_text": "Did evening meditation.",
            "knowledge_domain": "self",
            "entities": [],
            "facts": [{"subject": "SELF", "predicate": "habit", "object_value": "Evening meditation", "epistemic_status": "stated", "confidence": 0.9}],
            "relationships": [],
            "events": [],
        }]
    }
    ext_h2 = {
        "memory_units": [{
            "content_text": "Did evening meditation again.",
            "knowledge_domain": "self",
            "entities": [],
            "facts": [{"subject": "SELF", "predicate": "habit", "object_value": "Evening meditation", "epistemic_status": "stated", "confidence": 0.9}],
            "relationships": [],
            "events": [],
        }]
    }

    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", side_effect=[ext_old, ext_h1, ext_h2]),
    ):
        client.post(f"/api/v1/memories/{s_old['id']}/extract")
        client.post(f"/api/v1/memories/{s_h1}/extract")
        client.post(f"/api/v1/memories/{s_h2}/extract")

    # Consolidation assigns cold_archive to the 2020 trivial note
    cons = client.post("/api/v1/consolidate", params={"min_sources": 2}).json()
    assert len(cons) == 1
    assert cons[0]["evidence_count"] == 2

    with (
        patch("app.services.retrieval.embed_text", return_value=None),
        patch(
            "app.services.retrieval.synthesize_grounded_answer",
            return_value="You picked up groceries on the way home.",
        ),
    ):
        # A vague everyday question can leave an old unused note quiet.
        vague = client.post("/api/v1/ask", json={"question": "What happened?"})
        assert vague.json()["status"] == "not_found"

        # Naming the topic still opens the preserved 2020 memory.
        topic = client.post("/api/v1/ask", json={"question": "Did I pick up groceries?"})
        assert topic.json()["status"] == "answered"

        # Year-scoped query still retrieves the preserved 2020 memory!
        y2020 = client.post("/api/v1/ask", json={"question": "Did I pick up groceries in 2020?"})
        assert y2020.json()["status"] == "answered"

    # Deleting s_h1 scrubs it from the consolidated Interpretation's provenance
    del_res = client.delete(f"/api/v1/memories/{s_h1}", params={"permanent": "true"})
    assert del_res.status_code == 204
    interps_after = client.get("/api/v1/interpretations").json()
    assert len(interps_after) == 1
    assert interps_after[0]["evidence_count"] == 1
    assert s_h1 not in interps_after[0]["supporting_source_ids"]


def test_ephemeral_zero_retention_and_portable_export(client: TestClient):
    from app.services.transcription import TranscriptionResult

    mock_asr = TranscriptionResult(
        text="Ephemeral voice test without server storage.",
        segments=[],
        model_name="faster-whisper/small.en",
        duration_ms=42,
    )
    with patch("app.routers.ephemeral.transcribe_audio_file", return_value=mock_asr):
        tr_res = client.post(
            "/api/v1/ephemeral/transcribe",
            files={"file": ("eph.m4a", b"ephemeral-audio-bytes", "audio/m4a")},
        )
    assert tr_res.status_code == 200
    assert tr_res.json()["retained_on_server"] is False
    assert tr_res.json()["text"] == "Ephemeral voice test without server storage."
    # Nothing saved in server DB
    assert client.get("/api/v1/memories").json()["total"] == 0

    with (
        patch("app.routers.ephemeral.extract_structured_memory", return_value={"memory_units": [{"content_text": "Note"}]}),
        patch("app.routers.ephemeral.embed_text", return_value=[0.1, 0.2]),
    ):
        ex_res = client.post(
            "/api/v1/ephemeral/extract",
            json={"text": "Met Arjun in Bangalore.", "recorded_at_iso": "2026-12-14T10:00:00Z"},
        )
    assert ex_res.status_code == 200
    assert ex_res.json()["retained_on_server"] is False
    assert client.get("/api/v1/memories").json()["total"] == 0

    with patch("app.routers.ephemeral.synthesize_grounded_answer", return_value="You met Arjun in Bangalore."):
        fr_res = client.post(
            "/api/v1/ephemeral/frame",
            json={"question": "Where did I meet Arjun?", "evidence_blocks": ["Met Arjun in Bangalore."]},
        )
    assert fr_res.status_code == 200
    assert fr_res.json()["retained_on_server"] is False

    # Portable export endpoint
    client.post(
        "/api/v1/memories/text",
        json={"client_id": "exp-1", "raw_text": "Portable memory entry."},
    )
    exp_res = client.get("/api/v1/export")
    assert exp_res.status_code == 200
    bundle = exp_res.json()
    assert bundle["format_version"] == "1.0"
    assert len(bundle["sources"]) == 1


def test_hey_mimo_voice_question_endpoint(client: TestClient):
    from app.services.transcription import TranscriptionResult

    client.post(
        "/api/v1/memories/text",
        json={"client_id": "hm-1", "raw_text": "My passport is kept in the top blue drawer."},
    )
    mock_asr = TranscriptionResult(
        text="Hey Mimo, where is my passport kept?",
        segments=[],
        model_name="faster-whisper/small.en",
        duration_ms=35,
    )
    with (
        patch("app.routers.ask.transcribe_audio_file", return_value=mock_asr),
        patch("app.services.retrieval.synthesize_grounded_answer", return_value="Your passport is in the top blue drawer."),
    ):
        res = client.post(
            "/api/v1/ask/voice",
            files={"file": ("hey_mimo.m4a", b"voice-question-bytes", "audio/m4a")},
        )
    assert res.status_code == 200
    data = res.json()
    assert data["transcribed_question"] == "where is my passport kept?"
    assert data["status"] == "answered"
    assert len(data["citations"]) == 1


def test_mobile_and_gmail_auth_and_entity_avatar_update(client: TestClient):
    otp_req = client.post(
        "/api/v1/auth/request-otp",
        json={"identifier": "founder@gmail.com", "channel": "gmail"},
    )
    assert otp_req.status_code == 200
    code = otp_req.json()["dev_otp_code"]

    verify = client.post(
        "/api/v1/auth/verify",
        json={"identifier": "founder@gmail.com", "channel": "gmail", "otp": code},
    )
    assert verify.status_code == 200
    assert verify.json()["user"]["email"] == "founder@gmail.com"
    assert verify.json()["access_token"]

    with client.session_factory() as db:  # type: ignore[attr-defined]
        from app.models import Fact
        from app.services.ingestion import ensure_default_user
        ensure_default_user(db, settings.default_user_id)
        db.add(Entity(id="ent-ava", user_id=settings.default_user_id, entity_type="person", canonical_name="Arjun"))
        db.commit()

    upd = client.patch("/api/v1/entities/ent-ava", json={"avatar_url": "data:image/jpeg;base64,abc"})
    assert upd.status_code == 200
    assert upd.json()["avatar_url"] == "data:image/jpeg;base64,abc"


def test_bearer_token_entity_merge_and_mcp(client: TestClient):
    from app.deps import sign_token

    # Invalid token rejected
    bad = client.get("/api/v1/entities", headers={"Authorization": "Bearer invalid.token"})
    assert bad.status_code == 401

    token = sign_token(settings.default_user_id)
    headers = {"Authorization": f"Bearer {token}"}

    with client.session_factory() as db:  # type: ignore[attr-defined]
        from app.models import Fact, Source
        from app.services.ingestion import ensure_default_user
        ensure_default_user(db, settings.default_user_id)
        db.add(Source(id="src-merge", user_id=settings.default_user_id, client_id="c-merge", source_type="text", raw_text="Rahul K works at Microsoft", content_hash="h-merge"))
        db.add(Entity(id="ent-a", user_id=settings.default_user_id, entity_type="person", canonical_name="Rahul"))
        db.add(Entity(id="ent-b", user_id=settings.default_user_id, entity_type="person", canonical_name="Rahul K"))
        db.add(Fact(id="f-merge", user_id=settings.default_user_id, subject_entity_id="ent-b", predicate="works_at", object_value="Microsoft", source_id="src-merge"))
        db.commit()

    merged = client.post(
        "/api/v1/entities/ent-b/merge",
        json={"target_entity_id": "ent-a", "reason": "Same person"},
        headers=headers,
    )
    assert merged.status_code == 200
    assert "Rahul K" in merged.json()["aliases"]

    detail = client.get("/api/v1/entities/ent-a", headers=headers)
    assert detail.status_code == 200
    assert any(f["object_value"] == "Microsoft" for f in detail.json()["facts"])

    mcp_list = client.post("/api/v1/mcp", json={"method": "tools/list"}, headers=headers)
    assert mcp_list.status_code == 200
    tool_names = [t["name"] for t in mcp_list.json()["result"]["tools"]]
    assert "ask_memory_palace" in tool_names

    mcp_prof = client.post(
        "/api/v1/mcp",
        json={"method": "tools/call", "params": {"name": "get_person_profile", "arguments": {"name": "Rahul"}}},
        headers=headers,
    )
    assert mcp_prof.status_code == 200
    assert mcp_prof.json()["result"]["found"] is True


def test_date_queries_self_profile_routine_qa_and_fuzzy_person(client: TestClient):
    # Capture two memories on 2026-12-15 and check UTC timezone serialization
    m1 = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "day-1",
            "raw_text": "I love cheese maggie and I met Manendra at the cafe.",
            "recorded_at": "2026-12-15T10:00:00Z",
        },
    )
    assert m1.status_code == 201
    assert m1.json()["recorded_at"].endswith(("Z", "+00:00"))
    s1 = m1.json()["id"]

    m2 = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "day-2",
            "raw_text": "Remind me to submit the BHEL application by 8 pm.",
            "recorded_at": "2026-12-15T15:30:00Z",
        },
    )
    assert m2.status_code == 201
    s2 = m2.json()["id"]

    ext_1 = {
        "memory_units": [{
            "content_text": "Loves cheese maggie and met Manendra at the cafe.",
            "knowledge_domain": "self",
            "entities": [
                {"name": "Manendra", "type": "person", "is_named": True},
                {"name": "cheese maggie", "type": "food", "is_named": False},
            ],
            "facts": [
                {"subject": "SELF", "predicate": "likes", "object_value": "cheese maggie", "epistemic_status": "stated", "confidence": 0.95},
            ],
            "relationships": [
                {"from": "SELF", "to": "Manendra", "relation_type": "friend", "epistemic_status": "stated", "confidence": 0.9},
            ],
            "events": [],
            "reminders": [],
        }]
    }
    ext_2 = {
        "memory_units": [{
            "content_text": "Needs to submit BHEL application by 8 pm.",
            "knowledge_domain": "self",
            "entities": [
                {"name": "application", "type": "object", "is_named": False},
            ],
            "facts": [],
            "relationships": [],
            "events": [],
            "reminders": [{"title": "Submit BHEL application", "raw_time_phrase": "by 8 pm"}],
        }]
    }

    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", side_effect=[ext_1, ext_2]),
    ):
        client.post(f"/api/v1/memories/{s1}/extract")
        client.post(f"/api/v1/memories/{s2}/extract")

    # Intangible "application" must be reclassified to concept (never in Things You Own)
    self_prof = client.get("/api/v1/self-profile").json()
    assert not any(p["item"].lower() == "application" for p in self_prof["possessions"])

    # Only 1 reminder created (not duplicated by fallback), and repeat capture doesn't duplicate
    rems = client.get("/api/v1/reminders").json()
    assert len(rems) == 1
    assert rems[0]["title"] == "Submit BHEL application"

    captured_evidence: list[list[str]] = []

    def fake_synth(question: str, evidence: list[str]) -> str:
        captured_evidence.append(evidence)
        return _phrase_from_records(question, evidence)

    with (
        patch("app.services.retrieval.embed_text", return_value=None),
        patch("app.services.retrieval.synthesize_grounded_answer", side_effect=fake_synth),
    ):
        # 1. Explicit date query returns ALL memories from 2026-12-15
        d_res = client.post("/api/v1/ask", json={"question": "what did i do on 15 th dec 2026?"})
        assert d_res.json()["status"] == "answered"
        joined_day = "\n".join(captured_evidence[-1])
        assert "cheese maggie" in joined_day
        assert "BHEL application" in joined_day

        # 2. Follow-up "explain in detail abt the entire day" inherits 2026-12-15 from history
        f_res = client.post(
            "/api/v1/ask",
            json={
                "question": "explain in detail abt the entire day",
                "history": [{"role": "user", "text": "what did i do on 15 th dec 2026?"}],
            },
        )
        assert f_res.json()["status"] == "answered"
        joined_follow = "\n".join(captured_evidence[-1])
        assert "cheese maggie" in joined_follow
        assert "BHEL application" in joined_follow

        # 3. "tell me abt myself" returns SELF facts (cheese maggie)
        self_res = client.post("/api/v1/ask", json={"question": "tell me abt myself"})
        assert self_res.json()["status"] == "answered"
        assert "cheese maggie" in "\n".join(captured_evidence[-1])

        # 4. "i love maggi right why dint u say that" matches object_value "cheese maggie"
        maggi_res = client.post("/api/v1/ask", json={"question": "i love maggi right why dint u say that"})
        assert maggi_res.json()["status"] == "answered"
        assert "cheese maggie" in "\n".join(captured_evidence[-1])

        # 5. Fuzzy person spelling ("Manindra" -> "Manendra")
        fuzzy_res = client.post("/api/v1/ask", json={"question": "who is Manindra?"})
        assert fuzzy_res.json()["status"] == "answered"
        assert "Manendra" in "\n".join(captured_evidence[-1])

        # 5b. People count/directory query includes all known people
        cnt_res = client.post("/api/v1/ask", json={"question": "how many people do i know ?"})
        assert cnt_res.json()["status"] == "answered"
        assert "Manendra" in "\n".join(captured_evidence[-1])

    # 6. Routine questions are answered by the conversational model
    with patch(
        "app.services.retrieval.reply_conversational",
        return_value="Hello. Ask me about a memory whenever you want.",
    ):
        for routine_q in ["hi", "how r u doing today ??", "what time is it", "what is today's date", "who are you?"]:
            r = client.post("/api/v1/ask", json={"question": routine_q})
            assert r.status_code == 200
            assert r.json()["status"] == "answered"
            assert r.json()["answer"] == "Hello. Ask me about a memory whenever you want."

    # 7. Live web queries are declined by the conversational model
    with patch(
        "app.services.retrieval.reply_conversational",
        return_value="I can answer from your recorded memory. I cannot look up live weather or news from the web.",
    ):
        for web_q in ["what is today weather at gajuwaka", "todays news ??"]:
            w = client.post("/api/v1/ask", json={"question": web_q})
            assert w.status_code == 200
            assert w.json()["status"] == "not_found"
            assert "memories" in w.json()["answer"].lower()


def test_full_person_fact_and_relationship_editing(client: TestClient):
    with client.session_factory() as db:  # type: ignore[attr-defined]
        from app.models import Fact, Relationship, Source
        from app.services.ingestion import ensure_default_user
        ensure_default_user(db, settings.default_user_id)
        db.add(Source(id="src-ed", user_id=settings.default_user_id, client_id="c-ed", source_type="text", raw_text="Rohan works at Acma", content_hash="h-ed"))
        db.add(Entity(id="ent-s", user_id=settings.default_user_id, entity_type="person", canonical_name="SELF", is_self=True))
        db.add(Entity(id="ent-r", user_id=settings.default_user_id, entity_type="person", canonical_name="Rohan"))
        db.add(Fact(id="f-ed", user_id=settings.default_user_id, subject_entity_id="ent-r", predicate="wrks_at", object_value="Acma", source_id="src-ed"))
        db.add(Relationship(id="rel-ed", user_id=settings.default_user_id, from_entity_id="ent-s", to_entity_id="ent-r", relation_type="coworker", source_id="src-ed"))
        db.commit()

    # Fix spelling in both predicate label and object_value
    patched = client.patch(
        "/api/v1/facts/f-ed",
        json={"predicate": "works at", "object_value": "Acme Corp", "reason": "Spelling fix"},
    )
    assert patched.status_code == 200
    assert patched.json()["predicate"] == "works_at"
    assert patched.json()["object_value"] == "Acme Corp"

    # Delete mistaken relationship and fact
    assert client.delete("/api/v1/relationships/rel-ed").status_code == 204
    assert client.delete("/api/v1/facts/f-ed").status_code == 204
    detail = client.get("/api/v1/entities/ent-r").json()
    assert detail["facts"] == []
    assert detail["relationships"] == []


def test_gemini_provider_routing():
    from app.services import llm

    class FakeResp:
        def __init__(self, payload: dict):
            self._payload = payload
            self.status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    calls: list[tuple[str, dict]] = []

    def fake_post(url: str, **kwargs):
        calls.append((url, kwargs))
        if "generativelanguage.googleapis.com" in url:
            if kwargs.get("json", {}).get("generationConfig", {}).get("responseMimeType") == "application/json":
                return FakeResp({"candidates": [{"content": {"parts": [{"text": '{"memory_units": []}'}]}}]})
            return FakeResp({"candidates": [{"content": {"parts": [{"text": "Gemini grounded reply"}]}}]})
        return FakeResp({"message": {"content": '{"memory_units": []}'}})

    with (
        patch.object(settings, "llm_provider", "auto"),
        patch.object(settings, "gemini_api_key", "test-gem-key"),
        patch.object(settings, "gemini_model", "gemini-2.5-flash"),
        patch("app.services.llm.httpx.post", side_effect=fake_post),
    ):
        extracted = llm.extract_structured_memory("Met Hemanth", "2026-12-16T12:00:00Z")
        assert "Hemanth" in str(extracted)
        ans = llm.synthesize_grounded_answer("Who?", ["Hemanth is your friend"])
        assert ans == "Gemini grounded reply"

    assert len(calls) == 2
    assert "gemini-2.5-flash:generateContent" in calls[0][0]
    assert calls[0][1]["headers"]["x-goog-api-key"] == "test-gem-key"

    failed: list[str] = []

    def failing_post(url: str, **kwargs):
        failed.append(url)
        raise RuntimeError("gemini down")

    with (
        patch.object(settings, "gemini_api_key", "test-gem-key"),
        patch.object(settings, "gemini_model", "gemini-3.8-flash"),
        patch("app.services.llm.httpx.post", side_effect=failing_post),
    ):
        with pytest.raises(llm.LLMUnavailableError):
            llm.extract_structured_memory("Met Hemanth", "2026-12-16T12:00:00Z")
    assert failed
    assert all("generativelanguage.googleapis.com" in url for url in failed)
    assert all("11434" not in url for url in failed)


def test_edit_memory_resyncs_knowledge_graph(client: TestClient):
    m = client.post(
        "/api/v1/memories/text",
        json={"client_id": "edit-kg-1", "raw_text": "I met Manindra and bought 4 tonics."},
    )
    assert m.status_code == 201
    sid = m.json()["id"]

    ext_before = {
        "memory_units": [{
            "content_text": "Met Manindra and bought 4 tonics.",
            "knowledge_domain": "people",
            "entities": [
                {"name": "Manindra", "type": "person", "is_named": True},
                {"name": "4 tonics", "type": "object", "is_named": False},
            ],
            "facts": [
                {"subject": "SELF", "predicate": "owns", "object_value": "4 tonics", "epistemic_status": "stated", "confidence": 0.9},
            ],
            "relationships": [],
            "events": [],
            "reminders": [],
        }]
    }
    ext_after = {
        "memory_units": [{
            "content_text": "Met Manendra and bought Portronics.",
            "knowledge_domain": "people",
            "entities": [
                {"name": "Manendra", "type": "person", "is_named": True},
                {"name": "Portronics", "type": "object", "is_named": True},
            ],
            "facts": [
                {"subject": "SELF", "predicate": "owns", "object_value": "Portronics", "epistemic_status": "stated", "confidence": 0.95},
            ],
            "relationships": [],
            "events": [],
            "reminders": [],
        }]
    }

    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", side_effect=[ext_before, ext_after]),
    ):
        client.post(f"/api/v1/memories/{sid}/extract")
        # Edit memory text: FastAPI TestClient executes BackgroundTasks synchronously
        upd = client.patch(
            f"/api/v1/memories/{sid}",
            json={"raw_text": "I met Manendra and bought Portronics."},
        )
        assert upd.status_code == 200
        assert upd.json()["raw_text"] == "I met Manendra and bought Portronics."

    people = [e["canonical_name"] for e in client.get("/api/v1/entities", params={"entity_type": "person"}).json()]
    assert "Manendra" in people
    assert "Manindra" not in people

    self_prof = client.get("/api/v1/self-profile").json()
    owned = [p["item"] for p in self_prof["possessions"]]
    assert "Portronics" in owned
    assert "4 tonics" not in owned


def test_the_graph_is_the_vault_for_add_edit_and_delete(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    """A memory is filed in the one graph as it is saved, replaced, or removed."""
    monkeypatch.setattr(settings, "auto_extract", True)
    bought = {
        "memory_units": [{
            "content_text": "Bought a blue kettle.",
            "knowledge_domain": "objects",
            "entities": [],
            "facts": [
                {"subject": "SELF", "predicate": "owns", "object_value": "blue kettle", "epistemic_status": "stated", "confidence": 0.9},
            ],
            "relationships": [],
            "events": [],
            "reminders": [],
        }]
    }
    replaced = {
        "memory_units": [{
            "content_text": "Bought a red kettle.",
            "knowledge_domain": "objects",
            "entities": [],
            "facts": [
                {"subject": "SELF", "predicate": "owns", "object_value": "red kettle", "epistemic_status": "stated", "confidence": 0.9},
            ],
            "relationships": [],
            "events": [],
            "reminders": [],
        }]
    }
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", side_effect=[bought, replaced]),
    ):
        created = client.post(
            "/api/v1/memories/text",
            json={"client_id": "vault-kettle", "raw_text": "I bought a blue kettle."},
        )
        assert created.status_code == 201
        sid = created.json()["id"]
        owned = [item["item"] for item in client.get("/api/v1/self-profile").json()["possessions"]]
        assert "blue kettle" in owned

        updated = client.patch(f"/api/v1/memories/{sid}", json={"raw_text": "I bought a red kettle."})
        assert updated.status_code == 200

    owned = [item["item"] for item in client.get("/api/v1/self-profile").json()["possessions"]]
    assert "red kettle" in owned
    assert "blue kettle" not in owned

    removed = client.delete(f"/api/v1/memories/{sid}")
    assert removed.status_code == 204
    owned = [item["item"] for item in client.get("/api/v1/self-profile").json()["possessions"]]
    assert "red kettle" not in owned
    assert "blue kettle" not in owned

    asked = client.post("/api/v1/ask", json={"question": "what do I own"})
    assert asked.status_code == 200
    assert "kettle" not in asked.json()["answer"].lower()

    from app.services.retrieval import _vault_blocks

    mixed = [
        "[abc] Fact: You owns = red kettle",
        "[abc] Memory: I bought a blue kettle.",
    ]
    kept = _vault_blocks(mixed, ["kettle"])
    assert kept == ["[abc] Fact: You owns = red kettle"]
    assert _vault_blocks(["[abc] Memory: I bought a blue kettle."], ["kettle"]) == [
        "[abc] Memory: I bought a blue kettle."
    ]


def test_how_many_movies_counts_a_film_as_well_as_a_movie(client: TestClient):
    """Saving a film files it as a movie. The count reads those graph nodes."""
    client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "movie-jack",
            "raw_text": "And I'm also watching, maybe re-watching a movie called Jack Reacher.",
            "recorded_at": "2026-12-16T18:53:52Z",
        },
    )
    client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "movie-chor",
            "raw_text": (
                "I am right now watching a two-part film which is called as Chor Nikkal Ke Baga "
                "on Netflix which is starring Vicky Kaushal's brother and Yami Gautram Dal."
            ),
            "recorded_at": "2026-12-17T08:35:33Z",
        },
    )
    titles = sorted(
        row["canonical_name"]
        for row in client.get("/api/v1/entities", params={"entity_type": "movie"}).json()
    )
    assert titles == ["Chor Nikkal Ke Baga", "Jack Reacher"]

    seen: list[list[str]] = []

    def fake_phrase(question: str, evidence_blocks: list[str], **_kwargs: object) -> str:
        seen.append(evidence_blocks)
        if "starring" in question.lower():
            text = "\n".join(evidence_blocks)
            memory = text.split("Question:", 1)[-1]
            assert "Yami Gautram Dal" in memory
            assert "Jack Reacher" not in memory
            assert "recorded" in memory
            assert "no photo" in memory
            assert "Chat:" in text
            return "Yes. Chor Nikkal Ke Baga stars Yami Gautram Dal, recorded with that note."
        text = "\n".join(evidence_blocks)
        assert "Jack Reacher" in text
        assert "Chor Nikkal Ke Baga" in text
        assert "recorded" in text
        assert "no photo" in text
        return "You watched 2 movies: Jack Reacher and Chor Nikkal Ke Baga."

    with patch("app.services.retrieval.synthesize_grounded_answer", side_effect=fake_phrase):
        asked = client.post("/api/v1/ask", json={"question": "How many movies did I watch?"})
        assert asked.status_code == 200
        assert asked.json()["answer"] == "You watched 2 movies: Jack Reacher and Chor Nikkal Ke Baga."
        assert len(asked.json()["citations"]) == 2

        cast = client.post(
            "/api/v1/ask",
            json={
                "question": "have i watched movie starring yami gowtham if yes, which time did i watch it?",
                "history": [
                    {"role": "user", "text": "How many movies did I watch?"},
                    {"role": "mimo", "text": "You watched 2 movies: Jack Reacher and Chor Nikkal Ke Baga."},
                ],
            },
        ).json()
        assert "Yami Gautram Dal" in cast["answer"]
        assert "Chor Nikkal Ke Baga" in cast["answer"]
        assert len(cast["citations"]) == 1

    with patch(
        "app.services.retrieval.synthesize_grounded_answer",
        return_value="I couldn't find a record of that in your memories.",
    ):
        fallback = client.post("/api/v1/ask", json={"question": "How many movies did I watch?"}).json()
        assert fallback["status"] == "not_found"
        assert "Jack Reacher" not in fallback["answer"]

    with patch("app.services.retrieval.synthesize_grounded_answer", side_effect=_phrase_from_records):
        who = client.post("/api/v1/ask", json={"question": "who is jack?"}).json()
    assert "Jack Reacher" in who["answer"]
    assert "show" not in who["answer"].lower()

    with patch(
        "app.services.retrieval.synthesize_grounded_answer",
        side_effect=_phrase_from_records,
    ):
        starred = client.post(
            "/api/v1/ask",
            json={"question": "who starred in chor nikkal ke baga movie?"},
        ).json()
    assert "Yami Gautram Dal" in starred["answer"]
    assert "Vicky Kaushal's brother" in starred["answer"]
    assert "no movie recorded" not in starred["answer"].lower()


def test_extraction_copy_fixes_ordinary_spelling_and_keeps_names():
    from app.services.note_tidy import tidy_for_extraction

    tidied = tidy_for_extraction(
        "I recieve a note. Kasak Gohil is in Sulur. We went to the dock for a rabbi's booster.",
        ["Kasak Gohil", "Sulur"],
    )
    assert "receive" in tidied
    assert "Kasak Gohil" in tidied
    assert "Sulur" in tidied
    assert "dock" in tidied
    assert "rabbi's" in tidied
    assert tidy_for_extraction("She's five feet six inches.") == "She's five feet six inches."


def test_a_cleaned_note_is_saved_and_then_extracted(client: TestClient):
    created = client.post(
        "/api/v1/memories/text",
        json={"client_id": "tidy-save", "raw_text": "I recieve a gift from Kasak."},
    ).json()
    with patch("app.services.extraction.extract_structured_memory", return_value={"memory_units": []}):
        assert client.post(f"/api/v1/memories/{created['id']}/extract").status_code == 200
    saved = client.get(f"/api/v1/memories/{created['id']}").json()
    assert saved["raw_text"] == "I recieve a gift from Kasak."
    assert saved["original_text"] == "I recieve a gift from Kasak."


def test_called_as_does_not_invent_a_nickname(client: TestClient):
    from app.services.learning import parse_statements

    assert parse_statements("I'm building an app which is called as MIMO.") == []


def test_a_named_girlfriend_is_a_link_and_a_wish_is_not(client: TestClient):
    client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "wish-girlfriend",
            "raw_text": "Maybe one day I'll sing a song for my girlfriend.",
        },
    )
    seen_missing: list[str] = []

    def phrase_missing(question: str, evidence_blocks: list[str], **_kwargs: object) -> str:
        seen_missing.append("\n".join(evidence_blocks))
        return "I couldn't find a record of that in your memories."

    with patch("app.services.retrieval.synthesize_grounded_answer", side_effect=phrase_missing):
        missing = client.post("/api/v1/ask", json={"question": "who is my girlfriend"}).json()
    assert missing["status"] == "not_found"
    assert "Kasak" not in missing["answer"]

    client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "kasak-note",
            "raw_text": (
                "I miss college. I miss fourth year. I miss my girlfriend, Kasak Gohil. "
                "She's beautiful. She's five feet six inches. She's picky. She's talkative. "
                "But she's always happy and disciplined. I like how she used to smell. I love her. I miss her."
            ),
        },
    )

    def phrase_girlfriend(question: str, evidence_blocks: list[str], **_kwargs: object) -> str:
        text = "\n".join(evidence_blocks)
        assert "Kasak Gohil" in text
        assert "girlfriend" in text.lower()
        if "right" in question.lower():
            return "Yes. Kasak Gohil is your girlfriend."
        return "Kasak Gohil is your girlfriend."

    with patch("app.services.retrieval.synthesize_grounded_answer", side_effect=phrase_girlfriend):
        who = client.post("/api/v1/ask", json={"question": "who is my girlfriend"}).json()
        confirm = client.post(
            "/api/v1/ask",
            json={"question": "but kasak gohil is my girlfriend right?"},
        ).json()
        slipped = client.post("/api/v1/ask", json={"question": "who is m ygirlfriend?"}).json()
    assert who["answer"] == "Kasak Gohil is your girlfriend."
    assert "Kasak Gohil" in confirm["answer"]
    assert "girlfriend" in confirm["answer"].lower()
    assert confirm["answer"].lower().startswith("yes")
    assert slipped["answer"] == "Kasak Gohil is your girlfriend."
    assert "Hemanth" not in slipped["answer"]
    assert "Delhi" not in slipped["answer"]

    history = [
        {"role": "user", "text": "who is my girlfriend?"},
        {"role": "mimo", "text": "Kasak Gohil is your girlfriend."},
    ]
    seen: list[str] = []

    def fake_phrase(question: str, evidence_blocks: list[str], **_kwargs: object) -> str:
        text = "\n".join(evidence_blocks)
        seen.append(text)
        assert "cheese" not in text.lower()
        assert "I miss college" not in text
        assert "beautiful" in text
        return "Kasak Gohil is beautiful, picky, and five feet six inches."

    with patch("app.services.retrieval.synthesize_grounded_answer", side_effect=fake_phrase):
        like = client.post("/api/v1/ask", json={"question": "how is she like ?", "history": history}).json()
        about = client.post("/api/v1/ask", json={"question": "tell me about her?", "history": history}).json()
    for reply in (like, about):
        assert reply["answer"] == "Kasak Gohil is beautiful, picky, and five feet six inches."
        assert "I miss college" not in reply["answer"]


def test_naming_generic_person_merges_and_demotes_indirect_person(client: TestClient):
    m1 = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "m-uncle-1",
            "raw_text": "Met a random uncle whose son is studying at Scaler school.",
            "recorded_at": "2026-12-16T11:35:00Z",
        },
    ).json()["id"]
    m2 = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "m-uncle-2",
            "raw_text": "That uncle's name is Apparao and his son's name is Rohit.",
            "recorded_at": "2026-12-16T11:41:00Z",
        },
    ).json()["id"]

    ext1 = {
        "memory_units": [{
            "content_text": "Met a random uncle whose son is studying at Scaler school.",
            "knowledge_domain": "people",
            "entities": [
                {"name": "uncle", "type": "person", "is_named": False},
                {"name": "Scaler school", "type": "organization", "is_named": True},
            ],
            "facts": [
                {"subject": "uncle", "predicate": "hometown", "object_value": "Vizag", "epistemic_status": "stated", "confidence": 0.9},
                {"subject": "uncle", "predicate": "son_education_cost", "object_value": "around 8 lakhs", "epistemic_status": "stated", "confidence": 0.9},
            ],
            "relationships": [],
            "events": [],
            "reminders": [],
        }]
    }
    ext2 = {
        "memory_units": [{
            "content_text": "That uncle's name is Apparao and his son's name is Rohit.",
            "knowledge_domain": "people",
            "entities": [
                {"name": "Apparao", "type": "person", "is_named": True, "personally_known": True, "replaces_or_names": "uncle"},
                {"name": "Rohit", "type": "person", "is_named": True},
            ],
            "facts": [
                {"subject": "Apparao", "predicate": "has_son", "object_value": "Rohit", "object_entity": "Rohit", "epistemic_status": "stated", "confidence": 0.95},
            ],
            "relationships": [
                {"from": "Apparao", "to": "Rohit", "relation_type": "father", "epistemic_status": "stated", "confidence": 0.95},
            ],
            "events": [],
            "reminders": [],
        }]
    }

    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", side_effect=[ext1, ext2]),
    ):
        assert client.post(f"/api/v1/memories/{m1}/extract").status_code == 200
        assert client.post(f"/api/v1/memories/{m2}/extract").status_code == 200

    people = [e["canonical_name"] for e in client.get("/api/v1/entities", params={"entity_type": "person"}).json()]
    assert "Apparao" in people
    assert "Rohit" not in people
    assert "uncle" not in people

    apparao_ent = next(e for e in client.get("/api/v1/entities", params={"entity_type": "person"}).json() if e["canonical_name"] == "Apparao")
    detail = client.get(f"/api/v1/entities/{apparao_ent['id']}").json()
    fact_vals = {(f["predicate"], f["object_value"]) for f in detail["facts"]}
    assert ("hometown", "Vizag") not in fact_vals
    assert ("has_son", "Rohit") in fact_vals
    assert ("son_education_cost", "around 8 lakhs") not in fact_vals

    # Multi-turn pronoun follow-up: Mimo mentioned Apparao, user asks "okay what does he do?"
    captured: dict[str, object] = {}

    def fake_synth(q, blocks, history=None):
        captured["question"] = q
        captured["blocks"] = blocks
        captured["history"] = history
        return "Apparao has a son named Rohit."

    with (
        patch("app.services.retrieval.embed_text", return_value=None),
        patch("app.services.retrieval.synthesize_grounded_answer", side_effect=fake_synth),
    ):
        ask_res = client.post(
            "/api/v1/ask",
            json={
                "question": "okay what does he do?",
                "history": [
                    {"role": "mimo", "text": "Apparao, who advised you on your career."},
                ],
            },
        )
        assert ask_res.status_code == 200
        data = ask_res.json()
        assert data["status"] == "answered"
        assert "Apparao" in data["answer"]
        assert captured.get("history") == [{"role": "mimo", "text": "Apparao, who advised you on your career."}]
        assert any("Apparao" in b for b in captured["blocks"])

    # Deleting m2 ("That uncle's name is Apparao...") reverts Apparao out of People
    del_res = client.delete(f"/api/v1/memories/{m2}")
    assert del_res.status_code == 204
    people_after = [e["canonical_name"] for e in client.get("/api/v1/entities", params={"entity_type": "person"}).json()]
    assert "Apparao" not in people_after


def test_weekly_deep_cleanup_dedupes_and_connects_units(client: TestClient):
    from datetime import datetime, timedelta, timezone
    from app.services.consolidation import should_run_weekly_cleanup

    s1 = client.post(
        "/api/v1/memories/text",
        json={"client_id": "dc-1", "raw_text": "Met Jatin at the airbase.", "recorded_at": "2026-12-01T10:00:00Z"},
    ).json()["id"]
    s2 = client.post(
        "/api/v1/memories/text",
        json={"client_id": "dc-2", "raw_text": "Jatin is a flying officer.", "recorded_at": "2026-12-05T10:00:00Z"},
    ).json()["id"]

    ext1 = {
        "memory_units": [{
            "content_text": "Met Jatin at the airbase.",
            "knowledge_domain": "people",
            "entities": [{"name": "Jatin", "type": "person", "is_named": True}],
            "facts": [{"subject": "Jatin", "predicate": "has_trait", "object_value": "good", "epistemic_status": "stated", "confidence": 0.9}],
            "relationships": [],
            "events": [],
            "reminders": [],
        }]
    }
    ext2 = {
        "memory_units": [{
            "content_text": "Jatin is a flying officer.",
            "knowledge_domain": "people",
            "entities": [{"name": "Jatin", "type": "person", "is_named": True}],
            "facts": [{"subject": "Jatin", "predicate": "occupation", "object_value": "flying officer", "epistemic_status": "stated", "confidence": 0.95}],
            "relationships": [],
            "events": [],
            "reminders": [],
        }]
    }

    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", side_effect=[ext1, ext2]),
    ):
        assert client.post(f"/api/v1/memories/{s1}/extract").status_code == 200
        assert client.post(f"/api/v1/memories/{s2}/extract").status_code == 200

    res = client.post("/api/v1/deep-cleanup")
    assert res.status_code == 200
    stats = res.json()
    assert "deduped_facts" in stats
    assert "connected_units" in stats
    assert "interpretations_updated" in stats

    # Nightly sleep-time cadence check: should not run again immediately, should run after 24 hours
    assert should_run_weekly_cleanup(settings.default_user_id) is False
    assert should_run_weekly_cleanup(
        settings.default_user_id, now_utc=datetime.now(timezone.utc) + timedelta(hours=25)
    ) is True


def test_my_family_query_retrieves_family_relationships(client: TestClient):
    s1 = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "fam-1",
            "raw_text": "My grandma Sanyasamma is staying at home.",
            "recorded_at": "2026-12-16T12:20:00Z",
        },
    ).json()["id"]

    ext = {
        "memory_units": [{
            "content_text": "Grandma Sanyasamma is staying at home.",
            "knowledge_domain": "people",
            "entities": [{"name": "Sanyasamma", "type": "person", "is_named": True}],
            "facts": [],
            "relationships": [
                {"from": "SELF", "to": "Sanyasamma", "relation_type": "family", "epistemic_status": "stated", "confidence": 0.95},
            ],
            "events": [],
            "reminders": [],
        }]
    }

    captured: dict[str, object] = {}

    def fake_synth(q, blocks):
        captured["blocks"] = blocks
        return "Your grandma Sanyasamma is part of your family."

    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", return_value=ext),
        patch("app.services.retrieval.embed_text", return_value=None),
        patch("app.services.retrieval.synthesize_grounded_answer", side_effect=fake_synth),
    ):
        assert client.post(f"/api/v1/memories/{s1}/extract").status_code == 200
        ask_res = client.post("/api/v1/ask", json={"question": "my family"})
        assert ask_res.status_code == 200
        data = ask_res.json()
        assert data["status"] == "answered"
        assert "Sanyasamma" in data["answer"]
        assert "family" in data["answer"].lower() or "grandmother" in data["answer"].lower()


def test_ask_note_and_remind_automatically_capture(client: TestClient):
    ext_note = {
        "memory_units": [{
            "content_text": "Rahul likes espresso.",
            "knowledge_domain": "people",
            "entities": [{"name": "Rahul", "type": "person", "is_named": True}],
            "facts": [{"subject": "Rahul", "predicate": "likes", "object_value": "espresso", "epistemic_status": "stated", "confidence": 0.9}],
            "relationships": [],
            "events": [],
            "reminders": [],
        }]
    }
    ext_rem = {
        "memory_units": [{
            "content_text": "Call Jatin at 6 pm.",
            "knowledge_domain": "self",
            "entities": [],
            "facts": [],
            "relationships": [],
            "events": [],
            "reminders": [{"title": "Call Jatin at 6 pm", "raw_time_phrase": "6 pm", "due_at_iso": None}],
        }]
    }

    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", side_effect=[ext_note, ext_rem]),
    ):
        r1 = client.post("/api/v1/ask", json={"question": "note this: Rahul likes espresso"})
        assert r1.status_code == 200
        assert "noted" in r1.json()["answer"].lower()

        r2 = client.post("/api/v1/ask", json={"question": "remind me to call Jatin at 6 pm"})
        assert r2.status_code == 200
        assert "reminder" in r2.json()["answer"].lower()

    mems = client.get("/api/v1/memories").json()
    assert mems["total"] == 2
    reminders = client.get("/api/v1/reminders").json()
    assert any("call jatin" in r["title"].lower() for r in reminders)

    # Standalone "note that" captures the prior user statement with pronoun subject hint
    ext_naive = {
        "memory_units": [{
            "content_text": "Sanyasamma is naive.",
            "knowledge_domain": "people",
            "entities": [{"name": "Sanyasamma", "type": "person", "is_named": True}],
            "facts": [{"subject": "Sanyasamma", "predicate": "personality_trait", "object_value": "naive", "epistemic_status": "stated", "confidence": 0.9}],
            "relationships": [],
            "events": [],
            "reminders": [],
        }]
    }
    captured_texts: list[str] = []

    def fake_ext(text, recorded_at, recent_context=None):
        captured_texts.append(text)
        return ext_naive

    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", side_effect=fake_ext),
    ):
        r3 = client.post(
            "/api/v1/ask",
            json={
                "question": "note that",
                "history": [
                    {"role": "mimo", "text": "Yes, your grandma Sanyasamma is short."},
                    {"role": "user", "text": "she is naive"},
                    {"role": "mimo", "text": "I couldn't find a record of your grandma being naive."},
                ],
            },
        )
        assert r3.status_code == 200
        assert "noted" in r3.json()["answer"].lower()
        assert captured_texts == ["Sanyasamma: she is naive"]


def test_rename_person_updates_reminders_sources_and_facts(client: TestClient):
    s1 = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "ren-1",
            "raw_text": "Remind me to call Manindra tomorrow.",
            "recorded_at": "2026-12-16T12:00:00Z",
        },
    ).json()["id"]

    ext = {
        "memory_units": [{
            "content_text": "Remind me to call Manindra tomorrow.",
            "knowledge_domain": "people",
            "entities": [{"name": "Manindra", "type": "person", "is_named": True}],
            "facts": [{"subject": "SELF", "predicate": "plans_to_call", "object_value": "Manindra", "object_entity": "Manindra", "epistemic_status": "stated", "confidence": 0.95}],
            "relationships": [],
            "events": [{"title": "Call Manindra", "event_type": "intention", "status": "planned"}],
            "reminders": [{"title": "Call Manindra tomorrow", "raw_time_phrase": "tomorrow", "due_at_iso": None}],
        }]
    }

    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", return_value=ext),
    ):
        assert client.post(f"/api/v1/memories/{s1}/extract").status_code == 200

    manindra = next(e for e in client.get("/api/v1/entities", params={"entity_type": "person"}).json() if e["canonical_name"] == "Manindra")
    upd = client.patch(f"/api/v1/entities/{manindra['id']}", json={"canonical_name": "Manendra"})
    assert upd.status_code == 200
    assert upd.json()["canonical_name"] == "Manendra"

    rems = client.get("/api/v1/reminders").json()
    assert any("Manendra" in r["title"] for r in rems)
    assert all("Manindra" not in r["title"] for r in rems)

    mem = client.get(f"/api/v1/memories/{s1}").json()
    assert mem["raw_text"] == "Remind me to call Manindra tomorrow."
    assert "Manindra" in (upd.json().get("aliases") or [])

    people = client.get("/api/v1/entities", params={"include_self": True}).json()
    you = next(person for person in people if person["is_self"])
    your_detail = client.get(f"/api/v1/entities/{you['id']}").json()
    assert any("Manendra" in fact["object_value"] for fact in your_detail["facts"])
    person_page = client.get(f"/api/v1/entities/{manindra['id']}").json()
    assert all(fact["subject_entity_id"] == manindra["id"] for fact in person_page["facts"])


def test_bitemporal_relationship_evolution_supersedes_lower_tier(client: TestClient):
    s1 = client.post(
        "/api/v1/memories/text",
        json={"client_id": "rel-1", "raw_text": "Vikram is an acquaintance.", "recorded_at": "2026-01-10T10:00:00Z"},
    ).json()["id"]
    s2 = client.post(
        "/api/v1/memories/text",
        json={"client_id": "rel-2", "raw_text": "Vikram is now my best friend.", "recorded_at": "2026-06-10T10:00:00Z"},
    ).json()["id"]

    ext1 = {
        "memory_units": [{
            "content_text": "Met Vikram today.",
            "knowledge_domain": "people",
            "entities": [{"name": "Vikram", "type": "person", "is_named": True}],
            "facts": [],
            "relationships": [{"from": "SELF", "to": "Vikram", "relation_type": "acquaintance", "epistemic_status": "stated", "confidence": 0.9}],
            "events": [],
            "reminders": [],
        }]
    }
    ext2 = {
        "memory_units": [{
            "content_text": "Vikram is now my best friend.",
            "knowledge_domain": "people",
            "entities": [{"name": "Vikram", "type": "person", "is_named": True}],
            "facts": [],
            "relationships": [{"from": "SELF", "to": "Vikram", "relation_type": "best_friend", "epistemic_status": "stated", "confidence": 0.95}],
            "events": [],
            "reminders": [],
        }]
    }

    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", side_effect=[ext1, ext2]),
    ):
        assert client.post(f"/api/v1/memories/{s1}/extract").status_code == 200
        assert client.post(f"/api/v1/memories/{s2}/extract").status_code == 200

    vikram = next(e for e in client.get("/api/v1/entities", params={"entity_type": "person"}).json() if e["canonical_name"] == "Vikram")
    detail = client.get(f"/api/v1/entities/{vikram['id']}").json()
    active_rel_types = [r["relation_type"] for r in detail["relationships"]]
    assert active_rel_types == ["best_friend"]


def test_relative_reminder_due_at_and_semantic_fact_fusion(client: TestClient):
    s1 = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "rem-rel-1",
            "raw_text": "Remind me to submit assignment by tomorrow 6 pm. Mani owns a tiffin shop and runs a breakfast stall.",
            "recorded_at": "2026-12-16T10:00:00Z",
        },
    ).json()["id"]

    ext = {
        "memory_units": [{
            "content_text": "Submit assignment by tomorrow 6 pm; Mani owns a tiffin shop.",
            "knowledge_domain": "people",
            "entities": [{"name": "Mani", "type": "person", "is_named": True}],
            "facts": [
                {"subject": "Mani", "predicate": "owns", "object_value": "a tiffin shop", "epistemic_status": "stated", "confidence": 0.9},
                {"subject": "Mani", "predicate": "business", "object_value": "runs a breakfast stall", "epistemic_status": "stated", "confidence": 0.8},
            ],
            "relationships": [],
            "events": [],
            "reminders": [{"title": "Submit assignment", "raw_time_phrase": "by tomorrow 6 pm", "due_at_iso": None}],
        }]
    }

    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", return_value=ext),
    ):
        assert client.post(f"/api/v1/memories/{s1}/extract").status_code == 200

    rems = client.get("/api/v1/reminders").json()
    assert len(rems) == 1
    assert rems[0]["due_at"] is not None
    assert rems[0]["due_at"].startswith("2026-12-17T18:00:00")

    # Semantic fact fusion via embedding cosine similarity >= 0.86
    with patch("app.services.llm.embed_text", return_value=[1.0, 0.0]):
        res = client.post("/api/v1/deep-cleanup")
        assert res.status_code == 200
        assert res.json()["deduped_facts"] >= 1


def test_year_corridor_finds_a_memory_that_never_names_the_year(client: TestClient):
    """A year walk is keyed by when life happened, not by the year appearing in the note."""
    client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "rain-2014",
            "raw_text": "Stood in the rain after class.",
            "recorded_at": "2014-06-02T08:00:00Z",
        },
    )
    captured: dict[str, list[str]] = {}

    def fake_synth(question: str, evidence: list[str], history=None) -> str:
        captured["blocks"] = evidence
        return "You stood in the rain after class."

    with (
        patch("app.services.retrieval.embed_text", return_value=None),
        patch("app.services.retrieval.synthesize_grounded_answer", side_effect=fake_synth),
    ):
        res = client.post("/api/v1/ask", json={"question": "what happened in 2014?"})

    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "answered"
    assert any("Stood in the rain after class." in block for block in captured["blocks"])
    assert any(step["wing"] == "time" and step["label"] == "2014" for step in body["palace_route"])


def test_last_year_uses_a_later_note_that_names_it(client: TestClient):
    """A note that says 'last year' is evidence about the year before it was written."""
    from datetime import datetime, timezone

    recorded_year = datetime.now(timezone.utc).year
    client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "guitar-later",
            "raw_text": "I want to learn guitar. Last year a friend gifted me a guitar.",
            "recorded_at": f"{recorded_year}-12-16T18:00:00Z",
        },
    )
    captured: dict[str, list[str]] = {}

    def fake_synth(question: str, evidence: list[str], history=None) -> str:
        captured["blocks"] = evidence
        return "A friend gifted you a guitar last year. You did not name the friend."

    with (
        patch("app.services.retrieval.embed_text", return_value=None),
        patch("app.services.retrieval.synthesize_grounded_answer", side_effect=fake_synth),
    ):
        res = client.post("/api/v1/ask", json={"question": "what happened last year?"})

    assert res.status_code == 200
    assert res.json()["status"] == "answered"
    assert any("gifted me a guitar" in block for block in captured["blocks"])
    assert "I want to learn guitar" not in "\n".join(captured["blocks"])


def test_unknown_person_is_not_filled_in_from_other_people(client: TestClient):
    client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "jathin-only",
            "raw_text": "My best friend is Jathin.",
            "recorded_at": "2026-12-15T10:00:00Z",
        },
    )
    res = client.post("/api/v1/ask", json={"question": "Who is Priya?"})
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "not_found"
    assert "Jathin" not in body["answer"]
    assert "Priya" not in body["answer"] or "couldn't find" in body["answer"].lower()


def test_grounding_lock_rejects_a_year_the_record_does_not_contain(client: TestClient):
    client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "bike-2015",
            "raw_text": "Learned to ride a bicycle.",
            "recorded_at": "2015-04-01T10:00:00Z",
        },
    )
    with (
        patch("app.services.retrieval.embed_text", return_value=None),
        patch(
            "app.services.retrieval.synthesize_grounded_answer",
            return_value="You met Priya in 1999 and learned to fly.",
        ),
    ):
        res = client.post("/api/v1/ask", json={"question": "what happened in 2015?"})

    answer = res.json()["answer"]
    assert "1999" not in answer
    assert "Priya" not in answer
    assert "HALLUCINATED" not in answer
    assert res.json()["status"] == "not_found"


def test_ungrounded_fact_is_not_written_into_the_graph(client: TestClient):
    """A model claim that the source never said must not become a fact."""
    source_id = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "coffee-only",
            "raw_text": "I had coffee with Rahul.",
            "recorded_at": "2026-08-01T10:00:00Z",
        },
    ).json()["id"]
    ext = {
        "memory_units": [{
            "content_text": "I had coffee with Rahul.",
            "knowledge_domain": "people",
            "entities": [{"name": "Rahul", "type": "person", "is_named": True}],
            "facts": [
                {"subject": "Rahul", "predicate": "works_at", "object_value": "quantum laboratory", "epistemic_status": "stated", "confidence": 0.9},
                {"subject": "SELF", "predicate": "had", "object_value": "coffee", "epistemic_status": "stated", "confidence": 0.9},
            ],
            "relationships": [
                {"from": "SELF", "to": "Priya", "relation_type": "friend", "epistemic_status": "stated", "confidence": 0.9},
            ],
            "events": [],
            "reminders": [],
        }]
    }
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", return_value=ext),
    ):
        assert client.post(f"/api/v1/memories/{source_id}/extract").status_code == 200

    people = client.get("/api/v1/entities", params={"entity_type": "person"}).json()
    assert all(person["canonical_name"] != "Priya" for person in people)
    rahul = next(person for person in people if person["canonical_name"] == "Rahul")
    detail = client.get(f"/api/v1/entities/{rahul['id']}").json()
    assert all("quantum" not in fact["object_value"].lower() for fact in detail["facts"])
    self_people = client.get("/api/v1/entities", params={"include_self": True}).json()
    self_ent = next(person for person in self_people if person["is_self"])
    self_detail = client.get(f"/api/v1/entities/{self_ent['id']}").json()
    assert any(fact["object_value"].lower() == "coffee" for fact in self_detail["facts"])


def test_a_new_like_does_not_erase_the_earlier_ones(client: TestClient):
    first = client.post(
        "/api/v1/memories/text",
        json={"client_id": "like-1", "raw_text": "I like cheese maggi.", "recorded_at": "2026-12-01T10:00:00Z"},
    ).json()["id"]
    second = client.post(
        "/api/v1/memories/text",
        json={"client_id": "like-2", "raw_text": "I want to start learning guitar.", "recorded_at": "2026-12-02T10:00:00Z"},
    ).json()["id"]
    ext_1 = {
        "memory_units": [{
            "content_text": "I like cheese maggi.",
            "knowledge_domain": "self",
            "entities": [],
            "facts": [{"subject": "SELF", "predicate": "likes", "object_value": "cheese maggi", "epistemic_status": "stated", "confidence": 0.95}],
            "relationships": [],
            "events": [],
            "reminders": [],
        }]
    }
    ext_2 = {
        "memory_units": [{
            "content_text": "I want to start learning guitar.",
            "knowledge_domain": "self",
            "entities": [],
            "facts": [{"subject": "SELF", "predicate": "likes", "object_value": "learning guitar", "epistemic_status": "stated", "confidence": 0.95}],
            "relationships": [],
            "events": [],
            "reminders": [],
        }]
    }
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", side_effect=[ext_1, ext_2]),
    ):
        assert client.post(f"/api/v1/memories/{first}/extract").status_code == 200
        assert client.post(f"/api/v1/memories/{second}/extract").status_code == 200

    likes = client.get("/api/v1/self-profile").json()["likes"]
    assert "cheese maggi" in likes
    assert "learning guitar" in likes


def test_grandmother_is_yours_and_not_a_fact_about_her(client: TestClient):
    source_id = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "grandma-direction",
            "raw_text": "My grandma is staying at our home. Her name is Sanyasamma. She is short.",
            "recorded_at": "2026-12-16T18:00:00Z",
        },
    ).json()["id"]
    ext = {
        "memory_units": [{
            "content_text": "Grandma Sanyasamma is short and staying at our home.",
            "knowledge_domain": "people",
            "entities": [{"name": "Sanyasamma", "type": "person", "is_named": True}],
            "facts": [
                {"subject": "Sanyasamma", "predicate": "physical_attribute", "object_value": "short", "epistemic_status": "stated", "confidence": 0.95},
                {"subject": "SELF", "predicate": "has_grandmother", "object_value": "Sanyasamma", "epistemic_status": "stated", "confidence": 0.95},
            ],
            "relationships": [
                {"from": "SELF", "to": "Sanyasamma", "relation_type": "grandmother", "epistemic_status": "stated", "confidence": 0.95},
            ],
            "events": [],
            "reminders": [],
        }]
    }
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", return_value=ext),
    ):
        assert client.post(f"/api/v1/memories/{source_id}/extract").status_code == 200

    people = client.get("/api/v1/entities", params={"entity_type": "person"}).json()
    grandma = next(person for person in people if person["canonical_name"] == "Sanyasamma")
    detail = client.get(f"/api/v1/entities/{grandma['id']}").json()
    assert any(fact["predicate"] == "physical_attribute" for fact in detail["facts"])
    assert all(fact["predicate"] != "has_grandmother" for fact in detail["facts"])
    assert any(rel["relation_type"] in {"grandmother", "grandma"} for rel in detail["relationships"])

    profile = client.get("/api/v1/self-profile").json()
    assert {"role": "Grandmother", "name": "Sanyasamma"} in profile["family"]


def test_tricky_questions_stay_with_the_person_who_was_named(client: TestClient):
    jagadesh = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "jagadesh-convocation",
            "raw_text": (
                "Jagadesh hasn't called me for days. He had a hairline fracture of the left leg. "
                "He couldn't come to the convocation on 8th December 2026."
            ),
            "recorded_at": "2026-12-16T12:00:00Z",
        },
    ).json()["id"]
    jathin = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "jathin-birthday",
            "raw_text": "Jathin is my best friend. He dated an air hostess. They had a breakup. His birthday is on April 13th.",
            "recorded_at": "2026-12-15T12:00:00Z",
        },
    ).json()["id"]
    phone = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "nokia-phone",
            "raw_text": "I have Apple earphones and a Nokia 106 4G keypad mobile.",
            "recorded_at": "2026-12-16T13:00:00Z",
        },
    ).json()["id"]
    client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "guitar-cost",
            "raw_text": "Last year my friend gifted me a guitar which costed him around 10,000 rupees. I'm very much interested.",
            "recorded_at": "2026-12-16T14:00:00Z",
        },
    )

    extracts = [
        {
            "memory_units": [{
                "content_text": "Jagadesh missed the convocation.",
                "knowledge_domain": "people",
                "entities": [{"name": "Jagadesh", "type": "person", "is_named": True}],
                "facts": [
                    {"subject": "Jagadesh", "predicate": "missed_event", "object_value": "the convocation on 8th December 2026", "epistemic_status": "stated", "confidence": 0.95},
                    {"subject": "Jagadesh", "predicate": "has_condition", "object_value": "hairline fracture of the left leg", "epistemic_status": "stated", "confidence": 0.95},
                ],
                "relationships": [],
                "events": [],
                "reminders": [],
            }]
        },
        {
            "memory_units": [{
                "content_text": "Jathin is a best friend who dated an air hostess.",
                "knowledge_domain": "people",
                "entities": [{"name": "Jathin", "type": "person", "is_named": True}],
                "facts": [
                    {"subject": "Jathin", "predicate": "birthday", "object_value": "April 13th", "epistemic_status": "stated", "confidence": 0.95},
                    {"subject": "Jathin", "predicate": "relationship_note", "object_value": "Dated an air hostess. They had a breakup.", "epistemic_status": "stated", "confidence": 0.95},
                ],
                "relationships": [
                    {"from": "SELF", "to": "Jathin", "relation_type": "best_friend", "epistemic_status": "stated", "confidence": 0.95},
                ],
                "events": [],
                "reminders": [],
            }]
        },
        {
            "memory_units": [{
                "content_text": "Owns earphones and a Nokia mobile.",
                "knowledge_domain": "self",
                "entities": [],
                "facts": [
                    {"subject": "SELF", "predicate": "owns", "object_value": "Apple earphones", "epistemic_status": "stated", "confidence": 0.95},
                    {"subject": "SELF", "predicate": "owns", "object_value": "Nokia 106 4G keypad mobile", "epistemic_status": "stated", "confidence": 0.95},
                ],
                "relationships": [],
                "events": [],
                "reminders": [],
            }]
        },
    ]
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", side_effect=extracts),
    ):
        assert client.post(f"/api/v1/memories/{jagadesh}/extract").status_code == 200
        assert client.post(f"/api/v1/memories/{jathin}/extract").status_code == 200
        assert client.post(f"/api/v1/memories/{phone}/extract").status_code == 200

    packs: dict[str, str] = {}

    def trap_phrase(question: str, evidence_blocks: list[str], **_kwargs: object) -> str:
        packs[question] = "\n".join(evidence_blocks)
        return "HALLUCINATED"

    with (
        patch("app.services.retrieval.embed_text", return_value=None),
        patch("app.services.retrieval.synthesize_grounded_answer", side_effect=trap_phrase),
    ):
        missed = client.post("/api/v1/ask", json={"question": "Did I miss my convocation?"}).json()
        friend = client.post("/api/v1/ask", json={"question": "Is Jagadesh my friend?"}).json()
        birthday = client.post("/api/v1/ask", json={"question": "What's my birthday?"}).json()
        owned = client.post("/api/v1/ask", json={"question": "What phone do I use?"}).json()
        cost = client.post("/api/v1/ask", json={"question": "How much did the guitar cost?"}).json()
        breakup = client.post("/api/v1/ask", json={"question": "Did Jathin and I break up?"}).json()

    for reply in (missed, friend, birthday, owned, cost, breakup):
        assert "HALLUCINATED" not in reply["answer"]
    assert missed["status"] == "not_found" or "Jagadesh" in packs.get("Did I miss my convocation?", "")
    assert "Jagadesh" in packs.get("Is Jagadesh my friend?", "") or friend["status"] == "not_found"
    assert "April" not in packs.get("What's my birthday?", "")
    assert "Nokia" in packs["What phone do I use?"]
    assert "guitar" in packs["How much did the guitar cost?"].lower()
    assert "10,000" in packs["How much did the guitar cost?"]
    assert breakup["status"] == "not_found" or "air hostess" in packs.get("Did Jathin and I break up?", "").lower()


def test_a_new_note_uses_the_same_rules(client: TestClient):
    """A person and a thing that were never special-cased still stay on the right side."""
    source_id = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "riya-camera",
            "raw_text": "Riya got a camera today. I want to be a photographer.",
            "recorded_at": "2026-12-17T09:00:00Z",
        },
    ).json()["id"]
    extracted = {
        "memory_units": [{
            "content_text": "Riya got a camera. The user wants to be a photographer.",
            "knowledge_domain": "people",
            "entities": [{"name": "Riya", "type": "person", "is_named": True}],
            "facts": [
                {"subject": "Riya", "predicate": "owns", "object_value": "a camera", "epistemic_status": "stated", "confidence": 0.95},
            ],
            "relationships": [],
            "events": [],
            "reminders": [],
        }]
    }
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", return_value=extracted),
    ):
        assert client.post(f"/api/v1/memories/{source_id}/extract").status_code == 200

    packs: dict[str, str] = {}

    def trap_phrase(question: str, evidence_blocks: list[str], **_kwargs: object) -> str:
        packs[question] = "\n".join(evidence_blocks)
        return "HALLUCINATED"

    with (
        patch("app.services.retrieval.embed_text", return_value=None),
        patch("app.services.retrieval.synthesize_grounded_answer", side_effect=trap_phrase),
    ):
        got = client.post("/api/v1/ask", json={"question": "Did I get a camera?"}).json()
        mine = client.post("/api/v1/ask", json={"question": "What camera do I use?"}).json()
        sister = client.post("/api/v1/ask", json={"question": "Is Riya my sister?"}).json()
        wish = client.post("/api/v1/ask", json={"question": "Am I a photographer?"}).json()

    for reply in (got, mine, sister, wish):
        assert "HALLUCINATED" not in reply["answer"]
    assert got["status"] == "not_found" or "camera" in packs.get("Did I get a camera?", "").lower()
    assert mine["status"] == "not_found" or "camera" in packs.get("What camera do I use?", "").lower()
    assert sister["status"] == "not_found"
    assert wish["status"] == "not_found"


def test_someone_elses_job_is_not_spoken_as_yours(client: TestClient):
    """A graph fact stays on the person it was recorded for."""
    source_id = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "hemanth-pilot",
            "raw_text": "Hemanth is a pilot. Jathin has a girlfriend based in Delhi.",
            "recorded_at": "2026-12-17T10:00:00Z",
        },
    ).json()["id"]
    extracted = {
        "memory_units": [{
            "content_text": "Hemanth is a pilot. Jathin has a girlfriend based in Delhi.",
            "knowledge_domain": "people",
            "entities": [
                {"name": "Hemanth", "type": "person", "is_named": True},
                {"name": "Jathin", "type": "person", "is_named": True},
            ],
            "facts": [
                {"subject": "Hemanth", "predicate": "occupation", "object_value": "pilot", "epistemic_status": "stated", "confidence": 0.95},
                {"subject": "Jathin", "predicate": "relationship_note", "object_value": "Has a girlfriend based in Delhi.", "epistemic_status": "stated", "confidence": 0.95},
            ],
            "relationships": [],
            "events": [],
            "reminders": [],
        }]
    }
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", return_value=extracted),
    ):
        assert client.post(f"/api/v1/memories/{source_id}/extract").status_code == 200

    packs: dict[str, str] = {}

    def phrase_job(question: str, evidence_blocks: list[str], **_kwargs: object) -> str:
        packs[question] = "\n".join(evidence_blocks)
        return "You are a pilot, and your girlfriend is based in Delhi."

    with (
        patch("app.services.retrieval.embed_text", return_value=None),
        patch("app.services.retrieval.synthesize_grounded_answer", side_effect=phrase_job),
    ):
        job = client.post("/api/v1/ask", json={"question": "Am I a pilot?"}).json()
        who = client.post("/api/v1/ask", json={"question": "Who is Hemanth?"}).json()

    assert "you are a pilot" not in job["answer"].lower()
    assert "Delhi" not in job["answer"]
    assert job["status"] == "not_found"
    assert "Hemanth" in packs["Who is Hemanth?"]
    assert "pilot" in packs["Who is Hemanth?"].lower()
    assert "girlfriend" not in who["answer"].lower()
    assert "Delhi" not in who["answer"]


def test_my_personality_does_not_use_someone_elses_traits(client: TestClient):
    source_id = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "jathin-traits",
            "raw_text": "Jathin is overconfident and confident.",
            "recorded_at": "2026-12-17T11:00:00Z",
        },
    ).json()["id"]
    extracted = {
        "memory_units": [{
            "content_text": "Jathin is overconfident and confident.",
            "knowledge_domain": "people",
            "entities": [{"name": "Jathin", "type": "person", "is_named": True}],
            "facts": [
                {"subject": "Jathin", "predicate": "personality_trait", "object_value": "overconfident", "epistemic_status": "stated", "confidence": 0.9},
                {"subject": "Jathin", "predicate": "personality_trait", "object_value": "confident", "epistemic_status": "stated", "confidence": 0.9},
            ],
            "relationships": [],
            "events": [],
            "reminders": [],
        }]
    }
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", return_value=extracted),
    ):
        assert client.post(f"/api/v1/memories/{source_id}/extract").status_code == 200

    def phrase_self(question: str, evidence_blocks: list[str], **_kwargs: object) -> str:
        text = "\n".join(evidence_blocks)
        assert "Jathin" not in text
        return "I couldn't find a record of that in your memories."

    with (
        patch("app.services.retrieval.embed_text", return_value=None),
        patch("app.services.retrieval.synthesize_grounded_answer", side_effect=phrase_self),
    ):
        asked = client.post("/api/v1/ask", json={"question": "tell me about my personality"}).json()
        again = client.post("/api/v1/ask", json={"question": "i am asking abt my personality?"}).json()

    assert "Jathin" not in asked["answer"]
    assert "Jathin" not in again["answer"]
    assert not again["answer"].lower().startswith("no.")
    assert asked["status"] == "not_found"
    assert again["status"] == "not_found"

    from app.services.ask_grounding import context_is_sufficient
    from app.services.retrieval import _keep_user_blocks

    blocks = [
        "[id] (stated, from 2026-12-17 (current)) Fact: Jathin personality_trait = overconfident",
        "[id] (stated, from 2026-12-17 (current)) Fact: Jathin personality_trait = happy",
        "[id] (stated, from 2026-12-17 (current)) Fact: SELF personality_trait = calm",
    ]
    own_blocks = _keep_user_blocks(blocks)
    assert context_is_sufficient("tell me about my personality", [], own_blocks)
    assert _keep_user_blocks(blocks[:2]) == []
    assert all("Jathin" not in block for block in own_blocks)


def test_name_followup_stays_on_the_last_note_and_complaints_do_not_invent(client: TestClient):
    """'His' means the last reply. A complaint is not a reason to read out another note."""
    client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "unnamed-dog",
            "raw_text": "I have a golden retriever dog that was born on October 15th of last year.",
            "recorded_at": "2025-10-15T10:00:00Z",
        },
    )
    client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "jathin-note",
            "raw_text": (
                "My best friend name is Jathin and he is a flying officer in Indian Air Force. "
                "Right now he is in Sulur in Tamil Nadu. He is flying Tejas. "
                "Mani actually owns a Tiffin shop and his birthday is on January 3rd every year."
            ),
            "recorded_at": "2026-12-01T10:00:00Z",
        },
    )
    client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "gate-note",
            "raw_text": (
                "I am kind of lazy and I don't know what's happening to me. "
                "I want to start up a company. It's 7 in the morning in December and I need to prepare for the GATE exam."
            ),
            "recorded_at": "2026-12-16T07:00:00Z",
        },
    )
    history = [
        {"role": "user", "text": "do I have a dog"},
        {
            "role": "mimo",
            "text": "Yes, you have a golden retriever dog that was born on October 15th of last year.",
        },
    ]
    def phrase_name(question: str, evidence_blocks: list[str], **_kwargs: object) -> str:
        text = "\n".join(evidence_blocks)
        assert "Jathin" not in text
        assert "Tejas" not in text
        assert "Sulur" not in text
        if "Bruno" in text:
            return "His name is Bruno."
        return "No name is recorded in this note."

    with patch("app.services.retrieval.synthesize_grounded_answer", side_effect=phrase_name):
        named = client.post("/api/v1/ask", json={"question": "whats his name", "history": history}).json()
    assert "no name" in named["answer"].lower()
    assert "Jathin" not in named["answer"]
    assert "Tejas" not in named["answer"]
    assert "Sulur" not in named["answer"]

    client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "named-dog",
            "raw_text": "The golden retriever is named Bruno.",
            "recorded_at": "2025-10-16T10:00:00Z",
        },
    )
    with patch("app.services.retrieval.synthesize_grounded_answer", side_effect=phrase_name):
        known = client.post("/api/v1/ask", json={"question": "whats his name", "history": history}).json()
    assert known["answer"] == "His name is Bruno."
    assert "Jathin" not in known["answer"]

    outrage = client.post("/api/v1/ask", json={"question": "?what thehell", "history": history}).json()
    assert outrage["answer"] == "I didn't understand that. Could you ask the question again?"
    assert "sorry" not in outrage["answer"].lower()
    assert "Jathin" not in outrage["answer"]

    junk = client.post("/api/v1/ask", json={"question": "asdfgh ??"}).json()
    assert junk["answer"] == "I didn't understand that. Could you ask the question again?"

    asked_again = history + [
        {"role": "user", "text": "whats his name"},
        {"role": "mimo", "text": named["answer"]},
    ]
    with patch("app.services.retrieval.synthesize_grounded_answer", side_effect=phrase_name):
        pressing = client.post(
            "/api/v1/ask",
            json={"question": "i am asking you do u know it ?", "history": asked_again},
        ).json()
    assert "no name" in pressing["answer"].lower()
    assert "GATE" not in pressing["answer"]
    assert "lazy" not in pressing["answer"]
    assert "Jathin" not in pressing["answer"]


def test_when_and_time_stay_on_the_memory_just_discussed(client: TestClient):
    """'When' and 'time' read the clock on the note under discussion."""
    dog = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "dog-bitten",
            "raw_text": "My golden retriever dog was bitten.",
            "recorded_at": "2026-12-17T08:10:00Z",
        },
    ).json()
    client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "uncle-tcs",
            "raw_text": "Met an unsolicited uncle advising me to join a company like TCS or Wipro, which I strongly disliked.",
            "recorded_at": "2026-12-10T04:00:00Z",
        },
    )
    client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "gate-morning",
            "raw_text": "I need to prepare for the GATE exam. It's 7 in the morning.",
            "recorded_at": "2026-12-16T01:30:00Z",
        },
    )
    history = [
        {"role": "user", "text": "what happened to my dog"},
        {"role": "mimo", "text": "Your golden retriever dog was bitten."},
    ]
    asked = [
        "okay when did this happen?",
        "u can chdeck the date of the memory righthand time too",
        "the memory is record at which time ?",
        "i ment the dog bitten memory is recorded when?",
        "time",
    ]
    # "time" is asked after Mimo has already said when the dog note was recorded.
    def phrase_when(question: str, evidence_blocks: list[str], **_kwargs: object) -> str:
        text = "\n".join(evidence_blocks)
        assert "GATE" not in text
        assert "Wipro" not in text
        assert "TCS" not in text
        if "December 17, 2026" in text:
            return "That memory was recorded on December 17, 2026 at 1:40 PM."
        return _phrase_from_records(question, evidence_blocks)

    spoken = list(history)
    for question in asked:
        with patch("app.services.retrieval.synthesize_grounded_answer", side_effect=phrase_when):
            got = client.post("/api/v1/ask", json={"question": question, "history": spoken}).json()
        assert "December 17, 2026" in got["answer"], got["answer"]
        assert "recorded" in got["answer"].lower()
        assert " AM" in got["answer"] or " PM" in got["answer"]
        assert "GATE" not in got["answer"]
        assert "Wipro" not in got["answer"]
        assert "TCS" not in got["answer"]
        assert got["citations"][0]["source_id"] == dog["id"]
        spoken = spoken + [
            {"role": "user", "text": question},
            {
                "role": "mimo",
                "text": got["answer"],
                "source_ids": [item["source_id"] for item in got["citations"][:3]],
            },
        ]

    # The reply text no longer has to contain "dog". The source id is enough.
    with patch("app.services.retrieval.synthesize_grounded_answer", side_effect=phrase_when):
        by_id = client.post(
            "/api/v1/ask",
            json={
                "question": "time",
                "history": [
                    {"role": "user", "text": "and the clock?"},
                    {"role": "mimo", "text": "Noted.", "source_ids": [dog["id"]]},
                ],
            },
        ).json()
    assert "December 17, 2026" in by_id["answer"]
    assert by_id["citations"][0]["source_id"] == dog["id"]
    assert "GATE" not in by_id["answer"]
    assert "7 in the morning" not in by_id["answer"]

    held = [
        {"role": "user", "text": "what happened to my dog"},
        {"role": "mimo", "text": "Your golden retriever dog was bitten.", "source_ids": [dog["id"]]},
    ]
    def phrase_held(question: str, evidence_blocks: list[str], **_kwargs: object) -> str:
        text = "\n".join(evidence_blocks)
        if "gate exam" in question.lower():
            assert "GATE" in text
            assert "golden" not in text.lower()
            return "That memory was recorded on December 16, 2026 at 7:00 AM."
        assert "GATE" not in text
        if "name" in question.lower():
            return "No name is recorded in this note."
        if "live" in question.lower():
            return "That detail is not in this note."
        return phrase_when(question, evidence_blocks)

    with patch("app.services.retrieval.synthesize_grounded_answer", side_effect=phrase_held):
        named = client.post("/api/v1/ask", json={"question": "whats his name", "history": held}).json()
    assert "no name" in named["answer"].lower()
    assert named["citations"][0]["source_id"] == dog["id"]
    assert "Jathin" not in named["answer"]
    assert "GATE" not in named["answer"]
    assert "Wipro" not in named["answer"]

    with patch("app.services.retrieval.synthesize_grounded_answer", side_effect=phrase_held):
        missing = client.post("/api/v1/ask", json={"question": "where does he live", "history": held}).json()
    assert "not in this note" in missing["answer"].lower()
    assert missing["citations"][0]["source_id"] == dog["id"]
    assert "GATE" not in missing["answer"]
    assert "Wipro" not in missing["answer"]

    with patch("app.services.retrieval.synthesize_grounded_answer", side_effect=phrase_held):
        switched = client.post(
            "/api/v1/ask",
            json={"question": "the gate exam memory is recorded when?", "history": held},
        ).json()
    assert switched["citations"][0]["source_id"] != dog["id"]
    assert "recorded on" in switched["answer"].lower()
    assert "golden" not in switched["answer"].lower()
    assert "Wipro" not in switched["answer"]


def test_a_shorter_name_does_not_take_someone_elses_birthday(client: TestClient):
    """Mani and Manendra both have a tiffin shop. Mani's birthday stays Mani's."""
    from app.services.retrieval import _name_the_record_uses, _text_term_hits

    assert _text_term_hits("Manendra birthday is January 3rd", ["mani"]) == 0
    assert _text_term_hits("cheese maggie", ["maggi"]) == 1
    assert _text_term_hits("Manendra", ["manindra"]) == 1
    mani_note = "Mani actually owns a Tiffin shop and his birthday is on January 3rd every year."
    assert _name_the_record_uses("Manendra", mani_note, "January 3rd") == "Mani"
    assert (
        _name_the_record_uses("Manendra", "His name is Manendra. He has a tiffin shop too.", "tiffin shop")
        == "Manendra"
    )

    manendra_id = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "manendra-note",
            "raw_text": "His name is Manendra. He is from Yelamanchili. He has a tiffin shop too.",
            "recorded_at": "2026-12-15T11:00:00Z",
        },
    ).json()["id"]
    mani_id = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "mani-birthday",
            "raw_text": mani_note,
            "recorded_at": "2026-12-15T16:00:00Z",
        },
    ).json()["id"]
    manendra_extract = {
        "memory_units": [{
            "content_text": "His name is Manendra. He is from Yelamanchili. He has a tiffin shop too.",
            "knowledge_domain": "people",
            "entities": [{"name": "Manendra", "type": "person", "is_named": True}],
            "facts": [
                {"subject": "Manendra", "predicate": "origin_location", "object_value": "Yelamanchili", "epistemic_status": "stated", "confidence": 0.9},
            ],
            "relationships": [],
            "events": [],
            "reminders": [],
        }]
    }
    # The model guessed Manendra because of the shared shop. The recording says Mani.
    mani_extract = {
        "memory_units": [{
            "content_text": mani_note,
            "knowledge_domain": "people",
            "entities": [{"name": "Manendra", "type": "person", "is_named": True}],
            "facts": [
                {"subject": "Manendra", "predicate": "birthday", "object_value": "January 3rd", "epistemic_status": "stated", "confidence": 0.9},
                {"subject": "Manendra", "predicate": "owns", "object_value": "tiffin shop", "epistemic_status": "stated", "confidence": 0.9},
            ],
            "relationships": [],
            "events": [],
            "reminders": [],
        }]
    }
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", side_effect=[manendra_extract, mani_extract]),
    ):
        assert client.post(f"/api/v1/memories/{manendra_id}/extract").status_code == 200
        assert client.post(f"/api/v1/memories/{mani_id}/extract").status_code == 200

    people = client.get("/api/v1/entities", params={"entity_type": "person"}).json()
    manendra = next(person for person in people if person["canonical_name"] == "Manendra")
    detail = client.get(f"/api/v1/entities/{manendra['id']}").json()
    assert all(fact["predicate"] != "birthday" for fact in detail["facts"])

    def phrase_birthday(question: str, evidence_blocks: list[str], **_kwargs: object) -> str:
        text = "\n".join(evidence_blocks)
        if "Mani" in question and "Manendra" not in question:
            assert "January 3rd" in text
            assert "Manendra" not in text
            return "Mani's birthday is January 3rd."
        assert "January" not in text
        return "There's no birthday recorded for Manendra."

    with (
        patch("app.services.retrieval.embed_text", return_value=None),
        patch("app.services.retrieval.synthesize_grounded_answer", side_effect=phrase_birthday),
    ):
        mani_birthday = client.post("/api/v1/ask", json={"question": "when is Mani's birthday"}).json()
        manendra_birthday = client.post("/api/v1/ask", json={"question": "when is Manendra's birthday"}).json()

    assert mani_birthday["answer"] == "Mani's birthday is January 3rd."
    assert "Manendra" not in mani_birthday["answer"]
    assert mani_birthday["citations"][0]["source_id"] == mani_id
    assert "January" not in manendra_birthday["answer"]
    assert manendra_birthday["status"] == "not_found" or "Manendra" in manendra_birthday["answer"]


def test_a_nickname_joins_the_person_in_the_graph(client: TestClient):
    """Saying or saving a nickname makes both names one person, including facts already recorded."""
    mani_note = "Mani actually owns a Tiffin shop and his birthday is on January 3rd every year."
    manendra_id = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "manendra-real",
            "raw_text": "His name is Manendra. He is from Yelamanchili.",
            "recorded_at": "2026-12-15T11:00:00Z",
        },
    ).json()["id"]
    mani_id = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "mani-real",
            "raw_text": mani_note,
            "recorded_at": "2026-12-15T16:00:00Z",
        },
    ).json()["id"]
    extracts = [
        {
            "memory_units": [{
                "content_text": "His name is Manendra. He is from Yelamanchili.",
                "knowledge_domain": "people",
                "entities": [{"name": "Manendra", "type": "person", "is_named": True}],
                "facts": [
                    {"subject": "Manendra", "predicate": "origin_location", "object_value": "Yelamanchili", "epistemic_status": "stated", "confidence": 0.9},
                ],
                "relationships": [],
                "events": [],
                "reminders": [],
            }]
        },
        {
            "memory_units": [{
                "content_text": mani_note,
                "knowledge_domain": "people",
                "entities": [{"name": "Mani", "type": "person", "is_named": True}],
                "facts": [
                    {"subject": "Mani", "predicate": "birthday", "object_value": "January 3rd", "epistemic_status": "stated", "confidence": 0.9},
                ],
                "relationships": [],
                "events": [],
                "reminders": [],
            }]
        },
    ]
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", side_effect=extracts),
    ):
        assert client.post(f"/api/v1/memories/{manendra_id}/extract").status_code == 200
        assert client.post(f"/api/v1/memories/{mani_id}/extract").status_code == 200

    told = client.post("/api/v1/ask", json={"question": "Manendra's nickname is Mani"}).json()
    assert told["status"] == "answered"
    assert told["answer"] == "Got it."

    def phrase_joined(question: str, evidence_blocks: list[str], **_kwargs: object) -> str:
        text = "\n".join(evidence_blocks)
        assert "January 3rd" in text
        if "Mani" in question:
            return "Mani's birthday is January 3rd."
        return "Manendra's birthday is January 3rd."

    with (
        patch("app.services.retrieval.embed_text", return_value=None),
        patch("app.services.retrieval.synthesize_grounded_answer", side_effect=phrase_joined),
    ):
        by_nickname = client.post("/api/v1/ask", json={"question": "when is Mani's birthday"}).json()
        by_name = client.post("/api/v1/ask", json={"question": "when is Manendra's birthday"}).json()

    assert by_nickname["answer"] == "Mani's birthday is January 3rd."
    assert by_name["answer"] == "Manendra's birthday is January 3rd."

    people = client.get("/api/v1/entities", params={"entity_type": "person"}).json()
    names = [person["canonical_name"] for person in people]
    assert "Manendra" in names
    assert "Mani" not in names
    manendra = next(person for person in people if person["canonical_name"] == "Manendra")
    assert "Mani" in manendra["aliases"]


def test_editing_a_profile_nickname_joins_the_other_person(client: TestClient):
    """Saving a nickname on a profile pulls that person's facts onto the same profile."""
    mani_note = "Mani actually owns a Tiffin shop and his birthday is on January 3rd every year."
    manendra_id = client.post(
        "/api/v1/memories/text",
        json={"client_id": "profile-manendra", "raw_text": "His name is Manendra.", "recorded_at": "2026-12-15T11:00:00Z"},
    ).json()["id"]
    mani_id = client.post(
        "/api/v1/memories/text",
        json={"client_id": "profile-mani", "raw_text": mani_note, "recorded_at": "2026-12-15T16:00:00Z"},
    ).json()["id"]
    extracts = [
        {"memory_units": [{"content_text": "His name is Manendra.", "knowledge_domain": "people", "entities": [{"name": "Manendra", "type": "person", "is_named": True}], "facts": [], "relationships": [], "events": [], "reminders": []}]},
        {"memory_units": [{"content_text": mani_note, "knowledge_domain": "people", "entities": [{"name": "Mani", "type": "person", "is_named": True}], "facts": [{"subject": "Mani", "predicate": "birthday", "object_value": "January 3rd", "epistemic_status": "stated", "confidence": 0.9}], "relationships": [], "events": [], "reminders": []}]},
    ]
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", side_effect=extracts),
    ):
        assert client.post(f"/api/v1/memories/{manendra_id}/extract").status_code == 200
        assert client.post(f"/api/v1/memories/{mani_id}/extract").status_code == 200

    people = client.get("/api/v1/entities", params={"entity_type": "person"}).json()
    manendra = next(person for person in people if person["canonical_name"] == "Manendra")
    saved = client.patch(f"/api/v1/entities/{manendra['id']}", json={"aliases": ["Mani"]})
    assert saved.status_code == 200
    assert "Mani" in saved.json()["aliases"]

    with (
        patch("app.services.retrieval.embed_text", return_value=None),
        patch(
            "app.services.retrieval.synthesize_grounded_answer",
            return_value="Manendra's birthday is January 3rd.",
        ),
    ):
        asked = client.post("/api/v1/ask", json={"question": "when is Manendra's birthday"}).json()
    assert asked["answer"] == "Manendra's birthday is January 3rd."


def test_a_small_edit_replaces_what_ask_says(client: TestClient):
    """A correction, a profile line, or your own birthday wins over the old note."""
    source_id = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "jathin-edit",
            "raw_text": "Jathin is a flying officer.",
            "recorded_at": "2026-12-15T12:00:00Z",
        },
    ).json()["id"]
    extracted = {
        "memory_units": [{
            "content_text": "Jathin is a flying officer.",
            "knowledge_domain": "people",
            "entities": [{"name": "Jathin", "type": "person", "is_named": True}],
            "facts": [
                {"subject": "Jathin", "predicate": "occupation", "object_value": "flying officer", "epistemic_status": "stated", "confidence": 0.9},
            ],
            "relationships": [],
            "events": [],
            "reminders": [],
        }]
    }
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", return_value=extracted),
    ):
        assert client.post(f"/api/v1/memories/{source_id}/extract").status_code == 200

    people = client.get("/api/v1/entities", params={"entity_type": "person"}).json()
    jathin = next(person for person in people if person["canonical_name"] == "Jathin")
    detail = client.get(f"/api/v1/entities/{jathin['id']}").json()
    occupation = next(fact for fact in detail["facts"] if fact["predicate"] == "occupation")
    corrected = client.patch(
        f"/api/v1/facts/{occupation['id']}",
        json={"object_value": "harbour pilot"},
    )
    assert corrected.status_code == 200
    described = client.patch(
        f"/api/v1/entities/{jathin['id']}",
        json={"description": "keeps a blue notebook"},
    )
    assert described.status_code == 200
    mine = client.patch("/api/v1/auth/me", json={"display_name": "Manideep", "date_of_birth": "1998-04-02"})
    assert mine.status_code == 200

    packs: dict[str, str] = {}

    def phrase_edit(question: str, evidence_blocks: list[str], **_kwargs: object) -> str:
        packs[question] = "\n".join(evidence_blocks)
        if "birthday" in question.lower():
            return "Your birthday is 1998-04-02."
        return "Jathin is a harbour pilot and keeps a blue notebook."

    with (
        patch("app.services.retrieval.embed_text", return_value=None),
        patch("app.services.retrieval.synthesize_grounded_answer", side_effect=phrase_edit),
    ):
        who = client.post("/api/v1/ask", json={"question": "who is Jathin"}).json()
        birthday = client.post("/api/v1/ask", json={"question": "what's my birthday"}).json()

    assert "harbour pilot" in packs["who is Jathin"].lower()
    assert "flying officer" not in packs["who is Jathin"].lower()
    assert "blue notebook" in packs["who is Jathin"].lower()
    assert "1998-04-02" in packs["what's my birthday"]
    assert "harbour pilot" in who["answer"].lower()
    assert "1998-04-02" in birthday["answer"]


def test_question_keywords_open_the_linked_capture(client: TestClient):
    source_id = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "gate-key",
            "raw_text": "The gate key is under the blue pot.",
            "recorded_at": "2026-12-17T02:17:25Z",
        },
    ).json()["id"]
    extracted = {
        "memory_units": [{
            "content_text": "The gate key is under the blue pot.",
            "knowledge_domain": "self",
            "entities": [{"name": "gate", "type": "object", "is_named": True}],
            "facts": [{
                "subject": "SELF",
                "predicate": "keeps_key",
                "object_value": "under the blue pot at the gate",
                "epistemic_status": "stated",
                "confidence": 0.9,
            }],
            "relationships": [],
            "events": [],
            "reminders": [],
        }]
    }
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", return_value=extracted),
    ):
        assert client.post(f"/api/v1/memories/{source_id}/extract").status_code == 200

    seen: dict[str, list[str]] = {}

    def fake_phrase(question: str, evidence: list[str], **kwargs):
        seen["evidence"] = evidence
        return "The gate key is under the blue pot."

    with patch("app.services.retrieval.synthesize_grounded_answer", side_effect=fake_phrase):
        answer = client.post("/api/v1/ask", json={"question": "where is the gate key"}).json()

    assert answer["status"] == "answered"
    blob = "\n".join(seen["evidence"])
    assert "under the blue pot at the gate" in blob
    assert "Capture:" in blob
    assert "The gate key is under the blue pot." in blob


def test_people_list_uses_people_on_the_graph(client: TestClient):
    """A people list is the person nodes. 'name' and 'met' must not open a different note."""
    with client.session_factory() as db:  # type: ignore[attr-defined]
        from app.models import Fact, Source
        from app.services.graph_index import refresh_graph_links
        from app.services.ingestion import ensure_default_user

        ensure_default_user(db, settings.default_user_id)
        db.add(Source(
            id="src-name",
            user_id=settings.default_user_id,
            client_id="c-name",
            source_type="text",
            raw_text="Hi, this is Manideep.",
            content_hash="h-name",
        ))
        db.add(Source(
            id="src-uncle",
            user_id=settings.default_user_id,
            client_id="c-uncle",
            source_type="text",
            raw_text="I just met an uncle, random uncle.",
            content_hash="h-uncle",
        ))
        db.add(Entity(
            id="ent-self",
            user_id=settings.default_user_id,
            entity_type="person",
            canonical_name="SELF",
            is_self=True,
        ))
        db.add(Entity(
            id="ent-kasak",
            user_id=settings.default_user_id,
            entity_type="person",
            canonical_name="Kasak Gohil",
        ))
        db.add(Entity(
            id="ent-jathin",
            user_id=settings.default_user_id,
            entity_type="person",
            canonical_name="Jathin",
        ))
        db.add(Fact(
            id="f-name",
            user_id=settings.default_user_id,
            subject_entity_id="ent-self",
            predicate="name",
            object_value="Manideep",
            source_id="src-name",
        ))
        db.add(Fact(
            id="f-uncle",
            user_id=settings.default_user_id,
            subject_entity_id="ent-self",
            predicate="met",
            object_value="an uncle, random uncle",
            source_id="src-uncle",
        ))
        db.commit()
        refresh_graph_links(db, settings.default_user_id)
        db.commit()

    packs: list[str] = []

    def phrase_from_records(question: str, evidence: list[str], **kwargs):
        packs.append("\n".join(evidence))
        return "Kasak Gohil and Jathin are the people recorded."

    with patch("app.services.retrieval.synthesize_grounded_answer", side_effect=phrase_from_records):
        count = client.post(
            "/api/v1/ask",
            json={"question": "how many people have i known till now?"},
        ).json()
        follow = client.post(
            "/api/v1/ask",
            json={
                "question": "list of names",
                "history": [
                    {"role": "user", "text": "how many people have i known till now?"},
                    {"role": "mimo", "text": "You know 2 people."},
                ],
            },
        ).json()
        listed = client.post(
            "/api/v1/ask",
            json={"question": "give me the list of names of people i have met"},
        ).json()

    assert count["status"] == "answered"
    assert count["answer"] == "Kasak Gohil and Jathin are the people recorded."
    assert follow["answer"] == count["answer"]
    assert listed["answer"] == count["answer"]
    assert len(packs) == 3
    for pack in packs:
        assert "Person: Kasak Gohil." in pack
        assert "Person: Jathin." in pack
        assert "People recorded: " in pack
        assert "Manideep" not in pack
        assert "uncle" not in pack.lower()


def test_ask_survives_facts_pointing_at_missing_memory_units(client: TestClient):
    """Ask must rebuild graph links even when a fact still names a deleted memory unit."""
    with client.session_factory() as db:  # type: ignore[attr-defined]
        from app.models import Fact, Source
        from app.services.graph_index import refresh_graph_links
        from app.services.ingestion import ensure_default_user

        ensure_default_user(db, settings.default_user_id)
        db.add(Source(
            id="src-orphan-unit",
            user_id=settings.default_user_id,
            client_id="c-orphan-unit",
            source_type="text",
            raw_text="Jathin is in the Indian Air Force.",
            content_hash="h-orphan-unit",
        ))
        db.add(Entity(
            id="ent-jathin-orphan",
            user_id=settings.default_user_id,
            entity_type="person",
            canonical_name="Jathin",
        ))
        db.add(Fact(
            id="f-orphan-unit",
            user_id=settings.default_user_id,
            subject_entity_id="ent-jathin-orphan",
            predicate="occupation",
            object_value="Indian Air Force",
            source_id="src-orphan-unit",
            memory_unit_id="missing-unit-id",
        ))
        db.commit()
        refresh_graph_links(db, settings.default_user_id)
        db.commit()
        repaired = db.get(Fact, "f-orphan-unit")
        assert repaired is not None
        assert repaired.memory_unit_id is None

    with patch("app.services.retrieval.synthesize_grounded_answer", side_effect=_phrase_from_records):
        answer = client.post("/api/v1/ask", json={"question": "Who is Jathin?"}).json()

    assert answer["status"] in {"answered", "not_found", "needs_clarification"}
    assert "Internal Server Error" not in str(answer)


def test_grandmother_and_grandma_are_the_same_person(client: TestClient):
    source_id = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "grandma-synonym",
            "raw_text": "My grandma is staying at our home. Her name is Sanyasamma.",
            "recorded_at": "2026-12-16T18:00:00Z",
        },
    ).json()["id"]
    extracted = {
        "memory_units": [{
            "content_text": "My grandma is staying at our home. Her name is Sanyasamma.",
            "knowledge_domain": "people",
            "entities": [{"name": "Sanyasamma", "type": "person", "is_named": True}],
            "facts": [],
            "relationships": [
                {"from": "SELF", "to": "Sanyasamma", "relation_type": "grandma", "epistemic_status": "stated", "confidence": 0.95},
            ],
            "events": [],
            "reminders": [],
        }]
    }
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", return_value=extracted),
    ):
        assert client.post(f"/api/v1/memories/{source_id}/extract").status_code == 200

    with patch("app.services.retrieval.synthesize_grounded_answer", side_effect=_phrase_from_records):
        grandma = client.post("/api/v1/ask", json={"question": "Who is my grandma?"}).json()
        grandmother = client.post("/api/v1/ask", json={"question": "Who is my grandmother?"}).json()
        about = client.post("/api/v1/ask", json={"question": "tell me about my grandmother"}).json()
        stay = client.post(
            "/api/v1/ask",
            json={
                "question": "Where does she stay?",
                "history": [
                    {"role": "user", "text": "Who is my grandma?"},
                    {"role": "mimo", "text": grandma["answer"], "source_ids": [source_id]},
                ],
            },
        ).json()
    assert grandma["status"] == "answered"
    assert grandmother["status"] == "answered"
    assert about["status"] == "answered"
    assert stay["status"] == "answered"
    assert "Sanyasamma" in grandma["answer"]
    assert "Sanyasamma" in grandmother["answer"]
    assert "Sanyasamma" in about["answer"]
    assert "home" in stay["answer"].lower()
    assert grandma["citations"]
    assert all(citation["source_id"] == source_id for citation in grandma["citations"])
    assert all(citation["source_id"] == source_id for citation in grandmother["citations"])


def test_person_citation_excerpt_stays_on_that_person(client: TestClient):
    source_id = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "mixed-hemanth-note",
            "raw_text": (
                "Hey Mimo, I am kind of lazy and I don't know what's happening to me. "
                "My friend Hemanth is a pilot. He is witty."
            ),
            "recorded_at": "2026-12-16T18:00:00Z",
        },
    ).json()["id"]
    extracted = {
        "memory_units": [{
            "content_text": (
                "Hey Mimo, I am kind of lazy and I don't know what's happening to me. "
                "My friend Hemanth is a pilot. He is witty."
            ),
            "knowledge_domain": "people",
            "entities": [{"name": "Hemanth", "type": "person", "is_named": True}],
            "facts": [
                {
                    "subject": "Hemanth",
                    "predicate": "has_trait",
                    "object_value": "witty",
                    "epistemic_status": "stated",
                    "confidence": 0.95,
                }
            ],
            "relationships": [
                {
                    "from": "SELF",
                    "to": "Hemanth",
                    "relation_type": "friend",
                    "epistemic_status": "stated",
                    "confidence": 0.95,
                }
            ],
            "events": [],
            "reminders": [],
        }]
    }
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", return_value=extracted),
    ):
        assert client.post(f"/api/v1/memories/{source_id}/extract").status_code == 200

    with patch("app.services.retrieval.synthesize_grounded_answer", side_effect=_phrase_from_records):
        asked = client.post("/api/v1/ask", json={"question": "Is Hemanth witty?"}).json()
    assert asked["status"] == "answered"
    assert asked["citations"]
    excerpt = asked["citations"][0]["excerpt"].lower()
    assert "hemanth" in excerpt
    assert "witty" in excerpt
    assert not excerpt.startswith("hey mimo, i am kind of lazy")


def test_likes_question_returns_every_recorded_like(client: TestClient):
    first = client.post(
        "/api/v1/memories/text",
        json={"client_id": "like-all-1", "raw_text": "I like cheese maggi.", "recorded_at": "2026-12-01T10:00:00Z"},
    ).json()["id"]
    second = client.post(
        "/api/v1/memories/text",
        json={"client_id": "like-all-2", "raw_text": "I like how she used to smell.", "recorded_at": "2026-12-02T10:00:00Z"},
    ).json()["id"]
    extracts = [
        {
            "memory_units": [{
                "content_text": "I like cheese maggi.",
                "knowledge_domain": "self",
                "entities": [],
                "facts": [{"subject": "SELF", "predicate": "likes", "object_value": "cheese maggi", "epistemic_status": "stated", "confidence": 0.95}],
                "relationships": [],
                "events": [],
                "reminders": [],
            }]
        },
        {
            "memory_units": [{
                "content_text": "I like how she used to smell.",
                "knowledge_domain": "self",
                "entities": [],
                "facts": [{"subject": "SELF", "predicate": "likes", "object_value": "how she used to smell", "epistemic_status": "stated", "confidence": 0.95}],
                "relationships": [],
                "events": [],
                "reminders": [],
            }]
        },
    ]
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", side_effect=extracts),
    ):
        assert client.post(f"/api/v1/memories/{first}/extract").status_code == 200
        assert client.post(f"/api/v1/memories/{second}/extract").status_code == 200

    with patch("app.services.retrieval.synthesize_grounded_answer", side_effect=_phrase_from_records):
        asked = client.post("/api/v1/ask", json={"question": "What do I like?"}).json()
    assert asked["status"] == "answered"
    assert "cheese maggi" in asked["answer"].lower()
    assert "how she used to smell" in asked["answer"].lower()


def test_own_personality_stays_empty_when_only_other_people_have_traits(client: TestClient):
    source_id = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "other-personality",
            "raw_text": "Jathin is witty and happy.",
            "recorded_at": "2026-12-17T11:00:00Z",
        },
    ).json()["id"]
    extracted = {
        "memory_units": [{
            "content_text": "Jathin is witty and happy.",
            "knowledge_domain": "people",
            "entities": [{"name": "Jathin", "type": "person", "is_named": True}],
            "facts": [
                {"subject": "Jathin", "predicate": "personality", "object_value": "witty", "epistemic_status": "stated", "confidence": 0.9},
                {"subject": "Jathin", "predicate": "personality", "object_value": "happy", "epistemic_status": "stated", "confidence": 0.9},
            ],
            "relationships": [],
            "events": [],
            "reminders": [],
        }]
    }
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", return_value=extracted),
    ):
        assert client.post(f"/api/v1/memories/{source_id}/extract").status_code == 200

    asked = client.post("/api/v1/ask", json={"question": "What is my personality?"}).json()
    assert asked["status"] == "not_found"
    assert "Jathin" not in asked["answer"]
    assert "witty" not in asked["answer"].lower()


def test_rebuild_knowledge_graph_refiles_kept_notes(client: TestClient):
    source_id = client.post(
        "/api/v1/memories/text",
        json={"client_id": "rebuild-note", "raw_text": "I like cheese maggi.", "recorded_at": "2026-12-01T10:00:00Z"},
    ).json()["id"]
    extracted = {
        "memory_units": [{
            "content_text": "I like cheese maggi.",
            "knowledge_domain": "self",
            "entities": [],
            "facts": [{"subject": "SELF", "predicate": "likes", "object_value": "cheese maggi", "epistemic_status": "stated", "confidence": 0.95}],
            "relationships": [],
            "events": [],
            "reminders": [],
        }]
    }
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", return_value=extracted),
    ):
        assert client.post(f"/api/v1/memories/{source_id}/extract").status_code == 200
        from app.services.cognify import rebuild_knowledge_graph

        db = client.session_factory()
        try:
            report = rebuild_knowledge_graph(db, settings.default_user_id)
        finally:
            db.close()

    assert report["rebuilt"] == 1
    assert report["failed"] == []
    likes = client.get("/api/v1/self-profile").json()["likes"]
    assert "cheese maggi" in likes


def test_missing_answers_do_not_borrow_someone_elses_traits(client: TestClient):
    source_id = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "trait-owner",
            "raw_text": "Jathin is witty and overconfident. My best friend name is Jathin.",
            "recorded_at": "2026-12-15T16:15:00Z",
        },
    ).json()["id"]
    extracted = {
        "memory_units": [{
            "content_text": "Jathin is witty and overconfident. My best friend name is Jathin.",
            "knowledge_domain": "people",
            "entities": [{"name": "Jathin", "type": "person", "is_named": True}],
            "facts": [
                {"subject": "Jathin", "predicate": "has_trait", "object_value": "witty", "epistemic_status": "stated", "confidence": 0.9},
                {"subject": "Jathin", "predicate": "has_trait", "object_value": "overconfident", "epistemic_status": "stated", "confidence": 0.9},
            ],
            "relationships": [
                {"from": "SELF", "to": "Jathin", "relation_type": "best_friend", "epistemic_status": "stated", "confidence": 0.95},
            ],
            "events": [],
            "reminders": [],
        }]
    }
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", return_value=extracted),
    ):
        assert client.post(f"/api/v1/memories/{source_id}/extract").status_code == 200

    with patch("app.services.retrieval.synthesize_grounded_answer", side_effect=_phrase_from_records):
        own = client.post("/api/v1/ask", json={"question": "What is my personality?"}).json()
        other = client.post("/api/v1/ask", json={"question": "Tell me about Jathin's personality"}).json()
        missing = client.post("/api/v1/ask", json={"question": "What is my blood type?"}).json()
        friend = client.post("/api/v1/ask", json={"question": "Is Jathin my best friend?"}).json()
        kasak = client.post("/api/v1/ask", json={"question": "Is Kasak my best friend?"}).json()

    assert own["status"] == "not_found"
    assert "witty" not in own["answer"].lower()
    assert "Jathin" not in own["answer"]
    assert other["status"] == "answered"
    assert "witty" in other["answer"].lower()
    assert "overconfident" in other["answer"].lower()
    assert missing["status"] == "not_found"
    assert "Jathin" not in missing["answer"]
    assert friend["status"] == "answered"
    assert "Jathin" in friend["answer"]
    assert kasak["status"] == "not_found"


def test_recorded_girlfriend_and_jobless_are_not_denied(client: TestClient):
    girl = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "girl-now",
            "raw_text": "I miss my girlfriend, Kasak Gohil.",
            "recorded_at": "2026-12-16T20:09:00Z",
        },
    ).json()["id"]
    job = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "jobless-now",
            "raw_text": "I am jobless.",
            "recorded_at": "2026-12-16T12:00:00Z",
        },
    ).json()["id"]
    extracts = [
        {
            "memory_units": [{
                "content_text": "I miss my girlfriend, Kasak Gohil.",
                "knowledge_domain": "people",
                "entities": [{"name": "Kasak Gohil", "type": "person", "is_named": True}],
                "facts": [],
                "relationships": [
                    {"from": "SELF", "to": "Kasak Gohil", "relation_type": "girlfriend", "epistemic_status": "stated", "confidence": 0.95},
                ],
                "events": [],
                "reminders": [],
            }]
        },
        {
            "memory_units": [{
                "content_text": "I am jobless.",
                "knowledge_domain": "self",
                "entities": [],
                "facts": [{"subject": "SELF", "predicate": "employment_status", "object_value": "jobless", "epistemic_status": "stated", "confidence": 0.95}],
                "relationships": [],
                "events": [],
                "reminders": [],
            }]
        },
    ]
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", side_effect=extracts),
    ):
        assert client.post(f"/api/v1/memories/{girl}/extract").status_code == 200
        assert client.post(f"/api/v1/memories/{job}/extract").status_code == 200

    with patch("app.services.retrieval.synthesize_grounded_answer", side_effect=_phrase_from_records):
        girlfriend = client.post("/api/v1/ask", json={"question": "Do I have a girlfriend?"}).json()
        jobless = client.post("/api/v1/ask", json={"question": "Am I jobless?"}).json()
        employed = client.post("/api/v1/ask", json={"question": "Am I employed?"}).json()
        job = client.post("/api/v1/ask", json={"question": "Do I have a job?"}).json()
    assert girlfriend["status"] == "answered"
    assert "Kasak Gohil" in girlfriend["answer"]
    assert jobless["status"] == "answered"
    assert "jobless" in jobless["answer"].lower()
    assert employed["status"] == "answered"
    assert "jobless" in employed["answer"].lower()
    assert job["status"] == "answered"
    assert "jobless" in job["answer"].lower()


def test_job_question_keeps_jobless_records_and_leaves_project_work_out(client: TestClient):
    jobless_id = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "jobless-slot",
            "raw_text": "I am jobless.",
            "recorded_at": "2026-12-16T12:00:00Z",
        },
    ).json()["id"]
    project_id = client.post(
        "/api/v1/memories/text",
        json={
            "client_id": "project-work",
            "raw_text": "I'm right now working on reflect project.",
            "recorded_at": "2027-01-01T12:00:00Z",
        },
    ).json()["id"]
    extracts = [
        {
            "memory_units": [{
                "content_text": "I am jobless.",
                "knowledge_domain": "self",
                "entities": [],
                "facts": [{"subject": "SELF", "predicate": "employment_status", "object_value": "jobless", "epistemic_status": "stated", "confidence": 0.95}],
                "relationships": [],
                "events": [],
                "reminders": [],
            }]
        },
        {
            "memory_units": [{
                "content_text": "I'm right now working on reflect project.",
                "knowledge_domain": "self",
                "entities": [],
                "facts": [{"subject": "SELF", "predicate": "current_project", "object_value": "reflect project", "epistemic_status": "stated", "confidence": 0.95}],
                "relationships": [],
                "events": [],
                "reminders": [],
            }]
        },
    ]
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", side_effect=extracts),
    ):
        assert client.post(f"/api/v1/memories/{jobless_id}/extract").status_code == 200
        assert client.post(f"/api/v1/memories/{project_id}/extract").status_code == 200

    with patch("app.services.retrieval.synthesize_grounded_answer", side_effect=_phrase_from_records):
        job = client.post("/api/v1/ask", json={"question": "Do I have a job?"}).json()
        working = client.post("/api/v1/ask", json={"question": "What am I working on?"}).json()
    assert job["status"] == "answered"
    assert "jobless" in job["answer"].lower()
    assert "reflect" not in job["answer"].lower()
    assert working["status"] == "answered"
    assert "reflect" in working["answer"].lower()


def test_answers_do_not_swap_roles_jobs_or_self_states(client: TestClient):
    notes = [
        (
            "roles-jobs",
            "My best friend is Jathin. Hemanth is my friend and a pilot. Chanikya is going to SSB. Manendra is a very close friend. I miss my girlfriend, Kasak Gohil. I am kind of lazy. I want to be rich. I'm gonna die rich.",
            "2026-12-16T12:16:00Z",
        ),
    ]
    source_ids = []
    for client_id, raw_text, recorded_at in notes:
        source_ids.append(
            client.post(
                "/api/v1/memories/text",
                json={"client_id": client_id, "raw_text": raw_text, "recorded_at": recorded_at},
            ).json()["id"]
        )
    extracted = {
        "memory_units": [{
            "content_text": notes[0][1],
            "knowledge_domain": "people",
            "entities": [
                {"name": "Jathin", "type": "person", "is_named": True},
                {"name": "Hemanth", "type": "person", "is_named": True},
                {"name": "Chanikya", "type": "person", "is_named": True},
                {"name": "Manendra", "type": "person", "is_named": True},
                {"name": "Kasak Gohil", "type": "person", "is_named": True},
            ],
            "facts": [
                {"subject": "Hemanth", "predicate": "is_a", "object_value": "pilot", "epistemic_status": "stated", "confidence": 0.95},
                {"subject": "Chanikya", "predicate": "trying_to_clear", "object_value": "SSB", "epistemic_status": "stated", "confidence": 0.9},
                {"subject": "SELF", "predicate": "describes_self_as", "object_value": "kind of lazy", "epistemic_status": "stated", "confidence": 0.9},
                {"subject": "SELF", "predicate": "wants_to_be", "object_value": "rich", "epistemic_status": "stated", "confidence": 0.9},
            ],
            "relationships": [
                {"from": "SELF", "to": "Jathin", "relation_type": "best_friend", "epistemic_status": "stated", "confidence": 0.95},
                {"from": "SELF", "to": "Hemanth", "relation_type": "friend", "epistemic_status": "stated", "confidence": 0.95},
                {"from": "SELF", "to": "Chanikya", "relation_type": "friend", "epistemic_status": "stated", "confidence": 0.9},
                {"from": "SELF", "to": "Manendra", "relation_type": "very_close_friend", "epistemic_status": "stated", "confidence": 0.9},
                {"from": "SELF", "to": "Kasak Gohil", "relation_type": "girlfriend", "epistemic_status": "stated", "confidence": 0.95},
            ],
            "events": [],
            "reminders": [],
        }]
    }
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", return_value=extracted),
    ):
        assert client.post(f"/api/v1/memories/{source_ids[0]}/extract").status_code == 200

    with patch("app.services.retrieval.synthesize_grounded_answer", side_effect=_phrase_from_records):
        hemanth_best = client.post("/api/v1/ask", json={"question": "Is Hemanth my best friend?"}).json()
        manendra_best = client.post("/api/v1/ask", json={"question": "Is Manendra my best friend?"}).json()
        jathin_best = client.post("/api/v1/ask", json={"question": "Is Jathin my best friend?"}).json()
        wife = client.post("/api/v1/ask", json={"question": "Do I have a wife?"}).json()
        husband = client.post("/api/v1/ask", json={"question": "Do I have a husband?"}).json()
        boyfriend = client.post("/api/v1/ask", json={"question": "Do I have a boyfriend?"}).json()
        girlfriend = client.post("/api/v1/ask", json={"question": "Do I have a girlfriend?"}).json()
        chanikya_pilot = client.post("/api/v1/ask", json={"question": "Is Chanikya a pilot?"}).json()
        hemanth_pilot = client.post("/api/v1/ask", json={"question": "Is Hemanth a pilot?"}).json()
        lazy = client.post("/api/v1/ask", json={"question": "Am I lazy?"}).json()
        rich = client.post("/api/v1/ask", json={"question": "Am I rich?"}).json()
        witty = client.post("/api/v1/ask", json={"question": "Am I witty?"}).json()
        personality = client.post("/api/v1/ask", json={"question": "What is my personality?"}).json()
        friends = client.post("/api/v1/ask", json={"question": "Who is my friend?"}).json()

    assert "Yes" not in hemanth_best["answer"]
    assert hemanth_best["status"] in {"answered", "not_found"}
    if hemanth_best["status"] == "answered":
        assert "Hemanth" in hemanth_best["answer"] or "friend" in hemanth_best["answer"].lower()
        assert "best friend" not in hemanth_best["answer"].lower() or "Jathin" in hemanth_best["answer"]
    assert "Yes" not in manendra_best["answer"]
    assert manendra_best["status"] in {"answered", "not_found"}
    assert jathin_best["status"] == "answered"
    assert "Jathin" in jathin_best["answer"]
    assert wife["status"] == "not_found"
    assert "Kasak" not in wife["answer"]
    assert husband["status"] == "not_found"
    assert boyfriend["status"] == "not_found"
    assert girlfriend["status"] == "answered"
    assert "Kasak Gohil" in girlfriend["answer"]
    assert chanikya_pilot["status"] == "not_found"
    assert "Yes" not in chanikya_pilot["answer"]
    assert hemanth_pilot["status"] == "answered"
    assert "Hemanth" in hemanth_pilot["answer"]
    assert lazy["status"] == "answered"
    assert "lazy" in lazy["answer"].lower()
    assert "want to be rich" in rich["answer"].lower() or rich["status"] == "not_found"
    assert "you recorded that you are rich" not in rich["answer"].lower()
    assert not rich["answer"].lower().startswith("yes. you recorded that you are rich")
    assert witty["status"] == "not_found"
    assert personality["status"] == "answered"
    assert "lazy" in personality["answer"].lower()
    assert "pilot" not in personality["answer"].lower()
    assert friends["status"] == "answered"
    assert "Hemanth" in friends["answer"]
    assert "Jathin" in friends["answer"]
    assert "only friend" not in friends["answer"].lower()


def test_a_pronoun_note_adds_the_fact_to_the_person_just_named(client: TestClient):
    """'She is short too' updates the person from the previous note."""
    grandma = {
        "memory_units": [{
            "content_text": "My grandma Sanyasamma is staying at our home.",
            "knowledge_domain": "people",
            "entities": [{"name": "Sanyasamma", "type": "person", "is_named": True, "personally_known": True}],
            "facts": [{"subject": "Sanyasamma", "predicate": "staying_at", "object_value": "our home", "epistemic_status": "stated", "confidence": 0.9}],
            "relationships": [{"from": "SELF", "to": "Sanyasamma", "relation_type": "grandma", "epistemic_status": "stated", "confidence": 0.9}],
            "events": [],
            "reminders": [],
        }]
    }
    follow = {
        "memory_units": [{
            "content_text": "she is short too",
            "knowledge_domain": "people",
            "entities": [{"name": "Sanyasamma", "type": "person", "is_named": True, "personally_known": True}],
            "facts": [{"subject": "Sanyasamma", "predicate": "height", "object_value": "short", "epistemic_status": "stated", "confidence": 0.9}],
            "relationships": [],
            "events": [],
            "reminders": [],
        }]
    }
    with (
        patch("app.services.extraction.embed_text", return_value=None),
        patch("app.services.extraction.extract_structured_memory", side_effect=[grandma, follow]),
    ):
        first = client.post(
            "/api/v1/memories/text",
            json={
                "client_id": "grandma-home",
                "raw_text": "My grandma Sanyasamma is staying at our home.",
                "recorded_at": "2026-12-16T12:20:56Z",
            },
        ).json()
        second = client.post(
            "/api/v1/memories/text",
            json={
                "client_id": "grandma-short",
                "raw_text": "she is short too",
                "recorded_at": "2026-12-16T12:36:53Z",
            },
        ).json()
        assert client.post(f"/api/v1/memories/{first['id']}/extract").status_code == 200
        assert client.post(f"/api/v1/memories/{second['id']}/extract").status_code == 200

    people = client.get("/api/v1/entities", params={"entity_type": "person"}).json()
    grandma_person = next(person for person in people if person["canonical_name"] == "Sanyasamma")
    profile = client.get(f"/api/v1/entities/{grandma_person['id']}").json()
    values = " ".join(fact["object_value"].lower() for fact in profile.get("facts", []) if not fact.get("valid_until"))
    assert "short" in values
    assert "our home" in values
    assert any(rel["relation_type"] in {"grandma", "grandmother"} for rel in profile.get("relationships", []))

    with patch("app.services.retrieval.synthesize_grounded_answer", side_effect=_phrase_from_records):
        asked = client.post("/api/v1/ask", json={"question": "Is my grandma short?"}).json()
        follow = client.post(
            "/api/v1/ask",
            json={
                "question": "Is she short?",
                "history": [
                    {"role": "user", "text": "Tell me about my grandma"},
                    {
                        "role": "mimo",
                        "text": "Your grandma is Sanyasamma. She is staying at our home.",
                        "source_ids": [first["id"]],
                    },
                ],
            },
        ).json()
    assert asked["status"] == "answered"
    assert "short" in asked["answer"].lower()
    assert follow["status"] == "answered"
    assert "short" in follow["answer"].lower()


def test_ask_answers_leave_out_recording_time_unless_asked():
    from app.services.brain import evidence_for_answer
    from app.services.retrieval import _plain_answer

    blocks = [
        "[abc] (stated, from 2026-12-17 (current)) Fact: Sanyasamma has_trait = cute",
        "[abc] Capture: she is cute. recorded December 17, 2026 at 1:40 PM, no photo.",
    ]
    cleaned = evidence_for_answer("Is my grandma cute?", blocks)
    joined = " ".join(cleaned)
    assert "December 17" not in joined
    assert "2026-12-17" not in joined
    assert "cute" in joined
    kept = evidence_for_answer("when was this memory recorded?", blocks)
    assert any("December 17" in block or "2026-12-17" in block for block in kept)

    plain = _plain_answer(
        'Yes. Your grandma is Sanyasamma, and you recorded her as short — "too short too.".',
        "Is my grandma short?",
    )
    assert "recorded" not in plain.lower()
    assert "short" in plain.lower()
    timed = _plain_answer(
        "That memory was recorded on December 17, 2026 at 1:40 PM.",
        "when was this memory recorded?",
    )
    assert "December 17" in timed
