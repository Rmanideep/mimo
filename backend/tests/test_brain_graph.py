"""LangGraph extraction keeps every claim. The answer graph uses the format prompt."""

from unittest.mock import patch

from app.config import settings
from app.services.brain import _cover_claims_node, run_answer, run_extraction


def test_skipped_sentence_is_kept_in_the_users_words():
    note = "She's five feet six inches. She got her rabbi's booster at the dock."
    covered = {
        "memory_units": [
            {
                "content_text": "She's five feet six inches.",
                "entities": [],
                "facts": [
                    {
                        "subject": "Kasak Gohil",
                        "predicate": "height",
                        "object_value": "five feet six inches",
                        "epistemic_status": "stated",
                    }
                ],
                "relationships": [],
                "events": [],
                "reminders": [],
            }
        ]
    }
    result = _cover_claims_node({"text": note, "claims": note.split(". "), "payload": covered})
    filed = str(result["payload"])
    assert "rabbi's booster" in filed
    assert "dock" in filed
    assert "inched" not in filed


def test_a_wish_does_not_become_a_current_relationship():
    note = "Maybe one day I'll sing for my girlfriend."
    drafted = {
        "memory_units": [
            {
                "content_text": note,
                "entities": [],
                "facts": [
                    {
                        "subject": "SELF",
                        "predicate": "girlfriend",
                        "object_value": "girlfriend",
                        "epistemic_status": "stated",
                    }
                ],
                "relationships": [
                    {"from": "SELF", "to": "girlfriend", "relation_type": "girlfriend", "epistemic_status": "stated"}
                ],
                "events": [{"title": note, "status": "occurred"}],
                "reminders": [],
            }
        ]
    }
    result = _cover_claims_node({"text": note, "claims": [note], "payload": drafted})
    relationships = result["payload"]["memory_units"][0]["relationships"]
    assert relationships == []
    predicates = [
        fact.get("predicate")
        for unit in result["payload"]["memory_units"]
        for fact in unit.get("facts") or []
    ]
    assert "girlfriend" not in predicates
    statuses = [
        event.get("status")
        for unit in result["payload"]["memory_units"]
        for event in unit.get("events") or []
    ]
    assert "planned" in statuses


def test_answer_graph_uses_the_format_prompt():
    seen: dict[str, str] = {}

    def fake_chat(system_prompt: str, user_prompt: str, **kwargs):
        seen["system"] = system_prompt
        seen["user"] = user_prompt
        return "Kasak Gohil is your girlfriend."

    with (
        patch.object(settings, "llm_provider", "auto"),
        patch.object(settings, "gemini_api_key", "test-key"),
        patch("app.services.brain._gemini_chat", side_effect=fake_chat),
    ):
        answer = run_answer("Who is my girlfriend?", ["Kasak Gohil is your girlfriend."])

    assert answer == "Kasak Gohil is your girlfriend."
    assert "Their question can be anything" in seen["system"]
    assert "Those records were already selected for this question" in seen["system"]
    assert "records and captures are the only source" in seen["system"]
    assert "Question: Who is my girlfriend?" in seen["user"]
    assert "Records and captures:" in seen["user"]


def test_extraction_graph_covers_a_sentence_the_model_skipped():
    def fake_chat(system_prompt: str, user_prompt: str, **kwargs):
        assert "Claims to file" in user_prompt
        assert "File only words and details" in user_prompt
        assert "no closed list" in system_prompt
        assert "Those are the only sources" in system_prompt
        return '{"memory_units": []}'

    with (
        patch.object(settings, "gemini_api_key", "test-key"),
        patch.object(settings, "gemini_model", "gemini-3.5-flash-lite"),
        patch("app.services.brain._gemini_chat", side_effect=fake_chat),
    ):
        payload = run_extraction("Met Hemanth at the gate.", "2026-12-17T02:17:25Z")

    assert "Hemanth" in str(payload)
    assert "gate" in str(payload)


def test_openrouter_extraction_uses_the_configured_key_and_model():
    seen: dict[str, object] = {}

    def fake_chat(system_prompt: str, user_prompt: str, **kwargs):
        seen["json_mode"] = kwargs.get("json_mode")
        seen["system"] = system_prompt
        return '{"memory_units": []}'

    with (
        patch.object(settings, "llm_provider", "openrouter"),
        patch.object(settings, "openrouter_api_key", "test-or-key"),
        patch.object(settings, "openrouter_model", "qwen/qwen4-35b-a3b"),
        patch.object(settings, "gemini_api_key", ""),
        patch("app.services.brain._openrouter_chat", side_effect=fake_chat),
        patch("app.services.brain._gemini_chat", side_effect=AssertionError("Gemini should not run")),
    ):
        payload = run_extraction("Met Hemanth at the gate.", "2026-12-17T02:17:25Z")

    assert seen["json_mode"] is True
    assert "Hemanth" in str(payload)
    assert "gate" in str(payload)


def test_a_bare_extraction_unit_is_kept():
    from app.services.brain import _normalize_extraction_payload

    wrapped = _normalize_extraction_payload({
        "content_text": "I have a Royal Enfield bike.",
        "facts": [{"subject": "SELF", "predicate": "owns", "object_value": "a Royal Enfield bike"}],
        "entities": [{"name": "Royal Enfield bike", "type": "object"}],
    })
    assert wrapped["memory_units"][0]["content_text"] == "I have a Royal Enfield bike."
    assert wrapped["memory_units"][0]["facts"][0]["object_value"] == "a Royal Enfield bike"


def test_cover_does_not_treat_stray_payload_keys_as_filed_claims():
    note = "I have a Royal Enfield bike."
    covered = _cover_claims_node({
        "text": note,
        "claims": [note],
        "payload": {"/tmp/audit.log": note},
    })
    units = covered["payload"]["memory_units"]
    assert units
    assert "Royal Enfield" in str(units)
