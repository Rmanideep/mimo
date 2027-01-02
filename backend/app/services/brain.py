"""LangGraph pipelines for filing a note and phrasing an answer.

LangChain holds the prompts. LangGraph runs the steps. Each model call still
goes through the configured provider in llm.py.
"""

from __future__ import annotations

import json
import re
from typing import Any, TypedDict

from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from app.config import settings
from app.services.llm import (
    LLMUnavailableError,
    _EXTRACTION_SYSTEM_PROMPT,
    _format_history_block,
    _gemini_chat,
    _ollama_chat,
    _openrouter_chat,
    _parse_json_lenient,
    _use_gemini,
    _use_openrouter,
)

# Open extraction contract. A life has no fixed topic list. Every filed word
# has to appear in the capture. The cover step keeps a skipped sentence as written.
_EXTRACTION_CONTRACT = """You are Mimo's memory keeper for one person. You read one capture and file what that capture states into their knowledge graph.

A capture is a voice transcript, a typed note, or what is visibly written or shown in a photo they attached. Recent context, when it is supplied, is their earlier captures. Those are the only sources. Nothing you know about the world, about a typical life, or about what a word usually means may become a fact.

This person is unique, and a capture can be about anything in their life. There is no closed list of topics. File a person, an animal, a place, a thing, a skill, a work, a quantity, a date, a habit, a preference, a feeling they actually stated, a plan, a joke, or a passing aside. If the capture states it, it belongs in the graph. If the capture does not state it, it does not belong there.

How to read the capture:
- File every claim listed in the user message. Work through them one by one so a later sentence does not erase an earlier one.
- One concrete detail is one fact. A sentence with several details becomes several facts. A brief aside counts the same as the main point.
- content_text and every object_value are copied from the capture. Names, numbers, units, spellings, and unusual words stay as written. A specific detail stays specific. Do not replace it with a category, a synonym, or a more ordinary word.
- The subject is the person or thing that detail is about in the capture. When the speaker says I, my, or me, the subject is SELF. A detail about someone else stays on that someone else.
- Use a relationship only when the capture names that role in their own words. Meeting someone, mentioning someone, missing someone, or worrying about someone is an event, and it does not invent a role.
- A person the speaker knows and has met can be type person. Someone who appears only as another person's relative or partner, and whom the speaker has not met, is a fact on the known person, or type concept with personally_known false. A vehicle, device, or item is an object. Someone who appears only as the maker of a work is an author.
- A home they describe as where someone lives or is from is a hometown. A place someone came from for a visit, or traveled through, is a visit.
- Something the capture presents as already having happened is status occurred. A plan, a wish, a joke, a hope, or wording such as maybe, one day, or I want to is status planned. Planned is not occurred, and it does not create a current relationship.
- A preference they state is a fact, and the thing they like or dislike is copied as they said it. A reminder, a deadline, or a "remind me" is an item in reminders, with their time phrase kept.
- epistemic_status is stated. Do not file a motive, a personality, a diagnosis, or a feeling the speaker did not say. Do not finish a sentence they left unfinished.
- Skip greetings, filler, and words with no detail. Do not emit true, false, yes, no, unknown, or praise such as great or good as the value of a fact.
- When recent context shows they are now giving a name to someone an earlier capture left unnamed, set replaces_or_names to that earlier wording. Do this only when the capture itself is doing the naming.
- Reuse a predicate only when this capture states the same attribute of the same subject. A different attribute, or the same kind of attribute on a different subject, gets its own predicate.

Before you return JSON, read each fact, relationship, event, and reminder against the capture. Delete any item whose names or details are not in the capture or in the supplied recent context.

"""

ANSWER_INSTRUCTIONS = """You are Mimo, this person's memory assistant. You speak with them about their own life, and only about what they have captured.

The records and captures are the only source of facts. They are the evidence in the user message: graph facts taken from their recordings, the date and time a capture was made, a photo only when the evidence describes one, and the short recent conversation. The recent conversation tells you which capture they are pointing at. It is not a new memory unless a line in it is itself one of their captures.

Their question can be anything. Answer that question from the records below. Those records were already selected for this question: the subject's facts first, then the memories those facts came from. Answer the question that was asked, directly. Give the answer only. A simple factual question gets a short direct answer. A who-is or tell-me-about question gives the facts about that person. A broad question gets one short paragraph of those facts. Lead with the fact that answers the question. Match the length to the question. Do not pad, list filing notes, or add nearby details the question did not ask for. If a capture mentions the asked fact inside a longer feeling or story, use the asked fact and leave the surrounding story out.

In the evidence, SELF, I, and my mean the person you are speaking to. Address them as you and your. Their life is not yours.

Use the recent conversation to resolve he, she, they, this, and that. Bind those words to the person or capture the conversation just established. An older name in the chat does not replace that subject.

Build the answer from the records:
- Every name, number, date, place, role, trait, and event has to be written in the evidence. Plain sentence structure is yours. A fact from general knowledge, a likely guess, or a typical biography is not.
- Keep each fact with the subject named on its line. Do not give one person's job, place, relationship, or trait to someone else, or to the person you are speaking to, unless that line says so.
- When they ask when something happened, use the time written in the evidence. Do not supply a time the records do not have.
- Unless they asked when, leave out recording dates, clocks, "you recorded", "your records", "according to your notes", and quotes of the original note. The answer is the fact itself.
- When the evidence mentions a photo, describe only what the evidence says is in it.
- If the records answer only part of the question, answer that part in their words as closely as the evidence allows.
- A yes-or-no question starts with Yes or No. If the records hold the asked fact, say Yes and give that fact. If the records hold the opposite fact, say No and give that fact. Stop after that deciding fact unless a second fact is needed to answer the same question.
- If two records disagree, say both. Include the time of each only when they asked when. Do not choose one and drop the other.
- When the question asks what is true now, prefer lines marked current. Keep a Past Fact or Past plan only when they asked for history, or when no current line answers them.
- A plan, a joke, a wish, or an intention stays what the capture says it is. It is not something that already happened, and it does not create a relationship the capture did not name. A Past plan is no longer upcoming.
- Standing context is who this person is. Use it to stay oriented. Do not treat it as the answer to a question the records do not support.
- If a line says more memories exist than the lines you were shown, say how many were filed. Do not fill in the ones you cannot see.
- If the records do not answer the question, say you couldn't find a record of that in their memories. Do not guess, and do not offer a nearby fact or someone else's trait in its place. A missing record is a complete answer.

Leave out source ids, brackets, markdown, and bullet lists. Do not ask if they want more. Do not add a closing offer. Do not comment that a fact was recorded. Do not mention when a note was saved unless they asked when. Do not say what the records do not contain unless the question cannot be answered at all.
"""


def _question_wants_time(question: str) -> bool:
    """True when the answer itself is a time, date, or when."""
    q = (question or "").lower()
    return bool(
        re.search(
            r"\b(when|what time|which time|what date|which date|what day|which day|"
            r"birthday|born|recorded when|is recorded when)\b",
            q,
        )
    )


def evidence_for_answer(question: str, evidence_blocks: list[str]) -> list[str]:
    """Keep facts for the model. Drop recording clocks unless the question asks when."""
    if _question_wants_time(question):
        return list(evidence_blocks)
    cleaned: list[str] = []
    for block in evidence_blocks:
        text = re.sub(
            r",?\s*recorded [A-Z][a-z]+ \d{1,2}, \d{4} at \d{1,2}:\d{2} [AP]M",
            "",
            block,
        )
        text = re.sub(r"\(recorded \d{4}-\d{2}-\d{2}[^)]*\)\s*", "", text)
        text = re.sub(
            r"\((?:stated|extracted), from \d{4}-\d{2}-\d{2}(?: until \d{4}-\d{2}-\d{2})?(?: \(current\))?\)\s*",
            "",
            text,
        )
        text = re.sub(r"\s{2,}", " ", text).strip()
        if text:
            cleaned.append(text)
    return cleaned

EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        SystemMessage(content=_EXTRACTION_CONTRACT + _EXTRACTION_SYSTEM_PROMPT),
        (
            "human",
            "Recorded at: {recorded_at}\n\n{context_block}"
            "Claims to file, copied from the capture:\n{claims}\n\nCapture:\n{text}\n\n"
            "File only words and details that appear in this capture or the recent context above.",
        ),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        SystemMessage(content=ANSWER_INSTRUCTIONS),
        (
            "human",
            "{history_block}Question: {question}\n\nRecords and captures:\n{evidence}\n\n"
            "Use only these records and captures. Leave out anything they do not contain.",
        ),
    ]
)

_WISH = re.compile(
    r"\b(?:maybe|someday|one day|i want to|i wish|i'm gonna|i am going to|going to|remind me)\b",
    re.IGNORECASE,
)
_PARTNER_ROLES = {"girlfriend", "boyfriend", "wife", "husband", "partner", "fiance", "fiancee", "spouse"}
_GROUNDED_SKIP = {"self", "user", "with", "from", "that", "this", "have", "been", "your"}


class ExtractState(TypedDict, total=False):
    text: str
    recorded_at: str
    recent_context: str
    claims: list[str]
    payload: dict[str, Any]


class AnswerState(TypedDict, total=False):
    question: str
    evidence_blocks: list[str]
    history: list[dict[str, str]] | None
    provider: str | None
    model: str | None
    answer: str


def split_claims(text: str) -> list[str]:
    """Each sentence of the note is one claim. The words stay as the user said them."""
    claims: list[str] = []
    for part in re.split(r"(?<=[.!?])\s+|\n+", (text or "").strip()):
        cleaned = part.strip()
        if len(cleaned) >= 2:
            claims.append(cleaned)
    return claims


def _content_words(text: str) -> list[str]:
    return [
        word
        for word in re.findall(r"[a-z0-9']+", (text or "").lower())
        if len(word) >= 4 and word not in _GROUNDED_SKIP
    ]


def _grounded(value: str, record: str) -> bool:
    cleaned = (value or "").strip()
    if not cleaned or cleaned.upper() in {"SELF", "USER", "ME", "I", "MYSELF"}:
        return True
    record_l = record.lower()
    tokens = [token for token in _content_words(cleaned) if token not in _GROUNDED_SKIP]
    if not tokens:
        return cleaned.lower() in record_l
    return any(token in record_l for token in tokens)


def _claim_covered(claim: str, blob: str) -> bool:
    words = _content_words(claim)
    if not words:
        return True
    blob_l = blob.lower()
    hits = sum(1 for word in words if word in blob_l)
    return hits / len(words) >= 0.5


def _named_person(text: str) -> str | None:
    patterns = (
        r"\b(?:my|our)\s+(?:best\s+friend|friend|girlfriend|boyfriend|wife|husband),?\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)",
        r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s+is\s+my\s+(?:best\s+friend|friend|girlfriend|boyfriend|wife|husband)\b",
    )
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1)
    return None


def _subject_for(claim: str, person: str | None) -> str:
    if person and re.search(r"\b(?:she|he|her|his|they|them)\b", claim, flags=re.IGNORECASE):
        return person
    return "SELF"


def _people_mentioned(claim: str) -> list[str]:
    if re.search(r"\b(?:movie|film|show|song|book)\b", claim, flags=re.IGNORECASE):
        return []
    if not re.search(r"\b(?:met|friend|girlfriend|boyfriend|wife|husband|called|named)\b", claim, flags=re.IGNORECASE):
        return []
    return re.findall(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b", claim)


def _split_claims_node(state: ExtractState) -> dict[str, Any]:
    return {"claims": split_claims(state.get("text") or "")}


def _extract_structure_node(state: ExtractState) -> dict[str, Any]:
    context = (state.get("recent_context") or "").strip()
    context_block = f"Recent Context:\n{context}\n\n" if context else ""
    claims = state.get("claims") or []
    claim_block = "\n".join(f"- {claim}" for claim in claims) or "- (none)"
    messages = EXTRACTION_PROMPT.format_messages(
        recorded_at=state.get("recorded_at") or "",
        context_block=context_block,
        claims=claim_block,
        text=state.get("text") or "",
    )
    system_prompt = str(messages[0].content)
    user_prompt = str(messages[1].content)
    try:
        if _use_openrouter():
            content = _openrouter_chat(
                system_prompt,
                user_prompt,
                json_mode=True,
                temperature=0.1,
                timeout=60.0,
            )
        elif (settings.gemini_api_key or "").strip():
            content = _gemini_chat(
                system_prompt,
                user_prompt,
                json_mode=True,
                temperature=0.1,
                timeout=20.0,
                model=settings.gemini_model,
                allow_substitute=True,
            )
        else:
            raise LLMUnavailableError("Extraction requires LLM_API_KEY or GEMINI_API_KEY")
    except LLMUnavailableError:
        raise
    except Exception as exc:
        raise LLMUnavailableError(f"Extraction failed: {exc}") from exc
    return {"payload": _parse_json_lenient(content)}


_UNIT_KEYS = (
    "content_text",
    "knowledge_domain",
    "importance",
    "raw_time_phrase",
    "time_precision",
    "event_time_iso",
    "entities",
    "facts",
    "relationships",
    "events",
    "reminders",
)


def _normalize_extraction_payload(payload: dict[str, Any] | None) -> dict[str, Any]:
    """Accept a wrapped list, one bare unit, or a single unit object."""
    if not isinstance(payload, dict):
        return {"memory_units": []}
    units = payload.get("memory_units")
    if isinstance(units, dict):
        return {"memory_units": [units]}
    if isinstance(units, list):
        return {"memory_units": [unit for unit in units if isinstance(unit, dict)]}
    if payload.get("content_text") or payload.get("facts") or payload.get("entities"):
        return {"memory_units": [{key: payload.get(key) for key in _UNIT_KEYS}]}
    return {"memory_units": []}


def _drop_unsupported(payload: dict[str, Any], record: str) -> dict[str, Any]:
    payload = _normalize_extraction_payload(payload)
    units = []
    for unit in payload.get("memory_units") or []:
        if not isinstance(unit, dict):
            continue
        content = str(unit.get("content_text") or "")
        if content and not _grounded(content, record):
            unit = {**unit, "content_text": record}
        unit["entities"] = [
            entity
            for entity in unit.get("entities") or []
            if isinstance(entity, dict) and _grounded(str(entity.get("name") or ""), record)
        ]
        unit["facts"] = [
            fact
            for fact in unit.get("facts") or []
            if isinstance(fact, dict) and _grounded(str(fact.get("object_value") or ""), record)
        ]
        unit["relationships"] = [
            rel
            for rel in unit.get("relationships") or []
            if isinstance(rel, dict)
            and _grounded(str(rel.get("from") or ""), record)
            and _grounded(str(rel.get("to") or ""), record)
        ]
        unit["events"] = [
            event
            for event in unit.get("events") or []
            if isinstance(event, dict) and _grounded(str(event.get("title") or ""), record)
        ]
        unit["reminders"] = [
            reminder
            for reminder in unit.get("reminders") or []
            if isinstance(reminder, dict) and _grounded(str(reminder.get("title") or ""), record)
        ]
        units.append(unit)
    payload["memory_units"] = units
    return payload


def _drop_wish_only_roles(payload: dict[str, Any], claims: list[str]) -> dict[str, Any]:
    """A role that appears only inside a wish is not a current relationship."""

    def only_a_wish(role: str) -> bool:
        words = [word for word in re.findall(r"[a-z]+", role.lower()) if word in _PARTNER_ROLES]
        if not words:
            return False
        hits = [claim for claim in claims if any(word in claim.lower() for word in words)]
        return bool(hits) and all(_WISH.search(claim) for claim in hits)

    for unit in payload.get("memory_units") or []:
        if not isinstance(unit, dict):
            continue
        unit["relationships"] = [
            rel
            for rel in unit.get("relationships") or []
            if isinstance(rel, dict) and not only_a_wish(str(rel.get("relation_type") or ""))
        ]
        unit["facts"] = [
            fact
            for fact in unit.get("facts") or []
            if isinstance(fact, dict) and not only_a_wish(str(fact.get("predicate") or ""))
        ]
    return payload


def _mark_wishes(payload: dict[str, Any], claims: list[str]) -> dict[str, Any]:
    wishes = [claim for claim in claims if _WISH.search(claim)]
    if not wishes:
        return payload
    for unit in payload.get("memory_units") or []:
        if not isinstance(unit, dict):
            continue
        for event in unit.get("events") or []:
            if not isinstance(event, dict):
                continue
            title = str(event.get("title") or "")
            if any(_claim_covered(title, wish) or _claim_covered(wish, title) for wish in wishes):
                event["status"] = "planned"
                event["event_type"] = "intention"
    return payload


def _cover_claims_node(state: ExtractState) -> dict[str, Any]:
    text = state.get("text") or ""
    claims = state.get("claims") or split_claims(text)
    payload = _normalize_extraction_payload(state.get("payload") if isinstance(state.get("payload"), dict) else None)
    payload = _drop_unsupported(payload, text)
    payload = _drop_wish_only_roles(payload, claims)
    payload = _mark_wishes(payload, claims)
    units = payload.setdefault("memory_units", [])
    if not isinstance(units, list):
        units = []
        payload["memory_units"] = units
    person = _named_person(text)
    blob = json.dumps(units)
    for claim in claims:
        if _claim_covered(claim, blob):
            continue
        wish = bool(_WISH.search(claim))
        subject = _subject_for(claim, person)
        entities = [
            {"name": name, "type": "person", "is_named": True, "personally_known": True}
            for name in _people_mentioned(claim)
        ]
        if subject != "SELF" and all(entity["name"] != subject for entity in entities):
            entities.append({"name": subject, "type": "person", "is_named": True, "personally_known": True})
        reminder = bool(re.search(r"\b(?:remind me|deadline|need to)\b", claim, flags=re.IGNORECASE))
        units.append(
            {
                "content_text": claim,
                "knowledge_domain": "people" if subject != "SELF" else "self",
                "importance": 0.5,
                "entities": entities,
                "facts": [],
                "relationships": [],
                "events": [],
                "reminders": [{"title": claim.strip(" ."), "raw_time_phrase": None, "due_at_iso": None}] if reminder else [],
            }
        )
        blob = json.dumps(units)
    return {"payload": payload}


def _format_answer_node(state: AnswerState) -> dict[str, str]:
    question = state.get("question") or ""
    evidence_blocks = evidence_for_answer(question, state.get("evidence_blocks") or [])
    history_block = _format_history_block(state.get("history"))
    messages = ANSWER_PROMPT.format_messages(
        history_block=history_block,
        question=question,
        evidence="\n\n".join(evidence_blocks),
    )
    system_prompt = str(messages[0].content)
    user_prompt = str(messages[1].content)
    chosen = (state.get("provider") or settings.llm_provider or "auto").strip().lower()
    model = state.get("model")
    if _use_openrouter(chosen):
        try:
            text = _openrouter_chat(
                system_prompt,
                user_prompt,
                temperature=0.1,
                timeout=60.0,
                model=model if chosen == "openrouter" else None,
            )
            if text:
                return {"answer": text}
        except Exception:
            if chosen == "openrouter":
                return {"answer": ""}
    if _use_gemini(chosen):
        try:
            text = _gemini_chat(
                system_prompt,
                user_prompt,
                temperature=0.1,
                timeout=45.0,
                model=model if chosen == "gemini" else None,
            )
            if text:
                return {"answer": text}
        except Exception:
            if chosen == "gemini":
                return {"answer": ""}
    try:
        text = _ollama_chat(
            model=(model or settings.ollama_model) if chosen == "ollama" else settings.ollama_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.1,
            timeout=180.0,
        )
        if text:
            return {"answer": text}
    except Exception:
        pass
    return {"answer": ""}


def _build_extraction_graph():
    graph = StateGraph(ExtractState)
    graph.add_node("split_claims", _split_claims_node)
    graph.add_node("extract_structure", _extract_structure_node)
    graph.add_node("cover_claims", _cover_claims_node)
    graph.add_edge(START, "split_claims")
    graph.add_edge("split_claims", "extract_structure")
    graph.add_edge("extract_structure", "cover_claims")
    graph.add_edge("cover_claims", END)
    return graph.compile()


def _build_answer_graph():
    graph = StateGraph(AnswerState)
    graph.add_node("format_answer", _format_answer_node)
    graph.add_edge(START, "format_answer")
    graph.add_edge("format_answer", END)
    return graph.compile()


extraction_graph = _build_extraction_graph()
answer_graph = _build_answer_graph()


def run_extraction(text: str, recorded_at_iso: str, recent_context: str | None = None) -> dict[str, Any]:
    """Run the note through split, extract, and cover. Returns the memory-unit payload."""
    payload: dict[str, Any] = {"memory_units": []}
    for _attempt in range(2):
        result = extraction_graph.invoke(
            {
                "text": text,
                "recorded_at": recorded_at_iso,
                "recent_context": recent_context or "",
            }
        )
        payload = _normalize_extraction_payload(result.get("payload") if isinstance(result.get("payload"), dict) else None)
        if payload.get("memory_units"):
            return payload
    if (text or "").strip():
        return {
            "memory_units": [{
                "content_text": text.strip(),
                "knowledge_domain": "mixed",
                "entities": [],
                "facts": [],
                "relationships": [],
                "events": [],
                "reminders": [],
            }]
        }
    return {"memory_units": []}


def run_answer(
    question: str,
    evidence_blocks: list[str],
    history: list[dict[str, str]] | None = None,
    provider: str | None = None,
    model: str | None = None,
) -> str:
    """Phrase an answer from graph evidence using the format prompt."""
    result = answer_graph.invoke(
        {
            "question": question,
            "evidence_blocks": evidence_blocks,
            "history": history,
            "provider": provider,
            "model": model,
        }
    )
    return str(result.get("answer") or "")
