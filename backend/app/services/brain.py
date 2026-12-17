"""LangGraph pipelines for filing a note and phrasing an answer.

LangChain holds the prompts. LangGraph runs the steps. Each model call still
goes through the Gemini fallback list in llm.py.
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
    _parse_json_lenient,
    _use_gemini,
)

# What a note is allowed to contribute to the graph. The model files these,
# in the user's words, and the cover step keeps any sentence it skipped.
_EXTRACTION_CONTRACT = """File every claim listed in the user message. Accuracy matters more than a short summary.
What must come out of the note, each as its own fact, using the user's words:
- A person the user knows, and a role only when the note names that role.
- Enduring attributes: job, employer, height, birthday, personality, hometown, pet, and what someone is like.
- A movie, film, show, or book, including the title and who starred in it.
- A place, a reminder, or a deadline.
- A wish, a joke, or a plan. Mark it planned. It is not something that already happened, and it is not a current relationship.
Copy unusual words as written. Do not replace them with a more common word.
One concrete detail is one fact. Do not drop a detail because another detail in the same sentence was filed.
Do not invent a person, a date, a role, or an event the note does not state.

"""

ANSWER_INSTRUCTIONS = (
    "You are Mimo, the user's personal memory assistant. "
    "You are formatting an answer from the knowledge graph. The evidence lines are the facts that point at the user's recordings. "
    "CRITICAL PERSPECTIVE RULE: In the evidence, 'SELF', 'I', and 'my' refer to the USER, NOT to you (Mimo). "
    "Always address the user as 'you' / 'your' (e.g., 'You met Rahul', 'Your friend Manindra'). "
    "NEVER say 'I met...' or 'my friend...' when referring to the user's memories. "
    "Use Recent Conversation to resolve pronouns ('he', 'she', 'him', 'her', 'they') and follow-up clarifications (e.g. if the user previously asked 'what does he do?' and now replies with a name). "
    "FORMAT: "
    "(1) 'Who is X?' is one sentence: the name and the relationship or role. Do not add job, hometown, shop, or mood. "
    "(2) A specific question (birthday, where, what they fly, what time) is one sentence and nothing else. "
    "(3) 'Tell me about him/her' or 'what is she like?' uses only the facts about that person, in two sentences. "
    "Do not retell the recording. Do not mention food, greetings, mood, or other events that share a note unless the question asks about them. "
    "Never include raw source IDs, UUIDs, brackets, markdown, or technical metadata. "
    "Write one or two plain sentences. Do not ask if they want more, and do not say 'let me know'. "
    "If the user asks a specific detail about a known person (like their job/occupation) and that specific detail is not in the evidence, state clearly that it wasn't recorded without dumping unrelated trivia. "
    "If the user asks broadly about themselves (e.g. 'tell me about myself'), give a concise 2-3 sentence personality and profile summary (their character, core interests, and goals) rather than listing every individual task, chore, or transient event. "
    "If the evidence does not answer the question, simply say you couldn't find a record of it. "
    "Never add a personality, a value, or a feeling that is not written in the evidence. "
    "A fact stays with the subject named on that line. Do not give one person's job, place, or relationship to someone else, or to the user. "
    "Never invent a person, place, date, or event that is not in the evidence. "
    "Never merge two separate memories into one event. "
    "Never turn a plan, a joke, a wish, or an intention into something that already happened. "
    "Words like 'maybe', 'one day', or 'I want to' are not a current fact. "
    "'I might one day sing for my girlfriend' does not mean the user has a girlfriend now. "
    "If a year corridor says more memories exist than the lines you were shown, say how many were filed and do not fill the gaps."
)

EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        SystemMessage(content=_EXTRACTION_CONTRACT + _EXTRACTION_SYSTEM_PROMPT),
        (
            "human",
            "Recorded at: {recorded_at}\n\n{context_block}"
            "Claims to file, copied from the note:\n{claims}\n\nMemory text:\n{text}",
        ),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        SystemMessage(content=ANSWER_INSTRUCTIONS),
        ("human", "{history_block}Question: {question}\n\nRetrieved Evidence:\n{evidence}"),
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
    if not (settings.gemini_api_key or "").strip():
        raise LLMUnavailableError("Gemini extraction requires GEMINI_API_KEY")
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
    try:
        content = _gemini_chat(
            str(messages[0].content),
            str(messages[1].content),
            json_mode=True,
            temperature=0.1,
            timeout=90.0,
            model=settings.gemini_model,
            allow_substitute=True,
        )
    except Exception as exc:
        raise LLMUnavailableError(f"Gemini extraction failed: {exc}") from exc
    return {"payload": _parse_json_lenient(content)}


def _drop_unsupported(payload: dict[str, Any], record: str) -> dict[str, Any]:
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
    payload = state.get("payload") if isinstance(state.get("payload"), dict) else {"memory_units": []}
    payload = _drop_unsupported(payload, text)
    payload = _drop_wish_only_roles(payload, claims)
    payload = _mark_wishes(payload, claims)
    units = payload.setdefault("memory_units", [])
    if not isinstance(units, list):
        units = []
        payload["memory_units"] = units
    person = _named_person(text)
    blob = json.dumps(payload)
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
                "facts": [
                    {
                        "subject": subject,
                        "predicate": "intention" if wish else "detail",
                        "object_value": claim.strip(" ."),
                        "epistemic_status": "stated",
                        "confidence": 0.9,
                    }
                ],
                "relationships": [],
                "events": [
                    {
                        "title": claim.strip(" ."),
                        "event_type": "intention" if wish else "experience",
                        "status": "planned" if wish else "occurred",
                    }
                ],
                "reminders": [{"title": claim.strip(" ."), "raw_time_phrase": None, "due_at_iso": None}] if reminder else [],
            }
        )
        blob = json.dumps(payload)
    return {"payload": payload}


def _format_answer_node(state: AnswerState) -> dict[str, str]:
    question = state.get("question") or ""
    evidence_blocks = state.get("evidence_blocks") or []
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
    bullets = "Based on your recorded memories:\n" + "\n".join(f"- {block}" for block in evidence_blocks[:5])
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
                return {"answer": bullets}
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
    return {"answer": bullets}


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
    result = extraction_graph.invoke(
        {
            "text": text,
            "recorded_at": recorded_at_iso,
            "recent_context": recent_context or "",
        }
    )
    payload = result.get("payload")
    if not isinstance(payload, dict):
        return {"memory_units": []}
    payload.setdefault("memory_units", [])
    return payload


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
