"""Local Ollama LLM & Embedding client with strict JSON extraction contracts."""

import base64
from datetime import datetime
import inspect
import json
import math
import re
from typing import Any

import httpx

from app.config import settings


class LLMUnavailableError(RuntimeError):
    """Raised when the local Ollama server is unreachable or returns an error."""


_EXTRACTION_SYSTEM_PROMPT = """You are the Memory Palace structured extraction engine.
Extract structured memory units from the user's raw text or transcript.
Rules:
1. Return ONLY valid JSON matching the schema below.
2. Distinguish completed events (status: "occurred") from future plans/intentions (status: "planned").
3. Person profiles accept only what the user explicitly said. Set epistemic_status to "stated". Do not emit inferred, uncertain, or guessed profile facts or relationships.
4. Use "SELF" as the entity name when the user refers to themselves ("I", "my", "me").
5. ONLY use `"type": "person"` for people the user personally knows or has directly met/interacted with (e.g., friends, family the user knows, colleagues, or someone the user directly met). If a person is ONLY mentioned indirectly through someone else (e.g., "Apparao's son Rohit", "Hemanth's girlfriend", "Rahul's cousin") and the user has NOT met or known them personally, do NOT emit them as `"type": "person"` — instead, record them as a fact on the known person's profile (e.g. subject: "Apparao", predicate: "son", object_value: "Rohit") or use `"type": "concept"` with `"personally_known": false`. Keep unnamed people distinct (e.g., name: "Rahul's cousin", is_named: false).
6. Never classify vehicles, gadgets, electronics, or items (e.g. "Royal Enfield bike", "MacBook", "iPad", "mouse", "phone") as "person" — always use "object".
7. Book/movie/song authors or public figures mentioned only as the creator of a work (e.g. "Can't Hurt Me by David Goggins") are NOT people the user knows — use type "author" (never "person").
8. Person Profile Purity: For any person's "facts", ONLY extract enduring personal profile attributes about THAT person (personality traits, occupation/role, hometown/origin, birthday, core interests/likes, and key close family/relationship like `has_son: Rohit`). NEVER extract one-off conversational trivia, third-party tuition/fee/cost/price amounts (e.g. "around 8 lakhs"), or transient opinions/advice as profile facts on a person — keep those only in `content_text` so Q&A can still recall them. Never emit redundant or overlapping facts for the same detail, never use booleans ("true", "false", "yes", "no") as object_value, and never emit generic filler traits like "great" or "good".
9. In "relationships", use a role only when the user named that role (friend, best friend, cousin, grandma, colleague, brother, sister, partner). Meeting, speaking to, visiting, or mentioning someone is not a role. Put those in "events".
10. Distinguish a person's permanent hometown ("hometown" / "origin_location") from a place they temporarily traveled or visited from ("visited_from" / "traveled_from"). NEVER use "hometown", "origin_location", or "from" for a city someone merely came/traveled/visited from (e.g. "he came from Vijayanagaram" -> use "visited_from", NEVER "origin_location" or "hometown").
11. Never invent facts, dates, or relationships not present in the text, and never emit placeholder values like "unknown_type" or bare timeframes ("1 to 5 years") as goals.
12. Likes & Dislikes: Whenever the user mentions favorite foods, hobbies, interests, or things they enjoy or dislike, emit `subject: "SELF", predicate: "likes"` or `"dislikes"` (e.g. `likes: "cheese maggi"`, `likes: "learning guitar"`, `dislikes: "unsolicited career advice"`).
13. Reminders & Deadlines: Emit a concise item in `"reminders"` whenever the user states a reminder, deadline, or time-bound intention (`"remind me to..."`, `"application deadline..."`, `"need to wish X on Jan 3"`, `"need to complete ... by tomorrow"`).
14. Connections: Emit a relationship only when the recording itself names the role. Do not turn a mention, a meeting, or concern for someone into "friend", "acquaintance", or "family".
15. Use the provided Recent Context to recognize when the user is naming or updating an earlier generic/unnamed mention (e.g. earlier memory mentioned "uncle" or "random uncle", and now the user says "that uncle's name is Apparao"). When an entity gives the real name for an earlier generic entity in Recent Context, include `"replaces_or_names": "<earlier generic name>"` on that entity.

JSON Schema:
{
  "memory_units": [
    {
      "content_text": "concise faithful segment of the memory",
      "knowledge_domain": "self | people | knowledge_experience | mixed",
      "importance": 0.5,
      "raw_time_phrase": "optional original time phrase like 'next week' or 'in 2022'",
      "time_precision": "exact | day | week | month | year | vague | future_plan",
      "event_time_iso": "optional ISO-8601 date/datetime if known, else null",
      "entities": [
        {"name": "string", "type": "person | place | organization | skill | book | object | goal | concept | other", "is_named": true, "personally_known": true, "replaces_or_names": "optional earlier generic entity name or null"}
      ],
      "facts": [
        {"subject": "SELF or entity name", "predicate": "snake_case_predicate", "object_value": "string", "object_entity": "optional entity name or null", "epistemic_status": "stated | inferred | uncertain", "confidence": 0.9}
      ],
      "relationships": [
        {"from": "entity name", "to": "entity name", "relation_type": "snake_case_relation", "epistemic_status": "stated | inferred | uncertain", "confidence": 0.9}
      ],
      "events": [
        {"title": "string", "event_type": "meeting | trip | tournament | milestone | reflection | intention | experience", "status": "occurred | planned | uncertain", "location": "optional place name or null"}
      ],
      "reminders": [
        {"title": "short action to remind user about", "raw_time_phrase": "optional time phrase or null", "due_at_iso": "optional ISO-8601 datetime or null"}
      ]
    }
  ]
}"""


def _parse_json_lenient(raw: str) -> dict[str, Any]:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Remove trailing commas before } or ] produced by local models
        repaired = re.sub(r",\s*([}\]])", r"\1", cleaned)
        return json.loads(repaired)


def call_accepting(fn, *args, **kwargs):
    """Call fn with only the keyword arguments its signature accepts.

    Graph code stays the same for every model. Tests and older callers can keep
    a shorter signature without the user's model choice leaking into them.
    """
    target = getattr(fn, "side_effect", None)
    if not callable(target):
        target = fn
    try:
        accepted = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return fn(*args, **kwargs)
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in accepted.values()):
        return fn(*args, **kwargs)
    return fn(*args, **{key: value for key, value in kwargs.items() if key in accepted})


def _use_gemini(provider: str | None = None) -> bool:
    provider = (provider or settings.llm_provider or "auto").strip().lower()
    has_key = bool((settings.gemini_api_key or "").strip())
    if provider == "ollama":
        return False
    if provider in {"gemini", "auto"}:
        return has_key
    return False


# Free-tier order, strongest first. Flash models are 20 requests a day.
# Flash-Lite models are 500 a day, so they are the fallback once Flash is used up.
# Limits are per project and reset at midnight Pacific. Read October–December 2026.
_FREE_TIER_GEMINI_MODELS = (
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3-flash-preview",
    "gemini-2.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-2.5-flash-lite",
)


def _models_to_try(chosen_model: str, allow_substitute: bool) -> list[str]:
    models = [chosen_model]
    if not allow_substitute:
        return models
    for name in _FREE_TIER_GEMINI_MODELS:
        if name not in models:
            models.append(name)
    return models


def _gemini_chat(
    system_prompt: str,
    user_prompt: str,
    *,
    json_mode: bool = False,
    temperature: float = 0.1,
    timeout: float = 45.0,
    model: str | None = None,
    allow_substitute: bool = True,
) -> str:
    """Call Gemini REST API using the configured API key and model."""
    gen_config: dict[str, Any] = {"temperature": temperature}
    if json_mode:
        gen_config["responseMimeType"] = "application/json"

    chosen_model = (model or settings.gemini_model).strip()
    models_to_try = _models_to_try(chosen_model, allow_substitute)

    response = None
    last_error: Exception | None = None
    for model_name in models_to_try:
        try:
            response = httpx.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent",
                headers={"x-goog-api-key": settings.gemini_api_key.strip()},
                json={
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                    "generationConfig": gen_config,
                },
                timeout=timeout,
            )
        except httpx.TransportError as exc:
            last_error = exc
            continue
        if response.status_code in {404, 429, 500, 503} and model_name != models_to_try[-1]:
            last_error = httpx.HTTPStatusError(
                f"{response.status_code} from {model_name}",
                request=response.request,
                response=response,
            )
            continue
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            last_error = exc
            response = None
            continue
        break
    if response is None:
        raise LLMUnavailableError(f"Gemini request failed: {last_error}")
    data = response.json()
    candidates = data.get("candidates") or []
    if not candidates:
        raise LLMUnavailableError("Gemini returned no candidates")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    text = "".join(str(p.get("text") or "") for p in parts).strip()
    if not text:
        raise LLMUnavailableError("Gemini returned empty content")
    return text


def _ollama_chat(
    *,
    model: str,
    system_prompt: str,
    user_prompt: str,
    json_mode: bool = False,
    temperature: float = 0.1,
    timeout: float = 180.0,
) -> str:
    payload: dict[str, Any] = {
        "model": model,
        "think": False,
        "stream": False,
        "options": {"temperature": temperature},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if json_mode:
        payload["format"] = "json"
    response = httpx.post(
        f"{settings.ollama_base_url}/api/chat",
        json=payload,
        timeout=timeout,
    )
    response.raise_for_status()
    msg = response.json()["message"]
    return str(msg.get("content") or msg.get("thinking") or "").strip()


def extract_structured_memory(
    text: str,
    recorded_at_iso: str,
    recent_context: str | None = None,
    provider: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Extract structured memory units with Gemini only. A local model is not a fallback."""
    context_block = f"Recent Context:\n{recent_context.strip()}\n\n" if recent_context and recent_context.strip() else ""
    user_prompt = f"Recorded at: {recorded_at_iso}\n\n{context_block}Memory text:\n{text}"
    if not (settings.gemini_api_key or "").strip():
        raise LLMUnavailableError("Gemini extraction requires GEMINI_API_KEY")
    try:
        content = _gemini_chat(
            _EXTRACTION_SYSTEM_PROMPT,
            user_prompt,
            json_mode=True,
            temperature=0.1,
            timeout=90.0,
            model=settings.gemini_model,
            allow_substitute=True,
        )
        return _parse_json_lenient(content)
    except Exception as exc:
        raise LLMUnavailableError(f"Gemini extraction failed: {exc}") from exc


def extract_memory_from_photo(
    image_bytes: bytes,
    caption: str | None,
    recorded_at_iso: str,
    mime_type: str = "image/jpeg",
) -> dict[str, Any] | None:
    """Extract structured memory units from an attached photo using Gemini Vision."""
    if not _use_gemini() or not image_bytes:
        return None
    b64 = base64.b64encode(image_bytes).decode("ascii")
    caption_hint = f" Associated memory text: {caption.strip()}" if caption and caption.strip() else ""
    prompt_text = (
        f"Recorded at: {recorded_at_iso}.{caption_hint}\n\n"
        "Analyze this photo attached to the user's memory. Extract any visible notes, book titles, "
        "objects, places, receipts, or people into the structured JSON schema."
    )
    models_to_try = [settings.gemini_model]
    if settings.gemini_model != "gemini-flash-lite-latest":
        models_to_try.append("gemini-flash-lite-latest")
    for model_name in models_to_try:
        try:
            response = httpx.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent",
                headers={"x-goog-api-key": settings.gemini_api_key.strip()},
                json={
                    "systemInstruction": {"parts": [{"text": _EXTRACTION_SYSTEM_PROMPT}]},
                    "contents": [
                        {
                            "role": "user",
                            "parts": [
                                {"text": prompt_text},
                                {"inlineData": {"mimeType": mime_type or "image/jpeg", "data": b64}},
                            ],
                        }
                    ],
                    "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
                },
                timeout=60.0,
            )
            if response.status_code in {404, 429, 503} and model_name != models_to_try[-1]:
                continue
            response.raise_for_status()
            candidates = response.json().get("candidates") or []
            parts = (candidates[0].get("content") or {}).get("parts") or [] if candidates else []
            text = "".join(str(p.get("text") or "") for p in parts).strip()
            if text:
                return _parse_json_lenient(text)
        except Exception:
            continue
    return None


def embed_text(text: str) -> list[float] | None:
    """Generate a dense embedding vector using Gemini (when configured) or Ollama."""
    clean = (text or "").strip()
    if not clean:
        return None
    if _use_gemini():
        try:
            response = httpx.post(
                "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent",
                headers={"x-goog-api-key": settings.gemini_api_key.strip()},
                json={"content": {"parts": [{"text": clean}]}},
                timeout=6.0,
            )
            response.raise_for_status()
            values = (response.json().get("embedding") or {}).get("values")
            if isinstance(values, list) and values:
                return values
        except Exception:
            if (settings.llm_provider or "auto").strip().lower() == "gemini":
                return None
    try:
        response = httpx.post(
            f"{settings.ollama_base_url}/api/embeddings",
            json={"model": settings.ollama_embed_model, "prompt": clean},
            timeout=2.0,
        )
        response.raise_for_status()
        embedding = response.json().get("embedding")
        return embedding if isinstance(embedding, list) else None
    except Exception:
        return None


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _format_history_block(history: list[dict[str, str]] | None) -> str:
    if not history:
        return ""
    lines = []
    for turn in history[-6:]:
        role = "User" if turn.get("role") == "user" else "Mimo"
        text = str(turn.get("text") or "").strip()
        if text:
            lines.append(f"{role}: {text}")
    return ("Recent Conversation:\n" + "\n".join(lines) + "\n\n") if lines else ""


def synthesize_grounded_answer(
    question: str,
    evidence_blocks: list[str],
    history: list[dict[str, str]] | None = None,
    provider: str | None = None,
    model: str | None = None,
) -> str:
    """Synthesize a natural-language answer strictly from retrieved evidence blocks."""
    joined_evidence = "\n\n".join(evidence_blocks)
    history_block = _format_history_block(history)
    system_prompt = (
        "You are Mimo, the user's personal memory assistant. "
        "CRITICAL PERSPECTIVE RULE: In the evidence, 'SELF', 'I', and 'my' refer to the USER, NOT to you (Mimo). "
        "Always address the user as 'you' / 'your' (e.g., 'You met Rahul', 'Your friend Manindra'). "
        "NEVER say 'I met...' or 'my friend...' when referring to the user's memories. "
        "Use Recent Conversation to resolve pronouns ('he', 'she', 'him', 'her', 'they') and follow-up clarifications (e.g. if the user previously asked 'what does he do?' and now replies with a name). "
        "CONCISENESS & RELEVANCE RULE: Never dump all facts at once. Match the scope of the user's question: "
        "(1) If the user just types a name (e.g. 'mani') or asks 'who is X?' / 'do I know X?', give a brief 1-sentence answer (who they are / your relationship + 1 key highlight at most), and optionally offer to share more if they want. "
        "(2) If the user asks a specific question (e.g. 'when is his birthday?', 'where is he from?'), answer ONLY that question directly in 1 sentence — do not add unasked facts. "
        "(3) Only share full details when the user explicitly asks for everything or more details ('tell me more', 'in detail', 'what else'). "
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
    user_prompt = f"{history_block}Question: {question}\n\nRetrieved Evidence:\n{joined_evidence}"
    chosen = (provider or settings.llm_provider or "auto").strip().lower()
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
                return text
        except Exception:
            if chosen == "gemini":
                return "Based on your recorded memories:\n" + "\n".join(f"- {block}" for block in evidence_blocks[:5])
    try:
        text = _ollama_chat(
            model=(model or settings.ollama_model) if chosen == "ollama" else settings.ollama_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.1,
            timeout=180.0,
        )
        if text:
            return text
        return "Based on your recorded memories:\n" + "\n".join(f"- {block}" for block in evidence_blocks[:5])
    except Exception:
        # Deterministic grounded fallback when LLM is offline
        return "Based on your recorded memories:\n" + "\n".join(f"- {block}" for block in evidence_blocks[:5])


def reply_conversational(
    question: str,
    user_name: str | None = None,
    history: list[dict[str, str]] | None = None,
    provider: str | None = None,
    model: str | None = None,
) -> str:
    """Let the LLM respond naturally to casual chat and routine questions without inventing any memories."""
    name_hint = f"The user's name is {user_name}." if user_name else ""
    now = datetime.now().astimezone()
    time_hint = f"Current local date and time: {now.strftime('%A, %B %d, %Y at %I:%M %p').lstrip('0')}."
    history_block = _format_history_block(history)
    user_prompt = f"{history_block}{question}" if history_block else question
    system_prompt = (
        "You are Mimo, the user's calm and friendly personal memory assistant. "
        f"{name_hint} {time_hint} "
        "You help the user capture, organize, and recall THEIR memories — those memories belong to the user, not to you. "
        "Reply naturally, helpfully, and concisely (1-2 sentences) to casual greetings, routine everyday questions, or general chat. "
        "If the user is reacting to the last message, answer that reaction in one sentence. Do not retell their notes. "
        "Never add a name, a tool, a plan, or a feeling that is not already in the conversation. "
        "Never claim the user's friends, places, or experiences as your own, and never invent any memories."
    )
    chosen = (provider or settings.llm_provider or "auto").strip().lower()
    try:
        if _use_gemini(chosen):
            text = _gemini_chat(
                system_prompt,
                user_prompt,
                temperature=0.4,
                timeout=30.0,
                model=model if chosen == "gemini" else None,
            )
        else:
            text = _ollama_chat(
                model=(model or settings.ollama_model) if chosen == "ollama" else settings.ollama_model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.4,
                timeout=60.0,
            )
        if text:
            return text
    except Exception:
        pass
    who = f" {user_name}" if user_name else ""
    return f"Hey{who}! I'm here whenever you want to talk or recall something from your memories."
