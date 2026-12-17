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
    """Extract structured memory units with the LangGraph extraction pipeline.

    Gemini is the only model. A local model is not a fallback. provider and model
    are accepted so older callers keep working; extraction always walks the free-tier list.
    """
    del provider, model
    from app.services.brain import run_extraction

    return run_extraction(text, recorded_at_iso, recent_context)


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
                    "systemInstruction": {"parts": [{"text": _extraction_prompt()}]},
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


def _extraction_prompt() -> str:
    from app.services.brain import EXTRACTION_PROMPT

    return str(EXTRACTION_PROMPT.format_messages(recorded_at="", context_block="", claims="", text="")[0].content)


def synthesize_grounded_answer(
    question: str,
    evidence_blocks: list[str],
    history: list[dict[str, str]] | None = None,
    provider: str | None = None,
    model: str | None = None,
) -> str:
    """Phrase an answer from graph evidence with the LangGraph answer pipeline."""
    from app.services.brain import run_answer

    return run_answer(question, evidence_blocks, history, provider, model)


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
