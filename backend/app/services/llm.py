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


_EXTRACTION_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "memory_units": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "content_text": {"type": "STRING"},
                    "knowledge_domain": {"type": "STRING"},
                    "importance": {"type": "NUMBER"},
                    "raw_time_phrase": {"type": "STRING"},
                    "time_precision": {"type": "STRING"},
                    "event_time_iso": {"type": "STRING"},
                    "entities": {"type": "ARRAY", "items": {"type": "OBJECT"}},
                    "facts": {"type": "ARRAY", "items": {"type": "OBJECT"}},
                    "relationships": {"type": "ARRAY", "items": {"type": "OBJECT"}},
                    "events": {"type": "ARRAY", "items": {"type": "OBJECT"}},
                    "reminders": {"type": "ARRAY", "items": {"type": "OBJECT"}},
                },
            },
        }
    },
}


_EXTRACTION_SYSTEM_PROMPT = """Return only JSON in the shape below. The fields are the graph's storage shape. The words inside them come from the recording.

Predicates and relation types are open. Name each one from what the recording says. The entity and event labels below are examples of the field, not a list of allowed topics. When none of them fits, use a short label that does fit, or "other".

A preference the speaker states is a fact, with the thing they like or dislike copied as they said it. A reminder or deadline is an item in "reminders", with their time phrase kept. A plan is an event with status "planned".

JSON Schema:
{
  "memory_units": [
    {
      "content_text": "faithful segment of the recording, in the speaker's words",
      "knowledge_domain": "self | people | knowledge_experience | mixed",
      "importance": 0.5,
      "raw_time_phrase": "the speaker's own time phrase, or null",
      "time_precision": "exact | day | week | month | year | vague | future_plan",
      "event_time_iso": "ISO-8601 date or datetime when the recording gives one, else null",
      "entities": [
        {"name": "string", "type": "person | place | organization | skill | book | object | goal | concept | other", "is_named": true, "personally_known": true, "replaces_or_names": "earlier unnamed mention, or null"}
      ],
      "facts": [
        {"subject": "SELF or the name in the recording", "predicate": "snake_case_predicate", "object_value": "the speaker's words", "object_entity": "optional name or null", "epistemic_status": "stated", "confidence": 0.9}
      ],
      "relationships": [
        {"from": "entity name", "to": "entity name", "relation_type": "the role the recording names", "epistemic_status": "stated", "confidence": 0.9}
      ],
      "events": [
        {"title": "string", "event_type": "a short label for what happened or was planned", "status": "occurred | planned | uncertain", "location": "place name or null"}
      ],
      "reminders": [
        {"title": "the action the speaker wants remembered", "raw_time_phrase": "their time phrase or null", "due_at_iso": "ISO-8601 datetime or null"}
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


def _chosen_provider(provider: str | None = None) -> str:
    return (provider or settings.llm_provider or "auto").strip().lower()


def _openrouter_key() -> str:
    return (settings.openrouter_api_key or "").strip()


def _use_openrouter(provider: str | None = None) -> bool:
    chosen = _chosen_provider(provider)
    has_key = bool(_openrouter_key())
    if chosen in {"gemini", "ollama"}:
        return False
    if chosen in {"openrouter", "auto"}:
        return has_key
    return False


def _use_gemini(provider: str | None = None) -> bool:
    if _use_openrouter(provider):
        return False
    provider = _chosen_provider(provider)
    has_key = bool((settings.gemini_api_key or "").strip())
    if provider == "ollama":
        return False
    if provider in {"gemini", "auto"}:
        return has_key
    return False


def active_chat_model() -> str:
    """Model name recorded for the provider that will handle the next chat call."""
    if _use_openrouter():
        return (settings.openrouter_model or "qwen/qwen4-35b-a3b").strip()
    if _use_gemini():
        return (settings.gemini_model or "").strip()
    return (settings.ollama_model or "").strip()


# Models this key can call that still have free-tier quota, checked 17 Dec 2026.
# 3.8 Flash is first. A model that does not answer is skipped for the next one.
# Flash is about 20 requests a day. Flash Lite is about 500. Gemma is much higher.
_FREE_TIER_GEMINI_MODELS = (
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemma-4-31b-it",
    "gemma-4-26b-a4b-it",
    "gemini-4-hydrogen",
    "gemini-3.6-flash",
    "gemini-3-flash-preview",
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
    response_schema: dict[str, Any] | None = None,
) -> str:
    """Call Gemini REST API using the configured API key and model."""
    gen_config: dict[str, Any] = {"temperature": temperature}
    if json_mode:
        gen_config["responseMimeType"] = "application/json"
        gen_config["responseSchema"] = response_schema or _EXTRACTION_RESPONSE_SCHEMA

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


def _openrouter_message_text(data: dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if not choices:
        return ""
    message = (choices[0] or {}).get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(
            str(part.get("text") or "") if isinstance(part, dict) else str(part) for part in content
        )
    return str(content or "").strip()


def _openrouter_chat(
    system_prompt: str,
    user_prompt: str,
    *,
    json_mode: bool = False,
    temperature: float = 0.1,
    timeout: float = 45.0,
    model: str | None = None,
) -> str:
    """Call OpenRouter chat completions with the configured API key and model."""
    key = _openrouter_key()
    if not key:
        raise LLMUnavailableError("OpenRouter request requires LLM_API_KEY")
    chosen_model = (model or settings.openrouter_model or "qwen/qwen4-35b-a3b").strip()
    payload: dict[str, Any] = {
        "model": chosen_model,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    try:
        response = httpx.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://memorypalace.local",
                "X-Title": "Mimo",
            },
            json=payload,
            timeout=timeout,
        )
        response.raise_for_status()
    except Exception as exc:
        raise LLMUnavailableError(f"OpenRouter request failed: {exc}") from exc
    text = _openrouter_message_text(response.json())
    if not text:
        raise LLMUnavailableError("OpenRouter returned empty content")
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
    if not (settings.gemini_api_key or "").strip() or not image_bytes:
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


_EMBED_DIM = 768


def _fit_embedding(values: object) -> list[float] | None:
    """Keep a 768-d vector so SQLite vec search and stored memories stay comparable."""
    if not isinstance(values, list) or not values:
        return None
    try:
        vector = [float(item) for item in values]
    except (TypeError, ValueError):
        return None
    if len(vector) > _EMBED_DIM:
        vector = vector[:_EMBED_DIM]
    if len(vector) != _EMBED_DIM:
        return None
    return vector


def _openrouter_embed(text: str) -> list[float] | None:
    """Embed one note through OpenRouter at the palace's 768-d size."""
    key = _openrouter_key()
    if not key:
        return None
    model = (settings.openrouter_embed_model or "google/gemini-embedding-2").strip()
    try:
        response = httpx.post(
            "https://openrouter.ai/api/v1/embeddings",
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://memorypalace.local",
                "X-Title": "Mimo",
            },
            json={"model": model, "input": text, "dimensions": _EMBED_DIM},
            timeout=12.0,
        )
        response.raise_for_status()
        rows = response.json().get("data") or []
        values = (rows[0] or {}).get("embedding") if rows else None
        return _fit_embedding(values)
    except Exception:
        return None


def embed_text(text: str) -> list[float] | None:
    """Generate a dense embedding vector using OpenRouter, Gemini, or Ollama."""
    clean = (text or "").strip()
    if not clean:
        return None
    if _use_openrouter():
        return _openrouter_embed(clean)
    if _use_gemini():
        try:
            response = httpx.post(
                "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent",
                headers={"x-goog-api-key": settings.gemini_api_key.strip()},
                json={
                    "content": {"parts": [{"text": clean}]},
                    "outputDimensionality": 768,
                },
                timeout=6.0,
            )
            response.raise_for_status()
            values = (response.json().get("embedding") or {}).get("values")
            fitted = _fit_embedding(values)
            if fitted is not None:
                return fitted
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
        return _fit_embedding(response.json().get("embedding"))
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
        "You help this person capture, organize, and recall their memories. Those memories belong to them. "
        "This turn has no records and no captures attached. Reply in plain speech to a greeting or a remark about the last message. "
        "A greeting stays short. Do not retell their notes, and do not answer a question about their life, people, places, or past from general knowledge. "
        "Do not add a name, a plan, or a feeling that is not already in the conversation."
    )
    chosen = (provider or settings.llm_provider or "auto").strip().lower()
    try:
        if _use_openrouter(chosen):
            text = _openrouter_chat(
                system_prompt,
                user_prompt,
                temperature=0.4,
                timeout=45.0,
                model=model if chosen == "openrouter" else None,
            )
        elif _use_gemini(chosen):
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
