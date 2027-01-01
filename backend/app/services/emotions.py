"""LLM tagging of the distinct Plutchik emotions inside one capture."""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.models import Source
from app.services.llm import (
    LLMUnavailableError,
    _gemini_chat,
    _openrouter_chat,
    _parse_json_lenient,
    _use_gemini,
    _use_openrouter,
)

PLUTCHIK_EMOTIONS = (
    "joy",
    "trust",
    "fear",
    "surprise",
    "sadness",
    "disgust",
    "anger",
    "anticipation",
)
_EMOTION_SET = set(PLUTCHIK_EMOTIONS)

_TAG_SYSTEM = """You tag the feelings that are actually present in one personal capture.

Use only these eight labels: joy, trust, fear, surprise, sadness, disgust, anger, anticipation.

A capture can hold several emotions, one emotion, or none. Tag each distinct feeling as its own item. Do not collapse the whole capture into one emotion when more than one feeling is there.

Copy a short excerpt from the capture for each tag. The excerpt must be words that appear in the capture. Do not invent a feeling the capture does not express. A plain list of facts with no feeling gets an empty list.

Return only JSON:
{"emotions":[{"emotion":"joy","excerpt":"words copied from the capture","experience":"short label for that moment"}]}
"""


def _source_text(source: Source) -> str:
    return (source.original_text or source.raw_text or source.transcript_text or source.title or "").strip()


def _grounded_excerpt(excerpt: str, record: str) -> bool:
    cleaned = (excerpt or "").strip()
    if not cleaned:
        return False
    return cleaned.lower() in record.lower()


def normalize_emotion_tags(raw: object, record: str) -> list[dict[str, str]]:
    """Keep only grounded Plutchik tags. Never invent a default emotion."""
    items: list[Any]
    if isinstance(raw, dict):
        items = list(raw.get("emotions") or [])
    elif isinstance(raw, list):
        items = raw
    else:
        items = []

    tags: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        emotion = str(item.get("emotion") or "").strip().lower()
        excerpt = str(item.get("excerpt") or "").strip()
        experience = str(item.get("experience") or "").strip()
        if emotion not in _EMOTION_SET:
            continue
        if not _grounded_excerpt(excerpt, record):
            continue
        key = (emotion, excerpt.lower())
        if key in seen:
            continue
        seen.add(key)
        tags.append(
            {
                "emotion": emotion,
                "excerpt": excerpt[:240],
                "experience": experience[:80],
            }
        )
        if len(tags) >= 12:
            break
    return tags


def tag_emotions_with_llm(text: str) -> list[dict[str, str]]:
    """Ask the configured model which Plutchik emotions this capture actually holds."""
    record = (text or "").strip()
    if not record:
        return []
    user_prompt = f"Capture:\n{record}\n\nTag only feelings this capture expresses."
    try:
        if _use_openrouter():
            content = _openrouter_chat(
                _TAG_SYSTEM,
                user_prompt,
                json_mode=True,
                temperature=0.1,
                timeout=45.0,
            )
        elif _use_gemini() or (settings.gemini_api_key or "").strip():
            content = _gemini_chat(
                _TAG_SYSTEM,
                user_prompt,
                json_mode=True,
                temperature=0.1,
                timeout=20.0,
                model=settings.gemini_model,
                allow_substitute=True,
            )
        else:
            raise LLMUnavailableError("Emotion tagging requires LLM_API_KEY or GEMINI_API_KEY")
        try:
            payload = json.loads(content)
        except Exception:
            payload = _parse_json_lenient(content)
    except LLMUnavailableError:
        raise
    except Exception as exc:
        raise LLMUnavailableError(f"Emotion tagging failed: {exc}") from exc
    return normalize_emotion_tags(payload, record)


def tag_source_emotions(db: Session, source: Source, *, force: bool = False) -> list[dict[str, str]]:
    """Tag one source and store the result. Existing tags stay unless force is set."""
    if source.emotion_tags is not None and not force:
        return list(source.emotion_tags or [])
    text = _source_text(source)
    tags = tag_emotions_with_llm(text) if text else []
    source.emotion_tags = tags
    db.add(source)
    return tags


def _stored_tags(raw: object) -> list[dict[str, Any]] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw, list):
        return None
    return [tag for tag in raw if isinstance(tag, dict)]


def tally_emotion_tags(sources: list[Source]) -> dict[str, Any]:
    counts = {emotion: 0 for emotion in PLUTCHIK_EMOTIONS}
    tagged = 0
    pending = 0
    for source in sources:
        tags = _stored_tags(source.emotion_tags)
        if tags is None:
            pending += 1
            continue
        tagged += 1
        for tag in tags:
            emotion = str(tag.get("emotion") or "")
            if emotion in counts:
                counts[emotion] += 1
    total = sum(counts.values())
    distinct = sum(1 for value in counts.values() if value > 0)
    return {
        "counts": counts,
        "total": total,
        "distinct": distinct,
        "tagged_memories": tagged,
        "pending_memories": pending,
    }


def backfill_emotion_tags(db: Session, user_id: str, limit: int = 8) -> int:
    """Tag extracted memories that still have no emotion list."""
    sources = db.scalars(
        select(Source)
        .where(
            Source.user_id == user_id,
            Source.deleted_at.is_(None),
            Source.superseded_by_id.is_(None),
            Source.emotion_tags.is_(None),
        )
        .order_by(Source.recorded_at.desc())
        .limit(limit)
    ).all()
    tagged = 0
    for source in sources:
        text = _source_text(source)
        if not text:
            source.emotion_tags = []
            tagged += 1
            continue
        try:
            tag_source_emotions(db, source, force=True)
            tagged += 1
        except LLMUnavailableError:
            break
    if tagged:
        db.commit()
    return tagged
