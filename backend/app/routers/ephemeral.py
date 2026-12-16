"""Stateless, zero-retention compute endpoints for User-Storage-First mode.

Audio and text are processed ephemerally in memory / temp files and immediately
discarded—nothing is persisted to the server database or disk vault.
"""

from pathlib import Path
import tempfile
from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile, status
import httpx
from pydantic import BaseModel, Field

from app.config import settings
from app.services.llm import LLMUnavailableError, embed_text, extract_structured_memory, synthesize_grounded_answer
from app.services.transcription import WhisperUnavailableError, transcribe_audio_file

router = APIRouter(prefix="/api/v1/ephemeral", tags=["ephemeral"])


class EphemeralExtractRequest(BaseModel):
    """Stateless extraction request sent from user-owned storage."""

    text: str = Field(..., min_length=1)
    recorded_at_iso: str = Field(..., min_length=1)
    include_embedding: bool = True


class EphemeralFrameRequest(BaseModel):
    """Stateless answer-framing request over client-retrieved evidence."""

    question: str = Field(..., min_length=1, max_length=1000)
    evidence_blocks: list[str] = Field(..., min_length=1)


class EphemeralTranslateRequest(BaseModel):
    """Stateless live translation request using local Ollama."""

    text: str = Field(..., min_length=1, max_length=2000)
    target_language: str = Field(default="English", min_length=2, max_length=40)


@router.post("/transcribe")
async def ephemeral_transcribe(file: UploadFile = File(...)) -> dict[str, Any]:
    """Transcribe audio ephemerally and immediately purge the temporary file."""
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Audio file is empty")

    suffix = Path(file.filename or "audio.m4a").suffix or ".m4a"
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / f"ephemeral{suffix}"
        tmp_path.write_bytes(audio_bytes)
        try:
            result = transcribe_audio_file(tmp_path)
        except WhisperUnavailableError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
        finally:
            if tmp_path.exists():
                tmp_path.write_bytes(b"\x00" * len(audio_bytes))
                tmp_path.unlink()

    return {
        "text": result.text,
        "segments": result.segments,
        "model_name": result.model_name,
        "duration_ms": result.duration_ms,
        "retained_on_server": False,
    }


@router.post("/extract")
def ephemeral_extract(payload: EphemeralExtractRequest) -> dict[str, Any]:
    """Extract structured memory units ephemerally without storing anything on the server."""
    try:
        extracted = extract_structured_memory(payload.text, payload.recorded_at_iso)
    except LLMUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    if payload.include_embedding:
        for unit in extracted.get("memory_units") or []:
            content = (unit.get("content_text") or payload.text).strip()
            unit["embedding"] = embed_text(content)

    return {
        **extracted,
        "retained_on_server": False,
    }


@router.post("/frame")
def ephemeral_frame_answer(payload: EphemeralFrameRequest) -> dict[str, Any]:
    """Frame an answer strictly from client-supplied evidence without storing any query."""
    answer = synthesize_grounded_answer(payload.question, payload.evidence_blocks)
    return {
        "answer": answer,
        "retained_on_server": False,
    }


@router.post("/translate")
def ephemeral_translate(payload: EphemeralTranslateRequest) -> dict[str, Any]:
    """Translate live spoken text ephemerally via local Ollama without storing anything."""
    try:
        res = httpx.post(
            f"{settings.ollama_base_url}/api/chat",
            json={
                "model": settings.ollama_model,
                "stream": False,
                "options": {"temperature": 0.1},
                "messages": [
                    {
                        "role": "system",
                        "content": f"Translate the user's text into {payload.target_language}. Return ONLY the translation, nothing else.",
                    },
                    {"role": "user", "content": payload.text},
                ],
            },
            timeout=15.0,
        )
        res.raise_for_status()
        translated = str(res.json()["message"]["content"]).strip()
    except Exception:
        translated = payload.text

    return {
        "translated_text": translated,
        "target_language": payload.target_language,
        "retained_on_server": False,
    }
