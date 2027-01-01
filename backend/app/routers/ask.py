"""Grounded natural-language Q&A endpoints ('Ask AI' via text or 'Hey Mimo' voice)."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import tempfile
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.database import get_db, fts_upsert_source
from app.deps import get_current_user_id
from app.models import Source
from app.schemas import AskRequest, AskResponse, ChatTurn, TextMemoryCreate
from app.services.extraction import extract_source_knowledge
from app.services.ingestion import create_text_memory, ensure_default_user
from app.services.storage import compute_sha256
from app.services.learning import absorb_record, parse_statements, statement_reply
from app.services.llm import LLMUnavailableError
from app.services.retrieval import answer_question
from app.services.transcription import WhisperUnavailableError, transcribe_audio_file

router = APIRouter(prefix="/api/v1/ask", tags=["ask"])

_WAKE_PHRASE_RE = re.compile(r"^\s*(?:hey\s+mimo|ok\s+mimo|mimo)[,:\s]+", re.IGNORECASE)


def _store_chat_turn(db: Session, user_id: str, text: str) -> None:
    """Append the user question as a chat episode without Cognify extraction."""
    cleaned = (text or "").strip()
    if len(cleaned) < 2:
        return
    ensure_default_user(db, user_id)
    source = Source(
        id=str(uuid4()),
        user_id=user_id,
        client_id=f"ask-chat-{uuid4()}",
        source_type="chat",
        original_text=cleaned,
        raw_text=cleaned,
        content_hash=compute_sha256(cleaned.encode("utf-8")),
        recorded_at=datetime.now(timezone.utc),
        processing_status="extracted",
    )
    db.add(source)
    db.commit()
    fts_upsert_source(db, source.id, user_id, source.title, source.original_text, source.transcript_text)
    db.commit()


def _strip_wake_phrase(text: str) -> str:
    cleaned = _WAKE_PHRASE_RE.sub("", text).strip()
    return cleaned or text.strip()


_NOTE_CAPTURE_RE = re.compile(
    r"^\s*(?:please\s+)?(?:note\s+(?:this|that)|take\s+a\s+note|remember\s+(?:this|that)|save\s+(?:this|that)(?:\s+(?:memory|note))?|capture\s+(?:this|that)|log\s+(?:this|that)|add\s+(?:a\s+)?(?:note|memory))\s*[:,\-]?\s+(.+)$",
    re.IGNORECASE,
)
_REMIND_CAPTURE_RE = re.compile(
    r"^\s*(?:please\s+)?(?:remind\s+me\s+(?:to\s+)?|(?:set|add)\s+(?:a\s+)?reminder\s*(?:to|for)?\s*[:,\-]?\s*)(.+)$",
    re.IGNORECASE,
)


_STANDALONE_CAPTURE_RE = re.compile(
    r"^\s*(?:please\s+)?(?:note\s+(?:this|that|it)|remember\s+(?:this|that|it)|save\s+(?:this|that|it)|capture\s+(?:this|that|it)|yes[,\s]+note\s+(?:that|it))\s*[.!]*\s*$",
    re.IGNORECASE,
)


def _resolve_capture_subject_hint(history: list[ChatTurn] | None) -> str | None:
    """Find the most recent person/subject mentioned in conversation history for pronoun clarity."""
    if not history:
        return None
    for turn in reversed(history[-6:]):
        # Look for capitalized names in recent Mimo/user turns (excluding 'Mimo', 'I', 'You', 'Yes', etc.)
        skip = {"I", "You", "Your", "Mimo", "Yes", "No", "Got", "It", "She", "He", "They", "That", "This"}
        names = [m for m in re.findall(r"\b([A-Z][a-z]{2,})\b", turn.text) if m not in skip]
        if names:
            return names[-1]
    return None


def _remember_statement(db: Session, user_id: str, text: str) -> AskResponse | None:
    """A plain fact, such as a nickname, is saved and written onto that person."""
    if not parse_statements(text):
        return None
    source = create_text_memory(
        db,
        user_id,
        TextMemoryCreate(
            client_id=f"ask-statement-{uuid4()}",
            raw_text=text.strip().rstrip("?").strip(),
            recorded_at=datetime.now(timezone.utc),
        ),
    )
    statements = absorb_record(db, user_id, source.raw_text or "", source.id)
    db.commit()
    reply = statement_reply(statements)
    if not reply:
        return None
    return AskResponse(answer=reply, status="answered", citations=[])


def _maybe_capture_from_ask(
    db: Session,
    user_id: str,
    cleaned_text: str,
    history: list[ChatTurn] | None = None,
) -> AskResponse | None:
    """If the user says 'note this ...', 'note that', or 'remind me ...' in Ask Mimo, capture & extract it."""
    stripped = cleaned_text.strip()
    if not stripped or stripped.endswith("?"):
        return None

    is_reminder = False
    note_match = _NOTE_CAPTURE_RE.match(stripped)
    remind_match = _REMIND_CAPTURE_RE.match(stripped) if not note_match else None
    if note_match:
        capture_text = note_match.group(1).strip()
    elif remind_match:
        is_reminder = True
        capture_text = stripped
    elif _STANDALONE_CAPTURE_RE.match(stripped) and history:
        # Grab the most recent user statement before "note that"
        prev_user = next(
            (
                t.text.strip()
                for t in reversed(history[-4:])
                if t.role == "user"
                and t.text.strip()
                and not t.text.strip().endswith("?")
                and not _STANDALONE_CAPTURE_RE.match(t.text.strip())
            ),
            None,
        )
        if not prev_user:
            return None
        capture_text = prev_user
    else:
        return None

    if len(capture_text) < 2:
        return None

    # If the captured text uses a pronoun ("she", "he", "her", "him", "his"), attach subject hint from chat history
    if not is_reminder and re.search(r"\b(she|he|her|him|his|they|their)\b", capture_text.lower()):
        subj_hint = _resolve_capture_subject_hint(history)
        if subj_hint and subj_hint.lower() not in capture_text.lower():
            capture_text = f"{subj_hint}: {capture_text}"

    source = create_text_memory(
        db,
        user_id,
        TextMemoryCreate(
            client_id=f"ask-capture-{uuid4()}",
            raw_text=capture_text,
            recorded_at=datetime.now(timezone.utc),
        ),
    )
    try:
        extract_source_knowledge(db, source)
    except LLMUnavailableError:
        pass

    if is_reminder and remind_match:
        phrase = remind_match.group(1).strip()
        return AskResponse(
            answer=f"Got it — I've saved that reminder: \"{phrase}\"",
            status="answered",
            citations=[],
        )
    return AskResponse(
        answer="Got it — I've noted that in your memories.",
        status="answered",
        citations=[],
    )


@router.post("", response_model=AskResponse)
def ask_memory_palace(
    payload: AskRequest,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> AskResponse:
    """Answer a natural-language question grounded strictly in stored memories."""
    cleaned_question = _strip_wake_phrase(payload.question)
    captured = _maybe_capture_from_ask(db, user_id, cleaned_question, history=payload.history)
    if captured is not None:
        return captured
    remembered = _remember_statement(db, user_id, cleaned_question)
    if remembered is not None:
        return remembered
    _store_chat_turn(db, user_id, cleaned_question)
    return answer_question(
        db=db,
        user_id=user_id,
        question=cleaned_question,
        clarify_entity_id=payload.clarify_entity_id,
        history=payload.history,
    )


@router.post("/voice", response_model=AskResponse)
async def ask_memory_palace_by_voice(
    file: UploadFile = File(...),
    clarify_entity_id: str | None = Form(default=None),
    history_json: str | None = Form(default=None),
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> AskResponse:
    """Ephemerally transcribe a spoken 'Hey Mimo ...' question and answer from stored memories."""
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Audio file is empty")

    suffix = Path(file.filename or "question.m4a").suffix or ".m4a"
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / f"ask{suffix}"
        tmp_path.write_bytes(audio_bytes)
        try:
            asr = transcribe_audio_file(tmp_path)
        except WhisperUnavailableError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
        finally:
            if tmp_path.exists():
                tmp_path.write_bytes(b"\x00" * len(audio_bytes))
                tmp_path.unlink()

    cleaned_question = _strip_wake_phrase(asr.text)
    if not cleaned_question:
        return AskResponse(
            answer="I couldn't hear a question clearly. Could you try again?",
            status="not_found",
            transcribed_question=asr.text,
        )

    parsed_history: list[ChatTurn] = []
    if history_json:
        try:
            raw_hist = json.loads(history_json)
            if isinstance(raw_hist, list):
                parsed_history = [ChatTurn(**item) for item in raw_hist if isinstance(item, dict) and "role" in item and "text" in item]
        except Exception:
            parsed_history = []

    captured = _maybe_capture_from_ask(db, user_id, cleaned_question, history=parsed_history)
    if captured is not None:
        captured.transcribed_question = cleaned_question
        return captured
    remembered = _remember_statement(db, user_id, cleaned_question)
    if remembered is not None:
        remembered.transcribed_question = cleaned_question
        return remembered

    response = answer_question(
        db=db,
        user_id=user_id,
        question=cleaned_question,
        clarify_entity_id=clarify_entity_id,
        history=parsed_history,
    )
    response.transcribed_question = cleaned_question
    return response
