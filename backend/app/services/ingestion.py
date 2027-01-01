"""Memory ingestion, idempotent persistence, and background transcription."""

from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.config import settings
from app.database import SessionLocal, fts_delete_by_unit_ids, fts_delete_source, fts_upsert_source
from app.models import (
    Entity,
    Event,
    Fact,
    GraphLink,
    IdentityCandidate,
    Interpretation,
    MemoryLink,
    MemoryUnit,
    MemoryUnitEntity,
    ProcessingRun,
    Relationship,
    Reminder,
    Source,
    User,
)
from app.schemas import MemoryRead, TextMemoryCreate
from app.services.extraction import extract_source_knowledge
from app.services.storage import compute_sha256, delete_stored_file, resolve_storage_path, save_original_audio
from app.services.transcription import WhisperUnavailableError, transcribe_audio_file


def ensure_default_user(db: Session, user_id: str | None = None) -> User:
    """Ensure the single-user founder account exists for v1 personal use."""
    target_id = user_id or settings.default_user_id
    user = db.get(User, target_id)
    if user is None:
        user = User(id=target_id, email=settings.default_user_email)
        db.add(user)
        db.commit()
        db.refresh(user)
    return user


def _emotion_tags_for_read(raw: object) -> list[dict]:
    if isinstance(raw, str):
        try:
            import json

            raw = json.loads(raw)
        except Exception:
            return []
    if not isinstance(raw, list):
        return []
    return [tag for tag in raw if isinstance(tag, dict) and tag.get("emotion") and tag.get("excerpt")]


def to_memory_read(source: Source) -> MemoryRead:
    """Convert a Source ORM object into the API response schema."""
    has_audio = bool(source.storage_uri)
    photo_path = settings.vault_dir / "photos" / f"{source.id}.jpg"
    has_photo = photo_path.exists()
    return MemoryRead(
        id=source.id,
        client_id=source.client_id,
        source_type=source.source_type,
        title=source.title,
        mime_type=source.mime_type,
        duration_seconds=source.duration_seconds,
        original_text=source.original_text or source.raw_text or source.transcript_text,
        raw_text=source.raw_text,
        transcript_text=source.transcript_text,
        supersedes_id=source.supersedes_id,
        transcript_segments=source.transcript_segments,
        has_audio=has_audio,
        audio_url=f"/api/v1/memories/{source.id}/audio" if has_audio else None,
        has_photo=has_photo,
        photo_url=f"/api/v1/memories/{source.id}/photo" if has_photo else None,
        content_hash=source.content_hash,
        recorded_at=source.recorded_at,
        captured_timezone=source.captured_timezone,
        captured_place_name=source.captured_place_name,
        captured_latitude=source.captured_latitude,
        captured_longitude=source.captured_longitude,
        capture_device=source.capture_device,
        session_group_id=source.session_group_id,
        processing_status=source.processing_status,
        processing_error=source.processing_error,
        emotion_tags=_emotion_tags_for_read(source.emotion_tags),
        created_at=source.created_at,
        updated_at=source.updated_at,
    )


def create_text_memory(db: Session, user_id: str, payload: TextMemoryCreate) -> Source:
    """Idempotently store a raw text memory."""
    ensure_default_user(db, user_id)
    existing = db.scalar(
        select(Source).where(
            Source.user_id == user_id,
            Source.client_id == payload.client_id,
            Source.deleted_at.is_(None),
        )
    )
    if existing is not None:
        return existing

    source = Source(
        id=str(uuid4()),
        user_id=user_id,
        client_id=payload.client_id,
        source_type="text",
        title=payload.title,
        original_text=payload.raw_text,
        raw_text=payload.raw_text,
        content_hash=compute_sha256(payload.raw_text.encode("utf-8")),
        recorded_at=payload.recorded_at or datetime.now(timezone.utc),
        captured_timezone=payload.captured_timezone,
        captured_place_name=payload.captured_place_name,
        captured_latitude=payload.captured_latitude,
        captured_longitude=payload.captured_longitude,
        capture_device=payload.capture_device,
        session_group_id=payload.session_group_id,
        processing_status="transcribed",  # Text needs no ASR step
    )
    db.add(source)
    db.commit()
    db.refresh(source)
    fts_upsert_source(
        db,
        source.id,
        user_id,
        source.title,
        source.original_text,
        source.transcript_text,
    )
    from app.services.learning import absorb_record

    absorb_record(db, user_id, source.raw_text or "", source.id)
    db.commit()
    return source


def create_voice_memory(
    db: Session,
    user_id: str,
    client_id: str,
    audio_bytes: bytes,
    filename: str | None,
    mime_type: str | None,
    title: str | None = None,
    duration_seconds: float | None = None,
    recorded_at: datetime | None = None,
    captured_timezone: str | None = None,
    captured_place_name: str | None = None,
    captured_latitude: float | None = None,
    captured_longitude: float | None = None,
    capture_device: str = "phone",
    session_group_id: str | None = None,
) -> tuple[Source, bool]:
    """Idempotently persist raw audio bytes and create a pending voice Source.

    Returns (source, created_new).
    """
    ensure_default_user(db, user_id)
    existing = db.scalar(
        select(Source).where(
            Source.user_id == user_id,
            Source.client_id == client_id,
            Source.deleted_at.is_(None),
        )
    )
    if existing is not None:
        return existing, False

    source_id = str(uuid4())
    effective_time = recorded_at or datetime.now(timezone.utc)
    storage_uri, content_hash = save_original_audio(
        user_id=user_id,
        source_id=source_id,
        data=audio_bytes,
        filename=filename,
        mime_type=mime_type,
        recorded_at=effective_time,
    )

    source = Source(
        id=source_id,
        user_id=user_id,
        client_id=client_id,
        source_type="voice",
        title=title,
        storage_uri=storage_uri,
        mime_type=mime_type or "audio/m4a",
        duration_seconds=duration_seconds,
        content_hash=content_hash,
        recorded_at=effective_time,
        captured_timezone=captured_timezone,
        captured_place_name=captured_place_name,
        captured_latitude=captured_latitude,
        captured_longitude=captured_longitude,
        capture_device=capture_device,
        session_group_id=session_group_id,
        processing_status="pending",
    )
    db.add(source)
    db.commit()
    db.refresh(source)
    return source, True


def run_transcription_job(source_id: str) -> None:
    """Background task to transcribe a voice Source and log its ProcessingRun."""
    db = SessionLocal()
    try:
        source = db.get(Source, source_id)
        if source is None or source.deleted_at is not None or not source.storage_uri:
            return

        source.processing_status = "transcribing"
        source.processing_error = None
        db.commit()

        audio_path = resolve_storage_path(source.storage_uri)
        try:
            result = transcribe_audio_file(audio_path)
            if not result.text or not result.text.strip():
                source.processing_status = "failed"
                source.processing_error = "Transcription produced no text"
                db.add(
                    ProcessingRun(
                        source_id=source.id,
                        stage="transcribe",
                        model_name=result.model_name,
                        status="failed",
                        error_message="empty transcript",
                        duration_ms=result.duration_ms,
                    )
                )
                db.commit()
                return
            source.transcript_text = result.text
            if not source.original_text:
                source.original_text = result.text
            source.transcript_segments = result.segments
            source.processing_status = "transcribed"
            fts_upsert_source(
                db,
                source.id,
                source.user_id,
                source.title,
                source.original_text,
                source.transcript_text,
            )
            if not settings.keep_voice_audio and source.storage_uri:
                delete_stored_file(source.storage_uri, secure_wipe=True)
                source.storage_uri = None
            db.add(
                ProcessingRun(
                    source_id=source.id,
                    stage="transcribe",
                    model_name=result.model_name,
                    status="succeeded",
                    duration_ms=result.duration_ms,
                )
            )
            db.commit()
            if settings.auto_extract:
                from app.services.cognify import run_cognify

                run_cognify(db, source)
        except WhisperUnavailableError as exc:
            source.processing_status = "pending"
            source.processing_error = str(exc)
            db.add(
                ProcessingRun(
                    source_id=source.id,
                    stage="transcribe",
                    model_name=f"faster-whisper/{settings.whisper_model}",
                    status="skipped",
                    error_message=str(exc),
                )
            )
            db.commit()
        except Exception as exc:
            source.processing_status = "failed"
            source.processing_error = str(exc)
            db.add(
                ProcessingRun(
                    source_id=source.id,
                    stage="transcribe",
                    model_name=f"faster-whisper/{settings.whisper_model}",
                    status="failed",
                    error_message=str(exc),
                )
            )
            db.commit()
    finally:
        db.close()


def recover_pending_jobs(limit: int = 25) -> int:
    """Recover any Sources left pending/transcribing/extracting after a server restart."""
    db = SessionLocal()
    recovered = 0
    try:
        pending_voice = db.scalars(
            select(Source)
            .where(
                Source.deleted_at.is_(None),
                Source.source_type == "voice",
                Source.storage_uri.is_not(None),
                Source.processing_status.in_(["pending", "transcribing"]),
            )
            .limit(limit)
        ).all()
        voice_ids = [s.id for s in pending_voice]

        pending_extract = db.scalars(
            select(Source)
            .where(
                Source.deleted_at.is_(None),
                Source.processing_status.in_(["transcribed", "extracting"]),
            )
            .limit(limit)
        ).all()
        extract_ids = [s.id for s in pending_extract]
    finally:
        db.close()

    if settings.auto_transcribe:
        for sid in voice_ids:
            run_transcription_job(sid)
            recovered += 1
    if settings.auto_extract:
        for sid in extract_ids:
            run_extraction_job(sid)
            recovered += 1
    return recovered


def purge_source_derived_knowledge(db: Session, user_id: str, source_id: str) -> None:
    """Scrub a deleted source from derived Interpretations so no dangling provenance remains."""
    interps = db.scalars(
        select(Interpretation).where(Interpretation.user_id == user_id)
    ).all()
    for interp in interps:
        src_ids = list(interp.supporting_source_ids or [])
        if source_id not in src_ids:
            continue
        remaining = [sid for sid in src_ids if sid != source_id]
        if not remaining:
            db.delete(interp)
        else:
            interp.supporting_source_ids = remaining
            interp.evidence_count = len(remaining)


def reset_source_knowledge_graph(db: Session, user_id: str, source_id: str) -> None:
    """Remove all derived knowledge graph nodes/edges for a Source before re-extraction."""
    unit_ids = list(
        db.scalars(
            select(MemoryUnit.id).where(MemoryUnit.user_id == user_id, MemoryUnit.source_id == source_id)
        ).all()
    )
    fts_delete_source(db, source_id)
    if unit_ids:
        fts_delete_by_unit_ids(db, unit_ids)
        for link in db.scalars(
            select(MemoryLink).where(
                MemoryLink.user_id == user_id,
                or_(MemoryLink.from_unit_id.in_(unit_ids), MemoryLink.to_unit_id.in_(unit_ids)),
            )
        ).all():
            db.delete(link)
        for mue in db.scalars(
            select(MemoryUnitEntity).where(MemoryUnitEntity.memory_unit_id.in_(unit_ids))
        ).all():
            db.delete(mue)

    for model_cls in (GraphLink, Fact, Relationship, Event, Reminder, IdentityCandidate, MemoryUnit):
        for row in db.scalars(
            select(model_cls).where(model_cls.user_id == user_id, model_cls.source_id == source_id)
        ).all():
            db.delete(row)

    purge_source_derived_knowledge(db, user_id, source_id)
    source = db.get(Source, source_id)
    if source is not None:
        source.emotion_tags = None
    db.flush()

    # Revert merged generic/child entities if the target named entity no longer appears in any remaining linked memory
    for ent in db.scalars(
        select(Entity).where(
            Entity.user_id == user_id,
            Entity.is_self.is_(False),
            Entity.merged_into_id.is_(None),
        )
    ).all():
        merged_children = db.scalars(
            select(Entity).where(Entity.user_id == user_id, Entity.merged_into_id == ent.id)
        ).all()
        if not merged_children:
            continue
        linked_units = db.scalars(
            select(MemoryUnit)
            .join(MemoryUnitEntity, MemoryUnitEntity.memory_unit_id == MemoryUnit.id)
            .where(MemoryUnitEntity.entity_id == ent.id)
        ).all()
        name_low = ent.canonical_name.lower()
        if not any(name_low in (u.content_text or "").lower() for u in linked_units):
            restore_ent = merged_children[0]
            restore_ent.merged_into_id = None
            for mue in db.scalars(select(MemoryUnitEntity).where(MemoryUnitEntity.entity_id == ent.id)).all():
                mue.entity_id = restore_ent.id
            for fact in db.scalars(select(Fact).where(Fact.subject_entity_id == ent.id)).all():
                fact.subject_entity_id = restore_ent.id
            for fact in db.scalars(select(Fact).where(Fact.object_entity_id == ent.id)).all():
                fact.object_entity_id = restore_ent.id
            for rel in db.scalars(select(Relationship).where(Relationship.from_entity_id == ent.id)).all():
                rel.from_entity_id = restore_ent.id
            for rel in db.scalars(select(Relationship).where(Relationship.to_entity_id == ent.id)).all():
                rel.to_entity_id = restore_ent.id
            for child in merged_children[1:]:
                child.merged_into_id = restore_ent.id
            db.flush()

    # Remove orphaned non-SELF entities that are no longer referenced anywhere
    for ent in db.scalars(
        select(Entity).where(
            Entity.user_id == user_id,
            Entity.is_self.is_(False),
            Entity.merged_into_id.is_(None),
        )
    ).all():
        has_mue = db.scalar(select(MemoryUnitEntity.id).where(MemoryUnitEntity.entity_id == ent.id))
        has_fact = db.scalar(
            select(Fact.id).where(or_(Fact.subject_entity_id == ent.id, Fact.object_entity_id == ent.id))
        )
        has_rel = db.scalar(
            select(Relationship.id).where(
                or_(Relationship.from_entity_id == ent.id, Relationship.to_entity_id == ent.id)
            )
        )
        has_ev = db.scalar(select(Event.id).where(Event.location_entity_id == ent.id))
        if not (has_mue or has_fact or has_rel or has_ev):
            db.delete(ent)


def run_extraction_job(source_id: str) -> None:
    """Background task to run structured knowledge extraction on a Source."""
    db = SessionLocal()
    try:
        source = db.get(Source, source_id)
        if source is None or source.deleted_at is not None:
            return
        from app.services.cognify import run_cognify

        run_cognify(db, source)
    finally:
        db.close()
