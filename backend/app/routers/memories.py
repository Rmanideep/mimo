"""Memory capture, listing, playback, update, and deletion endpoints."""

from datetime import datetime, timezone

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import settings
from app.database import fts_delete_by_unit_ids, get_db
from app.deps import get_current_user_id
from app.models import MemoryUnit, Source
from app.schemas import MemoryListResponse, MemoryRead, TextMemoryCreate, TextMemoryUpdate
from app.services.extraction import extract_photo_knowledge, extract_source_knowledge
from app.services.ingestion import (
    create_text_memory,
    create_voice_memory,
    purge_source_derived_knowledge,
    reset_source_knowledge_graph,
    run_extraction_job,
    run_transcription_job,
    to_memory_read,
)
from app.services.storage import delete_stored_file, resolve_storage_path

router = APIRouter(prefix="/api/v1/memories", tags=["memories"])


def _get_active_source(db: Session, source_id: str, user_id: str) -> Source:
    source = db.scalar(
        select(Source).where(
            Source.id == source_id,
            Source.user_id == user_id,
            Source.deleted_at.is_(None),
        )
    )
    if source is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Memory not found")
    return source


@router.post("/text", response_model=MemoryRead, status_code=status.HTTP_201_CREATED)
def capture_text_memory(
    payload: TextMemoryCreate,
    background_tasks: BackgroundTasks,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> MemoryRead:
    """Capture a text memory. Plain facts are linked at once; the model extract follows."""
    source = create_text_memory(db, user_id, payload)
    if settings.auto_extract and source.processing_status == "transcribed":
        background_tasks.add_task(run_extraction_job, source.id)
    return to_memory_read(source)


@router.post("/voice", response_model=MemoryRead, status_code=status.HTTP_201_CREATED)
async def capture_voice_memory(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    client_id: str = Form(...),
    title: str | None = Form(default=None),
    duration_seconds: float | None = Form(default=None),
    recorded_at: datetime | None = Form(default=None),
    captured_timezone: str | None = Form(default=None),
    captured_place_name: str | None = Form(default=None),
    captured_latitude: float | None = Form(default=None),
    captured_longitude: float | None = Form(default=None),
    capture_device: str = Form(default="phone"),
    session_group_id: str | None = Form(default=None),
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> MemoryRead:
    """Capture or idempotently sync a voice recording and queue transcription."""
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Audio file is empty")

    source, created_new = create_voice_memory(
        db=db,
        user_id=user_id,
        client_id=client_id,
        audio_bytes=audio_bytes,
        filename=file.filename,
        mime_type=file.content_type,
        title=title,
        duration_seconds=duration_seconds,
        recorded_at=recorded_at,
        captured_timezone=captured_timezone,
        captured_place_name=captured_place_name,
        captured_latitude=captured_latitude,
        captured_longitude=captured_longitude,
        capture_device=capture_device,
        session_group_id=session_group_id,
    )
    if created_new:
        background_tasks.add_task(run_transcription_job, source.id)
    return to_memory_read(source)


@router.get("", response_model=MemoryListResponse)
def list_memories(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    source_type: str | None = Query(default=None),
    since: datetime | None = Query(default=None),
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> MemoryListResponse:
    """List captured memories in reverse chronological order, optionally filtered by ?since= for delta sync."""
    filters = [Source.user_id == user_id, Source.deleted_at.is_(None)]
    if source_type:
        filters.append(Source.source_type == source_type)
    if since is not None:
        filters.append(Source.updated_at >= since)

    total = db.scalar(select(func.count()).select_from(Source).where(*filters)) or 0
    rows = db.scalars(
        select(Source).where(*filters).order_by(Source.recorded_at.desc()).offset(offset).limit(limit)
    ).all()
    return MemoryListResponse(
        items=[to_memory_read(r) for r in rows],
        total=total,
        server_time=datetime.now(timezone.utc),
    )


@router.get("/{source_id}", response_model=MemoryRead)
def get_memory(
    source_id: str,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> MemoryRead:
    """Fetch a single memory with its original text/transcript metadata."""
    return to_memory_read(_get_active_source(db, source_id, user_id))


@router.patch("/{source_id}", response_model=MemoryRead)
def update_text_memory(
    source_id: str,
    payload: TextMemoryUpdate,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> MemoryRead:
    """Update a memory's title, text note, or voice transcript and re-sync the knowledge graph."""
    source = _get_active_source(db, source_id, user_id)
    text_changed = False
    if payload.title is not None:
        source.title = payload.title
    if payload.raw_text is not None:
        if source.source_type != "text":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot overwrite raw_text on a non-text source",
            )
        if payload.raw_text.strip() != (source.raw_text or "").strip():
            source.raw_text = payload.raw_text.strip()
            text_changed = True
    if payload.transcript_text is not None:
        if payload.transcript_text.strip() != (source.transcript_text or "").strip():
            source.transcript_text = payload.transcript_text.strip()
            text_changed = True

    if text_changed:
        reset_source_knowledge_graph(db, user_id, source.id)
        source.processing_status = "transcribed"
        source.processing_error = None

    db.commit()
    if text_changed:
        extract_source_knowledge(db, source)
        from app.services.learning import absorb_record

        absorb_record(db, user_id, source.raw_text or source.transcript_text or "", source.id)
        db.commit()
    db.refresh(source)
    return to_memory_read(source)


@router.post("/{source_id}/transcribe", response_model=MemoryRead)
def retry_transcription(
    source_id: str,
    background_tasks: BackgroundTasks,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> MemoryRead:
    """Re-queue speech-to-text transcription for a voice memory."""
    source = _get_active_source(db, source_id, user_id)
    if source.source_type != "voice" or not source.storage_uri:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Memory has no audio")
    background_tasks.add_task(run_transcription_job, source.id)
    return to_memory_read(source)


@router.post("/{source_id}/extract", response_model=MemoryRead)
def trigger_extraction(
    source_id: str,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> MemoryRead:
    """Re-file a memory in the knowledge graph before returning."""
    source = _get_active_source(db, source_id, user_id)
    if not (source.raw_text or source.transcript_text):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Memory has no text or transcript to extract from",
        )
    extract_source_knowledge(db, source)
    db.refresh(source)
    return to_memory_read(source)


@router.get("/{source_id}/audio")
def stream_original_audio(
    source_id: str,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> FileResponse:
    """Serve the original immutable audio recording."""
    source = _get_active_source(db, source_id, user_id)
    if not source.storage_uri:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No audio file for memory")
    path = resolve_storage_path(source.storage_uri)
    if not path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Audio file missing on disk")
    return FileResponse(path=path, media_type=source.mime_type or "audio/m4a", filename=path.name)


@router.post("/{source_id}/photo", response_model=MemoryRead)
async def upload_memory_photo(
    source_id: str,
    file: UploadFile = File(...),
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> MemoryRead:
    """Attach an image/photo to an existing memory."""
    source = _get_active_source(db, source_id, user_id)
    photo_bytes = await file.read()
    if not photo_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Photo file is empty")
    photo_dir = settings.vault_dir / "photos"
    photo_dir.mkdir(parents=True, exist_ok=True)
    photo_path = photo_dir / f"{source.id}.jpg"
    photo_path.write_bytes(photo_bytes)
    try:
        extract_photo_knowledge(db, source, photo_bytes, mime_type=file.content_type or "image/jpeg")
    except Exception:
        pass
    return to_memory_read(source)


@router.get("/{source_id}/photo")
def stream_memory_photo(
    source_id: str,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> FileResponse:
    """Serve the attached photo for a memory."""
    source = _get_active_source(db, source_id, user_id)
    photo_path = settings.vault_dir / "photos" / f"{source.id}.jpg"
    if not photo_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Photo not found for memory")
    return FileResponse(path=photo_path, media_type="image/jpeg", filename=f"{source.id}.jpg")


@router.delete("/{source_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_memory(
    source_id: str,
    permanent: bool = Query(default=False),
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> None:
    """Soft-delete or permanently purge a memory, its original audio, and derived links."""
    source = _get_active_source(db, source_id, user_id)
    reset_source_knowledge_graph(db, user_id, source.id)
    if permanent:
        delete_stored_file(source.storage_uri, secure_wipe=True)
        photo_path = settings.vault_dir / "photos" / f"{source.id}.jpg"
        if photo_path.exists():
            photo_path.unlink()
        db.delete(source)
    else:
        source.deleted_at = datetime.now(timezone.utc)
    db.commit()
