"""Search endpoint across original text, verbatim transcripts, and titles."""

from fastapi import APIRouter, Depends, Query
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.database import fts_search_unit_ids, get_db
from app.deps import get_current_user_id
from app.models import MemoryUnit, Source
from app.schemas import SearchResponse
from app.services.ingestion import to_memory_read

router = APIRouter(prefix="/api/v1/search", tags=["search"])


@router.get("", response_model=SearchResponse)
def search_memories(
    q: str = Query(..., min_length=1, max_length=200),
    limit: int = Query(default=30, ge=1, le=100),
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> SearchResponse:
    """Search memories using FTS5 BM25 plus keyword matching across titles, raw text, and transcripts."""
    terms = [t for t in q.strip().split() if t]
    fts_unit_ids = fts_search_unit_ids(db, user_id, terms, limit=limit)
    fts_source_ids = (
        list(db.scalars(select(MemoryUnit.source_id).where(MemoryUnit.id.in_(fts_unit_ids))).all())
        if fts_unit_ids
        else []
    )
    pattern = f"%{q.strip()}%"
    filters = [
        Source.title.ilike(pattern),
        Source.raw_text.ilike(pattern),
        Source.transcript_text.ilike(pattern),
    ]
    if fts_source_ids:
        filters.append(Source.id.in_(fts_source_ids))

    rows = db.scalars(
        select(Source)
        .where(
            Source.user_id == user_id,
            Source.deleted_at.is_(None),
            or_(*filters),
        )
        .order_by(Source.recorded_at.desc())
        .limit(limit)
    ).all()
    items = [to_memory_read(r) for r in rows]
    return SearchResponse(query=q, items=items, total=len(items))
