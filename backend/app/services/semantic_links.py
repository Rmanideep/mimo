"""Find older memories that belong with a new note, by meaning and by the graph."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import vec_search_unit_ids
from app.models import MemoryUnit
from app.services.llm import cosine_similarity

SEMANTIC_LINK_THRESHOLD = 0.78
SEMANTIC_NEIGHBOR_LIMIT = 8


def semantic_neighbor_scores(
    db: Session,
    user_id: str,
    unit: MemoryUnit,
    *,
    limit: int = SEMANTIC_NEIGHBOR_LIMIT,
    threshold: float = SEMANTIC_LINK_THRESHOLD,
) -> list[tuple[str, float]]:
    """Return the closest older units whose meaning is near this note."""
    if not unit.embedding:
        return []
    candidate_ids = vec_search_unit_ids(
        db, user_id, unit.embedding, limit=max(limit * 3, 24)
    )
    scored: list[tuple[str, float]] = []
    seen: set[str] = {unit.id}

    def consider(other: MemoryUnit | None) -> None:
        if other is None or other.id in seen or other.user_id != user_id or not other.embedding:
            return
        if other.source_id == unit.source_id:
            seen.add(other.id)
            return
        seen.add(other.id)
        sim = cosine_similarity(unit.embedding or [], other.embedding)
        if sim >= threshold:
            scored.append((other.id, sim))

    if candidate_ids:
        for unit_id in candidate_ids:
            consider(db.get(MemoryUnit, unit_id))

    # A personal palace is small enough to score every stored vector. This also
    # covers notes that are not yet in the sqlite-vec index after a restore.
    others = db.scalars(
        select(MemoryUnit).where(
            MemoryUnit.user_id == user_id,
            MemoryUnit.id != unit.id,
            MemoryUnit.embedding.is_not(None),
        )
    ).all()
    for other in others:
        consider(other)

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:limit]
