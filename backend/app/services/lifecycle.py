"""Zero-forgetting lifecycle helpers for episodes, facts, and edges."""

from datetime import datetime, timezone

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.models import Fact, Relationship, Source


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def close_temporal_row(row: Fact | Relationship, when: datetime | None = None) -> None:
    """Invalidate a fact or relationship without deleting historical truth."""
    stamp = when or utcnow()
    if getattr(row, "valid_until", None) is None:
        row.valid_until = stamp
    row.invalid_at = row.valid_until or stamp


def source_is_visible(source: Source | None) -> bool:
    """Current archive view hides deleted and superseded episodes."""
    if source is None:
        return False
    return source.deleted_at is None and source.superseded_by_id is None


def visible_source_ids(db: Session, user_id: str) -> set[str]:
    """Return source ids that retrieval and profiles may cite."""
    rows = db.scalars(
        select(Source.id).where(
            Source.user_id == user_id,
            Source.deleted_at.is_(None),
            Source.superseded_by_id.is_(None),
            Source.source_type != "chat",
        )
    ).all()
    return set(rows)


def entity_has_visible_support(db: Session, user_id: str, entity_id: str) -> bool:
    """True when a live episode still mentions or describes this entity."""
    from app.models import Entity, Event, Fact, MemoryUnit, MemoryUnitEntity, Relationship

    visible = visible_source_ids(db, user_id)
    if not visible:
        return False
    entity = db.get(Entity, entity_id)
    if entity is not None and entity.is_named and not entity.is_self:
        names = [entity.canonical_name, *(entity.aliases or [])]
        named_in_text = False
        for source_id in visible:
            source = db.get(Source, source_id)
            if source is None:
                continue
            blob = " ".join(
                part for part in (source.original_text, source.raw_text, source.transcript_text) if part
            ).lower()
            if any(name and name.lower() in blob for name in names):
                named_in_text = True
                break
        if not named_in_text:
            units = db.scalars(
                select(MemoryUnit.content_text).where(MemoryUnit.source_id.in_(visible))
            ).all()
            named_in_text = any(
                name and name.lower() in (content or "").lower()
                for content in units
                for name in names
            )
        if not named_in_text:
            return False
    fact = db.scalar(
        select(Fact.id).where(
            Fact.user_id == user_id,
            Fact.source_id.in_(visible),
            or_(Fact.subject_entity_id == entity_id, Fact.object_entity_id == entity_id),
        )
    )
    if fact:
        return True
    rel = db.scalar(
        select(Relationship.id).where(
            Relationship.user_id == user_id,
            Relationship.source_id.in_(visible),
            or_(Relationship.from_entity_id == entity_id, Relationship.to_entity_id == entity_id),
        )
    )
    if rel:
        return True
    mue = db.scalar(
        select(MemoryUnitEntity.id)
        .join(MemoryUnit, MemoryUnit.id == MemoryUnitEntity.memory_unit_id)
        .where(MemoryUnitEntity.entity_id == entity_id, MemoryUnit.source_id.in_(visible))
    )
    if mue:
        return True
    event = db.scalar(
        select(Event.id).where(Event.location_entity_id == entity_id, Event.source_id.in_(visible))
    )
    return event is not None


def latest_revision(db: Session, source: Source) -> Source:
    """Follow the revision chain to the current head episode."""
    current = source
    seen: set[str] = set()
    while current.superseded_by_id and current.superseded_by_id not in seen:
        seen.add(current.id)
        nxt = db.get(Source, current.superseded_by_id)
        if nxt is None:
            break
        current = nxt
    return current


def revision_chain_ids(db: Session, source: Source) -> list[str]:
    """Collect every episode id in a revision chain, oldest first."""
    head = source
    seen: set[str] = set()
    while head.supersedes_id and head.supersedes_id not in seen:
        seen.add(head.id)
        prev = db.get(Source, head.supersedes_id)
        if prev is None:
            break
        head = prev
    ids = [head.id]
    current = head
    seen = {head.id}
    while current.superseded_by_id and current.superseded_by_id not in seen:
        nxt = db.get(Source, current.superseded_by_id)
        if nxt is None:
            break
        ids.append(nxt.id)
        seen.add(nxt.id)
        current = nxt
    return ids


def fact_is_active(fact: Fact) -> bool:
    closed = fact.invalid_at or fact.valid_until
    return closed is None and fact.epistemic_status != "retracted"


def relationship_is_active(rel: Relationship) -> bool:
    closed = rel.invalid_at or rel.valid_until
    return closed is None and rel.epistemic_status != "retracted"


def active_edge_clause(model):
    """SQL filter for currently valid facts or relationships."""
    return model.valid_until.is_(None)
