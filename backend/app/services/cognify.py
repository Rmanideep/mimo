"""Asynchronous Cognify pipeline: extract, resolve, contradict, associate, score."""

from __future__ import annotations

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.models import Entity, Fact, MemoryLink, MemoryUnit, MemoryUnitEntity, Relationship, Source
from app.services.extraction import cosine_similarity, embed_text, extract_source_knowledge


def run_cognify(db: Session, source: Source) -> bool:
    """Run the 4-step Cognify pipeline on one stored episode."""
    if source.deleted_at is not None or source.superseded_by_id is not None:
        return False
    if source.source_type == "chat":
        source.processing_status = "extracted"
        db.commit()
        return True
    ok = extract_source_knowledge(db, source)
    if not ok:
        return False
    _associate_cross_memory_links(db, source)
    _score_source_graph(db, source)
    db.commit()
    return True


def _associate_cross_memory_links(db: Session, source: Source) -> None:
    """Create ASSOCIATED_WITH / EXTENDS links with a one-sentence reason."""
    units = db.scalars(
        select(MemoryUnit).where(MemoryUnit.user_id == source.user_id, MemoryUnit.source_id == source.id)
    ).all()
    if not units:
        return
    existing = {
        (link.from_unit_id, link.to_unit_id, link.link_type)
        for link in db.scalars(select(MemoryLink).where(MemoryLink.user_id == source.user_id)).all()
    }
    other_units = db.scalars(
        select(MemoryUnit).where(
            MemoryUnit.user_id == source.user_id,
            MemoryUnit.source_id != source.id,
        )
    ).all()
    unit_entities: dict[str, set[str]] = {}
    for mue in db.scalars(select(MemoryUnitEntity).where(MemoryUnitEntity.user_id == source.user_id)).all():
        unit_entities.setdefault(mue.memory_unit_id, set()).add(mue.entity_id)

    hop_neighbors = _two_hop_unit_ids(db, source.user_id, [u.id for u in units])

    from uuid import uuid4

    for unit in units:
        for other in other_units:
            shared = unit_entities.get(unit.id, set()) & unit_entities.get(other.id, set())
            shared_named = [
                eid
                for eid in shared
                if db.get(Entity, eid) is not None and not db.get(Entity, eid).is_self
            ]
            sim = 0.0
            if unit.embedding and other.embedding:
                sim = cosine_similarity(unit.embedding, other.embedding)
            linked = other.id in hop_neighbors or bool(shared_named) or sim >= 0.78
            if not linked:
                continue
            link_type = "EXTENDS" if sim >= 0.86 or len(shared_named) >= 2 else "ASSOCIATED_WITH"
            key = (unit.id, other.id, link_type)
            if key in existing:
                continue
            if shared_named:
                names = [
                    db.get(Entity, eid).canonical_name
                    for eid in shared_named[:3]
                    if db.get(Entity, eid) is not None
                ]
                reason = f"Both memories mention {', '.join(names)}."
            elif sim >= 0.78:
                reason = f"These memories share a close semantic neighborhood ({sim:.2f})."
            else:
                reason = "These memories sit within two hops of the same people or places."
            db.add(
                MemoryLink(
                    id=str(uuid4()),
                    user_id=source.user_id,
                    from_unit_id=unit.id,
                    to_unit_id=other.id,
                    link_type=link_type,
                    weight=round(max(sim, 0.55 + 0.1 * len(shared_named)), 3),
                    reason=reason,
                    connection_reason=reason,
                )
            )
            existing.add(key)


def _two_hop_unit_ids(db: Session, user_id: str, seed_unit_ids: list[str]) -> set[str]:
    entity_ids = set(
        db.scalars(
            select(MemoryUnitEntity.entity_id).where(MemoryUnitEntity.memory_unit_id.in_(seed_unit_ids))
        ).all()
    )
    if not entity_ids:
        return set()
    neighbor_entities = set(entity_ids)
    for rel in db.scalars(
        select(Relationship).where(
            Relationship.user_id == user_id,
            Relationship.valid_until.is_(None),
            or_(
                Relationship.from_entity_id.in_(entity_ids),
                Relationship.to_entity_id.in_(entity_ids),
            ),
        )
    ).all():
        neighbor_entities.add(rel.from_entity_id)
        neighbor_entities.add(rel.to_entity_id)
    return set(
        db.scalars(
            select(MemoryUnitEntity.memory_unit_id).where(MemoryUnitEntity.entity_id.in_(neighbor_entities))
        ).all()
    )


def _score_source_graph(db: Session, source: Source) -> None:
    """Boost node and edge strength when a memory is filed or re-mentioned."""
    entity_ids = set(
        db.scalars(
            select(MemoryUnitEntity.entity_id)
            .join(MemoryUnit, MemoryUnit.id == MemoryUnitEntity.memory_unit_id)
            .where(MemoryUnit.source_id == source.id)
        ).all()
    )
    for eid in entity_ids:
        ent = db.get(Entity, eid)
        if ent is None:
            continue
        if ent.embedding is None:
            ent.embedding = embed_text(ent.canonical_name)
        support = db.scalars(
            select(MemoryUnitEntity.memory_unit_id).where(MemoryUnitEntity.entity_id == eid)
        ).all()
        ent.mention_count = max(int(ent.mention_count or 0), len(set(support)))
        ent.strength = min(5.0, 1.0 + 0.2 * ent.mention_count)
    for fact in db.scalars(select(Fact).where(Fact.source_id == source.id, Fact.valid_until.is_(None))).all():
        fact.strength = min(5.0, float(fact.confidence or 0.9) + 0.25)
    for rel in db.scalars(
        select(Relationship).where(Relationship.source_id == source.id, Relationship.valid_until.is_(None))
    ).all():
        rel.strength = min(5.0, float(rel.confidence or 0.9) + 0.25)
