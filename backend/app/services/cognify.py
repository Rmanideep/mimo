"""Asynchronous Cognify pipeline: extract, resolve, contradict, associate, score."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Entity, Fact, MemoryLink, MemoryUnit, MemoryUnitEntity, Relationship, Source
from app.services.extraction import cosine_similarity, embed_text, extract_source_knowledge
from app.services.semantic_links import semantic_neighbor_scores


def rebuild_knowledge_graph(db: Session, user_id: str) -> dict[str, object]:
    """Re-file every kept note, then repair profiles and keyword links."""
    from app.services.graph_index import refresh_graph_links
    from app.services.profile_canon import repair_person_profiles

    sources = db.scalars(
        select(Source)
        .where(
            Source.user_id == user_id,
            Source.deleted_at.is_(None),
            Source.superseded_by_id.is_(None),
            Source.source_type != "chat",
        )
        .order_by(Source.recorded_at.asc())
    ).all()
    rebuilt = 0
    failed: list[str] = []
    for source in sources:
        if run_cognify(db, source):
            rebuilt += 1
        else:
            failed.append(source.id)
    repair_person_profiles(db, user_id)
    refresh_graph_links(db, user_id)
    db.commit()
    return {"rebuilt": rebuilt, "failed": failed, "sources": len(sources)}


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
    entities = {
        entity.id: entity
        for entity in db.scalars(select(Entity).where(Entity.user_id == source.user_id)).all()
    }

    from uuid import uuid4

    other_by_id = {other.id: other for other in other_units}

    def _add_link(unit: MemoryUnit, other: MemoryUnit, link_type: str, weight: float, reason: str) -> None:
        key = (unit.id, other.id, link_type)
        if key in existing:
            return
        db.add(
            MemoryLink(
                id=str(uuid4()),
                user_id=source.user_id,
                from_unit_id=unit.id,
                to_unit_id=other.id,
                link_type=link_type,
                weight=weight,
                reason=reason,
                connection_reason=reason,
            )
        )
        existing.add(key)

    for unit in units:
        linked_ids: set[str] = set()
        for other in other_units:
            shared = unit_entities.get(unit.id, set()) & unit_entities.get(other.id, set())
            shared_named = [
                eid
                for eid in shared
                if entities.get(eid) is not None and not entities[eid].is_self
            ]
            if not shared_named:
                continue
            sim = 0.0
            if unit.embedding and other.embedding:
                sim = cosine_similarity(unit.embedding, other.embedding)
            names = [
                entities[eid].canonical_name
                for eid in shared_named[:3]
                if eid in entities
            ]
            reason = f"Both memories mention {', '.join(names)}."
            link_type = "EXTENDS" if sim >= 0.86 or len(shared_named) >= 2 else "ASSOCIATED_WITH"
            _add_link(unit, other, link_type, round(max(sim, 0.55 + 0.1 * len(shared_named)), 3), reason)
            linked_ids.add(other.id)

        # Meaning can connect notes that never share a name, including last year's paraphrase.
        for other_id, sim in semantic_neighbor_scores(db, source.user_id, unit):
            if other_id in linked_ids:
                continue
            other = other_by_id.get(other_id) or db.get(MemoryUnit, other_id)
            if other is None or other.source_id == source.id:
                continue
            link_type = "EXTENDS" if sim >= 0.86 else "ASSOCIATED_WITH"
            reason = f"These memories share a close meaning ({sim:.2f})."
            _add_link(unit, other, link_type, round(sim, 3), reason)
            linked_ids.add(other.id)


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
