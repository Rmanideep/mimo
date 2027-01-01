"""Memory Palace retrieval: hybrid locate, multi-hop walk, temporal filter."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import (
    fts_search_entity_ids,
    fts_search_source_ids,
    fts_search_unit_ids,
    keyword_search_unit_ids,
    vec_search_unit_ids,
)
from app.models import Entity, Fact, MemoryLink, MemoryUnit, MemoryUnitEntity, Relationship, Source
from app.services.lifecycle import visible_source_ids
from app.services.llm import cosine_similarity


def _embed(text: str):
    from app.services.retrieval import embed_text

    return embed_text(text)


@dataclass
class PalaceHit:
    source_id: str
    excerpt: str
    score: float
    kind: str
    reason: str | None = None


@dataclass
class PalaceResult:
    source_ids: list[str] = field(default_factory=list)
    entity_ids: list[str] = field(default_factory=list)
    evidence_blocks: list[str] = field(default_factory=list)
    hits: list[PalaceHit] = field(default_factory=list)


def locate_and_walk(
    db: Session,
    user_id: str,
    question: str,
    terms: list[str],
    *,
    include_historical: bool = False,
    include_cold: bool = True,
    hops: int = 3,
    limit: int = 12,
) -> PalaceResult:
    """Hybrid search over episodes/entities, then walk active corridors."""
    visible = visible_source_ids(db, user_id)
    unit_ids = fts_search_unit_ids(db, user_id, terms, limit=40)
    source_ids = fts_search_source_ids(db, user_id, terms, limit=40)
    entity_ids = fts_search_entity_ids(db, user_id, terms, limit=20)

    q_embed = _embed(question)
    if not unit_ids and terms:
        unit_ids = keyword_search_unit_ids(db, user_id, terms, limit=40)
    if source_ids:
        source_unit_ids = list(
            db.scalars(
                select(MemoryUnit.id).where(
                    MemoryUnit.user_id == user_id,
                    MemoryUnit.source_id.in_(source_ids),
                )
            ).all()
        )
        for unit_id in source_unit_ids:
            if unit_id not in unit_ids:
                unit_ids.append(unit_id)
    vector_ids = vec_search_unit_ids(db, user_id, q_embed, limit=24)
    if not vector_ids and q_embed:
        scored_vec: list[tuple[float, str]] = []
        for unit_id, embedding in db.execute(
            select(MemoryUnit.id, MemoryUnit.embedding).where(
                MemoryUnit.user_id == user_id,
                MemoryUnit.embedding.is_not(None),
            )
        ).all():
            score = cosine_similarity(q_embed, embedding) if embedding else 0.0
            if score >= 0.35:
                scored_vec.append((score, unit_id))
        scored_vec.sort(key=lambda item: item[0], reverse=True)
        vector_ids = [unit_id for _score, unit_id in scored_vec[:24]]
    recent_ids = list(
        db.scalars(
            select(MemoryUnit.id)
            .where(MemoryUnit.user_id == user_id)
            .order_by(MemoryUnit.created_at.desc())
            .limit(80)
        ).all()
    )
    candidate_ids = set(unit_ids) | set(vector_ids) | set(recent_ids)
    units = (
        db.scalars(
            select(MemoryUnit).where(
                MemoryUnit.user_id == user_id,
                MemoryUnit.id.in_(candidate_ids),
            )
        ).all()
        if candidate_ids
        else []
    )
    scored_units: list[tuple[float, MemoryUnit]] = []
    cold_source_ids: set[str] = set()
    if not include_cold:
        cold_source_ids.update(
            db.scalars(
                select(MemoryUnit.source_id).where(
                    MemoryUnit.user_id == user_id,
                    MemoryUnit.memory_tier == "cold_archive",
                )
            ).all()
        )
    for unit in units:
        if unit.source_id not in visible:
            continue
        if not include_cold and unit.memory_tier == "cold_archive":
            cold_source_ids.add(unit.source_id)
            continue
        vec = cosine_similarity(q_embed, unit.embedding) if (q_embed and unit.embedding) else 0.0
        lexical = 0.15 if unit.id in unit_ids else 0.0
        if vec >= 0.35 or lexical:
            scored_units.append((vec + lexical, unit))
    scored_units.sort(key=lambda item: item[0], reverse=True)

    seed_entities = set(entity_ids)
    for _score, unit in scored_units[:8]:
        for eid in db.scalars(
            select(MemoryUnitEntity.entity_id).where(MemoryUnitEntity.memory_unit_id == unit.id)
        ).all():
            seed_entities.add(eid)
        source_ids.append(unit.source_id)

    # A person or place opens every memory attached to it, including last year's note.
    if seed_entities:
        linked_units = db.scalars(
            select(MemoryUnit).where(
                MemoryUnit.user_id == user_id,
                MemoryUnit.id.in_(
                    select(MemoryUnitEntity.memory_unit_id).where(
                        MemoryUnitEntity.entity_id.in_(seed_entities)
                    )
                ),
            )
        ).all()
        for unit in linked_units:
            if unit.source_id not in visible:
                continue
            if not include_cold and unit.memory_tier == "cold_archive":
                continue
            source_ids.append(unit.source_id)
            if all(existing.id != unit.id for _score, existing in scored_units):
                scored_units.append((0.45, unit))
        scored_units.sort(key=lambda item: item[0], reverse=True)

    walked_entities, walked_facts, walked_rels = _walk(
        db, user_id, list(seed_entities), hops=hops, include_historical=include_historical, visible=visible
    )

    hits: list[PalaceHit] = []
    blocks: list[str] = []
    seen_sources: list[str] = []

    def add_source(sid: str, excerpt: str, score: float, kind: str, reason: str | None = None) -> None:
        if sid not in visible:
            return
        if not include_cold and sid in cold_source_ids:
            return
        if sid not in seen_sources:
            seen_sources.append(sid)
        hits.append(PalaceHit(source_id=sid, excerpt=excerpt, score=score, kind=kind, reason=reason))
        stamp = ""
        src = db.get(Source, sid)
        if src is not None:
            stamp = src.recorded_at.date().isoformat() if src.recorded_at else ""
        prefix = f"[{sid}]"
        line = f"{prefix} {kind}: {excerpt}"
        if stamp:
            line = f"{prefix} ({stamp}) {kind}: {excerpt}"
        if reason:
            line = f"{line} — {reason}"
        if line not in blocks:
            blocks.append(line)

    for sid in source_ids:
        if not include_cold and sid in cold_source_ids:
            continue
        src = db.get(Source, sid)
        if src is None:
            continue
        excerpt = (src.original_text or src.raw_text or src.transcript_text or src.title or "")[:280]
        add_source(sid, excerpt, 0.7, "Memory")

    for score, unit in scored_units[:limit]:
        add_source(unit.source_id, unit.content_text[:280], score, "Memory")

    for fact in walked_facts:
        subj = db.get(Entity, fact.subject_entity_id)
        name = "You" if subj and subj.is_self else (subj.canonical_name if subj else "Someone")
        status = "Past fact" if fact.valid_until is not None else "Fact"
        add_source(
            fact.source_id,
            f"{name} {fact.predicate.replace('_', ' ')} = {fact.object_value}",
            float(fact.strength or fact.confidence or 0.8),
            status,
            fact.reason,
        )

    for rel in walked_rels:
        frm = db.get(Entity, rel.from_entity_id)
        to = db.get(Entity, rel.to_entity_id)
        add_source(
            rel.source_id,
            f"{frm.canonical_name if frm else '?'} {rel.relation_type} {to.canonical_name if to else '?'}",
            float(rel.strength or rel.confidence or 0.8),
            "Link",
            rel.reason,
        )

    for unit_id in unit_ids:
        unit = db.get(MemoryUnit, unit_id)
        if unit and (include_cold or unit.memory_tier != "cold_archive"):
            add_source(unit.source_id, unit.content_text[:280], 0.65, "Memory")

    return PalaceResult(
        source_ids=seen_sources[:limit],
        entity_ids=list(walked_entities),
        evidence_blocks=blocks[: max(limit * 2, 16)],
        hits=hits,
    )


def _walk(
    db: Session,
    user_id: str,
    seed_entity_ids: list[str],
    *,
    hops: int,
    include_historical: bool,
    visible: set[str],
) -> tuple[set[str], list[Fact], list[Relationship]]:
    facts = db.scalars(select(Fact).where(Fact.user_id == user_id)).all()
    rels = db.scalars(select(Relationship).where(Relationship.user_id == user_id)).all()
    adj: dict[str, list[tuple[str, Fact | Relationship]]] = defaultdict(list)
    for fact in facts:
        if fact.source_id not in visible:
            continue
        if not include_historical and fact.valid_until is not None:
            continue
        adj[fact.subject_entity_id].append((fact.object_entity_id or fact.subject_entity_id, fact))
        if fact.object_entity_id:
            adj[fact.object_entity_id].append((fact.subject_entity_id, fact))
    for rel in rels:
        if rel.source_id not in visible:
            continue
        if not include_historical and rel.valid_until is not None:
            continue
        adj[rel.from_entity_id].append((rel.to_entity_id, rel))
        adj[rel.to_entity_id].append((rel.from_entity_id, rel))

    seen = set(seed_entity_ids)
    queue: deque[tuple[str, int]] = deque((eid, 0) for eid in seed_entity_ids)
    collected_facts: list[Fact] = []
    collected_rels: list[Relationship] = []
    seen_edges: set[str] = set()
    while queue:
        node, depth = queue.popleft()
        if depth >= hops:
            continue
        edges = sorted(
            adj.get(node, []),
            key=lambda item: float(getattr(item[1], "strength", 1.0) or 1.0),
            reverse=True,
        )
        for nxt, edge in edges:
            if edge.id not in seen_edges:
                seen_edges.add(edge.id)
                if isinstance(edge, Fact):
                    collected_facts.append(edge)
                else:
                    collected_rels.append(edge)
            if nxt and nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, depth + 1))
    return seen, collected_facts, collected_rels


def merge_evidence(existing: list[str], palace_blocks: list[str]) -> list[str]:
    """Keep hybrid evidence and add palace corridors without dropping passages."""
    merged = list(existing)
    for block in palace_blocks:
        if block not in merged:
            merged.append(block)
    return merged
