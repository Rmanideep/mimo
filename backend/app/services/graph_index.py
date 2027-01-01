"""Keyword links from a graph fact back to the memory it came from.

A film is stored under the word movie as well, so a later question can
follow that word to the note. The note itself is not rewritten.
"""

import re
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Entity, Fact, GraphLink, MemoryUnit, Source
from app.services.lifecycle import visible_source_ids

_SKIP = {
    "the", "and", "for", "with", "that", "this", "from", "was", "were", "are",
    "his", "her", "their", "she", "they", "you", "your", "have", "has", "had",
    "not", "but", "about", "into", "over", "also", "just", "been", "being",
}


def _words(text: str) -> list[str]:
    return [
        word
        for word in re.findall(r"[a-z0-9']+", (text or "").lower())
        if len(word) >= 3 and word not in _SKIP
    ]


def _anchor(subject: Entity | None, obj: Entity | None) -> Entity | None:
    if obj is not None and obj.entity_type == "movie":
        return obj
    if subject is not None and subject.entity_type == "movie":
        return subject
    return obj or subject


def _keywords(fact: Fact, subject: Entity | None, obj: Entity | None) -> set[str]:
    found: set[str] = set()
    predicate = fact.predicate.lower().replace("_", " ")
    found.update(_words(predicate))
    found.update(_words(fact.object_value))
    phrase = re.sub(r"\s+", " ", (fact.object_value or "").strip().lower())
    if 2 <= len(phrase) <= 60:
        found.add(phrase)
    for ent in (subject, obj):
        if ent is None or ent.is_self or ent.canonical_name.strip().upper() == "SELF":
            continue
        found.update(_words(ent.canonical_name))
        name = ent.canonical_name.strip().lower()
        if 2 <= len(name) <= 60:
            found.add(name)
        for alias in ent.aliases or []:
            found.update(_words(str(alias)))
        if ent.entity_type == "movie":
            found.update({"movie", "film"})
    return {word[:80] for word in found if word}


def refresh_graph_links(db: Session, user_id: str) -> None:
    """Rebuild every keyword link for this archive from the facts that are still true."""
    for row in db.scalars(select(GraphLink).where(GraphLink.user_id == user_id)).all():
        db.delete(row)
    db.flush()
    visible = visible_source_ids(db, user_id)
    facts = db.scalars(
        select(Fact).where(
            Fact.user_id == user_id,
            Fact.epistemic_status.in_(("stated", "extracted")),
        )
    ).all()
    facts = [fact for fact in facts if fact.source_id in visible]
    if not facts:
        return
    ids = {fact.subject_entity_id for fact in facts}
    ids.update(fact.object_entity_id for fact in facts if fact.object_entity_id)
    entities = {
        ent.id: ent
        for ent in db.scalars(select(Entity).where(Entity.id.in_(ids))).all()
    } if ids else {}
    live_units = {
        unit_id
        for unit_id in db.scalars(select(MemoryUnit.id).where(MemoryUnit.user_id == user_id)).all()
    }
    seen: set[tuple[str, str]] = set()
    for fact in facts:
        if fact.memory_unit_id and fact.memory_unit_id not in live_units:
            fact.memory_unit_id = None
        subject = entities.get(fact.subject_entity_id)
        if subject is None:
            continue
        obj = entities.get(fact.object_entity_id) if fact.object_entity_id else None
        anchor = _anchor(subject, obj)
        entity_id = anchor.id if anchor is not None else fact.subject_entity_id
        if entity_id not in entities:
            entity_id = None
        for keyword in _keywords(fact, subject, obj):
            key = (fact.id, keyword)
            if key in seen:
                continue
            seen.add(key)
            db.add(
                GraphLink(
                    id=str(uuid4()),
                    user_id=user_id,
                    keyword=keyword,
                    fact_id=fact.id,
                    entity_id=entity_id,
                    source_id=fact.source_id,
                    memory_unit_id=fact.memory_unit_id,
                )
            )
    db.flush()


def ensure_graph_links(db: Session, user_id: str) -> None:
    """Build the links the first time a question arrives before they were indexed."""
    exists = db.scalar(select(GraphLink.id).where(GraphLink.user_id == user_id).limit(1))
    if exists:
        return
    has_fact = db.scalar(
        select(Fact.id).where(Fact.user_id == user_id, Fact.valid_until.is_(None)).limit(1)
    )
    if has_fact:
        refresh_graph_links(db, user_id)
        db.commit()
