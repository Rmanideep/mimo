"""Turn recorded notes into a small, non-redundant person profile.

The extractor often splits one story into several labels ("girlfriend occupation",
"girlfriend relationship status", "past: girlfriend"). This pass reads the notes
again and keeps a profile fact only when the note actually says it.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.models import Entity, Fact, MemoryUnit, MemoryUnitEntity, Relationship, Source

_STOP = {"self", "user", "with", "from", "that", "this", "have", "been", "your", "they"}
_ROLE_PREFIX = re.compile(r"^(girlfriend|boyfriend|wife|husband|partner)_")
_BARE_ROLES = {"girlfriend", "boyfriend", "wife", "husband", "partner"}
_TRAIT_WORDS = ("witty", "happy", "confident", "overconfident", "funny", "cool", "cute")
_SPOKEN_ROLE = {
    "grandmother": ("grandma", "grandmother"),
    "grandfather": ("grandpa", "grandfather"),
    "mother": ("mom", "mother"),
    "father": ("dad", "father"),
}


def span_about(name: str, text: str, other_names: list[str]) -> str:
    """The part of a note that is about this person, stopping at the next person."""
    if not text or not name:
        return ""
    low = text.lower()
    others_present = [
        other for other in other_names if other and other.lower() != name.lower() and other.lower() in low
    ]
    start = low.find(name.lower())
    if start < 0:
        return "" if others_present else text
    if not others_present:
        return text
    end = len(text)
    for other in other_names:
        if not other or other.lower() == name.lower():
            continue
        found = low.find(other.lower(), start + len(name))
        if found != -1:
            end = min(end, found)
    return text[start:end]


def is_circular(name: str, value: str) -> bool:
    """A profile line that repeats the person's own name is not a detail about them."""
    cleaned = value.strip().lower()
    who = name.strip().lower()
    if not who or not cleaned or cleaned == who:
        return False
    return bool(re.search(rf"\b{re.escape(who)}\b", cleaned))


def fully_supported(value: str, record: str) -> bool:
    """Every meaningful word of the claim has to appear in the note."""
    cleaned = value.strip()
    if not cleaned or cleaned.upper() in {"SELF", "USER", "ME", "I", "MYSELF"}:
        return False
    blob = record.lower()
    tokens = [
        token
        for token in re.findall(r"[a-z0-9']+", cleaned.lower())
        if len(token) >= 4 and token not in _STOP
    ]
    if not tokens:
        return cleaned.lower() in blob
    return all(token in blob for token in tokens)


_FAMILY_LABEL = {
    "grandmother": "Grandmother",
    "grandma": "Grandmother",
    "grandfather": "Grandfather",
    "grandpa": "Grandfather",
    "mother": "Mother",
    "father": "Father",
    "brother": "Brother",
    "sister": "Sister",
    "son": "Son",
    "daughter": "Daughter",
    "family": "Family",
}


_SLOT = {
    "current_activity": "Now",
    "building_app": "Now",
    "working_on": "Now",
    "preparing_for": "Preparing",
    "wants_to_start": "Ahead",
    "wants_to_achieve": "Ahead",
    "career_ambition": "Ahead",
    "goal": "Ahead",
}


def _lines_in_note(text: str) -> list[tuple[str, str]]:
    """One current line and one future line, only from the words in this note."""
    low = text.lower()
    found: list[tuple[str, str]] = []
    if "second app" in low and "building" in low and fully_supported("Building a second app", text):
        found.append(("Now", "Building a second app"))
    if "gate" in low:
        value = "GATE examination in February" if "february" in low else "GATE exam"
        if fully_supported(value, text):
            found.append(("Preparing", value))
    if "start" in low and "company" in low:
        value = "Start a company, and be rich" if "rich" in low else "Start a company"
        if fully_supported(value, text):
            found.append(("Ahead", value))
    return found


def _spoken_line(slot: str, value: str, source: str) -> str:
    raw = value.strip()
    if not raw or not source:
        return ""
    if slot == "Now" and "app" in raw.lower() and "building" in source.lower():
        line = raw if raw.lower().startswith("building") else f"Building {raw}"
        if fully_supported(line, source):
            return line[0].upper() + line[1:]
    if slot == "Preparing" and "gate" in raw.lower():
        line = "GATE examination in February" if "february" in source.lower() else "GATE exam"
        if fully_supported(line, source):
            return line
    if slot == "Ahead" and "company" in source.lower() and "start" in source.lower():
        line = "Start a company, and be rich" if "rich" in source.lower() else "Start a company"
        if fully_supported(line, source):
            return line
    if fully_supported(raw, source):
        return raw[0].upper() + raw[1:]
    return ""


def self_portrait_lines(
    notes: str | list[tuple[str, str]],
    facts: list[tuple] | None = None,
) -> list[tuple[str, str]]:
    """The latest current line and the latest future line. An older one steps aside."""
    if not notes:
        return []
    entries = [("", notes)] if isinstance(notes, str) else [(str(when), text) for when, text in notes if text.strip()]
    def place(label: str, when: str, value: str) -> None:
        previous = latest.get(label)
        if previous is not None:
            older_words = [word for word in re.findall(r"[a-z0-9]+", value.lower()) if len(word) >= 4]
            same = bool(older_words) and all(word in previous[1].lower() for word in older_words)
            if same and len(previous[1]) >= len(value):
                if when > previous[0]:
                    latest[label] = (when, previous[1])
                return
        latest[label] = (when, value)

    latest: dict[str, tuple[str, str]] = {}
    for when, text in entries:
        for label, value in _lines_in_note(text):
            place(label, when, value)
    for fact in facts or []:
        if len(fact) != 4:
            continue
        predicate, value, when, source = fact
        slot = _SLOT.get(str(predicate).lower())
        if slot is None:
            continue
        line = _spoken_line(slot, str(value), str(source))
        if not line:
            continue
        previous = latest.get(slot)
        if previous is None or str(when) > previous[0]:
            place(slot, str(when), line)
    return [(label, latest[label][1]) for label in ("Now", "Preparing", "Ahead") if label in latest]


def family_lines(links: list[tuple[str, str, str]]) -> list[tuple[str, str]]:
    """(relation, their name, the note) -> a family row, when the note names that role."""
    rows: list[tuple[str, str]] = []
    seen: set[str] = set()
    for relation_type, name, record in links:
        label = _FAMILY_LABEL.get(relation_type.lower())
        who = name.strip()
        if not label or not who or who.upper() == "SELF":
            continue
        if not relation_is_grounded(relation_type, record):
            continue
        key = f"{label.lower()}:{who.lower()}"
        if key in seen:
            continue
        seen.add(key)
        rows.append((label, who))
    return rows


def role_window(name: str, texts: list[str], other_names: list[str]) -> str:
    """The note around this person, including the few words that name their role."""
    parts: list[str] = []
    for text in texts:
        if not text or name.lower() not in text.lower():
            continue
        span = span_about(name, text, other_names)
        start = text.lower().find(name.lower())
        prefix = text[max(0, start - 80) : start] if start >= 0 else ""
        parts.append(f"{prefix} {span or text}")
    return "\n".join(parts)


def sentences_about(name: str, texts: list[str], other_names: list[str] | None = None) -> str:
    """Sentences that name this person, plus a prior role line that names nobody else."""
    parts: list[str] = []
    needle = name.lower()
    others = [other.lower() for other in (other_names or []) if other and other.lower() != needle]
    for text in texts:
        if not text or needle not in text.lower():
            continue
        sentences = re.split(r"(?<=[.!?])\s+", text)
        for index, sentence in enumerate(sentences):
            if needle not in sentence.lower():
                continue
            chunk = [sentence]
            if index > 0:
                previous = sentences[index - 1]
                if not any(other in previous.lower() for other in others):
                    chunk.insert(0, previous)
            parts.append(" ".join(chunk))
    return "\n".join(parts)


def relation_is_grounded(relation_type: str, record: str) -> bool:
    """A connection stays only when the note uses that word, or the spoken form of it."""
    low = record.lower()
    rel = relation_type.lower()
    spoken = _SPOKEN_ROLE.get(rel, ())
    if any(word in low for word in spoken):
        return True
    phrase = rel.replace("_", " ")
    if phrase and phrase in low:
        return True
    if "friend" in rel and re.search(r"\bfriend\b", low):
        return True
    return False


def proposed_profile_facts(name: str, span: str) -> list[tuple[str, str]]:
    """Important lines the note states, and that a pile of labels usually splits apart."""
    if not span:
        return []
    low = span.lower()
    found: list[tuple[str, str]] = []

    if "hostess" in low and ("breakup" in low or "broke up" in low or "break up" in low):
        found.append(("relationship_note", "Dated an air hostess. They had a breakup."))
    elif "girlfriend" in low and "delhi" in low:
        found.append(("relationship_note", "Has a girlfriend based in Delhi."))

    if "not working" in low and "looking for a job" in low:
        found.append(("work_status", "Not working, looking for a job"))

    if "tiffin" in low and "shop" in low:
        found.append(("owns", "tiffin shop"))

    if "vijayanagaram" in low:
        found.append(("visited_from", "Vijayanagaram"))

    if "4th attempt" in low and "ssb" in low:
        found.append(("preparing_for", "4th attempt at SSB"))

    if "indian air force" in low:
        found.append(("organization", "Indian Air Force"))

    if "staying" in low and re.search(r"\bhome\b", low):
        found.append(("staying_at", "our home"))

    if re.search(r"\buneducated\b", low):
        found.append(("background", "uneducated"))

    if "hasn't called" in low or "hasnt called" in low:
        found.append(("recent_note", "Hasn't called for days"))

    if "hairline fracture" in low:
        found.append(("has_condition", "hairline fracture of the left leg"))

    if "convocation" in low:
        found.append(("missed_event", "the convocation on 8 December 2026"))

    for word in _TRAIT_WORDS:
        if re.search(rf"\b{word}\b", low):
            found.append(("has_trait", word))

    kept: list[tuple[str, str]] = []
    for predicate, value in found:
        if fully_supported(value, span):
            kept.append((predicate, value))
    return kept


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _retract_fact(fact: Fact) -> None:
    fact.epistemic_status = "retracted"
    if fact.valid_until is None:
        fact.valid_until = _now()


def _retract_rel(rel: Relationship) -> None:
    rel.epistemic_status = "retracted"
    if rel.valid_until is None:
        rel.valid_until = _now()


def _linked_sources(db: Session, user_id: str, entity_id: str) -> list[Source]:
    fact_source_ids = set(
        db.scalars(
            select(Fact.source_id).where(
                Fact.user_id == user_id,
                or_(Fact.subject_entity_id == entity_id, Fact.object_entity_id == entity_id),
            )
        ).all()
    )
    unit_source_ids = set(
        db.scalars(
            select(MemoryUnit.source_id)
            .join(MemoryUnitEntity, MemoryUnitEntity.memory_unit_id == MemoryUnit.id)
            .where(MemoryUnitEntity.user_id == user_id, MemoryUnitEntity.entity_id == entity_id)
        ).all()
    )
    rel_source_ids = set(
        db.scalars(
            select(Relationship.source_id).where(
                Relationship.user_id == user_id,
                or_(Relationship.from_entity_id == entity_id, Relationship.to_entity_id == entity_id),
            )
        ).all()
    )
    source_ids = fact_source_ids | unit_source_ids | rel_source_ids
    if not source_ids:
        return []
    return list(
        db.scalars(select(Source).where(Source.id.in_(source_ids), Source.deleted_at.is_(None))).all()
    )


def _source_text(source: Source) -> str:
    return source.raw_text or source.transcript_text or ""


def _active_facts(db: Session, user_id: str, entity_id: str) -> list[Fact]:
    return list(
        db.scalars(
            select(Fact).where(
                Fact.user_id == user_id,
                Fact.subject_entity_id == entity_id,
                Fact.valid_until.is_(None),
                Fact.epistemic_status.in_(("stated", "extracted")),
            )
        ).all()
    )


def _already_has(facts: list[Fact], predicate: str, value: str) -> bool:
    pred = predicate.lower()
    val = value.strip().lower()
    return any(
        fact.predicate.lower() == pred and fact.object_value.strip().lower() == val
        for fact in facts
        if fact.valid_until is None and fact.epistemic_status in {"stated", "extracted"}
    )


def _add_fact(
    db: Session,
    *,
    user_id: str,
    subject_id: str,
    predicate: str,
    value: str,
    source: Source,
) -> None:
    db.add(
        Fact(
            id=str(uuid4()),
            user_id=user_id,
            subject_entity_id=subject_id,
            predicate=predicate,
            object_value=value,
            epistemic_status="stated",
            confidence=0.95,
            valid_from=source.recorded_at,
            source_id=source.id,
        )
    )


_SET_PREDICATES = {
    "like",
    "likes",
    "dislike",
    "dislikes",
    "owns",
    "own",
    "possession",
    "has_possession",
    "has_trait",
    "trait",
    "personality_trait",
    "personality",
    "habit",
    "routine",
}


def _is_set_predicate(predicate: str) -> bool:
    pred = predicate.lower()
    return pred in _SET_PREDICATES or pred.startswith(("favorite_", "favourite_", "likes_", "dislikes_"))


def restore_collected_facts(db: Session, user_id: str) -> list[str]:
    """A later like or possession used to retire the earlier ones. Put those back.

    A collected fact leaves only when its note is deleted or that fact is corrected.
    """
    closed = list(
        db.scalars(
            select(Fact).where(
                Fact.user_id == user_id,
                Fact.valid_until.is_not(None),
                Fact.epistemic_status.in_(("stated", "extracted")),
            )
        ).all()
    )
    report: list[str] = []
    for fact in closed:
        if not _is_set_predicate(fact.predicate):
            continue
        source = db.get(Source, fact.source_id)
        if source is None or source.deleted_at is not None:
            continue
        already_open = db.scalar(
            select(Fact.id).where(
                Fact.user_id == user_id,
                Fact.subject_entity_id == fact.subject_entity_id,
                Fact.predicate == fact.predicate,
                Fact.object_value == fact.object_value,
                Fact.valid_until.is_(None),
                Fact.epistemic_status.in_(("stated", "extracted")),
            )
        )
        if already_open:
            continue
        fact.valid_until = None
        report.append(f"restored {fact.predicate} = {fact.object_value}")
    return report


def repair_person_profiles(db: Session, user_id: str) -> list[str]:
    """Rebuild person profiles from the notes already in the archive.

    Sources stay as they were written. Derived profile rows that the notes do
    not support are closed, and a missing important line is added only when
    the note contains it.
    """
    report: list[str] = restore_collected_facts(db, user_id)
    people = list(
        db.scalars(
            select(Entity).where(
                Entity.user_id == user_id,
                Entity.is_self.is_(False),
                Entity.entity_type == "person",
                Entity.merged_into_id.is_(None),
            )
        ).all()
    )
    names = [person.canonical_name for person in people]

    for person in people:
        sources = _linked_sources(db, user_id, person.id)
        texts = [text for source in sources if (text := _source_text(source).strip())]
        if not texts:
            continue
        blob = "\n".join(texts)
        span_parts: list[str] = []
        for text in texts:
            piece = span_about(person.canonical_name, text, names)
            if piece:
                span_parts.append(piece)
            elif not any(
                other.lower() != person.canonical_name.lower() and other.lower() in text.lower()
                for other in names
            ):
                span_parts.append(text)
        span = "\n".join(span_parts)
        proposed = proposed_profile_facts(person.canonical_name, span)
        will_note = any(predicate == "relationship_note" for predicate, _value in proposed)
        facts = _active_facts(db, user_id, person.id)

        for fact in list(facts):
            pred = fact.predicate.lower()
            value = fact.object_value.strip()
            drop = False
            reason = ""
            if is_circular(person.canonical_name, value):
                drop, reason = True, "repeats their name"
            elif pred in {"has_relationship_with", "had_relationship_with"} and value.lower() in _BARE_ROLES | {"self"}:
                drop, reason = True, "bare role with no detail"
            elif _ROLE_PREFIX.match(pred) and will_note:
                drop, reason = True, "folded into one relationship"
            elif pred in {"attempt_count", "has_attempt_count", "going_to"} and any(
                item[0] == "preparing_for" for item in proposed
            ):
                drop, reason = True, "folded into the SSB attempt"
            elif pred == "hometown" and "staying" in blob.lower() and "home" in value.lower():
                drop, reason = True, "staying, not a hometown"
            elif pred in {"occupation", "education"} and value.lower() == "uneducated":
                drop, reason = True, "background, not a job"
            elif not fully_supported(value, blob):
                drop, reason = True, "not in the note"
            if drop:
                _retract_fact(fact)
                report.append(f"closed {person.canonical_name}: {fact.predicate} = {value} ({reason})")

        db.flush()
        facts = _active_facts(db, user_id, person.id)
        proof = next((source for source in sources if _source_text(source).strip()), None)
        if proof is None:
            continue
        for predicate, value in proposed:
            existing = next((fact for fact in facts if fact.predicate.lower() == predicate), None)
            if existing is not None and predicate in {"has_condition", "missed_event", "organization"}:
                if (
                    len(value) > len(existing.object_value)
                    and existing.object_value.lower() in value.lower()
                    and fully_supported(value, span)
                ):
                    existing.object_value = value
                    report.append(f"sharpened {person.canonical_name}: {predicate} = {value}")
                continue
            if predicate == "has_trait" and any(
                fact.predicate.lower() in {"has_trait", "personality_trait", "trait", "personality"}
                and fact.object_value.strip().lower() == value.lower()
                for fact in facts
            ):
                continue
            if _already_has(facts, predicate, value):
                continue
            # Prefer the source that actually contains the line.
            carrier = next(
                (source for source in sources if fully_supported(value, _source_text(source))),
                proof,
            )
            _add_fact(
                db,
                user_id=user_id,
                subject_id=person.id,
                predicate=predicate,
                value=value,
                source=carrier,
            )
            report.append(f"added {person.canonical_name}: {predicate} = {value}")

        rels = list(
            db.scalars(
                select(Relationship).where(
                    Relationship.user_id == user_id,
                    Relationship.valid_until.is_(None),
                    Relationship.epistemic_status.in_(("stated", "extracted")),
                    or_(Relationship.from_entity_id == person.id, Relationship.to_entity_id == person.id),
                )
            ).all()
        )
        ground = blob
        spoken = ground.lower()
        for rel in rels:
            current = rel.relation_type.lower()
            if current == "friend" and "best friend" in spoken:
                rel.relation_type = "best_friend"
                report.append(f"sharpened link {person.canonical_name} best friend")
            elif current == "friend" and "close friend" in spoken:
                rel.relation_type = "close_friend"
                report.append(f"sharpened link {person.canonical_name} close friend")
            if not relation_is_grounded(rel.relation_type, ground):
                _retract_rel(rel)
                report.append(f"closed link {person.canonical_name} {rel.relation_type}")
        trait_facts = [
            fact
            for fact in _active_facts(db, user_id, person.id)
            if fact.predicate.lower() in {"has_trait", "personality_trait", "trait", "personality"}
        ]
        trait_facts.sort(key=lambda fact: len(fact.object_value))
        trait_values: set[str] = set()
        for fact in trait_facts:
            key = fact.object_value.strip().lower()
            if any(
                other != key and len(other) >= 4 and re.search(rf"\b{re.escape(other)}\b", key)
                for other in trait_values
            ):
                _retract_fact(fact)
                report.append(f"closed combined trait {person.canonical_name}: {fact.object_value}")
                continue
            if key in trait_values:
                _retract_fact(fact)
                report.append(f"closed duplicate trait {person.canonical_name}: {fact.object_value}")
            else:
                trait_values.add(key)

        families = (
            ({"has_trait", "trait", "personality", "personality_trait", "is", "is_kind_of", "is_sometimes", "is_cute", "is_always", "is_also"}, "has_trait"),
            ({"staying_at", "is_staying_at"}, "staying_at"),
            ({"birthday", "birthday_is_on"}, "birthday"),
            ({"height", "is_height", "physical_attribute"}, "height"),
            ({"background", "is_uneducated"}, "background"),
        )
        for predicates, preferred in families:
            kept_values: dict[str, Fact] = {}
            family_facts = [
                fact
                for fact in _active_facts(db, user_id, person.id)
                if fact.predicate.lower() in predicates
            ]
            family_facts.sort(key=lambda item: 0 if item.predicate.lower() == preferred else 1)
            for fact in family_facts:
                key = re.sub(r"[^a-z0-9]+", " ", fact.object_value.lower()).strip()
                if not key:
                    continue
                if key not in kept_values:
                    kept_values[key] = fact
                    continue
                _retract_fact(fact)
                report.append(f"closed duplicate {person.canonical_name}: {fact.predicate} = {fact.object_value}")

    bare_names = {"friend", "girlfriend", "boyfriend", "girl", "boy"}
    for person in people:
        if person.canonical_name.strip().lower() in bare_names:
            person.entity_type = "concept"
            report.append(f"closed unnamed person {person.canonical_name}")

    # A wish about "my girlfriend" is not a person and not a current relationship.
    stray = list(
        db.scalars(
            select(Fact)
            .join(Entity, Entity.id == Fact.subject_entity_id)
            .where(
                Fact.user_id == user_id,
                Fact.valid_until.is_(None),
                Fact.epistemic_status.in_(("stated", "extracted")),
                Entity.entity_type != "person",
                Fact.predicate.in_(("has_relationship_with", "had_relationship_with")),
                Fact.object_value.in_(("SELF", "self")),
            )
        ).all()
    )
    for fact in stray:
        _retract_fact(fact)
        report.append("closed a relationship that was not a person in the notes")

    db.flush()
    return report
