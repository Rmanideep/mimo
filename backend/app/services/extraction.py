"""Memory extraction pipeline: segmentation, entity resolution, and bitemporal facts."""

from datetime import datetime, timedelta, timezone
import re
import time
from uuid import uuid4

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.database import fts_upsert_entity, fts_upsert_unit, vec_upsert_entity, vec_upsert_unit
from app.services.lifecycle import close_temporal_row
from app.models import (
    Entity,
    Event,
    Fact,
    IdentityCandidate,
    MemoryLink,
    MemoryUnit,
    MemoryUnitEntity,
    ProcessingRun,
    Relationship,
    Reminder,
    Source,
    User,
)
from app.services.profile_canon import repair_person_profiles
from app.services.llm import (
    LLMUnavailableError,
    active_chat_model,
    cosine_similarity,
    embed_text,
    call_accepting,
    extract_memory_from_photo,
    extract_structured_memory,
)


_GENERIC_STRANGER_NAMES = {
    "uncle", "aunt", "stranger", "guy", "man", "woman", "boy", "girl",
    "person", "someone", "anyone", "somebody", "random uncle", "random guy",
    "random person", "driver", "waiter", "shopkeeper", "air hostess",
}


def ensure_self_entity(db: Session, user_id: str) -> Entity:
    """Ensure the special SELF entity exists for the user's Self-Knowledge Graph."""
    self_ent = db.scalar(
        select(Entity).where(Entity.user_id == user_id, Entity.is_self.is_(True))
    )
    if self_ent is None:
        self_ent = Entity(
            id=str(uuid4()),
            user_id=user_id,
            entity_type="person",
            canonical_name="SELF",
            aliases=["I", "me", "my"],
            is_named=True,
            is_self=True,
        )
        db.add(self_ent)
        db.flush()
    return self_ent


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _clean_str(val: object) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "yes" if val else "no"
    return str(val).strip()


def _parse_iso_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


_REMINDER_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_REMINDER_WEEKDAYS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}


def _resolve_relative_due_at(
    raw_phrase: str | None,
    title: str,
    anchor: datetime,
) -> datetime | None:
    """Resolve phrases like 'by tomorrow', 'January 3rd', or '6 pm' anchored to anchor."""
    combined = f"{raw_phrase or ''} {title}".lower()
    if not combined.strip():
        return None
    base = _ensure_utc(anchor)
    target_date = None

    if re.search(r"\btomorrow\b", combined):
        target_date = (base + timedelta(days=1)).date()
    elif re.search(r"\b(today|tonight)\b", combined):
        target_date = base.date()
    else:
        in_days = re.search(r"\bin\s+(\d+)\s+days?\b", combined)
        if in_days:
            target_date = (base + timedelta(days=int(in_days.group(1)))).date()
        else:
            for wd_name, wd_idx in _REMINDER_WEEKDAYS.items():
                if re.search(rf"\b{wd_name}\b", combined):
                    delta = (wd_idx - base.weekday()) % 7
                    if delta == 0:
                        delta = 7
                    target_date = (base + timedelta(days=delta)).date()
                    break

    if target_date is None:
        m_pat = "|".join(_REMINDER_MONTHS.keys())
        m1 = re.search(rf"\b(\d{{1,2}})\s*(?:st|nd|rd|th)?\s+(?:of\s+)?({m_pat})\b", combined)
        m2 = re.search(rf"\b({m_pat})\s+(\d{{1,2}})\s*(?:st|nd|rd|th)?\b", combined)
        try:
            if m1:
                day_v, mon_v = int(m1.group(1)), _REMINDER_MONTHS[m1.group(2)]
                cand = base.date().replace(month=mon_v, day=day_v)
                if cand < base.date():
                    cand = cand.replace(year=cand.year + 1)
                target_date = cand
            elif m2:
                mon_v, day_v = _REMINDER_MONTHS[m2.group(1)], int(m2.group(2))
                cand = base.date().replace(month=mon_v, day=day_v)
                if cand < base.date():
                    cand = cand.replace(year=cand.year + 1)
                target_date = cand
        except ValueError:
            target_date = None

    if target_date is None:
        return None

    hour, minute = 9, 0
    if re.search(r"\btonight\b", combined):
        hour = 20
    tm = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)\b", combined)
    if tm:
        h = int(tm.group(1))
        minute = int(tm.group(2) or 0)
        ampm = tm.group(3).replace(".", "")
        if ampm == "pm" and h < 12:
            h += 12
        elif ampm == "am" and h == 12:
            h = 0
        hour = h
    return datetime(target_date.year, target_date.month, target_date.day, hour, minute, tzinfo=timezone.utc)


def _resolve_or_create_entity(
    db: Session,
    user_id: str,
    name: str,
    entity_type: str,
    is_named: bool,
    source_id: str,
    memory_unit_id: str,
) -> Entity:
    """Resolve an entity mention without silently merging ambiguous people."""
    cleaned = name.strip()
    if cleaned.upper() in {"SELF", "USER", "ME", "I", "MYSELF"}:
        return ensure_self_entity(db, user_id)

    user = db.get(User, user_id)
    if (
        user
        and user.display_name
        and entity_type == "person"
        and cleaned.lower() == user.display_name.strip().lower()
    ):
        return ensure_self_entity(db, user_id)

    non_person_words = (
        "deadline", "exam", "examination", "application", "syllabus",
        "appointment", "meeting", "task", "interview", "reminder", "schedule",
        "mimo", "memory palace",
    )
    object_words = (
        "bike", "car", "motorcycle", "scooter", "laptop", "macbook", "ipad",
        "iphone", "phone", "mobile", "mouse", "earphones", "watch", "watches",
        "book", "tonics", "portronics", "tejas", "aircraft", "jet",
        "guitar", "piano", "violin", "keyboard", "camera", "bag", "shoes",
    )
    if entity_type == "person" and any(
        re.search(rf"\b{re.escape(w)}\b", cleaned.lower()) for w in object_words
    ):
        entity_type = "object"
    if entity_type == "person" and (
        not is_named
        or cleaned.lower() in _GENERIC_STRANGER_NAMES
        or cleaned.lower().startswith(("random ", "some ", "unknown "))
        or "_" in cleaned
        or any(w in cleaned.lower() for w in non_person_words)
        or "'s " in cleaned.lower()
        or "’s " in cleaned.lower()
        or " and " in cleaned.lower()
    ):
        entity_type = "concept"
    if entity_type == "object" and any(
        w in cleaned.lower()
        for w in ("application", "form", "deadline", "exam", "syllabus", "position", "post", "job", "task")
    ):
        entity_type = "concept"

    active_entities = db.scalars(
        select(Entity).where(
            Entity.user_id == user_id,
            Entity.merged_into_id.is_(None),
            Entity.is_self.is_(False),
        )
    ).all()

    lowered = cleaned.lower()
    matches: list[Entity] = []
    for ent in active_entities:
        names = [ent.canonical_name.lower(), *(a.lower() for a in (ent.aliases or []))]
        if lowered in names and (ent.entity_type == entity_type or entity_type == "other"):
            matches.append(ent)

    if len(matches) == 1:
        _touch_entity(matches[0], cleaned)
        return matches[0]

    mention_vec = embed_text(cleaned)
    if mention_vec:
        best: Entity | None = None
        best_sim = 0.0
        for ent in active_entities:
            if ent.entity_type != entity_type and entity_type != "other":
                continue
            vec = ent.embedding
            if not vec:
                vec = embed_text(ent.canonical_name)
                if vec:
                    ent.embedding = vec
            if not vec:
                continue
            sim = cosine_similarity(mention_vec, vec)
            if sim > best_sim:
                best_sim = sim
                best = ent
        if best is not None and best_sim > 0.88:
            _touch_entity(best, cleaned)
            return best

    if entity_type == "person" and cleaned.islower():
        entity_type = "concept"

    if len(matches) >= 2 and entity_type == "person" and is_named:
        provisional = Entity(
            id=str(uuid4()),
            user_id=user_id,
            entity_type=entity_type,
            canonical_name=f"{cleaned} (Unresolved)",
            aliases=[cleaned],
            is_named=True,
            is_self=False,
        )
        db.add(provisional)
        db.flush()
        db.add(
            IdentityCandidate(
                id=str(uuid4()),
                user_id=user_id,
                mention_text=cleaned,
                entity_type=entity_type,
                candidate_entity_ids=[m.id for m in matches],
                provisional_entity_id=provisional.id,
                source_id=source_id,
                memory_unit_id=memory_unit_id,
                status="unresolved",
            )
        )
        return provisional

    created = Entity(
        id=str(uuid4()),
        user_id=user_id,
        entity_type=entity_type or "other",
        canonical_name=cleaned,
        aliases=[],
        is_named=is_named,
        is_self=False,
        embedding=mention_vec if "mention_vec" in locals() else embed_text(cleaned),
        room=_room_for_type(entity_type or "other"),
        strength=1.0,
        mention_count=1,
    )
    db.add(created)
    db.flush()
    fts_upsert_entity(db, created.id, user_id, created.canonical_name, created.aliases, created.description)
    vec_upsert_entity(db, created.id, created.embedding)
    return created


def _touch_entity(entity: Entity, mention: str) -> None:
    """Accumulate aliases and salience on a resolved canonical node."""
    aliases = list(entity.aliases or [])
    lowered = mention.strip().lower()
    if lowered and lowered != entity.canonical_name.lower() and lowered not in {a.lower() for a in aliases}:
        aliases.append(mention.strip())
        entity.aliases = aliases
    entity.mention_count = int(entity.mention_count or 0) + 1
    entity.strength = min(5.0, float(entity.strength or 1.0) + 0.15)


def _room_for_type(entity_type: str) -> str:
    mapping = {
        "person": "Personal",
        "place": "Personal",
        "organization": "Work",
        "skill": "Work",
        "goal": "Ideas",
        "concept": "Ideas",
        "book": "Ideas",
        "object": "Personal",
        "movie": "Personal",
    }
    return mapping.get((entity_type or "other").lower(), "Personal")


def _claim_was_stated(status: str | None) -> bool:
    """Profile rows are stated records. Inferred and uncertain claims are not written."""
    return (status or "stated").strip().lower() in {"stated", "extracted"}


def _evidenced_relation(rel_type: str, record_text: str) -> str | None:
    """Keep a relationship only when the recording names that role.

    A broader label such as "family" is stored as the role the user actually said
    ("grandma") so the profile does not replace their words with a guess.
    """
    record = record_text.lower()
    spellings = {
        "grandmother": ("grandmother", "grandma"),
        "grandfather": ("grandfather", "grandpa"),
        "mother": ("mother", "mom"),
        "father": ("father", "dad"),
    }
    tokens = [
        token
        for token in re.findall(r"[a-z0-9']+", rel_type.lower())
        if len(token) >= 4 and token not in {"with", "from", "that", "this", "have", "been"}
    ]
    spoken: list[str] = []
    for token in tokens:
        match = next((option for option in spellings.get(token, (token,)) if option in record), None)
        if match is None:
            spoken = []
            break
        spoken.append(match)
    if spoken:
        return "_".join(spoken)
    if rel_type.lower() in {"family", "relative"}:
        for role in (
            "grandmother",
            "grandfather",
            "grandma",
            "grandpa",
            "mother",
            "father",
            "brother",
            "sister",
            "cousin",
            "uncle",
            "aunt",
            "husband",
            "wife",
            "daughter",
        ):
            if role in record:
                return role
    return None


def _pronoun_person(db: Session, source: Source, record_text: str):
    from app.services.learning import bound_pronoun_person

    return bound_pronoun_person(db, source.user_id, record_text, source.id)


def _pronoun_binds_name(db: Session, source: Source, name: str, record_text: str) -> bool:
    person = _pronoun_person(db, source, record_text)
    if person is None:
        return False
    labels = [person.canonical_name, *(person.aliases or [])]
    return name.strip().lower() in {label.strip().lower() for label in labels if label}


def _subject_named_in_record(db: Session, user_id: str, name: str, record_text: str) -> bool:
    """True when the note says this name, or a nickname already stored for that person."""
    if re.search(rf"\b{re.escape(name)}\b", record_text or "", flags=re.IGNORECASE):
        return True
    low = name.strip().lower()
    people = db.scalars(
        select(Entity).where(
            Entity.user_id == user_id,
            Entity.entity_type == "person",
            Entity.is_self.is_(False),
            Entity.merged_into_id.is_(None),
        )
    ).all()
    for person in people:
        labels = [person.canonical_name, *(person.aliases or [])]
        if low not in {label.strip().lower() for label in labels if label}:
            continue
        for label in labels:
            if label and re.search(rf"\b{re.escape(label)}\b", record_text or "", flags=re.IGNORECASE):
                return True
    return False


def _supported_by_record(value: str, record_text: str) -> bool:
    """A claim is kept only when the record itself contains it.

    ATOM and MedKGent both lose precision when the model writes a plausible fact
    that the source never said. This check is deterministic and ignores which model ran.
    """
    cleaned = value.strip()
    if not cleaned or cleaned.upper() in {"SELF", "USER", "ME", "I", "MYSELF"}:
        return True
    record = record_text.lower()
    tokens = [
        token
        for token in re.findall(r"[a-z0-9']+", cleaned.lower())
        if len(token) >= 4 and token not in {"self", "user", "with", "from", "that", "this", "have", "been", "your"}
    ]
    if not tokens:
        return cleaned.lower() in record
    return any(token in record for token in tokens)


def _compute_importance(unit_data: dict) -> float:
    """Compute a deterministic salience score in [0.1, 1.0] (Generative Agents / LightMem)."""
    raw = unit_data.get("importance")
    if isinstance(raw, (int, float)):
        base = max(0.1, min(1.0, float(raw)))
    else:
        base = 0.35

    facts_count = len(unit_data.get("facts") or [])
    rels_count = len(unit_data.get("relationships") or [])
    events = unit_data.get("events") or []
    milestone_bonus = 0.2 if any(e.get("event_type") in {"milestone", "decision"} for e in events) else 0.0
    density_bonus = min(0.35, 0.08 * facts_count + 0.08 * rels_count + 0.1 * len(events))
    return round(min(1.0, max(base, 0.35 + density_bonus + milestone_bonus)), 2)


def _link_unit_to_entity(
    db: Session,
    user_id: str,
    memory_unit_id: str,
    entity: Entity,
    role: str,
    seen_pairs: set[tuple[str, str]],
) -> None:
    """Record a HippoRAG 2 bipartite MemoryUnit <-> Entity edge."""
    pair = (memory_unit_id, entity.id)
    if pair in seen_pairs:
        return
    seen_pairs.add(pair)
    db.add(
        MemoryUnitEntity(
            id=str(uuid4()),
            user_id=user_id,
            memory_unit_id=memory_unit_id,
            entity_id=entity.id,
            role=role,
        )
    )


def _create_amem_links(
    db: Session,
    user_id: str,
    new_unit: MemoryUnit,
    linked_entities: list[Entity],
    superseded_unit_ids: list[str],
) -> None:
    """Create A-Mem Zettelkasten dynamic associative links to historical MemoryUnits."""
    linked_targets: dict[str, tuple[str, float, str]] = {}

    for old_uid in superseded_unit_ids:
        if old_uid and old_uid != new_unit.id:
            linked_targets[old_uid] = ("state_update", 1.0, "Supersedes earlier state")

    non_self_ids = [e.id for e in linked_entities if not e.is_self]
    if non_self_ids:
        shared_rows = db.scalars(
            select(MemoryUnitEntity).where(
                MemoryUnitEntity.user_id == user_id,
                MemoryUnitEntity.entity_id.in_(non_self_ids),
                MemoryUnitEntity.memory_unit_id != new_unit.id,
            )
        ).all()
        counts: dict[str, int] = {}
        for row in shared_rows:
            counts[row.memory_unit_id] = counts.get(row.memory_unit_id, 0) + 1
        for other_uid, count in counts.items():
            other_unit = db.get(MemoryUnit, other_uid)
            if other_unit is None or other_unit.source_id == new_unit.source_id:
                continue
            if other_uid not in linked_targets:
                weight = round(min(0.95, 0.4 + 0.2 * count), 2)
                linked_targets[other_uid] = (
                    "shared_entity",
                    weight,
                    f"Shares {count} entity reference(s)",
                )

    if new_unit.embedding:
        from app.services.semantic_links import semantic_neighbor_scores

        for other_uid, sim in semantic_neighbor_scores(db, user_id, new_unit):
            if other_uid in linked_targets:
                continue
            linked_targets[other_uid] = (
                "semantic_neighbor",
                round(sim, 3),
                f"These memories share a close meaning ({sim:.2f}).",
            )

    for target_uid, (ltype, weight, reason) in linked_targets.items():
        db.add(
            MemoryLink(
                id=str(uuid4()),
                user_id=user_id,
                from_unit_id=new_unit.id,
                to_unit_id=target_uid,
                link_type=ltype,
                weight=weight,
                reason=reason,
                connection_reason=reason,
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
    """These can hold many values at once. A new one does not retire the others."""
    pred = predicate.lower()
    if pred in _SET_PREDICATES:
        return True
    return pred.startswith(("favorite_", "favourite_", "likes_", "dislikes_"))


def _upsert_bitemporal_fact(
    db: Session,
    user_id: str,
    subject_id: str,
    predicate: str,
    object_value: str,
    object_entity_id: str | None,
    epistemic_status: str,
    confidence: float,
    valid_from: datetime,
    source_id: str,
    memory_unit_id: str,
) -> tuple[Fact, list[str]]:
    # Semantic containment deduplication: avoid adding subset/redundant facts on the same entity
    # (e.g. skip "leg" when "hairline fracture in left leg" already exists).
    obj_low = object_value.strip().lower()
    all_subject_active = db.scalars(
        select(Fact).where(
            Fact.user_id == user_id,
            Fact.subject_entity_id == subject_id,
            Fact.valid_until.is_(None),
            Fact.epistemic_status != "retracted",
        )
    ).all()
    for existing in all_subject_active:
        ex_low = existing.object_value.strip().lower()
        if not ex_low or len(obj_low) < 2:
            continue
        if existing.source_id == source_id and re.search(rf"\b{re.escape(obj_low)}\b", ex_low):
            existing.confidence = max(existing.confidence, confidence)
            return existing, []
        if existing.source_id == source_id and len(ex_low) >= 2 and re.search(rf"\b{re.escape(ex_low)}\b", obj_low):
            existing.predicate = predicate
            existing.object_value = object_value
            existing.confidence = max(existing.confidence, confidence)
            if object_entity_id:
                existing.object_entity_id = object_entity_id
            return existing, []

    family = _predicate_family(predicate)
    family_preds = _PREDICATE_FAMILIES.get(family, {predicate.lower()})
    active_facts = db.scalars(
        select(Fact).where(
            Fact.user_id == user_id,
            Fact.subject_entity_id == subject_id,
            Fact.valid_until.is_(None),
            Fact.epistemic_status != "retracted",
        )
    ).all()
    active_facts = [f for f in active_facts if f.predicate.lower() in family_preds or f.predicate == predicate]

    superseded_units: list[str] = []
    for old in active_facts:
        if old.object_value.strip().lower() == object_value.strip().lower():
            old.confidence = max(old.confidence, confidence)
            old.strength = min(5.0, float(old.strength or 1.0) + 0.2)
            if object_entity_id and not old.object_entity_id:
                old.object_entity_id = object_entity_id
            if old.source_id == source_id or not _is_set_predicate(predicate):
                return old, superseded_units
            continue
        if _is_set_predicate(predicate):
            continue
        if _ensure_utc(valid_from) >= _ensure_utc(old.valid_from):
            close_temporal_row(old, valid_from)
            old.reason = f"Superseded by {object_value}"
            if old.memory_unit_id:
                superseded_units.append(old.memory_unit_id)

    fact = Fact(
        id=str(uuid4()),
        user_id=user_id,
        subject_entity_id=subject_id,
        predicate=predicate,
        object_value=object_value,
        object_entity_id=object_entity_id,
        epistemic_status=epistemic_status,
        confidence=confidence,
        valid_from=valid_from,
        valid_until=None,
        source_id=source_id,
        memory_unit_id=memory_unit_id,
        strength=max(1.0, confidence),
        reason=f"{predicate} = {object_value}",
    )
    db.add(fact)
    return fact, superseded_units


_PREDICATE_FAMILIES: dict[str, set[str]] = {
    "residence": {"lives_in", "live_in", "city", "located_in", "moved_to", "home", "resides_in", "based_in"},
    "work": {"works_at", "works_for", "employed_at", "job", "occupation", "employer", "company"},
    "career_ambition": {"career_ambition", "ambition", "career_goal"},
}


def _predicate_family(predicate: str) -> str:
    pred = (predicate or "").strip().lower()
    for family, members in _PREDICATE_FAMILIES.items():
        if pred in members:
            return family
    return pred


def _build_recent_extraction_context(db: Session, user_id: str, current_source_id: str) -> str:
    """Build compact context of known people, recent generic placeholders, and recent memories."""
    active = db.scalars(
        select(Entity)
        .where(
            Entity.user_id == user_id,
            Entity.merged_into_id.is_(None),
            Entity.is_self.is_(False),
        )
        .order_by(Entity.created_at.desc())
    ).all()

    known_people: list[str] = []
    generic_mentions: list[str] = []
    for ent in active:
        low = ent.canonical_name.lower()
        if ent.entity_type == "person" and ent.is_named and len(known_people) < 25:
            aliases = [a for a in (ent.aliases or []) if a and a.lower() != low]
            known_people.append(f"{ent.canonical_name} ({', '.join(aliases)})" if aliases else ent.canonical_name)
        elif ent.entity_type == "concept" and len(generic_mentions) < 10 and (
            not ent.is_named
            or low in _GENERIC_STRANGER_NAMES
            or low.startswith(("random ", "some ", "unknown "))
            or low.endswith(("'s son", "'s daughter", "'s wife", "'s husband", "'s girlfriend", "'s boyfriend"))
        ):
            generic_mentions.append(ent.canonical_name)

    recent_units = db.scalars(
        select(MemoryUnit)
        .where(
            MemoryUnit.user_id == user_id,
            MemoryUnit.source_id != current_source_id,
        )
        .order_by(MemoryUnit.created_at.desc())
        .limit(5)
    ).all()

    parts: list[str] = []
    if known_people:
        parts.append("Known people: " + ", ".join(known_people))
    if generic_mentions:
        parts.append("Recent unnamed/generic mentions: " + ", ".join(generic_mentions))
    if recent_units:
        parts.append("Recent memories:\n" + "\n".join(f"- {u.content_text[:180]}" for u in recent_units))
    return "\n".join(parts)


def _merge_generic_entity_into(db: Session, user_id: str, generic_name: str, target: Entity) -> None:
    """Merge an earlier generic/unnamed placeholder entity (e.g. 'uncle') into a named entity."""
    g_low = generic_name.strip().lower()
    if not g_low or g_low == target.canonical_name.lower():
        return
    candidates = db.scalars(
        select(Entity).where(
            Entity.user_id == user_id,
            Entity.merged_into_id.is_(None),
            Entity.is_self.is_(False),
            Entity.id != target.id,
        )
    ).all()
    for ent in candidates:
        e_low = ent.canonical_name.strip().lower()
        is_generic = (
            not ent.is_named
            or ent.entity_type == "concept"
            or e_low in _GENERIC_STRANGER_NAMES
            or e_low.startswith(("random ", "some ", "unknown "))
        )
        if not is_generic:
            continue
        if e_low != g_low and not (g_low in _GENERIC_STRANGER_NAMES and e_low == f"random {g_low}"):
            continue

        for fact in db.scalars(select(Fact).where(Fact.subject_entity_id == ent.id)).all():
            fact.subject_entity_id = target.id
        for fact in db.scalars(select(Fact).where(Fact.object_entity_id == ent.id)).all():
            fact.object_entity_id = target.id
        for rel in db.scalars(select(Relationship).where(Relationship.from_entity_id == ent.id)).all():
            rel.from_entity_id = target.id
        for rel in db.scalars(select(Relationship).where(Relationship.to_entity_id == ent.id)).all():
            rel.to_entity_id = target.id
        existing_target_unit_ids = set(
            db.scalars(
                select(MemoryUnitEntity.memory_unit_id).where(MemoryUnitEntity.entity_id == target.id)
            ).all()
        )
        for link in db.scalars(select(MemoryUnitEntity).where(MemoryUnitEntity.entity_id == ent.id)).all():
            if link.memory_unit_id not in existing_target_unit_ids:
                link.entity_id = target.id
                existing_target_unit_ids.add(link.memory_unit_id)
            else:
                db.delete(link)
        ent.merged_into_id = target.id
        db.flush()


def _demote_indirect_new_people(
    db: Session,
    user_id: str,
    self_ent: Entity,
    newly_created_person_ids: set[str],
    entity_map: dict[str, Entity],
) -> None:
    """Ensure indirectly mentioned people (e.g. someone's son/girlfriend) don't get standalone People profiles."""
    if not newly_created_person_ids:
        return
    indirect_rel_types = {
        "father", "mother", "parent", "son", "daughter", "child",
        "husband", "wife", "spouse", "partner", "girlfriend", "boyfriend",
        "cousin", "cousin_of", "brother", "sister", "sibling",
    }
    indirect_fact_preds = {
        "has_son", "son", "has_daughter", "daughter", "has_child", "child",
        "has_wife", "wife", "has_husband", "husband", "has_partner", "partner",
        "girlfriend", "boyfriend", "has_relationship_with",
    }
    for ent in list(entity_map.values()):
        if ent.id not in newly_created_person_ids or ent.entity_type != "person":
            continue
        has_self_link = db.scalar(
            select(Relationship.id).where(
                Relationship.user_id == user_id,
                Relationship.valid_until.is_(None),
                (
                    ((Relationship.from_entity_id == self_ent.id) & (Relationship.to_entity_id == ent.id))
                    | ((Relationship.from_entity_id == ent.id) & (Relationship.to_entity_id == self_ent.id))
                ),
            )
        )
        if has_self_link is not None:
            continue
        inbound_rels = db.scalars(
            select(Relationship).where(
                Relationship.user_id == user_id,
                Relationship.to_entity_id == ent.id,
                Relationship.from_entity_id != self_ent.id,
                Relationship.valid_until.is_(None),
            )
        ).all()
        inbound_facts = db.scalars(
            select(Fact).where(
                Fact.user_id == user_id,
                Fact.object_entity_id == ent.id,
                Fact.subject_entity_id != self_ent.id,
                Fact.valid_until.is_(None),
            )
        ).all()
        has_indirect_parent = any(
            r.relation_type.lower() in indirect_rel_types for r in inbound_rels
        ) or any(
            f.predicate.lower() in indirect_fact_preds for f in inbound_facts
        )
        if has_indirect_parent:
            ent.entity_type = "concept"
            db.flush()


def extract_photo_knowledge(
    db: Session,
    source: Source,
    photo_bytes: bytes,
    mime_type: str = "image/jpeg",
) -> bool:
    """Extract structured knowledge from an attached photo via Gemini Vision and merge into the graph."""
    caption = (source.raw_text or source.transcript_text or "").strip() or None
    payload = extract_memory_from_photo(
        photo_bytes, caption, source.recorded_at.isoformat(), mime_type=mime_type
    )
    if not payload or not (payload.get("memory_units") or []):
        return False
    vision = "\n".join(
        str(unit.get("content_text") or "").strip()
        for unit in payload.get("memory_units") or []
        if str(unit.get("content_text") or "").strip()
    )
    grounding = "\n".join(part for part in (caption or "", vision) if part)
    return extract_source_knowledge(
        db, source, override_payload=payload, grounding_text=grounding or None
    )


def extract_source_knowledge(
    db: Session,
    source: Source,
    override_payload: dict | None = None,
    grounding_text: str | None = None,
) -> bool:
    """Run structured extraction + embedding on a Source's text/transcript.

    Returns True if extraction succeeded, False if skipped/failed.
    """
    text = (source.original_text or source.raw_text or source.transcript_text or "").strip()
    from app.services.note_tidy import save_tidied_note, tidy_for_extraction

    protected = [
        entity.canonical_name
        for entity in db.scalars(
            select(Entity).where(Entity.user_id == source.user_id, Entity.merged_into_id.is_(None))
        ).all()
    ]
    tidied = tidy_for_extraction(text, protected)
    save_tidied_note(source, tidied)
    record_text = (grounding_text if grounding_text is not None else text).strip()
    text = (tidied or text).strip()
    if not text and override_payload is None:
        return False

    existing_units = db.scalar(select(MemoryUnit.id).where(MemoryUnit.source_id == source.id))
    if existing_units:
        from app.services.ingestion import reset_source_knowledge_graph

        reset_source_knowledge_graph(db, source.user_id, source.id)

    started = time.perf_counter()
    source.processing_status = "extracting"
    db.commit()

    if override_payload is not None:
        payload = override_payload
    else:
        recent_context = _build_recent_extraction_context(db, source.user_id, source.id)
        owner = db.get(User, source.user_id)
        prefs = (owner.settings_json or {}) if owner else {}
        try:
            payload = call_accepting(
                extract_structured_memory,
                tidied,
                source.recorded_at.isoformat(),
                recent_context=recent_context,
                provider=prefs.get("llm_provider") or None,
                model=prefs.get("llm_model") or None,
            )
        except LLMUnavailableError as exc:
            source.processing_status = "transcribed"
            source.processing_error = str(exc)
            db.add(
                ProcessingRun(
                    source_id=source.id,
                    stage="extract",
                    model_name=active_chat_model(),
                    status="skipped",
                    error_message=str(exc),
                )
            )
            db.commit()
            return False

    units = payload.get("memory_units") or []
    self_ent = ensure_self_entity(db, source.user_id)
    preexisting_person_ids = set(
        db.scalars(
            select(Entity.id).where(
                Entity.user_id == source.user_id,
                Entity.entity_type == "person",
                Entity.merged_into_id.is_(None),
            )
        ).all()
    )

    def _norm_rem(title: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()

    existing_pending_keys = {
        _norm_rem(r.title)
        for r in db.scalars(
            select(Reminder).where(Reminder.user_id == source.user_id, Reminder.status == "pending")
        ).all()
    }
    created_reminder = bool(
        db.scalar(select(Reminder.id).where(Reminder.source_id == source.id))
    )

    for idx, unit_data in enumerate(units):
        unit_text = _clean_str(unit_data.get("content_text")) or text
        event_dt = _parse_iso_datetime(unit_data.get("event_time_iso"))
        unit_id = str(uuid4())
        unit = MemoryUnit(
            id=unit_id,
            user_id=source.user_id,
            source_id=source.id,
            unit_index=idx,
            content_text=unit_text,
            knowledge_domain=unit_data.get("knowledge_domain") or "mixed",
            event_time_start=event_dt,
            time_precision=unit_data.get("time_precision") or "exact",
            raw_time_phrase=unit_data.get("raw_time_phrase"),
            importance_score=_compute_importance(unit_data),
            embedding=embed_text(unit_text),
        )
        db.add(unit)
        db.flush()
        fts_upsert_unit(db, unit.id, source.user_id, unit.content_text)
        vec_upsert_unit(db, unit.id, unit.embedding)

        seen_unit_entities: set[tuple[str, str]] = set()
        superseded_unit_ids: list[str] = []
        entity_map: dict[str, Entity] = {}
        for ent_data in unit_data.get("entities") or []:
            ent_name = _clean_str(ent_data.get("name"))
            if not ent_name or not (
                _supported_by_record(ent_name, record_text)
                or _pronoun_binds_name(db, source, ent_name, record_text)
            ):
                continue
            raw_type = ent_data.get("type") or "other"
            if raw_type == "person" and ent_data.get("personally_known") is False:
                raw_type = "concept"
            resolved = _resolve_or_create_entity(
                db=db,
                user_id=source.user_id,
                name=ent_name,
                entity_type=raw_type,
                is_named=bool(ent_data.get("is_named", True)),
                source_id=source.id,
                memory_unit_id=unit_id,
            )
            replaces_name = _clean_str(ent_data.get("replaces_or_names"))
            if replaces_name:
                _merge_generic_entity_into(db, source.user_id, replaces_name, resolved)
            entity_map[ent_name.lower()] = resolved
            _link_unit_to_entity(db, source.user_id, unit_id, resolved, "mentioned", seen_unit_entities)

        def get_or_resolve(name: str, default_type: str = "other", role: str = "mentioned") -> Entity:
            key = name.strip().lower()
            if key in entity_map:
                ent = entity_map[key]
                _link_unit_to_entity(db, source.user_id, unit_id, ent, role, seen_unit_entities)
                return ent
            ent = _resolve_or_create_entity(
                db=db,
                user_id=source.user_id,
                name=name,
                entity_type=default_type,
                is_named=True,
                source_id=source.id,
                memory_unit_id=unit_id,
            )
            entity_map[key] = ent
            _link_unit_to_entity(db, source.user_id, unit_id, ent, role, seen_unit_entities)
            return ent

        valid_from = event_dt or source.recorded_at

        user_obj = db.get(User, source.user_id)
        owner_possessive = (
            f"{user_obj.display_name.strip()}'s"
            if user_obj and user_obj.display_name and user_obj.display_name.strip()
            else "your"
        )

        for fact_data in unit_data.get("facts") or []:
            subj_name = _clean_str(fact_data.get("subject")) or "SELF"
            predicate = _clean_str(fact_data.get("predicate"))
            obj_val = _clean_str(fact_data.get("object_value"))
            if obj_val:
                obj_val = re.sub(r"\b(?:the\s+)?user(?:'s|’s)\b", owner_possessive, obj_val, flags=re.IGNORECASE)
            if not predicate or not obj_val or obj_val.lower() in {"true", "false", "none", "null", "n/a", "unknown_type", "unknown", "unspecified"}:
                continue
            if "timeframe" in predicate.lower():
                continue
            if obj_val.lower() in {"yes", "no"} and predicate.lower() != "mentioned":
                continue
            if predicate.lower() in {"has_trait", "trait"} and obj_val.lower() in {
                "great", "good", "nice", "fine", "okay", "ok", "cool", "awesome",
            }:
                continue
            if re.search(r"(?:_cost|_fee|_fees|_price|_budget|_amount)$", predicate.lower()) or (
                subj_name.upper() != "SELF"
                and predicate.lower().startswith(("son_education_", "daughter_education_"))
            ):
                continue
            if predicate.lower() in {"long_term_goal", "current_goal", "goal"} and re.fullmatch(
                r"(?:\d+\s*(?:to|-)\s*\d+\s*(?:days?|weeks?|months?|years?)|\d+\s*(?:days?|weeks?|months?|years?))",
                obj_val.lower(),
            ):
                continue
            if not _claim_was_stated(fact_data.get("epistemic_status")):
                continue
            if not _supported_by_record(obj_val, record_text):
                continue
            poss_match = re.match(r"^(.+?)(?:'s|’s)\s+([A-Za-z0-9_ ]+)$", subj_name)
            if poss_match:
                subj_name = poss_match.group(1).strip()
                rel_prefix = poss_match.group(2).strip().lower().replace(" ", "_")
                if not predicate.lower().startswith(rel_prefix):
                    predicate = f"{rel_prefix}_{predicate}"
            if subj_name.upper() in {"SHE", "HER", "HE", "HIM", "THEY", "THEM"}:
                bound = _pronoun_person(db, source, record_text or "")
                if bound is None:
                    continue
                subj_name = bound.canonical_name
            # A fact stays on a person only when this recording says their name
            # or a nickname already saved for them. A shared shop is not a nickname.
            # A pronoun note may use the one person named in the capture just before it.
            if subj_name.upper() not in {"SELF", "USER", "ME", "I", "MYSELF"} and not (
                _subject_named_in_record(db, source.user_id, subj_name, record_text or "")
                or _pronoun_binds_name(db, source, subj_name, record_text or "")
            ):
                continue
            subj_ent = get_or_resolve(subj_name, "other", role="subject")
            obj_ent_name = _clean_str(fact_data.get("object_entity"))
            obj_ent = get_or_resolve(obj_ent_name, role="object") if obj_ent_name else None
            if obj_ent is None and obj_val.lower() in entity_map:
                obj_ent = entity_map[obj_val.lower()]
            if obj_ent and obj_ent.entity_type == "person" and predicate.lower() in {"author", "written_by", "authored_by", "by"}:
                obj_ent.entity_type = "author"
            _fact, superseded = _upsert_bitemporal_fact(
                db=db,
                user_id=source.user_id,
                subject_id=subj_ent.id,
                predicate=predicate,
                object_value=obj_val,
                object_entity_id=obj_ent.id if obj_ent else None,
                epistemic_status=fact_data.get("epistemic_status") or "stated",
                confidence=float(fact_data.get("confidence", 0.9)),
                valid_from=valid_from,
                source_id=source.id,
                memory_unit_id=unit_id,
            )
            superseded_unit_ids.extend(superseded)
            if predicate.lower() in {"nickname", "alias", "aka", "also_known_as", "called", "has_nickname"}:
                aliases = list(subj_ent.aliases or [])
                if obj_val.lower() not in {a.lower() for a in aliases} and obj_val.lower() != subj_ent.canonical_name.lower():
                    aliases.append(obj_val)
                    subj_ent.aliases = aliases

        for rel_data in unit_data.get("relationships") or []:
            from_name = _clean_str(rel_data.get("from"))
            to_name = _clean_str(rel_data.get("to"))
            rel_type = _clean_str(rel_data.get("relation_type"))
            if not from_name or not to_name or not rel_type:
                continue
            if from_name.lower() in {"mimo", "memory palace"}:
                from_name = "SELF"
            if to_name.lower() in {"mimo", "memory palace"}:
                to_name = "SELF"
            if from_name.upper() == "SELF" and to_name.upper() == "SELF":
                continue
            if not _claim_was_stated(rel_data.get("epistemic_status")):
                continue
            if not _supported_by_record(from_name, record_text) or not _supported_by_record(to_name, record_text):
                continue
            evidenced = _evidenced_relation(rel_type, record_text)
            if evidenced is None:
                continue
            rel_type = evidenced
            from_ent = get_or_resolve(from_name, "person", role="subject")
            to_ent = get_or_resolve(to_name, "other", role="object")
            if from_ent.id == to_ent.id:
                continue
            if rel_type.lower() in {"written_by", "authored_by"} and to_ent.entity_type == "person":
                to_ent.entity_type = "author"
            if rel_type.lower() in {"author_of", "wrote"} and from_ent.entity_type == "person":
                from_ent.entity_type = "author"

            rel_low = rel_type.lower()
            if rel_low in {"met", "spoke_with", "talked_to", "visited", "knows"} or rel_low.startswith("met_"):
                continue
            if any(
                bad in rel_low
                for bad in ("will_", "play", "activity", "invited", "ate", "called", "bought", "going_")
            ):
                continue

            social_tier = {
                "acquaintance": 1,
                "friend": 2,
                "close_friend": 3,
                "best_friend": 4,
            }
            partner_tier = {
                "girlfriend": 1,
                "boyfriend": 1,
                "partner": 2,
                "fiance": 2,
                "fiancee": 2,
                "spouse": 3,
                "wife": 3,
                "husband": 3,
            }

            existing_pair = db.scalars(
                select(Relationship).where(
                    Relationship.user_id == source.user_id,
                    Relationship.from_entity_id == from_ent.id,
                    Relationship.to_entity_id == to_ent.id,
                    Relationship.valid_until.is_(None),
                )
            ).all()
            if rel_low in social_tier and any(
                r.relation_type.lower() in social_tier and social_tier[r.relation_type.lower()] > social_tier[rel_low]
                for r in existing_pair
            ):
                continue
            if rel_low == "acquaintance" and any(
                r.relation_type.lower() in {"colleague", "family"} for r in existing_pair
            ):
                continue
            if rel_low in partner_tier and any(
                r.relation_type.lower() in partner_tier and partner_tier[r.relation_type.lower()] > partner_tier[rel_low]
                for r in existing_pair
            ):
                continue

            existing_rel = next((r for r in existing_pair if r.relation_type.lower() == rel_low), None)
            if existing_rel is not None:
                existing_rel.confidence = max(existing_rel.confidence, float(rel_data.get("confidence", 0.9)))
                continue

            # Supersede lower-tier active relationships (Zep bi-temporal edge invalidation)
            if rel_low in social_tier:
                for old_r in existing_pair:
                    if old_r.relation_type.lower() in social_tier and social_tier[old_r.relation_type.lower()] < social_tier[rel_low]:
                        close_temporal_row(old_r, valid_from)
            if rel_low in partner_tier:
                for old_r in existing_pair:
                    if old_r.relation_type.lower() in partner_tier and partner_tier[old_r.relation_type.lower()] < partner_tier[rel_low]:
                        close_temporal_row(old_r, valid_from)
            db.add(
                Relationship(
                    id=str(uuid4()),
                    user_id=source.user_id,
                    from_entity_id=from_ent.id,
                    to_entity_id=to_ent.id,
                    relation_type=rel_type,
                    epistemic_status=rel_data.get("epistemic_status") or "stated",
                    confidence=float(rel_data.get("confidence", 0.9)),
                    valid_from=valid_from,
                    source_id=source.id,
                    memory_unit_id=unit_id,
                    strength=max(1.0, float(rel_data.get("confidence", 0.9))),
                    reason=f"{from_ent.canonical_name} {rel_type} {to_ent.canonical_name}",
                )
            )

        for ev_data in unit_data.get("events") or []:
            ev_title = _clean_str(ev_data.get("title"))
            if not ev_title:
                continue
            loc_name = _clean_str(ev_data.get("location"))
            loc_ent = get_or_resolve(loc_name, "place", role="location") if loc_name else None
            db.add(
                Event(
                    id=str(uuid4()),
                    user_id=source.user_id,
                    title=ev_title,
                    event_type=ev_data.get("event_type") or "experience",
                    status=ev_data.get("status") or "occurred",
                    occurred_start=event_dt or source.recorded_at,
                    time_precision=unit.time_precision,
                    location_entity_id=loc_ent.id if loc_ent else None,
                    source_id=source.id,
                    memory_unit_id=unit_id,
                )
            )

        newly_created_person_ids = {
            e.id
            for e in entity_map.values()
            if e.entity_type == "person" and e.id not in preexisting_person_ids
        }
        db.flush()
        _demote_indirect_new_people(
            db=db,
            user_id=source.user_id,
            self_ent=self_ent,
            newly_created_person_ids=newly_created_person_ids,
            entity_map=entity_map,
        )

        _create_amem_links(
            db=db,
            user_id=source.user_id,
            new_unit=unit,
            linked_entities=list(entity_map.values()),
            superseded_unit_ids=superseded_unit_ids,
        )

        if not created_reminder:
            for rem_data in unit_data.get("reminders") or []:
                rem_title = _clean_str(rem_data.get("title"))
                if rem_title and _norm_rem(rem_title) not in existing_pending_keys:
                    due_dt = _parse_iso_datetime(rem_data.get("due_at_iso")) or _resolve_relative_due_at(
                        rem_data.get("raw_time_phrase"), rem_title, source.recorded_at
                    )
                    db.add(
                        Reminder(
                            id=str(uuid4()),
                            user_id=source.user_id,
                            source_id=source.id,
                            title=rem_title[:255],
                            raw_time_phrase=rem_data.get("raw_time_phrase"),
                            due_at=due_dt,
                            status="pending",
                        )
                    )
                    db.flush()
                    existing_pending_keys.add(_norm_rem(rem_title))
                    created_reminder = True
                    break

    # Deterministic fallback: only if the LLM extracted zero reminders for this Source
    if not created_reminder:
        m = re.search(r"\bremind\s+me\s+(?:to\s+)?([^.!?]+)", text, flags=re.IGNORECASE)
        if not m:
            m = re.search(
                r"\b(?:need\s+to|have\s+to|must)\s+([^.!?]+?\b(?:by|on|before)\s+(?:tomorrow|today|tonight|monday|tuesday|wednesday|thursday|friday|saturday|sunday|january|february|march|april|may|june|july|august|september|october|november|december|\d)[^.!?]*)",
                text,
                flags=re.IGNORECASE,
            )
        if m:
            phrase = m.group(1).strip()
            if phrase and _norm_rem(phrase) not in existing_pending_keys:
                db.add(
                    Reminder(
                        id=str(uuid4()),
                        user_id=source.user_id,
                        source_id=source.id,
                        title=phrase[:255],
                        due_at=_resolve_relative_due_at(phrase, phrase, source.recorded_at),
                        status="pending",
                    )
                )

    from app.services.emotions import tag_source_emotions
    from app.services.learning import absorb_record
    from app.services.llm import LLMUnavailableError as EmotionTagUnavailable

    try:
        tag_source_emotions(db, source, force=True)
    except EmotionTagUnavailable:
        source.emotion_tags = None

    absorb_record(db, source.user_id, text, source.id)
    repair_person_profiles(db, source.user_id)
    from app.services.graph_index import refresh_graph_links

    refresh_graph_links(db, source.user_id)

    source.processing_status = "extracted"
    source.processing_error = None
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    db.add(
        ProcessingRun(
            source_id=source.id,
            stage="extract",
            model_name=active_chat_model(),
            status="succeeded",
            duration_ms=elapsed_ms,
        )
    )
    db.commit()
    return True
