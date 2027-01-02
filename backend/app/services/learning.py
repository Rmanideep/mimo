"""Turn an edit or a plain statement into graph facts.

A recording stays unchanged. When the user states a nickname, a birthday,
or another simple fact — in Ask, in a note, or on a profile — the person
it names is updated, and a nickname pulls the other profile in with it.
"""

from datetime import datetime, timezone
import re
from uuid import uuid4

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.models import Entity, Event, Fact, MemoryUnitEntity, Relationship, Source

_MONTH_DATE = (
    r"(?:january|february|march|april|may|june|july|august|september|"
    r"october|november|december)\s+\d{1,2}(?:st|nd|rd|th)?"
)
_NAME = r"[a-z]{2,}"
_NOT_A_PERSON = {
    "his", "her", "their", "its", "him", "she", "they", "you", "the", "and", "my", "our",
    "which", "what", "this", "that", "called", "as",
}
_QUESTION_START = re.compile(
    r"^(?:what|when|where|who|why|how|am|do|did|does|is|are|can|could|whats|where's)\b",
    re.IGNORECASE,
)


def _title(word: str) -> str:
    cleaned = word.strip().strip("'")
    if not cleaned:
        return ""
    return cleaned[:1].upper() + cleaned[1:]


def parse_statements(text: str) -> list[dict]:
    """Facts a person stated outright. Questions stay questions."""
    raw = (text or "").strip()
    if len(raw) < 8:
        return []
    low = raw.lower()
    tells_a_fact = any(token in low for token in ("nickname", "birthday is", "also called", "known as", "works as"))
    if _QUESTION_START.match(low) and not tells_a_fact:
        return []

    found: list[dict] = []

    def add(item: dict) -> None:
        if item not in found and item.get("person") and (item.get("alias") or item.get("value")):
            found.append(item)

    def person_name(raw: str) -> str:
        if raw.lower() in _NOT_A_PERSON:
            return ""
        return _title(raw)

    for match in re.finditer(rf"\b({_NAME})(?:'s)?\s+nickname\s+is\s+({_NAME})\b", low):
        add({"kind": "nickname", "person": person_name(match.group(1)), "alias": _title(match.group(2))})
    for match in re.finditer(rf"\b({_NAME})\s+is\s+({_NAME})(?:'s)?\s+nickname\b", low):
        add({"kind": "nickname", "person": person_name(match.group(2)), "alias": _title(match.group(1))})
    for match in re.finditer(
        rf"\b({_NAME})\s+is\s+(?:also\s+)?(?:called|known as)(?:\s+as)?\s+({_NAME})\b",
        low,
    ):
        add({"kind": "nickname", "person": person_name(match.group(1)), "alias": _title(match.group(2))})
    for match in re.finditer(rf"\b({_NAME})(?:'s)?\s+birthday\s+is\s+(?:on\s+)?({_MONTH_DATE})\b", low):
        add({"kind": "fact", "person": person_name(match.group(1)), "predicate": "birthday", "value": _title(match.group(2))})
    for match in re.finditer(rf"\b({_NAME})\s+works\s+as\s+(?:an?\s+)?([a-z][a-z ]{{2,40}})", low):
        add({"kind": "fact", "person": person_name(match.group(1)), "predicate": "occupation", "value": match.group(2).strip()})

    # "Mani ... his birthday is on January 3rd" names one person in that sentence.
    for sentence in re.split(r"(?<=[.!?])\s+", raw):
        date = re.search(rf"\bbirthday\s+is\s+(?:on\s+)?({_MONTH_DATE})\b", sentence, flags=re.IGNORECASE)
        if not date:
            continue
        names = []
        for name in re.findall(r"\b[A-Z][a-z]{2,}\b", sentence):
            if re.search(rf"\b{name}\s+shop\b", sentence):
                continue
            if name.lower() in {"his", "her", "the", "and"} or name.lower() in {
                "january", "february", "march", "april", "may", "june", "july",
                "august", "september", "october", "november", "december",
            }:
                continue
            if name not in names:
                names.append(name)
        if len(names) == 1:
            add({"kind": "fact", "person": names[0], "predicate": "birthday", "value": _title(date.group(1))})
    return found


def _active_people(db: Session, user_id: str) -> list[Entity]:
    return list(
        db.scalars(
            select(Entity).where(
                Entity.user_id == user_id,
                Entity.entity_type == "person",
                Entity.is_self.is_(False),
                Entity.merged_into_id.is_(None),
            )
        ).all()
    )


def find_person(db: Session, user_id: str, name: str) -> Entity | None:
    """The one person who uses this name or nickname. Two matches stay unresolved."""
    low = name.strip().lower()
    if not low:
        return None
    exact: list[Entity] = []
    aliased: list[Entity] = []
    for person in _active_people(db, user_id):
        if person.canonical_name.strip().lower() == low:
            exact.append(person)
        elif low in {alias.strip().lower() for alias in (person.aliases or []) if alias}:
            aliased.append(person)
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        return None
    if len(aliased) == 1:
        return aliased[0]
    return None


def _ensure_person(db: Session, user_id: str, name: str) -> Entity:
    found = find_person(db, user_id, name)
    if found is not None:
        return found
    created = Entity(
        id=str(uuid4()),
        user_id=user_id,
        entity_type="person",
        canonical_name=name.strip(),
        aliases=[],
        is_named=True,
        is_self=False,
    )
    db.add(created)
    db.flush()
    return created


def fold_person_into(db: Session, user_id: str, source_ent: Entity, target_ent: Entity) -> None:
    """Move one person's facts onto another and keep the old name as a nickname."""
    if source_ent.id == target_ent.id or source_ent.is_self or target_ent.is_self:
        return
    aliases = [*(target_ent.aliases or []), source_ent.canonical_name, *(source_ent.aliases or [])]
    kept: list[str] = []
    seen: set[str] = set()
    for alias in aliases:
        if not alias or alias.strip().lower() == target_ent.canonical_name.lower():
            continue
        key = alias.strip().lower()
        if key in seen:
            continue
        seen.add(key)
        kept.append(alias.strip())
    target_ent.aliases = kept
    if not target_ent.avatar_url and source_ent.avatar_url:
        target_ent.avatar_url = source_ent.avatar_url
    if not target_ent.description and source_ent.description:
        target_ent.description = source_ent.description

    for fact in db.scalars(select(Fact).where(Fact.user_id == user_id, Fact.subject_entity_id == source_ent.id)).all():
        fact.subject_entity_id = target_ent.id
    for fact in db.scalars(select(Fact).where(Fact.user_id == user_id, Fact.object_entity_id == source_ent.id)).all():
        fact.object_entity_id = target_ent.id
    for event in db.scalars(select(Event).where(Event.user_id == user_id, Event.location_entity_id == source_ent.id)).all():
        event.location_entity_id = target_ent.id
    for rel in db.scalars(
        select(Relationship).where(Relationship.user_id == user_id, Relationship.from_entity_id == source_ent.id)
    ).all():
        rel.from_entity_id = target_ent.id
    for rel in db.scalars(
        select(Relationship).where(Relationship.user_id == user_id, Relationship.to_entity_id == source_ent.id)
    ).all():
        rel.to_entity_id = target_ent.id
    for link in db.scalars(select(MemoryUnitEntity).where(MemoryUnitEntity.entity_id == source_ent.id)).all():
        exists = db.scalar(
            select(MemoryUnitEntity).where(
                MemoryUnitEntity.memory_unit_id == link.memory_unit_id,
                MemoryUnitEntity.entity_id == target_ent.id,
            )
        )
        if exists:
            db.delete(link)
        else:
            link.entity_id = target_ent.id

    source_ent.merged_into_id = target_ent.id
    db.flush()

    seen: set[tuple[str, str]] = set()
    for fact in db.scalars(
        select(Fact)
        .where(Fact.user_id == user_id, Fact.subject_entity_id == target_ent.id, Fact.valid_until.is_(None))
        .order_by(Fact.confidence.desc(), Fact.valid_from.desc())
    ).all():
        key = (fact.predicate.lower(), fact.object_value.strip().lower())
        if key in seen:
            db.delete(fact)
        else:
            seen.add(key)

    seen_rels: set[tuple[str, str, str]] = set()
    for rel in db.scalars(
        select(Relationship)
        .where(
            Relationship.user_id == user_id,
            Relationship.valid_until.is_(None),
            or_(Relationship.from_entity_id == target_ent.id, Relationship.to_entity_id == target_ent.id),
        )
        .order_by(Relationship.confidence.desc(), Relationship.valid_from.desc())
    ).all():
        key = (rel.from_entity_id, rel.to_entity_id, rel.relation_type.lower())
        if key in seen_rels:
            db.delete(rel)
        else:
            seen_rels.add(key)
    db.flush()


def _add_alias(person: Entity, alias: str) -> None:
    cleaned = alias.strip()
    if not cleaned or cleaned.lower() == person.canonical_name.lower():
        return
    aliases = list(person.aliases or [])
    if cleaned.lower() not in {item.lower() for item in aliases}:
        aliases.append(cleaned)
        person.aliases = aliases


def _add_fact(db: Session, user_id: str, person: Entity, predicate: str, value: str, source_id: str) -> None:
    existing = db.scalars(
        select(Fact).where(
            Fact.user_id == user_id,
            Fact.subject_entity_id == person.id,
            Fact.predicate == predicate,
            Fact.valid_until.is_(None),
        )
    ).all()
    for fact in existing:
        if fact.object_value.strip().lower() == value.strip().lower():
            return
    from app.services.lifecycle import close_temporal_row

    now = datetime.now(timezone.utc)
    set_preds = {"like", "likes", "dislike", "dislikes", "owns", "habit", "has_trait"}
    if predicate.lower() not in set_preds and not predicate.lower().startswith(("favorite_", "likes_")):
        for fact in existing:
            close_temporal_row(fact, now)
            fact.reason = f"Superseded by {value.strip()}"
    db.add(
        Fact(
            id=str(uuid4()),
            user_id=user_id,
            subject_entity_id=person.id,
            predicate=predicate,
            object_value=value.strip(),
            epistemic_status="stated",
            confidence=1.0,
            valid_from=now,
            source_id=source_id,
            strength=1.0,
            reason=f"{predicate} = {value.strip()}",
        )
    )


def link_nickname(db: Session, user_id: str, person_name: str, alias: str, source_id: str) -> Entity:
    """Record a nickname and bring a separate profile with that name along."""
    person = _ensure_person(db, user_id, person_name)
    other = find_person(db, user_id, alias)
    if other is not None and other.id != person.id and other.canonical_name.lower() == alias.lower():
        fold_person_into(db, user_id, other, person)
    elif other is not None and other.id != person.id and person.canonical_name.lower() == alias.lower():
        fold_person_into(db, user_id, person, other)
        person = other
    _add_alias(person, alias)
    _add_fact(db, user_id, person, "nickname", alias, source_id)
    db.flush()
    return person


# A film is a movie. Construction stores that once, so a later question can count movies.
_WORK_KINDS = {"movie": "movie", "movies": "movie", "film": "movie", "films": "movie"}
_WORK_TITLE = re.compile(
    r"\b(movie|movies|film|films)\b(?:\s+[a-z0-9'-]+){0,6}\s+(?:called|named)(?:\s+as)?\s+"
    r"(.+?)(?=\s+on\s+[a-z]|\s+which\s+is|\s+starring|\s+because|[.!?,]|$)",
    re.IGNORECASE,
)
_WATCH_PREDICATES = ("watching", "watched", "rewatching", "rewatched")
_STARRING = re.compile(r"\bstarring\s+(.+?)(?:\.|$)", re.IGNORECASE)


def _clean_title(raw: str) -> str:
    title = re.sub(r"\s+", " ", raw).strip(" .,-")
    title = re.sub(r"^(?:a|an|the)\s+", "", title, flags=re.IGNORECASE)
    return title.strip()


def _ensure_work(db: Session, user_id: str, title: str) -> Entity:
    low = title.lower()
    for work in db.scalars(
        select(Entity).where(
            Entity.user_id == user_id,
            Entity.entity_type == "movie",
            Entity.merged_into_id.is_(None),
        )
    ).all():
        if work.canonical_name.strip().lower() == low:
            return work
    work = Entity(
        id=str(uuid4()),
        user_id=user_id,
        entity_type="movie",
        canonical_name=title,
        aliases=[],
        is_named=True,
        is_self=False,
    )
    db.add(work)
    db.flush()
    return work


def file_works(db: Session, user_id: str, text: str, source_id: str) -> list[Entity]:
    """File each named movie or film as a movie the user is watching."""
    filed: list[Entity] = []
    if not text or not _WORK_TITLE.search(text):
        return filed
    person = ensure_self_person(db, user_id)
    for match in _WORK_TITLE.finditer(text):
        if match.group(1).lower() not in _WORK_KINDS:
            continue
        title = _clean_title(match.group(2))
        if len(title) < 2:
            continue
        work = _ensure_work(db, user_id, title)
        existing = db.scalars(
            select(Fact).where(
                Fact.user_id == user_id,
                Fact.subject_entity_id == person.id,
                Fact.valid_until.is_(None),
                Fact.predicate.in_(_WATCH_PREDICATES),
            )
        ).all()
        linked = None
        for fact in existing:
            if fact.object_value.strip().lower() == title.lower() or fact.object_entity_id == work.id:
                linked = fact
                break
        if linked is None:
            db.add(
                Fact(
                    id=str(uuid4()),
                    user_id=user_id,
                    subject_entity_id=person.id,
                    predicate="watching",
                    object_value=title,
                    object_entity_id=work.id,
                    epistemic_status="stated",
                    confidence=0.9,
                    valid_from=datetime.now(timezone.utc),
                    source_id=source_id,
                )
            )
        else:
            linked.object_entity_id = work.id
            linked.object_value = title
        tail = text[match.end() :]
        starring = _STARRING.search(tail)
        if starring:
            for credit in re.split(r"\s+and\s+|,\s*", starring.group(1)):
                name = re.sub(r"\s+", " ", credit).strip(" .,-")
                if len(name) < 2:
                    continue
                already = db.scalars(
                    select(Fact).where(
                        Fact.user_id == user_id,
                        Fact.subject_entity_id == work.id,
                        Fact.predicate == "starring",
                        Fact.valid_until.is_(None),
                    )
                ).all()
                if any(fact.object_value.strip().lower() == name.lower() for fact in already):
                    continue
                db.add(
                    Fact(
                        id=str(uuid4()),
                        user_id=user_id,
                        subject_entity_id=work.id,
                        predicate="starring",
                        object_value=name,
                        epistemic_status="stated",
                        confidence=0.9,
                        valid_from=datetime.now(timezone.utc),
                        source_id=source_id,
                    )
                )
        filed.append(work)
    if filed:
        db.flush()
    return filed


_NAMED_ROLES = ("girlfriend", "boyfriend", "wife", "husband")


def file_named_roles(db: Session, user_id: str, text: str, source_id: str) -> list[Relationship]:
    """A sentence that names 'my girlfriend, Kasak' is a relationship. A wish with no name is not."""
    filed: list[Relationship] = []
    if not text:
        return filed
    self_person = None
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        for role in _NAMED_ROLES:
            found = re.search(
                rf"\bmy {role},?\s+((?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*))",
                sentence,
            )
            if found is None:
                found = re.search(
                    rf"\b((?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*))\s+is\s+my\s+{role}\b",
                    sentence,
                )
            if found is None:
                continue
            name = found.group(1).strip()
            if len(name) < 2 or name.lower() in _NOT_A_PERSON:
                continue
            if self_person is None:
                self_person = ensure_self_person(db, user_id)
            person = find_person(db, user_id, name) or _ensure_person(db, user_id, name)
            already = db.scalars(
                select(Relationship).where(
                    Relationship.user_id == user_id,
                    Relationship.valid_until.is_(None),
                    Relationship.relation_type == role,
                    or_(
                        (Relationship.from_entity_id == self_person.id) & (Relationship.to_entity_id == person.id),
                        (Relationship.from_entity_id == person.id) & (Relationship.to_entity_id == self_person.id),
                    ),
                )
            ).first()
            if already is not None:
                filed.append(already)
                continue
            link = Relationship(
                id=str(uuid4()),
                user_id=user_id,
                from_entity_id=self_person.id,
                to_entity_id=person.id,
                relation_type=role,
                epistemic_status="stated",
                confidence=0.9,
                valid_from=datetime.now(timezone.utc),
                source_id=source_id,
            )
            db.add(link)
            filed.append(link)
    if filed:
        db.flush()
    return filed


def _source_text(source: Source) -> str:
    return (source.original_text or source.raw_text or source.transcript_text or "").strip()


def _people_named_in(db: Session, user_id: str, text: str) -> list[Entity]:
    found: list[Entity] = []
    blob = text or ""
    for person in _active_people(db, user_id):
        labels = [person.canonical_name, *(person.aliases or [])]
        if any(label and re.search(rf"\b{re.escape(label)}\b", blob, flags=re.IGNORECASE) for label in labels):
            found.append(person)
    return found


def bound_pronoun_person(db: Session, user_id: str, text: str, source_id: str) -> Entity | None:
    """'She is short too' belongs to the one person named in the note just before it."""
    if not text or not re.search(r"\b(she|her|hers|he|him|his)\b", text, flags=re.IGNORECASE):
        return None
    if _people_named_in(db, user_id, text):
        return None
    current = db.get(Source, source_id)
    if current is None:
        return None
    previous = db.scalar(
        select(Source)
        .where(
            Source.user_id == user_id,
            Source.deleted_at.is_(None),
            Source.superseded_by_id.is_(None),
            Source.source_type != "chat",
            Source.id != source_id,
            Source.recorded_at <= current.recorded_at,
        )
        .order_by(Source.recorded_at.desc(), Source.id.desc())
    )
    if previous is None:
        return None
    named = _people_named_in(db, user_id, _source_text(previous))
    if len(named) != 1:
        return None
    return named[0]


def file_person_qualities(db: Session, user_id: str, text: str, source_id: str) -> None:
    """'She's beautiful. She's five feet six inches.' belongs to the person just named."""
    if not text:
        return
    current: Entity | None = bound_pronoun_person(db, user_id, text, source_id)
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        named = re.search(
            r"\bmy (?:girlfriend|boyfriend|wife|husband),?\s+((?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*))",
            sentence,
        )
        if named:
            current = find_person(db, user_id, named.group(1)) or _ensure_person(db, user_id, named.group(1))
        else:
            named_people = _people_named_in(db, user_id, sentence)
            if len(named_people) == 1:
                current = named_people[0]
        described = re.search(r"\b(?:she|he)(?:'s| is)\s+(.+)", sentence, flags=re.IGNORECASE)
        if described is None or current is None:
            smell = re.search(r"\bhow (?:she|he) used to smell\b", sentence, flags=re.IGNORECASE)
            if smell and current is not None:
                _add_fact(db, user_id, current, "description", "how she used to smell", source_id)
            continue
        value = re.sub(r"^(?:but\s+)", "", described.group(1).strip(" ."), flags=re.IGNORECASE).strip()
        if len(value) < 2:
            continue
        if re.search(r"\b(?:feet|foot|inches|inch|cm|tall)\b", value, flags=re.IGNORECASE):
            _add_fact(db, user_id, current, "height", value, source_id)
        else:
            _add_fact(db, user_id, current, "description", value, source_id)


def absorb_record(db: Session, user_id: str, text: str, source_id: str) -> list[dict]:
    """Write the plain facts in a note onto the graph: people, and works they watched."""
    statements = parse_statements(text)
    for item in statements:
        if item["kind"] == "nickname":
            link_nickname(db, user_id, item["person"], item["alias"], source_id)
        else:
            person = find_person(db, user_id, item["person"]) or _ensure_person(db, user_id, item["person"])
            _add_fact(db, user_id, person, item["predicate"], item["value"], source_id)
    file_works(db, user_id, text, source_id)
    file_named_roles(db, user_id, text, source_id)
    file_person_qualities(db, user_id, text, source_id)
    from app.services.graph_index import refresh_graph_links

    refresh_graph_links(db, user_id)
    return statements


def statement_reply(statements: list[dict]) -> str:
    if not statements:
        return ""
    return "Got it."


def ensure_manual_source(db: Session, user_id: str) -> Source:
    """One note that holds edits made on a profile, not the original recording."""
    found = db.scalar(
        select(Source).where(Source.user_id == user_id, Source.client_id == "manual-profile-edits")
    )
    if found is not None:
        return found
    found = Source(
        id=str(uuid4()),
        user_id=user_id,
        client_id="manual-profile-edits",
        source_type="text",
        title="Profile edits",
        raw_text="Profile edits",
        content_hash="manual-profile-edits",
        processing_status="extracted",
    )
    db.add(found)
    db.flush()
    return found


def note_user_edit(
    db: Session,
    user_id: str,
    person: Entity,
    predicate: str,
    value: str,
    fact: Fact | None = None,
) -> Fact:
    """A profile or fact edit becomes the fact Ask uses, ahead of the old note."""
    source = ensure_manual_source(db, user_id)
    label = predicate.replace("_", " ")
    who = "You" if person.is_self or person.canonical_name.upper() == "SELF" else person.canonical_name
    line = f"{who}'s {label} is {value.strip()}."
    body = source.raw_text or ""
    if line not in body:
        source.raw_text = (body.rstrip() + "\n" + line).strip()
    if fact is None:
        fact = Fact(
            id=str(uuid4()),
            user_id=user_id,
            subject_entity_id=person.id,
            predicate=predicate,
            object_value=value.strip(),
            epistemic_status="stated",
            confidence=1.0,
            valid_from=datetime.now(timezone.utc),
            source_id=source.id,
        )
        db.add(fact)
    fact.predicate = predicate
    fact.object_value = value.strip()
    fact.epistemic_status = "stated"
    fact.confidence = 1.0
    fact.valid_until = None
    fact.source_id = source.id
    if predicate in {"nickname", "alias", "aka", "also_known_as"}:
        other = find_person(db, user_id, value)
        if other is not None and other.id != person.id and other.canonical_name.lower() == value.strip().lower():
            fold_person_into(db, user_id, other, person)
        _add_alias(person, value.strip())
    from app.services.graph_index import refresh_graph_links

    refresh_graph_links(db, user_id)
    return fact


def retract_fact(fact: Fact, db: Session | None = None) -> None:
    fact.epistemic_status = "retracted"
    if fact.valid_until is None:
        fact.valid_until = datetime.now(timezone.utc)
    if db is not None:
        from app.services.graph_index import refresh_graph_links

        refresh_graph_links(db, fact.user_id)


def ensure_self_person(db: Session, user_id: str) -> Entity:
    found = db.scalar(
        select(Entity).where(
            Entity.user_id == user_id,
            Entity.is_self.is_(True),
            Entity.merged_into_id.is_(None),
        )
    )
    if found is not None:
        return found
    found = Entity(
        id=str(uuid4()),
        user_id=user_id,
        entity_type="person",
        canonical_name="SELF",
        aliases=["I", "me", "my"],
        is_named=True,
        is_self=True,
    )
    db.add(found)
    db.flush()
    return found


def sync_self_profile(db: Session, user_id: str, display_name: str | None, gender: str | None, date_of_birth: str | None) -> None:
    """Name, gender, and birthday saved on your profile become your facts."""
    person = ensure_self_person(db, user_id)
    fields = {"name": display_name, "gender": gender, "birthday": date_of_birth}
    for predicate, raw in fields.items():
        current = db.scalars(
            select(Fact).where(
                Fact.user_id == user_id,
                Fact.subject_entity_id == person.id,
                Fact.predicate == predicate,
                Fact.valid_until.is_(None),
            )
        ).all()
        value = (raw or "").strip()
        if not value:
            for fact in current:
                retract_fact(fact)
            continue
        kept = current[0] if current else None
        for extra in current[1:]:
            retract_fact(extra)
        note_user_edit(db, user_id, person, predicate, value, fact=kept)


def fold_aliases(db: Session, user_id: str, person: Entity) -> None:
    """A nickname saved on a profile pulls in a separate person of that name."""
    for alias in list(person.aliases or []):
        other = find_person(db, user_id, alias)
        if other is None or other.id == person.id:
            continue
        if other.canonical_name.strip().lower() == alias.strip().lower():
            fold_person_into(db, user_id, other, person)
