"""Subject-bound evidence and a sufficient-context gate for Ask.

A personal archive answers from recorded facts. The language model is used
only to phrase those facts. These checks follow published work on grounded
question answering:

- Sufficient Context (Joren et al., ICLR 2025): context is sufficient only
  when a diligent reader could answer from it. Larger models often invent
  instead of abstaining when context is insufficient, so sufficiency is
  checked before generation.
- Self-RAG (Asai et al., ICLR 2024): keep a retrieved passage only when it
  is relevant, and keep a generation only when it is supported.
- CRAG (Yan et al., 2024): discard irrelevant retrieval and refine the rest
  into precise evidence strips.
- RetinaQA (ACL 2024) and KGQA entity linking: bind the question to an
  entity and a slot. A missing entity or an empty slot is unanswerable.
- AIS (Rashkin et al., Computational Linguistics 2023): a reply is
  attributable only when a hearer can affirm "According to P, s."
- FActScore (Min et al., EMNLP 2023): every atomic claim in the reply must
  be supported by the identified knowledge source.
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import re

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.models import Entity, Fact, Relationship, Source
from app.services.lifecycle import visible_source_ids
from app.services.profile_canon import sentences_about

_STOP = {
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "did", "does", "do", "is", "are", "was", "were", "have", "has", "had",
    "the", "a", "an", "and", "too", "also", "in", "on", "at", "to", "for", "of",
    "with", "about", "abt", "my", "me", "i", "myself", "you", "your", "yourself",
    "any", "someone", "anyone", "that", "this", "there", "can", "could", "would",
    "should", "tell", "know", "say", "said", "please", "pls", "currently", "now",
    "today", "am", "asking", "whats", "it", "its", "he", "him", "his", "she",
    "her", "they", "them", "their", "memory", "memories", "record", "recorded",
    "right", "got", "there", "more", "else", "detail", "details", "explain",
    "elaborate", "notice", "recurring", "kept", "why", "say", "use", "used",
    "using", "pick", "picked", "love", "happen", "happened", "much", "cost",
    "costed", "get", "give", "given", "gave", "dint", "didnt", "dont",
    "miss", "missed",
}

_ROLE_GROUPS = (
    {"grandma", "grandmother"},
    {"grandpa", "grandfather"},
    {"mom", "mother"},
    {"dad", "father"},
    {"brother"},
    {"sister"},
    {"son"},
    {"daughter"},
    {"wife"},
    {"husband"},
    {"girlfriend"},
    {"boyfriend"},
    {"friend", "best friend", "close friend", "very close friend"},
)

_ASKED_ROLES = (
    "best friend",
    "close friend",
    "very close friend",
    "girlfriend",
    "boyfriend",
    "grandmother",
    "grandfather",
    "grandma",
    "grandpa",
    "husband",
    "wife",
    "brother",
    "sister",
    "mother",
    "father",
    "mom",
    "dad",
    "friends",
    "friend",
    "grandmothers",
    "grandfathers",
    "grandmas",
    "grandpas",
)

_WORD_GROUPS = (
    {"phone", "mobile", "nokia"},
    {"fly", "flies", "flying", "plane", "aircraft", "jet", "pilot"},
    {"bike", "bicycle", "motorcycle", "enfield"},
    {"laptop", "macbook", "computer"},
    {"call", "called", "calling"},
    {"book", "books", "novel"},
    {"like", "likes", "liked", "liking"},
    {"maggi", "maggie"},
    {"habit", "habits"},
    {"break", "breakup", "broke"},
    {"family", "relatives", "grandma", "grandmother", "grandpa", "grandfather", "mother", "father", "mom", "dad", "brother", "sister"},
)

_PERSONALITY_MARKERS = {
    "personality",
    "trait",
    "traits",
    "character",
    "has_trait",
    "personality_trait",
    "describes_self_as",
}
_LIKE_MARKERS = {
    "like",
    "likes",
    "liked",
    "interest",
    "enjoys",
    "loves",
    "favorite",
    "favourite",
    "preference",
    "likes_to",
}

_DISCOURSE = {
    "records", "record", "recorded", "recording", "memories", "memory",
    "specifically", "described", "describes", "noted", "mention", "mentioned",
    "mentioning", "another", "only", "other", "line", "lines", "garbled",
    "carry", "real", "anything", "else", "from", "hold", "holds", "you've",
    "that's", "thats", "there's", "theres", "doesn't", "doesnt", "can't",
    "cannot",     "being", "while", "about", "their", "there",
    "made", "filed", "place", "beyond", "more", "once", "through",
    "threads", "alongside", "separate", "simply", "show", "shows",
    "most", "around", "same", "person", "nothing", "whether",
    "overall", "settle", "broke", "guessed", "support", "thought",
}

_FIRST_PERSON = re.compile(r"\b(i|i'm|im|i am|my|me|myself)\b", re.IGNORECASE)
_SELF_ASK = re.compile(
    r"\b(my|myself|am i|do i|did i|have i|was i|are my|about me|abt me|who am i)\b",
    re.IGNORECASE,
)
_BROAD_ASK = re.compile(
    r"\b(who is|who's|tell me about|what do you know|describe|everything about)\b",
    re.IGNORECASE,
)


@dataclass
class GroundedPack:
    """Evidence that belongs to the question's subject, plus the sources it cites."""

    subjects: list[Entity]
    blocks: list[str]
    sources: list[Source]


def asks_about_self(question: str) -> bool:
    """True when the question is about the speaker, not a bare 'tell me'."""
    return bool(_SELF_ASK.search(question))


def asked_roles(question: str) -> list[str]:
    """Role words the question asks for, longest first so 'best friend' wins."""
    remaining = question.lower()
    found: list[str] = []
    plurals = {
        "friends": "friend",
        "grandmas": "grandma",
        "grandmothers": "grandmother",
        "grandpas": "grandpa",
        "grandfathers": "grandfather",
    }
    for role in _ASKED_ROLES:
        spoken = plurals.get(role, role)
        if re.search(rf"\b{re.escape(role)}\b", remaining) and spoken not in found:
            found.append(spoken)
            remaining = re.sub(rf"\b{re.escape(role)}\b", " ", remaining)
    return found


def _role_group(role: str) -> set[str]:
    words = set(role.lower().replace("_", " ").split())
    for group in _ROLE_GROUPS:
        if role.lower() in group or words & {item for item in group if " " not in item}:
            return set(group)
    return {role.lower()}


def _roles_align(stored: str, asked: str) -> bool:
    stored_text = stored.lower().replace("_", " ")
    asked_text = asked.lower().replace("_", " ")
    if asked_text == "best friend":
        return "best" in stored_text.split() and "friend" in stored_text.split()
    if asked_text == "friend":
        return "friend" in stored_text.split()
    stored_words = set(stored_text.split())
    asked_words = set(asked_text.split())
    if stored_words == asked_words or asked_words <= stored_words:
        return True
    return bool(stored_words & _role_group(asked) and asked_words & _role_group(asked))


def _word_group(word: str) -> set[str]:
    for group in _WORD_GROUPS:
        if word in group:
            return set(group)
    for group in _ROLE_GROUPS:
        if word in group:
            return set(group)
    return {word}


def _term_in_text(text: str, term: str) -> bool:
    blob = text.lower().replace("_", " ")
    needle = term.lower().replace("_", " ")
    if " " in needle:
        return all(re.search(rf"\b{re.escape(word)}\b", blob) for word in needle.split())
    for synonym in _word_group(needle):
        if " " in synonym:
            if all(re.search(rf"\b{re.escape(word)}\b", blob) for word in synonym.split()):
                return True
            continue
        if re.search(rf"\b{re.escape(synonym)}\b", blob):
            return True
    return False


def _people(db: Session, user_id: str) -> list[Entity]:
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


def _self_entity(db: Session, user_id: str) -> Entity | None:
    return db.scalar(
        select(Entity).where(
            Entity.user_id == user_id,
            Entity.is_self.is_(True),
            Entity.merged_into_id.is_(None),
        )
    )


def _named_people(question: str, people: list[Entity]) -> list[Entity]:
    found: list[Entity] = []
    for person in people:
        names = [person.canonical_name, *(person.aliases or [])]
        if any(
            name and re.search(rf"\b{re.escape(str(name))}\b", question, flags=re.IGNORECASE)
            for name in names
        ):
            found.append(person)
    return found


def _people_in_role(db: Session, user_id: str, role: str) -> list[Entity]:
    self_ent = _self_entity(db, user_id)
    if self_ent is None:
        return []
    visible = visible_source_ids(db, user_id)
    rels = db.scalars(
        select(Relationship).where(
            Relationship.user_id == user_id,
            Relationship.valid_until.is_(None),
            or_(
                Relationship.from_entity_id == self_ent.id,
                Relationship.to_entity_id == self_ent.id,
            ),
        )
    ).all()
    found: list[Entity] = []
    seen: set[str] = set()
    for rel in rels:
        if rel.source_id not in visible or not _roles_align(rel.relation_type, role):
            continue
        other_id = rel.to_entity_id if rel.from_entity_id == self_ent.id else rel.from_entity_id
        other = db.get(Entity, other_id)
        if other is None or other.is_self or other.id in seen:
            continue
        seen.add(other.id)
        found.append(other)
    return found


def resolve_subjects(
    db: Session,
    user_id: str,
    question: str,
    matched: list[Entity] | None = None,
) -> list[Entity]:
    """Link the question to the people it is about.

    A named person wins. A unique role such as 'my grandma' binds that person.
    A question about the speaker binds SELF. Several people in one role stay
    unbound so the speaker's relationships can list them.
    """
    people = _people(db, user_id)
    named = [
        entity
        for entity in (matched or [])
        if entity.entity_type == "person" and not entity.is_self
    ] or _named_people(question, people)
    if named:
        return named

    roles = asked_roles(question)
    if len(roles) == 1:
        holders = _people_in_role(db, user_id, roles[0])
        if len(holders) == 1 and not re.search(r"\b(who are|which|list|all)\b", question.lower()):
            return holders

    if asks_about_self(question) or roles:
        self_ent = _self_entity(db, user_id)
        return [self_ent] if self_ent is not None else []
    return []


def uses_subject_gate(
    question: str,
    matched: list[Entity],
    *,
    target_date: object | None = None,
    roster: bool = False,
    place: bool = False,
    year_walk: bool = False,
) -> bool:
    """True when the question should be answered from one subject's records."""
    if target_date is not None or roster or place or year_walk:
        return False
    if re.search(r"\b(movie|movies|watch|watched|film|films)\b", question.lower()):
        return False
    if any(entity.entity_type == "person" and not entity.is_self for entity in matched):
        return True
    if asked_roles(question):
        return True
    if asks_about_self(question) and not re.search(
        r"\b(day|yesterday|week|month|year|morning|evening)\b",
        question.lower(),
    ):
        return True
    return False


def slot_terms(question: str, subjects: list[Entity]) -> list[str]:
    """Content words that name the asked slot, without the subject's name."""
    skip = set(_STOP)
    for subject in subjects:
        skip.update(re.findall(r"[a-z0-9']+", subject.canonical_name.lower()))
        for alias in subject.aliases or []:
            skip.update(re.findall(r"[a-z0-9']+", str(alias).lower()))
    terms: list[str] = []
    for token in re.findall(r"[A-Za-z0-9']+", question.lower().replace("_", " ")):
        word = re.sub(r"'s$", "", token)
        if len(word) < 2 or word in skip or word in terms or re.fullmatch(r"(19|20)\d{2}", word):
            continue
        if any(SequenceMatcher(None, word, name).ratio() >= 0.84 for name in skip if len(name) >= 4):
            continue
        terms.append(word)
    return terms


def _category_hit(term: str, blob: str) -> bool:
    low = blob.lower().replace("_", " ")
    if term in {"personality", "trait", "traits", "character"}:
        return any(marker.replace("_", " ") in low for marker in _PERSONALITY_MARKERS)
    if term in {"like", "likes", "liked"}:
        return any(re.search(rf"\b{re.escape(marker)}\b", low) for marker in _LIKE_MARKERS)
    if term in {"family", "relatives"}:
        family = {word for group in _ROLE_GROUPS for word in group}
        return any(re.search(rf"\b{re.escape(word)}\b", low) for word in family)
    return False


def _first_person_sentences(text: str, other_names: list[str] | None = None) -> str:
    """Keep sentences the speaker states about themselves or their own role."""
    others = [name.lower() for name in (other_names or []) if name]
    parts: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        clean = sentence.strip()
        if not clean or not _FIRST_PERSON.search(clean):
            continue
        low = clean.lower()
        starts_with_other = any(re.match(rf"{re.escape(name)}\b", low) for name in others)
        if starts_with_other:
            continue
        parts.append(clean)
    return " ".join(parts)


def _subject_label(entity: Entity) -> str:
    if entity.is_self or entity.canonical_name.upper() in {"SELF", "USER"}:
        return "You"
    return entity.canonical_name


def subject_evidence(db: Session, user_id: str, subjects: list[Entity]) -> GroundedPack:
    """Collect facts, relationships, and person-scoped sentences for these subjects."""
    if not subjects:
        return GroundedPack(subjects=[], blocks=[], sources=[])

    visible = visible_source_ids(db, user_id)
    people = _people(db, user_id)
    other_names = [person.canonical_name for person in people]
    blocks: list[str] = []
    sources: list[Source] = []
    seen_sources: set[str] = set()
    seen_blocks: set[str] = set()

    def add_source(source: Source | None) -> None:
        if source is None or source.id in seen_sources:
            return
        if source.id not in visible or source.deleted_at is not None:
            return
        seen_sources.add(source.id)
        sources.append(source)

    def add_block(line: str) -> None:
        if line and line not in seen_blocks:
            seen_blocks.add(line)
            blocks.append(line)

    subject_ids = {subject.id for subject in subjects}
    only_self = all(subject.is_self for subject in subjects)

    facts = db.scalars(
        select(Fact).where(
            Fact.user_id == user_id,
            Fact.subject_entity_id.in_(subject_ids),
            Fact.valid_until.is_(None),
            Fact.epistemic_status.in_(("stated", "extracted")),
        )
    ).all()
    for fact in facts:
        source = db.get(Source, fact.source_id)
        if source is None or source.id not in visible:
            continue
        subject = next((item for item in subjects if item.id == fact.subject_entity_id), None)
        if subject is None:
            continue
        add_block(
            f"[{source.id}] Fact: {_subject_label(subject)} {fact.predicate.replace('_', ' ')} {fact.object_value}."
        )
        add_source(source)

    rels = db.scalars(
        select(Relationship).where(
            Relationship.user_id == user_id,
            Relationship.valid_until.is_(None),
            Relationship.epistemic_status.in_(("stated", "extracted")),
            or_(
                Relationship.from_entity_id.in_(subject_ids),
                Relationship.to_entity_id.in_(subject_ids),
            ),
        )
    ).all()
    for rel in rels:
        source = db.get(Source, rel.source_id)
        if source is None or source.id not in visible:
            continue
        from_ent = db.get(Entity, rel.from_entity_id)
        to_ent = db.get(Entity, rel.to_entity_id)
        from_name = "You" if from_ent is None or from_ent.is_self else from_ent.canonical_name
        to_name = "You" if to_ent is None or to_ent.is_self else to_ent.canonical_name
        add_block(f"[{source.id}] Relationship: {from_name} {rel.relation_type.replace('_', ' ')} {to_name}.")
        add_source(source)

    source_ids = {source.id for source in sources}
    if only_self:
        extra_sources = db.scalars(
            select(Source).where(
                Source.user_id == user_id,
                Source.deleted_at.is_(None),
                Source.superseded_by_id.is_(None),
                Source.source_type != "chat",
            )
        ).all()
        for source in extra_sources:
            if source.id not in visible:
                continue
            body = (source.raw_text or source.transcript_text or source.original_text or "").strip()
            scoped = _first_person_sentences(body, other_names)
            if not scoped:
                continue
            add_block(f"[{source.id}] Capture: {scoped}")
            add_source(source)
    else:
        for source_id in list(source_ids):
            source = db.get(Source, source_id)
            if source is None:
                continue
            body = (source.raw_text or source.transcript_text or source.original_text or "").strip()
            for subject in subjects:
                if subject.is_self:
                    continue
                scoped = sentences_about(subject.canonical_name, [body], other_names).strip()
                if scoped:
                    add_block(f"[{source.id}] Capture: {scoped}")

    return GroundedPack(subjects=subjects, blocks=blocks, sources=sources)


def _knowledge_strips(blocks: list[str]) -> list[str]:
    """Split a retrieved note into sentence-sized strips, as in CRAG."""
    strips: list[str] = []
    seen: set[str] = set()
    for block in blocks:
        pieces = [block]
        match = re.match(
            r"^(\[[^\]]+\]\s*(?:Capture|Memory|Source):\s*)(.+)$",
            block,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if match and not re.search(r"\b(Fact|Relationship|Past Fact):", block):
            prefix, body = match.group(1), match.group(2)
            sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", body) if sentence.strip()]
            pieces = []
            for index, sentence in enumerate(sentences):
                chunk = sentence
                if index > 0 and re.search(
                    r"\b(there|here|he|she|they|him|her|his|their|this|that)\b",
                    sentence,
                    flags=re.IGNORECASE,
                ):
                    chunk = f"{sentences[index - 1]} {sentence}"
                pieces.append(prefix + chunk)
            pieces = pieces or [block]
        for piece in pieces:
            if piece not in seen:
                seen.add(piece)
                strips.append(piece)
    return strips


def _strip_fills_slot(question: str, subjects: list[Entity], strip: str) -> bool:
    """True when this strip can help fill the asked slot."""
    roles = asked_roles(question)
    if roles:
        return any(
            _term_in_text(strip, role) or all(_term_in_text(strip, word) for word in role.split())
            for role in roles
        )
    terms = [term for term in slot_terms(question, subjects) if term not in {"type", "kind", "name"}]
    if not terms:
        return True
    return any(_term_in_text(strip, term) or _category_hit(term, strip) for term in terms)


def refine_to_slot(question: str, subjects: list[Entity], blocks: list[str]) -> list[str]:
    """Keep only the knowledge strips that can answer this question.

    CRAG splits retrieved documents into strips, drops the irrelevant ones, and
    recomposes the rest. A broad question about a person keeps that person's
    strips. A slot question keeps the strips that mention the slot.
    """
    strips = _knowledge_strips(blocks)
    if not strips:
        return []
    terms = slot_terms(question, subjects)
    roles = asked_roles(question)
    if not terms and not roles:
        return strips
    if _BROAD_ASK.search(question) and not roles:
        distinctive = [term for term in terms if term not in {"personality", "trait", "traits", "character"}]
        if not distinctive:
            return [strip for strip in strips if _strip_fills_slot(question, subjects, strip)]
        return strips
    kept = [strip for strip in strips if _strip_fills_slot(question, subjects, strip)]
    kept_text = " ".join(kept).lower()
    for strip in strips:
        if strip in kept or not re.search(r"\b(Fact|Relationship):", strip):
            continue
        labels = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", strip)
        skip_labels = {"fact", "relationship", "capture", "memory", "source", "past", "you", "self", "user"}
        if any(
            label.lower() in kept_text
            or (
                (parts := [part for part in re.findall(r"[a-z0-9]+", label.lower()) if len(part) >= 4])
                and all(part in kept_text for part in parts)
            )
            for label in labels
            if len(label) >= 4 and label.lower() not in skip_labels
        ):
            kept.append(strip)
    kept_sources: set[str] = set()
    for strip in kept:
        match = re.match(r"^\[([^\]]+)\]", strip)
        if match:
            kept_sources.add(match.group(1))
    def _strip_body(strip: str) -> str:
        return re.sub(r"^\[[^\]]+\]\s*", "", strip).lower()

    kept_words = {
        word
        for strip in kept
        if re.search(r"\b(Fact|Relationship):", strip)
        for word in re.findall(r"[a-z0-9]+", _strip_body(strip))
        if len(word) >= 5 and word not in _STOP and word not in _DISCOURSE
    }
    subject_names = [subject.canonical_name.lower() for subject in subjects if subject.canonical_name]
    only_self = bool(subjects) and all(subject.is_self for subject in subjects)
    for strip in strips:
        if strip in kept or not re.search(r"\b(Capture|Memory|Source):", strip):
            continue
        match = re.match(r"^\[([^\]]+)\]", strip)
        if match is None or match.group(1) not in kept_sources:
            continue
        low = strip.lower()
        if subject_names and not only_self and not any(name in low for name in subject_names):
            continue
        words = {word for word in re.findall(r"[a-z0-9]+", _strip_body(strip)) if len(word) >= 5}
        if words & kept_words or _strip_fills_slot(question, subjects, strip):
            kept.append(strip)
    return kept


def context_is_sufficient(question: str, subjects: list[Entity], blocks: list[str]) -> bool:
    """True when a diligent reader could answer the question from these records."""
    if not blocks:
        return False
    terms = slot_terms(question, subjects)
    if not terms:
        return True
    if _BROAD_ASK.search(question) and subjects and not asked_roles(question):
        distinctive = [term for term in terms if term not in {"personality", "trait", "traits"}]
        if not distinctive:
            blob = "\n".join(blocks)
            return any(_category_hit(term, blob) or _term_in_text(blob, term) for term in terms)
    blob = "\n".join(blocks)
    roles = asked_roles(question)
    if roles:
        return all(
            _term_in_text(blob, role) or all(_term_in_text(blob, word) for word in role.split())
            for role in roles
        )
    required = [term for term in terms if term not in {"type", "kind", "name"}]
    if not required:
        return True
    return all(_term_in_text(blob, term) or _category_hit(term, blob) for term in required)


def unknown_name_missing(question: str, known_names: list[str], blocks: list[str]) -> bool:
    """True when the question names a person the archive and the evidence do not have."""
    known = {name.lower() for name in known_names if name}
    evidence = "\n".join(blocks).lower()
    tokens = re.findall(r"\b[A-Z][a-z]{2,}\b", question)
    if not tokens:
        return False
    starters = {question.strip().split()[0]} if question.strip() else set()
    for token in tokens:
        if token in starters:
            continue
        low = token.lower()
        if low in _STOP or low in {role for role in _ASKED_ROLES} or low in known:
            continue
        if any(low in name or name in low for name in known):
            continue
        if any(SequenceMatcher(None, low, name).ratio() >= 0.84 for name in known if len(name) >= 4):
            continue
        if low not in evidence:
            return True
    return False


def answer_is_attributable(
    question: str,
    answer: str,
    blocks: list[str],
    subjects: list[Entity],
) -> bool:
    """True when the reply's distinctive claims appear in the subject evidence."""
    evidence = "\n".join(blocks).lower()
    if not evidence.strip():
        return False
    words = [
        re.sub(r"'s$", "", word)
        for word in re.findall(r"[a-z0-9']+", answer.lower())
        if len(re.sub(r"'s$", "", word)) >= 4
        and re.sub(r"'s$", "", word) not in _STOP
        and re.sub(r"'s$", "", word) not in _DISCOURSE
    ]
    evidence_tokens = re.findall(r"[a-z0-9]+", evidence)
    if words:
        supported = [
            word
            for word in words
            if (
                word in evidence
                or _term_in_text(evidence, word)
                or _category_hit(word, evidence)
                or (word in question.lower() and (_category_hit(word, evidence) or _term_in_text(evidence, word)))
                or any(
                    (
                        token.startswith(word)
                        or word.startswith(token)
                        or SequenceMatcher(None, word, token).ratio() >= 0.82
                    )
                    for token in evidence_tokens
                    if len(token) >= 4
                )
            )
        ]
        distinctive = [word for word in words if len(word) >= 6]
        if distinctive and not any(word in supported for word in distinctive):
            return False
        asked = set(slot_terms(question, subjects) + asked_roles(question))
        asserted = [word for word in words if word in asked or any(word in role.split() for role in asked)]
        if asserted and any(word not in supported for word in asserted):
            return False

    for number in re.findall(r"\b\d+(?:\.\d+)?\b", answer):
        if number not in evidence:
            return False
    skip_names = {
        "i", "you", "your", "yes", "no", "the", "what", "that", "this", "there",
        "from", "and", "but", "everything", "nothing", "here", "those", "these",
        "one", "she", "he", "they", "them", "his", "her", "their", "its",
        "when", "where", "who", "why", "how", "then", "also", "only",
        "some", "any", "all", "both", "each", "every", "many", "much",
        "more", "most", "other", "another", "such", "not",
        "by", "so", "as", "if", "or", "in", "on", "at", "to", "of",
        "my", "me", "we", "our", "an", "it",
    }
    for name in re.findall(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]+)*\b", answer):
        if name.lower() in skip_names:
            continue
        if name.lower() in evidence:
            continue
        parts = [part for part in re.findall(r"[a-z0-9]+", name.lower()) if len(part) >= 4]
        if parts and all(part in evidence for part in parts):
            continue
        return False
    return True


def _sentences_for_person(name: str, text: str) -> str:
    """Keep sentences that name this person, plus a following pronoun line."""
    needle = name.lower()
    kept: list[str] = []
    about_person = False
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        clean = sentence.strip()
        if not clean:
            continue
        low = clean.lower()
        names_person = needle in low
        pronoun = bool(re.search(r"\b(he|she|they|him|her|his|hers)\b", low))
        if names_person or (about_person and pronoun):
            kept.append(clean)
            about_person = True
            continue
        about_person = False
    return " ".join(kept)


def citation_excerpt(
    body: str,
    subjects: list[Entity] | None = None,
    known_names: list[str] | None = None,
) -> str:
    """Show the part of a note that is about the asked subject."""
    text = (body or "").strip()
    if not text:
        return ""
    people = subjects or []
    names = known_names or []
    named = [subject for subject in people if not subject.is_self]
    if named:
        parts: list[str] = []
        for subject in named:
            scoped = _sentences_for_person(subject.canonical_name, text)
            if scoped and scoped not in parts:
                parts.append(scoped)
        if parts:
            return " ".join(parts)[:280]
    if people and all(subject.is_self for subject in people):
        scoped = _first_person_sentences(text, names)
        if scoped:
            return scoped[:280]
    return text[:280]


def _named_in_question(question: str, subjects: list[Entity]) -> bool:
    return any(
        re.search(rf"\b{re.escape(subject.canonical_name)}\b", question, flags=re.IGNORECASE)
        for subject in subjects
        if not subject.is_self
    )
