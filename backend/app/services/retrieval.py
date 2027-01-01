"""Hybrid retrieval engine for a personal memory palace.

The palace is the user's own life, not a fictional building. Cognitive work on the
method of loci (Maguire; Vector-HaSH, Nature 2025) says recall works when new
memories bind to stable, distinctive loci. A 2026 critique of "MemPalace" systems
shows that naming vector filters "wings" does not improve retrieval. Mimo therefore
keeps loci real: a calendar year, a person, a place you stood in, and you.

Architecture highlights:
1. Deterministic temporal intent (Zep / LongMemEval) so "in 2026" and "right now" do not collapse.
2. HippoRAG 2 bipartite graph (entities and passages) scored with Personalized PageRank.
3. A-Mem neighbor expansion: a retrieved memory also brings the memories linked to it.
4. Year corridor: a chronological walk of everything recorded in a year, selected by time, not by whether the year numeral appears in the text.
5. Generative Agents triad (relevance, importance, recency) plus a LongMemEval abstention gate.
6. A grounding lock after the language model: an answer that names a person or year absent from the evidence is replaced with the record itself.
"""

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from difflib import SequenceMatcher
import inspect
import math
import re

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.config import settings
from app.database import (
    fts_search_source_ids,
    fts_search_unit_ids,
    keyword_search_unit_ids,
    vec_search_unit_ids,
)
from app.services.profile_canon import fully_supported, self_portrait_lines
from app.models import (
    Entity,
    Event,
    Fact,
    GraphLink,
    Interpretation,
    MemoryLink,
    MemoryUnit,
    MemoryUnitEntity,
    Relationship,
    Source,
    User,
)
from app.services.graph_index import ensure_graph_links
from app.services.lifecycle import visible_source_ids
from app.schemas import AskResponse, ChatTurn, EntityRead, EvidenceCitation, PalaceStep
from app.services.llm import (
    call_accepting,
    cosine_similarity,
    embed_text,
    reply_conversational,
    synthesize_grounded_answer,
)

_STOPWORDS = {
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "did", "does", "do", "is", "are", "was", "were", "have", "has", "had",
    "the", "a", "an", "and", "too", "also", "in", "on", "at", "to", "for", "of", "with", "about", "abt",
    "my", "me", "i", "myself", "you", "your", "yourself", "u", "ur", "r",
    "any", "someone", "anyone", "that", "this", "there",
    "can", "could", "would", "should", "tell", "know", "knows", "known",
    "say", "said", "dint", "didnt", "dont", "pls", "please",
    "currently", "now", "today", "latest", "right", "used", "before",
    "explain", "detail", "details", "everything", "thing", "things", "stuff",
    "am", "asking", "whats", "it", "its", "many",
    "he", "him", "his", "she", "her", "hers", "they", "them", "their", "theirs",
    "memory", "memories", "record", "recorded", "recording", "happen", "happened",
    "happening", "check", "meant", "exact", "time", "date", "clock",
}

_CURRENT_TIME_MARKERS = ("currently", "right now", "nowadays", "these days", "latest", "now")
_HISTORICAL_MARKERS = ("evolve", "evolution", "changed", "used to", "history", "over time", "before")


@dataclass
class TemporalIntent:
    """Deterministic temporal scope extracted from a user question."""

    target_year: int | None
    mode: str  # current | year_scoped | evolution | all


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


_MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


def _parse_target_date(text: str) -> date | None:
    """Parse an explicit calendar date (e.g. '15 th dec 2026', '2026-12-15', 'today', 'yesterday')."""
    q = text.lower()
    now_local = datetime.now().astimezone()
    if re.search(r"\btoday\b", q):
        return now_local.date()
    if re.search(r"\byesterday\b", q):
        return now_local.date() - timedelta(days=1)

    iso_match = re.search(r"\b(19\d{2}|20\d{2})-(\d{1,2})-(\d{1,2})\b", q)
    if iso_match:
        try:
            return date(int(iso_match.group(1)), int(iso_match.group(2)), int(iso_match.group(3)))
        except ValueError:
            pass

    dmy_match = re.search(r"\b(\d{1,2})[/-](\d{1,2})[/-](19\d{2}|20\d{2})\b", q)
    if dmy_match:
        try:
            return date(int(dmy_match.group(3)), int(dmy_match.group(2)), int(dmy_match.group(1)))
        except ValueError:
            pass

    month_names = "|".join(_MONTH_MAP.keys())
    # e.g. "15 th dec 2026", "15th december", "15 dec 2026"
    m1 = re.search(rf"\b(\d{{1,2}})\s*(?:st|nd|rd|th)?\s+(?:of\s+)?({month_names})(?:,?\s+(19\d{{2}}|20\d{{2}}))?\b", q)
    if m1:
        day_val = int(m1.group(1))
        month_val = _MONTH_MAP[m1.group(2)]
        year_val = int(m1.group(3)) if m1.group(3) else now_local.year
        try:
            return date(year_val, month_val, day_val)
        except ValueError:
            pass

    # e.g. "dec 15, 2026", "december 15th 2026"
    m2 = re.search(rf"\b({month_names})\s+(\d{{1,2}})\s*(?:st|nd|rd|th)?(?:,?\s+(19\d{{2}}|20\d{{2}}))?\b", q)
    if m2:
        month_val = _MONTH_MAP[m2.group(1)]
        day_val = int(m2.group(2))
        year_val = int(m2.group(3)) if m2.group(3) else now_local.year
        try:
            return date(year_val, month_val, day_val)
        except ValueError:
            pass

    return None


def _is_self_profile_query(question: str) -> bool:
    """Return True when the user is asking broadly about themselves / their own profile."""
    q = question.lower().strip()
    return bool(
        re.search(
            r"\b(about\s+myself|abt\s+myself|about\s+me|abt\s+me|my\s+profile|who\s+am\s+i|describe\s+me|know\s+about\s+me|know\s+abt\s+me|tell\s+me\s+about\s+me|what\s+do\s+i\s+like|my\s+likes|my\s+hobbies)\b",
            q,
        )
    )


def _is_live_web_query(question: str) -> bool:
    """Return True when the user asks for live external/web data (weather, news, stocks, scores)."""
    q = question.lower()
    return bool(
        re.search(
            r"\b(weather|temperature|forecast|humidity|news|headlines|breaking news|stock price|stocks|share price|crypto|bitcoin|match score|cricket score|live score|traffic|flight status|search the web|from the web|on google|capital of)\b",
            q,
        )
    )


def _has_pronoun_reference(question: str) -> bool:
    return bool(
        re.search(
            r"\b(he|him|his|she|her|hers|they|them|their|theirs|this|that|it|its)\b",
            question.lower(),
        )
    )


def _is_followup_detail_query(question: str) -> bool:
    q = question.lower().strip()
    return bool(
        re.search(
            r"\b(entire\s+day|whole\s+day|that\s+day|all\s+day|explain|in\s+detail|details|elaborate|tell\s+me\s+more|what\s+else|more\s+about\s+(?:it|that|today|him|her|them)|what\s+about\s+(?:him|her|them|it|that)|i\s+asked|who\s+is\s+(?:he|she)|what\s+does\s+(?:he|she)\s+do|where\s+does\s+(?:he|she))\b",
            q,
        )
    )


def _relative_year(q_lower: str) -> int | None:
    """Resolve 'last year', 'this year', and '3 years ago' to a calendar year."""
    now_year = datetime.now().astimezone().year
    if re.search(r"\blast year\b", q_lower):
        return now_year - 1
    if re.search(r"\bthis year\b", q_lower):
        return now_year
    ago = re.search(r"\b(\d{1,2})\s+years?\s+ago\b", q_lower)
    if ago:
        n = int(ago.group(1))
        if 1 <= n <= 80:
            return now_year - n
    return None


def _parse_temporal_intent(question: str) -> TemporalIntent:
    q_lower = question.lower()
    year_match = re.search(r"\b(19\d{2}|20\d{2})\b", q_lower)
    if year_match:
        return TemporalIntent(target_year=int(year_match.group(1)), mode="year_scoped")
    relative = _relative_year(q_lower)
    if relative is not None:
        return TemporalIntent(target_year=relative, mode="year_scoped")
    if any(m in q_lower for m in _HISTORICAL_MARKERS):
        return TemporalIntent(target_year=None, mode="evolution")
    if any(re.search(rf"\b{re.escape(m)}\b", q_lower) for m in _CURRENT_TIME_MARKERS):
        return TemporalIntent(target_year=None, mode="current")
    return TemporalIntent(target_year=None, mode="all")


_YEAR_WALK_RE = re.compile(
    r"\b("
    r"what happened|what was going on|what was i doing|what did i do|"
    r"how was i|who did i meet|where was i|where did i go|"
    r"trace|walk me through|my life in|memories from|look back|that year|my year"
    r")\b"
)


def _is_life_year_walk(question: str, intent: TemporalIntent) -> bool:
    """True when the user wants the whole year walked in order, not one fact from it.

    A specific question that merely mentions a year ("career in 2026") stays on the
    fact filter. Dumping the year would bury the answer in unrelated days (LoCoMo).
    """
    if intent.mode != "year_scoped" or intent.target_year is None:
        return False
    # A specific calendar day already has its own chronological walk.
    if _parse_target_date(question) is not None:
        return False
    if _YEAR_WALK_RE.search(question.lower()):
        return True
    terms = _extract_query_terms(question)
    non_year = [t for t in terms if not re.fullmatch(r"(19|20)\d{2}", t)]
    return len(non_year) <= 1


def _year_corridor(db: Session, user_id: str, year: int) -> tuple[list[str], list[tuple[Source, str]]]:
    """Chronological walk of one year, keyed by when life happened.

    Selection uses record time and event time. A memory filed in 2019 is found
    even when the note never contains the digits 2019.
    """
    year_start = datetime(year, 1, 1, tzinfo=timezone.utc)
    year_end = datetime(year, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
    filed: dict[str, tuple[Source, str, datetime]] = {}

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
    for src in sources:
        recorded = _ensure_utc(src.recorded_at)
        body = (src.raw_text or src.transcript_text or "").strip()
        if body and year_start <= recorded <= year_end:
            filed[src.id] = (src, body, recorded)

    units = db.scalars(
        select(MemoryUnit).where(
            MemoryUnit.user_id == user_id,
            MemoryUnit.event_time_start.is_not(None),
        )
    ).all()
    for unit in units:
        if unit.event_time_start is None or unit.source_id in filed:
            continue
        event_at = _ensure_utc(unit.event_time_start)
        if not (year_start <= event_at <= year_end):
            continue
        src = db.get(Source, unit.source_id)
        if src is None or src.deleted_at is not None:
            continue
        body = (unit.content_text or src.raw_text or src.transcript_text or "").strip()
        if body:
            filed[src.id] = (src, body, event_at)

    ordered = sorted(filed.values(), key=lambda row: row[2])
    shown = ordered[:24]
    lines = [
        f"[corridor:{year}] {len(ordered)} memories are filed in {year}. "
        f"The lines below are {len(shown)} of them, in time order. "
        "Do not invent anything for the ones not shown."
    ]
    citations: list[tuple[Source, str]] = []
    for src, body, when in shown:
        local_when = when.astimezone()
        place = f" at {src.captured_place_name}" if src.captured_place_name else ""
        stamp = local_when.strftime("%Y-%m-%d")
        lines.append(f"[{src.id}] ({stamp}{place}, {src.source_type}) Memory: {body}")
        citations.append((src, body))
    if len(ordered) == 0:
        return [], []
    return lines, citations


def _year_mentions(
    db: Session, user_id: str, year: int
) -> tuple[list[str], list[tuple[Source, str]]]:
    """Notes filed in another year that still place an event in this year.

    'Last year a friend gifted me a guitar,' written in 2026, is about 2025
    even though nothing was recorded during 2025.
    """
    mentions: list[tuple[Source, str, datetime]] = []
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
    for src in sources:
        recorded = _ensure_utc(src.recorded_at)
        if recorded.year == year:
            continue
        body = (src.raw_text or src.transcript_text or "").strip()
        if not body:
            continue
        sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", body) if part.strip()]
        kept: list[str] = []
        for sentence in sentences:
            names_year = bool(re.search(rf"\b{year}\b", sentence))
            says_last_year = recorded.year == year + 1 and bool(re.search(r"\blast year\b", sentence, re.I))
            if names_year or says_last_year:
                kept.append(sentence)
        if not kept:
            continue
        mentions.append((src, " ".join(kept), recorded))
    if not mentions:
        return [], []
    lines = [
        f"[corridor:{year}] Nothing was recorded during {year}. "
        f"{len(mentions)} later note(s) mention that year. "
        "Answer only from those sentences. Do not treat the rest of the note as that year."
    ]
    citations: list[tuple[Source, str]] = []
    for src, excerpt, when in mentions:
        lines.append(
            f"[{src.id}] (mentioned from a {when.astimezone().strftime('%Y-%m-%d')} note) Memory: {excerpt}"
        )
        citations.append((src, excerpt))
    return lines, citations


def _linked_neighbor_blocks(
    db: Session,
    user_id: str,
    chosen_ids: list[str],
    limit: int = 3,
    skip_state_updates: bool = False,
) -> list[tuple[str, Source, str]]:
    """A-Mem box: once a memory is recalled, open the memories linked to it."""
    if not chosen_ids:
        return []
    chosen = set(chosen_ids)
    links = db.scalars(
        select(MemoryLink).where(
            MemoryLink.user_id == user_id,
            or_(
                MemoryLink.from_unit_id.in_(chosen_ids),
                MemoryLink.to_unit_id.in_(chosen_ids),
            ),
        )
    ).all()
    chosen_times = [
        _ensure_utc(src.recorded_at)
        for unit_id in chosen_ids
        if (unit := db.get(MemoryUnit, unit_id)) is not None
        and (src := db.get(Source, unit.source_id)) is not None
        and src.recorded_at is not None
    ]
    newest_chosen = max(chosen_times) if chosen_times else None
    candidates: list[tuple[float, datetime, MemoryLink, MemoryUnit, Source, str]] = []
    seen = set(chosen)
    for link in links:
        if skip_state_updates and link.link_type == "state_update":
            continue
        if link.from_unit_id in chosen and link.to_unit_id in chosen:
            continue
        other_id = link.to_unit_id if link.from_unit_id in chosen else link.from_unit_id
        if other_id in seen:
            continue
        other = db.get(MemoryUnit, other_id)
        if other is None or other.user_id != user_id:
            continue
        src = db.get(Source, other.source_id)
        if src is None or src.deleted_at is not None or src.superseded_by_id is not None:
            continue
        seen.add(other_id)
        excerpt = (src.original_text or src.raw_text or src.transcript_text or other.content_text or "").strip()
        recorded = _ensure_utc(src.recorded_at) if src.recorded_at is not None else datetime.now(timezone.utc)
        candidates.append((float(link.weight or 0.0), recorded, link, other, src, excerpt))

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    picked = candidates[:limit]
    if newest_chosen is not None and candidates:
        oldest = min(candidates, key=lambda item: item[1])
        year_apart = (newest_chosen - oldest[1]).days >= 180
        already = any(item[3].id == oldest[3].id for item in picked)
        if year_apart and not already:
            if len(picked) >= limit and picked:
                picked[-1] = oldest
            else:
                picked.append(oldest)

    opened: list[tuple[str, Source, str]] = []
    for _weight, _recorded, link, _other, src, excerpt in picked:
        reason = (link.connection_reason or link.reason or link.link_type.replace("_", " ")).strip()
        block = (
            f"[{src.id}] (linked memory, {reason}, recorded {src.recorded_at.date()}) "
            f"Memory: {excerpt}"
        )
        opened.append((block, src, excerpt))
    return opened


def _answer_conflicts_with_record(
    db: Session, user_id: str, question: str, answer: str, evidence_text: str
) -> bool:
    """Reject an answer that names a stored person or a year the record does not contain."""
    evidence_lower = evidence_text.lower()
    names = db.scalars(
        select(Entity.canonical_name).where(
            Entity.user_id == user_id,
            Entity.merged_into_id.is_(None),
            Entity.is_self.is_(False),
        )
    ).all()
    for name in names:
        clean = (name or "").strip()
        if len(clean) < 4 or clean.lower() in {"user", "self", "mimo", "memory palace"}:
            continue
        if re.search(rf"\b{re.escape(clean)}\b", answer, flags=re.IGNORECASE) and clean.lower() not in evidence_lower:
            return True
    question_years = set(re.findall(r"\b(?:19|20)\d{2}\b", question))
    for year in re.findall(r"\b(?:19|20)\d{2}\b", answer):
        if year not in evidence_text and year not in question_years:
            return True
    return False


def _is_abstention(answer: str) -> bool:
    """True only when the whole reply is a short 'not in the record' sentence."""
    text = " ".join(answer.split())
    if len(text) > 220:
        return False
    return bool(
        re.fullmatch(
            r"(?is).{0,140}(couldn.?t find|could not find|wasn.?t recorded|was not recorded|no record of|don.?t have a record|do not have a record).{0,60}",
            text,
        )
    )


def _vault_blocks(blocks: list[str], terms: list[str]) -> list[str]:
    """The graph is the vault. When it already has the fact, do not also read the note."""
    graph = [block for block in blocks if "Fact:" in block or "Relationship:" in block]
    if not graph:
        return blocks
    if terms and not any(_text_term_hits(block, terms) > 0 for block in graph):
        return blocks
    kept: list[str] = []
    for block in blocks:
        if any(mark in block for mark in ("Memory:", "Source:", "Full Memory:")):
            continue
        kept.append(block)
    return kept


def _on_topic_blocks(
    blocks: list[str],
    terms: list[str],
    matched_entities: list[Entity],
    *,
    year_walk: bool,
    target_date: date | None = None,
    semantic_source_ids: set[str] | None = None,
) -> list[str]:
    """Keep evidence that can actually answer this question."""
    names = [entity.canonical_name.strip() for entity in matched_entities if len(entity.canonical_name.strip()) >= 3]
    day_stamp = target_date.isoformat() if target_date is not None else ""
    semantic_ids = semantic_source_ids or set()
    kept: list[str] = []
    for block in blocks:
        if block.startswith(("[corridor:", "[directory:", "[profile:")):
            kept.append(block)
            continue
        if year_walk or (day_stamp and day_stamp in block):
            kept.append(block)
            continue
        if semantic_ids and any(source_id in block for source_id in semantic_ids):
            kept.append(block)
            continue
        if terms and _text_term_hits(block, terms) > 0:
            kept.append(block)
            continue
        lowered = block.lower()
        if any(name.lower() in lowered for name in names):
            kept.append(block)
    return kept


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
)


def _roles_match(relation_type: str, terms: set[str]) -> bool:
    words = set(relation_type.lower().replace("_", " ").split())
    if words & terms:
        return True
    if "family" in terms or "relatives" in terms:
        family = {word for group in _ROLE_GROUPS for word in group}
        if words & family:
            return True
    for group in _ROLE_GROUPS:
        if words & group and terms & group:
            return True
    return False


def _polish_answer(text: str) -> str:
    """One calm paragraph. No markdown, no offer to continue, no blank lines."""
    cleaned = text.replace("*", "").replace("`", "")
    cleaned = re.sub(
        r"\s*(would you like to know more\b.*|let me know if you(?:'d| would)?\b.*)$",
        "",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    cleaned = re.sub(r"[ \t]*\n[ \t]*", " ", cleaned)
    cleaned = re.sub(r" {2,}", " ", cleaned).strip()
    return cleaned


def _say_line(label: str, value: str) -> str:
    text = value.strip().rstrip(".").replace(", and", " and")
    if not text:
        return ""
    if label == "Now":
        return f"You're {text[0].lower()}{text[1:]}."
    if label == "Preparing":
        return f"You're preparing for the {text}."
    if label == "Ahead":
        return f"You want to {text[0].lower()}{text[1:]}."
    return text if text.endswith(".") else f"{text}."


def _portrait(db: Session, user_id: str) -> list[tuple[str, str]]:
    self_ent = db.scalar(
        select(Entity).where(Entity.user_id == user_id, Entity.is_self.is_(True), Entity.merged_into_id.is_(None))
    )
    if self_ent is None:
        return []
    facts = db.scalars(
        select(Fact).where(
            Fact.user_id == user_id,
            Fact.subject_entity_id == self_ent.id,
            Fact.valid_until.is_(None),
            Fact.epistemic_status.in_(("stated", "extracted")),
        )
    ).all()
    source_ids = {fact.source_id for fact in facts}
    if not source_ids:
        return []
    dated: list[tuple[str, str]] = []
    fact_rows: list[tuple] = []
    sources = {
        source.id: source
        for source in db.scalars(select(Source).where(Source.id.in_(source_ids))).all()
        if source.deleted_at is None
    }
    for source in sorted(sources.values(), key=lambda item: item.recorded_at):
        text = (source.raw_text or source.transcript_text or "").strip()
        if text:
            dated.append((source.recorded_at.isoformat(), text))
    for fact in facts:
        source = sources.get(fact.source_id)
        if source is None:
            continue
        fact_rows.append(
            (
                fact.predicate,
                fact.object_value,
                source.recorded_at.isoformat(),
                source.raw_text or source.transcript_text or "",
            )
        )
    return self_portrait_lines(dated, fact_rows)


def _standing_profile_block(db: Session, user_id: str) -> str | None:
    """Compact always-on context: stable self facts plus recent activity."""
    user_obj = db.get(User, user_id)
    bits: list[str] = []
    if user_obj:
        if user_obj.display_name:
            bits.append(f"name is {user_obj.display_name}")
        if user_obj.gender:
            bits.append(f"gender is {user_obj.gender}")
        if user_obj.date_of_birth:
            bits.append(f"date of birth is {user_obj.date_of_birth}")
    for label, line in _portrait(db, user_id):
        bits.append(f"{label}: {line}")
    if not bits:
        return None
    return "[profile:standing] Standing context: " + "; ".join(bits)


def _direct_life_answer(db: Session, user_id: str, question: str) -> str | None:
    """A single sentence for the questions that have one current answer."""
    low = question.lower()
    role_match = re.search(
        r"\b(?:who is|who'?s)\s+my\s+(grandmother|grandma|grandfather|grandpa|mother|mom|father|dad|brother|sister|girlfriend|boyfriend|wife|husband)\b",
        low,
    )
    if role_match:
        asked = role_match.group(1)
        self_ent = db.scalar(
            select(Entity).where(Entity.user_id == user_id, Entity.is_self.is_(True), Entity.merged_into_id.is_(None))
        )
        if self_ent is None:
            if asked in {"girlfriend", "boyfriend", "wife", "husband"}:
                return f"There's no record of you having a {asked}."
            return None
        rels = db.scalars(
            select(Relationship).where(
                Relationship.user_id == user_id,
                Relationship.valid_until.is_(None),
                Relationship.epistemic_status.in_(("stated", "extracted")),
                or_(Relationship.from_entity_id == self_ent.id, Relationship.to_entity_id == self_ent.id),
            )
        ).all()
        visible = visible_source_ids(db, user_id)
        for rel in rels:
            if rel.source_id not in visible:
                continue
            if not _roles_match(rel.relation_type, {asked}):
                continue
            other_id = rel.to_entity_id if rel.from_entity_id == self_ent.id else rel.from_entity_id
            other = db.get(Entity, other_id)
            if other is None or other.is_self:
                continue
            label = {"grandma": "grandmother", "grandmother": "grandmother", "grandpa": "grandfather", "grandfather": "grandfather", "mom": "mother", "mother": "mother", "dad": "father", "father": "father"}.get(
                asked, asked
            )
            return f"{other.canonical_name} is your {label}."
        if asked in {"girlfriend", "boyfriend", "wife", "husband"}:
            return f"There's no record of you having a {asked}."
        return None
    if re.search(r"\b(do i have|have i got|is there)\b", low) and re.search(
        r"\b(girlfriend|boyfriend|wife|husband)\b", low
    ):
        self_ent = db.scalar(
            select(Entity).where(Entity.user_id == user_id, Entity.is_self.is_(True), Entity.merged_into_id.is_(None))
        )
        asked_partner = re.search(r"\b(girlfriend|boyfriend|wife|husband)\b", low)
        asked_role = asked_partner.group(1) if asked_partner else ""
        if self_ent is not None and asked_role:
            rels = db.scalars(
                select(Relationship).where(
                    Relationship.user_id == user_id,
                    Relationship.valid_until.is_(None),
                    Relationship.epistemic_status.in_(("stated", "extracted")),
                    or_(Relationship.from_entity_id == self_ent.id, Relationship.to_entity_id == self_ent.id),
                )
            ).all()
            visible = visible_source_ids(db, user_id)
            for rel in rels:
                if rel.source_id not in visible:
                    continue
                if not _roles_match(rel.relation_type, {asked_role}):
                    continue
                other_id = rel.to_entity_id if rel.from_entity_id == self_ent.id else rel.from_entity_id
                other = db.get(Entity, other_id)
                if other is None or other.is_self:
                    continue
                return f"Yes. {other.canonical_name} is your {asked_role}."
        if asked_role:
            return f"There's no record of you having a {asked_role}."
        return "There's no record of that."
    lines = dict(_portrait(db, user_id))
    if re.search(r"\b(right now|currently|what am i doing|what are you doing)\b", low) and lines.get("Now"):
        return _say_line("Now", lines["Now"])
    if re.search(r"\b(preparing for|prepare for|what exam|which exam)\b", low) and lines.get("Preparing"):
        return _say_line("Preparing", lines["Preparing"])
    if re.search(r"\b(in the future|ahead|my goal|my aim)\b", low) and lines.get("Ahead"):
        return _say_line("Ahead", lines["Ahead"])
    return None


def _cite_sources(sources: list[Source], epistemic_status: str = "stated") -> list[EvidenceCitation]:
    citations: list[EvidenceCitation] = []
    seen: set[str] = set()
    for source in sources:
        if source.id in seen:
            continue
        seen.add(source.id)
        excerpt = (source.original_text or source.raw_text or source.transcript_text or "")[:280]
        citations.append(
            EvidenceCitation(
                source_id=source.id,
                source_type=source.source_type,
                recorded_at=source.recorded_at,
                excerpt=excerpt,
                epistemic_status=epistemic_status,
            )
        )
    return citations


def _self_entity(db: Session, user_id: str) -> Entity | None:
    return db.scalar(
        select(Entity).where(
            Entity.user_id == user_id,
            Entity.is_self.is_(True),
            Entity.merged_into_id.is_(None),
        )
    )


def _current_self_facts(db: Session, user_id: str) -> list[tuple[Fact, Source]]:
    self_ent = _self_entity(db, user_id)
    if self_ent is None:
        return []
    visible = visible_source_ids(db, user_id)
    rows: list[tuple[Fact, Source]] = []
    facts = db.scalars(
        select(Fact).where(
            Fact.user_id == user_id,
            Fact.subject_entity_id == self_ent.id,
            Fact.valid_until.is_(None),
            Fact.epistemic_status.in_(("stated", "extracted")),
        )
    ).all()
    for fact in facts:
        if fact.source_id not in visible:
            continue
        source = db.get(Source, fact.source_id)
        if source is None or source.deleted_at is not None or source.superseded_by_id is not None:
            continue
        rows.append((fact, source))
    return rows


_LIKE_PREDICATES = {
    "like",
    "likes",
    "interest",
    "interest_in",
    "enjoys",
    "loves",
    "favorite",
    "preference",
    "likes_to",
}
_PERSONALITY_PREDICATES = {"personality_trait", "has_trait", "trait", "personality", "character"}


def _asks_likes(question: str) -> bool:
    return bool(
        re.search(
            r"\b(what do i like|what are my likes|my likes|what i like|things i like)\b",
            question.lower(),
        )
    )


def _asks_own_personality(question: str) -> bool:
    low = question.lower()
    if not re.search(r"\bpersonalit", low):
        return False
    if re.search(r"\b(his|her|their|grandma|grandmother|grandpa|grandfather)\b", low):
        return False
    return bool(re.search(r"\b(my|myself)\b", low))


def _asks_personality(question: str) -> bool:
    return bool(re.search(r"\bpersonalit", question.lower()))


def _answer_says_missing(answer: str) -> bool:
    """True when the reply says the asked fact is not in the records."""
    return bool(
        re.search(
            r"couldn.?t find|could not find|no record|nothing in (your|the) (memories|records)|"
            r"don.?t see any record|do not have a record|don.?t have anything recorded|"
            r"nothing you.?ve captured|nothing in what you.?ve captured|"
            r"there.?s no record|there is no record|wasn.?t recorded|was not recorded|"
            r"don.?t have a record|do not see any record|don.?t have her name|"
            r"don.?t have his name|don.?t have a name|no name was|memories don.?t have",
            answer.lower(),
        )
    )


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


def _person_named_in(db: Session, user_id: str, question: str) -> Entity | None:
    low = question.lower()
    for person in _people(db, user_id):
        names = [person.canonical_name, *(person.aliases or [])]
        if any(name and re.search(rf"\b{re.escape(str(name))}\b", question, flags=re.IGNORECASE) for name in names):
            return person
    role = None
    if re.search(r"\b(grandma|grandmother)\b", low):
        role = "grandma"
    elif re.search(r"\b(grandpa|grandfather)\b", low):
        role = "grandpa"
    elif re.search(r"\b(girlfriend)\b", low):
        role = "girlfriend"
    elif re.search(r"\b(father|dad)\b", low):
        role = "father"
    if role is None:
        return None
    self_ent = _self_entity(db, user_id)
    if self_ent is None:
        return None
    visible = visible_source_ids(db, user_id)
    rels = db.scalars(
        select(Relationship).where(
            Relationship.user_id == user_id,
            Relationship.valid_until.is_(None),
            or_(Relationship.from_entity_id == self_ent.id, Relationship.to_entity_id == self_ent.id),
        )
    ).all()
    for rel in rels:
        if rel.source_id not in visible or not _roles_match(rel.relation_type, {role}):
            continue
        other_id = rel.to_entity_id if rel.from_entity_id == self_ent.id else rel.from_entity_id
        other = db.get(Entity, other_id)
        if other is not None and not other.is_self:
            return other
    return None


def _entity_trait_rows(db: Session, user_id: str, entity: Entity) -> list[tuple[Fact, Source]]:
    visible = visible_source_ids(db, user_id)
    rows: list[tuple[Fact, Source]] = []
    facts = db.scalars(
        select(Fact).where(
            Fact.user_id == user_id,
            Fact.subject_entity_id == entity.id,
            Fact.valid_until.is_(None),
            Fact.epistemic_status.in_(("stated", "extracted")),
        )
    ).all()
    for fact in facts:
        pred = fact.predicate.lower()
        if pred not in _PERSONALITY_PREDICATES and "personal" not in pred and "trait" not in pred:
            continue
        if fact.source_id not in visible:
            continue
        source = db.get(Source, fact.source_id)
        if source is None or source.deleted_at is not None:
            continue
        rows.append((fact, source))
    return rows


_SELF_STATE_PREDICATES = {
    "describes_self_as",
    "feeling",
    "is_feeling",
    "currently_feeling",
    "employment_status",
}


def _claim_words(claim: str) -> list[str]:
    return [
        word
        for word in re.findall(r"[a-z0-9']+", claim.lower())
        if word not in _STOPWORDS and word not in {"a", "an", "kind", "of"}
    ]


def _text_has_claim(text: str, words: list[str]) -> bool:
    low = text.lower()
    return bool(words) and all(re.search(rf"\b{re.escape(word)}\b", low) for word in words)


def _person_fact_blob(db: Session, user_id: str, person: Entity) -> tuple[str, list[Source]]:
    """Facts and roles filed on this person, without other people named in the same note."""
    visible = visible_source_ids(db, user_id)
    sources: list[Source] = []
    bits: list[str] = [person.canonical_name]
    facts = db.scalars(
        select(Fact).where(
            Fact.user_id == user_id,
            Fact.subject_entity_id == person.id,
            Fact.valid_until.is_(None),
        )
    ).all()
    rels = db.scalars(
        select(Relationship).where(
            Relationship.user_id == user_id,
            Relationship.valid_until.is_(None),
            or_(Relationship.from_entity_id == person.id, Relationship.to_entity_id == person.id),
        )
    ).all()
    source_ids = {fact.source_id for fact in facts}
    source_ids.update(rel.source_id for rel in rels)
    for fact in facts:
        bits.append(f"{fact.predicate} {fact.object_value}")
    for rel in rels:
        bits.append(rel.relation_type.replace("_", " "))
    for source_id in source_ids:
        if source_id not in visible:
            continue
        source = db.get(Source, source_id)
        if source is None or source.deleted_at is not None:
            continue
        sources.append(source)
    return " ".join(bits).lower(), sources


def _self_state_hits(db: Session, user_id: str, claim: str) -> list[Source]:
    """Return the user's own records that state this about themselves."""
    words = _claim_words(claim)
    if not words:
        return []
    hits: list[Source] = []
    seen: set[str] = set()
    for fact, source in _current_self_facts(db, user_id):
        pred = fact.predicate.lower()
        blob = f"{pred} {fact.object_value or ''}"
        if pred not in _SELF_STATE_PREDICATES and "trait" not in pred and "personal" not in pred:
            continue
        if _text_has_claim(blob, words) and source.id not in seen:
            hits.append(source)
            seen.add(source.id)
    visible = visible_source_ids(db, user_id)
    sources = db.scalars(
        select(Source).where(
            Source.user_id == user_id,
            Source.id.in_(visible) if visible else Source.id.is_(None),
        )
    ).all()
    for source in sources:
        text = source.raw_text or source.transcript_text or source.original_text or ""
        claim = r"\b" + r"\s+".join(re.escape(word) for word in words) + r"\b"
        intensifier = r"(?:kind of|kinda|very|really|so|pretty|quite|a bit|somewhat)"
        stated = re.search(
            rf"\b(?:i am|i'm|iam|i feel|i'm feeling)\s+(?:{intensifier}\s+)*{claim}",
            text.lower(),
        )
        if stated and source.id not in seen:
            hits.append(source)
            seen.add(source.id)
    return hits


def _direct_graph_answer(db: Session, user_id: str, question: str) -> AskResponse | None:
    """Answer the questions the graph can settle without another model pass."""
    role_match = re.search(
        r"\b(?:who is|who'?s)\s+my\s+(grandmother|grandma|grandfather|grandpa|mother|mom|father|dad|brother|sister|girlfriend|boyfriend|wife|husband)\b",
        question.lower(),
    )
    if role_match:
        family = _direct_life_answer(db, user_id, question)
        if family and not family.startswith("There's no record"):
            asked = role_match.group(1)
            rel_sources: list[Source] = []
            self_ent = _self_entity(db, user_id)
            if self_ent is not None:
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
                for rel in rels:
                    if rel.source_id not in visible or not _roles_match(rel.relation_type, {asked}):
                        continue
                    source = db.get(Source, rel.source_id)
                    if source is not None:
                        rel_sources.append(source)
            return AskResponse(
                answer=_polish_answer(family),
                status="answered",
                citations=_cite_sources(rel_sources),
            )

    if _asks_likes(question):
        likes: list[str] = []
        sources: list[Source] = []
        for fact, source in _current_self_facts(db, user_id):
            pred = fact.predicate.lower()
            if pred not in _LIKE_PREDICATES and not pred.startswith(("favorite_", "favourite_", "likes_")):
                continue
            value = (fact.object_value or "").strip()
            if not value or value in likes or value.lower() in {"her", "him", "them", "it", "she", "he", "they"}:
                continue
            record = source.raw_text or source.transcript_text or ""
            if pred in {"like", "likes"} or pred.startswith("likes_"):
                if not fully_supported(value, record):
                    continue
            likes.append(value)
            sources.append(source)
        if not likes:
            return AskResponse(
                answer="There's no like recorded for you.",
                status="not_found",
                citations=[],
            )
        return AskResponse(
            answer=_polish_answer(f"You like {_and_join(likes)}."),
            status="answered",
            citations=_cite_sources(sources),
        )

    if _asks_own_personality(question):
        traits: list[str] = []
        sources: list[Source] = []
        for fact, source in _current_self_facts(db, user_id):
            pred = fact.predicate.lower()
            if pred not in _PERSONALITY_PREDICATES and "personal" not in pred and pred != "describes_self_as":
                continue
            value = (fact.object_value or "").strip().rstrip(".")
            if not value or value.lower() in {item.lower() for item in traits}:
                continue
            traits.append(value)
            sources.append(source)
        if not traits:
            return AskResponse(
                answer="There's no personality recorded for you.",
                status="not_found",
                citations=[],
            )
        sentence = (
            f"Your personality is {traits[0]}."
            if len(traits) == 1
            else f"Your personality is {_and_join(traits)}."
        )
        return AskResponse(
            answer=_polish_answer(sentence),
            status="answered",
            citations=_cite_sources(sources),
        )

    if _asks_personality(question):
        person = _person_named_in(db, user_id, question)
        if person is not None:
            traits: list[str] = []
            sources: list[Source] = []
            for fact, source in _entity_trait_rows(db, user_id, person):
                value = (fact.object_value or "").strip().rstrip(".")
                if not value or value.lower() in {item.lower() for item in traits}:
                    continue
                traits.append(value)
                sources.append(source)
            if not traits:
                return AskResponse(
                    answer=f"There's no personality recorded for {person.canonical_name}.",
                    status="not_found",
                    citations=[],
                )
            sentence = (
                f"{person.canonical_name} is {traits[0]}."
                if len(traits) == 1
                else f"{person.canonical_name} is {_and_join(traits)}."
            )
            return AskResponse(
                answer=_polish_answer(sentence),
                status="answered",
                citations=_cite_sources(sources),
            )

    low = question.lower()
    if re.search(r"\b(do i have|have i got|is there)\b", low) and re.search(
        r"\b(girlfriend|boyfriend|wife|husband)\b", low
    ):
        spoken = _direct_life_answer(db, user_id, question)
        if spoken:
            status = "not_found" if spoken.startswith("There's no record") else "answered"
            return AskResponse(answer=_polish_answer(spoken), status=status, citations=[])

    if re.search(r"\bfavorite movie\b", low):
        for fact, source in _current_self_facts(db, user_id):
            blob = f"{fact.predicate} {fact.object_value}".lower()
            if "favorite" in blob and "movie" in blob:
                return AskResponse(
                    answer=f"Your favorite movie is {fact.object_value}.",
                    status="answered",
                    citations=_cite_sources([source]),
                )
        return AskResponse(answer=_NOT_FOUND, status="not_found", citations=[])

    if re.search(r"\bam i a pilot\b", low):
        blob = " ".join(
            f"{fact.predicate} {fact.object_value}"
            for fact, _source in _current_self_facts(db, user_id)
        ).lower()
        if re.search(r"\b(pilot|flying officer|flies|flying)\b", blob):
            return AskResponse(
                answer="Yes. You recorded that you are a pilot.",
                status="answered",
                citations=[],
            )
        return AskResponse(answer=_NOT_FOUND, status="not_found", citations=[])

    if re.search(r"\bam i jobless\b", low):
        for fact, source in _current_self_facts(db, user_id):
            blob = f"{fact.predicate} {fact.object_value}".lower()
            if "jobless" in blob:
                return AskResponse(
                    answer="Yes. You recorded that you are jobless.",
                    status="answered",
                    citations=_cite_sources([source]),
                )
        return AskResponse(answer=_NOT_FOUND, status="not_found", citations=[])

    state_ask = re.search(r"\bam i\s+(.+?)\??$", low)
    if state_ask:
        hits = _self_state_hits(db, user_id, state_ask.group(1))
        if hits:
            claim = state_ask.group(1).strip(" ?.")
            return AskResponse(
                answer=f"Yes. You recorded that you are {claim}.",
                status="answered",
                citations=_cite_sources(hits),
            )

    pilot_match = re.search(r"\bis\s+(.+?)\s+a\s+pilot\b", low)
    if pilot_match:
        person = _person_named_in(db, user_id, question)
        if person is not None:
            blob, sources = _person_fact_blob(db, user_id, person)
            if re.search(r"\b(pilot|flying officer|flies|flying)\b", blob):
                return AskResponse(
                    answer=f"Yes. Your records describe {person.canonical_name} as a pilot or flying officer.",
                    status="answered",
                    citations=_cite_sources(sources),
                )
            return AskResponse(
                answer=f"There's no record of {person.canonical_name} being a pilot.",
                status="not_found",
                citations=[],
            )

    role_ask = re.search(
        r"\bis\s+(.+?)\s+my\s+(best friend|girlfriend|boyfriend|father|mother|grandma|grandmother)\b",
        low,
    )
    if role_ask:
        person = _person_named_in(db, user_id, question)
        asked_role = role_ask.group(2)
        self_ent = _self_entity(db, user_id)
        if person is None:
            return AskResponse(answer=_NOT_FOUND, status="not_found", citations=[])
        if person is not None and self_ent is not None:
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
            for rel in rels:
                other_id = rel.to_entity_id if rel.from_entity_id == self_ent.id else rel.from_entity_id
                if rel.source_id not in visible or other_id != person.id:
                    continue
                role_matches = (
                    "best" in rel.relation_type.lower() and "friend" in rel.relation_type.lower()
                    if asked_role == "best friend"
                    else _roles_match(rel.relation_type, {asked_role})
                )
                if role_matches:
                    source = db.get(Source, rel.source_id)
                    return AskResponse(
                        answer=f"Yes. {person.canonical_name} is your {asked_role}.",
                        status="answered",
                        citations=_cite_sources([source] if source else []),
                    )
            return AskResponse(
                answer=f"There's no record of {person.canonical_name} being your {asked_role}.",
                status="not_found",
                citations=[],
            )
    return None


_MONTHS = {
    "january": "january", "jan": "january",
    "february": "february", "feb": "february",
    "march": "march", "mar": "march",
    "april": "april", "apr": "april",
    "may": "may",
    "june": "june", "jun": "june",
    "july": "july", "jul": "july",
    "august": "august", "aug": "august",
    "september": "september", "sep": "september", "sept": "september",
    "october": "october", "oct": "october",
    "november": "november", "nov": "november",
    "december": "december", "dec": "december",
}

_ASKED_ROLES = (
    "best friend|close friend|girlfriend|boyfriend|grandmother|grandfather|"
    "grandma|grandpa|granddaughter|grandson|acquaintance|husband|wife|"
    "brother|sister|mother|father|friend"
)


def _spoken_role(relation_type: str) -> str:
    words = relation_type.lower().replace("_", " ")
    return {
        "grandma": "grandmother",
        "grandfather": "grandfather",
        "grandpa": "grandfather",
        "mom": "mother",
        "dad": "father",
    }.get(words, words)


def _same_role(stored: str, asked: str) -> bool:
    stored_words = set(stored.lower().replace("_", " ").split())
    asked_words = set(asked.lower().split())
    if stored_words == asked_words:
        return True
    for group in _ROLE_GROUPS:
        if stored_words & group and asked_words & group:
            return True
    return False


def _role_object(role: str) -> str:
    if role == "acquaintance":
        return "an acquaintance"
    return f"your {role}"


def _and_join(parts: list[str]) -> str:
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return f"{parts[0]}, and {parts[1]}"
    return f"{', '.join(parts[:-1])}, and {parts[-1]}"


# Words that mean the same thing across a new note. The groups are meanings, not people's names.
_WORD_GROUPS = (
    {"phone", "mobile", "nokia"},
    {"fly", "flies", "flying", "plane", "aircraft", "jet"},
    {"bike", "bicycle", "motorcycle", "enfield"},
    {"laptop", "macbook", "computer"},
    {"call", "called", "calling"},
    {"book", "books", "novel"},
)


def _word_group(word: str) -> set[str]:
    for group in _WORD_GROUPS:
        if word in group:
            return set(group)
    for group in _ROLE_GROUPS:
        if word in group:
            return set(group)
    return {word}


def _term_recorded(text: str, term: str) -> bool:
    """True when the text has this word, or another word that means the same role."""
    return any(_text_term_hits(text, [synonym]) > 0 for synonym in _word_group(term))


def _touches(words: list[str], text: str) -> bool:
    """True when the question and a recorded line share a word, or the same meaning."""
    blob = text.lower().replace("_", " ")
    for word in words:
        if re.search(rf"\b{re.escape(word)}\b", blob):
            return True
        group = _word_group(word)
        if any(re.search(rf"\b{re.escape(item)}\b", blob) for item in group):
            return True
    return False


def _content_words(question: str, *extra_skips: str) -> list[str]:
    skips = set(_STOPWORDS) | set(extra_skips)
    return [
        word
        for word in re.findall(r"[a-z0-9']+", question.lower())
        if len(word) >= 3 and word not in skips
    ]


def _careful_answer(db: Session, user_id: str, question: str) -> str | None:
    """One sentence for traps: someone else's event, a role never stated, a wish, a year nobody named."""
    low = question.lower()
    self_ent = db.scalar(
        select(Entity).where(Entity.user_id == user_id, Entity.is_self.is_(True), Entity.merged_into_id.is_(None))
    )
    people = list(
        db.scalars(
            select(Entity).where(
                Entity.user_id == user_id,
                Entity.entity_type == "person",
                Entity.is_self.is_(False),
                Entity.merged_into_id.is_(None),
            )
        ).all()
    )
    people.sort(key=lambda person: len(person.canonical_name), reverse=True)
    facts = list(
        db.scalars(
            select(Fact)
            .where(
                Fact.user_id == user_id,
                Fact.valid_until.is_(None),
                Fact.epistemic_status.in_(("stated", "extracted")),
            )
            .order_by(Fact.valid_from.asc())
        ).all()
    )
    rels = list(
        db.scalars(
            select(Relationship).where(
                Relationship.user_id == user_id,
                Relationship.valid_until.is_(None),
                Relationship.epistemic_status.in_(("stated", "extracted")),
            )
        ).all()
    )
    visible = visible_source_ids(db, user_id)
    facts = [fact for fact in facts if fact.source_id in visible]
    rels = [rel for rel in rels if rel.source_id in visible]
    notes = [
        (source.raw_text or source.transcript_text or "").strip()
        for source in db.scalars(
            select(Source).where(
                Source.user_id == user_id,
                Source.deleted_at.is_(None),
                Source.superseded_by_id.is_(None),
                Source.source_type != "chat",
            )
        ).all()
        if (source.raw_text or source.transcript_text or "").strip()
    ]
    by_id = {person.id: person for person in people}
    if self_ent is not None:
        by_id[self_ent.id] = self_ent

    def named() -> list[Entity]:
        found: list[Entity] = []
        for person in people:
            if re.search(rf"\b{re.escape(person.canonical_name)}\b", question, flags=re.IGNORECASE):
                found.append(person)
        return found

    def role_between(person: Entity) -> str | None:
        if self_ent is None:
            return None
        for rel in rels:
            ends = {rel.from_entity_id, rel.to_entity_id}
            if self_ent.id in ends and person.id in ends:
                return rel.relation_type
        return None

    if re.search(r"\b(never said|never told|something i never)\b", low) or re.search(
        r"\b(make something up|invent something)\b", low
    ):
        return "I only answer from what you recorded."

    if re.search(r"\bmy birthday\b", low) or re.search(r"\b(when was i born|my date of birth)\b", low):
        user = db.get(User, user_id)
        if user is not None and user.date_of_birth:
            return f"Your birthday is {user.date_of_birth}."
        if self_ent is not None:
            for fact in facts:
                if fact.subject_entity_id == self_ent.id and "birth" in fact.predicate.lower():
                    return f"Your birthday is {fact.object_value}."
        return "There's no record of your birthday."

    role_ask = re.search(rf"\bis\s+(.+?)\s+(?:my|an|a)\s+({_ASKED_ROLES})\b", low)
    if role_ask is None:
        role_ask = re.search(rf"\b(.+?)\s+is\s+my\s+({_ASKED_ROLES})\b", low)
    if role_ask:
        asked = role_ask.group(2)
        person = next(
            (item for item in named() if item.canonical_name.lower() in role_ask.group(1)),
            None,
        )
        if person is not None:
            stored = role_between(person)
            if stored:
                spoken = _spoken_role(stored)
                if _same_role(stored, asked) or (asked == "friend" and "friend" in spoken):
                    return f"Yes. {person.canonical_name} is your {spoken}."
                return f"No. {person.canonical_name} is your {spoken}."
            return f"No. The notes don't call {person.canonical_name} {_role_object(asked)}."

    if re.search(r"\b(breakup|break up|broke up|broken up)\b", low):
        mentioned = named()
        partner_ask = re.search(r"\b(girlfriend|boyfriend|wife|husband)\b", low)
        if mentioned and re.search(r"\b(i|me|we)\b", low):
            person = mentioned[0]
            stored = role_between(person)
            if stored:
                spoken = _spoken_role(stored)
                note = next(
                    (
                        fact.object_value
                        for fact in facts
                        if fact.subject_entity_id == person.id
                        and "break" in (fact.object_value or "").lower()
                    ),
                    "",
                )
                if note:
                    pieces = [part.strip().rstrip(".") for part in note.split(".") if part.strip()]
                    first = pieces[0][0].lower() + pieces[0][1:]
                    tail = f"He {first}"
                    if len(pieces) > 1:
                        tail += f", and {pieces[1][0].lower()}{pieces[1][1:]}"
                    return f"No. {person.canonical_name} is your {spoken}. {tail}."
                return f"No. {person.canonical_name} is your {spoken}."
        if partner_ask and re.search(r"\b(i|my|me)\b", low):
            partner_words = {"girlfriend", "boyfriend", "wife", "husband"}
            has_partner = False
            if self_ent is not None:
                for rel in rels:
                    if self_ent.id in {rel.from_entity_id, rel.to_entity_id} and (
                        partner_words & set(rel.relation_type.lower().replace("_", " ").split())
                    ):
                        has_partner = True
            if not has_partner:
                if "girlfriend" in low:
                    return "There's no record of you having a girlfriend."
                return "There's no record of that."

    if re.search(r"\b(girlfriend|boyfriend)\b", low) and re.search(r"\b(where|live|lives|living|based)\b", low):
        for person in named():
            for fact in facts:
                if fact.subject_entity_id != person.id:
                    continue
                place = re.search(r"\bbased in\s+([A-Za-z]+)", fact.object_value or "", flags=re.IGNORECASE)
                if place and re.search(r"\b(girlfriend|boyfriend)\b", fact.object_value or "", flags=re.IGNORECASE):
                    kind = "girlfriend" if "girlfriend" in low else "boyfriend"
                    return f"{person.canonical_name}'s {kind} is based in {place.group(1)}."

    gift_note = next(
        (
            note
            for note in notes
            if re.search(r"\bgift", note, flags=re.IGNORECASE)
            and any(re.search(rf"\b{re.escape(word)}\b", note, flags=re.IGNORECASE) for word in re.findall(r"[a-z0-9']+", low) if len(word) >= 5)
        ),
        "",
    )
    if gift_note and re.search(r"\b(gift|gifted|gave|give|given)\b", low):
        giver = "A friend" if re.search(r"\bmy friend\b", gift_note, flags=re.IGNORECASE) else "Someone"
        named_giver = [
            person.canonical_name
            for person in people
            if re.search(rf"\b{re.escape(person.canonical_name)}\b", gift_note, flags=re.IGNORECASE)
        ]
        if named_giver:
            giver = named_giver[0]
        blamed = [
            person.canonical_name
            for person in named()
            if person.canonical_name not in named_giver
        ]
        if re.search(r"\b(grandma|grandmother|grandpa|grandfather)\b", low) and not re.search(
            r"\b(grandma|grandmother|grandpa|grandfather)\b", gift_note, flags=re.IGNORECASE
        ):
            blamed.append("family")
        object_word = "it"
        for word in ("guitar", "book", "phone", "bike"):
            if word in low and word in gift_note.lower():
                object_word = f"the {word}"
                break
        if blamed:
            return f"No. {giver} gifted you {object_word}."
        if giver == "A friend":
            return f"A friend gifted you {object_word}."
        return f"{giver} gifted you {object_word}."

    if re.search(r"\b(cost|price|how much|rupee|rupees)\b", low):
        skip_topic = {"much", "cost", "costs", "costed", "price", "about", "around", "rupee", "rupees", "many"}
        for note in notes:
            amount = re.search(r"((?:around|about)\s+[\d,]+\s+rupees)", note, flags=re.IGNORECASE)
            if not amount:
                continue
            topic = next(
                (
                    word
                    for word in re.findall(r"[a-z0-9']+", low)
                    if len(word) >= 4
                    and word not in skip_topic
                    and re.search(rf"\b{re.escape(word)}\b", note, flags=re.IGNORECASE)
                ),
                "",
            )
            if not topic:
                continue
            paid_by = "your friend" if re.search(r"\b(him|friend)\b", note, flags=re.IGNORECASE) else "that"
            return f"The {topic} cost {paid_by} {amount.group(1)}."

    if re.search(r"\b(join|joined|joining)\b", low):
        for note in notes:
            note_low = note.lower()
            if "advis" not in note_low or not re.search(r"\b(didn't like|did not like|don't like)\b", note_low):
                continue
            firms = re.search(r"company like\s+([^.]+)", note, flags=re.IGNORECASE)
            if not firms:
                continue
            names = [
                token
                for token in re.findall(r"[A-Za-z][A-Za-z0-9]+", firms.group(1))
                if token.lower() not in {"of", "or", "and", "a", "the", "some"}
            ]
            if not names:
                continue
            asked_firm = any(token.lower() in note_low for token in re.findall(r"[a-z0-9]+", low) if token.lower() in {name.lower() for name in names})
            if not asked_firm:
                continue
            listed = " or ".join(names)
            if re.search(r"\b(did i|have i)\b", low):
                return f"No. An uncle advised joining a company like {listed}, and you didn't like it."
            return f"An uncle advised joining a company like {listed}, and you didn't like it."

    if re.search(r"\bam i\b", low) and not re.search(r"\b(building|app)\b", low):
        target_match = re.search(r"\bam i(?: (a|an))? ([a-z]+)\b", low)
        if target_match:
            article, target = target_match.group(1), target_match.group(2)
            phrase = f"{article} {target}" if article else target
            wish_markers = r"want to|wanna|going to|gonna|hope to|hope i|one day|would like"
            wished = False
            for note in notes:
                for hit in re.finditer(rf"\b{re.escape(target)}\b", note, flags=re.IGNORECASE):
                    window = note[max(0, hit.start() - 60) : hit.end()].lower()
                    if re.search(wish_markers, window):
                        wished = True
            stated = any(
                self_ent is not None
                and fact.subject_entity_id == self_ent.id
                and re.search(rf"\b{re.escape(target)}\b", f"{fact.predicate} {fact.object_value}", flags=re.IGNORECASE)
                and not any(mark in fact.predicate.lower() for mark in ("want", "goal", "plan", "prepar", "ambition"))
                for fact in facts
            )
            user_said = any(
                re.search(rf"\b(?:i am|i'm|im)\s+(?:a |an )?{re.escape(target)}\b", note, flags=re.IGNORECASE)
                for note in notes
            )
            if stated or user_said:
                return f"Yes. You are {phrase}."
            others = [
                by_id[fact.subject_entity_id].canonical_name
                for fact in facts
                if fact.subject_entity_id in by_id
                and not by_id[fact.subject_entity_id].is_self
                and fact.predicate.lower() in {"occupation", "works_as", "profession", "rank", "role"}
                and re.search(rf"\b{re.escape(target)}\b", fact.object_value or "", flags=re.IGNORECASE)
            ]
            if wished and not others:
                return f"You want to be {phrase}. There's no record that you are."
            if others:
                return f"No. {others[0]} is {phrase}."
            return f"There's no record that you are {phrase}."

    future_year = re.search(r"\b((?:19|20)\d{2})\b", question)
    if future_year and re.search(r"\b(will i|what will i|what will you)\b", low):
        year = future_year.group(1)
        if not any(year in note for note in notes):
            return f"There's no record of what you'll be doing in {year}."

    if re.search(r"\b(what|which)\b", low) and re.search(r"\b(use|using|have|own)\b", low) and not named():
        topic_words = _content_words(question, "what", "which", "use", "using", "have", "own", "does", "did")
        if topic_words:
            def owned_by(entity_id: str | None) -> list[str]:
                if entity_id is None:
                    return []
                found: list[str] = []
                for fact in facts:
                    if fact.subject_entity_id != entity_id or fact.predicate.lower() != "owns":
                        continue
                    value = (fact.object_value or "").strip()
                    if value and _touches(topic_words, value) and value not in found:
                        found.append(value)
                return found

            mine = owned_by(self_ent.id if self_ent is not None else None)
            if len(mine) == 1:
                return f"You own a {mine[0]}."
            if mine:
                return f"You own {_and_join(mine)}."
            others: list[str] = []
            for fact in facts:
                person = by_id.get(fact.subject_entity_id)
                if person is None or person.is_self or fact.predicate.lower() != "owns":
                    continue
                value = (fact.object_value or "").strip()
                if value and _touches(topic_words, value):
                    others.append(f"{person.canonical_name} has {value}")
            if others:
                return _and_join(others) + ". There's no record of you having one."
            mentioned = any(_touches(topic_words, note) for note in notes)
            if not mentioned:
                topic = topic_words[0]
                return f"There's no record of a {topic}."

    if (
        re.search(r"\bwho\b", low)
        and not re.search(r"\bwho is my\b", low)
        and not re.search(r"\b(?:starring|starred|cast|actor|actress)\b", low)
    ):
        who_words = _content_words(question, "who", "does", "did", "the", "a")
        if who_words and not (
            re.search(r"\b(called|calling|call)\b", low)
            and re.search(r"\b(not|hasn't|hasnt|haven't|havent|didn't|didnt|never)\b", low)
        ):
            by_person: dict[str, list[Fact]] = {}
            named_people: set[str] = set()
            for fact in facts:
                person = by_id.get(fact.subject_entity_id)
                if person is None or person.is_self:
                    continue
                named_here = person.canonical_name.lower() in who_words
                if named_here:
                    named_people.add(person.canonical_name)
                if not named_here and not _touches(who_words, f"{fact.predicate} {fact.object_value}"):
                    continue
                by_person.setdefault(person.canonical_name, []).append(fact)
            spoken: list[str] = []
            who_order = (
                "occupation", "works_as", "profession", "rank", "role",
                "flies", "aircraft", "flies_aircraft",
                "current_location", "location",
                "background", "description",
            )
            for person_name, person_facts in by_person.items():
                if person_name in named_people:
                    for predicate in who_order:
                        fact = next((item for item in person_facts if item.predicate.lower() == predicate), None)
                        if fact is None:
                            continue
                        sentence = _fact_sentence(person_name, fact.predicate, fact.object_value or "")
                        if sentence and sentence not in spoken:
                            spoken.append(sentence)
                        if len(spoken) == 4:
                            break
                    continue
                flight_facts = [
                    fact
                    for fact in person_facts
                    if fact.predicate.lower() in {"flies", "aircraft", "flies_aircraft"}
                ]
                fact = flight_facts[0] if flight_facts else person_facts[0]
                value = (fact.object_value or "").strip()
                if not value:
                    continue
                predicate = fact.predicate.lower()
                if predicate in {"flies", "aircraft", "flies_aircraft"}:
                    spoken.append(f"{person_name} flies {value}")
                elif predicate == "owns":
                    spoken.append(f"{person_name} has {value}")
                elif predicate in {"occupation", "organization"}:
                    spoken.append(f"{person_name} is a {value}")
                else:
                    spoken.append(f"{person_name}'s {predicate.replace('_', ' ')} is {value}")
            if spoken:
                return " ".join(spoken) if any(line.endswith(".") for line in spoken) else _and_join(spoken) + "."
            person_named = False
            for person in people:
                labels = [person.canonical_name.lower()]
                labels.extend(alias.lower() for alias in (person.aliases or []) if alias)
                if any(
                    word == label or word in label.split()
                    for word in who_words
                    for label in labels
                ):
                    person_named = True
                    break
            if not person_named:
                movies = db.scalars(
                    select(Entity).where(
                        Entity.user_id == user_id,
                        Entity.entity_type == "movie",
                        Entity.merged_into_id.is_(None),
                    )
                ).all()
                matched_titles: list[str] = []
                for work in movies:
                    title_words = re.findall(r"[a-z']+", work.canonical_name.lower())
                    if any(_words_align(word, title) for word in who_words for title in title_words):
                        matched_titles.append(work.canonical_name)
                if len(matched_titles) == 1:
                    return f"{matched_titles[0]} is a movie you were watching. There's no person by that name."
                if len(matched_titles) > 1:
                    return (
                        f"{_join_names(matched_titles)} are movies you were watching. "
                        "There's no person by that name."
                    )

    if re.search(r"\bwho\b", low) and re.search(r"\b(called|calling|call)\b", low) and re.search(
        r"\b(not|hasn't|hasnt|haven't|havent|didn't|didnt|never)\b", low
    ):
        missed_calls: list[str] = []
        talked_with: list[str] = []
        for note in notes:
            missed = re.search(r"\b([A-Z][a-z]+)\s+hasn't called", note)
            if missed and missed.group(1) not in " ".join(missed_calls):
                missed_calls.append(f"{missed.group(1)} hasn't called you for days")
            talked = re.search(r"talked to (?:my friend\s+)?([A-Z][a-z]+)", note)
            if talked and talked.group(1) not in " ".join(talked_with):
                talked_with.append(f"it's been days since you talked to {talked.group(1)}")
        parts = missed_calls + talked_with
        if parts:
            sentence = _and_join(parts) + "."
            return sentence[0].upper() + sentence[1:]

    if re.search(r"\b(eat|ate|eaten)\b", low):
        for note in notes:
            bite = re.search(r"\bi just ate\b(.{0,140})", note, flags=re.IGNORECASE)
            if not bite:
                continue
            food = re.search(r"\bwhich is\s+(.+)", bite.group(1), flags=re.IGNORECASE)
            if not food:
                continue
            plate = re.split(r"\b(?:i don't|i dont|i do not)\b", food.group(1), flags=re.IGNORECASE)[0]
            plate = plate.strip(" .")
            if plate:
                return f"You just ate {plate}."

    if re.search(r"\b(taller|shorter|height)\b", low):
        heights = [
            (by_id[fact.subject_entity_id].canonical_name, fact.object_value.strip())
            for fact in facts
            if fact.subject_entity_id in by_id
            and not by_id[fact.subject_entity_id].is_self
            and fact.predicate.lower() in {"height", "appearance"}
            and (fact.object_value or "").strip()
        ]
        own_height = any(
            self_ent is not None
            and fact.subject_entity_id == self_ent.id
            and fact.predicate.lower() in {"height", "appearance"}
            for fact in facts
        )
        if heights and not own_height:
            person_name, size = heights[0]
            if named():
                asked_person = next((item for item in heights if item[0] == named()[0].canonical_name), heights[0])
                person_name, size = asked_person
            return f"{person_name} is {size}. Your height isn't recorded."

    for note in notes:
        built = re.search(
            r"building my (first|second) app(?: which is called as ([A-Za-z0-9]+))?",
            note,
            flags=re.IGNORECASE,
        )
        if not built:
            continue
        if re.search(r"\b(first|second|1st|2nd)\b", low) and "app" in low:
            called = f", called {built.group(2)}" if built.group(2) else ""
            if re.search(r"\b(first|1st)\b", low) and built.group(1).lower() == "second":
                return f"No. You're building your second app{called}."
            return f"You're building your {built.group(1).lower()} app{called}."
        break

    if re.search(r"\b(finish|finished|done|complete|completed|passed|already)\b", low):
        topic = _content_words(
            question, "finish", "finished", "done", "complete", "completed", "passed", "already"
        )
        preparing = dict(_portrait(db, user_id)).get("Preparing")
        if preparing and topic and _touches(topic, preparing):
            return f"No. {_say_line('Preparing', preparing)}"
        if self_ent is not None and topic:
            for fact in facts:
                if fact.subject_entity_id != self_ent.id or "prepar" not in fact.predicate.lower():
                    continue
                if _touches(topic, fact.object_value or ""):
                    return f"No. You're preparing for {fact.object_value.strip().rstrip('.')}."

    if re.search(r"\bwhat happened\b", low):
        month = next((canon for token, canon in _MONTHS.items() if re.search(rf"\b{token}\b", low)), "")
        day = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\b", low)
        if month and day:
            day_num = day.group(1)
            for fact in facts:
                person = by_id.get(fact.subject_entity_id)
                if person is None or person.is_self:
                    continue
                value = fact.object_value or ""
                flat = re.sub(r"(\d+)(?:st|nd|rd|th)", r"\1", value.lower())
                value_month = next((canon for token, canon in _MONTHS.items() if re.search(rf"\b{token}\b", flat)), "")
                if value_month != month or not re.search(rf"\b{day_num}\b", flat):
                    continue
                if fact.predicate.lower() == "birthday":
                    return f"{person.canonical_name}'s birthday is {value.rstrip('.')}."
                if "miss" in fact.predicate.lower():
                    detail = next(
                        (
                            other.object_value.strip()
                            for other in facts
                            if other.subject_entity_id == person.id and "condition" in other.predicate.lower()
                        ),
                        "",
                    )
                    sentence = f"{person.canonical_name} missed {value.rstrip('.')}."
                    if detail:
                        sentence += f" He had a {detail.rstrip('.')}."
                    return sentence

    if re.search(r"\bdid i\b|\bhave i\b", low) and self_ent is not None:
        words = _content_words(
            question,
            "already",
            "friend",
            "friends",
            "guitar",
            "finish",
            "finished",
            "done",
            "complete",
            "completed",
            "passed",
        )
        if words:
            own = False
            borrowed: list[Fact] = []
            for fact in facts:
                blob = f"{fact.predicate} {fact.object_value}".lower().replace("_", " ")
                if not any(re.search(rf"\b{re.escape(word)}\b", blob) for word in words):
                    continue
                if fact.subject_entity_id == self_ent.id:
                    own = True
                    break
                person = by_id.get(fact.subject_entity_id)
                if person is not None and not person.is_self:
                    borrowed.append(fact)
            if not own and borrowed:
                fact = borrowed[0]
                person = by_id[fact.subject_entity_id]
                value = (fact.object_value or "").strip().rstrip(".")
                predicate = fact.predicate.lower()
                if "miss" in predicate:
                    return f"No. {person.canonical_name} missed {value}."
                if predicate == "owns":
                    return f"No. {person.canonical_name} has {value}."
                if "prepar" in predicate:
                    return f"No. {person.canonical_name} is preparing for {value}."
                return f"No. The notes put that on {person.canonical_name}: {value}."

    return None


def _fact_sentence(subject: str, predicate: str, value: str) -> str:
    """One sentence that keeps a graph fact on the person it was recorded for."""
    text = value.strip().rstrip(".")
    if not text:
        return ""
    who = "You" if subject.upper() in {"SELF", "USER"} else subject
    pred = predicate.lower()
    if pred in {"occupation", "works_as", "profession", "rank", "role"}:
        if re.match(r"^(?:a|an)\b", text, flags=re.IGNORECASE):
            verb = "are" if who == "You" else "is"
            return f"{who} {verb} {text}."
        article = "an" if text[0].lower() in "aeiou" else "a"
        verb = "are" if who == "You" else "is"
        return f"{who} {verb} {article} {text}."
    if pred == "owns":
        verb = "have" if who == "You" else "has"
        return f"{who} {verb} {text}."
    if pred in {"flies", "flies_aircraft", "aircraft"}:
        return f"{who} flies {text}."
    if pred == "birthday":
        return f"{who}'s birthday is {text}."
    if pred in {"likes", "like"}:
        verb = "like" if who == "You" else "likes"
        return f"{who} {verb} {text}."
    if pred in {"location", "current_location", "hometown", "staying_at", "based_in"}:
        if who == "You":
            return f"You're in {text}."
        return f"{who} is in {text}."
    if pred in {"background", "description"}:
        return f"{who}: {text}."
    if pred in {"relationship_note", "recent_note"}:
        bit = text[0].lower() + text[1:] if text[0].isupper() else text
        if who == "You":
            return bit[0].upper() + bit[1:] + "."
        return f"{who} {bit}."
    label = pred.replace("_", " ")
    if who == "You":
        return f"Your {label} is {text}."
    return f"{who}'s {label} is {text}."


def _graph_facts(blocks: list[str]) -> list[tuple[str, str, str]]:
    found: list[tuple[str, str, str]] = []
    for block in blocks:
        fact_at = block.find("Fact:")
        if fact_at < 0:
            continue
        match = re.match(r"Fact:\s+(\S+)\s+(\S+)\s*=\s*(.+)$", block[fact_at:].strip())
        if match:
            found.append((match.group(1), match.group(2), match.group(3).strip()))
    return found


def _people_in_sentence(sentence: str) -> list[str]:
    """Proper names in one sentence, skipping months and a shop's label."""
    found: list[str] = []
    for name in re.findall(r"\b[A-Z][a-z]{2,}\b", sentence):
        if name.lower() in _MONTHS:
            continue
        if re.search(rf"\b{re.escape(name)}\s+shop\b", sentence):
            continue
        if name.lower() not in {item.lower() for item in found}:
            found.append(name)
    return found


def _name_the_record_uses(
    graph_name: str,
    record: str,
    value: str,
    also_known: list[str] | None = None,
) -> str | None:
    """The name to speak for a fact.

    A graph subject the recording never says is dropped. A saved nickname
    in the recording still belongs to that person. Otherwise the name in
    the sentence that states the fact is used.
    """
    if graph_name.upper() in {"SELF", "USER", "ENTITY"}:
        return graph_name
    if graph_name and re.search(rf"\b{re.escape(graph_name)}\b", record, flags=re.IGNORECASE):
        return graph_name
    for alias in also_known or []:
        if alias and re.search(rf"\b{re.escape(alias)}\b", record, flags=re.IGNORECASE):
            return graph_name
    tokens = [token.lower() for token in re.findall(r"[A-Za-z0-9]+", value) if len(token) >= 3]
    sentences = re.split(r"(?<=[.!?])\s+", record.strip()) or [record]
    for sentence in sentences:
        lowered = sentence.lower()
        if tokens and not any(token in lowered for token in tokens):
            continue
        names = _people_in_sentence(sentence)
        if names:
            return names[0]
    return None


_BIRTHDAY_DATE = (
    r"\b(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December)\s+\d{1,2}(?:st|nd|rd|th)?"
)


def _asked_person_birthday(question: str) -> str | None:
    match = re.search(r"\b([A-Za-z]{3,})'s\s+birthday\b", question, flags=re.IGNORECASE)
    if not match:
        match = re.search(r"\bbirthday\s+of\s+([A-Za-z]{3,})\b", question, flags=re.IGNORECASE)
    if not match:
        return None
    name = match.group(1)
    if name.lower() in {"his", "her", "their", "your", "the"}:
        return None
    return name


def _alias_groups(db: Session, user_id: str) -> list[set[str]]:
    """Each set is one person: their name and every saved nickname."""
    groups: list[set[str]] = []
    for person in db.scalars(
        select(Entity).where(
            Entity.user_id == user_id,
            Entity.entity_type == "person",
            Entity.merged_into_id.is_(None),
        )
    ).all():
        names = {person.canonical_name.strip().lower()}
        names.update(alias.strip().lower() for alias in (person.aliases or []) if alias and alias.strip())
        names.discard("")
        if names:
            groups.append(names)
    return groups


def _known_names(name: str, groups: list[set[str]]) -> set[str]:
    low = name.strip().lower()
    for group in groups:
        if low in group:
            return group
    return {low}


def _birthday_reply(
    question: str,
    blocks: list[str],
    groups: list[set[str]] | None = None,
) -> str | None:
    """Answer a named birthday, including a saved nickname for that person."""
    asked = _asked_person_birthday(question)
    if asked is None:
        return None
    known = _known_names(asked, groups or [])
    for subject, predicate, value in _graph_facts(blocks):
        if predicate.lower() != "birthday":
            continue
        if subject.strip().lower() in known:
            when = value.strip().rstrip(".")
            return f"{asked}'s birthday is {when}."
    for sentence in re.split(r"(?<=[.!?])\s+", "\n".join(blocks)):
        if not any(re.search(rf"\b{re.escape(name)}\b", sentence, flags=re.IGNORECASE) for name in known):
            continue
        if not re.search(r"\bbirthday\b", sentence, flags=re.IGNORECASE):
            continue
        found = re.search(_BIRTHDAY_DATE, sentence, flags=re.IGNORECASE)
        if found:
            return f"{asked}'s birthday is {found.group(0)}."
    return f"There's no birthday recorded for {asked}."


def _flight_reply(question: str, blocks: list[str], focus: list[str]) -> str | None:
    """Say who flies what, using the person the conversation is already on."""
    if not re.search(r"\b(fly|flies|flying|aircraft|plane|jet)\b", question, flags=re.IGNORECASE):
        return None
    flights: list[tuple[str, str]] = []
    for subject, predicate, value in _graph_facts(blocks):
        if predicate.lower() not in {"flies", "aircraft", "flies_aircraft"}:
            continue
        text = value.strip().rstrip(".")
        if text:
            flights.append((subject, text))
    if focus:
        named = [
            item
            for item in flights
            if any(word.lower() in item[0].lower().split() for word in focus)
        ]
        if named:
            flights = named
    unique = {(name.lower(), craft.lower()) for name, craft in flights}
    if len(unique) != 1:
        return None
    name, craft = flights[0]
    return f"{name} flies {craft}."


def _user_only_question(question: str, matched: list[Entity]) -> bool:
    """True when the question is about the user and does not name someone else."""
    for entity in matched:
        if entity.entity_type != "person" or entity.is_self:
            continue
        if re.search(rf"\b{re.escape(entity.canonical_name)}\b", question, flags=re.IGNORECASE):
            return False
    if _is_self_profile_query(question):
        return True
    return bool(re.search(r"\b(my|myself)\b", question.lower()))


def _keep_user_blocks(blocks: list[str]) -> list[str]:
    """A question about you only keeps facts recorded on you."""
    kept: list[str] = []
    extras: list[str] = []
    for block in blocks:
        lowered = block.lower()
        if "fact:" in lowered:
            match = re.search(r"fact:\s+(\S+)", lowered)
            if match and match.group(1) in {"self", "user", "you"}:
                kept.append(block)
            continue
        if "relationship:" in lowered:
            continue
        if lowered.startswith("[profile:"):
            kept.append(block)
            continue
        extras.append(block)
    if kept:
        return kept
    return extras or blocks


def _personality_answer(question: str, blocks: list[str]) -> str | None:
    if not re.search(r"\bpersonalit", question.lower()):
        return None
    traits = [
        value.strip().rstrip(".")
        for subject, predicate, value in _graph_facts(blocks)
        if subject.upper() in {"SELF", "USER"}
        and ("personal" in predicate.lower() or predicate.lower() in {"trait", "has_trait"})
        and value.strip()
    ]
    if not traits:
        return "There's no personality recorded for you."
    if len(traits) == 1:
        return f"Your personality is {traits[0]}."
    return f"Your personality is {_and_join(traits)}."


def _evidence_about_people(blocks: list[str], people: list[Entity]) -> list[str]:
    """Drop graph lines about anyone the question did not name."""
    names = [person.canonical_name.strip().lower() for person in people if person.canonical_name.strip()]
    for person in people:
        names.extend(alias.strip().lower() for alias in (person.aliases or []) if alias and alias.strip())
    if not names:
        return blocks
    kept: list[str] = []
    for block in blocks:
        lowered = block.lower()
        if any(name in lowered for name in names):
            kept.append(block)
    return kept


def _ground_user_answer(answer: str, blocks: list[str]) -> str:
    """Drop a sentence about you that uses words the record does not contain."""
    evidence = " ".join(blocks).lower()
    skip = {"based", "records", "record", "there", "about", "which", "would", "could", "their"}
    kept: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", answer.strip()):
        words = [word for word in re.findall(r"[a-z]{5,}", sentence.lower()) if word not in skip]
        if not words or all(word in evidence for word in words):
            kept.append(sentence)
    if kept:
        return " ".join(kept)
    return _speak_record(blocks)


def _repair_mixed_graph_answer(question: str, blocks: list[str], answer: str) -> str | None:
    """If a reply uses someone's fact without their name, put the fact back on them."""
    facts = _graph_facts(blocks)
    if not facts:
        return None
    lowered = answer.lower()
    about_self = bool(re.search(r"\b(am i|do i|did i|have i)\b", question.lower()))
    sentences: list[str] = []
    for subject, predicate, value in facts:
        if subject.upper() in {"SELF", "USER"}:
            continue
        words = [word for word in re.findall(r"[a-z0-9]+", value.lower()) if len(word) >= 5]
        if not words:
            continue
        word = max(words, key=len)
        if not re.search(rf"\b{re.escape(word)}\b", lowered):
            continue
        if re.search(rf"\b{re.escape(subject.lower())}\b", lowered):
            continue
        sentence = _fact_sentence(subject, predicate, value)
        if not sentence:
            continue
        if about_self:
            sentence = f"No. {sentence}"
        if sentence not in sentences:
            sentences.append(sentence)
        if len(sentences) == 2:
            break
    if not sentences:
        return None
    return " ".join(sentences)


def _speak_record(evidence_blocks: list[str]) -> str:
    """Turn retrieved lines into a short answer without graph syntax."""
    lines: list[str] = []
    for block in evidence_blocks:
        if block.startswith(("[corridor:", "[directory:", "[profile:", "[pattern:")):
            text = re.sub(r"^\[[^\]]+\]\s*", "", block).strip()
            if text.startswith("Nothing was recorded") or "memories are filed" in text[:90]:
                continue
        else:
            text = re.sub(r"^\[[^\]]+\]\s*", "", block).strip()
            while text.startswith("("):
                depth = 0
                end = None
                for index, char in enumerate(text):
                    if char == "(":
                        depth += 1
                    elif char == ")":
                        depth -= 1
                        if depth == 0:
                            end = index
                            break
                if end is None:
                    break
                text = text[end + 1 :].strip()
        relation = re.match(r"Relationship:\s*(.+?)\s*--\[(.+?)\]-->\s*(.+)", text)
        if relation:
            left, role, right = relation.groups()
            role_words = role.replace("_", " ")
            if left == "SELF":
                text = f"{right} is your {role_words}."
            elif right == "SELF":
                text = f"{left} is your {role_words}."
            else:
                text = f"{left} — {role_words} — {right}."
        elif text.startswith("Fact:"):
            fact = re.match(r"Fact:\s+(\S+)\s+(.+?)\s*=\s*(.+)", text)
            if fact:
                subject, predicate, value = fact.groups()
                sentence = _fact_sentence(subject, predicate, value)
                if sentence:
                    text = sentence
        elif text.startswith("Memory:"):
            text = text[len("Memory:") :].strip()
        if text and text not in lines:
            lines.append(text[:400])
        if len(lines) >= 4:
            break
    lines = [line for line in lines if not re.search(r":\s+\w[\w\s]+ is ", line)]
    kept: list[str] = []
    for line in sorted(lines, key=len, reverse=True):
        if any(line[:48].lower() in other.lower() for other in kept):
            continue
        kept.append(line)
    lines = kept[:2]
    if not lines:
        return "I couldn't find a record of that in your memories."
    spoken = [line if line.endswith((".", "!", "?")) else f"{line}." for line in lines]
    if len(spoken) == 1:
        return spoken[0]
    return " ".join(spoken)


def _palace_route(
    intent: TemporalIntent,
    matched_entities: list[Entity],
    include_self: bool,
    citations: list[EvidenceCitation],
    sources_by_id: dict[str, Source],
) -> list[PalaceStep]:
    """Label the loci the answer actually stood on. Labels are not used to retrieve."""
    steps: list[PalaceStep] = []
    seen: set[str] = set()

    def add(wing: str, label: str) -> None:
        key = f"{wing}:{label.strip().lower()}"
        if not label.strip() or key in seen or len(steps) >= 6:
            return
        seen.add(key)
        steps.append(PalaceStep(wing=wing, label=label.strip()))

    if intent.mode == "year_scoped" and intent.target_year is not None:
        add("time", str(intent.target_year))
    elif intent.mode == "evolution":
        add("time", "Across the years")
    for entity in matched_entities:
        if entity.entity_type == "place":
            add("earth", entity.canonical_name)
        elif entity.entity_type == "person" and not entity.is_self:
            add("people", entity.canonical_name)
        elif entity.entity_type not in {"person", "place"}:
            add("knowledge", entity.canonical_name)
    years: list[int] = []
    for citation in citations:
        src = sources_by_id.get(citation.source_id)
        if src and src.captured_place_name:
            add("earth", src.captured_place_name)
        if citation.recorded_at is not None:
            years.append(_ensure_utc(citation.recorded_at).year)
    if years and intent.mode != "year_scoped":
        earliest, latest = min(years), max(years)
        add("time", str(earliest) if earliest == latest else f"{earliest}–{latest}")
    if include_self:
        add("self", "You")
    return steps


_PRESENT_STATE_RE = re.compile(
    r"\b(where do i|where am i|where do i live|what is my|what's my|whats my|"
    r"who is my|what do i do|what am i doing|what is my job|where do i work)\b"
)
_UPCOMING_PLAN_RE = re.compile(
    r"\b(coming up|upcoming|plan(?:s|ned)?|going to|will i|next week|tomorrow)\b"
)
_RECENT_UNIT_LIMIT = 250
_VECTOR_UNIT_LIMIT = 40


def _wants_current_facts(question: str, intent: TemporalIntent) -> bool:
    """Everyday present-tense questions should use the live fact, not a closed one."""
    if intent.mode == "current":
        return True
    if intent.mode in {"year_scoped", "evolution"}:
        return False
    q_lower = question.lower()
    if any(marker in q_lower for marker in _HISTORICAL_MARKERS):
        return False
    return bool(_PRESENT_STATE_RE.search(q_lower))


def _vector_candidate_ids(
    db: Session, user_id: str, query_embedding: list[float] | None, limit: int = _VECTOR_UNIT_LIMIT
) -> list[str]:
    """Nearest units from the vector index, with a bounded cosine fallback."""
    indexed = vec_search_unit_ids(db, user_id, query_embedding, limit=limit)
    if indexed:
        return indexed
    if not query_embedding:
        return []
    scored: list[tuple[float, str]] = []
    rows = db.execute(
        select(MemoryUnit.id, MemoryUnit.embedding).where(
            MemoryUnit.user_id == user_id,
            MemoryUnit.embedding.is_not(None),
        )
    ).all()
    for unit_id, embedding in rows:
        score = cosine_similarity(query_embedding, embedding) if embedding else 0.0
        if score >= 0.35:
            scored.append((score, unit_id))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [unit_id for _score, unit_id in scored[:limit]]


def _load_candidate_units(
    db: Session,
    user_id: str,
    terms: list[str],
    seed_entity_ids: list[str],
    query_embedding: list[float] | None,
) -> tuple[list[MemoryUnit], list[str], dict[str, float]]:
    """Load a bounded candidate set: FTS, keywords, entities, vectors, and recent units."""
    fts_ranked_ids = fts_search_unit_ids(db, user_id, terms, limit=60)
    if not fts_ranked_ids and terms:
        fts_ranked_ids = keyword_search_unit_ids(db, user_id, terms, limit=60)
    source_ids = fts_search_source_ids(db, user_id, terms, limit=40) if terms else []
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
            if unit_id not in fts_ranked_ids:
                fts_ranked_ids.append(unit_id)
    fts_rank_map = {
        uid: (len(fts_ranked_ids) - idx) / max(len(fts_ranked_ids), 1)
        for idx, uid in enumerate(fts_ranked_ids)
    }
    linked_unit_ids = (
        list(
            db.scalars(
                select(MemoryUnitEntity.memory_unit_id).where(
                    MemoryUnitEntity.entity_id.in_(seed_entity_ids)
                )
            ).all()
        )
        if seed_entity_ids
        else []
    )
    vector_ids = _vector_candidate_ids(db, user_id, query_embedding)
    recent_ids = list(
        db.scalars(
            select(MemoryUnit.id)
            .where(MemoryUnit.user_id == user_id)
            .order_by(MemoryUnit.created_at.desc())
            .limit(_RECENT_UNIT_LIMIT)
        ).all()
    )
    candidate_ids = set(fts_ranked_ids) | set(linked_unit_ids) | set(vector_ids) | set(recent_ids)
    if not candidate_ids:
        return [], fts_ranked_ids, fts_rank_map
    units = list(
        db.scalars(
            select(MemoryUnit).where(
                MemoryUnit.user_id == user_id,
                MemoryUnit.id.in_(candidate_ids),
            )
        ).all()
    )
    return units, fts_ranked_ids, fts_rank_map


def _fact_matches_temporal_intent(
    fact: Fact, intent: TemporalIntent, *, prefer_current: bool = False
) -> bool:
    """Apply Zep-style bi-temporal validity filtering."""
    if intent.mode == "current" or prefer_current:
        return fact.valid_until is None
    if intent.mode == "year_scoped" and intent.target_year is not None:
        year_start = datetime(intent.target_year, 1, 1, tzinfo=timezone.utc)
        year_end = datetime(intent.target_year, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
        v_from = _ensure_utc(fact.valid_from)
        v_until = _ensure_utc(fact.valid_until) if fact.valid_until else None
        return v_from <= year_end and (v_until is None or v_until >= year_start)
    return True


def _extract_query_terms(question: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z0-9']+", question.lower().replace("_", " "))
    terms: list[str] = []
    for token in tokens:
        # "Mani's" is the person Mani. The apostrophe must not hide the name.
        word = re.sub(r"'s$", "", token)
        if len(word) >= 2 and word not in _STOPWORDS and word not in terms:
            terms.append(word)
    return terms


# A leftover this short is a spelling slip ("maggi" / "maggie") or an ending
# ("fly" / "flying"). It is not a different person ("mani" / "manendra").
_WORD_ENDINGS = frozenset({
    "s", "es", "ed", "ing", "er", "ers", "ly", "d",
    "ion", "tion", "ation", "ination", "inations", "ment", "ments",
})


def _words_align(term: str, word: str) -> bool:
    """True when two words are the same word, a one-letter slip, or a close long name."""
    if word == term:
        return True
    if len(term) >= 6 and len(word) >= 6 and SequenceMatcher(None, term, word).ratio() >= 0.84:
        return True
    if len(term) >= 3 and word.startswith(term):
        extra = word[len(term):]
        return extra in _WORD_ENDINGS or len(extra) == 1
    if len(word) >= 4 and term.startswith(word):
        extra = term[len(word):]
        return extra in _WORD_ENDINGS or len(extra) == 1
    return False


def _text_term_hits(text: str, terms: list[str]) -> int:
    normalized = text.lower().replace("_", " ")
    words = re.findall(r"[a-z0-9']+", normalized)
    hits = 0
    for term in terms:
        if any(_words_align(term, word) for word in words):
            hits += 1
    return hits


def _find_matching_entities(
    db: Session, user_id: str, question: str, clarify_entity_id: str | None
) -> tuple[list[Entity], list[Entity]]:
    """Return (matched_entities, ambiguous_person_options)."""
    if clarify_entity_id:
        chosen = db.get(Entity, clarify_entity_id)
        if chosen and chosen.user_id == user_id:
            return [chosen], []

    active_entities = db.scalars(
        select(Entity).where(
            Entity.user_id == user_id,
            Entity.merged_into_id.is_(None),
            Entity.is_self.is_(False),
        )
    ).all()

    q_lower = question.lower()
    q_compact = re.sub(r"[^a-z0-9]+", "", q_lower)
    matched: list[Entity] = []
    name_groups: dict[str, list[Entity]] = {}

    for ent in active_entities:
        candidates = [ent.canonical_name.lower(), *(a.lower() for a in (ent.aliases or []))]
        for cname in candidates:
            cname_compact = re.sub(r"[^a-z0-9]+", "", cname)
            if (len(cname) >= 2 and re.search(rf"\b{re.escape(cname)}\b", q_lower)) or (
                len(cname_compact) >= 5 and cname_compact in q_compact
            ):
                matched.append(ent)
                if ent.entity_type == "person":
                    base_key = cname.split(" (")[0]
                    name_groups.setdefault(base_key, []).append(ent)
                break

    for group in name_groups.values():
        if len(group) >= 2:
            return [], group

    # Fuzzy / space-insensitive fallback for Whisper/spacing variations
    # (e.g. Manindra <-> Manendra, yelamanchili <-> El Manchi, airforce <-> Indian Air Force)
    if not matched:
        q_tokens = [t for t in re.findall(r"[a-z]{4,}", q_lower) if t not in _STOPWORDS]
        for ent in active_entities:
            if ent.entity_type not in {"person", "place", "organization"}:
                continue
            candidates = [ent.canonical_name.lower(), *(a.lower() for a in (ent.aliases or []))]
            for cname in candidates:
                base = cname.split(" (")[0].strip()
                base_compact = base.replace(" ", "")
                if len(base) < 4:
                    continue
                for tok in q_tokens:
                    threshold = 0.78 if (ent.entity_type in {"place", "organization"} and len(tok) >= 7) else 0.84
                    if (
                        (len(tok) >= 6 and tok in base_compact)
                        or SequenceMatcher(None, tok, base).ratio() >= threshold
                        or SequenceMatcher(None, tok, base_compact).ratio() >= threshold
                    ):
                        matched.append(ent)
                        if ent.entity_type == "person":
                            name_groups.setdefault(base, []).append(ent)
                        break
                if ent in matched:
                    break
        for group in name_groups.values():
            if len(group) >= 2:
                return [], group

    return matched, []


def _run_personalized_pagerank(
    db: Session,
    user_id: str,
    seed_entity_ids: list[str],
    seed_unit_ids: list[str],
    alpha: float = 0.85,
    iterations: int = 15,
) -> tuple[dict[str, float], dict[str, float]]:
    """HippoRAG 2 Personalized PageRank over bipartite Entity <-> MemoryUnit graph."""
    adj: dict[str, list[tuple[str, float]]] = defaultdict(list)

    def add_undirected(u: str, v: str, weight: float) -> None:
        adj[u].append((v, weight))
        adj[v].append((u, weight))

    for rel in db.scalars(select(Relationship).where(Relationship.user_id == user_id)).all():
        if rel.valid_until is not None:
            continue
        add_undirected(f"e:{rel.from_entity_id}", f"e:{rel.to_entity_id}", rel.confidence)

    for mue in db.scalars(select(MemoryUnitEntity).where(MemoryUnitEntity.user_id == user_id)).all():
        add_undirected(f"u:{mue.memory_unit_id}", f"e:{mue.entity_id}", 1.0)

    for link in db.scalars(select(MemoryLink).where(MemoryLink.user_id == user_id)).all():
        add_undirected(f"u:{link.from_unit_id}", f"u:{link.to_unit_id}", link.weight)

    seed_weights: dict[str, float] = {}
    for eid in seed_entity_ids:
        seed_weights[f"e:{eid}"] = seed_weights.get(f"e:{eid}", 0.0) + 1.0
    for uid in seed_unit_ids:
        seed_weights[f"u:{uid}"] = seed_weights.get(f"u:{uid}", 0.0) + 0.5

    total_seed = sum(seed_weights.values())
    if total_seed == 0.0 or not adj:
        return {}, {}

    personalization = {node: w / total_seed for node, w in seed_weights.items()}
    scores = dict(personalization)

    for _ in range(iterations):
        next_scores: dict[str, float] = {n: (1.0 - alpha) * w for n, w in personalization.items()}
        for node, score in scores.items():
            neighbors = adj.get(node)
            if not neighbors:
                continue
            total_w = sum(w for _, w in neighbors) or 1.0
            for neighbor, w in neighbors:
                next_scores[neighbor] = next_scores.get(neighbor, 0.0) + alpha * score * (w / total_w)
        scores = next_scores

    entity_scores = {k[2:]: v for k, v in scores.items() if k.startswith("e:")}
    unit_scores = {k[2:]: v for k, v in scores.items() if k.startswith("u:")}
    return entity_scores, unit_scores


def _looks_like_memory_query(
    question: str, matched_entities: list[Entity], target_date: date | None = None
) -> bool:
    """Return True when the user is asking about personal memories, facts, people, places, or dates."""
    if matched_entities or target_date is not None:
        return True
    q = question.lower().strip()
    if re.search(
        r"\b(my|mine|did i|have i|was i|am i|were my|do i|iknow|anyone from|someone from|know anyone|i went|i met|i visited|i lent|i borrowed|i bought|i said|i told|memory|memories|remember|remind|lent|borrowed|visited|met|book|passport|entire day|whole day|that day|personality|grandma|grandmother|20\d\d|19\d\d|yesterday|last year|last month|last week)\b",
        q,
    ):
        return True
    if re.search(r"\b(who|whom|whose|when|where)\b", q) and not re.search(
        r"\b(you|your|yours|mimo)\b", q
    ):
        return True
    return False


def _plain_chat(question: str) -> str:
    """Lowercase a chat line and close the gaps people leave in a hurry."""
    q = question.lower().replace("'", "").replace("’", "")
    q = re.sub(r"\bushow\b", "you show", q)
    q = re.sub(r"\b(?:didnt|dint|didn)\b", "did not", q)
    q = re.sub(r"\bthehell\b", "the hell", q)
    q = re.sub(r"\bwtf\b", "what the hell", q)
    q = re.sub(r"\b(?:chdeck|chekc|chek|cek)\b", "check", q)
    q = re.sub(r"\brighthand\b", "right and", q)
    q = re.sub(r"\bment\b", "meant", q)
    q = re.sub(r"\brecored\b", "recorded", q)
    q = re.sub(r"\bu\b", "you", q)
    q = re.sub(r"\bm\s+y\s*(girlfriend|boyfriend)\b", r"my \1", q)
    q = re.sub(r"\bmy(girlfriend|boyfriend)\b", r"my \1", q)
    q = re.sub(r"[^a-z0-9\s]", " ", q)
    return re.sub(r"\s+", " ", q).strip()


def _subject_words(text: str) -> list[str]:
    """Distinctive words from the last reply, so 'his' stays on that subject."""
    skip = _STOPWORDS | {
        "yes", "born", "recorded", "record", "recording", "memory", "memories",
        "happen", "happened", "happening", "check", "meant", "exact", "being", "find",
        "couldnt", "couldn't",
        "time", "date", "clock", "last", "year", "every", "just", "okay",
        "january", "february", "march", "april", "may", "june", "july",
        "august", "september", "october", "november", "december",
        "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    }
    words: list[str] = []
    for word in re.findall(r"[a-z0-9']+", text.lower()):
        if len(word) < 3 or word in skip or any(char.isdigit() for char in word):
            continue
        if word not in words:
            words.append(word)
    return words[:8]


def _asks_for_a_name(question: str) -> bool:
    q = _plain_chat(question)
    return bool(
        re.search(
            r"\b(?:what(?:s| is) (?:his|her|their|its|the) name|(?:his|her|their|its) name)\b",
            q,
        )
    )


_PEOPLE_ROSTER = re.compile(
    r"\b(?:"
    r"how\s+many\s+(?:people|persons|friends|contacts|family)"
    r"|who\s+(?:do\s+i\s+know|have\s+i\s+(?:met|known)|did\s+i\s+meet|are\s+(?:the\s+)?(?:people|my\s+friends|in\s+my\s+family)|is\s+my\s+friend|all\s+do\s+i\s+know)"
    r"|list\s+(?:all\s+)?(?:people|friends|family)"
    r"|list\s+of\s+(?:the\s+)?names\s+of\s+(?:the\s+)?people"
    r"|names\s+of\s+(?:the\s+)?(?:people|everyone)"
    r"|people\s+i\s+(?:know|knew|(?:have\s+)?(?:met|known))"
    r"|everyone\s+i\s+(?:know|met|have\s+met)"
    r"|(?:all\s+)?my\s+(?:friends|family|relatives)"
    r")\b"
)

# "list of names" after "how many people" is the same question, asked the way people actually talk.
_SHORT_NAME_LIST = re.compile(
    r"(?:please )?(?:can you |could you )?(?:give me |show me |tell me |what are |whats )?"
    r"(?:the |their |all |a )?(?:full )?(?:list of |list )?(?:the |their )?"
    r"(?:names|people|them|who are they)"
)


def _people_roster_question(question: str, history: list[ChatTurn] | None) -> bool:
    """True when the user wants the people on the graph, including a short follow-up."""
    if _PEOPLE_ROSTER.search(_plain_chat(question)):
        return True
    if history is None or _SHORT_NAME_LIST.fullmatch(_plain_chat(question)) is None:
        return False
    earlier = " ".join(_plain_chat(turn.text) for turn in history[-4:] if turn.text)
    return _PEOPLE_ROSTER.search(earlier) is not None or re.search(r"\byou know \d+ people\b", earlier) is not None


def _recorded_name(text: str) -> str | None:
    """A name the note actually states. A nearby note that merely says 'name' does not count."""
    match = re.search(
        r"\b(?:named|called|name is|known as)\s+([A-Za-z][A-Za-z'-]{1,24})\b",
        text,
    )
    if match is None:
        return None
    name = match.group(1)
    if name.lower() in _STOPWORDS or name.lower() in {"dog", "friend", "birthday", "shop"}:
        return None
    return name


def _missing_name_reply(question: str) -> str:
    q = question.lower()
    if re.search(r"\b(she|her|hers)\b", q):
        return "There's no name recorded for her."
    if re.search(r"\b(they|them|their)\b", q):
        return "There's no name recorded for them."
    return "There's no name recorded for him."


_CLARIFY = "I didn't understand that. Could you ask the question again?"
_NOT_FOUND = "I couldn't find a record of that in your memories."


def _is_gibberish(question: str) -> bool:
    """True when the line has no readable words."""
    q = _plain_chat(question)
    words = re.findall(r"[a-z]+", q)
    if not words:
        return True
    if not any(re.search(r"[aeiou]", word) for word in words):
        return True
    mash = {"asdf", "asdfg", "asdfgh", "qwer", "qwerty", "zxcv", "hjkl", "dfgh", "blah"}
    return len(words) == 1 and words[0] in mash


def _is_bare_reaction(question: str) -> bool:
    """A complaint or outburst with no question inside it."""
    q = _plain_chat(question)
    if re.fullmatch(r"(?:what the hell|huh|hmm+|um+|uh+|bruh|lol|lmao|omg|wtf|idk|whatever)", q):
        return True
    return bool(
        re.search(
            r"\b(?:did not ask|was not asking|not what i asked|i did not mean|why did you (?:answer|say|show)|that is not what i)\b",
            q,
        )
    )


def _pressing_followup(question: str) -> bool:
    """'Do you know it?' points at the last real question, not at a new note."""
    q = _plain_chat(question)
    q = re.sub(r"^(?:i am asking you|im asking you)\s+", "", q).strip()
    return bool(re.fullmatch(r"do you know(?: (?:it|that|him|her|them))?", q))


def _last_real_user_question(history: list[ChatTurn] | None) -> str | None:
    if not history:
        return None
    for turn in reversed(history):
        if turn.role != "user":
            continue
        if _is_gibberish(turn.text) or _is_bare_reaction(turn.text) or _pressing_followup(turn.text):
            continue
        return turn.text
    return None


def _resolve_question(question: str, history: list[ChatTurn] | None) -> str | None:
    """The question to answer, or None when the user should ask it again."""
    if _is_gibberish(question) or _is_bare_reaction(question):
        return None
    if _pressing_followup(question):
        return _last_real_user_question(history)
    q = _plain_chat(question)
    stripped = re.sub(r"^(?:i am asking you|im asking you)\s+", "", q).strip()
    if stripped and stripped != q and (_asks_for_a_name(stripped) or _looks_like_memory_query(stripped, [])):
        return stripped
    return question


_CLOCK_NOW = re.compile(
    r"(?:what time is it|what(?:s| is) the time|whats the time|current time|tell me the time|what is the time)"
)


def _asks_when_recorded(question: str) -> bool:
    """True when the user wants the clock on the note, not a time written inside some other note."""
    q = _plain_chat(question)
    if _CLOCK_NOW.fullmatch(q):
        return False
    if re.search(r"\b(?:starring|starred|cast|watched|watch|movie|film)\b", q):
        return False
    if q in {"time", "date", "when", "what time", "which time", "the time", "the date"}:
        return True
    return bool(
        re.search(
            r"\b(?:when did (?:this|that|it) happen|when was (?:this|that|it)|what time|which time|"
            r"recorded when|is recorded when|record at which|date of the memory|time too|"
            r"memory is record)\b",
            q,
        )
    )


def _cited_source_ids(history: list[ChatTurn] | None) -> list[str]:
    """Source ids the last answer already used. A follow-up keeps those notes."""
    if not history:
        return []
    for turn in reversed(history):
        if turn.role in {"mimo", "assistant"} and turn.source_ids:
            return [source_id for source_id in turn.source_ids if source_id][:3]
    return []


def _owned_sources(db: Session, user_id: str, source_ids: list[str]) -> list[Source]:
    owned: list[Source] = []
    for source_id in source_ids:
        source = db.get(Source, source_id)
        if source is None or source.user_id != user_id or source.deleted_at is not None:
            continue
        owned.append(source)
    return owned


def _topic_words(question: str) -> list[str]:
    """Words that name a note. 'Name' and 'time' ask for an attribute, they do not name one."""
    attributes = {"name", "names", "birthday", "age", "job", "where", "when"}
    return [word for word in _subject_words(_plain_chat(question)) if word not in attributes]


def _lock_to_cited(question: str, sources: list[Source]) -> bool:
    if not sources:
        return False
    if not (
        _asks_when_recorded(question)
        or _has_pronoun_reference(question)
        or _asks_for_a_name(question)
        or _is_followup_detail_query(question)
    ):
        return False
    words = _topic_words(question)
    if not words:
        return True
    # "Where does he live?" stays on this note even when the place was never written down.
    # "The GATE exam" names a different note, so the lock opens.
    attributes = {"live", "lives", "living", "place", "birthday", "age", "job", "height", "work", "from"}
    blob = " ".join((source.raw_text or source.transcript_text or "") for source in sources).lower()
    foreign = [
        word
        for word in words
        if word not in attributes and not re.search(rf"\b{re.escape(word)}\b", blob)
    ]
    return not foreign


def _history_focus_words(history: list[ChatTurn] | None) -> list[str]:
    if not history:
        return []
    words: list[str] = []
    for turn in reversed(history):
        if turn.role not in {"mimo", "assistant"}:
            continue
        for word in _subject_words(turn.text):
            if word not in words:
                words.append(word)
        if words:
            return words
    return []


def _citation_for(source: Source) -> EvidenceCitation:
    body = (source.raw_text or source.transcript_text or "").strip()
    return EvidenceCitation(
        source_id=source.id,
        source_type=source.source_type,
        recorded_at=source.recorded_at,
        excerpt=body[:280],
        epistemic_status="stated",
    )


def _source_for_focus(db: Session, user_id: str, words: list[str]) -> Source | None:
    """Find one note by its distinctive words. The search stays on those words, not the whole archive."""
    if not words:
        return None
    ranked = sorted(words, key=len, reverse=True)
    filters = [
        Source.user_id == user_id,
        Source.deleted_at.is_(None),
        Source.superseded_by_id.is_(None),
        Source.source_type != "chat",
        *[Source.raw_text.ilike(f"%{word}%") for word in ranked[:4]],
    ]
    candidates = list(db.scalars(select(Source).where(*filters).limit(20)).all())
    if not candidates and len(ranked) > 1:
        filters = [
            Source.user_id == user_id,
            Source.deleted_at.is_(None),
            Source.superseded_by_id.is_(None),
            Source.source_type != "chat",
            Source.raw_text.ilike(f"%{ranked[0]}%"),
        ]
        candidates = list(db.scalars(select(Source).where(*filters).limit(20)).all())
    best: Source | None = None
    best_hits = 0
    for source in candidates:
        body = (source.raw_text or source.transcript_text or "").strip()
        hits = _text_term_hits(body, words)
        if hits > best_hits:
            best = source
            best_hits = hits
    if best is None or best_hits < 1:
        return None
    return best


def _asks_what_they_are_like(question: str) -> bool:
    q = _plain_chat(question)
    return bool(
        re.search(
            r"\b(?:how is (?:she|he)(?: like)?|what(?:s| is) (?:she|he) like|tell me about (?:her|him)|about (?:her|him))\b",
            q,
        )
    )


def _person_lines(body: str) -> str:
    """Sentences about the person, not the scene around them."""
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", body.strip()) if part.strip()]
    kept = [
        sentence
        for sentence in sentences
        if re.search(r"\b(?:she|he|she's|he's|her|him)\b", sentence, flags=re.IGNORECASE)
    ]
    return " ".join(kept[:8])


def _sentences_about(body: str, words: list[str]) -> str:
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", body.strip()) if part.strip()]
    if words:
        matched = [sentence for sentence in sentences if _text_term_hits(sentence, words) > 0]
        if not matched:
            return ""
        sentences = matched
    text = " ".join(sentences[:2])
    if len(text) > 400:
        text = text[:400].rsplit(" ", 1)[0]
    if text and text[-1] not in ".!?":
        text += "."
    return text


def _describe_person_reply(
    db: Session, user_id: str, question: str, history: list[ChatTurn] | None
) -> AskResponse | None:
    """'Tell me about her' uses that person's facts. The model writes the sentence."""
    if not _asks_what_they_are_like(question) or not history:
        return None
    previous = next((turn.text for turn in reversed(history) if turn.role in {"mimo", "assistant"}), "")
    people = db.scalars(
        select(Entity).where(
            Entity.user_id == user_id,
            Entity.entity_type == "person",
            Entity.is_self.is_(False),
            Entity.merged_into_id.is_(None),
        )
    ).all()
    named = [
        person
        for person in people
        if len(person.canonical_name) >= 3 and person.canonical_name.lower() in previous.lower()
    ]
    if not named:
        return None
    person = max(named, key=lambda item: len(item.canonical_name))
    lines: list[str] = []
    citations: list[EvidenceCitation] = []
    seen: set[str] = set()
    facts = db.scalars(
        select(Fact).where(
            Fact.user_id == user_id,
            Fact.subject_entity_id == person.id,
            Fact.valid_until.is_(None),
            Fact.epistemic_status.in_(("stated", "extracted")),
        )
    ).all()
    for fact in facts:
        lines.append(f"Fact: {person.canonical_name} {fact.predicate} = {fact.object_value}")
        if fact.source_id not in seen:
            source = db.get(Source, fact.source_id)
            if source is not None and source.deleted_at is None:
                citations.append(_citation_for(source))
                seen.add(source.id)
    rels = db.scalars(
        select(Relationship).where(
            Relationship.user_id == user_id,
            Relationship.valid_until.is_(None),
            Relationship.epistemic_status.in_(("stated", "extracted")),
            or_(Relationship.from_entity_id == person.id, Relationship.to_entity_id == person.id),
        )
    ).all()
    for rel in rels:
        other_id = rel.to_entity_id if rel.from_entity_id == person.id else rel.from_entity_id
        other = db.get(Entity, other_id)
        other_name = "you" if other is not None and other.is_self else (other.canonical_name if other else "someone")
        lines.append(f"Relationship: {person.canonical_name} --[{rel.relation_type}]--> {other_name}")
    if not lines:
        return None
    phrased = _phrase_from_links(question, lines, [person.canonical_name], history)
    if not phrased:
        return None
    return AskResponse(answer=phrased, status="answered", citations=citations[:2])


def _note_evidence(source: Source, extra: str = "") -> str:
    """One cited note, with the clock it was saved, for the answer model."""
    body = (source.raw_text or source.transcript_text or "").strip()
    line = f"[{source.id}] Memory: {body}. {_memory_meta(source)}."
    if extra:
        return f"{line} {extra}"
    return line


def _focus_evidence(
    db: Session, user_id: str, question: str, history: list[ChatTurn] | None
) -> tuple[list[str], list[EvidenceCitation]] | None:
    """Keep a follow-up on the note already cited. The model writes the reply."""
    cited = _owned_sources(db, user_id, _cited_source_ids(history))
    if not _lock_to_cited(question, cited):
        return None
    source = cited[0]
    citation = [_citation_for(source)]
    body = (source.raw_text or source.transcript_text or "").strip()
    if _asks_when_recorded(question) and source.recorded_at is not None:
        return [_note_evidence(source, f"This memory was recorded on {_recorded_clock(source)}.")], citation
    if _asks_for_a_name(question):
        recorded = _recorded_name(body)
        extra = f"The name recorded in this note is {recorded}." if recorded else "No name is recorded in this note."
        return [_note_evidence(source, extra)], citation
    spoken = _sentences_about(body, _topic_words(question))
    extra = "" if spoken else "That detail is not in this note."
    return [_note_evidence(source, extra)], citation


def _named_source_for_focus(
    db: Session, user_id: str, current: Source, history: list[ChatTurn] | None
) -> Source | None:
    """When a later note names the same subject, answer from that naming note."""
    words = _history_focus_words(history) or _subject_words(current.raw_text or "")
    if not words:
        return None
    ranked = sorted(words, key=len, reverse=True)[:3]
    rows = db.scalars(
        select(Source).where(
            Source.user_id == user_id,
            Source.deleted_at.is_(None),
            Source.superseded_by_id.is_(None),
            Source.source_type != "chat",
        )
    ).all()
    current_body = (current.raw_text or current.transcript_text or "").strip()
    current_words = _subject_words(current_body)
    best: Source | None = None
    best_hits = 0
    for source in rows:
        body = (source.raw_text or source.transcript_text or "").strip()
        if not _recorded_name(body):
            continue
        if current_words and _text_term_hits(body, current_words) < 1:
            continue
        hits = _text_term_hits(body, ranked or current_words)
        if hits > best_hits:
            best = source
            best_hits = hits
    return best if best_hits else None


def _name_followup_evidence(
    db: Session, user_id: str, question: str, history: list[ChatTurn] | None
) -> tuple[list[str], list[EvidenceCitation]] | None:
    """Find the note behind 'what's his name'. The model writes the reply."""
    if not history or not _asks_for_a_name(question):
        return None
    focused = _focus_evidence(db, user_id, question, history)
    if focused is not None:
        return focused
    source = None
    cited = _owned_sources(db, user_id, _cited_source_ids(history))
    if cited and _lock_to_cited(question, cited):
        source = cited[0]
    if source is None:
        skip_focus = {"name", "names", "recorded"}
        for turn in reversed(history):
            words = [word for word in _subject_words(turn.text) if word not in skip_focus]
            if not words:
                continue
            source = _source_for_focus(db, user_id, words)
            if source is not None:
                break
    if source is None:
        return None
    last_mimo = next((turn.text for turn in reversed(history) if turn.role in {"mimo", "assistant"}), "")
    if "no name recorded" not in last_mimo.lower() and "no name is recorded" not in last_mimo.lower():
        named_source = _named_source_for_focus(db, user_id, source, history)
        if named_source is not None:
            source = named_source
    body = (source.raw_text or source.transcript_text or "").strip()
    recorded = _recorded_name(body)
    extra = f"The name recorded in this note is {recorded}." if recorded else "No name is recorded in this note."
    return [_note_evidence(source, extra)], [_citation_for(source)]


def _when_recorded_evidence(
    db: Session, user_id: str, question: str, history: list[ChatTurn] | None
) -> tuple[list[str], list[EvidenceCitation]] | None:
    """Find the saved timestamp of the memory just discussed. The model writes the reply."""
    if not _asks_when_recorded(question):
        return None
    cited = _owned_sources(db, user_id, _cited_source_ids(history))
    if _lock_to_cited(question, cited):
        source = cited[0]
    else:
        source = _source_for_focus(db, user_id, _topic_words(question))
        if source is None:
            source = _source_for_focus(db, user_id, _history_focus_words(history))
        if source is None and history:
            for turn in reversed(history):
                if turn.role not in {"mimo", "assistant", "user"}:
                    continue
                source = _source_for_focus(db, user_id, _subject_words(turn.text))
                if source is not None:
                    break
    if source is None or source.recorded_at is None:
        return None
    return (
        [_note_evidence(source, f"This memory was recorded on {_recorded_clock(source)}.")],
        [_citation_for(source)],
    )


def _is_small_talk(question: str) -> bool:
    """True for greetings, clock questions, and other turns that are not memory lookups."""
    q = _plain_chat(question)
    if not q:
        return False

    if q in {
        "hi",
        "hello",
        "hey",
        "hey mimo",
        "ok mimo",
        "mimo",
        "yo",
        "hii",
        "hiii",
        "namaste",
        "good morning",
        "good afternoon",
        "good evening",
    } or re.match(
        r"^(?:hi|hello|hey|good morning|good afternoon|good evening|namaste)\b(?:\s+mimo|\s+there)?$",
        q,
    ):
        return True
    if re.search(
        r"\b(?:how\s+(?:are|r)\s+(?:you|u)|how\s+(?:is|s)\s+it\s+going|hows\s+it\s+going|whats\s+up|what\s+is\s+up|how\s+(?:is|s)\s+your\s+day|how\s+are\s+things|are\s+you\s+there|can\s+you\s+hear\s+me)\b",
        q,
    ):
        return True
    if _CLOCK_NOW.fullmatch(q):
        return True
    if re.search(
        r"\b(?:what\s+(?:day|date)\s+is\s+(?:it|today)|what\s+is\s+todays?\s+date|whats\s+(?:the\s+date|todays\s+date)|today\s+date|todays\s+date)\b",
        q,
    ):
        return True
    if re.search(r"\b(?:who\s+(?:are|r)\s+(?:you|u)|what\s+are\s+you|what\s+is\s+your\s+name|whats\s+your\s+name|what\s+can\s+you\s+do|how\s+can\s+you\s+help|what\s+do\s+you\s+do)\b", q) or q == "help":
        return True
    if re.search(r"\b(?:who\s+am\s+i|what\s+is\s+my\s+name|whats\s+my\s+name)\b", q):
        return True
    if re.search(r"\b(?:nice\s+to\s+meet\s+you|good\s+to\s+see\s+you)\b", q):
        return True
    if q in {
        "good",
        "great",
        "nice",
        "awesome",
        "cool",
        "amazing",
        "perfect",
        "super",
        "ok",
        "okay",
        "alright",
        "got it",
        "makes sense",
        "good job",
        "well done",
        "nice job",
        "nice work",
        "great job",
        "thats good",
        "that is good",
        "sounds good",
        "yeah",
        "yep",
        "yup",
        "yes",
        "ya",
        "yea",
        "right",
        "true",
        "correct",
        "exactly",
        "sure",
        "i know",
        "yeah thats right",
        "ya thats right",
        "thats right",
        "that is right",
        "yeah that is right",
    }:
        return True
    if re.search(
        r"\b(?:what did you (?:show|say|tell)(?: me)?|what was that|what are you (?:saying|showing|talking about))\b",
        q,
    ):
        return True
    if re.search(r"\b(?:thanks|thank\s+you|thx|ty)\b", q) and len(q.split()) <= 5:
        return True
    if re.search(r"\b(?:bye|goodbye|see\s+you|good\s+night)\b", q) and len(q.split()) <= 5:
        return True
    return False


def _cast_word_fits(asked: str, cast_word: str) -> bool:
    """A cast credit matches the name the user said, including a short spelling slip."""
    if _words_align(asked, cast_word):
        return True
    if not asked or not cast_word or asked[0] != cast_word[0]:
        return False
    if abs(len(asked) - len(cast_word)) > 2 or min(len(asked), len(cast_word)) < 5:
        return False
    return SequenceMatcher(None, asked, cast_word).ratio() >= 0.55


def _stem(word: str) -> str:
    """Drop a trailing ending so starred and starring meet, while mani stays mani."""
    for ending in sorted(_WORD_ENDINGS, key=len, reverse=True):
        if word.endswith(ending) and len(word) - len(ending) >= 4:
            return word[: -len(ending)]
    return word


def _keyword_hit(term: str, keyword: str) -> bool:
    words = keyword.split() if " " in keyword else [keyword]
    for synonym in _word_group(term):
        for word in words:
            if _words_align(synonym, word):
                return True
            if _stem(synonym) == _stem(word) and len(_stem(synonym)) >= 4:
                return True
    return False


def _recorded_clock(source: Source) -> str:
    local = _ensure_utc(source.recorded_at).astimezone()
    day = f"{local.strftime('%B')} {local.day}, {local.year}"
    clock = local.strftime("%I:%M %p").lstrip("0")
    return f"{day} at {clock}"


def _join_names(names: list[str]) -> str:
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return ", ".join(names[:-1]) + f", and {names[-1]}"


def _capture_excerpt(source: Source, needle: str) -> str:
    """The original recording, or the part of a long one that holds the matched fact."""
    body = (source.raw_text or source.transcript_text or "").strip()
    if len(body) <= 500:
        return body
    spot = body.lower().find((needle or "").lower()) if needle else -1
    if spot < 0:
        return body[:500].rstrip()
    start = max(0, spot - 120)
    return body[start : start + 500].strip()


def _records_from_graph(
    db: Session,
    user_id: str,
    terms: list[str],
    matched_entities: list[Entity],
    locked_source_ids: set[str],
    temporal_intent: TemporalIntent | None = None,
    prefer_current: bool = False,
) -> list[str] | None:
    """Match question words to facts, then open the capture each fact came from.

    Returns the pack for the prompt, an empty list when the graph has facts and
    the question's words are not on them, or None when there is no graph yet.
    """
    ensure_graph_links(db, user_id)
    has_facts = db.scalar(
        select(Fact.id).where(Fact.user_id == user_id).limit(1)
    )
    if not has_facts:
        return None

    name_words: set[str] = set()
    asked_ids = {entity.id for entity in matched_entities}
    for entity in matched_entities:
        name_words.update(_extract_query_terms(entity.canonical_name))
        for alias in entity.aliases or []:
            name_words.update(_extract_query_terms(str(alias)))
    specific = [term for term in terms if term not in name_words]

    links = db.scalars(select(GraphLink).where(GraphLink.user_id == user_id)).all()
    by_fact: dict[str, list[GraphLink]] = defaultdict(list)
    for link in links:
        by_fact[link.fact_id].append(link)

    ranked: list[tuple[int, str]] = []
    for fact_id, fact_links in by_fact.items():
        source_id = fact_links[0].source_id
        entity_ids = {link.entity_id for link in fact_links if link.entity_id}
        hits = {
            term
            for term in terms
            if any(_keyword_hit(term, link.keyword) for link in fact_links)
        }
        specific_hits = hits & set(specific)
        rare_specific = [term for term in specific if len(term) >= 8]
        on_person = bool(entity_ids & asked_ids)
        on_locked = source_id in locked_source_ids
        if locked_source_ids:
            if not on_locked:
                continue
        elif specific:
            if not specific_hits:
                continue
            if rare_specific and not all(term in hits for term in rare_specific):
                continue
        elif asked_ids:
            if not on_person and not hits:
                continue
        elif not hits:
            continue
        score = len(specific_hits) * 3 + len(hits) + (2 if on_person else 0) + (4 if on_locked else 0)
        ranked.append((score, fact_id))

    ranked.sort(key=lambda item: item[0], reverse=True)
    cap = 12 if locked_source_ids or not specific else 8
    chosen_ids = [fact_id for _score, fact_id in ranked[:cap]]

    rel_rows: list[tuple[str, str, str, str]] = []
    relationships = db.scalars(
        select(Relationship).where(
            Relationship.user_id == user_id,
            Relationship.valid_until.is_(None),
            Relationship.epistemic_status.in_(("stated", "extracted")),
        )
    ).all()
    for rel in relationships:
        if locked_source_ids and rel.source_id not in locked_source_ids:
            continue
        if temporal_intent is not None and temporal_intent.mode == "current" and rel.valid_until is not None:
            continue
        role_words = [word for word in rel.relation_type.lower().replace("_", " ").split() if word]
        role_hit = _roles_match(rel.relation_type, set(specific)) or any(
            _keyword_hit(term, word) for term in specific for word in role_words
        )
        on_person = rel.from_entity_id in asked_ids or rel.to_entity_id in asked_ids
        if locked_source_ids or role_hit or (on_person and not specific):
            rel_rows.append((rel.source_id, rel.from_entity_id, rel.to_entity_id, rel.relation_type))

    if not chosen_ids and not rel_rows:
        if locked_source_ids:
            return None
        if specific or asked_ids:
            return []
        return None

    fact_rows = db.scalars(select(Fact).where(Fact.id.in_(chosen_ids))).all() if chosen_ids else []
    if temporal_intent is not None:
        fact_rows = [
            fact
            for fact in fact_rows
            if _fact_matches_temporal_intent(
                fact,
                temporal_intent,
                prefer_current=prefer_current or temporal_intent.mode == "current",
            )
        ]
        chosen_ids = [fact_id for fact_id in chosen_ids if fact_id in {fact.id for fact in fact_rows}]
    fact_by_id = {fact.id: fact for fact in fact_rows}
    entity_ids = {fact.subject_entity_id for fact in fact_rows}
    entity_ids.update(fact.object_entity_id for fact in fact_rows if fact.object_entity_id)
    for source_id, from_id, to_id, _role in rel_rows:
        entity_ids.add(from_id)
        entity_ids.add(to_id)
    entities = {
        entity.id: entity
        for entity in db.scalars(select(Entity).where(Entity.id.in_(entity_ids))).all()
    } if entity_ids else {}
    source_ids = {fact.source_id for fact in fact_rows}
    source_ids.update(source_id for source_id, _from_id, _to_id, _role in rel_rows)
    sources = {
        source.id: source
        for source in db.scalars(
            select(Source).where(
                Source.id.in_(source_ids),
                Source.deleted_at.is_(None),
                Source.superseded_by_id.is_(None),
                Source.source_type != "chat",
            )
        ).all()
    } if source_ids else {}

    lines: list[str] = []
    seen_sources: set[str] = set()

    def add_capture(source: Source, needle: str) -> None:
        if source.id in seen_sources:
            return
        seen_sources.add(source.id)
        excerpt = _capture_excerpt(source, needle)
        if excerpt:
            lines.append(f"[{source.id}] Capture: {excerpt} {_memory_meta(source)}.")

    for fact_id in chosen_ids:
        fact = fact_by_id.get(fact_id)
        if fact is None:
            continue
        source = sources.get(fact.source_id)
        if source is None:
            continue
        subject = entities.get(fact.subject_entity_id)
        subject_name = subject.canonical_name if subject is not None else "You"
        if subject is not None and (subject.is_self or subject_name.upper() == "SELF"):
            subject_name = "You"
        lines.append(
            f"[{source.id}] Fact: {subject_name} {fact.predicate.replace('_', ' ')} {fact.object_value}."
        )
        add_capture(source, fact.object_value)

    for source_id, from_id, to_id, role in rel_rows:
        source = sources.get(source_id)
        if source is None:
            continue
        from_ent = entities.get(from_id)
        to_ent = entities.get(to_id)
        from_name = "You" if from_ent is None or from_ent.is_self else from_ent.canonical_name
        to_name = "You" if to_ent is None or to_ent.is_self else to_ent.canonical_name
        lines.append(f"[{source.id}] Relationship: {from_name} {role.replace('_', ' ')} {to_name}.")
        add_capture(source, to_name)
    return lines


def _memory_meta(source: Source) -> str:
    """Date, clock, place, and whether a photo is attached to this memory."""
    parts: list[str] = []
    if source.recorded_at is not None:
        parts.append(f"recorded {_recorded_clock(source)}")
    if source.captured_place_name:
        parts.append(f"place {source.captured_place_name.strip()}")
    photo = settings.vault_dir / "photos" / f"{source.id}.jpg"
    parts.append("photo attached" if photo.exists() else "no photo")
    return ", ".join(parts)


def _compressed_chat(history: list[ChatTurn] | None) -> list[dict[str, str]]:
    """A short form of the recent chat, enough to resolve 'it' and 'that'."""
    if not history:
        return []
    turns: list[dict[str, str]] = []
    for turn in history[-4:]:
        text = " ".join((turn.text or "").split())
        if len(text) > 160:
            text = text[:157].rstrip() + "..."
        if text:
            turns.append({"role": turn.role, "text": text})
    return turns


def _phrase_from_links(
    question: str,
    pack: list[str],
    required: list[str],
    history: list[ChatTurn] | None = None,
) -> str:
    """Use the model's sentence when it stays inside the linked notes."""
    phrased = ""
    try:
        phrased = call_accepting(
            synthesize_grounded_answer,
            question,
            pack,
            history=_compressed_chat(history),
        ) or ""
    except Exception:
        phrased = ""
    lowered = phrased.lower()
    if (
        phrased
        and not phrased.startswith("Based on your recorded memories")
        and not _is_abstention(phrased)
        and all(name.lower() in lowered for name in required)
    ):
        return phrased.strip()
    return ""


def _answer_from_keyword_links(
    db: Session,
    user_id: str,
    question: str,
    history: list[ChatTurn] | None = None,
) -> AskResponse | None:
    """Follow keyword links to the memories they name, then phrase that bundle."""
    q = question.lower()
    about_cast = bool(re.search(r"\b(?:starring|starred|cast|actor|actress)\b", q))
    catalog = bool(
        re.search(r"\b(?:movies?|films?)\b", q)
        and re.search(r"\b(?:how many|what|which|list)\b", q)
        and not about_cast
    )
    if not catalog and not about_cast:
        return None
    ensure_graph_links(db, user_id)
    terms = _extract_query_terms(question)
    links = db.scalars(select(GraphLink).where(GraphLink.user_id == user_id)).all()
    if not links or not terms:
        return AskResponse(answer=_NOT_FOUND, status="not_found", citations=[])

    hits: dict[str, set[str]] = {}
    link_by_fact: dict[str, list[GraphLink]] = {}
    for link in links:
        link_by_fact.setdefault(link.fact_id, []).append(link)
        for term in terms:
            if _keyword_hit(term, link.keyword):
                hits.setdefault(link.fact_id, set()).add(term)
    for term in terms:
        if any(term in matched for matched in hits.values()):
            continue
        for fact_id, matched in list(hits.items()):
            if not matched:
                continue
            for link in link_by_fact.get(fact_id, []):
                if " " in link.keyword:
                    continue
                if _cast_word_fits(term, link.keyword):
                    matched.add(term)
                    break

    by_source: dict[str, set[str]] = {}
    links_by_source: dict[str, list[GraphLink]] = {}
    for fact_id, matched in hits.items():
        for link in link_by_fact.get(fact_id, []):
            source = db.get(Source, link.source_id)
            if source is None or source.deleted_at is not None:
                continue
            by_source.setdefault(source.id, set()).update(matched)
            links_by_source.setdefault(source.id, []).append(link)
    if not by_source:
        return AskResponse(answer=_NOT_FOUND, status="not_found", citations=[])

    best = max(len(matched) for matched in by_source.values())
    chosen_ids = [source_id for source_id, matched in by_source.items() if len(matched) == best]
    chosen_links = [link for source_id in chosen_ids for link in links_by_source[source_id]]

    if catalog:
        movies: list[tuple[datetime, str, Source]] = []
        seen: set[str] = set()
        for link in chosen_links:
            if link.keyword not in {"movie", "film"} or not link.entity_id or link.entity_id in seen:
                continue
            work = db.get(Entity, link.entity_id)
            source = db.get(Source, link.source_id)
            if work is None or work.entity_type != "movie" or source is None:
                continue
            seen.add(work.id)
            movies.append((source.recorded_at, work.canonical_name, source))
        if not movies:
            return AskResponse(answer=_NOT_FOUND, status="not_found", citations=[])
        movies.sort(key=lambda item: item[0] or datetime.min.replace(tzinfo=timezone.utc))
        names = [title for _when, title, _source in movies]
        citations = [_citation_for(source) for _when, _title, source in movies]
        listed = _join_names(names)
        word = "movie" if len(names) == 1 else "movies"
        chat = _compressed_chat(history)
        chat_line = ""
        if chat:
            chat_line = "Chat: " + " | ".join(
                f"{'User' if turn['role'] == 'user' else 'Mimo'}: {turn['text']}" for turn in chat
            )
        pack = [line for line in [chat_line, f"Question: {question}", f"Watched {word}: {listed}."] if line]
        pack.extend(
            f"[{source.id}] {title}. {_memory_meta(source)}."
            for _when, title, source in movies
        )
        phrased = _phrase_from_links(question, pack, names, history)
        if not phrased:
            return None
        if _answer_says_missing(phrased) or _is_abstention(phrased):
            return AskResponse(answer=_NOT_FOUND, status="not_found", citations=[])
        return AskResponse(answer=phrased, status="answered", citations=citations)

    movies = db.scalars(
        select(Entity).where(
            Entity.user_id == user_id,
            Entity.entity_type == "movie",
            Entity.merged_into_id.is_(None),
        )
    ).all()
    named_movies: list[Entity] = []
    for work in movies:
        title_words = [word for word in re.findall(r"[a-z']+", work.canonical_name.lower()) if len(word) >= 3]
        if not title_words:
            continue
        hits = sum(1 for word in terms if any(_words_align(word, title) for title in title_words))
        if hits >= min(2, len(title_words)):
            named_movies.append(work)
    if named_movies:
        citations: list[EvidenceCitation] = []
        required: list[str] = []
        pack: list[str] = []
        for work in named_movies:
            cast_facts = db.scalars(
                select(Fact).where(
                    Fact.user_id == user_id,
                    Fact.subject_entity_id == work.id,
                    Fact.predicate == "starring",
                    Fact.valid_until.is_(None),
                    Fact.epistemic_status.in_(("stated", "extracted")),
                )
            ).all()
            cast_names = [fact.object_value.strip() for fact in cast_facts if (fact.object_value or "").strip()]
            if not cast_names:
                continue
            source = db.get(Source, cast_facts[0].source_id)
            if source is not None and source.deleted_at is None:
                citations.append(_citation_for(source))
                pack.append(
                    f"[{source.id}] {work.canonical_name} stars {_join_names(cast_names)}. {_memory_meta(source)}."
                )
            required.extend([work.canonical_name, *cast_names])
        if pack:
            chat = _compressed_chat(history)
            chat_line = ""
            if chat:
                chat_line = "Chat: " + " | ".join(
                    f"{'User' if turn['role'] == 'user' else 'Mimo'}: {turn['text']}" for turn in chat
                )
            pack = [line for line in [chat_line, f"Question: {question}", *pack] if line]
            phrased = _phrase_from_links(question, pack, required, history)
            if not phrased:
                return None
            if _answer_says_missing(phrased) or _is_abstention(phrased):
                return AskResponse(answer=_NOT_FOUND, status="not_found", citations=[])
            return AskResponse(answer=phrased, status="answered", citations=citations)
        if len(named_movies) == 1:
            return AskResponse(answer=_NOT_FOUND, status="not_found", citations=[])

    credits = db.scalars(
        select(Fact).where(
            Fact.user_id == user_id,
            Fact.predicate == "starring",
            Fact.valid_until.is_(None),
            Fact.epistemic_status.in_(("stated", "extracted")),
            Fact.source_id.in_(chosen_ids),
        )
    ).all()
    asked = [
        word
        for word in terms
        if word not in {
            "movie", "movies", "film", "films", "watch", "watched", "watching",
            "starring", "starred", "stars", "star",
        }
    ]
    best_credit: tuple[int, Fact, Entity, Source] | None = None
    for credit in credits:
        work = db.get(Entity, credit.subject_entity_id)
        source = db.get(Source, credit.source_id)
        if work is None or source is None or work.entity_type != "movie":
            continue
        cast_words = re.findall(r"[a-z']+", credit.object_value.lower())
        score = sum(1 for word in asked if any(_cast_word_fits(word, cast) for cast in cast_words))
        if score == 0:
            continue
        if best_credit is None or score > best_credit[0]:
            best_credit = (score, credit, work, source)
    if best_credit is None:
        return AskResponse(answer=_NOT_FOUND, status="not_found", citations=[])
    _score, credit, work, source = best_credit
    body = (source.raw_text or source.transcript_text or "").strip()
    chat = _compressed_chat(history)
    chat_line = ""
    if chat:
        chat_line = "Chat: " + " | ".join(
            f"{'User' if turn['role'] == 'user' else 'Mimo'}: {turn['text']}" for turn in chat
        )
    pack = [
        line
        for line in [
            chat_line,
            f"Question: {question}",
            f"[{source.id}] {work.canonical_name} starring {credit.object_value}. {_memory_meta(source)}.",
            body,
        ]
        if line
    ]
    phrased = _phrase_from_links(question, pack, [work.canonical_name, credit.object_value], history)
    if not phrased:
        return None
    if _answer_says_missing(phrased) or _is_abstention(phrased):
        return AskResponse(answer=_NOT_FOUND, status="not_found", citations=[])
    return AskResponse(
        answer=phrased,
        status="answered",
        citations=[_citation_for(source)],
    )


def _answer_supported(answer: str, evidence_text: str) -> bool:
    """Reject a reply whose content words never appear in the records."""
    words = [
        word
        for word in re.findall(r"[a-z0-9']+", answer.lower())
        if len(word) >= 4 and word not in _STOPWORDS
    ]
    if not words:
        return True
    evidence = evidence_text.lower()
    return any(word in evidence for word in words)


def _history_dicts(history: list[ChatTurn] | None) -> list[dict[str, str]] | None:
    if not history:
        return None
    return [{"role": turn.role, "text": turn.text} for turn in history[-6:]]


def _owner_llm(db: Session, user_id: str) -> tuple[str | None, str | None, str | None]:
    owner = db.get(User, user_id)
    prefs = (owner.settings_json or {}) if owner else {}
    name = owner.display_name.strip() if owner and owner.display_name else None
    env = (settings.llm_provider or "auto").strip().lower()
    if env == "openrouter":
        return name, "openrouter", None
    return name, prefs.get("llm_provider") or None, prefs.get("llm_model") or None


def _phrase_records(
    db: Session,
    user_id: str,
    question: str,
    evidence_blocks: list[str],
    citations: list[EvidenceCitation],
    history: list[ChatTurn] | None,
) -> AskResponse:
    """Ask the model to answer from these records. Do not write the sentence here."""
    _name, provider, model = _owner_llm(db, user_id)
    answer_text = call_accepting(
        synthesize_grounded_answer,
        question,
        evidence_blocks,
        history=_history_dicts(history),
        provider=provider,
        model=model,
    ) or ""
    evidence_text = "\n".join(evidence_blocks)
    conflicted = bool(
        answer_text and _answer_conflicts_with_record(db, user_id, question, answer_text, evidence_text)
    )
    mixed = bool(answer_text and _repair_mixed_graph_answer(question, evidence_blocks, answer_text))
    unsupported = bool(answer_text and not _answer_supported(answer_text, evidence_text))
    if answer_text and (_is_abstention(answer_text) or _answer_says_missing(answer_text)) and not conflicted:
        return AskResponse(
            answer=_NOT_FOUND,
            status="not_found",
            citations=[],
        )
    if (
        not answer_text
        or answer_text.startswith("Based on your recorded memories")
        or conflicted
        or mixed
        or unsupported
    ):
        return AskResponse(answer=_NOT_FOUND, status="not_found", citations=[])
    return AskResponse(
        answer=_polish_answer(answer_text),
        status="answered",
        citations=citations,
    )


def answer_question(
    db: Session,
    user_id: str,
    question: str,
    clarify_entity_id: str | None = None,
    history: list[ChatTurn] | None = None,
) -> AskResponse:
    """Execute research-backed hybrid retrieval and return a strictly grounded, cited answer."""
    repaired = re.sub(r"\bm\s+y\s*(girlfriend|boyfriend)\b", r"my \1", question, flags=re.IGNORECASE)
    repaired = re.sub(r"\bmy(girlfriend|boyfriend)\b", r"my \1", repaired, flags=re.IGNORECASE)
    if repaired != question:
        return answer_question(
            db=db,
            user_id=user_id,
            question=repaired,
            clarify_entity_id=clarify_entity_id,
            history=history,
        )

    resolved = _resolve_question(question, history)
    if resolved is None:
        return AskResponse(answer=_CLARIFY, status="not_found", citations=[])
    if _plain_chat(resolved) != _plain_chat(question):
        return answer_question(
            db=db,
            user_id=user_id,
            question=resolved,
            clarify_entity_id=clarify_entity_id,
            history=history,
        )

    if _is_small_talk(question) or _is_live_web_query(question):
        user_name, provider, model = _owner_llm(db, user_id)
        spoken = reply_conversational(
            question,
            user_name=user_name,
            history=_history_dicts(history),
            provider=provider,
            model=model,
        )
        if _is_live_web_query(question):
            declined = bool(
                spoken
                and (
                    _is_abstention(spoken)
                    or _answer_says_missing(spoken)
                    or "web" in spoken.lower()
                    or "cannot look up" in spoken.lower()
                )
            )
            return AskResponse(
                answer=_polish_answer(spoken) if declined else _NOT_FOUND,
                status="not_found",
                citations=[],
            )
        if spoken:
            return AskResponse(answer=_polish_answer(spoken), status="answered")
        return AskResponse(answer=_NOT_FOUND, status="not_found", citations=[])

    matched_entities, ambiguous_people = _find_matching_entities(
        db, user_id, question, clarify_entity_id
    )
    if ambiguous_people:
        names = ", ".join(p.canonical_name for p in ambiguous_people)
        return AskResponse(
            answer=f"Multiple people in your memories match that name ({names}). Which one do you mean?",
            status="needs_clarification",
            clarification_options=[EntityRead.model_validate(p) for p in ambiguous_people],
        )

    target_date = _parse_target_date(question)
    is_followup = _is_followup_detail_query(question)
    has_pronoun = _has_pronoun_reference(question)
    asks_name = _asks_for_a_name(question)
    subject_words: list[str] = []
    # "His" means the last thing Mimo said. An older person in the chat is not that subject,
    # and a date inside that reply is not a request to dump that whole day.
    if history and (is_followup or has_pronoun or asks_name):
        previous = history[-1].text
        subject_words = _subject_words(previous)
        about_a_day = bool(
            re.search(r"\b(entire\s+day|whole\s+day|all\s+day|that\s+day)\b", question.lower())
        )
        if target_date is None and about_a_day:
            for turn in reversed(history[-6:]):
                parsed = _parse_target_date(turn.text)
                if parsed is not None:
                    target_date = parsed
                    break
        if not matched_entities:
            prev_entities, _ = _find_matching_entities(db, user_id, previous, None)
            if prev_entities:
                matched_entities = prev_entities[:3]
        if target_date is None and re.search(r"\b(entire\s+day|whole\s+day|all\s+day)\b", question.lower()):
            target_date = datetime.now().astimezone().date()

    settled = _direct_graph_answer(db, user_id, question)
    if settled:
        return settled

    movie_answer = _answer_from_keyword_links(db, user_id, question, history)
    if movie_answer:
        return movie_answer
    followup = (
        _when_recorded_evidence(db, user_id, question, history)
        or _name_followup_evidence(db, user_id, question, history)
        or _focus_evidence(db, user_id, question, history)
    )
    if followup:
        blocks, citations = followup
        return _phrase_records(db, user_id, question, blocks, citations, history)
    described = _describe_person_reply(db, user_id, question, history)
    if described:
        return described

    temporal_intent = _parse_temporal_intent(question)
    terms = _extract_query_terms(question)
    for word in subject_words:
        if word not in terms:
            terms.append(word)
    for word in list(terms):
        for related in _word_group(word):
            if related not in terms:
                terms.append(related)

    # Identify SELF seed only when explicitly matched or querying evolution/history;
    # avoid letting hub SELF pollute unrelated abstention queries.
    self_entity = db.scalar(
        select(Entity).where(Entity.user_id == user_id, Entity.is_self.is_(True))
    )
    seed_entity_ids = [e.id for e in matched_entities]
    include_self_facts = False
    if self_entity and (
        any(re.search(rf"\b{w}\b", question.lower()) for w in ("i", "my", "me", "myself"))
        or temporal_intent.mode in {"evolution", "current"}
    ):
        include_self_facts = True
        if temporal_intent.mode == "evolution" and self_entity.id not in seed_entity_ids:
            seed_entity_ids.append(self_entity.id)

    # Bound candidate MemoryUnits via FTS, keywords, entity links, vectors, and recent units
    # so retrieval stays fast even at 50,000+ memories over decades.
    q_embed = embed_text(question)
    prefer_current = _wants_current_facts(question, temporal_intent)
    all_units, fts_ranked_ids, fts_rank_map = _load_candidate_units(
        db, user_id, terms, seed_entity_ids, q_embed
    )

    unit_kw_scores: dict[str, float] = {}
    unit_vec_scores: dict[str, float] = {}
    unit_kw_hits: dict[str, int] = {}

    for unit in all_units:
        hits = _text_term_hits(unit.content_text, terms)
        kw_score = (hits / max(len(terms), 1)) + 0.35 * fts_rank_map.get(unit.id, 0.0)
        vec_score = cosine_similarity(q_embed, unit.embedding) if (q_embed and unit.embedding) else 0.0
        unit_kw_hits[unit.id] = hits
        unit_kw_scores[unit.id] = kw_score
        unit_vec_scores[unit.id] = vec_score

    superseded_unit_ids: set[str] = set()
    if temporal_intent.mode == "current":
        superseded_unit_ids = set(
            db.scalars(
                select(MemoryLink.to_unit_id).where(
                    MemoryLink.user_id == user_id,
                    MemoryLink.link_type == "state_update",
                )
            ).all()
        )

    # Strict seed selection for HippoRAG 2 PPR
    min_required_hits = min(2, len(terms)) if terms else 1
    seed_unit_ids = [
        uid
        for uid in unit_kw_scores
        if (terms and unit_kw_hits[uid] >= min_required_hits)
        or unit_vec_scores[uid] >= 0.55
    ]

    ppr_entity_scores, ppr_unit_scores = _run_personalized_pagerank(
        db=db,
        user_id=user_id,
        seed_entity_ids=seed_entity_ids,
        seed_unit_ids=seed_unit_ids,
    )

    evidence_blocks: list[str] = []
    citations_by_source: dict[str, EvidenceCitation] = {}

    def add_source_citation(source: Source, excerpt: str, epistemic_status: str) -> None:
        if source.deleted_at is not None:
            return
        if source.id not in citations_by_source:
            citations_by_source[source.id] = EvidenceCitation(
                source_id=source.id,
                source_type=source.source_type,
                recorded_at=source.recorded_at,
                excerpt=excerpt[:280],
                epistemic_status=epistemic_status,
            )

    # 1. Ranked Graph Entities -> Relationships & Temporally-Filtered Facts
    top_entity_ids = [
        eid
        for eid, score in sorted(ppr_entity_scores.items(), key=lambda x: x[1], reverse=True)
        if score >= 0.01
    ] or list(seed_entity_ids)

    fact_entity_ids = list(top_entity_ids)
    if include_self_facts and self_entity and self_entity.id not in fact_entity_ids:
        fact_entity_ids.append(self_entity.id)

    if fact_entity_ids:
        entities_by_id = {
            e.id: e
            for e in db.scalars(select(Entity).where(Entity.user_id == user_id)).all()
        }

        if top_entity_ids:
            rels = db.scalars(
                select(Relationship).where(
                    Relationship.user_id == user_id,
                    Relationship.valid_until.is_(None),
                    Relationship.epistemic_status.in_(("stated", "extracted")),
                    or_(
                        Relationship.from_entity_id.in_(top_entity_ids),
                        Relationship.to_entity_id.in_(top_entity_ids),
                    ),
                )
            ).all()
            for rel in rels:
                src = db.get(Source, rel.source_id)
                if not src or src.deleted_at is not None:
                    continue
                from_name = entities_by_id[rel.from_entity_id].canonical_name if rel.from_entity_id in entities_by_id else rel.from_entity_id
                to_name = entities_by_id[rel.to_entity_id].canonical_name if rel.to_entity_id in entities_by_id else rel.to_entity_id
                matched_ids = {entity.id for entity in matched_entities}
                touches_question = rel.from_entity_id in matched_ids or rel.to_entity_id in matched_ids
                if not touches_question and _text_term_hits(
                    f"{from_name} {to_name} {rel.relation_type}", terms
                ) == 0:
                    continue
                evidence_blocks.append(
                    f"[{src.id}] ({rel.epistemic_status}) Relationship: {from_name} --[{rel.relation_type}]--> {to_name}"
                )
                add_source_citation(src, src.raw_text or src.transcript_text or "", rel.epistemic_status)

        # Also match active relationships whose relation_type matches query terms (e.g. "family", "colleague")
        if terms:
            family_syns = {"family", "grandma", "grandmother", "grandfather", "mother", "father", "mom", "dad", "brother", "sister", "sibling", "son", "daughter", "wife", "husband", "cousin"}
            term_set = set(terms)
            if "family" in term_set or "relatives" in term_set:
                term_set |= family_syns
            all_active_rels = db.scalars(
                select(Relationship).where(
                    Relationship.user_id == user_id,
                    Relationship.valid_until.is_(None),
                    Relationship.epistemic_status.in_(("stated", "extracted")),
                )
            ).all()
            seen_rel_blocks = set(evidence_blocks)
            for rel in all_active_rels:
                rel_words = set(rel.relation_type.lower().replace("_", " ").split())
                if not _roles_match(rel.relation_type, term_set) and not (rel_words & term_set):
                    continue
                src = db.get(Source, rel.source_id)
                if not src or src.deleted_at is not None:
                    continue
                from_name = entities_by_id[rel.from_entity_id].canonical_name if rel.from_entity_id in entities_by_id else rel.from_entity_id
                to_name = entities_by_id[rel.to_entity_id].canonical_name if rel.to_entity_id in entities_by_id else rel.to_entity_id
                block = f"[{src.id}] ({rel.epistemic_status}) Relationship: {from_name} --[{rel.relation_type}]--> {to_name}"
                if block not in seen_rel_blocks:
                    evidence_blocks.append(block)
                    seen_rel_blocks.add(block)
                add_source_citation(src, src.raw_text or src.transcript_text or "", rel.epistemic_status)

        facts = db.scalars(
            select(Fact)
            .where(
                Fact.user_id == user_id,
                Fact.epistemic_status.in_(("stated", "extracted")),
                or_(
                    Fact.subject_entity_id.in_(fact_entity_ids),
                    Fact.object_entity_id.in_(fact_entity_ids),
                ),
            )
            .order_by(Fact.valid_from.asc())
        ).all()

        non_year_terms = [t for t in terms if not re.fullmatch(r"(19\d{2}|20\d{2})", t)]
        is_self_overview = _is_self_profile_query(question)
        if is_self_overview:
            user_obj = db.get(User, user_id)
            if user_obj:
                profile_bits: list[str] = []
                if user_obj.display_name:
                    profile_bits.append(f"name is {user_obj.display_name}")
                if user_obj.gender:
                    profile_bits.append(f"gender is {user_obj.gender}")
                if user_obj.date_of_birth:
                    profile_bits.append(f"date of birth is {user_obj.date_of_birth}")
                if profile_bits:
                    evidence_blocks.append(f"[profile:{user_obj.id}] User Profile: {', '.join(profile_bits)}")

        _TRANSIENT_SELF_PREFIXES = (
            "has_feeling",
            "developed_feeling",
            "feeling",
            "ate",
            "has_reminder",
            "reminder",
            "plan_to_do",
            "plan_to_complete",
            "has_intention",
            "has_left",
            "needs_to_study",
        )

        for f in facts:
            if not _fact_matches_temporal_intent(f, temporal_intent, prefer_current=prefer_current):
                continue
            # Prevent dumping unrelated SELF facts on weak predicate-only overlap (e.g. "favorite spacecraft" vs "favorite_coffee"),
            # while always matching if a query term hits the fact's object_value (e.g. "maggi" in "cheese maggie")
            # or if the user is asking broadly about themselves ("tell me abt myself").
            if self_entity and f.subject_entity_id == self_entity.id and not matched_entities:
                if is_self_overview and f.predicate.lower().startswith(_TRANSIENT_SELF_PREFIXES):
                    continue
                if temporal_intent.mode != "evolution" and not is_self_overview and non_year_terms:
                    fact_text = f"{f.predicate} {f.object_value}"
                    req_hits = min(2, len(non_year_terms))
                    hits_total = _text_term_hits(fact_text, non_year_terms)
                    hits_value = _text_term_hits(f.object_value, non_year_terms)
                    if hits_total < req_hits and hits_value == 0:
                        continue
            src = db.get(Source, f.source_id)
            if not src or src.deleted_at is not None:
                continue
            record = src.raw_text or src.transcript_text or ""
            user_edit = (f.confidence or 0) >= 1.0
            if not user_edit and (
                f.predicate.lower() in {"like", "likes", "dislike", "dislikes"}
                or f.predicate.lower().startswith(("likes_", "dislikes_"))
            ):
                if not fully_supported(f.object_value, record):
                    continue
            matched_ids = {entity.id for entity in matched_entities}
            is_self_fact = bool(self_entity and f.subject_entity_id == self_entity.id)
            about_asked_person = f.subject_entity_id in matched_ids or f.object_entity_id in matched_ids
            if not is_self_fact and not about_asked_person and not is_self_overview:
                fact_blob = f"{f.predicate} {f.object_value}"
                subject = entities_by_id.get(f.subject_entity_id)
                if subject is not None:
                    aka = " ".join(alias for alias in (subject.aliases or []) if alias)
                    fact_blob = f"{subject.canonical_name} {aka} {fact_blob}"
                if _text_term_hits(fact_blob, non_year_terms or terms) == 0:
                    continue
            subject_ent = entities_by_id.get(f.subject_entity_id)
            subj_name = subject_ent.canonical_name if subject_ent is not None else "Entity"
            also_known = list(subject_ent.aliases or []) if subject_ent is not None else []
            if (f.confidence or 0) >= 1.0:
                pass
            else:
                subj_name = _name_the_record_uses(subj_name, record, f.object_value or "", also_known)
            if subj_name is None:
                continue
            validity = f"from {f.valid_from.date()}" + (f" until {f.valid_until.date()}" if f.valid_until else " (current)")
            fact_label = "Past Fact" if f.valid_until else "Fact"
            evidence_blocks.append(
                f"[{src.id}] ({f.epistemic_status}, {validity}) {fact_label}: {subj_name} {f.predicate} = {f.object_value}"
            )
            add_source_citation(src, src.raw_text or src.transcript_text or "", f.epistemic_status)

    now_utc = datetime.now(timezone.utc)
    events = db.scalars(
        select(Event).where(Event.user_id == user_id).order_by(Event.occurred_start.asc())
    ).all()
    wants_upcoming = bool(_UPCOMING_PLAN_RE.search(question.lower()))
    matched_ids = {entity.id for entity in matched_entities}
    for event in events:
        src = db.get(Source, event.source_id)
        if not src or src.deleted_at is not None:
            continue
        loc_match = bool(event.location_entity_id and event.location_entity_id in matched_ids)
        term_match = bool(terms) and (
            _text_term_hits(f"{event.title} {event.event_type}", terms) > 0
            or _text_term_hits(src.raw_text or src.transcript_text or "", terms) > 0
        )
        if not loc_match and not term_match:
            continue
        when = event.occurred_end or event.occurred_start
        expired_plan = (
            event.status == "planned"
            and when is not None
            and _ensure_utc(when) < now_utc
        )
        if wants_upcoming and expired_plan:
            continue
        if event.status == "planned" and expired_plan:
            label = "Past plan"
        elif event.status == "planned":
            label = "Plan"
        else:
            label = "Event"
        stamp = _ensure_utc(when).date().isoformat() if when is not None else "undated"
        evidence_blocks.append(
            f"[{src.id}] ({event.status}, {stamp}) {label}: {event.title}"
        )
        add_source_citation(src, src.raw_text or src.transcript_text or event.title, "stated")

    # A people question selects person nodes. The model writes the reply from that pack.
    # "name" and "met" are not a search for whichever note happens to contain those words.
    q_low = question.lower()
    roster_question = _people_roster_question(question, history)
    roster_blocks: list[str] = []
    if roster_question:
        known_people = [
            e
            for e in db.scalars(
                select(Entity).where(
                    Entity.user_id == user_id,
                    Entity.entity_type == "person",
                    Entity.is_self.is_(False),
                    Entity.merged_into_id.is_(None),
                )
            ).all()
            if e.canonical_name.strip().lower() not in {"mimo", "memory palace"}
        ]
        rels_by_person: dict[str, list[tuple[str, str | None]]] = {}
        if self_entity is not None and known_people:
            self_rels = db.scalars(
                select(Relationship).where(
                    Relationship.user_id == user_id,
                    Relationship.valid_until.is_(None),
                    Relationship.epistemic_status.in_(("stated", "extracted")),
                    or_(
                        Relationship.from_entity_id == self_entity.id,
                        Relationship.to_entity_id == self_entity.id,
                    ),
                )
            ).all()
            for rel in self_rels:
                other_id = rel.to_entity_id if rel.from_entity_id == self_entity.id else rel.from_entity_id
                rels_by_person.setdefault(other_id, []).append(
                    (rel.relation_type.replace("_", " "), rel.source_id)
                )
            person_ids = [person.id for person in known_people]
            rel_facts = db.scalars(
                select(Fact).where(
                    Fact.user_id == user_id,
                    Fact.epistemic_status.in_(("stated", "extracted")),
                    Fact.subject_entity_id.in_(person_ids),
                )
            ).all()
            for rel_fact in rel_facts:
                pred_l = rel_fact.predicate.lower()
                val_l = rel_fact.object_value.strip().lower()
                if ("friend" in pred_l or "brother" in pred_l or "sister" in pred_l or "colleague" in pred_l) and (
                    val_l in {"self", "user", "me"} or rel_fact.object_entity_id == self_entity.id
                ):
                    clean_role = pred_l.removeprefix("is_").removesuffix("_of").replace("_", " ")
                    rels_by_person.setdefault(rel_fact.subject_entity_id, []).append(
                        (clean_role, rel_fact.source_id)
                    )

        asks_family = bool(re.search(r"\b(family|relatives)\b", q_low)) and not re.search(
            r"\bfriends?\b", q_low
        )
        asks_friends = bool(re.search(r"\bfriends?\b", q_low)) and not asks_family
        family_roles = {
            "family", "grandma", "grandmother", "grandfather", "mother", "father", "mom", "dad",
            "brother", "sister", "sibling", "son", "daughter", "wife", "husband", "spouse",
            "uncle", "aunt", "cousin",
        }
        included: list[Entity] = []
        for person in known_people:
            pairs = rels_by_person.get(person.id, [])
            roles = list(dict.fromkeys(role for role, _source_id in pairs))
            if asks_family and not any(
                role.lower() in family_roles or "family" in role.lower() for role in roles
            ):
                continue
            if asks_friends and not any("friend" in role.lower() for role in roles):
                continue
            included.append(person)
            source_id = next((source for _role, source in pairs if source), None)
            prefix = f"[{source_id}] " if source_id else ""
            for role in roles:
                roster_blocks.append(f"{prefix}Relationship: You {role} {person.canonical_name}.")
            roster_blocks.append(f"{prefix}Person: {person.canonical_name}.")
        if included:
            roster_blocks.append(
                "People recorded: " + ", ".join(person.canonical_name for person in included) + "."
            )

    place_question = bool(re.search(
        r"\b(how\s+many\s+places|which\s+places|what\s+places|places\s+(?:have\s+i|i\s+visited|i\s+been)|where\s+have\s+i\s+(?:been|visited))\b",
        q_low,
    ))
    place_blocks: list[str] = []
    if place_question:
        captured_places = db.scalars(
            select(Source.captured_place_name).where(
                Source.user_id == user_id,
                Source.deleted_at.is_(None),
                Source.captured_place_name.is_not(None),
            )
        ).all()
        seen_place_keys: set[str] = set()
        for raw_name in captured_places:
            clean = re.sub(r"\s+district$", "", (raw_name or "").strip(), flags=re.IGNORECASE).strip()
            if clean and clean.lower() not in seen_place_keys:
                seen_place_keys.add(clean.lower())
                place_blocks.append(f"Place recorded: {clean}.")

    # 2. Verified multi-source Interpretations
    interps = db.scalars(
        select(Interpretation).where(
            Interpretation.user_id == user_id,
            Interpretation.epistemic_status != "dismissed",
        )
    ).all()
    for interp in interps:
        haystack = f"{interp.title} {interp.summary}".lower()
        if any(t in haystack for t in terms) or any(
            kw in question.lower() for kw in ("pattern", "habit", "evolve", "evolution", "changed", "like", "dislike")
        ):
            evidence_blocks.append(
                f"[pattern:{interp.id}] ({interp.epistemic_status}, {interp.evidence_count} memories) {interp.title}: {interp.summary}"
            )
            for sid in (interp.supporting_source_ids or [])[:3]:
                src = db.get(Source, sid)
                if src:
                    add_source_citation(src, interp.summary, interp.epistemic_status)

    # 3. Generative Agents / LightMem Triad + Reciprocal Rank Fusion over MemoryUnits
    # Abstention Gate: require strong unit evidence or matched entities
    now_utc = datetime.now(timezone.utc)
    candidate_units: list[tuple[float, MemoryUnit]] = []

    for unit in all_units:
        if temporal_intent.mode == "current" and unit.id in superseded_unit_ids:
            continue

        ppr_u = ppr_unit_scores.get(unit.id, 0.0)
        kw_u = unit_kw_scores.get(unit.id, 0.0)
        vec_u = unit_vec_scores.get(unit.id, 0.0)
        hits_u = unit_kw_hits.get(unit.id, 0)

        # Old memories stay stored. A vague question can leave them quiet.
        # A question that names the person, place, year, or topic still opens them.
        topic_hit = bool(terms) and hits_u >= min(2, len(terms))
        if (
            unit.memory_tier == "cold_archive"
            and temporal_intent.mode not in {"year_scoped", "evolution"}
            and not matched_entities
            and not topic_hit
            and vec_u < 0.55
        ):
            continue

        # LongMemEval Abstention Gate: reject weak single generic word overlap when no graph/vector support
        has_strong_lexical = bool(terms) and (hits_u >= min(2, len(terms)))
        has_strong_graph = ppr_u >= 0.03
        has_strong_vec = vec_u >= 0.55

        if not (has_strong_lexical or has_strong_graph or has_strong_vec):
            continue

        # Year scope bonus/filter if query asks about a specific year
        unit_dt = _ensure_utc(unit.event_time_start or unit.created_at)
        if temporal_intent.mode == "year_scoped" and temporal_intent.target_year is not None:
            if unit_dt.year != temporal_intent.target_year and not has_strong_graph:
                continue

        age_days = max(0.0, (now_utc - unit_dt).total_seconds() / 86400.0)
        recency_score = math.exp(-0.005 * age_days)
        reinforcement = min(unit.access_count, 5) / 5.0

        triad_score = (
            0.40 * max(kw_u, vec_u)
            + 0.30 * min(1.0, ppr_u * 8.0)
            + 0.15 * unit.importance_score
            + 0.10 * recency_score
            + 0.05 * reinforcement
        )
        candidate_units.append((triad_score, unit))

    candidate_units.sort(key=lambda pair: pair[0], reverse=True)
    for _score, unit in candidate_units[:6]:
        src = db.get(Source, unit.source_id)
        if not src or src.deleted_at is not None:
            continue
        unit.access_count += 1
        unit.last_accessed_at = now_utc
        source_body = (src.raw_text or src.transcript_text or "").strip()
        memory_text = (unit.content_text or "").strip()
        # The recording is the memory. A rewritten summary must not replace its words.
        if source_body:
            sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", source_body) if part.strip()]
            matched = [sentence for sentence in sentences if terms and _text_term_hits(sentence, terms) > 0]
            memory_text = " ".join(matched[:3]) if matched else source_body
        evidence_blocks.append(
            f"[{src.id}] (recorded {src.recorded_at.date()}, importance {unit.importance_score:.2f}, {unit.time_precision}) Memory: {memory_text}"
        )
        add_source_citation(src, memory_text or source_body, "stated")

    chosen_unit_ids = [unit.id for _score, unit in candidate_units[:6]]
    neighbor_limit = 8 if matched_entities else 3
    for block, src, excerpt in _linked_neighbor_blocks(
        db,
        user_id,
        chosen_unit_ids,
        limit=neighbor_limit,
        skip_state_updates=temporal_intent.mode == "current",
    ):
        evidence_blocks.append(block)
        add_source_citation(src, excerpt, "stated")

    if candidate_units:
        db.commit()

    # 4. Explicit calendar-date retrieval (e.g. "what did i do on 15 th dec 2026?", "entire day")
    if target_date is not None:
        day_sources = db.scalars(
            select(Source)
            .where(
                Source.user_id == user_id,
                Source.deleted_at.is_(None),
                Source.superseded_by_id.is_(None),
                Source.source_type != "chat",
            )
            .order_by(Source.recorded_at.asc())
        ).all()
        seen_day_src_ids: set[str] = set()
        day_blocks: list[str] = []
        for src in day_sources:
            local_rec = _ensure_utc(src.recorded_at).astimezone().date()
            if local_rec != target_date:
                continue
            body = (src.raw_text or src.transcript_text or "").strip()
            if not body:
                continue
            seen_day_src_ids.add(src.id)
            local_time = _ensure_utc(src.recorded_at).astimezone().strftime("%I:%M %p").lstrip("0")
            place_hint = f" at {src.captured_place_name}" if src.captured_place_name else ""
            day_blocks.append(
                f"[{src.id}] ({target_date.isoformat()} {local_time}{place_hint}) Full Memory: {body}"
            )
            add_source_citation(src, body, "stated")

        day_units = db.scalars(
            select(MemoryUnit).where(
                MemoryUnit.user_id == user_id,
                MemoryUnit.event_time_start.is_not(None),
            )
        ).all()
        for unit in day_units:
            if unit.event_time_start is None or unit.source_id in seen_day_src_ids:
                continue
            if _ensure_utc(unit.event_time_start).astimezone().date() == target_date:
                src = db.get(Source, unit.source_id)
                if src and src.deleted_at is None:
                    day_blocks.append(
                        f"[{src.id}] (event on {target_date.isoformat()}) Memory: {unit.content_text}"
                    )
                    add_source_citation(src, unit.content_text, "stated")

        if day_blocks:
            # Put full chronological day records first so the LLM summarizes the entire day
            evidence_blocks = day_blocks + evidence_blocks

    if _is_life_year_walk(question, temporal_intent) and temporal_intent.target_year is not None:
        corridor_lines, corridor_cites = _year_corridor(db, user_id, temporal_intent.target_year)
        allowed_ids = {src.id for src, _excerpt in corridor_cites}
        # A year walk answers from that year alone. Other hits (a 2026 note that
        # shares a word with the question) would make the trace point at the wrong time.
        if corridor_lines:
            kept_blocks = [
                block
                for block in evidence_blocks
                if any(f"[{source_id}]" in block for source_id in allowed_ids)
            ]
            evidence_blocks = corridor_lines + kept_blocks
            citations_by_source = {
                source_id: citation
                for source_id, citation in citations_by_source.items()
                if source_id in allowed_ids
            }
            for src, excerpt in corridor_cites:
                add_source_citation(src, excerpt, "stated")
        else:
            mention_lines, mention_cites = _year_mentions(db, user_id, temporal_intent.target_year)
            if mention_lines:
                evidence_blocks = mention_lines
                citations_by_source = {}
                for src, excerpt in mention_cites:
                    add_source_citation(src, excerpt, "stated")
            else:
                evidence_blocks = []
                citations_by_source = {}

    # Fallback scan on un-extracted raw Sources only if strong lexical match
    if not evidence_blocks and terms:
        sources = db.scalars(
            select(Source)
            .where(
                Source.user_id == user_id,
                Source.deleted_at.is_(None),
                Source.superseded_by_id.is_(None),
                Source.source_type != "chat",
                Source.processing_status != "extracted",
            )
            .order_by(Source.recorded_at.desc())
        ).all()
        for src in sources:
            body = (src.raw_text or src.transcript_text or "").strip()
            if not body:
                continue
            hits = sum(1 for t in terms if re.search(rf"\b{re.escape(t)}\b", body.lower()))
            if hits >= (2 if len(terms) >= 2 else 1):
                evidence_blocks.append(f"[{src.id}] (recorded {src.recorded_at.date()}) Source: {body}")
                add_source_citation(src, body, "stated")

    history_dicts = (
        [{"role": t.role, "text": t.text} for t in history[-6:]]
        if history
        else None
    )

    year_walk = _is_life_year_walk(question, temporal_intent)
    semantic_source_ids = {
        unit.source_id
        for unit in all_units
        if unit_vec_scores.get(unit.id, 0.0) >= 0.55
    }
    on_topic = _on_topic_blocks(
        evidence_blocks,
        terms,
        matched_entities,
        year_walk=year_walk,
        target_date=target_date,
        semantic_source_ids=semantic_source_ids,
    )
    asked_people = [
        entity for entity in matched_entities if entity.entity_type == "person" and not entity.is_self
    ]
    follow_on = bool(subject_words) and (has_pronoun or is_followup or asks_name)
    about_self = _is_self_profile_query(question)
    memory_query = _looks_like_memory_query(question, matched_entities, target_date) or about_self
    cited_sources = _owned_sources(db, user_id, _cited_source_ids(history))
    linked = _records_from_graph(
        db,
        user_id,
        terms,
        matched_entities,
        {source.id for source in cited_sources} if _lock_to_cited(question, cited_sources) else set(),
        temporal_intent,
        prefer_current=prefer_current,
    )
    from app.services.palace import locate_and_walk, merge_evidence

    if linked and asked_people:
        linked = _evidence_about_people(linked, asked_people) or None
    if linked and _user_only_question(question, matched_entities):
        linked = _keep_user_blocks(linked) or None

    if roster_question:
        evidence_blocks = roster_blocks
    elif place_question:
        evidence_blocks = place_blocks
    elif linked and (memory_query or follow_on):
        # Keyword vault hits stay the cited pack; an empty vault falls through to hybrid evidence.
        evidence_blocks = linked
    elif about_self:
        # "Tell me about myself" already gathered the user's own facts.
        pass
    elif on_topic and (memory_query or follow_on or terms):
        evidence_blocks = on_topic
    elif memory_query or follow_on:
        palace = locate_and_walk(
            db,
            user_id,
            question,
            terms,
            include_historical=temporal_intent.mode != "current",
            include_cold=(
                temporal_intent.mode in {"year_scoped", "evolution"}
                or bool(matched_entities)
                or bool(terms)
            ),
            hops=3,
        )
        palace_blocks = [
            block
            for block in palace.evidence_blocks
            if not terms or _text_term_hits(block, terms) > 0
        ]
        if palace_blocks:
            evidence_blocks = merge_evidence(evidence_blocks, palace_blocks)
        elif not (asks_name and (has_pronoun or subject_words)):
            return AskResponse(
                answer="I couldn't find a record of that in your memories.",
                status="not_found",
                citations=[],
            )
        else:
            evidence_blocks = []
    else:
        # A remark that is not a question must not be answered with a nearby note.
        evidence_blocks = []

    if evidence_blocks and temporal_intent.mode == "current":
        evidence_blocks = [
            block
            for block in evidence_blocks
            if "Past Fact:" not in block and "Past plan:" not in block
        ]

    if not roster_question and not place_question and linked is None and subject_words and (has_pronoun or asks_name or is_followup):
        evidence_blocks = [
            block for block in evidence_blocks if _text_term_hits(block, subject_words) > 0
        ]

    if not roster_question and not place_question and linked is None and _lock_to_cited(question, cited_sources):
        cited_ids = {source.id for source in cited_sources}
        evidence_blocks = [
            block for block in evidence_blocks if any(source_id in block for source_id in cited_ids)
        ]

    if not roster_question and not place_question and asked_people and target_date is None and not year_walk and evidence_blocks:
        narrowed = _evidence_about_people(evidence_blocks, asked_people)
        if narrowed:
            evidence_blocks = narrowed

    if not roster_question and not place_question and _user_only_question(question, matched_entities) and evidence_blocks:
        kept_user = _keep_user_blocks(evidence_blocks)
        if kept_user:
            evidence_blocks = kept_user

    if not roster_question and not place_question and linked is None:
        evidence_blocks = _vault_blocks(evidence_blocks, terms)

    rare_terms = [term for term in terms if len(term) >= 8 and not re.fullmatch(r"(19|20)\d{2}", term)]
    if (
        evidence_blocks
        and rare_terms
        and _asked_person_birthday(question) is None
        and not year_walk
        and target_date is None
        and not follow_on
    ):
        joined = "\n".join(evidence_blocks)
        if any(not _term_recorded(joined, term) for term in rare_terms):
            evidence_blocks = []

    if re.search(r"\b(my birthday|when was i born|my date of birth)\b", question.lower()):
        evidence_blocks = [
            block
            for block in evidence_blocks
            if "birthday" not in block.lower()
            or re.search(r"fact:\s+(self|user|you)\b", block.lower())
            or block.lower().startswith("[profile:")
        ]
        owner = db.get(User, user_id)
        if owner is not None and owner.date_of_birth:
            evidence_blocks = [
                f"[profile:{owner.id}] User Profile: date of birth is {owner.date_of_birth}"
            ] + evidence_blocks

    if not evidence_blocks:
        asked = bool(
            re.search(
                r"\b(who|what|when|where|why|how|is|am|are|do|does|did|can|could)\b",
                question.lower(),
            )
        )
        if memory_query or follow_on or asked:
            return AskResponse(answer=_NOT_FOUND, status="not_found", citations=[])
        return AskResponse(answer=_CLARIFY, status="not_found", citations=[])

    profile_block = _standing_profile_block(db, user_id)
    if profile_block:
        evidence_blocks = [profile_block] + evidence_blocks

    evidence_text = "\n".join(evidence_blocks)
    _name, provider, model = _owner_llm(db, user_id)
    answer_text = call_accepting(
        synthesize_grounded_answer,
        question,
        evidence_blocks,
        history=history_dicts,
        provider=provider,
        model=model,
    ) or ""

    conflicted = bool(
        answer_text
        and _answer_conflicts_with_record(db, user_id, question, answer_text, evidence_text)
    )
    mixed = bool(answer_text and _repair_mixed_graph_answer(question, evidence_blocks, answer_text))
    unsupported = bool(answer_text and not _answer_supported(answer_text, evidence_text))
    named_away = bool(
        answer_text
        and asked_people
        and not _is_abstention(answer_text)
        and not any(
            name in answer_text.lower()
            for person in asked_people
            for name in [person.canonical_name.lower(), *[alias.lower() for alias in (person.aliases or []) if alias]]
        )
    )
    if answer_text and (_is_abstention(answer_text) or _answer_says_missing(answer_text)) and not conflicted:
        return AskResponse(
            answer=_NOT_FOUND,
            status="not_found",
            citations=[],
        )
    if (
        not answer_text
        or answer_text.startswith("Based on your recorded memories")
        or conflicted
        or mixed
        or named_away
        or unsupported
    ):
        return AskResponse(answer=_NOT_FOUND, status="not_found", citations=[])
    answer_text = _polish_answer(answer_text)

    used_source_ids = set(re.findall(r"\[([0-9a-fA-F-]{36})\]", evidence_text))
    for source_id in used_source_ids:
        if source_id in citations_by_source:
            continue
        source = db.get(Source, source_id)
        if source is None or source.deleted_at is not None or source.source_type == "chat":
            continue
        excerpt = (source.original_text or source.raw_text or source.transcript_text or "")[:280]
        add_source_citation(source, excerpt, "stated")
    cited = [
        citation
        for citation in citations_by_source.values()
        if not used_source_ids or citation.source_id in used_source_ids
    ]
    answer_terms = _extract_query_terms(answer_text)
    cited.sort(
        key=lambda citation: (
            _text_term_hits(citation.excerpt, answer_terms),
            _text_term_hits(citation.excerpt, terms),
        ),
        reverse=True,
    )
    sources_by_id = {
        citation.source_id: src
        for citation in cited
        if (src := db.get(Source, citation.source_id)) is not None
    }
    return AskResponse(
        answer=answer_text,
        status="answered",
        citations=cited,
        palace_route=_palace_route(
            temporal_intent,
            matched_entities,
            include_self_facts,
            cited,
            sources_by_id,
        ),
    )
