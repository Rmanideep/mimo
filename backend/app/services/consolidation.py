"""Deterministic memory consolidation engine (no LLM required).

Gradually accumulates patterns over time from verified Facts, Relationships,
Events, and Sources—strictly enforcing multi-source evidence thresholds.
"""

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
import json
import math
import re
from uuid import uuid4

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.config import settings
from app.models import (
    CommunitySummary,
    Entity,
    Fact,
    Interpretation,
    MemoryLink,
    MemoryUnit,
    MemoryUnitEntity,
    Relationship,
    Source,
)


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _upsert_interpretation(
    db: Session,
    user_id: str,
    category: str,
    pattern_key: str,
    subject_entity_id: str | None,
    title: str,
    summary: str,
    source_ids: list[str],
    timestamps: list[datetime],
) -> Interpretation:
    """Create or update an Interpretation while respecting user confirm/dismiss decisions."""
    unique_sources = sorted(set(source_ids))
    ordered_times = sorted(_ensure_utc(t) for t in timestamps)
    first_at = ordered_times[0]
    last_at = ordered_times[-1]

    existing = db.scalar(
        select(Interpretation).where(
            Interpretation.user_id == user_id,
            Interpretation.pattern_key == pattern_key,
        )
    )
    if existing is not None:
        # Never overwrite a dismissed pattern unless new evidence has arrived
        if existing.epistemic_status == "dismissed" and len(unique_sources) <= existing.evidence_count:
            return existing
        existing.title = title
        existing.summary = summary
        existing.evidence_count = len(unique_sources)
        existing.supporting_source_ids = unique_sources
        existing.first_observed_at = first_at
        existing.last_observed_at = last_at
        existing.updated_at = datetime.now(timezone.utc)
        return existing

    created = Interpretation(
        id=str(uuid4()),
        user_id=user_id,
        category=category,
        pattern_key=pattern_key,
        subject_entity_id=subject_entity_id,
        title=title,
        summary=summary,
        epistemic_status="observed",
        evidence_count=len(unique_sources),
        supporting_source_ids=unique_sources,
        first_observed_at=first_at,
        last_observed_at=last_at,
    )
    db.add(created)
    return created


def update_ebbinghaus_tiers(db: Session, user_id: str, now_utc: datetime | None = None) -> None:
    """Apply non-destructive Ebbinghaus decay to MemoryUnit retrieval tiers (FSFM / RSPM).

    Original Sources are never deleted; low-utility old units simply shift to cold_archive
    so they stop crowding everyday top-k retrieval while remaining searchable directly.
    """
    ref_now = now_utc or datetime.now(timezone.utc)
    units = db.scalars(select(MemoryUnit).where(MemoryUnit.user_id == user_id)).all()
    for unit in units:
        unit_dt = _ensure_utc(unit.event_time_start or unit.created_at)
        age_days = max(0.0, (ref_now - unit_dt).total_seconds() / 86400.0)
        stability_days = 30.0 * (
            1.0 + 2.0 * unit.importance_score + 0.5 * min(unit.access_count, 10)
        )
        retention = math.exp(-age_days / stability_days)
        unit.retention_strength = round(retention, 4)
        if retention >= 0.50:
            unit.memory_tier = "active"
        elif retention >= 0.20:
            unit.memory_tier = "warm"
        else:
            unit.memory_tier = "cold_archive"


def consolidate_user_memories(
    db: Session,
    user_id: str,
    min_sources: int = 2,
) -> list[Interpretation]:
    """Deterministically consolidate acquaintances, habits/preferences, and self-evolution."""
    update_ebbinghaus_tiers(db, user_id)
    active_sources = {
        s.id: s
        for s in db.scalars(
            select(Source).where(Source.user_id == user_id, Source.deleted_at.is_(None))
        ).all()
    }
    if not active_sources:
        return []

    results: list[Interpretation] = []

    # 1. Acquaintance & Place Growth (entities appearing across >= min_sources distinct memories)
    entities = db.scalars(
        select(Entity).where(
            Entity.user_id == user_id,
            Entity.merged_into_id.is_(None),
            Entity.is_self.is_(False),
        )
    ).all()

    for ent in entities:
        if ent.entity_type not in {"person", "place"}:
            continue
        ent_facts = db.scalars(
            select(Fact).where(
                Fact.user_id == user_id,
                Fact.epistemic_status != "retracted",
                or_(Fact.subject_entity_id == ent.id, Fact.object_entity_id == ent.id),
            )
        ).all()
        ent_rels = db.scalars(
            select(Relationship).where(
                Relationship.user_id == user_id,
                or_(Relationship.from_entity_id == ent.id, Relationship.to_entity_id == ent.id),
            )
        ).all()

        linked_source_ids = db.scalars(
            select(MemoryUnit.source_id)
            .join(MemoryUnitEntity, MemoryUnitEntity.memory_unit_id == MemoryUnit.id)
            .where(MemoryUnitEntity.entity_id == ent.id, MemoryUnit.user_id == user_id)
        ).all()
        src_ids = [f.source_id for f in ent_facts if f.source_id in active_sources] + [
            r.source_id for r in ent_rels if r.source_id in active_sources
        ] + [sid for sid in linked_source_ids if sid in active_sources]
        unique_src_ids = list(set(src_ids))
        if len(unique_src_ids) < min_sources:
            continue

        times = [active_sources[sid].recorded_at for sid in unique_src_ids]
        category = "acquaintance_growth" if ent.entity_type == "person" else "place_pattern"
        summary = (
            f"{ent.canonical_name} appears across {len(unique_src_ids)} separate memories "
            f"with {len(ent_facts)} recorded fact(s) and {len(ent_rels)} relationship(s)."
        )
        interp = _upsert_interpretation(
            db=db,
            user_id=user_id,
            category=category,
            pattern_key=f"entity:{ent.id}",
            subject_entity_id=ent.id,
            title=f"{ent.canonical_name} — recurring {ent.entity_type}",
            summary=summary,
            source_ids=unique_src_ids,
            timestamps=times,
        )
        results.append(interp)

    # 2. Self-Evolution & Recurring Habits/Preferences on SELF
    self_ent = db.scalar(
        select(Entity).where(Entity.user_id == user_id, Entity.is_self.is_(True))
    )
    if self_ent is not None:
        self_facts = db.scalars(
            select(Fact)
            .where(
                Fact.user_id == user_id,
                Fact.subject_entity_id == self_ent.id,
                Fact.epistemic_status != "retracted",
            )
            .order_by(Fact.valid_from.asc())
        ).all()

        by_predicate: dict[str, list[Fact]] = defaultdict(list)
        by_habit_value: dict[tuple[str, str], list[Fact]] = defaultdict(list)

        for f in self_facts:
            if f.source_id not in active_sources:
                continue
            by_predicate[f.predicate].append(f)
            if f.predicate in {"habit", "like", "dislike", "interest", "preference"}:
                by_habit_value[(f.predicate, f.object_value.strip().lower())].append(f)

        non_evolution_preds = {
            "owns", "has_feeling", "feeling", "developed_feeling",
            "ate", "bought", "watched", "read", "visited", "met", "mentioned",
            "like", "likes", "dislike", "dislikes", "habit",
        }
        # 2a. Chronological evolution (same predicate, >= 2 distinct values over time)
        for predicate, facts in by_predicate.items():
            if predicate.lower() in non_evolution_preds:
                continue
            distinct_values = []
            for f in facts:
                if not distinct_values or distinct_values[-1].lower() != f.object_value.strip().lower():
                    distinct_values.append(f.object_value.strip())
            if len(distinct_values) >= 2:
                src_ids = [f.source_id for f in facts]
                times = [f.valid_from for f in facts]
                timeline_str = " → ".join(
                    f"{_ensure_utc(f.valid_from).date()}: {f.object_value}" for f in facts
                )
                interp = _upsert_interpretation(
                    db=db,
                    user_id=user_id,
                    category="self_evolution",
                    pattern_key=f"evolution:{predicate}",
                    subject_entity_id=self_ent.id,
                    title=f"Evolution of {predicate.replace('_', ' ')}",
                    summary=timeline_str,
                    source_ids=src_ids,
                    timestamps=times,
                )
                results.append(interp)

        # 2b. Recurring habits, likes, and dislikes across >= min_sources memories
        for (predicate, lowered_val), facts in by_habit_value.items():
            unique_src_ids = list({f.source_id for f in facts})
            if len(unique_src_ids) < min_sources:
                continue
            times = [active_sources[sid].recorded_at for sid in unique_src_ids]
            category = "recurring_habit" if predicate == "habit" else "preference"
            display_val = facts[-1].object_value
            interp = _upsert_interpretation(
                db=db,
                user_id=user_id,
                category=category,
                pattern_key=f"{predicate}:{lowered_val}",
                subject_entity_id=self_ent.id,
                title=f"Recurring {predicate}: {display_val}",
                summary=f"Recorded {len(unique_src_ids)} times across separate memories.",
                source_ids=unique_src_ids,
                timestamps=times,
            )
            results.append(interp)

    db.commit()
    for item in results:
        db.refresh(item)
    return results


def _cleanup_state_path():
    return settings.vault_dir / "deep_cleanup_state.json"


def should_run_weekly_cleanup(user_id: str, now_utc: datetime | None = None) -> bool:
    """Return True if nightly sleep-time consolidation hasn't run for this user in the past 24 hours."""
    path = _cleanup_state_path()
    if not path.exists():
        return True
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        last_iso = data.get(user_id)
        if not last_iso:
            return True
        last_dt = _ensure_utc(datetime.fromisoformat(last_iso))
        ref = now_utc or datetime.now(timezone.utc)
        return (ref - last_dt) >= timedelta(hours=24)
    except Exception:
        return True


def mark_deep_cleanup_done(user_id: str, now_utc: datetime | None = None) -> None:
    path = _cleanup_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, str] = {}
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    data[user_id] = (now_utc or datetime.now(timezone.utc)).isoformat()
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def deep_cleanup_user_knowledge(db: Session, user_id: str) -> dict[str, int]:
    """Perform deep weekly cleanup, deduplication, and associative linking on the knowledge graph."""
    stats = {
        "purged_deleted_sources": 0,
        "merged_entities": 0,
        "deduped_facts": 0,
        "deduped_relationships": 0,
        "connected_units": 0,
        "backfilled_embeddings": 0,
        "semantic_links": 0,
        "interpretations_updated": 0,
    }

    # Soft-deleted sources keep derived graph rows; retrieval hides them.

    # 1b. Merge same-type duplicate entities differing only by case/whitespace
    active_ents = db.scalars(
        select(Entity)
        .where(Entity.user_id == user_id, Entity.merged_into_id.is_(None), Entity.is_self.is_(False))
        .order_by(Entity.created_at.asc())
    ).all()
    canonical_by_key: dict[tuple[str, str], Entity] = {}
    for ent in active_ents:
        key = (ent.entity_type, " ".join(ent.canonical_name.lower().split()))
        keeper = canonical_by_key.get(key)
        if keeper is None:
            canonical_by_key[key] = ent
            continue
        for fact in db.scalars(select(Fact).where(Fact.subject_entity_id == ent.id)).all():
            fact.subject_entity_id = keeper.id
        for fact in db.scalars(select(Fact).where(Fact.object_entity_id == ent.id)).all():
            fact.object_entity_id = keeper.id
        for rel in db.scalars(select(Relationship).where(Relationship.from_entity_id == ent.id)).all():
            rel.from_entity_id = keeper.id
        for rel in db.scalars(select(Relationship).where(Relationship.to_entity_id == ent.id)).all():
            rel.to_entity_id = keeper.id
        keeper_units = set(
            db.scalars(select(MemoryUnitEntity.memory_unit_id).where(MemoryUnitEntity.entity_id == keeper.id)).all()
        )
        for mue in db.scalars(select(MemoryUnitEntity).where(MemoryUnitEntity.entity_id == ent.id)).all():
            if mue.memory_unit_id not in keeper_units:
                mue.entity_id = keeper.id
                keeper_units.add(mue.memory_unit_id)
            else:
                db.delete(mue)
        ent.merged_into_id = keeper.id
        stats["merged_entities"] += 1

    # 2. Deduplicate active Facts and scrub trivial cost/filler facts on non-SELF people
    active_facts = db.scalars(
        select(Fact)
        .where(
            Fact.user_id == user_id,
            Fact.valid_until.is_(None),
            Fact.epistemic_status != "retracted",
        )
        .order_by(Fact.confidence.desc(), Fact.valid_from.desc())
    ).all()
    self_ent = db.scalar(select(Entity).where(Entity.user_id == user_id, Entity.is_self.is_(True)))
    from app.services.llm import cosine_similarity, embed_text

    seen_facts: dict[str, list[Fact]] = defaultdict(list)
    fact_embed_cache: dict[str, list[float] | None] = {}
    embed_budget = 20

    def _get_fact_vec(f: Fact) -> list[float] | None:
        nonlocal embed_budget
        text_key = f"{f.predicate.replace('_', ' ')}: {f.object_value}".strip()
        if text_key in fact_embed_cache:
            return fact_embed_cache[text_key]
        if embed_budget <= 0:
            return None
        embed_budget -= 1
        vec = embed_text(text_key)
        fact_embed_cache[text_key] = vec
        return vec

    now_cleanup = datetime.now(timezone.utc)
    transient_info_preds = {
        "has_feeling", "developed_feeling", "feeling", "current_state",
        "needs_to_do", "needs_to_complete", "feeling_depression",
    }
    for fact in active_facts:
        pred_low = fact.predicate.lower()
        val_low = fact.object_value.strip().lower()
        is_non_self = self_ent is None or fact.subject_entity_id != self_ent.id
        from app.services.lifecycle import close_temporal_row

        if is_non_self and (
            re.search(r"(?:_cost|_fee|_fees|_price|_budget|_amount)$", pred_low)
            or pred_low.startswith(("son_education_", "daughter_education_"))
        ):
            close_temporal_row(fact, now_cleanup)
            fact.reason = "Closed as low-salience cost detail"
            stats["deduped_facts"] += 1
            continue
        if (
            pred_low in transient_info_preds
            or pred_low.endswith("_duration")
        ) and (now_cleanup - _ensure_utc(fact.valid_from)) >= timedelta(days=7):
            close_temporal_row(fact, now_cleanup)
            fact.reason = "Closed as a transient state"
            stats["deduped_facts"] += 1
            continue
        if pred_low in {"has_trait", "trait"} and val_low in {"great", "good", "nice", "fine", "ok", "okay"}:
            close_temporal_row(fact, now_cleanup)
            fact.reason = "Closed as filler trait"
            stats["deduped_facts"] += 1
            continue
        bucket = seen_facts[fact.subject_entity_id]
        is_dup = any(
            (ex.predicate.lower() == pred_low and ex.object_value.strip().lower() == val_low)
            or (
                pred_low != "habit"
                and len(val_low) >= 4
                and SequenceMatcher(None, ex.object_value.strip().lower(), val_low).ratio() >= 0.88
            )
            for ex in bucket
        )
        if not is_dup and pred_low != "habit" and len(val_low) >= 8 and bucket:
            f_vec = _get_fact_vec(fact)
            if f_vec:
                for ex in bucket:
                    if len(ex.object_value.strip()) < 8:
                        continue
                    ex_vec = _get_fact_vec(ex)
                    if ex_vec and cosine_similarity(f_vec, ex_vec) >= 0.86:
                        is_dup = True
                        break
        if is_dup:
            close_temporal_row(fact, now_cleanup)
            fact.reason = "Closed as a near-duplicate of a stronger fact"
            stats["deduped_facts"] += 1
        else:
            bucket.append(fact)

    # 3. Deduplicate active Relationships and drop transient verbs
    active_rels = db.scalars(
        select(Relationship)
        .where(Relationship.user_id == user_id, Relationship.valid_until.is_(None))
        .order_by(Relationship.confidence.desc(), Relationship.valid_from.desc())
    ).all()
    seen_rels: set[tuple[str, str, str]] = set()
    for rel in active_rels:
        r_low = rel.relation_type.strip().lower()
        if any(bad in r_low for bad in ("will_", "invited", "ate", "bought", "going_")):
            close_temporal_row(rel, now_cleanup)
            rel.reason = "Closed as a transient verb"
            stats["deduped_relationships"] += 1
            continue
        key = (rel.from_entity_id, rel.to_entity_id, r_low)
        if key in seen_rels:
            close_temporal_row(rel, now_cleanup)
            rel.reason = "Closed as a duplicate relationship"
            stats["deduped_relationships"] += 1
        else:
            seen_rels.add(key)

    # 4. Backfill missing semantic embeddings before linking, so older notes can match by meaning.
    from app.services.llm import embed_text
    from app.services.semantic_links import semantic_neighbor_scores

    missing_embed_units = db.scalars(
        select(MemoryUnit)
        .where(MemoryUnit.user_id == user_id, MemoryUnit.embedding.is_(None))
        .order_by(MemoryUnit.created_at.desc())
        .limit(25)
    ).all()
    for unit in missing_embed_units:
        vec = embed_text(unit.content_text)
        if vec is not None:
            unit.embedding = vec
            from app.database import vec_upsert_unit

            vec_upsert_unit(db, unit.id, vec)
            stats["backfilled_embeddings"] += 1

    # 5. Strengthen associative MemoryLinks between MemoryUnits sharing non-SELF entities
    non_self_links = db.scalars(
        select(MemoryUnitEntity)
        .join(Entity, Entity.id == MemoryUnitEntity.entity_id)
        .where(MemoryUnitEntity.user_id == user_id, Entity.is_self.is_(False), Entity.merged_into_id.is_(None))
    ).all()
    units_by_entity: dict[str, list[str]] = defaultdict(list)
    for mue in non_self_links:
        if mue.memory_unit_id not in units_by_entity[mue.entity_id]:
            units_by_entity[mue.entity_id].append(mue.memory_unit_id)

    existing_link_pairs = {
        (l.from_unit_id, l.to_unit_id)
        for l in db.scalars(select(MemoryLink).where(MemoryLink.user_id == user_id)).all()
    }
    units_by_id = {
        unit.id: unit
        for unit in db.scalars(select(MemoryUnit).where(MemoryUnit.user_id == user_id)).all()
    }
    sources_by_id = {
        src.id: src
        for src in db.scalars(select(Source).where(Source.user_id == user_id)).all()
    }
    entity_names = {
        ent.id: ent.canonical_name
        for ent in db.scalars(select(Entity).where(Entity.user_id == user_id)).all()
    }

    def _unit_time(unit_id: str) -> datetime:
        unit = units_by_id.get(unit_id)
        if unit is None:
            return datetime.now(timezone.utc)
        src = sources_by_id.get(unit.source_id)
        stamp = (src.recorded_at if src is not None else None) or unit.event_time_start or unit.created_at
        return _ensure_utc(stamp) if stamp is not None else datetime.now(timezone.utc)

    def _add_shared_link(u1: str, u2: str, ent_id: str) -> None:
        if u1 == u2 or (u1, u2) in existing_link_pairs or (u2, u1) in existing_link_pairs:
            return
        name = entity_names.get(ent_id, "the same person or place")
        reason = f"Both memories mention {name}."
        db.add(
            MemoryLink(
                id=str(uuid4()),
                user_id=user_id,
                from_unit_id=u1,
                to_unit_id=u2,
                link_type="shared_entity",
                weight=0.75,
                reason=reason,
                connection_reason=reason,
            )
        )
        existing_link_pairs.add((u1, u2))
        stats["connected_units"] += 1

    for ent_id, unit_ids in units_by_entity.items():
        live_ids = [uid for uid in unit_ids if uid in units_by_id]
        if len(live_ids) < 2:
            continue
        ordered = sorted(live_ids, key=_unit_time)
        if len(ordered) <= 40:
            for i in range(len(ordered)):
                for j in range(i + 1, len(ordered)):
                    _add_shared_link(ordered[i], ordered[j], ent_id)
            continue
        for i, unit_id in enumerate(ordered):
            neighbors = {ordered[0], ordered[-1]}
            for offset in range(1, 4):
                if i - offset >= 0:
                    neighbors.add(ordered[i - offset])
                if i + offset < len(ordered):
                    neighbors.add(ordered[i + offset])
            for other_id in neighbors:
                _add_shared_link(unit_id, other_id, ent_id)

    # 6. Link notes whose meaning is close even when they never share a name.
    for unit in units_by_id.values():
        for other_id, sim in semantic_neighbor_scores(db, user_id, unit):
            if (unit.id, other_id) in existing_link_pairs or (other_id, unit.id) in existing_link_pairs:
                continue
            other = units_by_id.get(other_id)
            if other is None or other.source_id == unit.source_id:
                continue
            reason = f"These memories share a close meaning ({sim:.2f})."
            db.add(
                MemoryLink(
                    id=str(uuid4()),
                    user_id=user_id,
                    from_unit_id=unit.id,
                    to_unit_id=other_id,
                    link_type="semantic_neighbor",
                    weight=round(sim, 3),
                    reason=reason,
                    connection_reason=reason,
                )
            )
            existing_link_pairs.add((unit.id, other_id))
            stats["semantic_links"] += 1
            stats["connected_units"] += 1

    db.commit()

    stats["community_summaries"] = rebuild_community_summaries(db, user_id)

    # 5. Run Ebbinghaus decay + pattern consolidation
    interps = consolidate_user_memories(db, user_id)
    stats["interpretations_updated"] = len(interps)
    mark_deep_cleanup_done(user_id)
    return stats


def rebuild_community_summaries(db: Session, user_id: str) -> int:
    """Write one active summary per memory room from currently connected entities."""
    now = datetime.now(timezone.utc)
    existing = db.scalars(
        select(CommunitySummary).where(
            CommunitySummary.user_id == user_id,
            CommunitySummary.invalid_at.is_(None),
        )
    ).all()
    for row in existing:
        row.invalid_at = now

    entities = db.scalars(
        select(Entity).where(
            Entity.user_id == user_id,
            Entity.merged_into_id.is_(None),
            Entity.is_self.is_(False),
        )
    ).all()
    by_room: dict[str, list[Entity]] = defaultdict(list)
    for ent in entities:
        by_room[ent.room or "Personal"].append(ent)

    written = 0
    for room, members in by_room.items():
        if not members:
            continue
        members = sorted(members, key=lambda e: float(e.strength or 1.0), reverse=True)[:12]
        names = ", ".join(e.canonical_name for e in members[:8])
        summary = f"{room} currently clusters around {names}."
        db.add(
            CommunitySummary(
                id=str(uuid4()),
                user_id=user_id,
                room=room,
                entity_ids=[e.id for e in members],
                summary=summary,
                strength=sum(float(e.strength or 1.0) for e in members) / max(len(members), 1),
                valid_from=now,
            )
        )
        written += 1
    db.commit()
    return written
