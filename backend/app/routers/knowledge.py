"""Knowledge graph, disambiguation, fact correction, and timeline endpoints."""

from datetime import datetime, timezone
import re
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.deps import get_current_user_id
from app.models import (
    Correction,
    Entity,
    Event,
    Fact,
    IdentityCandidate,
    Interpretation,
    MemoryLink,
    MemoryUnit,
    MemoryUnitEntity,
    Relationship,
    Reminder,
    Source,
)
from app.services.learning import find_person, fold_aliases, fold_person_into, note_user_edit
from app.services.profile_canon import family_lines, fully_supported, self_portrait_lines
from app.schemas import (
    EmotionTallyResponse,
    DisambiguationRead,
    DisambiguationResolveRequest,
    EntityDetailRead,
    EntityFactCreateRequest,
    EntityRead,
    EntityUpdateRequest,
    EventRead,
    FactCorrectionRequest,
    FactRead,
    InterpretationRead,
    InterpretationReviewRequest,
    MemoryListResponse,
    RelatedMemoryRead,
    RelationshipRead,
    ReminderRead,
    ReminderUpdateRequest,
    NeighborhoodRead,
    NeighborhoodNode,
    NeighborhoodEdge,
    EdgeInspectRead,
)
from app.services.consolidation import consolidate_user_memories
from app.services.ingestion import to_memory_read

router = APIRouter(prefix="/api/v1", tags=["knowledge"])


class EntityMergeRequest(BaseModel):
    """Merge a duplicate entity into a canonical target entity."""

    target_entity_id: str = Field(..., min_length=1)
    reason: str | None = Field(default=None, max_length=500)


@router.get("/entities", response_model=list[EntityRead])
def list_entities(
    entity_type: str | None = Query(default=None),
    include_self: bool = Query(default=False),
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> list[EntityRead]:
    """List active knowledge graph entities (People, Places, Skills, etc.)."""
    filters = [
        Entity.user_id == user_id,
        Entity.merged_into_id.is_(None),
    ]
    if entity_type:
        filters.append(Entity.entity_type == entity_type)
    if not include_self:
        filters.append(Entity.is_self.is_(False))

    rows = db.scalars(select(Entity).where(*filters).order_by(Entity.canonical_name.asc())).all()
    from app.services.lifecycle import entity_has_visible_support

    visible_rows = [
        row for row in rows if row.is_self or entity_has_visible_support(db, user_id, row.id)
    ]
    return [EntityRead.model_validate(r) for r in visible_rows]


@router.patch("/entities/{entity_id}", response_model=EntityRead)
def update_entity(
    entity_id: str,
    payload: EntityUpdateRequest,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> EntityRead:
    """Update an entity's name, nicknames/aliases, avatar photo, description, or coordinates."""
    entity = db.get(Entity, entity_id)
    if not entity or entity.user_id != user_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Entity not found")
    old_name = entity.canonical_name
    if payload.canonical_name is not None and payload.canonical_name.strip():
        new_name = payload.canonical_name.strip()
        entity.canonical_name = new_name
        if old_name and new_name != old_name:
            pattern = re.compile(rf"\b{re.escape(old_name)}\b", re.IGNORECASE)
            for fact in db.scalars(select(Fact).where(Fact.user_id == user_id)).all():
                if pattern.search(fact.object_value):
                    fact.object_value = pattern.sub(new_name, fact.object_value)
            for ev in db.scalars(select(Event).where(Event.user_id == user_id)).all():
                if pattern.search(ev.title):
                    ev.title = pattern.sub(new_name, ev.title)
            for rem in db.scalars(select(Reminder).where(Reminder.user_id == user_id)).all():
                if pattern.search(rem.title):
                    rem.title = pattern.sub(new_name, rem.title)[:255]
            for interp in db.scalars(select(Interpretation).where(Interpretation.user_id == user_id)).all():
                if pattern.search(interp.title):
                    interp.title = pattern.sub(new_name, interp.title)
                if pattern.search(interp.summary):
                    interp.summary = pattern.sub(new_name, interp.summary)
            aliases = list(entity.aliases or [])
            if old_name.lower() not in {a.lower() for a in aliases}:
                aliases.append(old_name)
                entity.aliases = aliases
    if payload.aliases is not None:
        cleaned_aliases = [a.strip() for a in payload.aliases if a.strip() and a.strip().lower() != entity.canonical_name.lower()]
        entity.aliases = list(dict.fromkeys(cleaned_aliases))
        fold_aliases(db, user_id, entity)
    if payload.description is not None:
        entity.description = payload.description
        text = payload.description.strip()
        current = db.scalars(
            select(Fact).where(
                Fact.user_id == user_id,
                Fact.subject_entity_id == entity.id,
                Fact.predicate == "background",
                Fact.valid_until.is_(None),
            )
        ).all()
        if text:
            note_user_edit(db, user_id, entity, "background", text, fact=current[0] if current else None)
            for extra in current[1:]:
                extra.epistemic_status = "retracted"
                extra.valid_until = datetime.now(timezone.utc)
        else:
            for fact in current:
                fact.epistemic_status = "retracted"
                fact.valid_until = datetime.now(timezone.utc)
    if payload.avatar_url is not None:
        entity.avatar_url = payload.avatar_url
    if payload.latitude is not None:
        entity.latitude = payload.latitude
    if payload.longitude is not None:
        entity.longitude = payload.longitude
    db.commit()
    db.refresh(entity)
    return EntityRead.model_validate(entity)


@router.post("/entities/{entity_id}/facts", response_model=FactRead)
def add_entity_fact(
    entity_id: str,
    payload: EntityFactCreateRequest,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> FactRead:
    """Manually add a new detail/fact to a person or entity."""
    entity = db.get(Entity, entity_id)
    if not entity or entity.user_id != user_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Entity not found")

    manual_source = db.scalar(
        select(Source).where(Source.user_id == user_id, Source.client_id == "manual-profile-edits")
    )
    if manual_source is None:
        manual_source = Source(
            id=str(uuid4()),
            user_id=user_id,
            client_id="manual-profile-edits",
            source_type="text",
            title="Manual profile edits",
            raw_text="Manual profile edits",
            content_hash="manual-profile-edits",
            processing_status="extracted",
        )
        db.add(manual_source)
        db.flush()

    pred = payload.predicate.strip().lower().replace(" ", "_")
    val = payload.object_value.strip()
    if pred in {"nickname", "alias", "aka", "also_known_as"}:
        aliases = list(entity.aliases or [])
        if val and val.lower() not in {a.lower() for a in aliases} and val.lower() != entity.canonical_name.lower():
            aliases.append(val)
            entity.aliases = aliases
            other = find_person(db, user_id, val)
            if other is not None and other.id != entity.id and other.canonical_name.lower() == val.lower():
                fold_person_into(db, user_id, other, entity)

    fact = Fact(
        id=str(uuid4()),
        user_id=user_id,
        subject_entity_id=entity.id,
        predicate=pred,
        object_value=val,
        epistemic_status="stated",
        confidence=1.0,
        source_id=manual_source.id,
    )
    db.add(fact)
    note_user_edit(db, user_id, entity, pred, val, fact=fact)
    db.commit()
    db.refresh(fact)
    return FactRead.model_validate(fact)


@router.post("/entities/{entity_id}/merge", response_model=EntityRead)
def merge_entities(
    entity_id: str,
    payload: EntityMergeRequest,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> EntityRead:
    """Merge a duplicate entity into target_entity_id while preserving audit history."""
    if entity_id == payload.target_entity_id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Cannot merge an entity into itself")

    source_ent = db.get(Entity, entity_id)
    target_ent = db.get(Entity, payload.target_entity_id)
    if (
        not source_ent
        or not target_ent
        or source_ent.user_id != user_id
        or target_ent.user_id != user_id
        or target_ent.merged_into_id is not None
    ):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Entity not found")

    fold_person_into(db, user_id, source_ent, target_ent)

    db.add(
        Correction(
            id=str(uuid4()),
            user_id=user_id,
            target_table="entities",
            target_id=source_ent.id,
            previous_value={"canonical_name": source_ent.canonical_name, "merged_into_id": None},
            new_value={"canonical_name": target_ent.canonical_name, "merged_into_id": target_ent.id},
            reason=payload.reason or "Manual duplicate person merge",
        )
    )
    db.commit()
    db.refresh(target_ent)
    return EntityRead.model_validate(target_ent)


@router.get("/entities/{entity_id}", response_model=EntityDetailRead)
def get_entity_detail(
    entity_id: str,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> EntityDetailRead:
    """Fetch a complete profile for an Entity with temporal facts, relationships, and sources."""
    entity = db.get(Entity, entity_id)
    if not entity or entity.user_id != user_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Entity not found")

    facts = db.scalars(
        select(Fact)
        .where(
            Fact.user_id == user_id,
            Fact.epistemic_status.in_(("stated", "extracted")),
            Fact.subject_entity_id == entity_id,
        )
        .order_by(Fact.valid_from.asc())
    ).all()
    facts = [
        f
        for f in facts
        if (src := db.get(Source, f.source_id)) is not None
        and src.deleted_at is None
        and src.superseded_by_id is None
    ]

    rels = db.scalars(
        select(Relationship).where(
            Relationship.user_id == user_id,
            Relationship.valid_until.is_(None),
            Relationship.epistemic_status.in_(("stated", "extracted")),
            or_(Relationship.from_entity_id == entity_id, Relationship.to_entity_id == entity_id),
        )
    ).all()

    rel_entity_ids = {r.from_entity_id for r in rels} | {r.to_entity_id for r in rels}
    names_by_id = {
        e.id: e.canonical_name
        for e in db.scalars(select(Entity).where(Entity.id.in_(rel_entity_ids))).all()
    }

    events = db.scalars(
        select(Event).where(
            Event.user_id == user_id,
            Event.location_entity_id == entity_id,
        )
    ).all()

    unit_source_ids = set(
        db.scalars(
            select(MemoryUnit.source_id)
            .join(MemoryUnitEntity, MemoryUnitEntity.memory_unit_id == MemoryUnit.id)
            .where(MemoryUnitEntity.user_id == user_id, MemoryUnitEntity.entity_id == entity_id)
        ).all()
    )
    source_ids = (
        {f.source_id for f in facts}
        | {r.source_id for r in rels}
        | {ev.source_id for ev in events}
        | unit_source_ids
    )
    sources = (
        db.scalars(
            select(Source)
            .where(Source.id.in_(source_ids), Source.deleted_at.is_(None))
            .order_by(Source.recorded_at.desc())
        ).all()
        if source_ids
        else []
    )

    return EntityDetailRead(
        entity=EntityRead.model_validate(entity),
        facts=[FactRead.model_validate(f) for f in facts],
        relationships=[
            RelationshipRead(
                id=r.id,
                from_entity_id=r.from_entity_id,
                from_entity_name=names_by_id.get(r.from_entity_id, r.from_entity_id),
                to_entity_id=r.to_entity_id,
                to_entity_name=names_by_id.get(r.to_entity_id, r.to_entity_id),
                relation_type=r.relation_type,
                epistemic_status=r.epistemic_status,
                confidence=r.confidence,
                valid_from=r.valid_from,
                valid_until=r.valid_until,
                source_id=r.source_id,
            )
            for r in rels
        ],
        events=[EventRead.model_validate(ev) for ev in events],
        sources=[to_memory_read(s) for s in sources],
    )


@router.get("/disambiguations", response_model=list[DisambiguationRead])
def list_unresolved_disambiguations(
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> list[DisambiguationRead]:
    """List ambiguous entity mentions awaiting user confirmation."""
    rows = db.scalars(
        select(IdentityCandidate).where(
            IdentityCandidate.user_id == user_id,
            IdentityCandidate.status == "unresolved",
        )
    ).all()
    results: list[DisambiguationRead] = []
    for row in rows:
        candidates = db.scalars(
            select(Entity).where(Entity.id.in_(row.candidate_entity_ids or []))
        ).all()
        results.append(
            DisambiguationRead(
                id=row.id,
                mention_text=row.mention_text,
                entity_type=row.entity_type,
                provisional_entity_id=row.provisional_entity_id,
                candidates=[EntityRead.model_validate(c) for c in candidates],
                source_id=row.source_id,
                status=row.status,
            )
        )
    return results


@router.post("/disambiguations/{candidate_id}/resolve", response_model=DisambiguationRead)
def resolve_disambiguation(
    candidate_id: str,
    payload: DisambiguationResolveRequest,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> DisambiguationRead:
    """Resolve an ambiguous person mention by linking to an existing entity or confirming new."""
    cand = db.get(IdentityCandidate, candidate_id)
    if not cand or cand.user_id != user_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Candidate not found")

    provisional = db.get(Entity, cand.provisional_entity_id)
    if not provisional:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Provisional entity missing")

    if payload.action == "link_existing":
        if not payload.target_entity_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="target_entity_id is required when action is link_existing",
            )
        target = db.get(Entity, payload.target_entity_id)
        if not target or target.user_id != user_id:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Target entity not found")

        # Re-point facts and relationships from provisional entity to confirmed target
        for f in db.scalars(select(Fact).where(Fact.subject_entity_id == provisional.id)).all():
            f.subject_entity_id = target.id
        for f in db.scalars(select(Fact).where(Fact.object_entity_id == provisional.id)).all():
            f.object_entity_id = target.id
        for r in db.scalars(select(Relationship).where(Relationship.from_entity_id == provisional.id)).all():
            r.from_entity_id = target.id
        for r in db.scalars(select(Relationship).where(Relationship.to_entity_id == provisional.id)).all():
            r.to_entity_id = target.id
        for mue in db.scalars(select(MemoryUnitEntity).where(MemoryUnitEntity.entity_id == provisional.id)).all():
            exists = db.scalar(
                select(MemoryUnitEntity).where(
                    MemoryUnitEntity.memory_unit_id == mue.memory_unit_id,
                    MemoryUnitEntity.entity_id == target.id,
                )
            )
            if exists:
                db.delete(mue)
            else:
                mue.entity_id = target.id

        provisional.merged_into_id = target.id
        cand.status = "linked_existing"
        cand.resolved_entity_id = target.id
    else:
        provisional.canonical_name = cand.mention_text
        cand.status = "confirmed_new"
        cand.resolved_entity_id = provisional.id

    db.commit()
    candidates = db.scalars(select(Entity).where(Entity.id.in_(cand.candidate_entity_ids or []))).all()
    return DisambiguationRead(
        id=cand.id,
        mention_text=cand.mention_text,
        entity_type=cand.entity_type,
        provisional_entity_id=cand.provisional_entity_id,
        candidates=[EntityRead.model_validate(c) for c in candidates],
        source_id=cand.source_id,
        status=cand.status,
    )


@router.patch("/facts/{fact_id}", response_model=FactRead)
def correct_fact(
    fact_id: str,
    payload: FactCorrectionRequest,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> FactRead:
    """Correct an extracted fact while recording an immutable Correction audit log."""
    fact = db.get(Fact, fact_id)
    if not fact or fact.user_id != user_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Fact not found")

    previous = {
        "predicate": fact.predicate,
        "object_value": fact.object_value,
        "epistemic_status": fact.epistemic_status,
        "valid_from": fact.valid_from.isoformat(),
        "valid_until": fact.valid_until.isoformat() if fact.valid_until else None,
    }

    if payload.predicate is not None and payload.predicate.strip():
        fact.predicate = payload.predicate.strip().lower().replace(" ", "_")
    if payload.object_value is not None:
        fact.object_value = payload.object_value.strip()
    if payload.epistemic_status is not None:
        fact.epistemic_status = payload.epistemic_status
    if payload.valid_from is not None:
        fact.valid_from = payload.valid_from
    if payload.valid_until is not None:
        fact.valid_until = payload.valid_until

    person = db.get(Entity, fact.subject_entity_id)
    if person is not None and fact.object_value.strip():
        note_user_edit(db, user_id, person, fact.predicate, fact.object_value, fact=fact)

    new_val = {
        "predicate": fact.predicate,
        "object_value": fact.object_value,
        "epistemic_status": fact.epistemic_status,
        "valid_from": fact.valid_from.isoformat(),
        "valid_until": fact.valid_until.isoformat() if fact.valid_until else None,
    }

    db.add(
        Correction(
            id=str(uuid4()),
            user_id=user_id,
            target_table="facts",
            target_id=fact.id,
            previous_value=previous,
            new_value=new_val,
            reason=payload.reason,
        )
    )
    db.commit()
    db.refresh(fact)
    return FactRead.model_validate(fact)


@router.delete("/facts/{fact_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_fact(
    fact_id: str,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> None:
    """Delete an incorrect or unwanted fact from a profile."""
    fact = db.get(Fact, fact_id)
    if not fact or fact.user_id != user_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Fact not found")
    previous = {
        "predicate": fact.predicate,
        "object_value": fact.object_value,
        "epistemic_status": fact.epistemic_status,
    }
    fact.epistemic_status = "retracted"
    if fact.valid_until is None:
        fact.valid_until = datetime.now(timezone.utc)
    fact.invalid_at = fact.valid_until
    from app.services.graph_index import refresh_graph_links

    refresh_graph_links(db, user_id)
    db.add(
        Correction(
            id=str(uuid4()),
            user_id=user_id,
            target_table="facts",
            target_id=fact.id,
            previous_value=previous,
            new_value={"epistemic_status": "retracted"},
            reason="Deleted by user",
        )
    )
    db.commit()


@router.delete("/relationships/{rel_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_relationship(
    rel_id: str,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> None:
    """Delete an incorrect or unwanted relationship connection."""
    rel = db.get(Relationship, rel_id)
    if not rel or rel.user_id != user_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Relationship not found")
    previous_status = rel.epistemic_status
    rel.epistemic_status = "retracted"
    if rel.valid_until is None:
        rel.valid_until = datetime.now(timezone.utc)
    rel.invalid_at = rel.valid_until
    db.add(
        Correction(
            id=str(uuid4()),
            user_id=user_id,
            target_table="relationships",
            target_id=rel.id,
            previous_value={"relation_type": rel.relation_type, "epistemic_status": previous_status},
            new_value={"epistemic_status": "retracted"},
            reason="Deleted by user",
        )
    )
    db.commit()


@router.get("/timeline", response_model=MemoryListResponse)
def get_timeline(
    year: int | None = Query(default=None, ge=1900, le=2200),
    month: int | None = Query(default=None, ge=1, le=12),
    date_mode: str = Query(default="recorded", pattern="^(recorded|event)$"),
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> MemoryListResponse:
    """Browse memories chronologically by recorded date or extracted event date."""
    if date_mode == "event" and year is not None:
        start = datetime(year, month or 1, 1, tzinfo=timezone.utc)
        end = (
            datetime(year + (1 if (month or 12) == 12 else 0), 1 if (month or 12) == 12 else (month or 12) + 1, 1, tzinfo=timezone.utc)
        )
        unit_source_ids = db.scalars(
            select(MemoryUnit.source_id).where(
                MemoryUnit.user_id == user_id,
                MemoryUnit.event_time_start >= start,
                MemoryUnit.event_time_start < end,
            )
        ).all()
        rows = (
            db.scalars(
                select(Source)
                .where(Source.id.in_(set(unit_source_ids)), Source.deleted_at.is_(None))
                .order_by(Source.recorded_at.desc())
            ).all()
            if unit_source_ids
            else []
        )
        return MemoryListResponse(items=[to_memory_read(r) for r in rows], total=len(rows))

    filters = [Source.user_id == user_id, Source.deleted_at.is_(None)]
    if year is not None:
        start = datetime(year, month or 1, 1, tzinfo=timezone.utc)
        end = (
            datetime(year + (1 if (month or 12) == 12 else 0), 1 if (month or 12) == 12 else (month or 12) + 1, 1, tzinfo=timezone.utc)
        )
        filters.extend([Source.recorded_at >= start, Source.recorded_at < end])

    rows = db.scalars(select(Source).where(*filters).order_by(Source.recorded_at.desc())).all()
    return MemoryListResponse(items=[to_memory_read(r) for r in rows], total=len(rows))


@router.post("/consolidate", response_model=list[InterpretationRead])
def run_memory_consolidation(
    min_sources: int = Query(default=2, ge=2, le=20),
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> list[InterpretationRead]:
    """Run deterministic multi-source consolidation across acquaintances, habits, and self-evolution."""
    items = consolidate_user_memories(db, user_id, min_sources=min_sources)
    return [InterpretationRead.model_validate(i) for i in items]


@router.get("/interpretations", response_model=list[InterpretationRead])
def list_interpretations(
    category: str | None = Query(default=None),
    epistemic_status: str | None = Query(default=None),
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> list[InterpretationRead]:
    """List consolidated patterns and self-evolution observations."""
    filters = [
        Interpretation.user_id == user_id,
        Interpretation.epistemic_status != "dismissed",
    ]
    if category:
        filters.append(Interpretation.category == category)
    if epistemic_status:
        filters.append(Interpretation.epistemic_status == epistemic_status)

    rows = db.scalars(
        select(Interpretation).where(*filters).order_by(Interpretation.last_observed_at.desc())
    ).all()
    return [InterpretationRead.model_validate(r) for r in rows]


@router.post("/interpretations/{interpretation_id}/review", response_model=InterpretationRead)
def review_interpretation(
    interpretation_id: str,
    payload: InterpretationReviewRequest,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> InterpretationRead:
    """Confirm or dismiss a consolidated observation."""
    interp = db.get(Interpretation, interpretation_id)
    if not interp or interp.user_id != user_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Interpretation not found")

    interp.epistemic_status = "confirmed" if payload.action == "confirm" else "dismissed"
    interp.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(interp)
    return InterpretationRead.model_validate(interp)


@router.get("/memories/{source_id}/related", response_model=list[RelatedMemoryRead])
def get_related_memories(
    source_id: str,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> list[RelatedMemoryRead]:
    """Return A-Mem cross-memory associative links connecting a memory across time."""
    unit_ids = db.scalars(
        select(MemoryUnit.id).where(
            MemoryUnit.user_id == user_id,
            MemoryUnit.source_id == source_id,
        )
    ).all()
    if not unit_ids:
        return []

    links = db.scalars(
        select(MemoryLink)
        .where(
            MemoryLink.user_id == user_id,
            or_(
                MemoryLink.from_unit_id.in_(unit_ids),
                MemoryLink.to_unit_id.in_(unit_ids),
            ),
        )
        .order_by(MemoryLink.weight.desc())
    ).all()

    unit_id_set = set(unit_ids)
    related_by_source: dict[str, RelatedMemoryRead] = {}
    for link in links:
        other_uid = link.to_unit_id if link.from_unit_id in unit_id_set else link.from_unit_id
        other_unit = db.get(MemoryUnit, other_uid)
        if not other_unit or other_unit.source_id == source_id:
            continue
        other_src = db.get(Source, other_unit.source_id)
        if not other_src or other_src.deleted_at is not None:
            continue
        if other_src.id not in related_by_source:
            related_by_source[other_src.id] = RelatedMemoryRead(
                source=to_memory_read(other_src),
                link_type=link.link_type,
                weight=link.weight,
                reason=link.reason,
                connection_reason=link.connection_reason or link.reason,
                hop_path=[source_id, other_src.id],
            )

    return list(related_by_source.values())


@router.get("/emotions/tally", response_model=EmotionTallyResponse)
def get_emotion_tally(
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> EmotionTallyResponse:
    """Return the archive tally of Plutchik emotions, tagging any memory that still has none."""
    from app.services.emotions import backfill_emotion_tags, tally_emotion_tags

    backfill_emotion_tags(db, user_id)
    sources = db.scalars(
        select(Source).where(
            Source.user_id == user_id,
            Source.deleted_at.is_(None),
            Source.superseded_by_id.is_(None),
            Source.source_type != "chat",
        )
    ).all()
    return EmotionTallyResponse(**tally_emotion_tags(list(sources)))


@router.get("/self-profile")
def get_self_profile(
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> dict:
    """Return the user's evolving Self-Knowledge Graph: growth, likes, dislikes, habits, possessions."""
    uid = user_id
    self_ent = db.scalar(select(Entity).where(Entity.user_id == uid, Entity.is_self.is_(True)))

    development: list[dict] = []
    personality: list[str] = []
    likes: list[str] = []
    dislikes: list[str] = []
    habits: list[str] = []
    possessions: list[dict] = []

    if self_ent is not None:
        self_facts = db.scalars(
            select(Fact)
            .where(
                Fact.user_id == uid,
                Fact.subject_entity_id == self_ent.id,
                Fact.epistemic_status.in_(("stated", "extracted")),
            )
            .order_by(Fact.valid_from.desc())
        ).all()

        for f in self_facts:
            if f.valid_until is not None:
                continue
            proof = db.get(Source, f.source_id)
            if proof is None or proof.deleted_at is not None or proof.superseded_by_id is not None:
                continue
            pred = f.predicate.lower()
            if pred in {"like", "likes", "dislike", "dislikes"} or pred.startswith(("dislikes_", "likes_")):
                proof = db.get(Source, f.source_id)
                record = (proof.raw_text or proof.transcript_text or "") if proof else ""
                if not fully_supported(f.object_value, record):
                    continue
            if pred in {
                "personality_trait",
                "has_trait",
                "trait",
                "personality",
                "character",
                "describes_self_as",
            }:
                val = f.object_value.strip()
                if val and val.lower() not in {p.lower() for p in personality}:
                    personality.append(val)
            elif (
                pred in {"like", "likes", "interest", "interest_in", "enjoys", "loves", "favorite", "preference", "likes_to"}
                or pred.startswith(("favorite_", "favourite_"))
            ):
                val_low = f.object_value.strip().lower()
                is_abstract = any(
                    kw in val_low
                    for kw in (
                        "mcp server", "subscription", "monetization", "startup",
                        "building an app", "building a ", "second app", "motivation", "advice", "career",
                    )
                )
                if (
                    not is_abstract
                    and f.object_value not in likes
                    and val_low not in {"her", "him", "them", "it", "she", "he", "they"}
                ):
                    likes.append(f.object_value)
            elif pred in {"dislike", "dislikes"} or pred.startswith("dislikes_"):
                val_low = f.object_value.strip().lower()
                is_abstract = any(kw in val_low for kw in ("motivation", "feeling", "attitude"))
                if not is_abstract and f.object_value not in dislikes:
                    dislikes.append(f.object_value)
            elif pred in {"habit", "routine"}:
                if f.object_value not in habits:
                    habits.append(f.object_value)
            elif pred in {"owns", "own", "possession", "has_possession", "lent_to", "lent", "bought"}:
                possessions.append({"item": f.object_value, "note": pred.replace("_", " ")})
            elif "timeframe" not in pred and any(
                k in pred
                for k in (
                    "goal", "ambition", "aspiration", "dream", "career", "preparing_for", "building_app",
                )
            ):
                val_low = f.object_value.strip().lower()
                # Skip trivial/transient moods or choppy prepositional fragments ("from second app", "avoid being bored")
                trivial_phrases = (
                    "bored", "homework", "chores", "sleep", "eat", "lunch", "dinner", "breakfast",
                )
                if (
                    f.valid_until is not None
                    or len(val_low) < 5
                    or val_low.startswith(("from ", "to ", "at ", "in "))
                    or any(tp in val_low for tp in trivial_phrases)
                ):
                    continue
                is_long_term = any(
                    k in pred for k in ("ambition", "long_term", "dream", "aspiration", "career")
                ) or any(k in val_low for k in ("company", "wealthy", "startup", "business", "years"))
                label = "Long-Term Goal" if is_long_term else "Current Goal"
                display_val = f.object_value.strip()
                if "building_app" in pred and not val_low.startswith("build"):
                    display_val = f"Building {display_val}"
                elif "preparing_for" in pred and not val_low.startswith("prepar"):
                    display_val = f"Preparing for {display_val}"
                if display_val:
                    display_val = display_val[0].upper() + display_val[1:]
                if not any(d["value"].lower() == display_val.lower() for d in development):
                    development.append(
                        {
                            "id": f.id,
                            "label": label,
                            "value": display_val,
                            "since": f.valid_from.date().isoformat(),
                            "is_current": f.valid_until is None,
                        }
                    )

    # Also include object/book entities ONLY when SELF has an explicit ownership/lending relationship
    if self_ent is not None:
        owned_rels = db.scalars(
            select(Relationship).where(
                Relationship.user_id == uid,
                Relationship.from_entity_id == self_ent.id,
                Relationship.valid_until.is_(None),
                Relationship.epistemic_status.in_(("stated", "extracted")),
                Relationship.relation_type.in_(["owns", "lent", "lent_to", "has", "bought"]),
            )
        ).all()
        seen_items = {p["item"].lower() for p in possessions}
        for rel in owned_rels:
            obj = db.get(Entity, rel.to_entity_id)
            if obj and obj.merged_into_id is None and obj.canonical_name.lower() not in seen_items:
                possessions.append({"item": obj.canonical_name, "note": rel.relation_type.replace("_", " ")})
                seen_items.add(obj.canonical_name.lower())

    # Include consolidated self_evolution & recurring_habit interpretations
    interps = db.scalars(
        select(Interpretation).where(
            Interpretation.user_id == uid,
            Interpretation.epistemic_status != "dismissed",
        )
    ).all()
    for interp in interps:
        if interp.category == "self_evolution":
            development.insert(
                0,
                {
                    "id": interp.id,
                    "label": interp.title,
                    "value": interp.summary,
                    "since": interp.last_observed_at.date().isoformat(),
                    "is_current": True,
                },
            )
        elif interp.category == "recurring_habit" and interp.title not in habits:
            habits.append(interp.title.replace("Recurring habit: ", ""))

    family: list[dict] = []
    portrait: list[dict] = []
    if self_ent is not None:
        active_self = [
            fact
            for fact in self_facts
            if fact.valid_until is None and fact.epistemic_status in {"stated", "extracted"}
        ]
        note_ids = {fact.source_id for fact in active_self}
        family_rels = db.scalars(
            select(Relationship).where(
                Relationship.user_id == uid,
                Relationship.valid_until.is_(None),
                Relationship.epistemic_status.in_(("stated", "extracted")),
                or_(
                    Relationship.from_entity_id == self_ent.id,
                    Relationship.to_entity_id == self_ent.id,
                ),
            )
        ).all()
        link_rows: list[tuple[str, str, str]] = []
        for rel in family_rels:
            other_id = rel.to_entity_id if rel.from_entity_id == self_ent.id else rel.from_entity_id
            other = db.get(Entity, other_id)
            source = db.get(Source, rel.source_id)
            if other is None or source is None or source.deleted_at is not None:
                continue
            note_ids.add(rel.source_id)
            link_rows.append(
                (
                    rel.relation_type,
                    other.canonical_name,
                    source.raw_text or source.transcript_text or "",
                )
            )
        family = [{"role": role, "name": name} for role, name in family_lines(link_rows)]
        dated_notes: list[tuple[str, str]] = []
        source_by_id: dict[str, Source] = {}
        if note_ids:
            for source in db.scalars(
                select(Source).where(Source.id.in_(note_ids)).order_by(Source.recorded_at.asc())
            ).all():
                text = (source.raw_text or source.transcript_text or "").strip()
                if not text:
                    continue
                source_by_id[source.id] = source
                dated_notes.append((source.recorded_at.isoformat(), text))
        fact_rows = []
        for fact in active_self:
            source = source_by_id.get(fact.source_id)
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
        portrait = [
            {"label": label, "value": value}
            for label, value in self_portrait_lines(dated_notes, fact_rows)
        ]
        portrait.sort(key=lambda row: {"Now": 0, "Preparing": 1, "Learning": 2, "Ahead": 3}.get(row["label"], 9))

    return {
        "personality": personality[:6],
        "development": development[:6],
        "likes": likes[:10],
        "dislikes": dislikes[:10],
        "habits": habits[:10],
        "possessions": possessions[:12],
        "family": family,
        "portrait": portrait,
    }


@router.get("/memories/{source_id}/knowledge")
def get_memory_extracted_knowledge(
    source_id: str,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> dict:
    """Return extracted facts, relationships, events, and unresolved disambiguations for a Source."""
    uid = user_id
    facts = db.scalars(
        select(Fact).where(
            Fact.user_id == uid,
            Fact.source_id == source_id,
            Fact.epistemic_status != "retracted",
        )
    ).all()
    rels = db.scalars(
        select(Relationship).where(Relationship.user_id == uid, Relationship.source_id == source_id)
    ).all()
    rel_ids = {r.from_entity_id for r in rels} | {r.to_entity_id for r in rels}
    names = (
        {e.id: e.canonical_name for e in db.scalars(select(Entity).where(Entity.id.in_(rel_ids))).all()}
        if rel_ids
        else {}
    )
    events = db.scalars(
        select(Event).where(Event.user_id == uid, Event.source_id == source_id)
    ).all()
    cands = db.scalars(
        select(IdentityCandidate).where(
            IdentityCandidate.user_id == uid,
            IdentityCandidate.source_id == source_id,
            IdentityCandidate.status == "unresolved",
        )
    ).all()
    disambiguations = []
    for c in cands:
        cand_entities = db.scalars(
            select(Entity).where(Entity.id.in_(c.candidate_entity_ids or []))
        ).all()
        disambiguations.append(
            DisambiguationRead(
                id=c.id,
                mention_text=c.mention_text,
                entity_type=c.entity_type,
                provisional_entity_id=c.provisional_entity_id,
                candidates=[EntityRead.model_validate(ce) for ce in cand_entities],
                source_id=c.source_id,
                status=c.status,
            ).model_dump(mode="json")
        )

    return {
        "facts": [FactRead.model_validate(f).model_dump(mode="json") for f in facts],
        "relationships": [
            RelationshipRead(
                id=r.id,
                from_entity_id=r.from_entity_id,
                from_entity_name=names.get(r.from_entity_id, r.from_entity_id),
                to_entity_id=r.to_entity_id,
                to_entity_name=names.get(r.to_entity_id, r.to_entity_id),
                relation_type=r.relation_type,
                epistemic_status=r.epistemic_status,
                confidence=r.confidence,
                valid_from=r.valid_from,
                valid_until=r.valid_until,
                source_id=r.source_id,
            ).model_dump(mode="json")
            for r in rels
        ],
        "events": [EventRead.model_validate(ev).model_dump(mode="json") for ev in events],
        "disambiguations": disambiguations,
    }


@router.get("/export")
def export_portable_archive(
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> dict:
    """Export the user's complete personal memory archive as portable JSON."""
    uid = user_id
    sources = db.scalars(
        select(Source).where(Source.user_id == uid, Source.deleted_at.is_(None)).order_by(Source.recorded_at.asc())
    ).all()
    units = db.scalars(select(MemoryUnit).where(MemoryUnit.user_id == uid)).all()
    entities = db.scalars(select(Entity).where(Entity.user_id == uid)).all()
    facts = db.scalars(select(Fact).where(Fact.user_id == uid)).all()
    rels = db.scalars(select(Relationship).where(Relationship.user_id == uid)).all()
    events = db.scalars(select(Event).where(Event.user_id == uid)).all()
    interps = db.scalars(select(Interpretation).where(Interpretation.user_id == uid)).all()
    links = db.scalars(select(MemoryLink).where(MemoryLink.user_id == uid)).all()
    corrections = db.scalars(select(Correction).where(Correction.user_id == uid)).all()

    return {
        "format_version": "1.0",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "sources": [to_memory_read(s).model_dump(mode="json") for s in sources],
        "memory_units": [
            {
                "id": u.id,
                "source_id": u.source_id,
                "unit_index": u.unit_index,
                "content_text": u.content_text,
                "knowledge_domain": u.knowledge_domain,
                "importance_score": u.importance_score,
                "memory_tier": u.memory_tier,
                "event_time_start": u.event_time_start.isoformat() if u.event_time_start else None,
                "time_precision": u.time_precision,
            }
            for u in units
        ],
        "entities": [EntityRead.model_validate(e).model_dump(mode="json") for e in entities],
        "facts": [FactRead.model_validate(f).model_dump(mode="json") for f in facts],
        "relationships": [
            {
                "id": r.id,
                "from_entity_id": r.from_entity_id,
                "to_entity_id": r.to_entity_id,
                "relation_type": r.relation_type,
                "epistemic_status": r.epistemic_status,
                "valid_from": r.valid_from.isoformat(),
                "valid_until": r.valid_until.isoformat() if r.valid_until else None,
                "source_id": r.source_id,
            }
            for r in rels
        ],
        "events": [EventRead.model_validate(ev).model_dump(mode="json") for ev in events],
        "interpretations": [InterpretationRead.model_validate(i).model_dump(mode="json") for i in interps],
        "memory_links": [
            {
                "id": l.id,
                "from_unit_id": l.from_unit_id,
                "to_unit_id": l.to_unit_id,
                "link_type": l.link_type,
                "weight": l.weight,
                "reason": l.reason,
            }
            for l in links
        ],
        "corrections": [
            {
                "id": c.id,
                "target_table": c.target_table,
                "target_id": c.target_id,
                "previous_value": c.previous_value,
                "new_value": c.new_value,
                "reason": c.reason,
                "created_at": c.created_at.isoformat(),
            }
            for c in corrections
        ],
    }


@router.get("/reminders", response_model=list[ReminderRead])
def list_reminders(
    status_filter: str | None = Query(default=None, alias="status"),
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> list[ReminderRead]:
    """List extracted reminders for the authenticated user."""
    filters = [Reminder.user_id == user_id]
    if status_filter:
        filters.append(Reminder.status == status_filter)
    rows = db.scalars(select(Reminder).where(*filters).order_by(Reminder.created_at.desc())).all()
    return [ReminderRead.model_validate(r) for r in rows]


@router.patch("/reminders/{reminder_id}", response_model=ReminderRead)
def update_reminder(
    reminder_id: str,
    payload: ReminderUpdateRequest,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> ReminderRead:
    """Mark a reminder as done, pending, or dismissed."""
    rem = db.get(Reminder, reminder_id)
    if not rem or rem.user_id != user_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Reminder not found")
    rem.status = payload.status
    db.commit()
    db.refresh(rem)
    return ReminderRead.model_validate(rem)


@router.post("/deep-cleanup")
def run_deep_cleanup(
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> dict[str, int]:
    """Run deep knowledge-graph cleanup, deduplication, and associative linking."""
    from app.services.consolidation import deep_cleanup_user_knowledge

    return deep_cleanup_user_knowledge(db, user_id)


@router.get("/entities/{entity_id}/neighborhood", response_model=NeighborhoodRead)
def get_entity_neighborhood(
    entity_id: str,
    hops: int = Query(default=2, ge=1, le=3),
    include_historical: bool = Query(default=False),
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> NeighborhoodRead:
    """Walk 2-3 hops from an entity and return the corridor with link reasons."""
    from app.services.palace import _walk
    from app.services.lifecycle import visible_source_ids

    entity = db.get(Entity, entity_id)
    if not entity or entity.user_id != user_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Entity not found")
    visible = visible_source_ids(db, user_id)
    node_ids, facts, rels = _walk(
        db,
        user_id,
        [entity_id],
        hops=hops,
        include_historical=include_historical,
        visible=visible,
    )
    nodes = []
    for nid in node_ids:
        node = db.get(Entity, nid)
        if node is None:
            continue
        nodes.append(
            NeighborhoodNode(
                id=node.id,
                canonical_name=node.canonical_name,
                entity_type=node.entity_type,
                room=node.room or "Personal",
                hop=0 if node.id == entity_id else 1,
            )
        )
    edges = [
        NeighborhoodEdge(
            id=fact.id,
            kind="fact",
            source_id=fact.subject_entity_id,
            target_id=fact.object_entity_id or fact.subject_entity_id,
            relation_type=fact.predicate,
            reason=fact.reason or fact.object_value,
            strength=float(fact.strength or 1.0),
            valid_from=fact.valid_from,
            invalid_at=fact.invalid_at or fact.valid_until,
            episode_id=fact.source_id,
        )
        for fact in facts
    ]
    edges.extend(
        NeighborhoodEdge(
            id=rel.id,
            kind="relationship",
            source_id=rel.from_entity_id,
            target_id=rel.to_entity_id,
            relation_type=rel.relation_type,
            reason=rel.reason,
            strength=float(rel.strength or 1.0),
            valid_from=rel.valid_from,
            invalid_at=rel.invalid_at or rel.valid_until,
            episode_id=rel.source_id,
        )
        for rel in rels
    )
    return NeighborhoodRead(entity=EntityRead.model_validate(entity), nodes=nodes, edges=edges)


@router.get("/edges/{edge_id}", response_model=EdgeInspectRead)
def inspect_edge(
    edge_id: str,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> EdgeInspectRead:
    """Explain why a fact, relationship, or memory link exists."""
    fact = db.get(Fact, edge_id)
    if fact and fact.user_id == user_id:
        subj = db.get(Entity, fact.subject_entity_id)
        obj = db.get(Entity, fact.object_entity_id) if fact.object_entity_id else None
        src = db.get(Source, fact.source_id)
        excerpt = None
        if src:
            excerpt = (src.original_text or src.raw_text or src.transcript_text or "")[:280]
        return EdgeInspectRead(
            id=fact.id,
            kind="fact",
            relation_type=fact.predicate,
            reason=fact.reason,
            strength=float(fact.strength or 1.0),
            confidence=fact.confidence,
            valid_from=fact.valid_from,
            invalid_at=fact.invalid_at or fact.valid_until,
            episode_id=fact.source_id,
            source_excerpt=excerpt,
            from_name=subj.canonical_name if subj else None,
            to_name=obj.canonical_name if obj else fact.object_value,
        )
    rel = db.get(Relationship, edge_id)
    if rel and rel.user_id == user_id:
        frm = db.get(Entity, rel.from_entity_id)
        to = db.get(Entity, rel.to_entity_id)
        src = db.get(Source, rel.source_id)
        excerpt = None
        if src:
            excerpt = (src.original_text or src.raw_text or src.transcript_text or "")[:280]
        return EdgeInspectRead(
            id=rel.id,
            kind="relationship",
            relation_type=rel.relation_type,
            reason=rel.reason,
            strength=float(rel.strength or 1.0),
            confidence=rel.confidence,
            valid_from=rel.valid_from,
            invalid_at=rel.invalid_at or rel.valid_until,
            episode_id=rel.source_id,
            source_excerpt=excerpt,
            from_name=frm.canonical_name if frm else None,
            to_name=to.canonical_name if to else None,
        )
    link = db.get(MemoryLink, edge_id)
    if link and link.user_id == user_id:
        return EdgeInspectRead(
            id=link.id,
            kind="memory_link",
            relation_type=link.link_type,
            reason=link.reason,
            connection_reason=link.connection_reason or link.reason,
            strength=float(link.weight or 0.5),
            from_name=link.from_unit_id,
            to_name=link.to_unit_id,
        )
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Edge not found")
