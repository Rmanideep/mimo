"""Core SQLAlchemy models for Memory Palace (Sources + Temporal Knowledge Graph)."""

from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _uuid_str() -> str:
    return str(uuid4())


class User(Base):
    """Account owner for a personal memory archive."""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    email: Mapped[str | None] = mapped_column(String(255), unique=True, nullable=True)
    phone_number: Mapped[str | None] = mapped_column(String(32), unique=True, nullable=True)
    auth_provider: Mapped[str] = mapped_column(String(24), default="local", nullable=False)
    display_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    gender: Mapped[str | None] = mapped_column(String(32), nullable=True)
    date_of_birth: Mapped[str | None] = mapped_column(String(16), nullable=True)  # YYYY-MM-DD
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    settings_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)

    sources: Mapped[list["Source"]] = relationship(back_populates="user", cascade="all, delete-orphan")


class Source(Base):
    """Immutable original capture record (voice recording, raw text, photo, document)."""

    __tablename__ = "sources"
    __table_args__ = (UniqueConstraint("user_id", "client_id", name="uq_sources_user_client_id"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True)
    client_id: Mapped[str] = mapped_column(String(64), nullable=False)
    source_type: Mapped[str] = mapped_column(String(24), nullable=False)  # voice | text | photo | document | chat
    title: Mapped[str | None] = mapped_column(String(255), nullable=True)
    storage_uri: Mapped[str | None] = mapped_column(Text, nullable=True)
    mime_type: Mapped[str | None] = mapped_column(String(128), nullable=True)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    original_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    raw_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    transcript_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    supersedes_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("sources.id"), nullable=True, index=True)
    superseded_by_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    transcript_segments: Mapped[list | None] = mapped_column(JSON, nullable=True)
    content_hash: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True, nullable=False)
    captured_timezone: Mapped[str | None] = mapped_column(String(64), nullable=True)
    captured_place_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    captured_latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    captured_longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    capture_device: Mapped[str] = mapped_column(
        String(32), default="phone", nullable=False
    )  # phone | watch | ring | glasses | desktop | web
    session_group_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    processing_status: Mapped[str] = mapped_column(
        String(32), default="pending", index=True, nullable=False
    )  # pending | transcribing | transcribed | extracting | extracted | failed
    processing_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    emotion_tags: Mapped[list | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, index=True, nullable=False
    )
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    user: Mapped["User"] = relationship(back_populates="sources")
    processing_runs: Mapped[list["ProcessingRun"]] = relationship(
        back_populates="source", cascade="all, delete-orphan"
    )
    memory_units: Mapped[list["MemoryUnit"]] = relationship(
        back_populates="source", cascade="all, delete-orphan"
    )


class MemoryUnit(Base):
    """Atomic, embeddable semantic segment extracted from a Source."""

    __tablename__ = "memory_units"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True)
    source_id: Mapped[str] = mapped_column(String(36), ForeignKey("sources.id", ondelete="CASCADE"), index=True)
    unit_index: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    content_text: Mapped[str] = mapped_column(Text, nullable=False)
    knowledge_domain: Mapped[str] = mapped_column(
        String(32), default="mixed", nullable=False
    )  # self | people | knowledge_experience | mixed
    event_time_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    event_time_end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    time_precision: Mapped[str] = mapped_column(
        String(24), default="exact", nullable=False
    )  # exact | day | week | month | year | vague | future_plan
    raw_time_phrase: Mapped[str | None] = mapped_column(String(128), nullable=True)
    importance_score: Mapped[float] = mapped_column(Float, default=0.5, nullable=False)
    retention_strength: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    memory_tier: Mapped[str] = mapped_column(
        String(24), default="active", index=True, nullable=False
    )  # active | warm | cold_archive
    access_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    last_accessed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    embedding: Mapped[list | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    source: Mapped["Source"] = relationship(back_populates="memory_units")


class Entity(Base):
    """Unified graph node (person, place, organization, skill, book, object, goal, concept)."""

    __tablename__ = "entities"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True)
    entity_type: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    canonical_name: Mapped[str] = mapped_column(String(255), index=True, nullable=False)
    aliases: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    is_named: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    is_self: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    avatar_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    merged_into_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("entities.id"), nullable=True)
    embedding: Mapped[list | None] = mapped_column(JSON, nullable=True)
    room: Mapped[str] = mapped_column(String(32), default="Personal", index=True, nullable=False)
    strength: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    mention_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class Fact(Base):
    """Bitemporal claim or attribute about an Entity (including SELF)."""

    __tablename__ = "facts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True)
    subject_entity_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("entities.id", ondelete="CASCADE"), index=True
    )
    predicate: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    object_value: Mapped[str] = mapped_column(Text, nullable=False)
    object_entity_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("entities.id", ondelete="SET NULL"), nullable=True
    )
    epistemic_status: Mapped[str] = mapped_column(
        String(24), default="stated", nullable=False
    )  # stated | extracted | inferred | uncertain | retracted
    confidence: Mapped[float] = mapped_column(Float, default=0.9, nullable=False)
    valid_from: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    valid_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    invalid_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    strength: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    source_id: Mapped[str] = mapped_column(String(36), ForeignKey("sources.id", ondelete="CASCADE"), index=True)
    memory_unit_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("memory_units.id", ondelete="CASCADE"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class Relationship(Base):
    """Typed, temporal edge connecting two Entities across knowledge domains."""

    __tablename__ = "relationships"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True)
    from_entity_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("entities.id", ondelete="CASCADE"), index=True
    )
    to_entity_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("entities.id", ondelete="CASCADE"), index=True
    )
    relation_type: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    epistemic_status: Mapped[str] = mapped_column(String(24), default="stated", nullable=False)
    confidence: Mapped[float] = mapped_column(Float, default=0.9, nullable=False)
    valid_from: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    valid_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    invalid_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    strength: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    source_id: Mapped[str] = mapped_column(String(36), ForeignKey("sources.id", ondelete="CASCADE"), index=True)
    memory_unit_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("memory_units.id", ondelete="CASCADE"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class Event(Base):
    """Dated occurrence or future intention/plan linked to a Source."""

    __tablename__ = "events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    event_type: Mapped[str] = mapped_column(
        String(32), default="experience", nullable=False
    )  # meeting | trip | tournament | milestone | reflection | intention | experience
    status: Mapped[str] = mapped_column(
        String(24), default="occurred", nullable=False
    )  # occurred | planned | cancelled | uncertain
    occurred_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True, index=True)
    occurred_end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    time_precision: Mapped[str] = mapped_column(String(24), default="exact", nullable=False)
    location_entity_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("entities.id", ondelete="SET NULL"), nullable=True
    )
    source_id: Mapped[str] = mapped_column(String(36), ForeignKey("sources.id", ondelete="CASCADE"), index=True)
    memory_unit_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("memory_units.id", ondelete="CASCADE"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class IdentityCandidate(Base):
    """Disambiguation queue entry when an entity mention matches multiple existing entities."""

    __tablename__ = "identity_candidates"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True)
    mention_text: Mapped[str] = mapped_column(String(255), nullable=False)
    entity_type: Mapped[str] = mapped_column(String(32), nullable=False)
    candidate_entity_ids: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    provisional_entity_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("entities.id", ondelete="CASCADE"), nullable=False
    )
    source_id: Mapped[str] = mapped_column(String(36), ForeignKey("sources.id", ondelete="CASCADE"), index=True)
    memory_unit_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("memory_units.id", ondelete="CASCADE"), nullable=True
    )
    status: Mapped[str] = mapped_column(
        String(24), default="unresolved", index=True, nullable=False
    )  # unresolved | linked_existing | confirmed_new
    resolved_entity_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class Correction(Base):
    """Immutable audit log of user corrections to extracted facts, events, or identities."""

    __tablename__ = "corrections"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True)
    target_table: Mapped[str] = mapped_column(String(64), nullable=False)
    target_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    previous_value: Mapped[dict] = mapped_column(JSON, nullable=False)
    new_value: Mapped[dict] = mapped_column(JSON, nullable=False)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class ProcessingRun(Base):
    """Audit log of every AI/ASR processing attempt on a Source."""

    __tablename__ = "processing_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    source_id: Mapped[str] = mapped_column(String(36), ForeignKey("sources.id", ondelete="CASCADE"), index=True)
    stage: Mapped[str] = mapped_column(String(32), nullable=False)  # transcribe | extract | embed
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False)  # succeeded | failed | skipped
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    source: Mapped["Source"] = relationship(back_populates="processing_runs")


class Interpretation(Base):
    """Deterministically consolidated multi-source pattern or self-evolution record."""

    __tablename__ = "interpretations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True)
    category: Mapped[str] = mapped_column(
        String(48), index=True, nullable=False
    )  # acquaintance_growth | place_pattern | recurring_habit | preference | self_evolution
    pattern_key: Mapped[str] = mapped_column(String(255), index=True, nullable=False)
    subject_entity_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("entities.id", ondelete="CASCADE"), nullable=True
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    epistemic_status: Mapped[str] = mapped_column(
        String(24), default="observed", nullable=False
    )  # observed | confirmed | dismissed
    evidence_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    supporting_source_ids: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    first_observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class MemoryUnitEntity(Base):
    """HippoRAG 2 bipartite edge connecting a MemoryUnit passage node to an Entity node."""

    __tablename__ = "memory_unit_entities"
    __table_args__ = (
        UniqueConstraint("memory_unit_id", "entity_id", name="uq_memory_unit_entity"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True)
    memory_unit_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("memory_units.id", ondelete="CASCADE"), index=True
    )
    entity_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("entities.id", ondelete="CASCADE"), index=True
    )
    role: Mapped[str] = mapped_column(String(32), default="mentioned", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class MemoryLink(Base):
    """A-Mem Zettelkasten associative edge linking two related MemoryUnits across time."""

    __tablename__ = "memory_links"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True)
    from_unit_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("memory_units.id", ondelete="CASCADE"), index=True
    )
    to_unit_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("memory_units.id", ondelete="CASCADE"), index=True
    )
    link_type: Mapped[str] = mapped_column(
        String(32), default="shared_entity", nullable=False
    )  # shared_entity | semantic_neighbor | state_update | ASSOCIATED_WITH | EXTENDS
    weight: Mapped[float] = mapped_column(Float, default=0.5, nullable=False)
    reason: Mapped[str | None] = mapped_column(String(255), nullable=True)
    connection_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class CommunitySummary(Base):
    """High-level summary of a tightly connected entity cluster in one memory room."""

    __tablename__ = "community_summaries"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True)
    room: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    entity_ids: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    strength: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    valid_from: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    invalid_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class GraphLink(Base):
    """A keyword on a fact, linked to the memory it was taken from."""

    __tablename__ = "graph_links"
    __table_args__ = (
        UniqueConstraint("fact_id", "keyword", name="uq_graph_link_fact_keyword"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True)
    keyword: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    fact_id: Mapped[str] = mapped_column(String(36), ForeignKey("facts.id", ondelete="CASCADE"), index=True)
    entity_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("entities.id", ondelete="SET NULL"), nullable=True
    )
    source_id: Mapped[str] = mapped_column(String(36), ForeignKey("sources.id", ondelete="CASCADE"), index=True)
    memory_unit_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("memory_units.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class OtpChallenge(Base):
    """Persistent OTP verification challenge so login codes survive server restarts."""

    __tablename__ = "otp_challenges"

    identifier: Mapped[str] = mapped_column(String(255), primary_key=True)
    code: Mapped[str] = mapped_column(String(16), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class Reminder(Base):
    """Actionable reminder automatically extracted from 'remind me ...' notes or voice captures."""

    __tablename__ = "reminders"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True)
    source_id: Mapped[str] = mapped_column(String(36), ForeignKey("sources.id", ondelete="CASCADE"), index=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    raw_time_phrase: Mapped[str | None] = mapped_column(String(128), nullable=True)
    due_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str] = mapped_column(String(24), default="pending", index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
