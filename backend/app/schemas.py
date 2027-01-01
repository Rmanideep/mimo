"""Pydantic request and response schemas for Memory Palace API."""

from datetime import datetime, timezone
from typing import Annotated
from pydantic import AfterValidator, BaseModel, ConfigDict, Field


def _ensure_utc_dt(value: datetime) -> datetime:
    """Attach UTC tzinfo to naive SQLite datetimes so JSON always includes timezone."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


UTCDatetime = Annotated[datetime, AfterValidator(_ensure_utc_dt)]


class TextMemoryCreate(BaseModel):
    """Payload for capturing or syncing a text memory."""

    client_id: str = Field(..., min_length=1, max_length=64)
    raw_text: str = Field(..., min_length=1)
    title: str | None = Field(default=None, max_length=255)
    recorded_at: datetime | None = None
    captured_timezone: str | None = Field(default=None, max_length=64)
    captured_place_name: str | None = Field(default=None, max_length=255)
    captured_latitude: float | None = None
    captured_longitude: float | None = None
    capture_device: str = Field(default="phone", max_length=32)
    session_group_id: str | None = Field(default=None, max_length=64)


class TextMemoryUpdate(BaseModel):
    """Payload for updating a memory's title, text note, or voice transcript."""

    title: str | None = Field(default=None, max_length=255)
    raw_text: str | None = Field(default=None, min_length=1)
    transcript_text: str | None = Field(default=None, min_length=1)


class TranscriptSegment(BaseModel):
    """Timestamped segment produced by speech-to-text."""

    start: float
    end: float
    text: str


class ProcessingRunRead(BaseModel):
    """Read schema for pipeline processing runs."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    stage: str
    model_name: str
    status: str
    error_message: str | None = None
    duration_ms: int | None = None
    created_at: UTCDatetime


class EmotionTag(BaseModel):
    """One grounded feeling found inside a capture."""

    emotion: str
    excerpt: str
    experience: str = ""


class EmotionTallyResponse(BaseModel):
    """Counts of tagged experience emotions across the archive."""

    counts: dict[str, int]
    total: int
    distinct: int
    tagged_memories: int
    pending_memories: int


class MemoryRead(BaseModel):
    """Read schema for a captured Source memory."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    client_id: str
    source_type: str
    title: str | None = None
    mime_type: str | None = None
    duration_seconds: float | None = None
    original_text: str | None = None
    raw_text: str | None = None
    transcript_text: str | None = None
    supersedes_id: str | None = None
    transcript_segments: list[TranscriptSegment] | None = None
    has_audio: bool = False
    audio_url: str | None = None
    has_photo: bool = False
    photo_url: str | None = None
    content_hash: str
    recorded_at: UTCDatetime
    captured_timezone: str | None = None
    captured_place_name: str | None = None
    captured_latitude: float | None = None
    captured_longitude: float | None = None
    capture_device: str = "phone"
    session_group_id: str | None = None
    processing_status: str
    processing_error: str | None = None
    emotion_tags: list[EmotionTag] = Field(default_factory=list)
    created_at: UTCDatetime
    updated_at: UTCDatetime | None = None


class MemoryListResponse(BaseModel):
    """Paginated list of memories."""

    items: list[MemoryRead]
    total: int
    server_time: UTCDatetime | None = None


class SearchResponse(BaseModel):
    """Search results across raw text, transcripts, and titles."""

    query: str
    items: list[MemoryRead]
    total: int


# --- Knowledge Graph & Temporal Schemas (Milestones 2-4) ---


class EntityRead(BaseModel):
    """Knowledge graph node summary."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    entity_type: str
    canonical_name: str
    aliases: list[str]
    is_named: bool
    is_self: bool
    description: str | None = None
    avatar_url: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    room: str = "Personal"
    strength: float = 1.0
    mention_count: int = 0
    created_at: UTCDatetime


class EntityUpdateRequest(BaseModel):
    """Update an entity's name, nicknames/aliases, photo/avatar, description, or coordinates."""

    canonical_name: str | None = Field(default=None, min_length=1, max_length=160)
    aliases: list[str] | None = None
    description: str | None = None
    avatar_url: str | None = None
    latitude: float | None = None
    longitude: float | None = None


class EntityFactCreateRequest(BaseModel):
    """Manually add a fact/detail to an entity."""

    predicate: str = Field(..., min_length=1, max_length=64)
    object_value: str = Field(..., min_length=1, max_length=500)


class FactRead(BaseModel):
    """Bitemporal fact or self-knowledge claim."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    subject_entity_id: str
    predicate: str
    object_value: str
    object_entity_id: str | None = None
    epistemic_status: str
    confidence: float
    valid_from: UTCDatetime
    valid_until: UTCDatetime | None = None
    invalid_at: UTCDatetime | None = None
    strength: float = 1.0
    reason: str | None = None
    source_id: str
    memory_unit_id: str | None = None


class RelationshipRead(BaseModel):
    """Typed graph edge with entity names."""

    id: str
    from_entity_id: str
    from_entity_name: str
    to_entity_id: str
    to_entity_name: str
    relation_type: str
    epistemic_status: str
    confidence: float
    valid_from: UTCDatetime
    valid_until: UTCDatetime | None = None
    invalid_at: UTCDatetime | None = None
    strength: float = 1.0
    reason: str | None = None
    source_id: str


class EventRead(BaseModel):
    """Dated event or future intention."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str
    event_type: str
    status: str
    occurred_start: UTCDatetime | None = None
    occurred_end: UTCDatetime | None = None
    time_precision: str
    location_entity_id: str | None = None
    source_id: str


class EntityDetailRead(BaseModel):
    """Full profile for a Person, Place, or Concept."""

    entity: EntityRead
    facts: list[FactRead]
    relationships: list[RelationshipRead]
    events: list[EventRead]
    sources: list[MemoryRead]


class DisambiguationRead(BaseModel):
    """Unresolved entity mention awaiting user confirmation."""

    id: str
    mention_text: str
    entity_type: str
    provisional_entity_id: str
    candidates: list[EntityRead]
    source_id: str
    status: str


class DisambiguationResolveRequest(BaseModel):
    """Resolution action for an ambiguous entity."""

    action: str = Field(..., pattern="^(link_existing|confirm_new)$")
    target_entity_id: str | None = None


class FactCorrectionRequest(BaseModel):
    """User correction for an extracted fact."""

    predicate: str | None = None
    object_value: str | None = None
    epistemic_status: str | None = None
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    reason: str | None = None


class ChatTurn(BaseModel):
    """Single prior message in an Ask Mimo conversation."""

    role: str
    text: str
    source_ids: list[str] = Field(default_factory=list)


class AskRequest(BaseModel):
    """Natural-language query to Memory Palace."""

    question: str = Field(..., min_length=1, max_length=1000)
    clarify_entity_id: str | None = None
    history: list[ChatTurn] = Field(default_factory=list)


class EvidenceCitation(BaseModel):
    """Traceable source reference backing an AI answer."""

    source_id: str
    source_type: str
    recorded_at: UTCDatetime
    excerpt: str
    epistemic_status: str


class PalaceStep(BaseModel):
    """One locus actually used to answer. This is the walk's audit trail, not a search filter."""

    wing: str  # time | people | earth | self | knowledge
    label: str


class AskResponse(BaseModel):
    """Grounded, evidence-linked response from the Ask AI engine."""

    answer: str
    status: str  # answered | needs_clarification | not_found
    transcribed_question: str | None = None
    citations: list[EvidenceCitation] = Field(default_factory=list)
    clarification_options: list[EntityRead] = Field(default_factory=list)
    palace_route: list[PalaceStep] = Field(default_factory=list)


class InterpretationRead(BaseModel):
    """Consolidated multi-source pattern or self-evolution insight."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    category: str
    pattern_key: str
    subject_entity_id: str | None = None
    title: str
    summary: str
    epistemic_status: str
    evidence_count: int
    supporting_source_ids: list[str]
    first_observed_at: UTCDatetime
    last_observed_at: UTCDatetime


class InterpretationReviewRequest(BaseModel):
    """User action to confirm or dismiss an observed pattern."""

    action: str = Field(..., pattern="^(confirm|dismiss)$")


class RelatedMemoryRead(BaseModel):
    """A-Mem cross-memory link surfaced for a Source or MemoryUnit."""

    source: MemoryRead
    link_type: str
    weight: float
    reason: str | None = None
    connection_reason: str | None = None
    hop_path: list[str] = Field(default_factory=list)


class NeighborhoodNode(BaseModel):
    """One entity reached while walking a neighborhood."""

    id: str
    canonical_name: str
    entity_type: str
    room: str = "Personal"
    hop: int


class NeighborhoodEdge(BaseModel):
    """One traversed fact or relationship, with the reason it exists."""

    id: str
    kind: str
    source_id: str
    target_id: str
    relation_type: str
    reason: str | None = None
    strength: float = 1.0
    valid_from: UTCDatetime | None = None
    invalid_at: UTCDatetime | None = None
    episode_id: str | None = None


class NeighborhoodRead(BaseModel):
    """2-hop graph neighborhood around an entity."""

    entity: EntityRead
    nodes: list[NeighborhoodNode]
    edges: list[NeighborhoodEdge]


class EdgeInspectRead(BaseModel):
    """Why a fact or relationship is linked, with provenance."""

    id: str
    kind: str
    relation_type: str
    reason: str | None = None
    connection_reason: str | None = None
    strength: float = 1.0
    confidence: float = 0.9
    valid_from: UTCDatetime | None = None
    invalid_at: UTCDatetime | None = None
    episode_id: str | None = None
    source_excerpt: str | None = None
    from_name: str | None = None
    to_name: str | None = None


class ReminderRead(BaseModel):
    """Read schema for an extracted Reminder."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    source_id: str
    title: str
    raw_time_phrase: str | None = None
    due_at: UTCDatetime | None = None
    status: str
    created_at: UTCDatetime


class ReminderUpdateRequest(BaseModel):
    """Update status of a reminder (pending | done | dismissed)."""

    status: str = Field(..., pattern="^(pending|done|dismissed)$")
