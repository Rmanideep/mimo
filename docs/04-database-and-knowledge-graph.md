# Deliverable 4: Database and Knowledge Graph Design

## 4.1 Design Principles
1. **One Relational + Vector Database (PostgreSQL):** The three logical knowledge graphs (Self-Knowledge, People & Relationships, Knowledge & Experience) are **not** separate databases. They are logical domains (`domain` tag / entity types / edge types) sharing the exact same `sources`, `memory_units`, `entities`, and `timeline`.
2. **Immutable Sources vs. Mutable Interpretations:** `sources` holds raw inputs; `memory_units`, `facts`, `relationships`, and `interpretations` are derived and versioned.
3. **Bitemporal & Event-Time Modeling:** Every fact/relationship tracks `event_time_start` / `event_time_end` (with precision/uncertainty), `valid_from` / `valid_until` (when the fact was true in the user's life), and `recorded_at` / `extracted_at`.

## 4.2 Entity-Relationship Overview

```mermaid
erDiagram
    USERS ||--o{ SOURCES : owns
    SOURCES ||--o{ MEMORY_UNITS : yields
    SOURCES ||--o{ PROCESSING_RUNS : logs
    MEMORY_UNITS ||--o{ FACTS : supports
    MEMORY_UNITS ||--o{ RELATIONSHIPS : supports
    MEMORY_UNITS ||--o{ EVENTS : evidences
    ENTITIES ||--o{ FACTS : subject_of
    ENTITIES ||--o{ RELATIONSHIPS : from_or_to
    ENTITIES ||--o{ IDENTITY_CANDIDATES : disambiguates
    FACTS ||--o{ CORRECTIONS : audited_by
    THEMES ||--o{ MEMORY_UNIT_THEMES : groups
    MEMORY_UNITS ||--o{ MEMORY_UNIT_THEMES : tagged_with
```

## 4.3 Core Tables & Sample Records

### 1. `users`
Represents an account owner.
- **Key fields:** `id (uuid PK)`, `email`, `created_at`, `settings (jsonb)`.

### 2. `sources` (Immutable Original Archive)
Represents the kept input captured by the user (raw text note, voice transcript, later photo or document).
- **Why it exists:** Guarantees the original note or transcript is never overwritten by AI summaries or edits. Voice audio may be deleted after `transcript_text` is saved.
- **Key fields:** `id (uuid PK)`, `user_id (FK)`, `client_id (uuid, unique per user for idempotency)`, `source_type` (`voice | text | photo | document`), `storage_uri` (optional, not required for voice after transcription), `raw_text` (user-typed text), `transcript_text` (verbatim ASR output), `transcript_segments (jsonb with timestamps)`, `content_hash (sha256)`, `recorded_at (timestamptz)`, `captured_timezone`, `processing_status` (`pending | transcribed | extracted | failed`), `deleted_at`.
- **Example:**
  ```json
  {
    "id": "src_01",
    "source_type": "voice",
    "storage_uri": null,
    "transcript_text": "I met Rahul at a basketball tournament in Hyderabad. He works at Microsoft. He mentioned his cousin is a great cook.",
    "recorded_at": "2026-12-14T18:30:00+05:30",
    "processing_status": "extracted"
  }
  ```

### 3. `memory_units` (Segmented Atomic Memories)
A single long voice note may cover 4 different topics. `memory_units` splits a `source` into coherent, embeddable semantic chunks.
- **Key fields:** `id (uuid PK)`, `user_id`, `source_id (FK)`, `unit_index (int)`, `content_text`, `audio_start_ms`, `audio_end_ms`, `event_time_start`, `event_time_end`, `time_precision` (`exact | day | month | year | vague | future_plan`), `knowledge_domain` (`self | people | knowledge_experience | mixed`), `embedding (vector(768))`, `tsv (tsvector)`.
- **Example:** `mu_01` (Rahul / Hyderabad / Microsoft) and `mu_02` (Rahul's cousin / cooking skill), both pointing to `src_01`.

### 4. `entities` (Unified Nodes Across All 3 Graphs)
Represents any named or unnamed referent: People, Places, Organizations, Books, Skills, Goals, Projects, Objects.
- **Key fields:** `id (uuid PK)`, `user_id`, `entity_type` (`person | place | organization | skill | book | object | goal | concept | other`), `canonical_name`, `aliases (text[])`, `is_named (bool)` (false for *"Rahul's cousin"*), `description`, `created_at`, `merged_into_id (uuid nullable FK)`.
- **How it changes:** New aliases are appended; if two entities are confirmed to be the same person, one sets `merged_into_id` (non-destructive merge so provenance remains traceable).
- **Example:**
  - `ent_rahul`: `{ entity_type: "person", canonical_name: "Rahul", is_named: true }`
  - `ent_cousin`: `{ entity_type: "person", canonical_name: "Rahul's cousin", is_named: false }`
  - `ent_hyd`: `{ entity_type: "place", canonical_name: "Hyderabad" }`

### 5. `facts` (Temporal Claims & Self-Knowledge Attributes)
Represents time-bounded attributes or claims about an entity (including the user themselves for the Self-Knowledge Graph!).
- **Why it exists:** Solves historical state tracking without overwriting.
- **Key fields:** `id (uuid PK)`, `user_id`, `subject_entity_id (FK)` (use a dedicated `self` entity for the user), `predicate` (e.g., `career_ambition`, `works_at`, `lives_in`, `opinion_on`, `lent_status`), `object_value (text)`, `object_entity_id (uuid nullable FK)`, `epistemic_status` (`stated | extracted | inferred | uncertain | retracted`), `confidence (float)`, `valid_from`, `valid_until` (`null` = currently believed active), `source_id (FK)`, `memory_unit_id (FK)`.
- **Example (Evolution of Ambition):**
  - `fact_1`: `subject=SELF, predicate="career_ambition", object_value="Become a software engineer", valid_from="2026-01-01", valid_until="2027-02-01", source_id="src_10"`
  - `fact_2`: `subject=SELF, predicate="career_ambition", object_value="Build my own company", valid_from="2027-02-01", valid_until=null, source_id="src_45"`

### 6. `relationships` (Graph Edges Between Entities)
Represents typed, temporal connections between any two entities across domains.
- **Key fields:** `id (uuid PK)`, `user_id`, `from_entity_id (FK)`, `to_entity_id (FK)`, `relation_type` (flexible text, e.g., `met_at`, `introduced_by`, `cousin_of`, `works_at`, `has_skill`, `lent_to`, `learned_from`), `epistemic_status` (`stated | inferred | uncertain`), `confidence (float)`, `valid_from`, `valid_until`, `source_id (FK)`, `memory_unit_id (FK)`.
- **Example:** `ent_rahul --[cousin_of (stated)]--> ent_cousin`; `ent_cousin --[has_skill (stated)]--> ent_cooking`.

### 7. `events` (Dated Occurrences & Future Intentions)
Distinguishes completed experiences from future plans/intentions.
- **Key fields:** `id (uuid PK)`, `user_id`, `title`, `event_type` (`meeting | trip | tournament | milestone | reflection | intention`), `status` (`occurred | planned | cancelled | uncertain`), `occurred_start`, `occurred_end`, `time_precision`, `location_entity_id (FK nullable)`, `source_id (FK)`, `memory_unit_id (FK)`.

### 8. `identity_candidates` (Disambiguation Queue)
Stores potential entity matches that were *not* auto-merged due to ambiguity (e.g., two people named "Rahul").
- **Key fields:** `id (uuid PK)`, `user_id`, `mention_text`, `candidate_entity_ids (uuid[])`, `memory_unit_id (FK)`, `status` (`unresolved | resolved | created_new`), `resolved_entity_id (uuid nullable)`.

### 9. `corrections` (Audit Trail)
Tracks user corrections to extracted facts, dates, or entity links.
- **Key fields:** `id (uuid PK)`, `user_id`, `target_table`, `target_id`, `previous_value (jsonb)`, `new_value (jsonb)`, `reason`, `source_id (nullable FK if corrected via voice/text)`, `created_at`.

### 10. `themes` & `interpretations` (Emerging Patterns — Phase 2)
- `themes`: Dynamically discovered topic clusters (`name`, `description`, `is_user_pinned`).
- `interpretations`: Higher-level AI synthesis (e.g., *"Recurring pattern: over-indexing on tech before customer discovery"*), strictly storing `supporting_memory_unit_ids (uuid[])` and `confidence` so weak 1-off statements never become personality labels.

### 11. `processing_runs` (Provenance of AI Pipeline)
- **Key fields:** `id`, `source_id`, `stage` (`transcribe | segment | extract | embed`), `model_name`, `prompt_version`, `status`, `error_message`, `duration_ms`, `created_at`.
- **Why it exists:** Enables re-running extraction when a better local model arrives without losing what happened before.

## 4.4 How the Three Graphs Stay Distinct Yet Connected
- **Self-Knowledge Graph:** Queries `facts`, `events`, and `interpretations` where `subject_entity_id = USER_SELF_ENTITY_ID` or `knowledge_domain = 'self'`.
- **People & Relationships Graph:** Queries `entities (type = 'person' | 'organization')` and `relationships` connecting people to people, places, and events.
- **Knowledge & Experience Graph:** Queries `entities (type = 'skill' | 'book' | 'concept' | 'place')`, `events`, and `facts` with `knowledge_domain = 'knowledge_experience'`.
- Because all three share `entities`, `memory_units`, and `sources`, a single query like *"When I learned negotiation from that book, how did I use it with Rahul?"* traverses `Book -> learned_concept -> Event -> Rahul -> Source` seamlessly in SQL.
