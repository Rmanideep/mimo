# Deliverable 2: Detailed Product Requirements Document (PRD)

## 2.1 Product Vision & Goals
- **Vision:** A lifelong, AI-powered personal memory archive that preserves captured notes and transcripts, connects people/places/events/knowledge/self-evolution over time, and enables natural-language retrieval grounded in evidence. Voice is for capture; recordings themselves are not kept.
- **Initial Product Goal (v1 Personal):** Deliver a fast, reliable mobile-first personal memory app for the founder to capture voice/text memories daily or sporadically, process them into structured temporal knowledge, and validate retrieval accuracy on real personal data.
- **Long-Term Goals:** Cross-device sync (mobile, desktop, tablet, smartwatch), rich media & document ingestion, historical life reconstruction, and optional multi-user commercialization without compromising privacy or portability.

### Non-Goals (Explicitly Excluded from v1)
- Public social feeds, memory sharing networks, or collaborative workspaces.
- Always-listening / covert background audio capture.
- Voice cloning, digital avatars, or AI-generated fictionalized pasts.
- Subscription/billing/enterprise multi-tenant admin consoles.
- Simultaneous native builds for Apple Watch, Wear OS, iPad, macOS, and Windows in v1.
- Literal 3D spatial "Mind Palace" VR/WebGL rendering.

## 2.2 Target User & Principles
- **Primary User (v1):** Single user (the founder), technical, running a MacBook Air M4 (16 GB RAM, 512 GB SSD) with local Ollama/Qwen + Whisper capability, using iOS/Android mobile for capture.
- **Non-Negotiable Principles:**
  1. **Natural, Optional Capture:** Voice and text first; no streaks, no compulsory prompts.
  2. **No Fixed Taxonomy:** Accept raw, messy, unclassifiable thoughts; themes emerge dynamically.
  3. **Original Source Preservation:** Raw user-written text and saved transcripts are immutable sources of truth. Audio files may be deleted after transcription.
  4. **Evidence Before Conclusions:** Every claim/answer links to source provenance; distinguish fact vs. extraction vs. inference vs. uncertainty.
  5. **Bitemporal & Event-Time Awareness:** Separate *when it happened* (event time), *when it was recorded* (record time), *when it was extracted*, and *when a fact was valid* (`valid_from` / `valid_until`).

## 2.3 Functional Requirements (MVP vs. Future)

### A. Memory Capture
| ID | Requirement | Scope |
| :--- | :--- | :--- |
| FR-C1 | Quick text capture (short thoughts, reflections, notes) with zero required tags/folders. | **MVP** |
| FR-C2 | In-app voice capture with pause/resume. The spoken words are transcribed and saved as text. The audio file may be deleted after transcription. | **MVP** |
| FR-C3 | Upload existing audio files (`.m4a`, `.mp3`, `.wav`) for transcription. Keeping the audio file is not required. | **Later** |
| FR-C4 | Offline capture queue: save voice/text locally when offline and auto-sync/process when connectivity returns. | **MVP** (local queue) / **v1.1** (full multi-device sync) |
| FR-C5 | Photo & video capture/upload with optional context & entity linking. | **Future (Phase 2+)** |
| FR-C6 | Document upload (PDF, Markdown, TXT, recipes, study notes) with text extraction. | **Future (Phase 2+)** |

### B. Original Preservation & Provenance
| ID | Requirement | Scope |
| :--- | :--- | :--- |
| FR-P1 | Store raw user-written text and saved transcripts immutably. Audio files are not part of the kept archive. | **MVP** |
| FR-P2 | Store verbatim transcript separately from later text edits and AI summaries. | **MVP** |
| FR-P3 | Every extracted entity, fact, relationship, event, and AI answer must store foreign-key provenance back to its `source_id` (and timestamp/character span where applicable). | **MVP** |
| FR-P4 | User edits/corrections to extracted facts create a traceable correction history without mutating the original source. | **MVP** |

### C. Automatic Memory Processing
| ID | Requirement | Scope |
| :--- | :--- | :--- |
| FR-M1 | Speech-to-text transcription (Whisper / `whisper.cpp` locally or via backend). | **MVP** |
| FR-M2 | Segment a single long recording/note into discrete memory units (each linked to the parent source). | **MVP** |
| FR-M3 | Extract candidate entities: People, Places, Organizations, Events, Skills, Interests, Possessions, Goals, Decisions. | **MVP** |
| FR-M4 | Extract temporal references (exact dates, relative dates like *"last summer"*, future plans vs. past events) with uncertainty metadata. | **MVP** |
| FR-M5 | Extract candidate relationships (e.g., `introduced_by`, `works_at`, `cousin_of`, `lives_in`, `lent_to`) with epistemic status (`stated`, `inferred`, `uncertain`). | **MVP** |
| FR-M6 | Entity resolution & disambiguation: detect matching names, surface identity candidates, never auto-merge ambiguous people without sufficient evidence or user confirmation. | **MVP** |
| FR-M7 | Contradiction & state-change detection: preserve historical `valid_from` / `valid_until` states rather than overwriting. | **MVP** |
| FR-M8 | Emerging theme discovery & cross-domain pattern synthesis (requiring multiple supporting sources before surfacing patterns). | **Phase 2** |

### D. Retrieval & Assistant ("Ask AI")
| ID | Requirement | Scope |
| :--- | :--- | :--- |
| FR-R1 | Hybrid retrieval combining exact/full-text search, SQL structured queries, relationship graph traversal, temporal filtering, and pgvector semantic search. | **MVP** |
| FR-R2 | Natural-language Q&A grounded strictly in retrieved evidence, returning clickable citations to original sources/timestamps. | **MVP** |
| FR-R3 | Honest abstention: explicitly state *"I couldn't find a record of that"* when evidence is missing. | **MVP** |
| FR-R4 | Ambiguity clarification: ask the user to clarify when multiple people/events match a query (e.g., two "Rahuls"). | **MVP** |
| FR-R5 | Historical reconstruction queries (*"What was I doing/thinking in 2026?"*) combining timeline, facts, and original media. | **Phase 2** |

### E. Exploration, Timeline & Data Control
| ID | Requirement | Scope |
| :--- | :--- | :--- |
| FR-E1 | Chronological Memory History & Timeline view (filterable by year/month, event time vs. record time). | **MVP** |
| FR-E2 | Explore views: People profiles showing who the person is and their personality, not every mention of them. Places, Experiences/Events, Knowledge/Skills. | **MVP** (People + basic Explore) / **Phase 2** (full cross-domain) |
| FR-E3 | Inspect, correct, or delete extracted facts without deleting the original source. | **MVP** |
| FR-E4 | Delete an original source with deterministic cascade handling for derived facts/interpretations. | **MVP** |
| FR-E5 | Full open-format data export (JSON/Markdown of notes, transcripts, and profiles). | **v1.1** |

## 2.4 Non-Functional Requirements
- **Reliability:** A capture is saved as text even if the network drops. Idempotent upload & sync using client-generated UUIDs and content hashes.
- **Performance:** Capture screen ready in < 1s; saving a memory returns immediately (async AI processing). Search queries return < 1.5s for keyword/SQL and < 4s for LLM-synthesized answers.
- **Privacy & Security:** TLS in transit, encrypted storage at rest, strict per-user authorization (Row-Level Security in PostgreSQL + authenticated media URLs), zero model training on user data.
- **Portability & Replaceability:** Open schemas; LLM and embedding models abstracted behind provider interfaces (Ollama/Qwen today, swapable tomorrow without migrating stored memories).

## 2.5 Main User Journeys
1. **30-Second Voice Capture:** Open app → tap Record → speak freely → tap Save → speech is transcribed → the transcript is kept → extraction runs → memory appears with the transcript and extracted links. The audio file may be deleted after transcription.
2. **Evidence-Linked Question:** Open Ask AI → ask *"Who did Rahul mention is a good cook?"* → system resolves "Rahul", traverses `cousin_of` / `friend_of` / `has_skill` edges, retrieves the original transcript snippet → answers with explicit distinction between stated vs. uncertain details and links to the note or transcript.
3. **Correction & Disambiguation:** Open Memory Detail → notice system linked "Arjun" to a new person instead of existing "Arjun (NIT Trichy)" → tap Merge/Re-link → system records correction event and updates graph provenance without altering the original note or transcript.

## 2.6 Edge Cases & Error States (Summary)
- **Mic permission denied / interrupted call during capture:** Keep whatever transcript or partial capture can still be saved; prompt user to resume or save what was captured.
- **AI/Ollama offline or slow:** Memory is saved as `pending_processing` and remains immediately browsable/searchable by raw text/title; processing retries automatically when backend/LLM is available.
- **Ambiguous identity / unnamed person (*"Rahul's cousin"*):** Create a placeholder `entity` with `is_named = false` and `alias_label = "Rahul's cousin"`, linked to `Rahul` via `cousin_of`.
- **Source deletion:** Hard-delete or soft-delete the source; any fact/edge supported *only* by that source is marked `retracted` / deleted, while facts corroborated by *other* surviving sources simply lose that source's provenance link.

## 2.7 Acceptance Criteria (v1 MVP)
1. User can speak or type a memory offline or online, and later read the saved note or transcript. Keeping or replaying the audio file is not required.
2. User can write a text note and edit it without losing revision/source integrity.
3. Processing a multi-topic note (e.g., Rahul + Hyderabad + basketball + Microsoft + cooking friend) creates linked entities and separate memory units tied to the same source.
4. Asking a question about a recorded memory returns an answer citing the exact source; asking about an unrecorded fact returns an honest "not found" response.
5. Updating a past preference or correcting a date preserves the historical record in the database.
