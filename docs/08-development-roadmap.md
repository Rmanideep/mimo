# Deliverable 8: Development Roadmap

> **Dependency Note:** Part 10's 6 stages are preserved and refined below so that **Offline Local Queue (reliability)** is built *inside* Milestone 1 (capture) rather than deferred to the very end, preventing any memory loss during early personal dogfooding.

## Milestone 1: Foundation & Personal Memory Capture
- **Objective:** Capture voice and text memories reliably on mobile, keep the note or transcript, transcribe speech, and browse/search saved memories.
- **Features:**
  - Expo React Native app with Capture screen (voice + text) and Memory History/Detail screens.
  - Local SQLite offline capture queue + background retry upload with `client_id` & SHA-256 idempotency.
  - FastAPI backend + PostgreSQL schema (`users`, `sources`, `processing_runs`).
  - Whisper transcription + full-text search (`tsvector`). Audio files may be deleted after the transcript is saved.
- **Technical Dependencies:** Decisions on local-server vs. cloud hosting and iOS vs. Android primary test device (Deliverable 9).
- **Tasks:** Repo/monorepo setup, DB migrations, FastAPI upload/auth endpoints, Whisper integration, Expo voice capture + SQLite queue, Memory Detail transcript view.
- **Expected Output:** Working personal mobile app where you can speak or type anytime and later read/search every saved memory.
- **Acceptance Criteria:** Zero lost captures when airplane mode is toggled; verbatim transcript stored separately from raw text. Keeping or replaying audio is not required.
- **Testing:** Unit tests for idempotency/hash deduplication; integration test for upload → transcribe → FTS query; manual offline/airplane-mode capture test.
- **Estimated Complexity:** Medium.

## Milestone 2: AI Memory Understanding & Provenance
- **Objective:** Automatically segment memories and extract entities, temporal references, intentions vs. events, and facts with strict source provenance.
- **Features:**
  - `memory_units`, `entities`, `facts`, `events`, `corrections` tables + `pgvector` embeddings.
  - Deterministic date/time normalization + Ollama/Qwen structured JSON extraction pipeline.
  - Epistemic tagging (`stated`, `inferred`, `uncertain`) and `planned` vs. `occurred` separation.
  - In-app Memory Detail view showing extracted items with Edit/Correct/Delete Fact controls.
- **Technical Dependencies:** Milestone 1; local Ollama + Qwen evaluation benchmark on M4 16 GB.
- **Tasks:** Pydantic extraction schemas, prompt engineering & eval suite on 20+ realistic sample memories, embedding worker, correction audit-trail API & UI.
- **Expected Output:** Every captured memory is automatically broken into searchable units and structured facts without manual tagging.
- **Acceptance Criteria:** Multi-topic capture creates linked units pointing to 1 source; *"going to Goa next week"* is stored as `planned`, not `occurred`; user correction updates fact while preserving the original note or transcript.
- **Testing:** Golden dataset regression tests for extraction accuracy; unit tests for `valid_from`/`valid_until` state transitions and source-deletion cascades.
- **Estimated Complexity:** High.

## Milestone 3: Knowledge Connections, People Graph & Timeline
- **Objective:** Connect people, places, events, and self-knowledge across time; handle ambiguous identities safely.
- **Features:**
  - `relationships` and `identity_candidates` tables.
  - Entity resolution with ambiguity detection (never auto-merge two "Rahuls").
  - Explore screen (People profiles, Places, Knowledge/Possessions, Disambiguation Queue).
  - Chronological Timeline screen with **Event Date vs. Recorded Date** toggle.
- **Technical Dependencies:** Milestone 2.
- **Tasks:** Trigram + context entity matcher, recursive CTE graph queries in SQL, People Profile & Timeline UIs, disambiguation merge/split endpoints.
- **Expected Output:** A connected personal network and chronological life timeline.
- **Acceptance Criteria:** 2-hop connection (*User → Rahul → Cousin → Cooking*) is stored and traversable; two people with the same name remain separate until user confirms.
- **Testing:** Graph traversal SQL tests; entity-merge/split integrity tests.
- **Estimated Complexity:** Medium–High.

## Milestone 4: Hybrid AI Retrieval ("Ask AI")
- **Objective:** Natural-language Q&A grounded strictly in retrieved evidence with citations, clarification, and honest abstention.
- **Features:**
  - Query intent router + parallel hybrid retrieval (SQL + Recursive CTEs + FTS + `pgvector`).
  - Ask AI screen with clickable `[Source · Date]` citation pills.
  - Ambiguity clarification flow and strict *"I couldn't find a record of that"* abstention.
- **Technical Dependencies:** Milestone 3.
- **Tasks:** Retrieval planner, evidence ranker, grounded synthesis prompt, Ask AI chat UI with source deep-linking.
- **Expected Output:** Conversational assistant that answers questions about people, past events, lent items, and self-evolution with proof.
- **Acceptance Criteria:** 0% fabricated answers on an unrecorded-questions test set; 100% of factual claims link to valid `source_id`s; ambiguous entity queries trigger clarification.
- **Testing:** Retrieval eval harness (recall@k + hallucination/abstention checks).
- **Estimated Complexity:** High.

## Milestone 5: Evolving Self-Understanding, Media & Export
- **Objective:** Support long-term pattern discovery, historical year reconstruction, photo/PDF capture, and full data portability.
- **Features:**
  - Emerging `themes` and multi-source `interpretations` (with minimum evidence threshold).
  - Year-in-review / Historical Reconstruction queries (*"What was I like at 25?"*).
  - Photo & PDF document capture + text extraction.
  - Full open-format export (JSON + Markdown of notes, transcripts, and profiles) and automated backups.
- **Technical Dependencies:** Milestone 4 + accumulated real personal memories.
- **Estimated Complexity:** Medium–High.

## Milestone 6: Cross-Device & Platform Expansion (Post-Personal Validation)
- **Objective:** Multi-device sync, web/desktop companion, Apple Watch / Wear OS quick capture.
- **Technical Dependencies:** Validated retrieval quality from Milestones 1–5.
- **Estimated Complexity:** High.
