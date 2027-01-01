# Deliverable 5: AI Processing and Retrieval Specification

## 5.1 Processing Pipeline (Deterministic + LLM Hybrid)
A core rule of Memory Palace: **do not use an LLM for what deterministic code can do reliably.**

```
Input (Voice or Text)
  ├──[1. Deterministic] Save text or voice capture + SHA-256 hash + client_id idempotency check
  ├──[2. ASR Model]     Transcribe audio via Whisper, keep the transcript, then the audio file may be deleted
  ├──[3. Deterministic] Normalize whitespace, split long text into candidate paragraphs/segments
  ├──[4. LLM Extraction] Structured JSON extraction (segments, entities, facts, relations, event vs plan)
  ├──[5. Deterministic] Schema validation (Pydantic), date normalization (dateparser/ISO), epistemic checks
  ├──[6. Embedding]     Generate dense vector per memory_unit + update PostgreSQL tsvector
  └──[7. Deterministic + Rules] Entity resolution, ambiguity flagging, contradiction/valid_until updates
```

## 5.2 Structured Extraction Schema (LLM Output Contract)
Using JSON-schema constrained generation (e.g., Ollama structured outputs + Pydantic validation):

```json
{
  "memory_units": [
    {
      "summary_text": "Going to Goa next week; spoke to Rahul who said his cousin lives there and works in the hotel industry.",
      "knowledge_domain": "people",
      "time_reference": {
        "raw_phrase": "next week",
        "event_status": "planned",
        "precision": "week",
        "resolved_start": "2026-12-21",
        "resolved_end": "2026-12-27"
      },
      "entities": [
        {"name": "Goa", "type": "place", "is_named": true},
        {"name": "Rahul", "type": "person", "is_named": true},
        {"name": "Rahul's cousin", "type": "person", "is_named": false},
        {"name": "hotel industry", "type": "concept", "is_named": false}
      ],
      "relationships": [
        {
          "from": "Rahul",
          "to": "Rahul's cousin",
          "relation_type": "cousin_of",
          "epistemic_status": "stated",
          "confidence": 0.95
        },
        {
          "from": "Rahul's cousin",
          "to": "Goa",
          "relation_type": "lives_in",
          "epistemic_status": "stated",
          "confidence": 0.90
        },
        {
          "from": "Rahul's cousin",
          "to": "hotel industry",
          "relation_type": "works_in",
          "epistemic_status": "stated",
          "confidence": 0.90
        }
      ],
      "intentions": [
        {"action": "Contact Rahul's cousin in Goa", "status": "intended"}
      ]
    }
  ]
}
```
Notice how **"Goa next week"** is explicitly marked `event_status: "planned"` and **"contact him"** is in `intentions`, NOT a completed `occurred` event.

## 5.3 Entity Resolution, Ambiguity & Deduplication
1. **Exact/Fuzzy Candidate Lookup (Deterministic):** Query `entities` for normalized name, aliases, and trigram similarity (`pg_trgm`).
2. **Scoring & Disambiguation:**
   - **0 matches:** Create a new `entity`.
   - **1 high-confidence match** (and consistent context, e.g., both mention Microsoft/Hyderabad): Link to existing entity.
   - **2+ matches** (e.g., `Rahul (College)` and `Rahul (Microsoft)`) or **1 weak match**: **Do NOT auto-merge.** Create an `identity_candidates` record and link the memory to a provisional entity or ask the user in-app.
3. **Duplicate Memory Prevention:**
   - **Exact duplicate upload:** Caught deterministically by `client_id` + `content_hash`.
   - **Repeated retelling of the same event** (e.g., user mentions the Hyderabad tournament again 3 months later): Cosine similarity > 0.88 + overlapping entities/timeframe flags a candidate duplicate *for linking*, not deletion—both sources are preserved as corroborating evidence.

## 5.4 Temporal & Contradiction Handling
- **Ambiguous dates** (*"last summer"*, *"when I was 20"*): Stored with `time_precision = 'vague' | 'season' | 'year'` and an approximate `[occurred_start, occurred_end]` range, preserving the original phrase (`"last summer"`).
- **Contradictions / Evolving State:** When a new `fact` shares `(subject_entity_id, predicate)` with an active fact (`valid_until IS NULL`) but has a different value (e.g., `career_ambition` changes from `"software engineer"` to `"entrepreneurship"`), the pipeline sets `valid_until = new_event_time` on the old fact and inserts the new fact with `valid_from = new_event_time`. Both remain queryable.
- **Explicit User Correction** (*"Actually, I met Rahul in 2022, not 2023"*): Updates the target `fact`/`event` date, inserts a row in `corrections` with `previous_value` and `new_value`, and keeps the original 2023 note or transcript intact.

## 5.5 Hybrid Retrieval & Grounded Q&A
Never rely on vector similarity alone. Retrieval executes a 4-stage plan:

1. **Query Understanding (LLM Router):** Classifies intent (`factual_lookup`, `relationship_hop`, `temporal_reconstruction`, `pattern_analysis`, `count_aggregate`) and extracts target entity names, time bounds, and relation hops.
2. **Parallel Multi-Index Retrieval:**
   - **Structured SQL:** Exact counts, date ranges, `facts` with `valid_from`/`valid_until`.
   - **Graph Traversal (Recursive CTEs):** 1-to-3-hop queries on `relationships` (e.g., *User → Rahul → Cousin → Goa*).
   - **Full-Text Search (`tsvector`):** Exact names, rare terms, book titles.
   - **Semantic Search (`pgvector`):** Meaning-based recall on `memory_units`.
3. **Evidence Ranking & Ambiguity Gate:**
   - Merge and deduplicate retrieved `memory_units` + `facts` + `relationships`, weighted by provenance (`stated > extracted > inferred`) and recency/time-match.
   - **Ambiguity Check:** If the query refers to `"Rahul"` and two distinct `Rahul` entities have relevant memories, **stop and ask the user to clarify** before answering.
   - **Empty Evidence Check:** If no retrieved evidence scores above threshold, return *"I couldn't find a record of that in your memories."*
4. **Grounded Synthesis:**
   - Pass *only* the retrieved evidence snippets (each tagged with `[src_id, recorded_at, epistemic_status]`) to the LLM.
   - System prompt enforces: cite `[src_id]` for every claim, explicitly label `inferred` or `uncertain` information, and never extrapolate beyond the provided context.
