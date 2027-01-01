# Research Synthesis & Architecture Upgrades (2024–2026 Literature)

This document synthesizes key academic and systems research on lifelong personal AI memory and maps verified findings directly onto concrete upgrades in Memory Palace's backend.

## 1. Key Research Reviewed

1. **HippoRAG (NeurIPS 2024) & HippoRAG 2 (ICML 2025 — *From RAG to Memory*):**
   - Inspired by Hippocampal Indexing Theory: the knowledge graph acts as an associative index rather than flat text chunks.
   - **Key insight:** Pure BFS or pure graph summaries degrade simple factual recall, while pure vector RAG fails multi-hop associativity. **HippoRAG 2** solves this by uniting **entity nodes AND passage (`MemoryUnit`) nodes** in one bipartite associative graph and running **Personalized PageRank (PPR)** from query seed entities + passages.
2. **Zep: A Temporal Knowledge Graph Architecture for Agent Memory (`arXiv:2501.13956`, 2025) & Graphiti:**
   - Demonstrates why **bi-temporal state modeling** (`valid_from` / `valid_until` vs. ingestion time) is essential to avoid "chronological collapse"—mixing outdated facts with current truths.
   - Reports up to 18.5% accuracy gains on **LongMemEval** temporal & cross-session reasoning.
3. **A-Mem: Agentic Memory for LLM Agents (`arXiv:2502.12110`, NeurIPS 2025):**
   - Inspired by the **Zettelkasten** method: new memories automatically form dynamic associative links (`MemoryLink`) to related historical memories (via shared entities or semantic proximity), allowing the memory network to self-organize over time without rigid folders.
4. **Generative Agents (Stanford) & LightMem (`ICLR 2026`):**
   - Ranks retrieved memories using **Relevance × Importance × Recency** (plus reinforcement via retrieval/access counts), separating fast capture from offline ("sleep-time") consolidation so live retrieval stays fast and mundane noise doesn't drown out life milestones.
5. **LongMemEval (`ICLR`) & LoCoMo (`ACL 2024`) Benchmarks:**
   - Identifies the top real-world failure modes in personal memory systems:
     - **Chronological collapse** (answering with an outdated fact or failing year-scoped queries).
     - **Abstention failure** (hallucinating answers when weak single-word keyword overlap triggers retrieval on an unrecorded topic).
     - **Over-retrieval noise** and **entity disambiguation errors**.

---

## 2. Audit of Mimo's Previous Architecture vs. Upgraded Architecture

| Area | Previous Implementation | Gap Identified by Research | Implemented Upgrade |
| :--- | :--- | :--- | :--- |
| **Graph Structure** | `Entity` ↔ `Entity` only (`Relationship`) | Lacks direct **Entity ↔ MemoryUnit** bipartite edges and **MemoryUnit ↔ MemoryUnit** Zettelkasten links (`HippoRAG 2`, `A-Mem`). | Added `MemoryUnitEntity` (bipartite index) and `MemoryLink` (cross-memory associative edges). |
| **Multi-Hop Retrieval** | Flat unweighted 2-hop BFS (`_traverse_graph`) | Treats all 2-hop neighbors equally regardless of path multiplicity or hub salience (`HippoRAG 2`). | Replaced flat BFS priority with **Personalized PageRank (PPR)** over the Entity + MemoryUnit graph. |
| **Memory Scoring** | Simple `max(kw_score, vec_score)` | Ignores **Importance**, **Recency**, and **Cross-signal agreement** (`Generative Agents`, `LightMem`). | Added `importance_score`, `access_count`, `last_accessed_at` on `MemoryUnit` + **Reciprocal Rank Fusion (RRF)** combining PPR, keyword/FTS, semantic similarity, recency, and importance. |
| **Temporal Queries** | Fetched all facts regardless of time intent | Risk of chronological collapse on *"in 2026"* vs. *"currently / right now"* queries (`Zep`, `LongMemEval`). | Added deterministic **temporal intent parser** (year extraction + `"current"` vs. `"historical"` mode) filtering `Fact` validity windows and `Event` dates. |
| **Abstention Gate** | `kw_hits >= 1` triggered retrieval | Single generic word overlap (e.g., *"favorite"*) risks false-positive retrieval (`LongMemEval _abs`). | Stricter **evidence sufficiency gate** requiring entity/PPR grounding, >= 2 distinct meaningful term hits, or strong vector/FTS score before calling the framing LLM. |

---

## 3. Extended Research: Selective Forgetting, Wearable Ego-Memory & Privacy (2026 Literature)

6. **FSFM (April 2026), RSPM / "Let Them Sleep" (Oct 2026) & Selective Forgetting Graph Framework (Aug 2026):**
   - Show that "grow-only" memory accumulates memory debt and degrades top-k retrieval over years.
   - **Mimo Adaptation (Non-Destructive):** Mimo **never** deletes original notes or transcripts. Voice audio may be discarded after transcription. An Ebbinghaus-inspired `retention_strength` score and `memory_tier` (`active | warm | cold_archive`) are computed during consolidation. Trivial unaccessed units decay to `cold_archive` (excluded from noisy everyday retrieval unless explicitly searched), while important or accessed memories are reinforced.
7. **LightMem-Ego (`arXiv:2607.11487`, AAAI 2027 Demo):**
   - Aligns continuous/episodic multimodal streams from phones, watches, and wearables onto a shared timeline.
   - **Mimo Adaptation:** Added `capture_device` (`phone | watch | ring | glasses | desktop | web`) and `session_group_id` on `Source` so future watch/ring/glasses captures align seamlessly with phone memories.
8. **Privacy-Preserving RAG & Cryptographic Deletion:**
   - Standard `DELETE` can leave dangling derived references (`Interpretation.supporting_source_ids`) or unzeroed media blocks.
   - **Mimo Adaptation:** Permanent deletion now runs deterministic `purge_source_derived_knowledge` (scrubbing `Interpretation` provenance and retracting unsupported patterns) plus secure file zero-overwrite before unlinking any leftover media.

## 4. Alignment with Core Philosophy
Every single upgrade above runs **deterministically inside the memory engine itself** (SQL + graph PageRank + RRF + temporal windows + Ebbinghaus tiering). The LLM remains strictly a framing layer used only after the memory engine has verified and ranked the exact evidence.
