# Deliverable 3: System Architecture

## 3.1 Architectural Philosophy & Technical Challenge
The proposed stack in Part 9 (React Native + Expo, Python/FastAPI, PostgreSQL + pgvector, Supabase Auth/Storage, Ollama + Qwen, Whisper, SQLite) is **well-aligned** with a personal-first, future-extensible product—with three important architectural guardrails:
1. **Do NOT use Supabase Edge Functions or JS-only pipelines for heavy AI/audio work.** Keep a single, cohesive **Python + FastAPI** backend service for transcription coordination, deterministic NLP/date parsing, LLM extraction, and hybrid retrieval.
2. **Do NOT introduce Neo4j or a dedicated graph database in v1.** PostgreSQL with adjacency/edge tables (`entities`, `relationships`, `facts`) and recursive CTEs handles 1-to-3-hop personal knowledge graph queries effortlessly at personal scale (even 100k+ memories) while keeping ACID transactions, `pgvector` embeddings, and full-text search (`tsvector`) in one database.
3. **Challenge on "Local-First vs. Cloud-First" for v1:** Running Whisper + Qwen + PostgreSQL on the user's **MacBook Air M4 (16 GB RAM)** as a local/home-server backend (accessed over Tailscale or LAN/tunnel from the mobile app) gives zero API cost and full privacy, *provided* the mobile app maintains a **local SQLite capture queue** so capture never fails when away from home/Wi-Fi. (See Deliverable 9 for the formal trade-off.)

## 3.2 High-Level System Architecture

```mermaid
flowchart TB
    subgraph Mobile["Mobile App (React Native + Expo + TypeScript)"]
        UI["Screens: Capture, Timeline, Explore, Ask AI, Settings"]
        LocalDB["Local SQLite (Offline Queue + Cached Memories)"]
        LocalFS["Local File Store (Pending Audio/Media)"]
        Sync["Sync & Upload Worker (Retry + Idempotency Keys)"]
    end

    subgraph Backend["Backend Service (Python + FastAPI)"]
        API["REST / Streaming API + Auth Middleware"]
        Ingest["Ingestion & Idempotency Handler"]
        Pipeline["Async Memory Processing Worker"]
        ASR["Transcription (faster-whisper / whisper.cpp)"]
        Det["Deterministic Layer (DateParser, Dedupe, Validation)"]
        LLM["LLM Adapter (Ollama / Qwen or Cloud Fallback)"]
        Retriever["Hybrid Retrieval & Evidence Planner"]
    end

    subgraph Data["Data & Storage Layer"]
        PG["PostgreSQL + pgvector + FTS (tsvector)"]
        Obj["Object Storage (Local Volume or Supabase Storage)"]
    end

    UI --> LocalDB
    UI --> LocalFS
    LocalDB --> Sync
    LocalFS --> Sync
    Sync -->|"HTTPS (JWT + Idempotency-Key)"| API
    API --> Ingest
    Ingest --> Obj
    Ingest --> PG
    Ingest --> Pipeline
    Pipeline --> ASR
    Pipeline --> Det
    Pipeline --> LLM
    Pipeline --> PG
    API --> Retriever
    Retriever --> PG
    Retriever --> LLM
```

## 3.3 Component Responsibilities

### 1. Mobile Application (React Native + Expo + TypeScript)
- **Why needed:** Primary capture and retrieval surface on iOS/Android from a single codebase.
- **Responsibilities:**
  - Voice capture for transcription. The kept record is the transcript; the audio file may be discarded after speech-to-text.
  - Local **SQLite** (`expo-sqlite`) storing pending uploads, offline text notes, and a read cache of recent memories/people.
  - Background upload queue with client-generated UUIDs (`client_memory_id`) and SHA-256 content hashes to prevent duplicates on retry.

### 2. Backend Service (Python + FastAPI)
- **Why needed:** Orchestrates audio transcription, multi-step extraction, entity resolution, and hybrid retrieval in one modular monolith—no microservices needed.
- **Responsibilities:**
  - **Ingestion API:** Authenticates user, stores raw audio/text immediately, marks status `captured`, returns `201 Created` fast.
  - **Processing Worker:** Runs asynchronously (in-process background queue / `arq` or Postgres-backed job table in v1) so capture is never blocked by LLM latency.
  - **Model Abstraction:** Clean interfaces for `Transcriber`, `Embedder`, and `LLMClient` so local Ollama/Qwen can be swapped for cloud models per-task without touching stored data.

### 3. PostgreSQL + `pgvector` + Full-Text Search
- **Why needed:** Single source of truth for structured records, bitemporal facts, graph edges, FTS (`GIN` index on `tsvector`), and semantic embeddings (`HNSW` index on `pgvector`).
- **RAM Note for M4 16 GB:** If running PostgreSQL + Whisper (`small`/`medium` ~1–2 GB) + Ollama Qwen (e.g., `qwen2.5:7b` or `qwen3:8b` Q4 ~5–6 GB) + SentenceTransformers (~0.5 GB) concurrently on a 16 GB MacBook Air, memory stays within ~9–11 GB if models are loaded cleanly, or ~6–7 GB if Ollama unloads idle models (`OLLAMA_KEEP_ALIVE=5m`).

### 4. File Storage
- **Why needed:** Holds photos and later documents. Voice audio is only needed until transcription finishes.
- **Options:** Local filesystem/S3-compatible MinIO for pure local Mac server, or **Supabase Storage** (private bucket with signed URLs) when hosted in the cloud.

### 5. Security & Auth
- Every table has `user_id` indexed and enforced via API authorization (and PostgreSQL Row-Level Security if using Supabase).
- Original media is never served from public URLs; only authenticated endpoints or short-lived signed URLs.
- TLS (`https://`) in transit; FileVault / disk encryption + cloud volume encryption at rest.
