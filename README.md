# Memory Palace (Mimo)

A lifelong, AI-powered personal memory archive that keeps the notes and transcripts you capture, organizes them into interconnected temporal knowledge graphs, and enables evidence-linked natural-language retrieval. Voice is a way to capture a memory; the kept record is the text.

## Repository Structure

- `docs/` — Product Understanding, PRD, System Architecture, Data Model, AI Spec, UI Requirements, Competitor Analysis, Roadmap, and Open Questions.
- `backend/` — Python + FastAPI backend, SQLAlchemy data model (PostgreSQL + `pgvector` / SQLite dev fallback), note storage, and Whisper transcription pipeline.
- `mobile/` — React Native + Expo (TypeScript) mobile app with local SQLite offline capture queue, voice capture, timeline, and people profiles.

## Quick Start (Local Backend)

1. Start PostgreSQL + `pgvector` (optional for quick SQLite dev, recommended for full setup):
   ```bash
   docker compose up -d
   ```
2. Run the FastAPI backend:
   ```bash
   cd backend
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev]"
   uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
   ```
3. Run backend tests:
   ```bash
   cd backend && pytest
   ```

## Quick Start (Mobile App)

```bash
cd mobile
npm install
npx expo start
```
