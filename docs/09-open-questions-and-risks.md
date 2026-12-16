# Deliverable 9: Open Questions, Assumptions, and Risks

## 9.1 Key Risks & Technical Trade-Offs

1. **Local-First (MacBook Air M4 16 GB) vs. Cloud-First Backend**
   - *Trade-off:* Running FastAPI + Postgres + Whisper + Ollama Qwen on your MacBook Air M4 costs \$0/month and keeps raw memories on your own hardware, **but** mobile capture away from home requires either (a) Tailscale/VPN to your Mac when it's awake, or (b) queuing locally on the phone until you're back on home Wi-Fi. A small cloud Postgres/Storage instance (e.g., Supabase) + local or cloud AI syncs anywhere 24/7, at a modest monthly cost.
2. **16 GB Unified Memory Contention on M4**
   - *Risk:* Running `whisper` (`medium` ~1.5 GB) + `qwen2.5:7b` / `qwen3:8b` (~5.5 GB) + `sentence-transformers` (~0.5 GB) + PostgreSQL + macOS/Xcode/Expo simulator simultaneously can push 16 GB RAM into swap.
   - *Mitigation:* Use `faster-whisper` (`small.en` or `base` / quantized `int8`), run Ollama with `OLLAMA_KEEP_ALIVE=3m` so ASR and LLM don't stay resident together unnecessarily, and process jobs sequentially in a single worker queue.
3. **End-to-End Encryption (E2EE) vs. Server-Side AI Processing**
   - *Trade-off:* True zero-knowledge E2EE means the server cannot read plaintext to run Whisper, embeddings, or LLM extraction. For v1, **encryption in transit (TLS) + encryption at rest + strict per-user auth (or running the entire backend locally on your own Mac)** gives strong practical privacy without breaking server-side AI pipelines. True E2EE would require all AI/embeddings to run on-device (not feasible for complex 8B extraction on mobile yet).
4. **Local 7B–8B Qwen Extraction Accuracy**
   - *Risk:* Smaller local models can struggle with subtle bitemporal distinctions (*"met in 2022, recorded in 2026"*) and strict JSON adherence compared to frontier cloud models.
   - *Mitigation:* Keep the `LLMClient` abstracted behind an interface, build a 20-case golden evaluation suite in Milestone 2, and measure local Qwen accuracy before deciding if any step needs an optional cloud fallback.
5. **Source Deletion vs. Derived Knowledge**
   - *Consequence:* If a user deletes a source, facts supported *only* by that source must be retracted/deleted; facts corroborated by multiple sources must stay, with only the deleted source's provenance link removed.

## 9.2 Assumptions Currently Made (Pending Your Confirmation)
- **Single-user v1:** Authentication will still be modeled cleanly (`user_id` on every table), but v1 UX won't include signup flows, billing, or team features.
- **Voice + Text first:** Photo and PDF capture are deferred to Milestone 5 so Milestone 1–4 focus on nailing memory extraction and retrieval.
- **No literal 3D Mind Palace UI** in v1.

## 9.3 Unresolved Questions (To Resolve One at a Time)
1. **Hosting & Sync Topology for v1:** Should the v1 backend (FastAPI + Postgres + Whisper + Ollama) run **locally on your MacBook Air M4** (accessed via LAN/Tailscale, with offline phone queue when away), or **hosted in the cloud** (e.g., Supabase + a small backend)?
2. **Primary Mobile Platform:** Which physical phone will you dogfood v1 on first (**iOS** or **Android**)?
3. **AI Processing Mode:** Should extraction/Q&A be **100% local (Ollama/Qwen)** in v1 even if quality is slightly lower than frontier models, or **local-first with an optional cloud LLM toggle** for hard queries?
4. **Data Backup Strategy:** For a lifelong archive, how should automated backups be stored (e.g., encrypted local Time Machine/external SSD vs. private cloud bucket)?
5. **Initial Data Import:** Do you want to start with a completely empty archive in v1, or import existing notes/voice memos right away?
