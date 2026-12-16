# Deliverable 7: Competitor and Market Analysis

## 7.1 Research Scope & Methodology
Web research was conducted across the named products (**Memex, Fabric, Recall / Recall People, Recolo / Recolomind, Memoral, Recoll, Gedo**) and current 2025–2026 personal AI memory systems (**Limitless, Dot by New Computer, TwinMind, Omi, Kin, Mem.ai/MemX, Khoj, Mem0, Zep/Graphiti**).
- *Note on verification:* Capabilities below reflect public product documentation, app listings, and technical overviews found during research. Where a product's internal data model (e.g., bitemporal versioning or source-deletion cascades) is not publicly documented, it is marked as **Unverified / Unknown** rather than assumed.

## 7.2 Competitor Comparison Table

| Product | Primary Capture | Knowledge Graph & People | Temporal / Historical Evolution | Evidence & Source Preservation | Privacy & Data Ownership | Pricing / Model |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Memex** (Open-Source) | Text, voice, photos (multi-modal) | Auto-organizes into timeline cards (people, places, events) | Chronological timeline + insight trends | Local Markdown/SQLite files; original files kept | Local-first, BYO-LLM (including Ollama) | Open-source / Free (BYO API) |
| **Fabric** | Notes, PDFs, web clips, recordings, images | Visual infinite canvas + semantic search | File timestamps; not focused on self-evolution | Preserves uploaded files & web clips | Cloud-synced workspace | Freemium / SaaS subscription |
| **Mem.ai / MemX** | Text notes, voice, imports | Implicit semantic auto-linking | Weak temporal state tracking (flat notes) | Preserves notes; AI chat over notes | Cloud-hosted proprietary | SaaS subscription |
| **Khoj** | Obsidian/Emacs files, local docs, WhatsApp, web | Vector RAG + experimental graph | Document-based; no native life-state versioning | Cites local markdown/doc chunks | Self-hosted or Cloud; open-source | Open-source / Paid cloud |
| **Recall People** | Voice-first post-meeting notes | Dedicated People CRM (birthdays, preferences, events) | Interaction log per contact | Voice note + extracted profile | Mobile app (cloud-backed) | Freemium / Subscription |
| **Recolo (Recolomind)** | Meetings, calls, reading materials | Internal knowledge graph weaving conversations | Meeting/call history | Source citations in Q&A | Cloud SaaS | Subscription |
| **Memoral** | Journal entries, medical notes, recipes, ideas | Searchable personal wiki / knowledge graph + MCP | Wiki-style updates (unverified bitemporal) | Wiki pages + entries | Private encrypted wiki | App / Subscription |
| **Recoll** | Voice-first daily memory journal | Timeline + semantic search + reminders | Chronological journal | Voice + transcript | Cloud app | Freemium / Subscription |
| **Gedo** | Quick capture across iOS/Android/macOS/Web | User profile, timeline, "Lifeflowers", goals | Timeline + autobiography generator | Cites sources from memory ledger | Open-format export, account deletion | SaaS / Personal AI |
| **Kin (MyKin)** | Conversational chat & reflections | Shared memory across "AI advisor board" | Connects dots across weeks/months | Conversational memory (opaque vs. raw files) | Zero-access / biometric / local Mac option | Freemium / Subscription |
| **Dot (New Computer)** | Conversational iOS companion | Implicit psychological/preference mapping | Adapts to user over time | Chat history (not an original-media archive) | Cloud companion | Subscription |
| **Omi** | Open-source wearable pendant + phone/watch | Real-time transcripts + "Brain Maps" | Chronological memories | Audio/transcripts + app ecosystem | Open-source firmware/software; local or cloud | Free tier + Pro plan |
| **Limitless** | Pendant + desktop screen/audio | Meeting & life-stream search | Timeline of captured moments | Audio/screen recordings | Cloud + hardware (sales discontinued post-Meta acquisition) | Discontinued for new buyers |
| **Zep / Graphiti** (Infra) | Developer API / Agent memory | **Bi-temporal Knowledge Graph** | **Strong:** Tracks `valid_from` / `valid_until` | Episode-to-edge provenance | Open-source engine (Graphiti) / Zep Cloud | Developer OSS / Cloud |

## 7.3 Key Market Findings
1. **Common Features:** Frictionless voice-to-text, semantic search, and "chat with your notes" are now table stakes.
2. **Poorly Implemented Areas Across Consumer Apps:**
   - **Temporal State Evolution:** Most consumer memory apps (Mem, Dot, Kin, ChatGPT Memory) either overwrite old preferences or dump flat text chunks into vector RAG. Almost none implement true bitemporal `valid_from`/`valid_until` fact versioning (a pattern currently seen mainly in developer infrastructure like **Zep/Graphiti**).
   - **Identity Disambiguation:** Apps either silently merge people with the same name or create duplicate profiles without a clean user-confirmed disambiguation queue.
   - **Distinguishing Intentions vs. Events & Fact vs. Inference:** Most LLM summarizers flatten *"I might go to Goa"* into *"Went to Goa"* or state speculative personality traits as facts.
   - **Cross-Domain Unity:** Personal CRMs (Recall People) ignore self-knowledge and learning; journaling apps (Rosebud, Dayora) ignore structured entity/relationship graphs; PKM tools (Fabric, Obsidian) require manual upkeep.
3. **Differentiation Opportunities for Memory Palace:**
   - Combining **immutable original-source preservation** + **bitemporal knowledge graph (self + people + knowledge)** + **strict epistemic labeling (stated vs. inferred vs. uncertain)** + **zero-obligation capture** in one calm, personal-first mobile app.
4. **Assumptions to Validate:**
   - *Assumption:* Users will capture enough voice/text notes manually without ambient wearables (like Omi) for the graph to become valuable over months.
   - *Assumption:* Local 7B–8B Qwen models on 16 GB RAM can reliably extract structured bitemporal facts and relationships without excessive hallucination or latency.
