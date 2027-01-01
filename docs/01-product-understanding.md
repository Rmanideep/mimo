# Deliverable 1: Product Understanding Document

## 1.1 What Memory Palace Is
**Memory Palace** is a lifelong, AI-assisted personal memory archive and retrieval system. It acts as an external extension of an individual's biological memory: a private, chronological, and interconnected record of lived experiences, people met, relationships, knowledge learned, decisions made, and how the user's thinking and life evolve over years or decades.

Crucially, **the AI is not the memory**.
- **The original archive** (raw text notes and voice transcripts, plus later photos and documents) is the permanent source of truth. Voice is a capture method. After transcription, the audio file does not need to be kept.
- **The knowledge graphs** (Self-Knowledge, People & Relationships, Knowledge & Experience) organize extracted facts, entities, and temporal states.
- **The retrieval engine** combines deterministic database queries, graph traversal, temporal filtering, and semantic search.
- **The AI assistant** is a grounded conversational interface that plans retrieval and synthesizes answers strictly from retrieved evidence—never from hallucinated priors.

## 1.2 What Problem It Solves
Human memory is reconstructive and lossy. Over years, people forget:
- Who they met, who introduced them, and what they discussed.
- Small practical details (books lent out, advice received, recipes, places visited).
- Why they made major life or career decisions, and what they believed at age 20 vs. 25 vs. 35.

Existing tools fragment this life record across voice memos, Apple/Google Notes, photo libraries, chat histories, PDFs, and calendars. Even when data is saved, it sits in disconnected silos without temporal context, entity resolution, or cross-domain linking—making natural questions like *"Who did Rahul say lives in Goa and works in hospitality?"* or *"How did my thinking about entrepreneurship change between 2026 and 2028?"* impossible to answer without manual digging.

## 1.3 Who It Is For
- **Initial Primary User:** The founder (personal use on a single account to capture real memories, test retrieval quality over months/years, and refine the system).
- **Future Target Users:** Individuals who want a private, portable, decades-long personal archive—students, researchers, founders, professionals, travelers, and anyone who values preserving their actual lived history without forced journaling habits.

## 1.4 How It Differs from Existing Categories
| Category | What It Does | Why It Falls Short for Memory Palace |
| :--- | :--- | :--- |
| **Conventional Diary / Journal** (Day One, Apple Journal, Rosebud) | Encourages daily entries, streaks, mood prompts, or reflection exercises. | Creates guilt and friction; treats memories as isolated chronological posts rather than a connected entity/relationship graph. |
| **Note-Taking / PKM** (Notion, Obsidian, Apple Notes) | Requires manual folders, tags, backlinks, and taxonomy maintenance. | Forces the user to organize their mind *before* capturing; breaks down during busy life periods. |
| **Personal CRM** (Clay, Monica, Recall People) | Tracks contacts, birthdays, and follow-ups. | Isolates people from the user's own evolving self-knowledge, learning, and broader life timeline. |
| **Generic AI Chatbot** (ChatGPT Memory, Claude) | Stores flat, opaque "memory snippets" that overwrite old preferences. | Lacks source provenance, destroys historical states when facts change, and blends model priors with user facts. |

## 1.5 What the User Experience Should Feel Like
- **Calm, private, and unhurried:** No streaks, no gamification, no cluttered dashboards, no "AI hype" styling.
- **Zero-friction capture:** Open app → speak or type → save. A 15-second voice note while walking or a 2-sentence thought at midnight is first-class. Silence for three weeks is normal and unpunished.
- **Blank mind at day one:** No onboarding personality quizzes or forced categories. Understanding emerges organically from accumulated evidence.
- **Trustworthy and inspectable:** Every answer shows *why* the system believes it, linking back to the transcript or note—and clearly separating confirmed facts from tentative inferences.

## 1.6 What the System Must Never Do
1. **Never overwrite or destroy original notes or transcripts** with AI summaries, edits, or re-interpretations. Audio may be discarded after the transcript is saved.
2. **Never invent a memory, person, date, or relationship** to give a satisfying answer. If it wasn't recorded, say so honestly.
3. **Never present an inference or weak pattern as a confirmed fact.**
4. **Never force daily journaling, streaks, or mandatory categorization.**
5. **Never silently merge two people** just because they share a first name.
6. **Never treat an intention or future plan** (*"I'm going to Goa next week"*) as a completed event.
7. **Never run covert, always-listening background recording** by default.
8. **Never lock user data into a proprietary AI provider** or use private memories for model training without explicit informed consent.
