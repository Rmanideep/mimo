# Deliverable 6: User Interface Requirements

## 6.1 Design Ethos
- **Calm, private, typographic:** Generous whitespace, readable cards, muted neutral palette, zero streaks/badges/gamification, no generic neon-gradient AI chatbot aesthetic.
- **Voice-first speed:** Voice capture must be 1 tap from opening the app. The kept memory is the transcript.

## 6.2 Navigation Structure Evaluation
The proposed 5-tab structure (**Capture**, **Explore**, **Timeline**, **Ask AI**, **Settings**) is strong, with one refinement:
- Make **Capture** the default landing screen (or a persistent quick-capture bar/button accessible from anywhere) so the user can speak or type within 1 second of opening the app.
- Keep **Timeline** and **Explore** distinct: Timeline is strictly chronological (*"What happened in May 2026?"*), while Explore is entity/graph-centric (*People, Places, Knowledge, Emerging Themes*).

## 6.3 Core Screens & Interaction States

### 1. Capture Screen (Home)
- **Layout:** Clean canvas with a prominent **Hold/Tap to Record** voice button and an immediate **"Write a thought..."** text input.
- **Voice States:**
  - *Recording:* Live waveform, elapsed timer, **Pause/Resume**, **Discard**, and **Save** buttons. After save, speech is transcribed and the audio file may be deleted.
  - *Saved (Offline/Pending):* Immediate subtle confirmation (*"Saved locally — will process when online"* or *"Processing..."*) and return to clean state. No forced tagging modal.

### 2. Memory History & Detail Screen
- **Memory Card:** Date/time, type icon (voice/text), first 2–3 lines of text/transcript, subtle processing badge (`Pending`, `Processed`), and linked entity chips (e.g., `Rahul`, `Hyderabad`).
- **Memory Detail:**
  - **Original Source Section (Top):** Raw immutable text for notes; verbatim transcript for voice. Audio playback is not required.
  - **Verbatim Transcript:** Expandable/searchable.
  - **Extracted Knowledge (Bottom, clearly labeled "AI-Extracted"):** Entities, relationships, dates, and events with **Edit / Correct / Unlink / Delete Fact** actions.
  - **Disambiguation Banner (when needed):** *"Is 'Rahul' the same person as Rahul (Microsoft)?"* → `[Yes, link]` / `[No, different person]`.

### 3. Timeline Screen
- **Chronological Feed:** Grouped by Year → Month → Day.
- **Filter Toggle:** Switch between **Recorded Date** and **Event Date** (crucial when a user records a 2022 memory in 2026).
- **Year Summary Card (Phase 2):** Clicking a year (e.g., `2026`) opens a calm overview of key events, people met, places visited, and notes or transcripts from that year.

### 4. Explore Screen
- **Views (not rigid folders):**
  - **People:** List/search of known people, showing who they are and their personality. A person page is a profile, not a list of every mention.
  - **Places:** Cities, venues, institutions linked to events and people.
  - **Knowledge & Experiences:** Books, skills, recipes, lessons, possessions (e.g., lent items).
  - **Needs Attention (Disambiguation Queue):** Unnamed or ambiguous entities waiting for quick user confirmation.
- **Person Profile Screen:** Name, aliases, personality, relationship to you, workplace or current situation, and links to other people. It does not list every note that mentioned them.

### 5. Ask AI Screen
- **Conversational Retrieval:** Clean Q&A thread (not a generic ChatGPT clone).
- **Evidence Citations:** Every answer renders inline source pills (e.g., `[Note · Dec 14, 2026]`) that open the exact Memory Detail on tap.
- **Uncertainty & Clarification UI:** Clearly distinguishes *"From your notes:"* vs. *"Possible connection (unconfirmed):"*, and renders quick-reply chips when asking for disambiguation (*"Did you mean Rahul (College) or Rahul (Microsoft)?"*).

### 6. Settings & Privacy Controls
- Account & Sync status (pending queue count, last synced).
- AI Processing preferences (Local Ollama vs. Cloud, auto-transcribe on Wi-Fi only).
- **Data Ownership:** Export All Data (JSON of notes, transcripts, and profiles), Delete All Derived AI Data (keep originals), Delete Account.
