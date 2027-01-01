export type SourceType = "voice" | "text";

export type SyncStatus = "pending_upload" | "synced" | "failed";

export type ProcessingStatus =
  | "pending"
  | "transcribing"
  | "transcribed"
  | "extracting"
  | "extracted"
  | "failed";

export type PlutchikEmotion =
  | "joy"
  | "trust"
  | "fear"
  | "surprise"
  | "sadness"
  | "disgust"
  | "anger"
  | "anticipation";

export interface EmotionTagItem {
  emotion: PlutchikEmotion | string;
  excerpt: string;
  experience?: string;
}

export interface EmotionTally {
  counts: Partial<Record<PlutchikEmotion, number>>;
  total: number;
  distinct: number;
  tagged_memories: number;
  pending_memories: number;
}

export interface LocalMemoryItem {
  clientId: string;
  serverId: string | null;
  sourceType: SourceType;
  title: string | null;
  rawText: string | null;
  transcriptText: string | null;
  emotionTags?: EmotionTagItem[];
  localAudioUri: string | null;
  remoteAudioUrl: string | null;
  localPhotoUri?: string | null;
  remotePhotoUrl?: string | null;
  durationSeconds: number | null;
  recordedAt: string;
  capturedTimezone: string;
  capturedPlaceName?: string | null;
  capturedLatitude?: number | null;
  capturedLongitude?: number | null;
  syncStatus: SyncStatus;
  processingStatus: ProcessingStatus;
  lastError: string | null;
}

export interface RemoteMemory {
  id: string;
  client_id: string;
  source_type: SourceType;
  title: string | null;
  mime_type: string | null;
  duration_seconds: number | null;
  raw_text: string | null;
  transcript_text: string | null;
  has_audio: boolean;
  audio_url: string | null;
  has_photo?: boolean;
  photo_url?: string | null;
  content_hash: string;
  recorded_at: string;
  captured_timezone: string | null;
  captured_place_name?: string | null;
  captured_latitude?: number | null;
  captured_longitude?: number | null;
  processing_status: ProcessingStatus;
  processing_error: string | null;
  emotion_tags?: EmotionTagItem[];
  created_at: string;
}

export interface EntityItem {
  id: string;
  entity_type: string;
  canonical_name: string;
  aliases: string[];
  is_named: boolean;
  is_self: boolean;
  description: string | null;
  avatar_url: string | null;
  latitude: number | null;
  longitude: number | null;
  created_at: string;
}

export interface FactItem {
  id: string;
  subject_entity_id: string;
  predicate: string;
  object_value: string;
  epistemic_status: string;
  valid_from: string;
  valid_until: string | null;
  source_id: string;
}

export interface RelationshipItem {
  id: string;
  from_entity_id: string;
  from_entity_name: string;
  to_entity_id: string;
  to_entity_name: string;
  relation_type: string;
  epistemic_status: string;
  source_id: string;
}

export interface EntityDetail {
  entity: EntityItem;
  facts: FactItem[];
  relationships: RelationshipItem[];
  sources: RemoteMemory[];
}

export interface EvidenceCitation {
  source_id: string;
  source_type: SourceType;
  recorded_at: string;
  excerpt: string;
  epistemic_status: string;
}

export interface PalaceStep {
  wing: "time" | "people" | "earth" | "self" | "knowledge" | string;
  label: string;
}

export interface AskResponse {
  answer: string;
  status: "answered" | "needs_clarification" | "not_found";
  transcribed_question?: string | null;
  citations: EvidenceCitation[];
  clarification_options: EntityItem[];
  palace_route?: PalaceStep[];
}

export interface DisambiguationItem {
  id: string;
  mention_text: string;
  entity_type: string;
  provisional_entity_id: string;
  candidates: EntityItem[];
  source_id: string;
  status: string;
}

export interface SourceKnowledge {
  facts: FactItem[];
  relationships: RelationshipItem[];
  disambiguations: DisambiguationItem[];
}

export interface SelfProfile {
  personality?: string[];
  development: { id: string; label: string; value: string; since: string; is_current: boolean }[];
  likes: string[];
  dislikes: string[];
  habits: string[];
  possessions: { item: string; note: string }[];
  family?: { role: string; name: string }[];
  portrait?: { label: string; value: string }[];
}

export interface ReminderItem {
  id: string;
  source_id: string;
  title: string;
  raw_time_phrase: string | null;
  due_at: string | null;
  status: "pending" | "done" | "dismissed";
  created_at: string;
}
