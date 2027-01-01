import { Platform } from "react-native";
import { getAuthSession } from "../db/localQueue";
import {
  AskResponse,
  EmotionTally,
  EntityDetail,
  EntityItem,
  FactItem,
  LocalMemoryItem,
  ReminderItem,
  RemoteMemory,
  SelfProfile,
  SourceKnowledge,
} from "../types";

async function authHeaders(extra: Record<string, string> = {}): Promise<Record<string, string>> {
  const session = await getAuthSession();
  if (session?.accessToken && !session.isOffline) {
    return { Authorization: `Bearer ${session.accessToken}`, ...extra };
  }
  return extra;
}

export async function checkHealth(serverUrl: string): Promise<boolean> {
  try {
    const res = await fetch(`${serverUrl}/health`);
    if (!res.ok) return false;
    const data = (await res.json()) as { app?: string };
    return data?.app === "Memory Palace";
  } catch {
    return false;
  }
}

export async function uploadTextMemory(
  serverUrl: string,
  item: LocalMemoryItem
): Promise<RemoteMemory> {
  const res = await fetch(`${serverUrl}/api/v1/memories/text`, {
    method: "POST",
    headers: await authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      client_id: item.clientId,
      title: item.title,
      raw_text: item.rawText ?? "",
      recorded_at: item.recordedAt,
      captured_timezone: item.capturedTimezone,
      captured_place_name: item.capturedPlaceName ?? null,
      captured_latitude: item.capturedLatitude ?? null,
      captured_longitude: item.capturedLongitude ?? null,
    }),
  });
  if (!res.ok) {
    throw new Error(`Upload failed (${res.status})`);
  }
  return (await res.json()) as RemoteMemory;
}

export async function uploadVoiceMemory(
  serverUrl: string,
  item: LocalMemoryItem
): Promise<RemoteMemory> {
  if (!item.localAudioUri) {
    throw new Error("Missing local audio URI");
  }
  const formData = new FormData();
  formData.append("client_id", item.clientId);
  if (item.title) formData.append("title", item.title);
  if (item.durationSeconds !== null) {
    formData.append("duration_seconds", String(item.durationSeconds));
  }
  formData.append("recorded_at", item.recordedAt);
  formData.append("captured_timezone", item.capturedTimezone);
  if (item.capturedPlaceName) formData.append("captured_place_name", item.capturedPlaceName);
  if (item.capturedLatitude !== undefined && item.capturedLatitude !== null) {
    formData.append("captured_latitude", String(item.capturedLatitude));
  }
  if (item.capturedLongitude !== undefined && item.capturedLongitude !== null) {
    formData.append("captured_longitude", String(item.capturedLongitude));
  }
  if (Platform.OS === "web") {
    const blob = await (await fetch(item.localAudioUri)).blob();
    formData.append("file", blob, `${item.clientId}.webm`);
  } else {
    formData.append("file", {
      uri: item.localAudioUri,
      name: `${item.clientId}.m4a`,
      type: "audio/m4a",
    } as unknown as Blob);
  }

  const res = await fetch(`${serverUrl}/api/v1/memories/voice`, {
    method: "POST",
    headers: await authHeaders(),
    body: formData,
  });
  if (!res.ok) {
    throw new Error(`Voice upload failed (${res.status})`);
  }
  return (await res.json()) as RemoteMemory;
}

export async function uploadMemoryPhoto(
  serverUrl: string,
  sourceId: string,
  photoUri: string
): Promise<RemoteMemory> {
  const formData = new FormData();
  if (Platform.OS === "web") {
    const blob = await (await fetch(photoUri)).blob();
    formData.append("file", blob, "photo.jpg");
  } else {
    formData.append("file", {
      uri: photoUri,
      name: "photo.jpg",
      type: "image/jpeg",
    } as unknown as Blob);
  }
  const res = await fetch(`${serverUrl}/api/v1/memories/${sourceId}/photo`, {
    method: "POST",
    headers: await authHeaders(),
    body: formData,
  });
  if (!res.ok) throw new Error(`Photo upload failed (${res.status})`);
  return (await res.json()) as RemoteMemory;
}

export async function fetchEmotionTally(serverUrl: string): Promise<EmotionTally> {
  const res = await fetch(`${serverUrl}/api/v1/emotions/tally`, {
    headers: await authHeaders(),
  });
  if (!res.ok) {
    throw new Error(`Failed to fetch emotion tally (${res.status})`);
  }
  return (await res.json()) as EmotionTally;
}

export async function fetchRemoteMemories(
  serverUrl: string,
  since?: string | null
): Promise<{ items: RemoteMemory[]; serverTime: string | null }> {
  const qs = since ? `limit=100&since=${encodeURIComponent(since)}` : "limit=100";
  const res = await fetch(`${serverUrl}/api/v1/memories?${qs}`, {
    headers: await authHeaders(),
  });
  if (!res.ok) {
    throw new Error(`Failed to fetch memories (${res.status})`);
  }
  const data = (await res.json()) as { items: RemoteMemory[]; server_time?: string | null };
  return { items: data.items, serverTime: data.server_time ?? null };
}

export async function updateRemoteTextMemory(
  serverUrl: string,
  serverId: string,
  updates: { title?: string | null; raw_text?: string; transcript_text?: string }
): Promise<RemoteMemory> {
  const res = await fetch(`${serverUrl}/api/v1/memories/${serverId}`, {
    method: "PATCH",
    headers: await authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(updates),
  });
  if (!res.ok) {
    throw new Error(`Update failed (${res.status})`);
  }
  return (await res.json()) as RemoteMemory;
}

export async function deleteRemoteMemory(serverUrl: string, serverId: string): Promise<void> {
  const res = await fetch(`${serverUrl}/api/v1/memories/${serverId}`, {
    method: "DELETE",
    headers: await authHeaders(),
  });
  if (!res.ok && res.status !== 404) {
    throw new Error(`Delete failed (${res.status})`);
  }
}

export async function ephemeralTranscribeVoice(
  serverUrl: string,
  item: LocalMemoryItem
): Promise<{ text: string }> {
  if (!item.localAudioUri) {
    throw new Error("Missing local audio URI");
  }
  const formData = new FormData();
  if (Platform.OS === "web") {
    const blob = await (await fetch(item.localAudioUri)).blob();
    formData.append("file", blob, `${item.clientId}.webm`);
  } else {
    formData.append("file", {
      uri: item.localAudioUri,
      name: `${item.clientId}.m4a`,
      type: "audio/m4a",
    } as unknown as Blob);
  }

  const res = await fetch(`${serverUrl}/api/v1/ephemeral/transcribe`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) {
    throw new Error(`Ephemeral transcription failed (${res.status})`);
  }
  return (await res.json()) as { text: string };
}

export async function fetchEntities(
  serverUrl: string,
  entityType?: string
): Promise<EntityItem[]> {
  const qs = entityType ? `?entity_type=${encodeURIComponent(entityType)}` : "";
  const res = await fetch(`${serverUrl}/api/v1/entities${qs}`, {
    headers: await authHeaders(),
  });
  if (!res.ok) throw new Error(`Failed to fetch entities (${res.status})`);
  return (await res.json()) as EntityItem[];
}

export async function fetchEntityDetail(
  serverUrl: string,
  entityId: string
): Promise<EntityDetail> {
  const res = await fetch(`${serverUrl}/api/v1/entities/${entityId}`, {
    headers: await authHeaders(),
  });
  if (!res.ok) throw new Error(`Failed to fetch entity detail (${res.status})`);
  return (await res.json()) as EntityDetail;
}

export async function updateEntity(
  serverUrl: string,
  entityId: string,
  updates: {
    canonical_name?: string;
    aliases?: string[];
    description?: string;
    avatar_url?: string;
    latitude?: number;
    longitude?: number;
  }
): Promise<EntityItem> {
  const res = await fetch(`${serverUrl}/api/v1/entities/${entityId}`, {
    method: "PATCH",
    headers: await authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(updates),
  });
  if (!res.ok) throw new Error(`Failed to update entity (${res.status})`);
  return (await res.json()) as EntityItem;
}

export async function addEntityFact(
  serverUrl: string,
  entityId: string,
  predicate: string,
  objectValue: string
): Promise<FactItem> {
  const res = await fetch(`${serverUrl}/api/v1/entities/${entityId}/facts`, {
    method: "POST",
    headers: await authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ predicate, object_value: objectValue }),
  });
  if (!res.ok) throw new Error(`Failed to add detail (${res.status})`);
  return (await res.json()) as FactItem;
}

export async function askMimoText(
  serverUrl: string,
  question: string,
  clarifyEntityId?: string,
  history: { role: string; text: string; source_ids?: string[] }[] = []
): Promise<AskResponse> {
  const res = await fetch(`${serverUrl}/api/v1/ask`, {
    method: "POST",
    headers: await authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      question,
      clarify_entity_id: clarifyEntityId ?? null,
      history,
    }),
  });
  if (!res.ok) throw new Error(`Ask failed (${res.status})`);
  return (await res.json()) as AskResponse;
}

export async function askMimoVoice(
  serverUrl: string,
  audioUri: string,
  history?: Array<{ role: "user" | "mimo"; text: string; source_ids?: string[] }>
): Promise<AskResponse> {
  const formData = new FormData();
  if (Platform.OS === "web") {
    const blob = await (await fetch(audioUri)).blob();
    formData.append("file", blob, "question.webm");
  } else {
    formData.append("file", {
      uri: audioUri,
      name: "question.m4a",
      type: "audio/m4a",
    } as unknown as Blob);
  }
  if (history && history.length > 0) {
    formData.append("history_json", JSON.stringify(history));
  }
  const res = await fetch(`${serverUrl}/api/v1/ask/voice`, {
    method: "POST",
    headers: await authHeaders(),
    body: formData,
  });
  if (!res.ok) throw new Error(`Voice ask failed (${res.status})`);
  return (await res.json()) as AskResponse;
}

export async function requestOtp(
  serverUrl: string,
  identifier: string,
  channel: "phone" | "gmail" | "apple"
): Promise<{ status: string; identifier: string; dev_otp_code: string }> {
  const res = await fetch(`${serverUrl}/api/v1/auth/request-otp`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ identifier, channel }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || `OTP request failed (${res.status})`);
  }
  return (await res.json()) as { status: string; identifier: string; dev_otp_code: string };
}

export async function verifyOtp(
  serverUrl: string,
  identifier: string,
  channel: "phone" | "gmail" | "apple",
  otp: string
): Promise<{
  access_token: string;
  user: {
    id: string;
    email?: string;
    phone_number?: string;
    display_name?: string | null;
    gender?: string | null;
    date_of_birth?: string | null;
    age?: number | null;
    storage_location?: string | null;
    google_drive_enabled?: boolean;
    google_drive_folder?: string | null;
  };
}> {
  const res = await fetch(`${serverUrl}/api/v1/auth/verify`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ identifier, channel, otp }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || `Verification failed (${res.status})`);
  }
  return (await res.json()) as {
    access_token: string;
    user: {
      id: string;
      email?: string;
      phone_number?: string;
      display_name?: string | null;
      gender?: string | null;
      date_of_birth?: string | null;
      age?: number | null;
      storage_location?: string | null;
      google_drive_enabled?: boolean;
      google_drive_folder?: string | null;
    };
  };
}

export async function updateUserBasics(
  serverUrl: string,
  userId: string,
  updates: {
    display_name?: string;
    gender?: string;
    date_of_birth?: string;
    storage_location?: string;
    google_drive_enabled?: boolean;
    google_drive_folder?: string;
    llm_provider?: string;
    llm_model?: string;
  }
): Promise<{
  display_name?: string | null;
  gender?: string | null;
  date_of_birth?: string | null;
  age?: number | null;
  storage_location?: string | null;
  google_drive_enabled?: boolean;
  google_drive_folder?: string | null;
  llm_provider?: string | null;
  llm_model?: string | null;
}> {
  const res = await fetch(`${serverUrl}/api/v1/auth/me?user_id=${encodeURIComponent(userId)}`, {
    method: "PATCH",
    headers: await authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(updates),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || "Could not update profile");
  }
  return (await res.json()) as {
    display_name?: string | null;
    gender?: string | null;
    date_of_birth?: string | null;
    age?: number | null;
    storage_location?: string | null;
    google_drive_enabled?: boolean;
    google_drive_folder?: string | null;
    llm_provider?: string | null;
    llm_model?: string | null;
  };
}

export async function exportPortableArchive(serverUrl: string): Promise<Record<string, unknown>> {
  const res = await fetch(`${serverUrl}/api/v1/export`, {
    headers: await authHeaders(),
  });
  if (!res.ok) throw new Error("Could not export archive");
  return (await res.json()) as Record<string, unknown>;
}

export async function ephemeralTranslate(
  serverUrl: string,
  text: string,
  targetLanguage: string
): Promise<string> {
  const res = await fetch(`${serverUrl}/api/v1/ephemeral/translate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, target_language: targetLanguage }),
  });
  if (!res.ok) throw new Error("Translation unavailable");
  const data = (await res.json()) as { translated_text: string };
  return data.translated_text;
}

export interface RelatedMemory {
  source: RemoteMemory;
  link_type: string;
  weight: number;
  reason: string | null;
  connection_reason?: string | null;
  hop_path?: string[];
}

export async function fetchRelatedMemories(
  serverUrl: string,
  sourceId: string
): Promise<RelatedMemory[]> {
  const res = await fetch(`${serverUrl}/api/v1/memories/${sourceId}/related`, {
    headers: await authHeaders(),
  });
  if (!res.ok) throw new Error("Failed to fetch related memories");
  return (await res.json()) as RelatedMemory[];
}

export async function fetchSourceKnowledge(
  serverUrl: string,
  sourceId: string
): Promise<SourceKnowledge> {
  const res = await fetch(`${serverUrl}/api/v1/memories/${sourceId}/knowledge`, {
    headers: await authHeaders(),
  });
  if (!res.ok) throw new Error("Failed to fetch extracted knowledge");
  return (await res.json()) as SourceKnowledge;
}

export async function resolveDisambiguation(
  serverUrl: string,
  candidateId: string,
  action: "link_existing" | "confirm_new",
  targetEntityId?: string
): Promise<void> {
  const res = await fetch(`${serverUrl}/api/v1/disambiguations/${candidateId}/resolve`, {
    method: "POST",
    headers: await authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ action, target_entity_id: targetEntityId ?? null }),
  });
  if (!res.ok) throw new Error("Failed to resolve identity");
}

export async function correctFact(
  serverUrl: string,
  factId: string,
  update: string | { predicate?: string; object_value?: string }
): Promise<FactItem> {
  const body =
    typeof update === "string"
      ? { object_value: update, reason: "User correction in app" }
      : { ...update, reason: "User correction in app" };
  const res = await fetch(`${serverUrl}/api/v1/facts/${factId}`, {
    method: "PATCH",
    headers: await authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error("Failed to update fact");
  return (await res.json()) as FactItem;
}

export async function deleteFact(serverUrl: string, factId: string): Promise<void> {
  const res = await fetch(`${serverUrl}/api/v1/facts/${factId}`, {
    method: "DELETE",
    headers: await authHeaders(),
  });
  if (!res.ok) throw new Error("Failed to delete fact");
}

export async function deleteRelationship(serverUrl: string, relId: string): Promise<void> {
  const res = await fetch(`${serverUrl}/api/v1/relationships/${relId}`, {
    method: "DELETE",
    headers: await authHeaders(),
  });
  if (!res.ok) throw new Error("Failed to delete relationship");
}

export async function fetchSelfProfile(serverUrl: string): Promise<SelfProfile> {
  const res = await fetch(`${serverUrl}/api/v1/self-profile`, {
    headers: await authHeaders(),
  });
  if (!res.ok) throw new Error("Failed to fetch self profile");
  return (await res.json()) as SelfProfile;
}

export async function fetchMemoryById(serverUrl: string, sourceId: string): Promise<RemoteMemory> {
  const res = await fetch(`${serverUrl}/api/v1/memories/${sourceId}`, {
    headers: await authHeaders(),
  });
  if (!res.ok) throw new Error("Failed to fetch memory");
  return (await res.json()) as RemoteMemory;
}

export async function mergeEntities(
  serverUrl: string,
  sourceEntityId: string,
  targetEntityId: string,
  reason?: string
): Promise<EntityItem> {
  const res = await fetch(`${serverUrl}/api/v1/entities/${sourceEntityId}/merge`, {
    method: "POST",
    headers: await authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ target_entity_id: targetEntityId, reason }),
  });
  if (!res.ok) throw new Error("Failed to merge person profiles");
  return (await res.json()) as EntityItem;
}

export async function fetchReminders(serverUrl: string): Promise<ReminderItem[]> {
  const res = await fetch(`${serverUrl}/api/v1/reminders?status=pending`, {
    headers: await authHeaders(),
  });
  if (!res.ok) throw new Error("Failed to fetch reminders");
  return (await res.json()) as ReminderItem[];
}

export async function updateReminderStatus(
  serverUrl: string,
  reminderId: string,
  status: "pending" | "done" | "dismissed"
): Promise<ReminderItem> {
  const res = await fetch(`${serverUrl}/api/v1/reminders/${reminderId}`, {
    method: "PATCH",
    headers: await authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ status }),
  });
  if (!res.ok) throw new Error("Failed to update reminder");
  return (await res.json()) as ReminderItem;
}
