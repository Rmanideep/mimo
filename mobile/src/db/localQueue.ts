import { Platform } from "react-native";
import type * as SQLiteTypes from "expo-sqlite";
import { EmotionTagItem, LocalMemoryItem, RemoteMemory, SyncStatus } from "../types";

const DB_NAME = "memory_palace_local.db";
const DEFAULT_SERVER_URL = "http://localhost:8000";
const WEB_MEMORIES_KEY = "memory_palace_web_memories_v2";
const WEB_SERVER_URL_KEY = "memory_palace_web_server_url";
const WEB_ZERO_RETENTION_KEY = "memory_palace_web_zero_retention";
const WEB_AUTH_KEY = "memory_palace_web_auth";
const WEB_LAST_PULLED_KEY = "memory_palace_web_last_pulled";

export interface AuthSession {
  accessToken: string;
  identifier: string;
  channel: "phone" | "gmail" | "apple";
  userId: string;
  isOffline?: boolean;
  displayName?: string | null;
  gender?: string | null;
  dateOfBirth?: string | null;
  age?: number | null;
  storageLocation?: string | null;
  googleDriveEnabled?: boolean;
  googleDriveFolder?: string | null;
  llmProvider?: string | null;
}

let dbPromise: Promise<SQLiteTypes.SQLiteDatabase> | null = null;

function readWebMemories(): LocalMemoryItem[] {
  try {
    const raw = globalThis.localStorage?.getItem(WEB_MEMORIES_KEY);
    return raw ? (JSON.parse(raw) as LocalMemoryItem[]) : [];
  } catch {
    return [];
  }
}

function writeWebMemories(items: LocalMemoryItem[]): void {
  try {
    globalThis.localStorage?.setItem(WEB_MEMORIES_KEY, JSON.stringify(items));
  } catch {
    // Ignore storage quota errors in browser preview
  }
}

async function getDb(): Promise<SQLiteTypes.SQLiteDatabase> {
  if (!dbPromise) {
    dbPromise = (async () => {
      // eslint-disable-next-line @typescript-eslint/no-require-imports
      const SQLite = require("expo-sqlite") as typeof SQLiteTypes;
      const db = await SQLite.openDatabaseAsync(DB_NAME);
      await db.execAsync(`
        PRAGMA journal_mode = WAL;
        CREATE TABLE IF NOT EXISTS memories (
          client_id TEXT PRIMARY KEY NOT NULL,
          server_id TEXT,
          source_type TEXT NOT NULL,
          title TEXT,
          raw_text TEXT,
          transcript_text TEXT,
          local_audio_uri TEXT,
          remote_audio_url TEXT,
          local_photo_uri TEXT,
          remote_photo_url TEXT,
          duration_seconds REAL,
          recorded_at TEXT NOT NULL,
          captured_timezone TEXT NOT NULL,
          sync_status TEXT NOT NULL,
          processing_status TEXT NOT NULL,
          last_error TEXT
        );
        CREATE TABLE IF NOT EXISTS app_settings (
          key TEXT PRIMARY KEY NOT NULL,
          value TEXT NOT NULL
        );
      `);
      await db.execAsync("ALTER TABLE memories ADD COLUMN local_photo_uri TEXT;").catch(() => undefined);
      await db.execAsync("ALTER TABLE memories ADD COLUMN remote_photo_url TEXT;").catch(() => undefined);
      await db.execAsync("ALTER TABLE memories ADD COLUMN captured_place_name TEXT;").catch(() => undefined);
      await db.execAsync("ALTER TABLE memories ADD COLUMN captured_latitude REAL;").catch(() => undefined);
      await db.execAsync("ALTER TABLE memories ADD COLUMN captured_longitude REAL;").catch(() => undefined);
      await db.execAsync("ALTER TABLE memories ADD COLUMN emotion_tags TEXT;").catch(() => undefined);
      return db;
    })();
  }
  return dbPromise;
}

function parseEmotionTags(raw: unknown): EmotionTagItem[] | undefined {
  if (raw == null || raw === "") return undefined;
  try {
    const parsed = typeof raw === "string" ? JSON.parse(raw) : raw;
    return Array.isArray(parsed) ? (parsed as EmotionTagItem[]) : undefined;
  } catch {
    return undefined;
  }
}

function serializeEmotionTags(tags?: EmotionTagItem[] | null): string | null {
  return tags ? JSON.stringify(tags) : null;
}

function rowToMemory(row: Record<string, unknown>): LocalMemoryItem {
  return {
    clientId: String(row.client_id),
    serverId: row.server_id ? String(row.server_id) : null,
    sourceType: row.source_type === "voice" ? "voice" : "text",
    title: row.title ? String(row.title) : null,
    rawText: row.raw_text ? String(row.raw_text) : null,
    transcriptText: row.transcript_text ? String(row.transcript_text) : null,
    emotionTags: parseEmotionTags(row.emotion_tags),
    localAudioUri: row.local_audio_uri ? String(row.local_audio_uri) : null,
    remoteAudioUrl: row.remote_audio_url ? String(row.remote_audio_url) : null,
    localPhotoUri: row.local_photo_uri ? String(row.local_photo_uri) : null,
    remotePhotoUrl: row.remote_photo_url ? String(row.remote_photo_url) : null,
    durationSeconds: typeof row.duration_seconds === "number" ? row.duration_seconds : null,
    recordedAt: String(row.recorded_at),
    capturedTimezone: String(row.captured_timezone),
    capturedPlaceName: row.captured_place_name ? String(row.captured_place_name) : null,
    capturedLatitude: typeof row.captured_latitude === "number" ? row.captured_latitude : null,
    capturedLongitude: typeof row.captured_longitude === "number" ? row.captured_longitude : null,
    syncStatus: (row.sync_status as SyncStatus) ?? "pending_upload",
    processingStatus: (row.processing_status as LocalMemoryItem["processingStatus"]) ?? "pending",
    lastError: row.last_error ? String(row.last_error) : null,
  };
}

export async function getServerUrl(): Promise<string> {
  if (Platform.OS === "web") {
    return globalThis.localStorage?.getItem(WEB_SERVER_URL_KEY) ?? DEFAULT_SERVER_URL;
  }
  const db = await getDb();
  const row = await db.getFirstAsync<{ value: string }>(
    "SELECT value FROM app_settings WHERE key = 'server_url'"
  );
  return row?.value ?? DEFAULT_SERVER_URL;
}

export async function setServerUrl(url: string): Promise<void> {
  const cleaned = url.trim().replace(/\/+$/, "");
  if (Platform.OS === "web") {
    globalThis.localStorage?.setItem(WEB_SERVER_URL_KEY, cleaned);
    return;
  }
  const db = await getDb();
  await db.runAsync(
    "INSERT INTO app_settings (key, value) VALUES ('server_url', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
    cleaned
  );
}

export async function getZeroRetentionMode(): Promise<boolean> {
  return false;
}

export async function setZeroRetentionMode(enabled: boolean): Promise<void> {
  const val = enabled ? "true" : "false";
  if (Platform.OS === "web") {
    globalThis.localStorage?.setItem(WEB_ZERO_RETENTION_KEY, val);
    return;
  }
  const db = await getDb();
  await db.runAsync(
    "INSERT INTO app_settings (key, value) VALUES ('zero_retention', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
    val
  );
}

export async function getAuthSession(): Promise<AuthSession | null> {
  if (Platform.OS === "web") {
    const raw = globalThis.localStorage?.getItem(WEB_AUTH_KEY);
    return raw ? (JSON.parse(raw) as AuthSession) : null;
  }
  const db = await getDb();
  const row = await db.getFirstAsync<{ value: string }>(
    "SELECT value FROM app_settings WHERE key = 'auth_session'"
  );
  return row ? (JSON.parse(row.value) as AuthSession) : null;
}

export async function saveAuthSession(session: AuthSession | null): Promise<void> {
  if (Platform.OS === "web") {
    if (session) globalThis.localStorage?.setItem(WEB_AUTH_KEY, JSON.stringify(session));
    else globalThis.localStorage?.removeItem(WEB_AUTH_KEY);
    return;
  }
  const db = await getDb();
  if (!session) {
    await db.runAsync("DELETE FROM app_settings WHERE key = 'auth_session'");
    return;
  }
  await db.runAsync(
    "INSERT INTO app_settings (key, value) VALUES ('auth_session', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
    JSON.stringify(session)
  );
}

export async function markEphemeralProcessed(
  clientId: string,
  transcriptText: string | null
): Promise<void> {
  if (Platform.OS === "web") {
    const updated = readWebMemories().map((m) =>
      m.clientId === clientId
        ? {
            ...m,
            transcriptText: transcriptText ?? m.transcriptText,
            syncStatus: "synced" as const,
            processingStatus: "transcribed" as const,
            lastError: null,
          }
        : m
    );
    writeWebMemories(updated);
    return;
  }
  const db = await getDb();
  await db.runAsync(
    `UPDATE memories
     SET transcript_text = COALESCE(?, transcript_text),
         sync_status = 'synced',
         processing_status = 'transcribed',
         last_error = NULL
     WHERE client_id = ?`,
    transcriptText,
    clientId
  );
}

export async function saveLocalCapture(item: LocalMemoryItem): Promise<void> {
  if (Platform.OS === "web") {
    const items = readWebMemories().filter((m) => m.clientId !== item.clientId);
    writeWebMemories([item, ...items]);
    return;
  }
  const db = await getDb();
  await db.runAsync(
    `INSERT INTO memories (
      client_id, server_id, source_type, title, raw_text, transcript_text, emotion_tags,
      local_audio_uri, remote_audio_url, local_photo_uri, remote_photo_url,
      duration_seconds, recorded_at, captured_timezone, captured_place_name,
      captured_latitude, captured_longitude, sync_status, processing_status, last_error
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(client_id) DO UPDATE SET
      title = excluded.title,
      raw_text = excluded.raw_text,
      local_photo_uri = COALESCE(excluded.local_photo_uri, memories.local_photo_uri),
      captured_place_name = COALESCE(excluded.captured_place_name, memories.captured_place_name),
      captured_latitude = COALESCE(excluded.captured_latitude, memories.captured_latitude),
      captured_longitude = COALESCE(excluded.captured_longitude, memories.captured_longitude),
      emotion_tags = COALESCE(excluded.emotion_tags, memories.emotion_tags),
      sync_status = excluded.sync_status`,
    item.clientId,
    item.serverId,
    item.sourceType,
    item.title,
    item.rawText,
    item.transcriptText,
    serializeEmotionTags(item.emotionTags),
    item.localAudioUri,
    item.remoteAudioUrl,
    item.localPhotoUri ?? null,
    item.remotePhotoUrl ?? null,
    item.durationSeconds,
    item.recordedAt,
    item.capturedTimezone,
    item.capturedPlaceName ?? null,
    item.capturedLatitude ?? null,
    item.capturedLongitude ?? null,
    item.syncStatus,
    item.processingStatus,
    item.lastError
  );
}

export async function listLocalMemories(searchQuery?: string): Promise<LocalMemoryItem[]> {
  if (Platform.OS === "web") {
    const all = readWebMemories().sort((a, b) => b.recordedAt.localeCompare(a.recordedAt));
    if (!searchQuery || !searchQuery.trim()) return all;
    const q = searchQuery.trim().toLowerCase();
    return all.filter(
      (m) =>
        m.title?.toLowerCase().includes(q) ||
        m.rawText?.toLowerCase().includes(q) ||
        m.transcriptText?.toLowerCase().includes(q)
    );
  }
  const db = await getDb();
  if (searchQuery && searchQuery.trim().length > 0) {
    const q = `%${searchQuery.trim()}%`;
    const rows = await db.getAllAsync<Record<string, unknown>>(
      `SELECT * FROM memories
       WHERE title LIKE ? OR raw_text LIKE ? OR transcript_text LIKE ?
       ORDER BY recorded_at DESC`,
      q,
      q,
      q
    );
    return rows.map(rowToMemory);
  }
  const rows = await db.getAllAsync<Record<string, unknown>>(
    "SELECT * FROM memories ORDER BY recorded_at DESC"
  );
  return rows.map(rowToMemory);
}

export async function listPendingUploads(): Promise<LocalMemoryItem[]> {
  if (Platform.OS === "web") {
    return readWebMemories().filter((m) => m.syncStatus !== "synced");
  }
  const db = await getDb();
  const rows = await db.getAllAsync<Record<string, unknown>>(
    "SELECT * FROM memories WHERE sync_status != 'synced' ORDER BY recorded_at ASC"
  );
  return rows.map(rowToMemory);
}

export async function markSynced(clientId: string, remote: RemoteMemory): Promise<void> {
  if (Platform.OS === "web") {
    const updated = readWebMemories().map((m) =>
      m.clientId === clientId
        ? {
            ...m,
            serverId: remote.id,
            transcriptText: remote.transcript_text,
            emotionTags: remote.emotion_tags ?? m.emotionTags,
            localAudioUri: remote.audio_url ? m.localAudioUri : null,
            remoteAudioUrl: remote.audio_url,
            remotePhotoUrl: remote.photo_url ?? m.remotePhotoUrl ?? null,
            syncStatus: "synced" as const,
            processingStatus: remote.processing_status,
            lastError: null,
          }
        : m
    );
    writeWebMemories(updated);
    return;
  }
  const db = await getDb();
  await db.runAsync(
    `UPDATE memories
     SET server_id = ?, transcript_text = ?, remote_audio_url = ?,
         remote_photo_url = COALESCE(?, remote_photo_url),
         emotion_tags = COALESCE(?, emotion_tags),
         sync_status = 'synced', processing_status = ?, last_error = NULL
     WHERE client_id = ?`,
    remote.id,
    remote.transcript_text,
    remote.audio_url,
    remote.photo_url ?? null,
    serializeEmotionTags(remote.emotion_tags),
    remote.processing_status,
    clientId
  );
}

export async function markSyncFailed(clientId: string, errorMessage: string): Promise<void> {
  if (Platform.OS === "web") {
    const updated = readWebMemories().map((m) =>
      m.clientId === clientId ? { ...m, syncStatus: "failed" as const, lastError: errorMessage } : m
    );
    writeWebMemories(updated);
    return;
  }
  const db = await getDb();
  await db.runAsync(
    "UPDATE memories SET sync_status = 'failed', last_error = ? WHERE client_id = ?",
    errorMessage,
    clientId
  );
}

export async function upsertRemoteMemories(remotes: RemoteMemory[]): Promise<void> {
  if (Platform.OS === "web") {
    const byId = new Map(readWebMemories().map((m) => [m.clientId, m]));
    for (const r of remotes) {
      const prev = byId.get(r.client_id);
      byId.set(r.client_id, {
        clientId: r.client_id,
        serverId: r.id,
        sourceType: r.source_type,
        title: r.title ?? prev?.title ?? null,
        rawText: r.raw_text ?? prev?.rawText ?? null,
        transcriptText: r.transcript_text ?? prev?.transcriptText ?? null,
        emotionTags:
          r.processing_status === "extracted"
            ? (r.emotion_tags ?? [])
            : (r.emotion_tags?.length ? r.emotion_tags : prev?.emotionTags),
        localAudioUri: prev?.localAudioUri ?? null,
        remoteAudioUrl: r.audio_url ?? prev?.remoteAudioUrl ?? null,
        localPhotoUri: prev?.localPhotoUri ?? null,
        remotePhotoUrl: r.photo_url ?? prev?.remotePhotoUrl ?? null,
        durationSeconds: r.duration_seconds,
        recordedAt: r.recorded_at,
        capturedTimezone: r.captured_timezone ?? "UTC",
        capturedPlaceName: r.captured_place_name ?? prev?.capturedPlaceName ?? null,
        capturedLatitude: r.captured_latitude ?? prev?.capturedLatitude ?? null,
        capturedLongitude: r.captured_longitude ?? prev?.capturedLongitude ?? null,
        syncStatus: "synced",
        processingStatus: r.processing_status,
        lastError: null,
      });
    }
    writeWebMemories(Array.from(byId.values()));
    return;
  }
  const db = await getDb();
  for (const r of remotes) {
    await db.runAsync(
      `INSERT INTO memories (
        client_id, server_id, source_type, title, raw_text, transcript_text, emotion_tags,
        local_audio_uri, remote_audio_url, remote_photo_url, duration_seconds, recorded_at,
        captured_timezone, captured_place_name, captured_latitude, captured_longitude,
        sync_status, processing_status, last_error
      ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, 'synced', ?, NULL)
      ON CONFLICT(client_id) DO UPDATE SET
        server_id = excluded.server_id,
        title = COALESCE(excluded.title, memories.title),
        raw_text = COALESCE(excluded.raw_text, memories.raw_text),
        transcript_text = COALESCE(excluded.transcript_text, memories.transcript_text),
        emotion_tags = COALESCE(excluded.emotion_tags, memories.emotion_tags),
        remote_audio_url = COALESCE(excluded.remote_audio_url, memories.remote_audio_url),
        remote_photo_url = COALESCE(excluded.remote_photo_url, memories.remote_photo_url),
        captured_place_name = COALESCE(excluded.captured_place_name, memories.captured_place_name),
        captured_latitude = COALESCE(excluded.captured_latitude, memories.captured_latitude),
        captured_longitude = COALESCE(excluded.captured_longitude, memories.captured_longitude),
        processing_status = excluded.processing_status,
        sync_status = 'synced',
        last_error = NULL`,
      r.client_id,
      r.id,
      r.source_type,
      r.title,
      r.raw_text,
      r.transcript_text,
      serializeEmotionTags(
        r.processing_status === "extracted" ? (r.emotion_tags ?? []) : r.emotion_tags
      ),
      r.audio_url,
      r.photo_url ?? null,
      r.duration_seconds,
      r.recorded_at,
      r.captured_timezone ?? "UTC",
      r.captured_place_name ?? null,
      r.captured_latitude ?? null,
      r.captured_longitude ?? null,
      r.processing_status
    );
  }
}

export async function getLastPulledAt(): Promise<string | null> {
  if (Platform.OS === "web") {
    return globalThis.localStorage?.getItem(WEB_LAST_PULLED_KEY) ?? null;
  }
  const db = await getDb();
  const row = await db.getFirstAsync<{ value: string }>(
    "SELECT value FROM app_settings WHERE key = 'last_pulled_at'"
  );
  return row?.value ?? null;
}

export async function setLastPulledAt(iso: string): Promise<void> {
  if (Platform.OS === "web") {
    globalThis.localStorage?.setItem(WEB_LAST_PULLED_KEY, iso);
    return;
  }
  const db = await getDb();
  await db.runAsync(
    "INSERT INTO app_settings (key, value) VALUES ('last_pulled_at', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
    iso
  );
}

export async function deleteLocalMemory(clientId: string): Promise<void> {
  if (Platform.OS === "web") {
    writeWebMemories(readWebMemories().filter((m) => m.clientId !== clientId));
    return;
  }
  const db = await getDb();
  await db.runAsync("DELETE FROM memories WHERE client_id = ?", clientId);
}
