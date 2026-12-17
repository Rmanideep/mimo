import { Platform } from "react-native";
import * as FileSystem from "expo-file-system/legacy";

import {
  deleteLocalMemory,
  getLastPulledAt,
  getServerUrl,
  getZeroRetentionMode,
  listLocalMemories,
  listPendingUploads,
  markEphemeralProcessed,
  markSynced,
  markSyncFailed,
  setLastPulledAt,
  upsertRemoteMemories,
} from "../db/localQueue";
import {
  ephemeralTranscribeVoice,
  fetchMemoryById,
  fetchRemoteMemories,
  uploadMemoryPhoto,
  uploadTextMemory,
  uploadVoiceMemory,
} from "./api";

export interface SyncReport {
  uploaded: number;
  failed: number;
  pulled: number;
}

/** Flush queued offline captures to the backend (or process ephemerally in Zero-Retention mode). */
export async function syncWithServer(): Promise<SyncReport> {
  const serverUrl = await getServerUrl();
  const zeroRetention = await getZeroRetentionMode();
  const pending = await listPendingUploads();

  let uploaded = 0;
  let failed = 0;

  for (const item of pending) {
    try {
      if (zeroRetention) {
        if (item.sourceType === "voice") {
          const asr = await ephemeralTranscribeVoice(serverUrl, item);
          await markEphemeralProcessed(item.clientId, asr.text);
        } else {
          await markEphemeralProcessed(item.clientId, null);
        }
      } else {
        let remote =
          item.sourceType === "voice"
            ? await uploadVoiceMemory(serverUrl, item)
            : await uploadTextMemory(serverUrl, item);
        if (item.localPhotoUri) {
          remote = await uploadMemoryPhoto(serverUrl, remote.id, item.localPhotoUri).catch(() => remote);
        }
        await markSynced(item.clientId, remote);
        if (item.sourceType === "voice" && item.localAudioUri && Platform.OS !== "web") {
          await FileSystem.deleteAsync(item.localAudioUri, { idempotent: true }).catch(() => undefined);
        }
      }
      uploaded += 1;
    } catch (err) {
      const message = err instanceof Error ? err.message : "Network error";
      await markSyncFailed(item.clientId, message);
      failed += 1;
    }
  }

  let pulled = 0;
  if (!zeroRetention) {
    try {
      const since = await getLastPulledAt();
      const { items: remotes, serverTime } = await fetchRemoteMemories(serverUrl, since);
      await upsertRemoteMemories(remotes);
      if (serverTime) {
        await setLastPulledAt(serverTime);
      }
      pulled = remotes.length;

      // Prune local voice captures that the server auto-deleted because no words were spoken
      const locals = await listLocalMemories();
      for (const local of locals) {
        if (
          local.sourceType === "voice" &&
          local.serverId &&
          !local.transcriptText &&
          local.syncStatus === "synced"
        ) {
          try {
            await fetchMemoryById(serverUrl, local.serverId);
          } catch {
            await deleteLocalMemory(local.clientId);
          }
        }
      }
    } catch {
      // Offline or unreachable server: keep local cache intact
    }
  }

  return { uploaded, failed, pulled };
}
