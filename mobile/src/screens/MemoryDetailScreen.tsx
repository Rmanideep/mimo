import React, { useEffect, useState } from "react";
import {
  Alert,
  Image,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
} from "react-native";

import * as ImagePicker from "expo-image-picker";

import { deleteLocalMemory, getServerUrl, saveLocalCapture } from "../db/localQueue";
import {
  deleteRemoteMemory,
  fetchMemoryById,
  fetchRelatedMemories,
  fetchSourceKnowledge,
  RelatedMemory,
  resolveDisambiguation,
  updateRemoteTextMemory,
  uploadMemoryPhoto,
} from "../services/api";
import { ExperienceTag } from "../components/ExperienceTag";
import { theme } from "../theme";
import { feel } from "../utils/feel";
import { LocalMemoryItem, SourceKnowledge } from "../types";

interface Props {
  memory: LocalMemoryItem;
  onBack: () => void;
  onChanged: () => void;
}

export function MemoryDetailScreen({ memory, onBack, onChanged }: Props) {
  const [editing, setEditing] = useState(false);
  const [saving, setSaving] = useState(false);
  const [editTitle, setEditTitle] = useState(memory.title ?? "");
  const [editText, setEditText] = useState(
    memory.sourceType === "voice" ? (memory.transcriptText ?? "") : (memory.rawText ?? "")
  );

  const [knowledge, setKnowledge] = useState<SourceKnowledge | null>(null);
  const [related, setRelated] = useState<RelatedMemory[]>([]);
  const [photoUri, setPhotoUri] = useState<string | null>(memory.localPhotoUri ?? null);
  const [emotionTags, setEmotionTags] = useState(memory.emotionTags);

  useEffect(() => {
    if (memory.localPhotoUri) {
      setPhotoUri(memory.localPhotoUri);
      return;
    }
    if (memory.remotePhotoUrl) {
      getServerUrl()
        .then((url) => setPhotoUri(`${url}${memory.remotePhotoUrl}`))
        .catch(() => undefined);
    }
  }, [memory.localPhotoUri, memory.remotePhotoUrl]);

  const loadKnowledge = async () => {
    if (!memory.serverId) return;
    try {
      const url = await getServerUrl();
      setKnowledge(await fetchSourceKnowledge(url, memory.serverId));
      setRelated(await fetchRelatedMemories(url, memory.serverId));
      const remote = await fetchMemoryById(url, memory.serverId);
      if (remote.emotion_tags) setEmotionTags(remote.emotion_tags);
    } catch {
      // Offline or not yet extracted
    }
  };

  useEffect(() => {
    loadKnowledge();
  }, [memory.serverId]);

  const handleAttachPhoto = async () => {
    const res = await ImagePicker.launchImageLibraryAsync({
      mediaTypes: ["images"],
      allowsEditing: true,
      quality: 0.75,
      base64: true,
    });
    if (res.canceled || !res.assets?.[0]) return;
    const asset = res.assets[0];
    const uri = asset.base64 ? `data:image/jpeg;base64,${asset.base64}` : asset.uri;
    setPhotoUri(uri);
    const updated: LocalMemoryItem = { ...memory, localPhotoUri: uri };
    await saveLocalCapture(updated);
    if (memory.serverId) {
      try {
        const url = await getServerUrl();
        const remote = await uploadMemoryPhoto(url, memory.serverId, uri);
        await saveLocalCapture({ ...updated, remotePhotoUrl: remote.photo_url ?? updated.remotePhotoUrl });
      } catch {
        // Keep local photo if offline
      }
    }
    onChanged();
  };

  const handleSaveEdit = async () => {
    if (saving) return;
    const trimmedText = editText.trim();
    if (!trimmedText) {
      Alert.alert("Empty Memory", "Memory text cannot be empty.");
      return;
    }
    setSaving(true);
    try {
      const isVoice = memory.sourceType === "voice";
      const updated: LocalMemoryItem = {
        ...memory,
        title: editTitle.trim() || null,
        rawText: isVoice ? memory.rawText : trimmedText,
        transcriptText: isVoice ? trimmedText : memory.transcriptText,
      };
      await saveLocalCapture(updated);
      if (memory.serverId) {
        try {
          const serverUrl = await getServerUrl();
          const remote = await updateRemoteTextMemory(serverUrl, memory.serverId, {
            title: updated.title,
            ...(isVoice ? { transcript_text: trimmedText } : { raw_text: trimmedText }),
          });
          updated.serverId = remote.id;
          updated.rawText = remote.raw_text ?? updated.rawText;
          updated.transcriptText = remote.transcript_text ?? updated.transcriptText;
          await saveLocalCapture(updated);
        } catch {
          // Offline
        }
      }
      setEditing(false);
      onChanged();
      onBack();
    } finally {
      setSaving(false);
    }
  };

  const handleResolveIdentity = async (
    candidateId: string,
    action: "link_existing" | "confirm_new",
    targetId?: string
  ) => {
    try {
      const url = await getServerUrl();
      await resolveDisambiguation(url, candidateId, action, targetId);
      await loadKnowledge();
      onChanged();
    } catch {
      Alert.alert("Disambiguation", "Could not update identity right now.");
    }
  };

  const executeDelete = async () => {
    await deleteLocalMemory(memory.clientId);
    if (memory.serverId) {
      try {
        const serverUrl = await getServerUrl();
        await deleteRemoteMemory(serverUrl, memory.serverId);
      } catch {
        // Offline
      }
    }
    onChanged();
    onBack();
  };

  const handleDelete = () => {
    if (Platform.OS === "web") {
      if (globalThis.confirm?.("Remove this memory from your archive?")) {
        void executeDelete();
      }
      return;
    }
    Alert.alert("Delete Memory", "Remove this memory from your archive?", [
      { text: "Cancel", style: "cancel" },
      { text: "Delete", style: "destructive", onPress: () => void executeDelete() },
    ]);
  };

  return (
    <ScrollView style={styles.container} contentContainerStyle={styles.content}>
      <View style={styles.topBar}>
        <Pressable
          onPress={() => {
            feel("tap");
            onBack();
          }}
        >
          <Text style={styles.backText}>← Back</Text>
        </Pressable>
        <View style={styles.row}>
          <Pressable
            onPress={() => {
              setEditTitle(memory.title ?? "");
              setEditText(
                memory.sourceType === "voice" ? (memory.transcriptText ?? "") : (memory.rawText ?? "")
              );
              setEditing((v) => !v);
            }}
          >
            <Text style={styles.backText}>{editing ? "Cancel" : "Edit"}</Text>
          </Pressable>
          <Pressable onPress={handleDelete}>
            <Text style={styles.deleteText}>Delete</Text>
          </Pressable>
        </View>
      </View>

      <Text style={styles.metaText}>
        {new Date(memory.recordedAt).toLocaleString()} · {memory.sourceType.toUpperCase()}
      </Text>
      <ExperienceTag memory={{ emotionTags }} />

      {photoUri ? (
        <View style={styles.photoCard}>
          <Image source={{ uri: photoUri }} style={styles.photoImage} resizeMode="cover" />
        </View>
      ) : null}

      <Pressable style={styles.photoAttachBtn} onPress={handleAttachPhoto}>
        <Text style={styles.photoAttachText}>{photoUri ? "Change Photo" : "+ Add Photo"}</Text>
      </Pressable>

      {editing ? (
        <View style={styles.card}>
          <Text style={styles.sectionLabel}>
            {memory.sourceType === "voice" ? "Edit Transcript" : "Edit Memory"}
          </Text>
          <TextInput
            style={styles.input}
            placeholder="Title (optional)"
            placeholderTextColor={theme.colors.textMuted}
            value={editTitle}
            onChangeText={setEditTitle}
          />
          <TextInput
            style={[styles.input, styles.textArea]}
            multiline
            placeholder="Memory text..."
            placeholderTextColor={theme.colors.textMuted}
            value={editText}
            onChangeText={setEditText}
          />
          <View style={styles.row}>
            <Pressable style={styles.secondaryBtn} onPress={() => setEditing(false)}>
              <Text style={styles.secondaryBtnText}>Cancel</Text>
            </Pressable>
            <Pressable style={styles.primaryBtn} onPress={handleSaveEdit} disabled={saving}>
              <Text style={styles.primaryBtnText}>
                {saving ? "Saving..." : "Save Changes"}
              </Text>
            </Pressable>
          </View>
        </View>
      ) : (
        <>
          {memory.title ? <Text style={styles.title}>{memory.title}</Text> : null}

          {memory.sourceType === "voice" ? (
            <View style={styles.card}>
              <Text style={styles.sectionLabel}>Exact Transcription</Text>
              <Text style={styles.bodyText}>
                {memory.transcriptText ??
                  (memory.processingStatus === "transcribing" || memory.processingStatus === "pending"
                    ? "Transcribing..."
                    : `Status: ${memory.processingStatus}`)}
              </Text>
            </View>
          ) : (
            <View style={styles.card}>
              <Text style={styles.sectionLabel}>Original Note</Text>
              <Text style={styles.bodyText}>{memory.rawText}</Text>
            </View>
          )}

          {/* Disambiguation Queue for this Memory */}
          {knowledge?.disambiguations.map((cand) => (
            <View key={cand.id} style={styles.disambigCard}>
              <Text style={styles.sectionLabel}>Needs Confirmation</Text>
              <Text style={styles.disambigText}>
                Which "{cand.mention_text}" is this?
              </Text>
              <View style={styles.chipWrap}>
                {cand.candidates.map((opt) => (
                  <Pressable
                    key={opt.id}
                    style={styles.chip}
                    onPress={() => handleResolveIdentity(cand.id, "link_existing", opt.id)}
                  >
                    <Text style={styles.chipText}>{opt.canonical_name}</Text>
                  </Pressable>
                ))}
                <Pressable
                  style={styles.chipMuted}
                  onPress={() => handleResolveIdentity(cand.id, "confirm_new")}
                >
                  <Text style={styles.chipMutedText}>Different Person</Text>
                </Pressable>
              </View>
            </View>
          ))}

          {related.length > 0 ? (
            <View style={styles.card}>
              <Text style={styles.sectionLabel}>Connected memories</Text>
              {related.map((item) => (
                <View key={item.source.id} style={styles.relatedRow}>
                  <Text style={styles.bodyText}>
                    {item.source.raw_text || item.source.transcript_text || item.source.title || "Linked memory"}
                  </Text>
                  <Text style={styles.relatedReason}>
                    {item.connection_reason || item.reason || item.link_type}
                  </Text>
                </View>
              ))}
            </View>
          ) : null}

          <Pressable style={styles.secondaryBtn} onPress={() => setEditing(true)}>
            <Text style={styles.secondaryBtnText}>
              {memory.sourceType === "text" ? "Edit Note" : "Edit Title"}
            </Text>
          </Pressable>
        </>
      )}
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: theme.colors.background },
  content: { padding: theme.spacing.lg, gap: theme.spacing.md },
  topBar: { flexDirection: "row", justifyContent: "space-between", alignItems: "center" },
  backText: { fontSize: 16, fontWeight: "600", color: theme.colors.accentSage },
  deleteText: { fontSize: 15, fontWeight: "500", color: theme.colors.danger },
  metaText: { fontSize: 13, color: theme.colors.textMuted },
  title: { fontSize: 22, fontWeight: "600", fontFamily: theme.fonts.serif, color: theme.colors.textPrimary },
  card: {
    ...theme.glassCard,
    borderRadius: theme.radius.lg,
    padding: theme.spacing.md,
    gap: 10,
  },
  disambigCard: {
    backgroundColor: theme.colors.warningSoft,
    borderWidth: 1,
    borderColor: "#E9D4A8",
    borderRadius: theme.radius.lg,
    padding: theme.spacing.md,
    gap: 10,
  },
  disambigText: { fontSize: 15, fontWeight: "600", color: theme.colors.textPrimary },
  chipWrap: { flexDirection: "row", flexWrap: "wrap", gap: 8 },
  chip: {
    backgroundColor: theme.colors.surface,
    paddingHorizontal: 12,
    paddingVertical: 7,
    borderRadius: theme.radius.pill,
  },
  chipText: { fontSize: 13, fontWeight: "600", color: theme.colors.accentSage },
  chipMuted: {
    backgroundColor: theme.colors.surfaceMuted,
    paddingHorizontal: 12,
    paddingVertical: 7,
    borderRadius: theme.radius.pill,
  },
  chipMutedText: { fontSize: 13, fontWeight: "500", color: theme.colors.textSecondary },
  sectionLabel: {
    fontSize: 11,
    fontWeight: "700",
    letterSpacing: 1.2,
    color: theme.colors.textSecondary,
    textTransform: "uppercase",
  },
  bodyText: { fontSize: 16, lineHeight: 24, fontFamily: theme.fonts.serif, color: theme.colors.textPrimary },
  playBtn: {
    backgroundColor: theme.colors.accentSoft,
    paddingVertical: 14,
    borderRadius: theme.radius.md,
    alignItems: "center",
  },
  playBtnText: { color: theme.colors.accentSage, fontWeight: "600", fontSize: 15 },
  durationText: { fontSize: 13, color: theme.colors.textMuted },
  factRow: {
    flexDirection: "row",
    alignItems: "center",
    borderTopWidth: 1,
    borderTopColor: theme.colors.border,
    paddingTop: 8,
    gap: 8,
  },
  factPred: { fontSize: 11, fontWeight: "600", color: theme.colors.textMuted, textTransform: "uppercase" },
  factVal: { fontSize: 15, color: theme.colors.textPrimary },
  correctLink: { fontSize: 12, fontWeight: "600", color: theme.colors.accentSage },
  factEditBox: { gap: 8, paddingTop: 6 },
  relLine: { fontSize: 14, color: theme.colors.textSecondary, paddingTop: 4 },
  input: {
    borderWidth: 1,
    borderColor: theme.colors.border,
    borderRadius: theme.radius.sm,
    padding: 10,
    fontSize: 15,
    ...theme.webNoOutline,
  },
  textArea: { minHeight: 120, textAlignVertical: "top" },
  row: { flexDirection: "row", gap: 10 },
  primaryBtn: {
    backgroundColor: theme.colors.accent,
    paddingVertical: 12,
    paddingHorizontal: 18,
    borderRadius: theme.radius.md,
  },
  primaryBtnText: { color: "#FFFFFF", fontWeight: "600" },
  secondaryBtn: {
    backgroundColor: theme.colors.surfaceMuted,
    paddingVertical: 12,
    paddingHorizontal: 18,
    borderRadius: theme.radius.md,
    alignItems: "center",
  },
  secondaryBtnText: { color: theme.colors.textPrimary, fontWeight: "500" },
  photoCard: {
    borderRadius: 20,
    overflow: "hidden",
    backgroundColor: theme.colors.surface,
    borderWidth: 1,
    borderColor: theme.colors.border,
  },
  photoImage: {
    width: "100%",
    height: 220,
  },
  photoAttachBtn: {
    alignSelf: "flex-start",
    ...theme.glassPill,
    borderRadius: theme.radius.pill,
    paddingHorizontal: 14,
    paddingVertical: 7,
  },
  photoAttachText: {
    fontSize: 12,
    fontWeight: "600",
    color: theme.colors.textPrimary,
  },
  relatedRow: {
    gap: 4,
    paddingTop: 8,
    borderTopWidth: 1,
    borderTopColor: theme.colors.border,
  },
  relatedReason: {
    fontSize: 13,
    color: theme.colors.textSecondary,
  },
});
