import React, { useEffect, useRef, useState } from "react";
import { Alert, Animated, Platform, Pressable, ScrollView, StyleSheet, Switch, Text, TextInput, View } from "react-native";
import * as FileSystem from "expo-file-system";

import {
  AuthSession,
  getServerUrl,
  saveAuthSession,
} from "../db/localQueue";
import {
  exportPortableArchive,
  fetchReminders,
  updateReminderStatus,
  updateUserBasics,
} from "../services/api";
import { syncWithServer } from "../services/sync";
import { Rise } from "../components/Rise";
import { theme } from "../theme";
import { EmotionTally, ReminderItem } from "../types";
import { feel, loadSoundsPreference, setSoundsEnabled, soundsAreOn } from "../utils/feel";
import { PLUTCHIK_WHEEL, PlutchikEmotion } from "../utils/plutchik";

interface Props {
  session: AuthSession;
  emotionTally?: EmotionTally | null;
  onSessionUpdated: (next: AuthSession) => void;
  onSynced: () => void;
  onSignOut: () => void;
}

const GENDERS = ["Male", "Female", "Non-binary", "Prefer not to say"] as const;

function computeAge(dobStr?: string | null): number | null {
  if (!dobStr || !/^\d{4}-\d{2}-\d{2}$/.test(dobStr.trim())) return null;
  const dob = new Date(dobStr.trim());
  if (Number.isNaN(dob.getTime())) return null;
  const now = new Date();
  let age = now.getFullYear() - dob.getFullYear();
  const m = now.getMonth() - dob.getMonth();
  if (m < 0 || (m === 0 && now.getDate() < dob.getDate())) age -= 1;
  return age >= 0 && age < 130 ? age : null;
}

function ReminderLine({
  reminder,
  index,
  onDone,
}: {
  reminder: ReminderItem;
  index: number;
  onDone: (id: string) => void;
}) {
  const opacity = useRef(new Animated.Value(0)).current;
  const shift = useRef(new Animated.Value(8)).current;
  const when = (reminder.raw_time_phrase || "").trim();
  const dueNow = /^now$/i.test(when);

  useEffect(() => {
    Animated.parallel([
      Animated.timing(opacity, { toValue: 1, duration: 280, delay: index * 45, useNativeDriver: true }),
      Animated.timing(shift, { toValue: 0, duration: 280, delay: index * 45, useNativeDriver: true }),
    ]).start();
  }, [index, opacity, shift]);

  const finish = () => {
    feel("success");
    Animated.parallel([
      Animated.timing(opacity, { toValue: 0, duration: 180, useNativeDriver: true }),
      Animated.timing(shift, { toValue: -10, duration: 180, useNativeDriver: true }),
    ]).start(() => onDone(reminder.id));
  };

  return (
    <Animated.View
      style={[
        styles.reminderRow,
        index === 0 && styles.reminderFirst,
        { opacity, transform: [{ translateY: shift }] },
      ]}
    >
      <View style={styles.reminderCopy}>
        <Text style={styles.reminderTitle}>{reminder.title}</Text>
        {when ? <Text style={[styles.reminderWhen, dueNow && styles.reminderNow]}>{when}</Text> : null}
      </View>
      <Pressable style={styles.donePill} onPress={finish}>
        <Text style={styles.donePillText}>Done</Text>
      </Pressable>
    </Animated.View>
  );
}

export function ProfileScreen({ session, emotionTally, onSessionUpdated, onSynced, onSignOut }: Props) {
  const [reminders, setReminders] = useState<ReminderItem[]>([]);
  const [showPrefs, setShowPrefs] = useState(false);

  // Edit Profile fields inside Settings drawer
  const [editName, setEditName] = useState(session.displayName ?? "");
  const [editGender, setEditGender] = useState(session.gender ?? "");
  const [editDob, setEditDob] = useState(session.dateOfBirth ?? "");
  const [editStorageLoc, setEditStorageLoc] = useState(
    session.storageLocation ??
    (Platform.OS === "web" ? "Local Browser Vault" : FileSystem.documentDirectory || "App Sandbox Vault")
  );
  const [editDriveEnabled, setEditDriveEnabled] = useState(Boolean(session.googleDriveEnabled));
  const [editDriveFolder, setEditDriveFolder] = useState(
    session.googleDriveFolder ?? "Mimo Memory Palace"
  );
  const [editModel, setEditModel] = useState(session.llmProvider || "auto");
  const [soundsOn, setSoundsOn] = useState(soundsAreOn());

  const loadData = async () => {
    const url = await getServerUrl();
    try {
      const remList = await fetchReminders(url);
      setReminders(remList);
    } catch {
      // Quietly keep empty state if offline
    }
  };

  const handleCompleteReminder = async (id: string) => {
    setReminders((prev) => prev.filter((r) => r.id !== id));
    try {
      const url = await getServerUrl();
      await updateReminderStatus(url, id, "done");
    } catch {
      // Offline
    }
  };

  useEffect(() => {
    loadData();
    loadSoundsPreference().then(setSoundsOn).catch(() => undefined);
  }, []);

  const handleSaveProfile = async () => {
    const cleanedUrl = await getServerUrl();

    const computedAge = computeAge(editDob);
    let nextSession: AuthSession = {
      ...session,
      displayName: editName.trim() || null,
      gender: editGender || null,
      dateOfBirth: editDob.trim() || null,
      age: computedAge,
      storageLocation: editStorageLoc.trim() || null,
      googleDriveEnabled: editDriveEnabled,
      googleDriveFolder: editDriveFolder.trim() || "Mimo Memory Palace",
      llmProvider: editModel,
    };

    if (!session.isOffline) {
      try {
        const res = await updateUserBasics(cleanedUrl, session.userId, {
          display_name: editName.trim() || undefined,
          gender: editGender || undefined,
          date_of_birth: editDob.trim() || undefined,
          storage_location: editStorageLoc.trim() || undefined,
          google_drive_enabled: editDriveEnabled,
          google_drive_folder: editDriveFolder.trim() || undefined,
          llm_provider: editModel,
        });
        nextSession = {
          ...nextSession,
          displayName: res.display_name ?? nextSession.displayName,
          gender: res.gender ?? nextSession.gender,
          dateOfBirth: res.date_of_birth ?? nextSession.dateOfBirth,
          age: res.age ?? computedAge,
          storageLocation: res.storage_location ?? nextSession.storageLocation,
          googleDriveEnabled: res.google_drive_enabled ?? nextSession.googleDriveEnabled,
          googleDriveFolder: res.google_drive_folder ?? nextSession.googleDriveFolder,
          llmProvider: res.llm_provider ?? nextSession.llmProvider,
        };
      } catch (err) {
        Alert.alert("Profile Update", err instanceof Error ? err.message : "Could not save to server.");
      }
    }

    await saveAuthSession(nextSession);
    onSessionUpdated(nextSession);
    await syncWithServer();
    await loadData();
    onSynced();
    feel("success");
    setShowPrefs(false);
  };

  const handleExportBackup = async () => {
    try {
      const url = await getServerUrl();
      const archive = await exportPortableArchive(url);
      const jsonStr = JSON.stringify(archive, null, 2);
      const fileName = `mimo-backup-${new Date().toISOString().slice(0, 10)}.json`;

      if (Platform.OS === "web" && typeof document !== "undefined") {
        const blob = new Blob([jsonStr], { type: "application/json" });
        const href = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = href;
        a.download = fileName;
        a.click();
        URL.revokeObjectURL(href);
        return;
      }

      if (FileSystem.documentDirectory) {
        const outUri = `${FileSystem.documentDirectory}${fileName}`;
        await FileSystem.writeAsStringAsync(outUri, jsonStr);
        Alert.alert("Backup Saved", `Saved to ${outUri}`);
      }
    } catch (err) {
      Alert.alert("Backup", err instanceof Error ? err.message : "Could not export archive.");
    }
  };

  const displayTitle = session.displayName || session.identifier;
  const initial = displayTitle.slice(0, 1).toUpperCase();
  const providerLabel =
    session.channel === "apple" ? "Apple ID" : session.channel === "gmail" ? "Google" : "Mobile";
  const rankedEmotions = (Object.keys(PLUTCHIK_WHEEL) as PlutchikEmotion[])
    .map((emotion) => ({
      emotion,
      count: emotionTally?.counts?.[emotion] ?? 0,
      swatch: PLUTCHIK_WHEEL[emotion],
    }))
    .filter((row) => row.count > 0)
    .sort((a, b) => b.count - a.count);
  const tallyMax = rankedEmotions[0]?.count ?? 0;

  const liveAge = computeAge(editDob) ?? session.age ?? null;
  const subtitleParts = [
    providerLabel,
    session.age ? `${session.age} yrs` : null,
    session.gender || null,
  ].filter(Boolean);

  return (
    <ScrollView style={styles.container} contentContainerStyle={styles.content}>
      {/* Top Bar: Editorial Title + Settings Gear */}
      <View style={styles.topRow}>
        <Text style={styles.headlineMuted}>
          Your <Text style={styles.headlineBold}>Profile.</Text>
        </Text>
        <Pressable
          style={[styles.gearBtn, showPrefs && styles.gearBtnActive]}
          onPress={() => {
            feel("tap");
            setShowPrefs((v) => !v);
          }}
        >
          <Text style={[styles.gearGlyph, showPrefs && { color: "#FFFFFF" }]}>⚙</Text>
        </Pressable>
      </View>

      <View style={styles.identityCard}>
        <View style={styles.avatar}>
          <Text style={styles.avatarText}>{initial}</Text>
        </View>
        <View style={styles.identityCopy}>
          <Text style={styles.accountId} numberOfLines={1}>
            {displayTitle}
          </Text>
          {subtitleParts.length > 0 ? (
            <Text style={styles.accountSub}>{subtitleParts.join(" · ")}</Text>
          ) : null}
        </View>
        <Pressable style={styles.signOutPill} onPress={onSignOut}>
          <Text style={styles.signOutText}>Sign out</Text>
        </Pressable>
      </View>

      {/* Settings & Edit Profile Drawer */}
      {showPrefs ? (
        <Rise>
        <View style={styles.card}>
          <Text style={styles.sectionKicker}>FEEL</Text>
          <View style={styles.dobRow}>
            <View style={{ flex: 1, gap: 2 }}>
              <Text style={styles.prefLabel}>Soft sounds</Text>
              <Text style={styles.quietSmall}>A quiet tick as you move. A small chime when something is kept.</Text>
            </View>
            <Switch
              value={soundsOn}
              onValueChange={(next) => {
                setSoundsOn(next);
                void setSoundsEnabled(next).then(() => {
                  if (next) feel("success");
                });
              }}
            />
          </View>

          <Text style={[styles.sectionKicker, { marginTop: 4 }]}>EDIT PROFILE</Text>

          <TextInput
            style={styles.input}
            value={editName}
            onChangeText={setEditName}
            placeholder="Your name"
            placeholderTextColor={theme.colors.textMuted}
          />

          <View style={styles.genderRow}>
            {GENDERS.map((g) => (
              <Pressable
                key={g}
                style={[styles.genderChip, editGender === g && styles.genderChipActive]}
                onPress={() => setEditGender(g)}
              >
                <Text style={[styles.genderText, editGender === g && styles.genderTextActive]}>
                  {g}
                </Text>
              </Pressable>
            ))}
          </View>

          <View style={styles.dobRow}>
            <Text style={styles.prefLabel}>Date of Birth (YYYY-MM-DD)</Text>
            {liveAge !== null ? <Text style={styles.ageBadge}>Age {liveAge}</Text> : null}
          </View>
          <TextInput
            style={styles.input}
            value={editDob}
            onChangeText={setEditDob}
            placeholder="2001-05-14"
            placeholderTextColor={theme.colors.textMuted}
          />

          <Text style={[styles.sectionKicker, { marginTop: 4 }]}>MODEL</Text>
          <View style={styles.genderRow}>
            {[
              ["auto", "Auto"],
              ["ollama", "On this Mac"],
              ["gemini", "Gemini"],
              ["openrouter", "OpenRouter"],
            ].map(([value, label]) => (
              <Pressable
                key={value}
                style={[styles.genderChip, editModel === value && styles.genderChipActive]}
                onPress={() => setEditModel(value)}
              >
                <Text style={[styles.genderText, editModel === value && styles.genderTextActive]}>
                  {label}
                </Text>
              </Pressable>
            ))}
          </View>

          <Text style={[styles.sectionKicker, { marginTop: 4 }]}>STORAGE & GOOGLE DRIVE</Text>
          <TextInput
            style={styles.input}
            value={editStorageLoc}
            onChangeText={setEditStorageLoc}
            placeholder="Device storage location"
            placeholderTextColor={theme.colors.textMuted}
          />
          <View style={styles.dobRow}>
            <Text style={styles.prefLabel}>Google Drive Backups</Text>
            <Switch value={editDriveEnabled} onValueChange={setEditDriveEnabled} />
          </View>
          {editDriveEnabled ? (
            <TextInput
              style={styles.input}
              value={editDriveFolder}
              onChangeText={setEditDriveFolder}
              placeholder="Mimo Memory Palace"
              placeholderTextColor={theme.colors.textMuted}
            />
          ) : null}

          <Pressable style={styles.saveBtn} onPress={handleSaveProfile}>
            <Text style={styles.saveBtnText}>Save Profile</Text>
          </Pressable>
          <Pressable style={styles.exportBtn} onPress={handleExportBackup}>
            <Text style={styles.exportBtnText}>Download Backup (.json)</Text>
          </Pressable>
        </View>
        </Rise>
      ) : null}

      <View style={styles.card}>
        <Text style={styles.sectionKicker}>
          Feelings{emotionTally?.total ? `  ${emotionTally.total}` : ""}
        </Text>
        {rankedEmotions.length === 0 ? (
          <Text style={styles.quietText}>
            Feelings appear here after a note is tagged. Nothing is added until then.
          </Text>
        ) : (
          rankedEmotions.map((row) => (
            <View key={row.emotion} style={styles.tallyRow}>
              <View style={[styles.tallyDot, { backgroundColor: row.swatch.color }]} />
              <Text style={[styles.tallyLabel, { color: row.swatch.ink }]}>{row.swatch.label}</Text>
              <View style={styles.tallyTrack}>
                <View
                  style={[
                    styles.tallyFill,
                    {
                      width: `${Math.max(12, Math.round((row.count / tallyMax) * 100))}%`,
                      backgroundColor: row.swatch.color,
                    },
                  ]}
                />
              </View>
              <Text style={styles.tallyCount}>{row.count}</Text>
            </View>
          ))
        )}
      </View>

      <View style={styles.card}>
        <Text style={styles.sectionKicker}>
          Reminders{reminders.length > 0 ? `  ${reminders.length}` : ""}
        </Text>
        {reminders.length === 0 ? (
          <Text style={styles.quietText}>
            Say "Remind me to..." in a note and it will wait here.
          </Text>
        ) : (
          reminders.map((reminder, index) => (
            <ReminderLine
              key={reminder.id}
              reminder={reminder}
              index={index}
              onDone={handleCompleteReminder}
            />
          ))
        )}
      </View>
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: theme.colors.background },
  content: { paddingHorizontal: 24, paddingTop: 18, paddingBottom: 128, gap: 16 },
  topRow: { flexDirection: "row", alignItems: "center", justifyContent: "space-between" },
  headlineMuted: {
    ...theme.type.h1,
    fontFamily: theme.fonts.sans,
    fontWeight: "400",
    color: theme.colors.textMuted,
  },
  headlineBold: { fontWeight: "700", color: theme.colors.textPrimary },
  gearBtn: {
    width: 36,
    height: 36,
    borderRadius: 18,
    ...theme.glassPill,
    alignItems: "center",
    justifyContent: "center",
  },
  gearBtnActive: { backgroundColor: theme.colors.textPrimary, borderColor: theme.colors.textPrimary },
  gearGlyph: { fontSize: 16, color: theme.colors.textSecondary },
  identityCard: {
    flexDirection: "row",
    alignItems: "center",
    gap: 14,
    ...theme.glassCard,
    borderRadius: 28,
    paddingVertical: 16,
    paddingHorizontal: 16,
  },
  identityCopy: { flex: 1, gap: 3 },
  avatar: {
    width: 56,
    height: 56,
    borderRadius: 28,
    backgroundColor: "#F2F7F4",
    borderWidth: 1,
    borderColor: "#D8E5DD",
    alignItems: "center",
    justifyContent: "center",
  },
  avatarText: { fontSize: 24, fontWeight: "700", fontFamily: theme.fonts.serif, color: theme.colors.accentSage },
  accountId: {
    fontSize: 22,
    lineHeight: 28,
    fontFamily: theme.fonts.serif,
    color: theme.colors.textPrimary,
  },
  accountSub: { fontSize: 13, lineHeight: 18, color: theme.colors.textSecondary },
  signOutPill: {
    paddingHorizontal: 12,
    paddingVertical: 7,
    borderRadius: theme.radius.pill,
    backgroundColor: "rgba(255,255,255,0.72)",
  },
  signOutText: { fontSize: 12, fontWeight: "600", color: theme.colors.textSecondary },
  exportBtn: {
    backgroundColor: theme.colors.surfaceMuted,
    borderRadius: theme.radius.pill,
    paddingVertical: 11,
    alignItems: "center",
  },
  exportBtnText: { color: theme.colors.textPrimary, fontSize: 13, fontWeight: "600" },
  tallyRow: {
    flexDirection: "row",
    alignItems: "center",
    gap: 8,
  },
  tallyDot: { width: 8, height: 8, borderRadius: 4 },
  tallyLabel: { width: 96, fontSize: 13, fontWeight: "700" },
  tallyTrack: {
    flex: 1,
    height: 8,
    borderRadius: 999,
    backgroundColor: "rgba(22, 23, 21, 0.06)",
    overflow: "hidden",
  },
  tallyFill: { height: 8, borderRadius: 999 },
  tallyCount: {
    width: 24,
    textAlign: "right",
    fontSize: 12,
    fontWeight: "700",
    color: theme.colors.textSecondary,
  },
  reminderRow: {
    flexDirection: "row",
    alignItems: "center",
    gap: 12,
    borderTopWidth: StyleSheet.hairlineWidth,
    borderTopColor: "rgba(22, 23, 21, 0.08)",
    paddingTop: 12,
  },
  reminderFirst: { borderTopWidth: 0, paddingTop: 2 },
  reminderCopy: { flex: 1, gap: 3 },
  reminderTitle: {
    fontSize: 17,
    lineHeight: 23,
    fontFamily: theme.fonts.serif,
    color: theme.colors.textPrimary,
  },
  reminderWhen: {
    fontSize: 11,
    fontWeight: "700",
    letterSpacing: 0.7,
    textTransform: "uppercase",
    color: theme.colors.textMuted,
  },
  reminderNow: { color: theme.colors.accentSage },
  donePill: {
    backgroundColor: "#F2F7F4",
    paddingHorizontal: 14,
    paddingVertical: 8,
    borderRadius: theme.radius.pill,
  },
  donePillText: { fontSize: 13, fontWeight: "700", color: theme.colors.accentSage },
  card: {
    ...theme.glassCard,
    borderRadius: 28,
    padding: 18,
    gap: 12,
  },
  sectionKicker: {
    fontSize: 11,
    fontWeight: "700",
    letterSpacing: 1.1,
    textTransform: "uppercase",
    color: theme.colors.textMuted,
  },
  genderRow: { flexDirection: "row", flexWrap: "wrap", gap: 6 },
  genderChip: {
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: theme.radius.pill,
    backgroundColor: theme.colors.background,
    borderWidth: 1,
    borderColor: theme.colors.border,
  },
  genderChipActive: { backgroundColor: theme.colors.textPrimary, borderColor: theme.colors.textPrimary },
  genderText: { fontSize: 11, fontWeight: "600", color: theme.colors.textSecondary },
  genderTextActive: { color: "#FFFFFF" },
  dobRow: { flexDirection: "row", justifyContent: "space-between", alignItems: "center" },
  ageBadge: {
    fontSize: 11,
    fontWeight: "700",
    color: theme.colors.accentSage,
    backgroundColor: theme.colors.accentSoft,
    paddingHorizontal: 9,
    paddingVertical: 3,
    borderRadius: theme.radius.pill,
  },
  quietText: {
    fontSize: 14,
    fontStyle: "italic",
    fontFamily: theme.fonts.serif,
    color: theme.colors.textMuted,
    lineHeight: 20,
  },
  quietSmall: {
    fontSize: 12,
    fontStyle: "italic",
    fontFamily: theme.fonts.serif,
    color: theme.colors.textMuted,
  },
  growthItem: { flexDirection: "row", gap: 10 },
  growthDotCol: { alignItems: "center", width: 12, paddingTop: 5 },
  growthDot: { width: 8, height: 8, borderRadius: 4 },
  growthLine: { flex: 1, width: 1, backgroundColor: theme.colors.border, marginTop: 4 },
  growthLabel: { fontSize: 11, fontWeight: "600", color: theme.colors.textMuted, textTransform: "uppercase" },
  growthValue: { fontSize: 15, fontFamily: theme.fonts.serif, color: theme.colors.textPrimary, lineHeight: 21 },
  twoColRow: { flexDirection: "row", gap: 10 },
  halfCard: {
    flex: 1,
    borderWidth: 1,
    borderRadius: 20,
    padding: 14,
    gap: 8,
  },
  chipWrap: { flexDirection: "row", flexWrap: "wrap", gap: 6 },
  likeChip: {
    backgroundColor: "#FFFFFF",
    paddingHorizontal: 10,
    paddingVertical: 5,
    borderRadius: theme.radius.pill,
  },
  likeChipText: { fontSize: 12, fontWeight: "600", color: theme.colors.accentSage },
  dislikeChip: {
    backgroundColor: "#FFFFFF",
    paddingHorizontal: 10,
    paddingVertical: 5,
    borderRadius: theme.radius.pill,
  },
  dislikeChipText: { fontSize: 12, fontWeight: "600", color: theme.colors.danger },
  ownChip: {
    backgroundColor: theme.colors.background,
    borderWidth: 1,
    borderColor: theme.colors.border,
    borderRadius: 12,
    paddingHorizontal: 12,
    paddingVertical: 7,
  },
  ownChipTitle: { fontSize: 13, fontWeight: "600", color: theme.colors.textPrimary },
  ownChipMeta: { fontSize: 10, color: theme.colors.textMuted, textTransform: "uppercase" },
  habitChip: {
    backgroundColor: theme.colors.accentSoft,
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: theme.radius.pill,
  },
  habitText: { fontSize: 13, fontWeight: "600", color: theme.colors.accentSage },
  switchRow: { flexDirection: "row", alignItems: "center", justifyContent: "space-between" },
  prefLabel: { fontSize: 13, fontWeight: "600", color: theme.colors.textPrimary },
  input: {
    borderWidth: 1,
    borderColor: theme.colors.border,
    borderRadius: theme.radius.md,
    paddingHorizontal: 12,
    paddingVertical: 9,
    fontSize: 13,
    color: theme.colors.textPrimary,
    backgroundColor: theme.colors.background,
    ...theme.webNoOutline,
  },
  saveBtn: {
    backgroundColor: theme.colors.textPrimary,
    paddingVertical: 11,
    borderRadius: theme.radius.pill,
    alignItems: "center",
  },
  saveBtnText: { color: "#FFFFFF", fontSize: 13, fontWeight: "600" },
});
