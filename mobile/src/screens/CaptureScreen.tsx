import React, { useEffect, useRef, useState } from "react";
import {
  ActivityIndicator,
  Alert,
  Animated,
  Easing,
  Image,
  Platform,
  Pressable,
  StyleSheet,
  Text,
  TextInput,
  View,
} from "react-native";
import {
  RecordingPresets,
  requestRecordingPermissionsAsync,
  setAudioModeAsync,
  useAudioRecorder,
} from "expo-audio";
import * as Crypto from "expo-crypto";
import * as FileSystem from "expo-file-system/legacy";
import * as ImagePicker from "expo-image-picker";
import Svg, {
  Circle,
  Defs,
  Ellipse,
  LinearGradient,
  Path,
  RadialGradient,
  Rect,
  Stop,
} from "react-native-svg";

import { saveLocalCapture } from "../db/localQueue";
import { syncWithServer } from "../services/sync";
import { theme } from "../theme";
import { LocalMemoryItem } from "../types";
import { feel } from "../utils/feel";

interface Props {
  onSaved: () => void;
}

const ORB_DIAMETER = 196;

async function captureDistrictLocation(): Promise<{
  placeName: string | null;
  lat: number | null;
  lon: number | null;
}> {
  try {
    const geo = (globalThis as unknown as { navigator?: { geolocation?: Geolocation } }).navigator
      ?.geolocation;
    if (!geo) return { placeName: null, lat: null, lon: null };
    const pos = await new Promise<GeolocationPosition>((resolve, reject) => {
      geo.getCurrentPosition(resolve, reject, { timeout: 2500, maximumAge: 300000 });
    });
    const lat = Number(pos.coords.latitude.toFixed(2));
    const lon = Number(pos.coords.longitude.toFixed(2));
    let placeName: string | null = null;
    try {
      const res = await fetch(
        `https://nominatim.openstreetmap.org/reverse?format=json&lat=${lat}&lon=${lon}&zoom=10`
      );
      if (res.ok) {
        const data = (await res.json()) as {
          address?: { state_district?: string; county?: string; city?: string; town?: string; state?: string };
        };
        const a = data.address;
        const rawPlace = a?.city || a?.town || a?.state_district || a?.county || a?.state || null;
        placeName = rawPlace ? rawPlace.replace(/\s+district$/i, "").trim() : null;
      }
    } catch {
      // Keep lat/lon even if reverse geocoding fails offline
    }
    return { placeName, lat, lon };
  } catch {
    return { placeName: null, lat: null, lon: null };
  }
}

export function CaptureScreen({ onSaved }: Props) {
  const [mode, setMode] = useState<"voice" | "text">("voice");
  const [noteText, setNoteText] = useState("");
  const [isSavingText, setIsSavingText] = useState(false);
  const [attachedPhotoUri, setAttachedPhotoUri] = useState<string | null>(null);

  const recorder = useAudioRecorder(RecordingPresets.HIGH_QUALITY);
  const [isRecording, setIsRecording] = useState(false);
  const [isPaused, setIsPaused] = useState(false);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  // Independent multi-axis animations so colors visibly swim & swirl inside the 3D orb
  const cyanOrbit = useRef(new Animated.Value(0)).current;
  const pinkDrift = useRef(new Animated.Value(0)).current;
  const violetDrift = useRef(new Animated.Value(0)).current;
  const orbBreath = useRef(new Animated.Value(0)).current;

  useEffect(() => {
    const fast = isRecording && !isPaused;
    const l1 = Animated.loop(
      Animated.timing(cyanOrbit, {
        toValue: 1,
        duration: fast ? 3200 : 7500,
        easing: Easing.linear,
        useNativeDriver: true,
      })
    );
    const l2 = Animated.loop(
      Animated.sequence([
        Animated.timing(pinkDrift, {
          toValue: 1,
          duration: fast ? 1800 : 4200,
          easing: Easing.inOut(Easing.sin),
          useNativeDriver: true,
        }),
        Animated.timing(pinkDrift, {
          toValue: 0,
          duration: fast ? 1800 : 4200,
          easing: Easing.inOut(Easing.sin),
          useNativeDriver: true,
        }),
      ])
    );
    const l3 = Animated.loop(
      Animated.sequence([
        Animated.timing(violetDrift, {
          toValue: 1,
          duration: fast ? 2200 : 5000,
          easing: Easing.inOut(Easing.sin),
          useNativeDriver: true,
        }),
        Animated.timing(violetDrift, {
          toValue: 0,
          duration: fast ? 2200 : 5000,
          easing: Easing.inOut(Easing.sin),
          useNativeDriver: true,
        }),
      ])
    );
    const l4 = Animated.loop(
      Animated.sequence([
        Animated.timing(orbBreath, {
          toValue: 1,
          duration: fast ? 850 : 2200,
          easing: Easing.inOut(Easing.sin),
          useNativeDriver: true,
        }),
        Animated.timing(orbBreath, {
          toValue: 0,
          duration: fast ? 850 : 2200,
          easing: Easing.inOut(Easing.sin),
          useNativeDriver: true,
        }),
      ])
    );

    l1.start();
    l2.start();
    l3.start();
    l4.start();
    return () => {
      l1.stop();
      l2.stop();
      l3.stop();
      l4.stop();
    };
  }, [isRecording, isPaused, cyanOrbit, pinkDrift, violetDrift, orbBreath]);

  useEffect(() => {
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
    };
  }, []);

  const startTimer = () => {
    if (timerRef.current) clearInterval(timerRef.current);
    timerRef.current = setInterval(() => setElapsedSeconds((prev) => prev + 1), 1000);
  };

  const stopTimer = () => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
  };

  const startRecording = async () => {
    try {
      const permission = await requestRecordingPermissionsAsync();
      if (!permission.granted) {
        Alert.alert("Microphone Permission", "Please enable microphone access to record.");
        return;
      }
      await setAudioModeAsync({ allowsRecording: true, playsInSilentMode: true });
      await recorder.prepareToRecordAsync();
      recorder.record();
      setIsRecording(true);
      setIsPaused(false);
      setElapsedSeconds(0);
      setStatusMessage(null);
      feel("open");
      startTimer();
    } catch (err) {
      Alert.alert("Recording Error", err instanceof Error ? err.message : "Could not start recording.");
    }
  };

  const togglePauseRecording = async () => {
    if (!isRecording) return;
    if (isPaused) {
      recorder.record();
      setIsPaused(false);
      startTimer();
    } else {
      recorder.pause();
      setIsPaused(true);
      stopTimer();
    }
  };

  const discardRecording = async () => {
    if (!isRecording) return;
    stopTimer();
    await recorder.stop();
    const uri = recorder.uri;
    if (uri && Platform.OS !== "web") {
      await FileSystem.deleteAsync(uri, { idempotent: true });
    }
    setIsRecording(false);
    setIsPaused(false);
    setElapsedSeconds(0);
  };

  const saveRecording = async () => {
    if (!isRecording) return;
    try {
      stopTimer();
      await recorder.stop();
      const tempUri = recorder.uri;
      const duration = elapsedSeconds;
      setIsRecording(false);
      setIsPaused(false);
      setElapsedSeconds(0);
      if (!tempUri) return;

      const loc = await captureDistrictLocation();
      const clientId = Crypto.randomUUID();
      let permanentUri = tempUri;
      if (Platform.OS !== "web" && FileSystem.documentDirectory) {
        const audioDir = `${FileSystem.documentDirectory}vault/`;
        await FileSystem.makeDirectoryAsync(audioDir, { intermediates: true });
        permanentUri = `${audioDir}${clientId}.m4a`;
        await FileSystem.moveAsync({ from: tempUri, to: permanentUri });
      }

      const item: LocalMemoryItem = {
        clientId,
        serverId: null,
        sourceType: "voice",
        title: null,
        rawText: null,
        transcriptText: null,
        localAudioUri: permanentUri,
        remoteAudioUrl: null,
        localPhotoUri: attachedPhotoUri,
        remotePhotoUrl: null,
        durationSeconds: duration,
        recordedAt: new Date().toISOString(),
        capturedTimezone: Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC",
        capturedPlaceName: loc.placeName,
        capturedLatitude: loc.lat,
        capturedLongitude: loc.lon,
        syncStatus: "pending_upload",
        processingStatus: "pending",
        lastError: null,
      };
      await saveLocalCapture(item);
      setAttachedPhotoUri(null);
      feel("success");
      setStatusMessage("Saved · Whisper transcribing");
      onSaved();

      const report = await syncWithServer();
      setStatusMessage(report.failed > 0 ? "Saved offline" : "Saved & synced");
      onSaved();
      if (report.failed === 0) {
        setTimeout(() => {
          syncWithServer().then(onSaved).catch(() => undefined);
        }, 3500);
      }
    } catch (err) {
      Alert.alert("Save Error", err instanceof Error ? err.message : "Could not save recording.");
    }
  };

  const pickCapturePhoto = async () => {
    const res = await ImagePicker.launchImageLibraryAsync({
      mediaTypes: ["images"],
      allowsEditing: true,
      quality: 0.75,
      base64: true,
    });
    if (res.canceled || !res.assets?.[0]) return;
    const asset = res.assets[0];
    const uri = asset.base64 ? `data:image/jpeg;base64,${asset.base64}` : asset.uri;
    setAttachedPhotoUri(uri);
  };

  const saveTextNote = async () => {
    const trimmed = noteText.trim();
    if (!trimmed) return;
    setIsSavingText(true);
    try {
      const loc = await captureDistrictLocation();
      const item: LocalMemoryItem = {
        clientId: Crypto.randomUUID(),
        serverId: null,
        sourceType: "text",
        title: null,
        rawText: trimmed,
        transcriptText: null,
        localAudioUri: null,
        remoteAudioUrl: null,
        localPhotoUri: attachedPhotoUri,
        remotePhotoUrl: null,
        durationSeconds: null,
        recordedAt: new Date().toISOString(),
        capturedTimezone: Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC",
        capturedPlaceName: loc.placeName,
        capturedLatitude: loc.lat,
        capturedLongitude: loc.lon,
        syncStatus: "pending_upload",
        processingStatus: "transcribed",
        lastError: null,
      };
      await saveLocalCapture(item);
      setNoteText("");
      setAttachedPhotoUri(null);
      setMode("voice");
      feel("success");
      onSaved();
      const report = await syncWithServer();
      setStatusMessage(report.failed > 0 ? "Saved offline" : "Saved & synced");
      onSaved();
      if (report.failed === 0) {
        setTimeout(() => {
          syncWithServer().then(onSaved).catch(() => undefined);
        }, 3500);
      }
    } finally {
      setIsSavingText(false);
    }
  };

  if (mode === "text") {
    return (
      <View style={styles.noteContainer}>
        <View style={styles.noteTopBar}>
          <Pressable
            style={styles.pillBtn}
            onPress={() => {
              feel("tap");
              setMode("voice");
            }}
          >
            <Text style={styles.pillText}>Voice</Text>
          </Pressable>
        </View>
        <View style={styles.mainCard}>
          <TextInput
            style={styles.textArea}
            placeholder="Write freely..."
            placeholderTextColor={theme.colors.textMuted}
            multiline
            autoFocus
            value={noteText}
            onChangeText={setNoteText}
          />
          {attachedPhotoUri ? (
            <View style={styles.photoPreviewChip}>
              <Image source={{ uri: attachedPhotoUri }} style={styles.photoThumb} />
              <Text style={styles.photoLabel}>Photo attached</Text>
              <Pressable onPress={() => setAttachedPhotoUri(null)} style={styles.photoRemoveBtn}>
                <Text style={styles.photoRemoveText}>✕</Text>
              </Pressable>
            </View>
          ) : null}
          <View style={styles.noteFooterRow}>
            <Pressable style={styles.pillBtn} onPress={pickCapturePhoto}>
              <Text style={styles.pillText}>{attachedPhotoUri ? "Change Photo" : "+ Photo"}</Text>
            </Pressable>
            <Pressable
              style={[styles.savePillBtn, (!noteText.trim() || isSavingText) && styles.disabled]}
              disabled={!noteText.trim() || isSavingText}
              onPress={saveTextNote}
            >
              {isSavingText ? (
                <ActivityIndicator color="#FFFFFF" />
              ) : (
                <Text style={styles.savePillText}>Save</Text>
              )}
            </Pressable>
          </View>
        </View>
      </View>
    );
  }

  const orbScale = orbBreath.interpolate({
    inputRange: [0, 1],
    outputRange: isRecording && !isPaused ? [0.97, 1.06] : [0.985, 1.025],
  });
  const cyanRotate = cyanOrbit.interpolate({ inputRange: [0, 1], outputRange: ["0deg", "360deg"] });
  const cyanShiftX = pinkDrift.interpolate({ inputRange: [0, 1], outputRange: [-18, 22] });
  const pinkShiftY = pinkDrift.interpolate({ inputRange: [0, 1], outputRange: [-22, 18] });
  const pinkScale = pinkDrift.interpolate({ inputRange: [0, 1], outputRange: [0.9, 1.22] });
  const violetShiftX = violetDrift.interpolate({ inputRange: [0, 1], outputRange: [20, -24] });
  const violetShiftY = violetDrift.interpolate({ inputRange: [0, 1], outputRange: [18, -16] });

  return (
    <View style={styles.fullStage}>
      {/* Top Editorial Header (iPhone-aligned) */}
      <View style={styles.header}>
        <Text style={styles.headlineMuted}>
          Capture <Text style={styles.headlineBold}>More.</Text>
        </Text>
        <Text style={styles.headlineMuted}>
          Remember <Text style={styles.headlineBold}>Better.</Text>
        </Text>

        <View style={styles.pillRow}>
          <Pressable style={[styles.pillBtn, styles.pillBtnActive]} onPress={() => setMode("voice")}>
            <Text style={[styles.pillText, styles.pillTextActive]}>Voice</Text>
          </Pressable>
          <Pressable
            style={styles.pillBtn}
            onPress={() => {
              feel("tap");
              setMode("text");
            }}
          >
            <Text style={styles.pillText}>Note</Text>
          </Pressable>
        </View>
      </View>

      <Text style={styles.listeningLabel}>
        {isRecording ? (isPaused ? "Paused" : "Listening...") : statusMessage ?? " "}
      </Text>

      {/* True 3D Glass Sphere with Independently Drifting Internal Aurora Colors */}
      <Pressable
        style={styles.orbTouch}
        onPress={isRecording ? saveRecording : startRecording}
      >
        <Animated.View style={[styles.orbSphere, { transform: [{ scale: orbScale }] }]}>
          {/* Moving Cyan Core */}
          <Animated.View
            style={[
              styles.fluidBlobWrap,
              { transform: [{ translateX: cyanShiftX }, { rotate: cyanRotate }] },
            ]}
          >
            <Svg width={ORB_DIAMETER} height={ORB_DIAMETER}>
              <Defs>
                <RadialGradient id="cyanGrad" cx="50%" cy="50%" r="50%">
                  <Stop offset="0%" stopColor="rgba(0, 224, 255, 0.96)" />
                  <Stop offset="60%" stopColor="rgba(45, 198, 255, 0.52)" />
                  <Stop offset="100%" stopColor="rgba(45, 198, 255, 0)" />
                </RadialGradient>
              </Defs>
              <Ellipse cx={ORB_DIAMETER / 2} cy={ORB_DIAMETER / 2} rx={62} ry={46} fill="url(#cyanGrad)" />
            </Svg>
          </Animated.View>

          {/* Moving Magenta/Pink Wave */}
          <Animated.View
            style={[
              styles.fluidBlobWrap,
              { transform: [{ translateY: pinkShiftY }, { scale: pinkScale }] },
            ]}
          >
            <Svg width={ORB_DIAMETER} height={ORB_DIAMETER}>
              <Defs>
                <RadialGradient id="pinkGrad" cx="50%" cy="50%" r="50%">
                  <Stop offset="0%" stopColor="rgba(244, 63, 182, 0.88)" />
                  <Stop offset="65%" stopColor="rgba(236, 72, 153, 0.35)" />
                  <Stop offset="100%" stopColor="rgba(236, 72, 153, 0)" />
                </RadialGradient>
              </Defs>
              <Ellipse cx={ORB_DIAMETER / 2 - 12} cy={ORB_DIAMETER / 2 - 38} rx={52} ry={34} fill="url(#pinkGrad)" />
            </Svg>
          </Animated.View>

          {/* Moving Deep Violet Wave */}
          <Animated.View
            style={[
              styles.fluidBlobWrap,
              { transform: [{ translateX: violetShiftX }, { translateY: violetShiftY }] },
            ]}
          >
            <Svg width={ORB_DIAMETER} height={ORB_DIAMETER}>
              <Defs>
                <RadialGradient id="violetGrad" cx="50%" cy="50%" r="50%">
                  <Stop offset="0%" stopColor="rgba(124, 58, 237, 0.90)" />
                  <Stop offset="65%" stopColor="rgba(139, 92, 246, 0.38)" />
                  <Stop offset="100%" stopColor="rgba(139, 92, 246, 0)" />
                </RadialGradient>
              </Defs>
              <Ellipse cx={ORB_DIAMETER / 2 + 12} cy={ORB_DIAMETER / 2 + 40} rx={50} ry={32} fill="url(#violetGrad)" />
            </Svg>
          </Animated.View>

          {/* Outer 3D Glass Shell, Specular Highlight & Rim Caustics */}
          <Svg width={ORB_DIAMETER} height={ORB_DIAMETER} style={StyleSheet.absoluteFill}>
            <Defs>
              <RadialGradient id="glass3D" cx="32%" cy="26%" r="74%">
                <Stop offset="0%" stopColor="rgba(255, 254, 250, 0.78)" />
                <Stop offset="42%" stopColor="rgba(248, 224, 186, 0.16)" />
                <Stop offset="82%" stopColor="rgba(226, 182, 124, 0.44)" />
                <Stop offset="96%" stopColor="rgba(255, 255, 255, 0.76)" />
                <Stop offset="100%" stopColor="rgba(255, 255, 255, 0.92)" />
              </RadialGradient>
            </Defs>
            <Circle cx={ORB_DIAMETER / 2} cy={ORB_DIAMETER / 2} r={ORB_DIAMETER / 2 - 1} fill="url(#glass3D)" />
            <Path
              d={`M ${ORB_DIAMETER * 0.18} ${ORB_DIAMETER * 0.34} A 78 78 0 0 1 ${ORB_DIAMETER * 0.62} ${ORB_DIAMETER * 0.14}`}
              stroke="rgba(255,255,255,0.84)"
              strokeWidth={4}
              strokeLinecap="round"
              fill="none"
            />
            <Ellipse
              cx={ORB_DIAMETER * 0.34}
              cy={ORB_DIAMETER * 0.25}
              rx={16}
              ry={7}
              fill="rgba(255,255,255,0.62)"
            />
          </Svg>
        </Animated.View>
      </Pressable>

      {/* Calm Whisper Status + Optional Photo Preview */}
      <View style={styles.transcriptStage}>
        {attachedPhotoUri ? (
          <View style={styles.photoPreviewChip}>
            <Image source={{ uri: attachedPhotoUri }} style={styles.photoThumb} />
            <Text style={styles.photoLabel}>Photo attached</Text>
            <Pressable onPress={() => setAttachedPhotoUri(null)} style={styles.photoRemoveBtn}>
              <Text style={styles.photoRemoveText}>✕</Text>
            </Pressable>
          </View>
        ) : null}
        <Text style={styles.transcriptPlaceholder}>
          {isRecording ? (isPaused ? "Paused" : "Speak naturally...") : " "}
        </Text>
      </View>

      {/* Bottom Balanced iPhone Controls (Centered Mic Button) */}
      <View style={styles.bottomRow}>
        <View style={styles.leftSpacer} />

        <Pressable
          style={[styles.micBtn, isRecording && styles.micBtnRecording]}
          onPress={isRecording ? saveRecording : startRecording}
        >
          {isRecording ? (
            <View style={styles.stopSquare} />
          ) : (
            <Svg width={24} height={24} viewBox="0 0 24 24">
              <Path
                d="M12 14a3 3 0 0 0 3-3V6a3 3 0 0 0-6 0v5a3 3 0 0 0 3 3zm5-3a1 1 0 1 0-2 0 3 3 0 0 1-6 0 1 1 0 1 0-2 0 5 5 0 0 0 4 4.9V19H9a1 1 0 1 0 0 2h6a1 1 0 1 0 0-2h-2v-3.1A5 5 0 0 0 17 11z"
                fill="#FFFFFF"
              />
            </Svg>
          )}
        </Pressable>

        <View style={styles.rightSlot}>
          {isRecording ? (
            <>
              <Pressable onPress={togglePauseRecording}>
                <Text style={styles.actionLink}>{isPaused ? "Resume" : "Pause"}</Text>
              </Pressable>
              <Pressable onPress={discardRecording}>
                <Text style={[styles.actionLink, { color: theme.colors.danger }]}>Discard</Text>
              </Pressable>
            </>
          ) : null}
        </View>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  fullStage: {
    flex: 1,
    justifyContent: "space-between",
    alignItems: "center",
    paddingHorizontal: 24,
    paddingTop: 14,
    paddingBottom: 18,
    position: "relative",
  },
  bgSvgWrap: { position: "absolute", inset: 0 },
  header: { width: "100%", gap: 2 },
  headlineMuted: {
    fontSize: 30,
    lineHeight: 36,
    letterSpacing: -0.5,
    fontFamily: theme.fonts.sans,
    fontWeight: "400",
    color: "#7E7A72",
  },
  headlineBold: {
    fontWeight: "700",
    color: theme.colors.textPrimary,
    fontFamily: theme.fonts.sans,
  },
  pillRow: { flexDirection: "row", alignItems: "center", gap: 8, marginTop: 8 },
  pillBtn: {
    paddingHorizontal: 15,
    paddingVertical: 6,
    borderRadius: theme.radius.pill,
    ...theme.glassPill,
  },
  pillBtnActive: { backgroundColor: theme.colors.textPrimary },
  pillText: { fontSize: 12, fontWeight: "600", color: theme.colors.textSecondary },
  pillTextActive: { color: "#FFFFFF" },
  translateChip: {
    marginLeft: "auto",
    paddingHorizontal: 11,
    paddingVertical: 6,
    borderRadius: theme.radius.pill,
    backgroundColor: "rgba(255,255,255,0.52)",
  },
  translateChipText: { fontSize: 11, fontWeight: "600", color: "#4D4A44" },
  listeningLabel: {
    fontSize: 14,
    fontWeight: "500",
    color: "#524E48",
    letterSpacing: 0.2,
    minHeight: 18,
  },
  orbTouch: { alignItems: "center", justifyContent: "center" },
  orbSphere: {
    width: ORB_DIAMETER,
    height: ORB_DIAMETER,
    borderRadius: ORB_DIAMETER / 2,
    overflow: "hidden",
    backgroundColor: "rgba(255, 240, 214, 0.35)",
    shadowColor: "#C88E4B",
    shadowOpacity: 0.38,
    shadowRadius: 24,
    shadowOffset: { width: 0, height: 12 },
  },
  fluidBlobWrap: {
    position: "absolute",
    inset: 0,
    alignItems: "center",
    justifyContent: "center",
  },
  transcriptStage: {
    width: "100%",
    minHeight: 82,
    paddingHorizontal: 8,
    justifyContent: "flex-end",
    alignItems: "center",
    gap: 4,
  },
  rollingCaptionWindow: {
    width: "100%",
    maxHeight: 75,
    overflow: "hidden",
    justifyContent: "flex-end",
  },
  transcriptFinal: {
    fontSize: 18,
    lineHeight: 25,
    textAlign: "center",
    color: "#676158",
    fontWeight: "400",
  },
  transcriptInterim: { color: "#171614", fontWeight: "700" },
  translatedLine: {
    fontSize: 13,
    lineHeight: 18,
    textAlign: "center",
    color: theme.colors.accentSage,
    fontStyle: "italic",
  },
  transcriptPlaceholder: { fontSize: 15, color: "#80796E" },
  bottomRow: {
    width: "100%",
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
  },
  leftSpacer: { width: 52 },
  micBtn: {
    width: 62,
    height: 62,
    borderRadius: 31,
    backgroundColor: "#26282C",
    alignItems: "center",
    justifyContent: "center",
    shadowColor: "#000",
    shadowOpacity: 0.22,
    shadowRadius: 12,
    shadowOffset: { width: 0, height: 6 },
  },
  micBtnRecording: { backgroundColor: theme.colors.danger },
  stopSquare: { width: 20, height: 20, borderRadius: 4, backgroundColor: "#FFFFFF" },
  rightSlot: { width: 52, alignItems: "flex-end", gap: 6 },
  actionLink: { fontSize: 12, fontWeight: "600", color: "#3A3732" },
  noteContainer: {
    flex: 1,
    backgroundColor: theme.colors.background,
    padding: 24,
    gap: 14,
  },
  noteTopBar: { alignItems: "flex-end" },
  mainCard: {
    flex: 1,
    ...theme.glassCard,
    borderRadius: 28,
    padding: 22,
    justifyContent: "space-between",
    gap: 14,
  },
  textArea: {
    flex: 1,
    fontSize: 18,
    lineHeight: 28,
    fontFamily: theme.fonts.serif,
    color: theme.colors.textPrimary,
    textAlignVertical: "top",
    ...theme.webNoOutline,
  },
  savePillBtn: {
    alignSelf: "flex-end",
    backgroundColor: theme.colors.textPrimary,
    paddingHorizontal: 22,
    paddingVertical: 12,
    borderRadius: theme.radius.pill,
  },
  savePillText: { color: "#FFFFFF", fontSize: 14, fontWeight: "600" },
  disabled: { opacity: 0.4 },
  photoTopBtn: { marginLeft: "auto" },
  noteFooterRow: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
  },
  photoPreviewChip: {
    flexDirection: "row",
    alignItems: "center",
    gap: 10,
    alignSelf: "center",
    backgroundColor: "rgba(255, 255, 255, 0.72)",
    borderWidth: 1,
    borderColor: "rgba(255, 255, 255, 0.85)",
    borderRadius: theme.radius.pill,
    paddingVertical: 5,
    paddingLeft: 6,
    paddingRight: 12,
    shadowColor: "#000",
    shadowOpacity: 0.08,
    shadowRadius: 10,
    shadowOffset: { width: 0, height: 4 },
  },
  photoThumb: { width: 34, height: 34, borderRadius: 17 },
  photoLabel: { fontSize: 12, fontWeight: "600", color: theme.colors.textPrimary },
  photoRemoveBtn: { paddingLeft: 2 },
  photoRemoveText: { fontSize: 12, fontWeight: "700", color: theme.colors.textMuted },
});
