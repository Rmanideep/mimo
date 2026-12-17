import React, { useEffect, useRef, useState } from "react";
import { Animated, Easing, Platform, Pressable, StyleSheet, Text, View } from "react-native";
import { SafeAreaProvider, SafeAreaView } from "react-native-safe-area-context";
import { StatusBar } from "expo-status-bar";

import {
  AuthSession,
  getAuthSession,
  getServerUrl,
  listLocalMemories,
  saveAuthSession,
} from "./src/db/localQueue";
import { fetchMemoryById } from "./src/services/api";
import { AskMimoScreen, ChatMessage } from "./src/screens/AskMimoScreen";
import { CaptureScreen } from "./src/screens/CaptureScreen";
import { GlobeScreen } from "./src/screens/GlobeScreen";
import { LoginScreen } from "./src/screens/LoginScreen";
import { MemoryDetailScreen } from "./src/screens/MemoryDetailScreen";
import { PeopleScreen } from "./src/screens/PeopleScreen";
import { ProfileScreen } from "./src/screens/ProfileScreen";
import { TimelineScreen } from "./src/screens/TimelineScreen";
import { ExperienceKind, LiquidGlassBackdrop } from "./src/components/LiquidGlassBackdrop";
import { TabIcon, TabKey } from "./src/components/TabIcon";
import { theme } from "./src/theme";
import { LocalMemoryItem } from "./src/types";
import { feel, loadSoundsPreference } from "./src/utils/feel";

type Tab = TabKey;

function DockTab({
  tab,
  label,
  active,
  onPress,
}: {
  tab: Tab;
  label: string;
  active: boolean;
  onPress: () => void;
}) {
  const scale = useRef(new Animated.Value(active ? 1 : 0.94)).current;

  useEffect(() => {
    Animated.spring(scale, {
      toValue: active ? 1 : 0.94,
      friction: 6,
      tension: 160,
      useNativeDriver: true,
    }).start();
  }, [active, scale]);

  return (
    <Pressable style={[styles.tabItem, active && styles.tabItemActive]} onPress={onPress}>
      <Animated.View style={{ transform: [{ scale }] }}>
        <TabIcon
          tab={tab}
          color={active ? theme.colors.accentSage : theme.colors.textMuted}
          active={active}
        />
      </Animated.View>
      <Text style={[styles.tabLabel, active && styles.tabLabelActive]}>{label}</Text>
    </Pressable>
  );
}

const TABS: { key: Tab; label: string }[] = [
  { key: "capture", label: "Capture" },
  { key: "timeline", label: "Book" },
  { key: "people", label: "People" },
  { key: "globe", label: "Earth" },
  { key: "ask", label: "Ask" },
  { key: "profile", label: "Profile" },
];

export default function App() {
  const [session, setSession] = useState<AuthSession | null>(null);
  const [authLoaded, setAuthLoaded] = useState(false);
  const [activeTab, setActiveTab] = useState<Tab>("capture");
  const [selectedMemory, setSelectedMemory] = useState<LocalMemoryItem | null>(null);
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([]);
  const [refreshKey, setRefreshKey] = useState(0);
  const [activityLevel, setActivityLevel] = useState(0);
  const [experienceCounts, setExperienceCounts] = useState<Partial<Record<ExperienceKind, number>>>({});
  const [memorySignatures, setMemorySignatures] = useState<string[]>([]);

  useEffect(() => {
    listLocalMemories()
      .then((items) => {
        setActivityLevel(items.length);
        setMemorySignatures(
          items.slice(0, 12).map((item) => `${item.clientId}:${(item.rawText || item.transcriptText || item.title || "").slice(0, 48)}`)
        );
        const counts: Partial<Record<ExperienceKind, number>> = {};
        for (const item of items) {
          const text = `${item.title || ""} ${item.rawText || ""} ${item.transcriptText || ""}`.toLowerCase();
          if (/\b(friend|met|brother|sister|girlfriend|birthday|family|rahul|jatin|manendra|hemanth|hemant|jagdish|chanikya)\b/.test(text)) {
            counts.social = (counts.social ?? 0) + 1;
          }
          if (/\b(trip|visit|visited|travel|bike|ride|royal enfield|fly|flying|aircraft|sulur|delhi|vijayanagaram|yelamanchili)\b/.test(text)) {
            counts.travel = (counts.travel ?? 0) + 1;
          }
          if (/\b(app|company|startup|gate|exam|study|ssb|bhel|linkedin|job|work|engineer|microsoft|deloitte)\b/.test(text)) {
            counts.growth = (counts.growth ?? 0) + 1;
          }
          if (/\b(maggie|food|ate|book|read|macbook|ipad|earphones|mouse|mobile|coffee|badminton)\b/.test(text)) {
            counts.cozy = (counts.cozy ?? 0) + 1;
          }
          if (/\b(fever|unwell|tired|lazy|injury|fracture|accident|rest|feel|feeling)\b/.test(text)) {
            counts.reflection = (counts.reflection ?? 0) + 1;
          }
        }
        setExperienceCounts(counts);
      })
      .catch(() => {});
  }, [refreshKey, session?.userId]);

  const screenFade = useRef(new Animated.Value(1)).current;
  const screenSlide = useRef(new Animated.Value(0)).current;
  const screenScale = useRef(new Animated.Value(1)).current;

  useEffect(() => {
    loadSoundsPreference().catch(() => undefined);
  }, []);

  useEffect(() => {
    getAuthSession().then(async (s) => {
      if (s) {
        setSession(s);
      } else {
        // Personal single-user mode: enter directly as local founder without login friction
        const personalSession: AuthSession = {
          accessToken: "offline-local-session",
          identifier: "founder@memorypalace.local",
          channel: "gmail",
          userId: "00000000-0000-0000-0000-000000000001",
          isOffline: true,
        };
        await saveAuthSession(personalSession);
        setSession(personalSession);
      }
      setAuthLoaded(true);
    });
  }, []);

  useEffect(() => {
    screenFade.setValue(0.45);
    screenSlide.setValue(14);
    screenScale.setValue(0.985);
    Animated.parallel([
      Animated.timing(screenFade, {
        toValue: 1,
        duration: 280,
        easing: Easing.out(Easing.cubic),
        useNativeDriver: true,
      }),
      Animated.spring(screenSlide, {
        toValue: 0,
        friction: 8,
        tension: 80,
        useNativeDriver: true,
      }),
      Animated.spring(screenScale, {
        toValue: 1,
        friction: 8,
        tension: 80,
        useNativeDriver: true,
      }),
    ]).start();
  }, [activeTab, selectedMemory, screenFade, screenScale, screenSlide]);

  const bumpRefresh = () => setRefreshKey((k) => k + 1);

  const handleSignOut = async () => {
    await saveAuthSession(null);
    setSession(null);
    setActiveTab("capture");
  };

  const openMemoryBySourceId = async (sourceId: string) => {
    feel("open");
    const locals = await listLocalMemories();
    const localMatch = locals.find((m) => m.serverId === sourceId);
    if (localMatch) {
      setSelectedMemory(localMatch);
      return;
    }
    try {
      const serverUrl = await getServerUrl();
      const remote = await fetchMemoryById(serverUrl, sourceId);
      setSelectedMemory({
        clientId: remote.client_id,
        serverId: remote.id,
        sourceType: remote.source_type,
        title: remote.title,
        rawText: remote.raw_text,
        transcriptText: remote.transcript_text,
        localAudioUri: null,
        remoteAudioUrl: remote.audio_url,
        durationSeconds: remote.duration_seconds,
        recordedAt: remote.recorded_at,
        capturedTimezone: remote.captured_timezone || "UTC",
        syncStatus: "synced",
        processingStatus: remote.processing_status,
        lastError: null,
      });
    } catch {
      // Offline or not found
    }
  };

  const mainContent = !authLoaded ? (
    <View style={styles.loadingBox}>
      <Text style={styles.loadingText}>Loading Memory Palace...</Text>
    </View>
  ) : !session ? (
    <LoginScreen
      onAuthenticated={(newSession) => {
        setSession(newSession);
        setActiveTab("capture");
      }}
    />
  ) : (
    <>
      <StatusBar style="dark" />
      <Animated.View
        style={[
          styles.body,
          {
            opacity: screenFade,
            transform: [{ translateY: screenSlide }, { scale: screenScale }],
          },
        ]}
      >
        {selectedMemory ? (
          <MemoryDetailScreen
            memory={selectedMemory}
            onBack={() => setSelectedMemory(null)}
            onChanged={bumpRefresh}
          />
        ) : activeTab === "capture" ? (
          <CaptureScreen onSaved={bumpRefresh} />
        ) : activeTab === "timeline" ? (
          <TimelineScreen
            refreshKey={refreshKey}
            onSelectMemory={(item) => {
              feel("open");
              setSelectedMemory(item);
            }}
          />
        ) : activeTab === "people" ? (
          <PeopleScreen userName={session.displayName || "Manideep"} userGender={session.gender} />
        ) : activeTab === "globe" ? (
          <GlobeScreen onOpenSourceId={openMemoryBySourceId} />
        ) : activeTab === "ask" ? (
          <AskMimoScreen
            messages={chatMessages}
            setMessages={setChatMessages}
            onOpenSourceId={openMemoryBySourceId}
          />
        ) : (
          <ProfileScreen
            session={session}
            onSessionUpdated={(next) => setSession(next)}
            onSynced={bumpRefresh}
            onSignOut={handleSignOut}
          />
        )}
      </Animated.View>

      {!selectedMemory ? (
        <View style={styles.tabBar}>
          {TABS.map((tab) => (
            <DockTab
              key={tab.key}
              tab={tab.key}
              label={tab.label}
              active={activeTab === tab.key}
              onPress={() => {
                if (activeTab === tab.key) return;
                feel("tap");
                setActiveTab(tab.key);
              }}
            />
          ))}
        </View>
      ) : null}
    </>
  );

  if (Platform.OS === "web") {
    return (
      <View style={styles.webStage}>
        <View style={styles.phoneFrame}>
          <LiquidGlassBackdrop
            userSeed={session?.userId || session?.identifier || "mimo"}
            activityLevel={activityLevel}
            experienceCounts={experienceCounts}
            memorySignatures={memorySignatures}
          />
          <View style={styles.topBar} />
          <View style={styles.phoneNotch} />
          <View style={styles.phoneScreen}>{mainContent}</View>
        </View>
      </View>
    );
  }

  return (
    <SafeAreaProvider>
      <SafeAreaView style={styles.root} edges={["top", "bottom"]}>
        <LiquidGlassBackdrop
          userSeed={session?.userId || session?.identifier || "mimo"}
          activityLevel={activityLevel}
          experienceCounts={experienceCounts}
          memorySignatures={memorySignatures}
        />
        {mainContent}
      </SafeAreaView>
    </SafeAreaProvider>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: theme.colors.canvas },
  webStage: {
    flex: 1,
    minHeight: "100vh" as unknown as number,
    backgroundColor: "#E4E0D6",
    alignItems: "center",
    justifyContent: "center",
    paddingVertical: 16,
  },
  phoneFrame: {
    width: 390,
    height: 812,
    maxHeight: "94vh" as unknown as number,
    backgroundColor: theme.colors.canvas,
    borderRadius: 44,
    borderWidth: 8,
    borderColor: "#1E1F1C",
    overflow: "hidden",
    position: "relative",
    shadowColor: "#000000",
    shadowOpacity: 0.18,
    shadowRadius: 30,
    shadowOffset: { width: 0, height: 14 },
  },
  phoneScreen: { flex: 1, paddingTop: 46 },
  topBar: {
    position: "absolute",
    top: 0,
    left: 0,
    right: 0,
    height: 48,
    backgroundColor: theme.colors.canvas,
    zIndex: 30,
  },
  phoneNotch: {
    position: "absolute",
    top: 12,
    alignSelf: "center",
    width: 110,
    height: 28,
    borderRadius: 14,
    backgroundColor: "#1E1F1C",
    zIndex: 40,
  },
  loadingBox: { flex: 1, alignItems: "center", justifyContent: "center" },
  loadingText: { fontSize: 15, color: theme.colors.textSecondary },
  body: { flex: 1 },
  tabBar: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-around",
    ...theme.glassDock,
    borderRadius: 32,
    marginHorizontal: 12,
    marginBottom: 10,
    marginTop: 4,
    paddingHorizontal: 6,
    paddingVertical: 6,
    minHeight: 62,
  },
  tabItem: {
    flex: 1,
    alignItems: "center",
    justifyContent: "center",
    paddingVertical: 6,
    borderRadius: 24,
    gap: 2,
  },
  tabItemActive: {
    backgroundColor: "rgba(255, 255, 255, 0.84)",
    borderWidth: 1,
    borderColor: "rgba(255, 255, 255, 0.98)",
    shadowColor: "#161715",
    shadowOpacity: 0.09,
    shadowRadius: 10,
    shadowOffset: { width: 0, height: 3 },
  },
  tabGlyph: { fontSize: 15, color: theme.colors.textMuted },
  tabGlyphActive: { color: theme.colors.accentSage },
  tabLabel: { fontSize: 10, color: theme.colors.textMuted, fontWeight: "600" },
  tabLabelActive: { color: theme.colors.textPrimary, fontWeight: "700" },
});
