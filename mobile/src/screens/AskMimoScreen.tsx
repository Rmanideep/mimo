import React, { useEffect, useRef, useState } from "react";
import {
  Alert,
  Animated,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
  type ScrollViewInstance,
  type TextInputInstance,
} from "react-native";
import {
  RecordingPresets,
  requestRecordingPermissionsAsync,
  setAudioModeAsync,
  useAudioRecorder,
} from "expo-audio";

import { getServerUrl } from "../db/localQueue";
import { askMimoText, askMimoVoice } from "../services/api";
import { Rise } from "../components/Rise";
import { theme } from "../theme";
import { AskResponse, EvidenceCitation } from "../types";
import { feel } from "../utils/feel";

export interface ChatMessage {
  id: string;
  role: "user" | "mimo";
  text: string;
  response?: AskResponse;
  originalQuestion?: string;
}

interface Props {
  messages: ChatMessage[];
  setMessages: React.Dispatch<React.SetStateAction<ChatMessage[]>>;
  onOpenSourceId: (sourceId: string) => void;
}

interface SpeechRecEvent {
  resultIndex: number;
  results: ArrayLike<{
    isFinal: boolean;
    0: { transcript: string };
  }>;
}

interface SpeechRecLike {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onresult: ((event: SpeechRecEvent) => void) | null;
  onend: (() => void) | null;
  onerror: (() => void) | null;
  start: () => void;
  stop: () => void;
}

function wantsTheRecord(question?: string): boolean {
  return /\b(when|what day|which day|what date|show me|the notes)\b/i.test(question || "");
}

function uniqueDays(citations: EvidenceCitation[]): EvidenceCitation[] {
  const seen = new Set<string>();
  return citations.filter((citation) => {
    const day = new Date(citation.recorded_at).toDateString();
    if (seen.has(day)) return false;
    seen.add(day);
    return true;
  });
}

function Thinking() {
  const a = useRef(new Animated.Value(0.35)).current;
  const b = useRef(new Animated.Value(0.35)).current;
  const c = useRef(new Animated.Value(0.35)).current;

  useEffect(() => {
    const loops = [a, b, c].map((dot, index) => {
      const loop = Animated.loop(
        Animated.sequence([
          Animated.delay(index * 140),
          Animated.timing(dot, { toValue: 1, duration: 280, useNativeDriver: true }),
          Animated.timing(dot, { toValue: 0.35, duration: 280, useNativeDriver: true }),
        ])
      );
      loop.start();
      return loop;
    });
    return () => loops.forEach((loop) => loop.stop());
  }, [a, b, c]);

  return (
    <View style={styles.thinkRow}>
      {[a, b, c].map((dot, index) => (
        <Animated.View key={index} style={[styles.thinkDot, { opacity: dot, transform: [{ scale: dot }] }]} />
      ))}
    </View>
  );
}

export function AskMimoScreen({ messages, setMessages, onOpenSourceId }: Props) {
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const recorder = useAudioRecorder(RecordingPresets.HIGH_QUALITY);
  const [isRecording, setIsRecording] = useState(false);
  const [wakeActive, setWakeActive] = useState(false);
  const scrollRef = useRef<ScrollViewInstance | null>(null);
  const inputRef = useRef<TextInputInstance | null>(null);
  const wakeRecRef = useRef<SpeechRecLike | null>(null);
  const wakeActiveRef = useRef(false);
  wakeActiveRef.current = wakeActive;

  useEffect(() => {
    const timer = setTimeout(() => inputRef.current?.focus(), 120);
    return () => clearTimeout(timer);
  }, []);

  useEffect(() => {
    scrollRef.current?.scrollToEnd({ animated: true });
  }, [messages, loading]);

  useEffect(() => {
    return () => {
      wakeActiveRef.current = false;
      try {
        wakeRecRef.current?.stop();
      } catch {
        // Ignore
      }
    };
  }, []);

  const toggleWakeListener = () => {
    if (Platform.OS !== "web") {
      Alert.alert("Hey Mimo", "Use the mic button to speak your question.");
      return;
    }
    if (wakeActive) {
      setWakeActive(false);
      try {
        wakeRecRef.current?.stop();
      } catch {
        // Ignore
      }
      wakeRecRef.current = null;
      return;
    }

    const win = globalThis as unknown as {
      SpeechRecognition?: new () => SpeechRecLike;
      webkitSpeechRecognition?: new () => SpeechRecLike;
    };
    const SpeechRec = win.SpeechRecognition || win.webkitSpeechRecognition;
    if (!SpeechRec) {
      appendError(new Error("Wake-word listening is supported in Chrome/Edge. Use the mic button instead."));
      return;
    }

    const startListening = () => {
      try {
        const rec = new SpeechRec();
        rec.continuous = true;
        rec.interimResults = false;
        rec.lang = "en-US";
        rec.onresult = (event: SpeechRecEvent) => {
          for (let i = event.resultIndex; i < event.results.length; i += 1) {
            if (!event.results[i].isFinal) continue;
            const spoken = event.results[i][0].transcript.trim();
            const match = spoken.match(/\b(?:hey\s+mimo|ok\s+mimo|mimo)\b[,:\s]*(.*)$/i);
            if (match) {
              const query = (match[1] || "hey mimo").trim();
              void handleAskText(query);
            }
          }
        };
        rec.onerror = () => {};
        rec.onend = () => {
          if (wakeActiveRef.current) {
            setTimeout(() => {
              if (wakeActiveRef.current) startListening();
            }, 300);
          }
        };
        rec.start();
        wakeRecRef.current = rec;
      } catch {
        setWakeActive(false);
      }
    };

    setWakeActive(true);
    startListening();
  };

  const appendError = (err: unknown) => {
    const msg = err instanceof Error ? err.message : "Could not reach Mimo backend.";
    setMessages((prev) => [
      ...prev,
      { id: `err-${Date.now()}`, role: "mimo", text: `Error: ${msg}` },
    ]);
  };

  const handleAskText = async (overrideQuestion?: string, clarifyEntityId?: string) => {
    const trimmed = (overrideQuestion ?? question).trim();
    if (!trimmed || loading) return;

    if (!overrideQuestion) {
      setQuestion("");
      feel("tap");
      requestAnimationFrame(() => inputRef.current?.focus());
    }
    if (!clarifyEntityId) {
      setMessages((prev) => [
        ...prev,
        { id: `u-${Date.now()}`, role: "user", text: trimmed },
      ]);
    }

    setLoading(true);
    try {
      const serverUrl = await getServerUrl();
      const recentHistory = messages
        .slice(-6)
        .map((m) => ({ role: m.role, text: m.text }));
      const res = await askMimoText(serverUrl, trimmed, clarifyEntityId, recentHistory);
      setMessages((prev) => [
        ...prev,
        {
          id: `m-${Date.now()}`,
          role: "mimo",
          text: res.answer,
          response: res,
          originalQuestion: trimmed,
        },
      ]);
      feel("success");
    } catch (err) {
      appendError(err);
    } finally {
      setLoading(false);
    }
  };

  const toggleVoiceQuestion = async () => {
    if (isRecording) {
      setLoading(true);
      try {
        await recorder.stop();
        const uri = recorder.uri;
        setIsRecording(false);
        if (!uri) return;
        const serverUrl = await getServerUrl();
        const recentHistory = messages
          .slice(-6)
          .map((m) => ({ role: m.role, text: m.text }));
        const res = await askMimoVoice(serverUrl, uri, recentHistory);
        const spoken = res.transcribed_question || "Hey Mimo (voice)";
        setMessages((prev) => [
          ...prev,
          { id: `u-${Date.now()}`, role: "user", text: spoken },
          {
            id: `m-${Date.now() + 1}`,
            role: "mimo",
            text: res.answer,
            response: res,
            originalQuestion: spoken,
          },
        ]);
        feel("success");
      } catch (err) {
        appendError(err);
      } finally {
        setLoading(false);
      }
      return;
    }

    try {
      const perm = await requestRecordingPermissionsAsync();
      if (!perm.granted) {
        if (Platform.OS !== "web") {
          Alert.alert("Microphone Permission", "Enable microphone access to ask Mimo by voice.");
        }
        return;
      }
      await setAudioModeAsync({ allowsRecording: true, playsInSilentMode: true });
      await recorder.prepareToRecordAsync();
      recorder.record();
      setIsRecording(true);
      feel("open");
    } catch (err) {
      appendError(err);
    }
  };

  return (
    <View style={styles.container}>
      <View style={styles.header}>
        <Text style={styles.headlineMuted}>
          Ask <Text style={styles.headlineBold}>Mimo.</Text>
        </Text>
      </View>

      <ScrollView
        ref={scrollRef}
        style={styles.chatScroll}
        contentContainerStyle={styles.chatContent}
        keyboardShouldPersistTaps="handled"
      >
        {messages.length === 0 ? (
          <View style={styles.emptyBox}>
            <Text style={styles.emptyTitle}>
              Ask about a person, a place, or any year of your life.
            </Text>
            <View style={styles.promptRow}>
              {[
                "What happened last year?",
                "Who do I know?",
                "Where have I been?",
              ].map((prompt) => (
                <Pressable
                  key={prompt}
                  style={styles.promptChip}
                  onPress={() => {
                    feel("tap");
                    handleAskText(prompt);
                  }}
                >
                  <Text style={styles.promptText}>{prompt}</Text>
                </Pressable>
              ))}
            </View>
          </View>
        ) : (
          messages.map((m) =>
            m.role === "user" ? (
              <Rise key={m.id} play={m.id === messages[messages.length - 1]?.id}>
              <View style={styles.userBubble}>
                <Text style={styles.userText}>{m.text}</Text>
              </View>
              </Rise>
            ) : (
              <Rise key={m.id} play={m.id === messages[messages.length - 1]?.id}>
              <View style={styles.mimoBubble}>
                <Text style={styles.mimoText}>{m.text}</Text>

                {m.response && m.response.clarification_options.length > 0 ? (
                  <View style={styles.clarifyBox}>
                    <Text style={styles.sectionLabel}>Who did you mean?</Text>
                    <View style={styles.chipRow}>
                      {m.response.clarification_options.map((opt) => (
                        <Pressable
                          key={opt.id}
                          style={styles.chip}
                          onPress={() => handleAskText(m.originalQuestion, opt.id)}
                        >
                          <Text style={styles.chipText}>{opt.canonical_name}</Text>
                        </Pressable>
                      ))}
                    </View>
                  </View>
                ) : null}

                {m.response && m.response.citations.length > 0 && wantsTheRecord(m.originalQuestion) ? (
                  <View style={styles.chipRow}>
                    {uniqueDays(m.response.citations).slice(0, 3).map((cit) => (
                      <Pressable
                        key={cit.source_id}
                        style={styles.chip}
                        onPress={() => onOpenSourceId(cit.source_id)}
                      >
                        <Text style={styles.chipText}>
                          {new Date(cit.recorded_at).toLocaleDateString(undefined, {
                            month: "short",
                            day: "numeric",
                            year: "numeric",
                          })}
                        </Text>
                      </Pressable>
                    ))}
                  </View>
                ) : null}
              </View>
              </Rise>
            )
          )
        )}

        {loading ? (
          <View style={styles.mimoBubble}>
            <Thinking />
          </View>
        ) : null}
      </ScrollView>

      {/* Bottom Chat Composer: Hey Mimo Voice + Keyboard Input */}
      <View style={styles.composer}>
        <Pressable
          style={[styles.micBtn, isRecording && styles.micBtnActive]}
          onPress={toggleVoiceQuestion}
        >
          <Text style={[styles.micGlyph, isRecording && { color: "#FFFFFF" }]}>
            {isRecording ? "■" : "🎙"}
          </Text>
        </Pressable>

        <TextInput
          ref={inputRef}
          style={styles.input}
          placeholder={isRecording ? "Listening... tap ■ to ask" : "Ask Mimo anything..."}
          placeholderTextColor={theme.colors.textMuted}
          value={question}
          onChangeText={setQuestion}
          onSubmitEditing={() => handleAskText()}
          blurOnSubmit={false}
          autoFocus
          returnKeyType="send"
        />

        <Pressable
          style={[styles.sendBtn, (!question.trim() || loading) && styles.disabled]}
          disabled={!question.trim() || loading}
          onPress={() => handleAskText()}
        >
          <Text style={styles.sendText}>↑</Text>
        </Pressable>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: theme.colors.background },
  header: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    paddingHorizontal: 22,
    paddingTop: 18,
    paddingBottom: 8,
  },
  wakePill: {
    flexDirection: "row",
    alignItems: "center",
    gap: 6,
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: theme.radius.pill,
    ...theme.glassCard,
  },
  wakePillActive: {
    backgroundColor: theme.colors.accentSage,
    borderColor: theme.colors.accentSage,
  },
  wakeDot: { width: 7, height: 7, borderRadius: 3.5, backgroundColor: theme.colors.textMuted },
  wakeText: { fontSize: 11, fontWeight: "700", color: theme.colors.textSecondary },
  headlineMuted: {
    ...theme.type.h1,
    fontFamily: theme.fonts.sans,
    fontWeight: "400",
    color: theme.colors.textMuted,
  },
  headlineBold: { fontWeight: "700", color: theme.colors.textPrimary },
  chatScroll: { flex: 1 },
  chatContent: { flexGrow: 1, paddingHorizontal: 16, paddingTop: 8, paddingBottom: 16, gap: 12 },
  emptyBox: { flex: 1, justifyContent: "center", alignItems: "center", paddingHorizontal: 24, gap: 8 },
  emptyTitle: {
    fontSize: 16,
    fontFamily: theme.fonts.serif,
    color: theme.colors.textSecondary,
    textAlign: "center",
    lineHeight: 23,
  },
  promptRow: { marginTop: 14, gap: 8, alignItems: "center" },
  promptChip: {
    ...theme.glassPill,
    paddingHorizontal: 14,
    paddingVertical: 8,
    borderRadius: theme.radius.pill,
  },
  promptText: { fontSize: 13, color: theme.colors.textPrimary, fontWeight: "600" },
  userBubble: {
    alignSelf: "flex-end",
    maxWidth: "78%",
    backgroundColor: theme.colors.textPrimary,
    paddingHorizontal: 14,
    paddingVertical: 10,
    borderRadius: 18,
    borderBottomRightRadius: 5,
  },
  userText: { color: "#FFFFFF", fontSize: 15, lineHeight: 21 },
  mimoBubble: {
    alignSelf: "flex-start",
    maxWidth: "84%",
    backgroundColor: theme.colors.surfaceSolid,
    borderWidth: 1,
    borderColor: "rgba(22, 23, 21, 0.08)",
    paddingHorizontal: 14,
    paddingVertical: 11,
    borderRadius: 18,
    borderBottomLeftRadius: 5,
    gap: 8,
  },
  mimoText: { fontSize: 15, lineHeight: 22, color: theme.colors.textPrimary },
  thinkRow: { flexDirection: "row", alignItems: "center", gap: 6, paddingVertical: 4, paddingHorizontal: 2 },
  thinkDot: { width: 7, height: 7, borderRadius: 4, backgroundColor: theme.colors.accentSage },
  sectionLabel: {
    fontSize: 10,
    fontWeight: "700",
    letterSpacing: 1,
    color: theme.colors.textMuted,
    textTransform: "uppercase",
  },
  clarifyBox: { gap: 6, paddingTop: 4 },
  chipRow: { flexDirection: "row", flexWrap: "wrap", gap: 6 },
  chip: {
    backgroundColor: theme.colors.accentSoft,
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: theme.radius.pill,
  },
  chipText: { color: theme.colors.accent, fontWeight: "600", fontSize: 13 },
  citationsBox: { gap: 6, borderTopWidth: 1, borderTopColor: theme.colors.border, paddingTop: 8 },
  citationItem: {
    backgroundColor: theme.colors.surfaceMuted,
    padding: 9,
    borderRadius: 10,
    gap: 2,
  },
  citationMeta: { fontSize: 11, fontWeight: "600", color: theme.colors.accentSage },
  citationExcerpt: { fontSize: 12, color: theme.colors.textSecondary },
  composer: {
    flexDirection: "row",
    alignItems: "center",
    gap: 8,
    marginHorizontal: 12,
    marginBottom: 8,
    paddingHorizontal: 10,
    paddingVertical: 8,
    borderRadius: 28,
    ...theme.glassDock,
  },
  micBtn: {
    width: 38,
    height: 38,
    borderRadius: 19,
    ...theme.glassPill,
    alignItems: "center",
    justifyContent: "center",
  },
  micBtnActive: { backgroundColor: theme.colors.danger },
  micGlyph: { fontSize: 16 },
  input: {
    flex: 1,
    backgroundColor: "rgba(255, 255, 255, 0.52)",
    borderWidth: 1,
    borderColor: "rgba(255, 255, 255, 0.78)",
    borderRadius: 20,
    paddingHorizontal: 14,
    paddingVertical: 9,
    fontSize: 15,
    color: theme.colors.textPrimary,
    ...theme.webNoOutline,
  },
  sendBtn: {
    width: 38,
    height: 38,
    borderRadius: 19,
    backgroundColor: theme.colors.textPrimary,
    alignItems: "center",
    justifyContent: "center",
  },
  sendText: { color: "#FFFFFF", fontSize: 17, fontWeight: "700" },
  disabled: { opacity: 0.35 },
});
