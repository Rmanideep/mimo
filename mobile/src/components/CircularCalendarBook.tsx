import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Animated,
  Easing,
  PanResponder,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from "react-native";

import { theme } from "../theme";
import { LocalMemoryItem } from "../types";
import { triggerHaptic } from "../utils/haptics";

interface Props {
  memories: LocalMemoryItem[];
  onSelectMemory: (item: LocalMemoryItem) => void;
}

const MONTHS_SHORT = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"];

function daysInMonth(year: number, monthZeroBased: number): number {
  return new Date(year, monthZeroBased + 1, 0).getDate();
}

function playLockerTick(mode: "tick" | "flip" | "unlock") {
  triggerHaptic(mode === "unlock" ? "success" : "tick");
  if (Platform.OS !== "web") return;
  try {
    const AudioCtx =
      (globalThis as unknown as { AudioContext?: typeof AudioContext; webkitAudioContext?: typeof AudioContext }).AudioContext ||
      (globalThis as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = mode === "unlock" ? "sine" : "triangle";
    const startFreq = mode === "unlock" ? 480 : mode === "flip" ? 260 : 190;
    const endFreq = mode === "unlock" ? 720 : mode === "flip" ? 120 : 65;
    const dur = mode === "unlock" ? 0.16 : 0.04;
    osc.frequency.setValueAtTime(startFreq, ctx.currentTime);
    osc.frequency.exponentialRampToValueAtTime(endFreq, ctx.currentTime + dur);
    gain.gain.setValueAtTime(mode === "unlock" ? 0.1 : 0.07, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + dur + 0.01);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + dur + 0.015);
  } catch {
    // Ignore audio context restrictions
  }
}

const WHEEL_ITEM_H = 46;

interface WheelProps {
  label: string;
  items: string[];
  selectedIndex: number;
  onCommit: (index: number) => void;
  onActiveChange?: (active: boolean) => void;
}

function SlidingWheel({ label, items, selectedIndex, onCommit, onActiveChange }: WheelProps) {
  const initial = -selectedIndex * WHEEL_ITEM_H;
  const scroll = useRef(new Animated.Value(initial)).current;
  const live = useRef(initial);
  const grant = useRef(initial);
  const committed = useRef(selectedIndex);
  const lastTick = useRef(selectedIndex);
  const lastSound = useRef(0);
  const itemsRef = useRef(items);
  const onCommitRef = useRef(onCommit);
  const onActiveRef = useRef(onActiveChange);
  const selectedRef = useRef(selectedIndex);
  const [preview, setPreview] = useState(selectedIndex);

  itemsRef.current = items;
  onCommitRef.current = onCommit;
  onActiveRef.current = onActiveChange;
  selectedRef.current = selectedIndex;

  const settle = (index: number, velocity = 0) => {
    const count = itemsRef.current.length;
    if (count === 0) return;
    const next = Math.max(0, Math.min(count - 1, index));
    const target = -next * WHEEL_ITEM_H;
    committed.current = next;
    Animated.spring(scroll, {
      toValue: target,
      useNativeDriver: true,
      friction: 8,
      tension: 72,
      velocity,
    }).start();
    if (next !== selectedRef.current) onCommitRef.current(next);
  };
  const settleRef = useRef(settle);
  settleRef.current = settle;

  useEffect(() => {
    const id = scroll.addListener(({ value }) => {
      live.current = value;
      const maxIndex = Math.max(0, itemsRef.current.length - 1);
      const idx = Math.max(0, Math.min(maxIndex, Math.round(-value / WHEEL_ITEM_H)));
      if (idx === lastTick.current) return;
      lastTick.current = idx;
      setPreview(idx);
      const now = Date.now();
      if (now - lastSound.current > 42) {
        lastSound.current = now;
        playLockerTick("tick");
      }
    });
    return () => scroll.removeListener(id);
  }, [scroll]);

  useEffect(() => {
    if (committed.current === selectedIndex) return;
    committed.current = selectedIndex;
    lastTick.current = selectedIndex;
    setPreview(selectedIndex);
    const target = -selectedIndex * WHEEL_ITEM_H;
    live.current = target;
    Animated.spring(scroll, {
      toValue: target,
      useNativeDriver: true,
      friction: 8,
      tension: 70,
    }).start();
  }, [scroll, selectedIndex]);

  const panResponder = useRef(
    PanResponder.create({
      onStartShouldSetPanResponder: () => true,
      onMoveShouldSetPanResponder: () => true,
      onPanResponderTerminationRequest: () => false,
      onShouldBlockNativeResponder: () => true,
      onPanResponderGrant: () => {
        scroll.stopAnimation();
        grant.current = live.current;
        onActiveRef.current?.(true);
      },
      onPanResponderMove: (_evt, g) => {
        const count = itemsRef.current.length;
        const min = -Math.max(0, count - 1) * WHEEL_ITEM_H;
        let next = grant.current + g.dy;
        if (next > 0) next *= 0.32;
        else if (next < min) next = min + (next - min) * 0.32;
        scroll.setValue(next);
      },
      onPanResponderRelease: (evt, g) => {
        const count = itemsRef.current.length;
        if (count === 0) {
          onActiveRef.current?.(false);
          return;
        }
        const flicked = Math.abs(g.dy) > 8 || Math.abs(g.vy) > 0.25;
        if (!flicked) {
          const y = evt.nativeEvent.locationY ?? WHEEL_ITEM_H;
          const current = Math.round(-live.current / WHEEL_ITEM_H);
          if (y < WHEEL_ITEM_H) settleRef.current(current - 1);
          else if (y > WHEEL_ITEM_H * 2) settleRef.current(current + 1);
          else settleRef.current(current);
        } else {
          const momentum = Math.max(-WHEEL_ITEM_H * 7, Math.min(WHEEL_ITEM_H * 7, g.vy * 130));
          const index = Math.round(-(live.current + momentum) / WHEEL_ITEM_H);
          settleRef.current(index, Math.max(-1600, Math.min(1600, g.vy * 1000)));
        }
        onActiveRef.current?.(false);
      },
      onPanResponderTerminate: () => {
        const index = Math.round(-live.current / WHEEL_ITEM_H);
        settleRef.current(index);
        onActiveRef.current?.(false);
      },
    })
  ).current;

  const safePreview = Math.max(0, Math.min(preview, Math.max(0, items.length - 1)));

  return (
    <View style={styles.wheelCol}>
      <Text style={styles.wheelLabel}>{label}</Text>
      <View
        accessibilityLabel={`${label} wheel`}
        accessibilityRole="adjustable"
        style={styles.wheelDrum}
        {...panResponder.panHandlers}
      >
        <View pointerEvents="none" style={styles.wheelActiveSlot} />
        <Animated.View style={{ transform: [{ translateY: scroll }] }}>
          <View style={styles.wheelSpacer}>
            <Text style={styles.wheelEndMark}>—</Text>
          </View>
          {items.map((item, index) => {
            const dist = Animated.add(scroll, index * WHEEL_ITEM_H);
            const opacity = dist.interpolate({
              inputRange: [-WHEEL_ITEM_H * 2, -WHEEL_ITEM_H, 0, WHEEL_ITEM_H, WHEEL_ITEM_H * 2],
              outputRange: [0.08, 0.38, 1, 0.38, 0.08],
              extrapolate: "clamp",
            });
            const scale = dist.interpolate({
              inputRange: [-WHEEL_ITEM_H, 0, WHEEL_ITEM_H],
              outputRange: [0.84, 1, 0.84],
              extrapolate: "clamp",
            });
            return (
              <View key={`${item}-${index}`} style={styles.wheelItem}>
                <Animated.Text
                  style={[
                    index === safePreview ? styles.wheelActiveText : styles.wheelGhostText,
                    { opacity, transform: [{ scale }] },
                  ]}
                >
                  {item}
                </Animated.Text>
              </View>
            );
          })}
          <View style={styles.wheelSpacer}>
            <Text style={styles.wheelEndMark}>—</Text>
          </View>
        </Animated.View>
      </View>
    </View>
  );
}

export function CircularCalendarBook({ memories, onSelectMemory }: Props) {
  const now = new Date();
  const todayYear = now.getFullYear();
  const todayMonth = now.getMonth();
  const todayDay = now.getDate();

  const [year, setYear] = useState(todayYear);
  const [month, setMonth] = useState(todayMonth);
  const [selectedDay, setSelectedDay] = useState(todayDay);
  const [viewPhase, setViewPhase] = useState<"dial" | "opening" | "open">("dial");
  const [wheelActive, setWheelActive] = useState(false);

  const coverSwingAnim = useRef(new Animated.Value(0)).current;
  const pageLeaves = useRef([
    new Animated.Value(0),
    new Animated.Value(0),
    new Animated.Value(0),
  ]).current;
  const openRevealAnim = useRef(new Animated.Value(0)).current;
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const maxAllowedMonth = year === todayYear ? todayMonth : 11;
  const maxAllowedDay = year === todayYear && month === todayMonth ? todayDay : daysInMonth(year, month);
  const clampedDay = Math.min(selectedDay, maxAllowedDay);
  const isAtToday = year === todayYear && month === todayMonth && clampedDay === todayDay;

  const memoriesByDay = useMemo(() => {
    const map = new Map<number, LocalMemoryItem[]>();
    for (const m of memories) {
      const d = new Date(m.recordedAt);
      if (d.getFullYear() === year && d.getMonth() === month) {
        const day = d.getDate();
        const existing = map.get(day) ?? [];
        existing.push(m);
        map.set(day, existing);
      }
    }
    return map;
  }, [memories, year, month]);

  const clearAutoTimer = () => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
  };

  useEffect(() => {
    return () => clearAutoTimer();
  }, []);

  const triggerCinematicPageTurn = () => {
    clearAutoTimer();
    playLockerTick("unlock");
    setViewPhase("opening");
    coverSwingAnim.setValue(0);
    pageLeaves.forEach((p) => p.setValue(0));

    Animated.parallel([
      Animated.timing(coverSwingAnim, {
        toValue: 1,
        duration: 520,
        easing: Easing.out(Easing.cubic),
        useNativeDriver: true,
      }),
      Animated.stagger(
        130,
        pageLeaves.map((leaf, idx) =>
          Animated.timing(leaf, {
            toValue: 1,
            duration: 480,
            easing: Easing.inOut(Easing.cubic),
            useNativeDriver: true,
          })
        )
      ),
    ]).start(() => {
      setViewPhase("open");
      openRevealAnim.setValue(0);
      Animated.timing(openRevealAnim, {
        toValue: 1,
        duration: 320,
        easing: Easing.out(Easing.cubic),
        useNativeDriver: true,
      }).start();
    });

    pageLeaves.forEach((_, idx) => {
      setTimeout(() => playLockerTick("flip"), 180 + idx * 140);
    });
  };

  const scheduleAutoTurn = () => {
    setViewPhase("dial");
    clearAutoTimer();
    timerRef.current = setInterval(() => {
      triggerCinematicPageTurn();
    }, 5000);
  };

  const selectDay = (index: number) => {
    const next = index + 1;
    if (next === clampedDay) return;
    setSelectedDay(next);
    scheduleAutoTurn();
  };

  const selectMonth = (index: number) => {
    if (index === month) return;
    setMonth(index);
    const nextMaxDay = year === todayYear && index === todayMonth ? todayDay : daysInMonth(year, index);
    setSelectedDay((d) => Math.min(d, nextMaxDay));
    scheduleAutoTurn();
  };

  const selectYear = (index: number) => {
    const next = 1980 + index;
    if (next === year) return;
    setYear(next);
    const nextMaxMonth = next === todayYear ? todayMonth : 11;
    const clampedM = Math.min(month, nextMaxMonth);
    setMonth(clampedM);
    const nextMaxDay = next === todayYear && clampedM === todayMonth ? todayDay : daysInMonth(next, clampedM);
    setSelectedDay((d) => Math.min(d, nextMaxDay));
    scheduleAutoTurn();
  };

  const turnOpenBookPage = (deltaDays: number) => {
    const current = new Date(year, month, clampedDay);
    current.setDate(current.getDate() + deltaDays);
    const todayEnd = new Date(todayYear, todayMonth, todayDay);
    if (current > todayEnd) return;

    playLockerTick("flip");
    setYear(current.getFullYear());
    setMonth(current.getMonth());
    setSelectedDay(current.getDate());
    openRevealAnim.setValue(0.35);
    Animated.timing(openRevealAnim, {
      toValue: 1,
      duration: 240,
      easing: Easing.out(Easing.cubic),
      useNativeDriver: true,
    }).start();
  };

  const dayMemories = memoriesByDay.get(clampedDay) ?? [];
  const dayItems = useMemo(
    () => Array.from({ length: maxAllowedDay }, (_, index) => String(index + 1).padStart(2, "0")),
    [maxAllowedDay]
  );
  const monthItems = useMemo(() => MONTHS_SHORT.slice(0, maxAllowedMonth + 1), [maxAllowedMonth]);
  const yearItems = useMemo(
    () => Array.from({ length: todayYear - 1980 + 1 }, (_, index) => String(1980 + index)),
    [todayYear]
  );

  if (viewPhase === "opening") {
    const coverRotate = coverSwingAnim.interpolate({
      inputRange: [0, 1],
      outputRange: ["0deg", "-155deg"],
    });
    const coverOpacity = coverSwingAnim.interpolate({
      inputRange: [0, 0.65, 1],
      outputRange: [1, 0.7, 0],
    });
    const coverTranslateX = coverSwingAnim.interpolate({
      inputRange: [0, 1],
      outputRange: [0, -110],
    });

    return (
      <View style={styles.cinemaStage}>
        <View style={styles.cinemaBookSpread}>
          {/* Underlying Ivory Chapter Page */}
          <View style={styles.cinemaBasePage}>
            <Text style={styles.bookPageKicker}>CHAPTER · {year}</Text>
            <Text style={styles.bookDateTitle}>
              {new Date(year, month, clampedDay).toLocaleDateString(undefined, {
                weekday: "long",
                month: "long",
                day: "numeric",
              })}
            </Text>
          </View>

          {/* Fanning Ivory Leaves */}
          {pageLeaves.map((anim, idx) => {
            const rotateY = anim.interpolate({
              inputRange: [0, 1],
              outputRange: ["0deg", "-145deg"],
            });
            const translateX = anim.interpolate({
              inputRange: [0, 1],
              outputRange: [0, -135],
            });
            const opacity = anim.interpolate({
              inputRange: [0, 0.75, 1],
              outputRange: [0.95, 0.75, 0],
            });
            return (
              <Animated.View
                key={idx}
                style={[
                  styles.cinemaLeaf,
                  {
                    zIndex: 8 - idx,
                    opacity,
                    transform: [{ perspective: 1400 }, { translateX }, { rotateY }],
                  },
                ]}
              />
            );
          })}

          {/* Swinging Hardcover Front */}
          <Animated.View
            style={[
              styles.cinemaCover,
              {
                zIndex: 20,
                opacity: coverOpacity,
                transform: [
                  { perspective: 1400 },
                  { translateX: coverTranslateX },
                  { rotateY: coverRotate },
                ],
              },
            ]}
          >
            <View style={styles.hardcoverSpine} />
            <View style={styles.hardcoverFace}>
              <Text style={styles.coverMicro}>PERSONAL ARCHIVE</Text>
              <Text style={styles.coverTitle}>Memory Book</Text>
              <View style={styles.coverDateBadge}>
                <Text style={styles.coverDateText}>
                  {MONTHS_SHORT[month]} {String(clampedDay).padStart(2, "0")} · {year}
                </Text>
              </View>
            </View>
          </Animated.View>
        </View>
      </View>
    );
  }

  if (viewPhase === "open") {
    return (
      <Animated.View
        style={[
          styles.openBookWrap,
          {
            opacity: openRevealAnim,
            transform: [
              {
                scale: openRevealAnim.interpolate({
                  inputRange: [0, 1],
                  outputRange: [0.96, 1],
                }),
              },
            ],
          },
        ]}
      >
        <View style={styles.bookContainer}>
          <View style={styles.bookSpine} />
          <View style={styles.bookPage}>
            <View style={styles.bookHeader}>
              <View style={{ flex: 1 }}>
                <Text style={styles.bookPageKicker}>CHAPTER · {year}</Text>
                <Text style={styles.bookDateTitle}>
                  {new Date(year, month, clampedDay).toLocaleDateString(undefined, {
                    weekday: "long",
                    month: "long",
                    day: "numeric",
                  })}
                </Text>
              </View>
              <Pressable
                style={styles.closeBookBtn}
                onPress={() => {
                  setViewPhase("dial");
                }}
              >
                <Text style={styles.closeBookText}>Dial</Text>
              </Pressable>
            </View>

            <ScrollView contentContainerStyle={styles.bookEntries}>
              {dayMemories.length === 0 ? (
                <View style={styles.blankPageBox}>
                  <Text style={styles.blankPageText}>
                    A quiet, unhurried day—no memories were recorded.
                  </Text>
                </View>
              ) : (
                dayMemories.map((item) => (
                  <Pressable
                    key={item.clientId}
                    style={styles.bookEntryCard}
                    onPress={() => onSelectMemory(item)}
                  >
                    <Text style={styles.entryMeta}>
                      {new Date(item.recordedAt).toLocaleTimeString(undefined, {
                        hour: "2-digit",
                        minute: "2-digit",
                      })}{" "}
                      · {item.sourceType.toUpperCase()}
                    </Text>
                    {item.title ? <Text style={styles.entryTitle}>{item.title}</Text> : null}
                    <Text style={styles.entryBody}>
                      {item.rawText ||
                        item.transcriptText ||
                        (item.processingStatus === "transcribing" || item.processingStatus === "pending"
                          ? "Transcribing..."
                          : "Voice recording")}
                    </Text>
                  </Pressable>
                ))
              )}
            </ScrollView>

            <View style={styles.pageTurnFooter}>
              <Pressable style={styles.pageTurnBtn} onPress={() => turnOpenBookPage(-1)}>
                <Text style={styles.pageTurnText}>← Prev Page</Text>
              </Pressable>
              <Pressable
                style={[styles.pageTurnBtn, isAtToday && { opacity: 0.3 }]}
                disabled={isAtToday}
                onPress={() => turnOpenBookPage(1)}
              >
                <Text style={styles.pageTurnText}>Next Page →</Text>
              </Pressable>
            </View>
          </View>
          <View style={styles.pageStackEdge} />
        </View>
      </Animated.View>
    );
  }

  return (
    <ScrollView
      contentContainerStyle={styles.wrapper}
      showsVerticalScrollIndicator={false}
      scrollEnabled={!wheelActive}
    >
      {/* Hardcover Physical Book Preview */}
      <Pressable style={styles.hardcoverWrap} onPress={triggerCinematicPageTurn}>
        <View style={styles.hardcoverPagesEdge} />
        <View style={styles.hardcoverBody}>
          <View style={styles.hardcoverSpine} />
          <View style={styles.hardcoverFace}>
            <Text style={styles.coverMicro}>PERSONAL ARCHIVE</Text>
            <Text style={styles.coverTitle}>Memory Book</Text>
            <View style={styles.coverDateBadge}>
              <Text style={styles.coverDateText}>
                {MONTHS_SHORT[month]} {String(clampedDay).padStart(2, "0")} · {year}
              </Text>
            </View>
          </View>
        </View>
      </Pressable>

      {/* Compact Bank Locker Combination Bar */}
      <View style={styles.lockerPlate}>
        <View style={styles.wheelsRow}>
          <SlidingWheel
            label="DAY"
            items={dayItems}
            selectedIndex={clampedDay - 1}
            onCommit={selectDay}
            onActiveChange={setWheelActive}
          />
          <SlidingWheel
            label="MONTH"
            items={monthItems}
            selectedIndex={month}
            onCommit={selectMonth}
            onActiveChange={setWheelActive}
          />
          <SlidingWheel
            label="YEAR"
            items={yearItems}
            selectedIndex={year - 1980}
            onCommit={selectYear}
            onActiveChange={setWheelActive}
          />
        </View>
      </View>

      {/* Open Page Trigger */}
      <Pressable style={styles.openNowBtn} onPress={triggerCinematicPageTurn}>
        <Text style={styles.openNowText}>Open Page</Text>
      </Pressable>
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  wrapper: {
    alignItems: "center",
    paddingHorizontal: theme.spacing.lg,
    paddingBottom: 24,
    gap: 16,
  },
  hardcoverWrap: {
    width: 214,
    height: 256,
    position: "relative",
    marginTop: 4,
  },
  hardcoverPagesEdge: {
    position: "absolute",
    top: 8,
    right: -6,
    bottom: 8,
    width: 14,
    backgroundColor: "#EAE4D5",
    borderTopRightRadius: 10,
    borderBottomRightRadius: 10,
    borderWidth: 1,
    borderColor: "#D2C9B5",
  },
  hardcoverBody: {
    flex: 1,
    flexDirection: "row",
    backgroundColor: "#1D1E1C",
    borderRadius: 16,
    overflow: "hidden",
    shadowColor: "#000",
    shadowOpacity: 0.2,
    shadowRadius: 18,
    shadowOffset: { width: 0, height: 10 },
  },
  hardcoverSpine: {
    width: 16,
    backgroundColor: "#2C2E2B",
    borderRightWidth: 1,
    borderRightColor: "#121311",
  },
  hardcoverFace: {
    flex: 1,
    padding: 18,
    alignItems: "center",
    justifyContent: "space-between",
  },
  coverMicro: {
    fontSize: 9,
    fontWeight: "700",
    letterSpacing: 1.8,
    color: "#8E918A",
    marginTop: 6,
  },
  coverTitle: {
    fontSize: 24,
    fontWeight: "600",
    fontFamily: theme.fonts.serif,
    color: "#F4F1EA",
    textAlign: "center",
  },
  coverDateBadge: {
    backgroundColor: "rgba(255,255,255,0.08)",
    borderWidth: 1,
    borderColor: "rgba(255,255,255,0.16)",
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: theme.radius.pill,
  },
  coverDateText: { fontSize: 12, fontWeight: "600", color: "#E6E2D8", letterSpacing: 0.6 },
  coverCount: { fontSize: 11, color: "#9C9E97", marginBottom: 4 },
  lockerPlate: {
    width: "100%",
    backgroundColor: theme.colors.surface,
    borderRadius: 24,
    borderWidth: 1,
    borderColor: theme.colors.border,
    paddingVertical: 14,
    paddingHorizontal: 16,
    shadowColor: "#000",
    shadowOpacity: 0.04,
    shadowRadius: 12,
    shadowOffset: { width: 0, height: 4 },
  },
  wheelsRow: { flexDirection: "row", justifyContent: "space-between", gap: 10 },
  wheelCol: { flex: 1, alignItems: "center", gap: 6 },
  wheelLabel: {
    fontSize: 9,
    fontWeight: "700",
    color: theme.colors.textMuted,
    letterSpacing: 1.6,
  },
  wheelDrum: {
    height: WHEEL_ITEM_H * 3,
    width: "100%",
    overflow: "hidden",
    position: "relative",
    ...(Platform.OS === "web"
      ? ({ cursor: "ns-resize", touchAction: "none", userSelect: "none" } as Record<string, string>)
      : {}),
  },
  wheelSpacer: {
    height: WHEEL_ITEM_H,
    alignItems: "center",
    justifyContent: "center",
  },
  wheelEndMark: {
    fontSize: 16,
    color: theme.colors.textMuted,
    opacity: 0.45,
  },
  wheelItem: {
    height: WHEEL_ITEM_H,
    alignItems: "center",
    justifyContent: "center",
  },
  wheelGhostText: {
    fontSize: 15,
    color: theme.colors.textMuted,
    fontVariant: ["tabular-nums"],
  },
  wheelActiveSlot: {
    position: "absolute",
    top: WHEEL_ITEM_H,
    left: 2,
    right: 2,
    height: WHEEL_ITEM_H - 6,
    marginTop: 3,
    backgroundColor: theme.colors.surfaceSolid,
    borderRadius: 14,
    borderWidth: 1,
    borderColor: "rgba(22, 23, 21, 0.08)",
    shadowColor: "#161715",
    shadowOpacity: 0.06,
    shadowRadius: 8,
    shadowOffset: { width: 0, height: 3 },
  },
  wheelActiveText: {
    fontSize: 22,
    fontWeight: "600",
    fontFamily: theme.fonts.serif,
    color: theme.colors.textPrimary,
    fontVariant: ["tabular-nums"],
  },
  waitPill: {
    width: 240,
    height: 44,
    borderRadius: theme.radius.pill,
    backgroundColor: theme.colors.surfaceMuted,
    overflow: "hidden",
    justifyContent: "center",
    alignItems: "center",
    position: "relative",
  },
  waitPillFill: {
    position: "absolute",
    left: 0,
    top: 0,
    bottom: 0,
    backgroundColor: theme.colors.textPrimary,
    borderRadius: theme.radius.pill,
  },
  waitPillText: { fontSize: 13, fontWeight: "600", color: theme.colors.textSecondary, zIndex: 1 },
  openNowBtn: {
    backgroundColor: theme.colors.textPrimary,
    paddingHorizontal: 28,
    paddingVertical: 12,
    borderRadius: theme.radius.pill,
  },
  openNowText: { color: "#FFFFFF", fontSize: 14, fontWeight: "600" },
  cinemaStage: {
    flex: 1,
    alignItems: "center",
    justifyContent: "center",
    paddingHorizontal: theme.spacing.lg,
    paddingBottom: theme.spacing.lg,
  },
  cinemaBookSpread: {
    width: "100%",
    flex: 1,
    position: "relative",
    borderRadius: 18,
    overflow: "hidden",
  },
  cinemaBasePage: {
    flex: 1,
    backgroundColor: "#FAF6EC",
    borderRadius: 18,
    borderWidth: 1,
    borderColor: "#DDD4C1",
    padding: 24,
    justifyContent: "flex-start",
  },
  cinemaLeaf: {
    position: "absolute",
    top: 0,
    left: 12,
    right: 0,
    bottom: 0,
    backgroundColor: "#FFFDF7",
    borderRadius: 16,
    borderWidth: 1,
    borderColor: "#E3DBC8",
    shadowColor: "#000",
    shadowOpacity: 0.12,
    shadowRadius: 14,
    shadowOffset: { width: -6, height: 4 },
  },
  cinemaCover: {
    position: "absolute",
    inset: 0,
    flexDirection: "row",
    backgroundColor: "#1D1E1C",
    borderRadius: 18,
    overflow: "hidden",
  },
  // Open Book View
  openBookWrap: { flex: 1 },
  bookContainer: {
    flex: 1,
    flexDirection: "row",
    marginHorizontal: theme.spacing.lg,
    marginBottom: theme.spacing.lg,
    borderRadius: 18,
    backgroundColor: "#FAF6EC",
    borderWidth: 1,
    borderColor: "#DDD4C1",
    shadowColor: "#000",
    shadowOpacity: 0.1,
    shadowRadius: 18,
    shadowOffset: { width: 0, height: 8 },
    overflow: "hidden",
  },
  bookSpine: { width: 12, backgroundColor: "#D6CBB4" },
  pageStackEdge: { width: 5, backgroundColor: "#EDE6D5", borderLeftWidth: 1, borderLeftColor: "#DCD3BE" },
  bookPage: { flex: 1, padding: 20, gap: 14 },
  bookHeader: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "flex-start",
    borderBottomWidth: 1,
    borderBottomColor: "#E6DEC9",
    paddingBottom: 12,
  },
  bookPageKicker: { fontSize: 10, fontWeight: "700", color: "#8C8473", letterSpacing: 1.8 },
  bookDateTitle: {
    fontSize: 20,
    fontWeight: "600",
    fontFamily: theme.fonts.serif,
    color: "#2B261E",
    marginTop: 4,
  },
  closeBookBtn: {
    backgroundColor: "#EFE9DA",
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: theme.radius.pill,
  },
  closeBookText: { fontSize: 12, fontWeight: "600", color: "#4A4337" },
  bookEntries: { gap: 14, paddingBottom: 24 },
  blankPageBox: { paddingVertical: 48, paddingHorizontal: 18, alignItems: "center" },
  blankPageText: {
    fontSize: 15,
    lineHeight: 24,
    fontStyle: "italic",
    fontFamily: theme.fonts.serif,
    color: "#8A8272",
    textAlign: "center",
  },
  bookEntryCard: {
    backgroundColor: "#FFFDF8",
    borderLeftWidth: 3,
    borderLeftColor: theme.colors.accentSage,
    borderRadius: 10,
    padding: 14,
    gap: 6,
  },
  entryMeta: { fontSize: 11, fontWeight: "600", color: theme.colors.accentSage, letterSpacing: 0.5 },
  entryTitle: {
    fontSize: 16,
    fontWeight: "600",
    fontFamily: theme.fonts.serif,
    color: "#2B261E",
  },
  entryBody: {
    fontSize: 15,
    lineHeight: 23,
    fontFamily: theme.fonts.serif,
    color: "#433D33",
  },
  pageTurnFooter: {
    flexDirection: "row",
    justifyContent: "space-between",
    borderTopWidth: 1,
    borderTopColor: "#E6DEC9",
    paddingTop: 10,
  },
  pageTurnBtn: {
    paddingHorizontal: 10,
    paddingVertical: 6,
  },
  pageTurnText: {
    fontSize: 13,
    fontWeight: "600",
    fontFamily: theme.fonts.serif,
    color: "#4A4337",
  },
});
