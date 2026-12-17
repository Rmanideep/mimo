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
import { feel } from "../utils/feel";

interface Props {
  memories: LocalMemoryItem[];
  onSelectMemory: (item: LocalMemoryItem) => void;
}

const MONTHS_SHORT = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"];
const WHEEL_ITEM_H = 46;
const FAN_PAGES = [
  { angle: -72, rise: 8 },
  { angle: -50, rise: 26 },
  { angle: -30, rise: 44 },
  { angle: -12, rise: 58 },
  { angle: 10, rise: 58 },
  { angle: 30, rise: 44 },
  { angle: 52, rise: 26 },
  { angle: 74, rise: 8 },
];

function daysInMonth(year: number, monthZeroBased: number): number {
  return new Date(year, monthZeroBased + 1, 0).getDate();
}

function playLockerTick(mode: "tick" | "flip" | "unlock") {
  feel(mode === "unlock" ? "success" : mode === "flip" ? "open" : "tap");
}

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
    committed.current = next;
    Animated.spring(scroll, {
      toValue: -next * WHEEL_ITEM_H,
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
      if (now - lastSound.current > 70) {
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
        settleRef.current(Math.round(-live.current / WHEEL_ITEM_H));
        onActiveRef.current?.(false);
      },
    })
  ).current;

  const safePreview = Math.max(0, Math.min(preview, Math.max(0, items.length - 1)));

  return (
    <View style={styles.wheelCol}>
      <Text style={styles.wheelLabel}>{label}</Text>
      <View style={styles.wheelDrum} {...panResponder.panHandlers}>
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

function FanSheet() {
  return (
    <View style={styles.fanSheet}>
      {Array.from({ length: 8 }, (_, index) => (
        <View key={index} style={[styles.fanRule, index === 7 && { width: "58%" }]} />
      ))}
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
  const lift = useRef(new Animated.Value(0)).current;
  const openReveal = useRef(new Animated.Value(1)).current;
  const slip = useRef(new Animated.Value(0)).current;
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const maxAllowedMonth = year === todayYear ? todayMonth : 11;
  const maxAllowedDay = year === todayYear && month === todayMonth ? todayDay : daysInMonth(year, month);
  const clampedDay = Math.min(selectedDay, maxAllowedDay);
  const isAtToday = year === todayYear && month === todayMonth && clampedDay === todayDay;

  const memoriesByDay = useMemo(() => {
    const map = new Map<number, LocalMemoryItem[]>();
    for (const memory of memories) {
      const date = new Date(memory.recordedAt);
      if (date.getFullYear() === year && date.getMonth() === month) {
        const day = date.getDate();
        const existing = map.get(day) ?? [];
        existing.push(memory);
        map.set(day, existing);
      }
    }
    return map;
  }, [memories, year, month]);

  const clearAutoTimer = () => {
    if (timerRef.current) {
      clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  };

  useEffect(() => {
    return () => clearAutoTimer();
  }, []);

  const dateLabel = new Date(year, month, clampedDay).toLocaleDateString(undefined, {
    weekday: "long",
    month: "long",
    day: "numeric",
  });
  const stamp = `${MONTHS_SHORT[month]} ${String(clampedDay).padStart(2, "0")} · ${year}`;

  const triggerCinematicPageTurn = () => {
    clearAutoTimer();
    playLockerTick("unlock");
    setViewPhase("opening");
    lift.setValue(0);
    const flutter = setTimeout(() => playLockerTick("flip"), 420);

    Animated.sequence([
      Animated.timing(lift, {
        toValue: 1,
        duration: 1100,
        easing: Easing.out(Easing.cubic),
        useNativeDriver: true,
      }),
      Animated.delay(1100),
      Animated.timing(lift, {
        toValue: 2,
        duration: 460,
        easing: Easing.in(Easing.cubic),
        useNativeDriver: true,
      }),
    ]).start(({ finished }) => {
      clearTimeout(flutter);
      if (!finished) return;
      setViewPhase("open");
      openReveal.setValue(0);
      Animated.spring(openReveal, {
        toValue: 1,
        friction: 7,
        tension: 54,
        useNativeDriver: true,
      }).start();
    });
  };

  const scheduleAutoTurn = () => {
    setViewPhase("dial");
    clearAutoTimer();
    timerRef.current = setTimeout(triggerCinematicPageTurn, 1400);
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
    setSelectedDay((day) => Math.min(day, nextMaxDay));
    scheduleAutoTurn();
  };

  const selectYear = (index: number) => {
    const next = 1980 + index;
    if (next === year) return;
    setYear(next);
    const nextMaxMonth = next === todayYear ? todayMonth : 11;
    const clampedMonth = Math.min(month, nextMaxMonth);
    setMonth(clampedMonth);
    const nextMaxDay =
      next === todayYear && clampedMonth === todayMonth ? todayDay : daysInMonth(next, clampedMonth);
    setSelectedDay((day) => Math.min(day, nextMaxDay));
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
    slip.setValue(0);
    Animated.sequence([
      Animated.timing(slip, { toValue: 1, duration: 180, easing: Easing.out(Easing.cubic), useNativeDriver: true }),
      Animated.timing(slip, { toValue: 0, duration: 240, easing: Easing.out(Easing.cubic), useNativeDriver: true }),
    ]).start();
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

  const onWheelActive = (active: boolean) => {
    setWheelActive(active);
    if (active) clearAutoTimer();
  };

  if (viewPhase === "opening") {
    const veil = lift.interpolate({
      inputRange: [0, 0.35, 1, 1.65, 2],
      outputRange: [0, 0.94, 0.94, 0.4, 0],
    });
    const titleOpacity = lift.interpolate({
      inputRange: [0, 0.45, 1, 1.5, 2],
      outputRange: [0, 1, 1, 1, 0],
    });
    const titleRise = lift.interpolate({
      inputRange: [0, 1, 2],
      outputRange: [16, 0, -12],
    });

    return (
      <View style={styles.cinemaStage}>
        <Animated.View pointerEvents="none" style={[styles.cinemaVeil, { opacity: veil }]} />
        <Animated.View style={[styles.cinemaTitleBlock, { opacity: titleOpacity, transform: [{ translateY: titleRise }] }]}>
          <Text style={styles.cinemaKicker}>{year}</Text>
          <Text style={styles.cinemaTitle}>{dateLabel}</Text>
        </Animated.View>
        <View style={styles.fanStage}>
          {FAN_PAGES.map((page, index) => {
            const turn = lift.interpolate({
              inputRange: [0, 1, 2],
              outputRange: ["0deg", `${page.angle}deg`, `${page.angle * 0.2}deg`],
            });
            const pageRise = lift.interpolate({
              inputRange: [0, 1, 2],
              outputRange: [24, -page.rise, -page.rise - 36],
            });
            const pageOpacity = lift.interpolate({
              inputRange: [0, 0.12, 1, 1.55, 2],
              outputRange: [0, 1, 1, 0.7, 0],
            });
            return (
              <Animated.View
                key={page.angle}
                style={[
                  styles.fanPage,
                  {
                    zIndex: index < 4 ? index : 8 - index,
                    opacity: pageOpacity,
                    transform: [
                      { translateY: pageRise },
                      { translateY: 74 },
                      { rotateZ: turn },
                      { translateY: -74 },
                    ],
                  },
                ]}
              >
                <FanSheet />
              </Animated.View>
            );
          })}
        </View>
      </View>
    );
  }

  if (viewPhase === "open") {
    const slipTurn = slip.interpolate({ inputRange: [0, 1], outputRange: ["0deg", "-16deg"] });
    const slipShift = slip.interpolate({ inputRange: [0, 1], outputRange: [0, -18] });
    return (
      <Animated.View
        style={[
          styles.openBookWrap,
          {
            opacity: openReveal.interpolate({ inputRange: [0, 1], outputRange: [0.72, 1] }),
            transform: [
              { perspective: 1000 },
              {
                rotateZ: openReveal.interpolate({ inputRange: [0, 1], outputRange: ["-8deg", "0deg"] }),
              },
              {
                scale: openReveal.interpolate({ inputRange: [0, 1], outputRange: [1.08, 1] }),
              },
            ],
          },
        ]}
      >
        <Animated.View
          style={[
            styles.bookContainer,
            { transform: [{ perspective: 800 }, { translateX: slipShift }, { rotateY: slipTurn }] },
          ]}
        >
          <View style={styles.bookSpine} />
          <View style={styles.bookPage}>
            <View style={styles.bookHeader}>
              <View style={{ flex: 1 }}>
                <Text style={styles.bookPageKicker}>CHAPTER · {year}</Text>
                <Text style={styles.bookDateTitle}>{dateLabel}</Text>
              </View>
              <Pressable
                style={styles.closeBookBtn}
                onPress={() => {
                  feel("tap");
                  setViewPhase("dial");
                }}
              >
                <Text style={styles.closeBookText}>Dial</Text>
              </Pressable>
            </View>

            <ScrollView contentContainerStyle={styles.bookEntries}>
              {dayMemories.length === 0 ? (
                <View style={styles.blankPageBox}>
                  <Text style={styles.blankPageText}>A quiet day. Nothing was written here.</Text>
                </View>
              ) : (
                dayMemories.map((item) => (
                  <Pressable
                    key={item.clientId}
                    style={styles.bookEntryCard}
                    onPress={() => {
                      feel("open");
                      onSelectMemory(item);
                    }}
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
        </Animated.View>
      </Animated.View>
    );
  }

  return (
    <ScrollView
      style={styles.dialScroll}
      contentContainerStyle={styles.wrapper}
      showsVerticalScrollIndicator={false}
      scrollEnabled={!wheelActive}
    >
      <Pressable style={styles.journal} onPress={triggerCinematicPageTurn}>
        <View style={styles.journalPages}>
          <View style={styles.journalPageLine} />
          <View style={styles.journalPageLine} />
          <View style={styles.journalPageLine} />
        </View>
        <View style={styles.journalCover}>
          <View style={styles.journalSpine}>
            <View style={styles.spineBand} />
            <View style={styles.spineBand} />
          </View>
          <View style={styles.journalFace}>
            <Text style={styles.coverMicro}>PERSONAL ARCHIVE</Text>
            <View style={styles.coverRule} />
            <Text style={styles.coverTitle}>Memory Book</Text>
            <View style={styles.coverRule} />
            <Text style={styles.coverStamp} numberOfLines={1}>{stamp}</Text>
          </View>
          <View style={styles.journalBand} />
        </View>
      </Pressable>

      <View style={styles.lockerPlate}>
        <View style={styles.wheelsRow}>
          <SlidingWheel
            label="DAY"
            items={dayItems}
            selectedIndex={Math.max(0, clampedDay - 1)}
            onCommit={selectDay}
            onActiveChange={onWheelActive}
          />
          <SlidingWheel
            label="MONTH"
            items={monthItems}
            selectedIndex={Math.min(month, monthItems.length - 1)}
            onCommit={selectMonth}
            onActiveChange={onWheelActive}
          />
          <SlidingWheel
            label="YEAR"
            items={yearItems}
            selectedIndex={Math.max(0, year - 1980)}
            onCommit={selectYear}
            onActiveChange={onWheelActive}
          />
        </View>
      </View>

    </ScrollView>
  );
}

const styles = StyleSheet.create({
  dialScroll: { flex: 1 },
  wrapper: {
    alignItems: "center",
    paddingHorizontal: theme.spacing.lg,
    paddingBottom: 8,
    gap: 10,
  },
  journal: {
    width: 188,
    height: 124,
    position: "relative",
  },
  journalPages: {
    position: "absolute",
    top: 0,
    bottom: 0,
    left: 10,
    right: 0,
    backgroundColor: "#F3EEE3",
    borderRadius: 10,
    borderWidth: 1,
    borderColor: "#E4D8C4",
    flexDirection: "row",
    justifyContent: "flex-end",
    alignItems: "stretch",
    gap: 2,
    paddingRight: 3,
    paddingVertical: 16,
  },
  journalPageLine: {
    width: 1,
    backgroundColor: "rgba(92, 74, 52, 0.35)",
  },
  journalCover: {
    position: "absolute",
    top: 0,
    left: 0,
    right: 8,
    bottom: 0,
    flexDirection: "row",
    backgroundColor: "#2C261F",
    borderRadius: 10,
    overflow: "hidden",
    shadowColor: "#14120E",
    shadowOpacity: 0.22,
    shadowRadius: 16,
    shadowOffset: { width: 0, height: 10 },
  },
  journalSpine: {
    width: 16,
    backgroundColor: "#1C1814",
    borderRightWidth: 1,
    borderRightColor: "#3A332B",
    alignItems: "center",
    justifyContent: "space-evenly",
    paddingVertical: 22,
  },
  spineBand: {
    width: 8,
    height: 2,
    borderRadius: 1,
    backgroundColor: "#4A4036",
  },
  journalFace: {
    flex: 1,
    alignItems: "center",
    justifyContent: "center",
    gap: 7,
    paddingLeft: 8,
    paddingRight: 26,
  },
  journalBand: {
    position: "absolute",
    top: 0,
    bottom: 0,
    right: 16,
    width: 8,
    backgroundColor: "#6B4636",
  },
  coverMicro: {
    fontSize: 9,
    fontWeight: "700",
    letterSpacing: 1.6,
    color: "#A39888",
  },
  coverRule: {
    width: 64,
    height: 1,
    backgroundColor: "rgba(244, 241, 234, 0.42)",
  },
  coverTitle: {
    fontSize: 18,
    lineHeight: 22,
    fontWeight: "600",
    fontFamily: theme.fonts.serif,
    color: "#F4F1EA",
    textAlign: "center",
  },
  coverStamp: {
    fontSize: 10,
    fontWeight: "700",
    letterSpacing: 1.1,
    color: "#C9C0B2",
  },
  lockerPlate: {
    width: "100%",
    ...theme.glassCard,
    borderRadius: 24,
    paddingVertical: 8,
    paddingHorizontal: 12,
  },
  wheelsRow: { flexDirection: "row", justifyContent: "space-between", gap: 8 },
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
  wheelEndMark: { fontSize: 16, color: theme.colors.textMuted, opacity: 0.45 },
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
  },
  wheelActiveText: {
    fontSize: 22,
    fontWeight: "600",
    fontFamily: theme.fonts.serif,
    color: theme.colors.textPrimary,
    fontVariant: ["tabular-nums"],
  },
  cinemaStage: {
    flex: 1,
    marginTop: -72,
    zIndex: 6,
    alignItems: "center",
    justifyContent: "flex-end",
  },
  cinemaVeil: {
    ...StyleSheet.absoluteFillObject,
    backgroundColor: "#090909",
  },
  cinemaTitleBlock: {
    position: "absolute",
    top: 86,
    left: 28,
    right: 28,
    alignItems: "center",
    zIndex: 30,
    gap: 6,
  },
  cinemaKicker: {
    fontSize: 11,
    fontWeight: "700",
    letterSpacing: 3,
    color: "rgba(247,244,238,0.62)",
  },
  cinemaTitle: {
    fontSize: 26,
    lineHeight: 32,
    textAlign: "center",
    fontFamily: theme.fonts.serif,
    color: "#F7F4EE",
  },
  fanStage: {
    width: "100%",
    height: 390,
    alignItems: "center",
    justifyContent: "flex-end",
    marginBottom: 8,
  },
  fanPage: {
    position: "absolute",
    bottom: 18,
    left: "50%",
    marginLeft: -52,
    width: 104,
    height: 148,
    backgroundColor: "#F6F3EC",
    borderRadius: 2,
    paddingTop: 16,
    paddingHorizontal: 12,
    shadowColor: "#000000",
    shadowOpacity: 0.45,
    shadowRadius: 16,
    shadowOffset: { width: 0, height: 10 },
  },
  fanSheet: { flex: 1, gap: 8 },
  fanRule: {
    height: 1,
    width: "100%",
    backgroundColor: "rgba(38, 34, 28, 0.22)",
  },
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
    shadowColor: "#14120E",
    shadowOpacity: 0.12,
    shadowRadius: 18,
    shadowOffset: { width: 0, height: 10 },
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
  pageTurnBtn: { paddingHorizontal: 10, paddingVertical: 6 },
  pageTurnText: {
    fontSize: 13,
    fontWeight: "600",
    fontFamily: theme.fonts.serif,
    color: "#4A4337",
  },
});
