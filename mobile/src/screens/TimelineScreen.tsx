import React, { useEffect, useMemo, useState } from "react";
import { Pressable, StyleSheet, Text, View } from "react-native";

import { CircularCalendarBook } from "../components/CircularCalendarBook";
import { listLocalMemories } from "../db/localQueue";
import { syncWithServer } from "../services/sync";
import { theme } from "../theme";
import { LocalMemoryItem } from "../types";

interface Props {
  refreshKey: number;
  onSelectMemory: (item: LocalMemoryItem) => void;
}

export function TimelineScreen({ refreshKey, onSelectMemory }: Props) {
  const [memories, setMemories] = useState<LocalMemoryItem[]>([]);

  useEffect(() => {
    listLocalMemories().then(setMemories);
    syncWithServer()
      .then(() => listLocalMemories().then(setMemories))
      .catch(() => undefined);
  }, [refreshKey]);

  const onThisDay = useMemo(() => {
    const now = new Date();
    const m = now.getMonth();
    const d = now.getDate();
    const y = now.getFullYear();
    return memories.find((item) => {
      const dt = new Date(item.recordedAt);
      return dt.getMonth() === m && dt.getDate() === d && dt.getFullYear() < y;
    });
  }, [memories]);

  return (
    <View style={styles.container}>
      <View style={styles.header}>
        <Text style={styles.headlineMuted}>
          Memory <Text style={styles.headlineBold}>Book.</Text>
        </Text>
        {onThisDay ? (
          <Pressable style={styles.recallPill} onPress={() => onSelectMemory(onThisDay)}>
            <Text style={styles.recallText}>
              On this day in {new Date(onThisDay.recordedAt).getFullYear()} →
            </Text>
          </Pressable>
        ) : null}
      </View>
      <CircularCalendarBook memories={memories} onSelectMemory={onSelectMemory} />
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: theme.colors.background },
  header: {
    paddingHorizontal: theme.spacing.lg,
    paddingTop: 18,
    paddingBottom: 8,
    gap: 8,
  },
  headlineMuted: {
    ...theme.type.h1,
    fontFamily: theme.fonts.sans,
    fontWeight: "400",
    color: theme.colors.textMuted,
  },
  headlineBold: {
    fontWeight: "700",
    color: theme.colors.textPrimary,
  },
  recallPill: {
    alignSelf: "flex-start",
    backgroundColor: theme.colors.accentSoft,
    paddingHorizontal: 12,
    paddingVertical: 5,
    borderRadius: theme.radius.pill,
  },
  recallText: {
    fontSize: 12,
    fontWeight: "600",
    color: theme.colors.accent,
  },
});
