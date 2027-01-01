import React from "react";
import { StyleSheet, Text, View } from "react-native";

import { EmotionTagItem, LocalMemoryItem } from "../types";
import { isPlutchikEmotion, PLUTCHIK_WHEEL, PlutchikEmotion } from "../utils/plutchik";

interface Props {
  memory: Pick<LocalMemoryItem, "emotionTags">;
}

export function ExperienceTag({ memory }: Props) {
  const tags = (memory.emotionTags ?? []).filter((tag): tag is EmotionTagItem =>
    Boolean(tag?.emotion && isPlutchikEmotion(String(tag.emotion)))
  );
  if (tags.length === 0) return null;

  return (
    <View style={styles.row}>
      {tags.map((tag, index) => {
        const swatch = PLUTCHIK_WHEEL[tag.emotion as PlutchikEmotion];
        return (
          <View
            key={`${tag.emotion}-${tag.excerpt}-${index}`}
            style={[styles.pill, { backgroundColor: swatch.soft, borderColor: swatch.border }]}
            accessibilityLabel={`Experience: ${swatch.label}`}
          >
            <View style={[styles.dot, { backgroundColor: swatch.color }]} />
            <Text style={[styles.label, { color: swatch.ink }]}>{swatch.label}</Text>
          </View>
        );
      })}
    </View>
  );
}

const styles = StyleSheet.create({
  row: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 6,
  },
  pill: {
    alignSelf: "flex-start",
    flexDirection: "row",
    alignItems: "center",
    gap: 6,
    paddingHorizontal: 9,
    paddingVertical: 4,
    borderRadius: 999,
    borderWidth: 1,
  },
  dot: {
    width: 7,
    height: 7,
    borderRadius: 4,
  },
  label: {
    fontSize: 11,
    fontWeight: "700",
    letterSpacing: 0.3,
  },
});
