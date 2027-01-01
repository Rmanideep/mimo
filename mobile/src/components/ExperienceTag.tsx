import React from "react";
import { StyleSheet, Text, View } from "react-native";

import { inferExperienceEmotion, memoryEmotionText, swatchFor } from "../utils/plutchik";
import { LocalMemoryItem } from "../types";

interface Props {
  memory: Pick<LocalMemoryItem, "title" | "rawText" | "transcriptText">;
}

export function ExperienceTag({ memory }: Props) {
  const emotion = inferExperienceEmotion(memoryEmotionText(memory));
  const swatch = swatchFor(emotion);

  return (
    <View
      style={[
        styles.pill,
        { backgroundColor: swatch.soft, borderColor: swatch.border },
      ]}
      accessibilityLabel={`Experience: ${swatch.label}`}
    >
      <View style={[styles.dot, { backgroundColor: swatch.color }]} />
      <Text style={[styles.label, { color: swatch.ink }]}>{swatch.label}</Text>
    </View>
  );
}

const styles = StyleSheet.create({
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
