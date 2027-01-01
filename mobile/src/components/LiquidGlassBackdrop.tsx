import React, { useMemo } from "react";
import { StyleSheet, View } from "react-native";
import Svg, { Defs, RadialGradient, Rect, Stop } from "react-native-svg";

import {
  inferExperienceEmotion,
  PLUTCHIK_WHEEL,
  PlutchikEmotion,
} from "../utils/plutchik";

export type { PlutchikEmotion };

interface Props {
  userSeed?: string;
  activityLevel?: number;
  experienceCounts?: Partial<Record<PlutchikEmotion, number>>;
  memorySignatures?: string[];
}

function hashSeed(seed: string): number {
  let h = 2166136261;
  for (let i = 0; i < seed.length; i++) {
    h ^= seed.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return Math.abs(h);
}

function hslToHex(h: number, s: number, l: number): string {
  const hue = ((h % 360) + 360) % 360;
  const sat = Math.max(0, Math.min(100, s)) / 100;
  const light = Math.max(0, Math.min(100, l)) / 100;
  const a = sat * Math.min(light, 1 - light);
  const f = (n: number) => {
    const k = (n + hue / 30) % 12;
    const color = light - a * Math.max(Math.min(k - 3, 9 - k, 1), -1);
    return Math.round(255 * color)
      .toString(16)
      .padStart(2, "0");
  };
  return `#${f(0)}${f(8)}${f(4)}`;
}

function inferEmotionHue(text: string, fallbackHue: number): number {
  if (!text.trim()) return fallbackHue;
  return PLUTCHIK_WHEEL[inferExperienceEmotion(text)].hue;
}

/**
 * Living Apple-26 Liquid Glass backdrop:
 * - Starts plain white when the knowledge graph is empty (0 memories).
 * - Gradually adds Plutchik-wheel colors as tagged experiences grow.
 */
export function LiquidGlassBackdrop({
  userSeed = "mimo-founder",
  activityLevel = 0,
  experienceCounts,
  memorySignatures = [],
}: Props) {
  const orbs = useMemo(() => {
    const totalMemories = Math.max(activityLevel, memorySignatures.length);
    if (totalMemories <= 0) return [];

    const userHash = hashSeed(userSeed);
    const progress = Math.min(1, totalMemories / 24);
    const layerCount = Math.min(10, totalMemories);

    const moodHueBias = Object.fromEntries(
      (Object.keys(PLUTCHIK_WHEEL) as PlutchikEmotion[]).map((emotion) => [
        emotion,
        PLUTCHIK_WHEEL[emotion].hue,
      ])
    ) as Record<PlutchikEmotion, number>;
    const ranked = (Object.keys(moodHueBias) as PlutchikEmotion[]).sort(
      (a, b) => (experienceCounts?.[b] ?? 0) - (experienceCounts?.[a] ?? 0)
    );
    const topMood = ranked[0] ?? "trust";
    const baseHue = ((userHash % 360) * 0.25 + moodHueBias[topMood] * 0.75) % 360;

    return Array.from({ length: layerCount }, (_, idx) => {
      const sig = memorySignatures[idx] ?? `${userSeed}-${idx}-${totalMemories}`;
      const h = hashSeed(`${userSeed}:${idx}:${sig}`);
      const emoHue = inferEmotionHue(sig, (baseHue + idx * 45) % 360);
      const hue = (emoHue + (h % 16) - 8 + 360) % 360;
      const saturation = 38 + ((h >> 3) % 18) + Math.round(progress * 16);
      const lightness = 74 + ((h >> 6) % 10);
      const cx = `${12 + (h % 76)}%`;
      const cy = `${10 + ((h >> 8) % 80)}%`;
      const r = `${38 + ((h >> 12) % 26)}%`;
      const opacity = Number(
        Math.max(0.14, Math.min(0.62, 0.14 + progress * 0.44 - idx * 0.02)).toFixed(2)
      );

      return {
        id: `orb-${idx}-${h % 9973}`,
        cx,
        cy,
        r,
        color: hslToHex(hue, saturation, lightness),
        opacity,
      };
    });
  }, [userSeed, activityLevel, experienceCounts, memorySignatures]);

  return (
    <View style={styles.root} pointerEvents="none">
      <Svg width="100%" height="100%" style={StyleSheet.absoluteFill}>
        <Defs>
          {orbs.map((orb) => (
            <RadialGradient key={orb.id} id={orb.id} cx={orb.cx} cy={orb.cy} r={orb.r}>
              <Stop offset="0%" stopColor={orb.color} stopOpacity={orb.opacity} />
              <Stop offset="100%" stopColor="#FAF9F6" stopOpacity="0" />
            </RadialGradient>
          ))}
        </Defs>
        <Rect x="0" y="0" width="100%" height="100%" fill="#FAF9F6" />
        {orbs.map((orb) => (
          <Rect key={`${orb.id}-rect`} x="0" y="0" width="100%" height="100%" fill={`url(#${orb.id})`} />
        ))}
      </Svg>
    </View>
  );
}

const styles = StyleSheet.create({
  root: {
    ...StyleSheet.absoluteFillObject,
  },
});
