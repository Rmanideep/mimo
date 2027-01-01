import React, { useMemo } from "react";
import { StyleSheet, View } from "react-native";
import Svg, { Defs, RadialGradient, Rect, Stop } from "react-native-svg";

import { PLUTCHIK_WHEEL, PlutchikEmotion } from "../utils/plutchik";

export type { PlutchikEmotion };

interface Props {
  userSeed?: string;
  experienceCounts?: Partial<Record<PlutchikEmotion, number>>;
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

function rankedEmotions(counts?: Partial<Record<PlutchikEmotion, number>>): PlutchikEmotion[] {
  return (Object.keys(PLUTCHIK_WHEEL) as PlutchikEmotion[])
    .filter((emotion) => (counts?.[emotion] ?? 0) > 0)
    .sort((a, b) => (counts?.[b] ?? 0) - (counts?.[a] ?? 0));
}

function pickEmotion(
  ranked: PlutchikEmotion[],
  counts: Partial<Record<PlutchikEmotion, number>>,
  ticket: number
): PlutchikEmotion {
  const total = ranked.reduce((sum, emotion) => sum + (counts[emotion] ?? 0), 0);
  let cursor = ticket % Math.max(total, 1);
  for (const emotion of ranked) {
    cursor -= counts[emotion] ?? 0;
    if (cursor < 0) return emotion;
  }
  return ranked[0];
}

/**
 * Living backdrop colored by the emotion tally.
 * No tagged experiences means a plain canvas. Fewer emotion types means less color.
 * The emotion with the higher tally owns more of the wash.
 */
export function LiquidGlassBackdrop({
  userSeed = "mimo-founder",
  experienceCounts,
}: Props) {
  const scene = useMemo(() => {
    const ranked = rankedEmotions(experienceCounts);
    const total = ranked.reduce((sum, emotion) => sum + (experienceCounts?.[emotion] ?? 0), 0);
    if (ranked.length === 0 || total <= 0) {
      return { washes: [], dominant: null as null | { color: string; opacity: number } };
    }

    const distinct = ranked.length;
    const richness = distinct / 8;
    const dominantEmotion = ranked[0];
    const dominantShare = (experienceCounts?.[dominantEmotion] ?? 0) / total;
    const dominant = {
      color: PLUTCHIK_WHEEL[dominantEmotion].color,
      opacity: Number((0.06 + richness * 0.08 + dominantShare * 0.16).toFixed(2)),
    };

    const washes = ranked.map((emotion, idx) => {
      const swatch = PLUTCHIK_WHEEL[emotion];
      const share = (experienceCounts?.[emotion] ?? 0) / total;
      const h = hashSeed(`${userSeed}:${emotion}:${idx}`);
      return {
        id: `wash-${emotion}-${h % 9973}`,
        cx: `${12 + (h % 76)}%`,
        cy: `${10 + ((h >> 8) % 80)}%`,
        r: `${34 + Math.round(share * 42)}%`,
        color: swatch.color,
        opacity: Number(Math.max(0.1, Math.min(0.72, 0.08 + richness * 0.16 + share * 0.5)).toFixed(2)),
      };
    });

    const extraCount = Math.max(0, Math.min(4, Math.floor(total / 8)));
    for (let idx = 0; idx < extraCount; idx += 1) {
      const emotion = pickEmotion(ranked, experienceCounts ?? {}, idx * 11 + hashSeed(userSeed));
      const swatch = PLUTCHIK_WHEEL[emotion];
      const share = (experienceCounts?.[emotion] ?? 0) / total;
      const h = hashSeed(`${userSeed}:extra:${emotion}:${idx}`);
      washes.push({
        id: `extra-${idx}-${emotion}-${h % 9973}`,
        cx: `${8 + (h % 84)}%`,
        cy: `${8 + ((h >> 8) % 84)}%`,
        r: `${28 + Math.round(share * 30)}%`,
        color: hslToHex(swatch.hue, 58, 64),
        opacity: Number((0.1 + share * 0.28).toFixed(2)),
      });
    }

    return { washes, dominant };
  }, [userSeed, experienceCounts]);

  return (
    <View style={styles.root} pointerEvents="none">
      <Svg width="100%" height="100%" style={StyleSheet.absoluteFill}>
        <Defs>
          {scene.washes.map((orb) => (
            <RadialGradient key={orb.id} id={orb.id} cx={orb.cx} cy={orb.cy} r={orb.r}>
              <Stop offset="0%" stopColor={orb.color} stopOpacity={orb.opacity} />
              <Stop offset="100%" stopColor="#FAF9F6" stopOpacity="0" />
            </RadialGradient>
          ))}
        </Defs>
        <Rect x="0" y="0" width="100%" height="100%" fill="#FAF9F6" />
        {scene.dominant ? (
          <Rect
            x="0"
            y="0"
            width="100%"
            height="100%"
            fill={scene.dominant.color}
            opacity={scene.dominant.opacity}
          />
        ) : null}
        {scene.washes.map((orb) => (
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
