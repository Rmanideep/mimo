export type PlutchikEmotion =
  | "joy"
  | "trust"
  | "fear"
  | "surprise"
  | "sadness"
  | "disgust"
  | "anger"
  | "anticipation";

export type ExperienceKind = "social" | "travel" | "growth" | "cozy" | "reflection";

export interface PlutchikSwatch {
  emotion: PlutchikEmotion;
  label: string;
  hue: number;
  color: string;
  soft: string;
  ink: string;
  border: string;
}

/**
 * Plutchik's wheel of emotions, kept quiet enough for Mimo's glass surfaces.
 * Hues follow the classic wheel: joy yellow, trust light green, fear green,
 * surprise cyan, sadness blue, disgust violet, anger red, anticipation orange.
 */
export const PLUTCHIK_WHEEL: Record<PlutchikEmotion, PlutchikSwatch> = {
  joy: {
    emotion: "joy",
    label: "Joy",
    hue: 48,
    color: "#C9A227",
    soft: "#FBF3D4",
    ink: "#6B5410",
    border: "#E8D48A",
  },
  trust: {
    emotion: "trust",
    label: "Trust",
    hue: 92,
    color: "#6F9A3A",
    soft: "#EEF5E0",
    ink: "#3D5A1C",
    border: "#C9DDA4",
  },
  fear: {
    emotion: "fear",
    label: "Fear",
    hue: 142,
    color: "#2F7A52",
    soft: "#E4F2EA",
    ink: "#1C4A32",
    border: "#B5D6C4",
  },
  surprise: {
    emotion: "surprise",
    label: "Surprise",
    hue: 192,
    color: "#2F8EAE",
    soft: "#E3F3F8",
    ink: "#1A5468",
    border: "#B3D7E4",
  },
  sadness: {
    emotion: "sadness",
    label: "Sadness",
    hue: 216,
    color: "#3A6FB5",
    soft: "#E6EEF8",
    ink: "#234872",
    border: "#B7C9E2",
  },
  disgust: {
    emotion: "disgust",
    label: "Disgust",
    hue: 268,
    color: "#6B54A8",
    soft: "#EEEAF6",
    ink: "#3F3268",
    border: "#C9C0E0",
  },
  anger: {
    emotion: "anger",
    label: "Anger",
    hue: 8,
    color: "#C24A3A",
    soft: "#F8E8E5",
    ink: "#7A2C22",
    border: "#E4B8B1",
  },
  anticipation: {
    emotion: "anticipation",
    label: "Anticipation",
    hue: 28,
    color: "#D07A22",
    soft: "#F8EBD9",
    ink: "#7A4510",
    border: "#E6C49A",
  },
};

export const EXPERIENCE_TO_PLUTCHIK: Record<ExperienceKind, PlutchikEmotion> = {
  social: "trust",
  travel: "surprise",
  growth: "anticipation",
  cozy: "joy",
  reflection: "sadness",
};

const EMOTION_CUES: { emotion: PlutchikEmotion; weight: number; pattern: RegExp }[] = [
  { emotion: "anger", weight: 3, pattern: /\b(angry|anger|rage|furious|hate|hated)\b/ },
  { emotion: "anger", weight: 2, pattern: /\b(annoyed|annoyance|frustrat\w*|irritated)\b/ },
  { emotion: "disgust", weight: 3, pattern: /\b(disgust\w*|loathe|loathing|gross|revolting)\b/ },
  { emotion: "disgust", weight: 1, pattern: /\b(bored|boredom)\b/ },
  { emotion: "fear", weight: 3, pattern: /\b(afraid|fear|scared|terror|panic)\b/ },
  { emotion: "fear", weight: 2, pattern: /\b(anxious|anxiety|worried|worry|nervous|accident|fracture|injur\w*)\b/ },
  { emotion: "sadness", weight: 3, pattern: /\b(sad|sadness|grief|lonely|cry|cried|depress\w*)\b/ },
  { emotion: "sadness", weight: 2, pattern: /\b(tired|unwell|fever\w*|not so good|sorry|miss(?:ed|ing)?|feeling hurt|got hurt|was hurt)\b/ },
  { emotion: "joy", weight: 3, pattern: /\b(happy|joy|joyful|excited|proud|grateful|celebrate|laugh|feeling good|good day)\b/ },
  { emotion: "joy", weight: 2, pattern: /\b(amazing|great|birthday|favourite|favorite|love|loved)\b/ },
  { emotion: "trust", weight: 3, pattern: /\b(trust|best friend|family|grandma|admire)\b/ },
  { emotion: "trust", weight: 2, pattern: /(?<!best )\b(friend|close|care|caring|together|kindness)\b/ },
  { emotion: "surprise", weight: 3, pattern: /\b(surprise\w*|amazed|unexpected|suddenly|wow)\b/ },
  { emotion: "surprise", weight: 1, pattern: /\b(trip|visit|travel|beach|sunset)\b/ },
  { emotion: "anticipation", weight: 3, pattern: /\b(remind|deadline|goal|hope|hoping|want to|going to)\b/ },
  { emotion: "anticipation", weight: 2, pattern: /\b(plan|planning|apply|application|exam|examination|study|prepar\w*|build(?:ing)?|dream|learn|idea|tomorrow|soon)\b/ },
];

export function swatchFor(emotion: PlutchikEmotion): PlutchikSwatch {
  return PLUTCHIK_WHEEL[emotion];
}

export function experienceKindFromEntityType(entityType: string): ExperienceKind {
  if (entityType === "person") return "social";
  if (entityType === "place") return "travel";
  if (entityType === "goal" || entityType === "skill") return "growth";
  if (entityType === "object" || entityType === "book") return "cozy";
  return "reflection";
}

export function inferPlutchikEmotion(
  text: string,
  fallback: PlutchikEmotion = "trust"
): PlutchikEmotion {
  const t = text.toLowerCase();
  const scores: Partial<Record<PlutchikEmotion, number>> = {};
  for (const cue of EMOTION_CUES) {
    const hits = t.match(new RegExp(cue.pattern.source, "g"));
    if (hits?.length) {
      scores[cue.emotion] = (scores[cue.emotion] ?? 0) + cue.weight * Math.min(hits.length, 3);
    }
  }
  let best: PlutchikEmotion | null = null;
  let bestScore = 0;
  for (const emotion of Object.keys(PLUTCHIK_WHEEL) as PlutchikEmotion[]) {
    const score = scores[emotion] ?? 0;
    if (score > bestScore) {
      best = emotion;
      bestScore = score;
    }
  }
  return best ?? fallback;
}

export function inferExperienceEmotion(text: string, entityType?: string): PlutchikEmotion {
  const fallback = entityType
    ? EXPERIENCE_TO_PLUTCHIK[experienceKindFromEntityType(entityType)]
    : "trust";
  return inferPlutchikEmotion(text, fallback);
}

export function memoryEmotionText(item: {
  title?: string | null;
  rawText?: string | null;
  transcriptText?: string | null;
}): string {
  return `${item.title || ""} ${item.rawText || ""} ${item.transcriptText || ""}`.trim();
}

export function isPlutchikEmotion(value: string): value is PlutchikEmotion {
  return value in PLUTCHIK_WHEEL;
}

export function tallyEmotionTags(
  memories: { emotionTags?: { emotion?: string }[] }[]
): Partial<Record<PlutchikEmotion, number>> {
  const counts: Partial<Record<PlutchikEmotion, number>> = {};
  for (const memory of memories) {
    for (const tag of memory.emotionTags ?? []) {
      const emotion = String(tag?.emotion || "");
      if (!isPlutchikEmotion(emotion)) continue;
      counts[emotion] = (counts[emotion] ?? 0) + 1;
    }
  }
  return counts;
}
