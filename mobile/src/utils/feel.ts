import { Platform } from "react-native";

import { triggerHaptic } from "./haptics";

export type FeelKind = "tap" | "open" | "success";

const STORAGE_KEY = "memory_palace_sounds";

type Tone = { freq: number; at: number; dur: number; gain: number };

const TONES: Record<FeelKind, Tone[]> = {
  tap: [{ freq: 740, at: 0, dur: 0.05, gain: 0.028 }],
  open: [
    { freq: 494, at: 0, dur: 0.09, gain: 0.032 },
    { freq: 659, at: 0.055, dur: 0.11, gain: 0.026 },
  ],
  success: [
    { freq: 587, at: 0, dur: 0.12, gain: 0.038 },
    { freq: 880, at: 0.085, dur: 0.16, gain: 0.032 },
  ],
};

let soundsOn = readWebPref();
const lastPlayed: Partial<Record<FeelKind, number>> = {};

function readWebPref(): boolean {
  try {
    return globalThis.localStorage?.getItem(STORAGE_KEY) !== "0";
  } catch {
    return true;
  }
}

export function soundsAreOn(): boolean {
  return soundsOn;
}

export async function loadSoundsPreference(): Promise<boolean> {
  if (Platform.OS === "web") {
    soundsOn = readWebPref();
    return soundsOn;
  }
  try {
    const FileSystem = require("expo-file-system/legacy") as typeof import("expo-file-system/legacy");
    const path = `${FileSystem.documentDirectory}mimo-sounds.txt`;
    const info = await FileSystem.getInfoAsync(path);
    if (info.exists) {
      const text = await FileSystem.readAsStringAsync(path);
      soundsOn = text.trim() !== "0";
    }
  } catch {
    soundsOn = true;
  }
  return soundsOn;
}

export async function setSoundsEnabled(next: boolean): Promise<void> {
  soundsOn = next;
  try {
    globalThis.localStorage?.setItem(STORAGE_KEY, next ? "1" : "0");
  } catch {
    // Browser storage can be blocked. The in-memory flag still holds for this visit.
  }
  if (Platform.OS === "web") return;
  try {
    const FileSystem = require("expo-file-system/legacy") as typeof import("expo-file-system/legacy");
    await FileSystem.writeAsStringAsync(`${FileSystem.documentDirectory}mimo-sounds.txt`, next ? "1" : "0");
  } catch {
    // Keep the in-memory choice even if the file cannot be written.
  }
}

/** A quiet tick, a rising open, or a two-note chime. Haptics stay on when sound is off. */
export function feel(kind: FeelKind): void {
  const now = Date.now();
  if (now - (lastPlayed[kind] ?? 0) < 90) return;
  lastPlayed[kind] = now;
  void triggerHaptic(kind === "success" ? "success" : kind === "open" ? "impact" : "tick");
  if (!soundsOn) return;
  if (Platform.OS === "web") playWeb(kind);
  else void playNative(kind);
}

interface ToneNode {
  type: string;
  frequency: { setValueAtTime: (value: number, time: number) => void };
  connect: (node: unknown) => void;
  start: (time: number) => void;
  stop: (time: number) => void;
}

interface GainNodeLike {
  gain: {
    setValueAtTime: (value: number, time: number) => void;
    exponentialRampToValueAtTime: (value: number, time: number) => void;
  };
  connect: (node: unknown) => void;
}

interface ToneContext {
  currentTime: number;
  state: string;
  destination: unknown;
  resume: () => Promise<void>;
  createOscillator: () => ToneNode;
  createGain: () => GainNodeLike;
}

let audio: ToneContext | null = null;

function audioContext(): ToneContext | null {
  if (audio) return audio;
  const host = globalThis as unknown as {
    AudioContext?: new () => ToneContext;
    webkitAudioContext?: new () => ToneContext;
  };
  const Ctor = host.AudioContext || host.webkitAudioContext;
  if (!Ctor) return null;
  audio = new Ctor();
  return audio;
}

function schedule(ctx: ToneContext, kind: FeelKind): void {
  const now = ctx.currentTime;
  for (const tone of TONES[kind]) {
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    const start = now + tone.at;
    osc.type = "sine";
    osc.frequency.setValueAtTime(tone.freq, start);
    gain.gain.setValueAtTime(0.0001, start);
    gain.gain.exponentialRampToValueAtTime(Math.max(tone.gain, 0.0002), start + 0.012);
    gain.gain.exponentialRampToValueAtTime(0.0001, start + tone.dur);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(start);
    osc.stop(start + tone.dur + 0.02);
  }
}

function playWeb(kind: FeelKind): void {
  const ctx = audioContext();
  if (!ctx) return;
  if (ctx.state === "suspended") {
    void ctx.resume().then(() => schedule(ctx, kind));
    return;
  }
  schedule(ctx, kind);
}

function synthWav(kind: FeelKind): string {
  const sampleRate = 22050;
  const tones = TONES[kind];
  const seconds = Math.max(...tones.map((tone) => tone.at + tone.dur)) + 0.02;
  const count = Math.floor(sampleRate * seconds);
  const samples = new Float32Array(count);
  for (const tone of tones) {
    const start = Math.floor(tone.at * sampleRate);
    const length = Math.floor(tone.dur * sampleRate);
    for (let i = 0; i < length; i += 1) {
      const env = Math.sin((Math.PI * i) / length) ** 1.35;
      samples[start + i] += Math.sin((2 * Math.PI * tone.freq * i) / sampleRate) * tone.gain * 8 * env;
    }
  }
  const bytes = new Uint8Array(44 + count * 2);
  const view = new DataView(bytes.buffer);
  const write = (offset: number, text: string) => {
    for (let i = 0; i < text.length; i += 1) bytes[offset + i] = text.charCodeAt(i);
  };
  write(0, "RIFF");
  view.setUint32(4, 36 + count * 2, true);
  write(8, "WAVE");
  write(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  write(36, "data");
  view.setUint32(40, count * 2, true);
  for (let i = 0; i < count; i += 1) {
    const sample = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
  }
  return toBase64(bytes);
}

function toBase64(bytes: Uint8Array): string {
  const alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  let out = "";
  for (let i = 0; i < bytes.length; i += 3) {
    const a = bytes[i];
    const b = i + 1 < bytes.length ? bytes[i + 1] : 0;
    const c = i + 2 < bytes.length ? bytes[i + 2] : 0;
    const triple = (a << 16) | (b << 8) | c;
    out += alphabet[(triple >> 18) & 63];
    out += alphabet[(triple >> 12) & 63];
    out += i + 1 < bytes.length ? alphabet[(triple >> 6) & 63] : "=";
    out += i + 2 < bytes.length ? alphabet[triple & 63] : "=";
  }
  return out;
}

const nativeUris: Partial<Record<FeelKind, string>> = {};
const nativePlayers: Partial<Record<FeelKind, { seekTo: (seconds: number) => Promise<void>; play: () => void }>> = {};

async function playNative(kind: FeelKind): Promise<void> {
  try {
    const { createAudioPlayer } = require("expo-audio") as typeof import("expo-audio");
    let player = nativePlayers[kind];
    if (!player) {
      if (!nativeUris[kind]) {
        const FileSystem = require("expo-file-system/legacy") as typeof import("expo-file-system/legacy");
        const path = `${FileSystem.cacheDirectory}mimo-${kind}.wav`;
        await FileSystem.writeAsStringAsync(path, synthWav(kind), {
          encoding: FileSystem.EncodingType.Base64,
        });
        nativeUris[kind] = path;
      }
      const created = createAudioPlayer(nativeUris[kind]!);
      created.volume = 0.45;
      player = created;
      nativePlayers[kind] = player;
    }
    await player.seekTo(0);
    player.play();
  } catch {
    // A missing speaker should never block the gesture.
  }
}
