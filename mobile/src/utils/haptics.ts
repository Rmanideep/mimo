import { Platform } from "react-native";

/** Trigger crisp native tactile feedback on Android/iOS (no-op on Web). */
export async function triggerHaptic(kind: "tick" | "impact" | "success"): Promise<void> {
  if (Platform.OS === "web") return;
  try {
    // eslint-disable-next-line @typescript-eslint/no-require-imports
    const Haptics = require("expo-haptics") as typeof import("expo-haptics");
    if (kind === "tick") {
      await Haptics.selectionAsync();
    } else if (kind === "impact") {
      await Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Medium);
    } else {
      await Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success);
    }
  } catch {
    // Ignore on unsupported devices
  }
}
