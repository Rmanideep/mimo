import { Platform } from "react-native";

const webGlassBlur =
  Platform.OS === "web"
    ? ({
        backdropFilter: "blur(32px) saturate(210%) brightness(1.03)",
        WebkitBackdropFilter: "blur(32px) saturate(210%) brightness(1.03)",
        boxShadow:
          "inset 0 1.5px 0 rgba(255,255,255,0.94), inset 0 -1px 0 rgba(255,255,255,0.42), inset 1px 0 0 rgba(255,255,255,0.52), 0 10px 28px rgba(20,27,23,0.09)",
      } as Record<string, string>)
    : {};

const webGlassDockBlur =
  Platform.OS === "web"
    ? ({
        backdropFilter: "blur(38px) saturate(225%) contrast(1.02)",
        WebkitBackdropFilter: "blur(38px) saturate(225%) contrast(1.02)",
        boxShadow:
          "inset 0 1.5px 0 rgba(255,255,255,0.98), inset 0 -1.5px 1px rgba(255,255,255,0.45), 0 14px 36px rgba(18,24,20,0.14)",
      } as Record<string, string>)
    : {};

const webGlassPillBlur =
  Platform.OS === "web"
    ? ({
        backdropFilter: "blur(20px) saturate(195%)",
        WebkitBackdropFilter: "blur(20px) saturate(195%)",
        boxShadow:
          "inset 0 1px 0 rgba(255,255,255,0.92), inset 0 -0.5px 0 rgba(255,255,255,0.35), 0 4px 12px rgba(20,27,23,0.06)",
      } as Record<string, string>)
    : {};

/** Apple iOS 26 Liquid Glass palette, specular surfaces, & typography tokens. */
export const theme = {
  fonts: {
    sans: Platform.OS === "web" ? '"SF Pro Display", "Avenir Next", -apple-system, sans-serif' : undefined,
    serif: Platform.OS === "web" ? '"New York", "Baskerville", Georgia, serif' : "serif",
  },
  type: {
    hero: { fontSize: 34, lineHeight: 42, letterSpacing: -0.5 },
    h1: { fontSize: 28, lineHeight: 36, letterSpacing: -0.4, fontWeight: "600" as const },
    h2: { fontSize: 21, lineHeight: 28, letterSpacing: -0.25, fontWeight: "600" as const },
    body: { fontSize: 16, lineHeight: 26 },
    caption: { fontSize: 13, lineHeight: 19 },
    kicker: { fontSize: 10, lineHeight: 14, letterSpacing: 2.0, fontWeight: "700" as const },
  },
  webNoOutline: Platform.OS === "web" ? ({ outlineStyle: "none" } as Record<string, string>) : {},
  webGlassBlur,
  glassCard: {
    backgroundColor: "rgba(255, 255, 255, 0.56)",
    borderWidth: 1,
    borderColor: "rgba(255, 255, 255, 0.88)",
    shadowColor: "#19221C",
    shadowOpacity: 0.09,
    shadowRadius: 20,
    shadowOffset: { width: 0, height: 10 },
    elevation: 5,
    ...webGlassBlur,
  },
  glassDock: {
    backgroundColor: "rgba(255, 255, 255, 0.62)",
    borderWidth: 1,
    borderColor: "rgba(255, 255, 255, 0.94)",
    shadowColor: "#141B17",
    shadowOpacity: 0.15,
    shadowRadius: 26,
    shadowOffset: { width: 0, height: 12 },
    elevation: 12,
    ...webGlassDockBlur,
  },
  glassPill: {
    backgroundColor: "rgba(255, 255, 255, 0.52)",
    borderWidth: 1,
    borderColor: "rgba(255, 255, 255, 0.88)",
    shadowColor: "#161715",
    shadowOpacity: 0.06,
    shadowRadius: 10,
    shadowOffset: { width: 0, height: 4 },
    elevation: 2,
    ...webGlassPillBlur,
  },
  colors: {
    background: "transparent",
    canvas: "#EFECE4",
    surface: "rgba(255, 255, 255, 0.58)",
    surfaceSolid: "#FFFDF9",
    surfaceMuted: "rgba(255, 255, 255, 0.44)",
    border: "rgba(255, 255, 255, 0.78)",
    borderHairline: "rgba(25, 25, 23, 0.08)",
    textPrimary: "#161715",
    textSecondary: "#5A5D57",
    textMuted: "#8B8E86",
    accent: "#161715",
    accentSage: "#2F5E4E",
    accentSoft: "rgba(47, 94, 78, 0.12)",
    danger: "#B23E3E",
    dangerSoft: "rgba(247, 233, 233, 0.85)",
    warning: "#946B2D",
    warningSoft: "rgba(251, 243, 226, 0.85)",
  },
  spacing: {
    xs: 6,
    sm: 14,
    md: 20,
    lg: 26,
    xl: 34,
  },
  radius: {
    sm: 14,
    md: 22,
    lg: 30,
    pill: 999,
  },
};
