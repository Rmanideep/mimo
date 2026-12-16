import React from "react";
import Svg, { Circle, Ellipse, Path, Rect } from "react-native-svg";

export type TabKey = "capture" | "timeline" | "people" | "globe" | "ask" | "profile";

interface Props {
  tab: TabKey;
  color: string;
  active: boolean;
  size?: number;
}

/** Crisp Apple-style vector icons for the floating Liquid Glass dock. */
export function TabIcon({ tab, color, active, size = 20 }: Props) {
  const sw = active ? 2.0 : 1.7;

  switch (tab) {
    case "capture":
      return (
        <Svg width={size} height={size} viewBox="0 0 24 24" fill="none">
          <Rect
            x="9"
            y="3"
            width="6"
            height="11"
            rx="3"
            stroke={color}
            strokeWidth={sw}
            fill={active ? color : "none"}
            fillOpacity={active ? 0.16 : 0}
          />
          <Path
            d="M5.5 11.5a6.5 6.5 0 0 0 13 0M12 18v3M9 21h6"
            stroke={color}
            strokeWidth={sw}
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </Svg>
      );

    case "timeline":
      return (
        <Svg width={size} height={size} viewBox="0 0 24 24" fill="none">
          <Path
            d="M4 5.5A2.5 2.5 0 0 1 6.5 3H12v17H6.5A2.5 2.5 0 0 0 4 22V5.5ZM20 5.5A2.5 2.5 0 0 0 17.5 3H12v17h5.5A2.5 2.5 0 0 1 20 22V5.5Z"
            stroke={color}
            strokeWidth={sw}
            strokeLinejoin="round"
            fill={active ? color : "none"}
            fillOpacity={active ? 0.12 : 0}
          />
          <Path
            d="M7.5 8h2M7.5 11.5h2M14.5 8h2M14.5 11.5h2"
            stroke={color}
            strokeWidth={1.5}
            strokeLinecap="round"
          />
        </Svg>
      );

    case "people":
      return (
        <Svg width={size} height={size} viewBox="0 0 24 24" fill="none">
          <Circle
            cx="9.5"
            cy="8"
            r="3.2"
            stroke={color}
            strokeWidth={sw}
            fill={active ? color : "none"}
            fillOpacity={active ? 0.14 : 0}
          />
          <Path
            d="M3.5 19.5c.6-3.2 2.9-5 6-5s5.4 1.8 6 5"
            stroke={color}
            strokeWidth={sw}
            strokeLinecap="round"
          />
          <Circle cx="16.8" cy="9.2" r="2.3" stroke={color} strokeWidth={1.6} />
          <Path
            d="M16.5 14.5c2.2.3 3.7 1.7 4.2 4.2"
            stroke={color}
            strokeWidth={1.6}
            strokeLinecap="round"
          />
        </Svg>
      );

    case "globe":
      return (
        <Svg width={size} height={size} viewBox="0 0 24 24" fill="none">
          <Circle
            cx="12"
            cy="12"
            r="8.5"
            stroke={color}
            strokeWidth={sw}
            fill={active ? color : "none"}
            fillOpacity={active ? 0.12 : 0}
          />
          <Ellipse cx="12" cy="12" rx="3.8" ry="8.5" stroke={color} strokeWidth={1.5} />
          <Path d="M3.8 12h16.4M5 8h14M5 16h14" stroke={color} strokeWidth={1.4} strokeLinecap="round" />
        </Svg>
      );

    case "ask":
      return (
        <Svg width={size} height={size} viewBox="0 0 24 24" fill="none">
          <Path
            d="M12 3l1.9 5.6L19.5 10.5l-5.6 1.9L12 18l-1.9-5.6L4.5 10.5l5.6-1.9L12 3Z"
            stroke={color}
            strokeWidth={sw}
            strokeLinejoin="round"
            fill={active ? color : "none"}
            fillOpacity={active ? 0.18 : 0}
          />
          <Path
            d="M18.5 16.5l.7 1.8 1.8.7-1.8.7-.7 1.8-.7-1.8-1.8-.7 1.8-.7.7-1.8Z"
            fill={color}
          />
        </Svg>
      );

    case "profile":
      return (
        <Svg width={size} height={size} viewBox="0 0 24 24" fill="none">
          <Circle
            cx="12"
            cy="12"
            r="8.5"
            stroke={color}
            strokeWidth={sw}
            fill={active ? color : "none"}
            fillOpacity={active ? 0.12 : 0}
          />
          <Circle cx="12" cy="9.5" r="2.7" stroke={color} strokeWidth={1.6} />
          <Path
            d="M7.2 18.2c1-2.2 2.7-3.2 4.8-3.2s3.8 1 4.8 3.2"
            stroke={color}
            strokeWidth={1.6}
            strokeLinecap="round"
          />
        </Svg>
      );
  }
}
