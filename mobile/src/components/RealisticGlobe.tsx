import React, { useEffect, useMemo, useRef, useState } from "react";
import { PanResponder, Pressable, StyleSheet, Text, View } from "react-native";
import Svg, {
  Circle,
  ClipPath,
  Defs,
  G,
  Polygon,
  RadialGradient,
  Stop,
  Text as SvgText,
} from "react-native-svg";

import { theme } from "../theme";
import { RealisticGlobeProps } from "./RealisticGlobe.types";

const GLOBE_SIZE = 328;
const CENTER = GLOBE_SIZE / 2;
const BASE_RADIUS = 132;

const LANDMASSES: { name: string; fill: string; coords: [number, number][] }[] = [
  {
    name: "North America",
    fill: "#5B9A68",
    coords: [
      [71, -156], [70, -135], [68, -110], [64, -88], [58, -78], [53, -58], [46, -60],
      [42, -70], [35, -75], [29, -81], [25, -80], [29, -85], [28, -96], [21, -97],
      [21, -87], [16, -88], [13, -83], [9, -79], [8, -83], [14, -92], [18, -104],
      [24, -107], [32, -117], [38, -123], [48, -125], [56, -135], [60, -148], [64, -162],
    ],
  },
  {
    name: "South America",
    fill: "#539460",
    coords: [
      [11, -74], [11, -66], [8, -60], [4, -52], [-1, -49], [-5, -35], [-13, -38],
      [-23, -42], [-34, -53], [-41, -63], [-52, -68], [-55, -67], [-52, -74],
      [-42, -74], [-30, -71], [-18, -71], [-6, -81], [2, -79], [7, -77],
    ],
  },
  {
    name: "Europe",
    fill: "#67A472",
    coords: [
      [36, -9], [41, -9], [43, -9], [44, -2], [48, -4], [51, 2], [54, 8], [57, 10],
      [59, 5], [64, 10], [70, 20], [70, 30], [67, 41], [60, 46], [52, 42], [46, 36],
      [42, 29], [39, 24], [37, 22], [40, 18], [40, 14], [44, 9], [42, 3], [37, -2],
    ],
  },
  {
    name: "UK & Ireland",
    fill: "#67A472",
    coords: [[50, -5], [53, -3], [58, -5], [58, -2], [53, 0], [51, 1]],
  },
  {
    name: "Africa",
    fill: "#79A86B",
    coords: [
      [35, -6], [37, 10], [33, 12], [31, 32], [22, 37], [13, 43], [11, 51], [4, 48],
      [-3, 40], [-12, 40], [-20, 35], [-28, 32], [-34, 23], [-34, 18], [-22, 14],
      [-12, 13], [-4, 11], [4, 9], [5, 1], [5, -8], [12, -17], [21, -17], [29, -11],
    ],
  },
  {
    name: "Asia",
    fill: "#619D6B",
    coords: [
      [68, 45], [72, 70], [74, 105], [72, 140], [66, 175], [60, 165], [54, 142],
      [43, 132], [38, 127], [34, 126], [38, 121], [31, 122], [24, 118], [21, 108],
      [14, 109], [9, 105], [13, 101], [2, 103], [7, 98], [16, 96], [22, 91], [19, 85],
      [12, 80], [8, 77], [16, 73], [22, 69], [25, 62], [26, 56], [22, 59], [13, 45],
      [21, 39], [31, 34], [36, 36], [41, 29], [46, 38], [55, 45],
    ],
  },
  {
    name: "Australia",
    fill: "#8EA96A",
    coords: [
      [-12, 131], [-12, 137], [-15, 136], [-11, 142], [-18, 146], [-26, 153],
      [-35, 151], [-38, 145], [-35, 137], [-32, 128], [-34, 115], [-23, 114], [-17, 122],
    ],
  },
  {
    name: "Greenland",
    fill: "#DCE6EC",
    coords: [[82, -32], [77, -18], [67, -33], [60, -44], [66, -53], [76, -68], [81, -54]],
  },
];

function projectPoint(latDeg: number, lonDeg: number, yawDeg: number, pitchDeg: number, radius: number) {
  const lat = (latDeg * Math.PI) / 180;
  const lon = ((lonDeg + yawDeg) * Math.PI) / 180;
  const pitch = (pitchDeg * Math.PI) / 180;

  const x0 = Math.cos(lat) * Math.sin(lon);
  const y0 = Math.sin(lat);
  const z0 = Math.cos(lat) * Math.cos(lon);

  const y1 = y0 * Math.cos(pitch) - z0 * Math.sin(pitch);
  const z1 = y0 * Math.sin(pitch) + z0 * Math.cos(pitch);

  return {
    x: CENTER + radius * x0,
    y: CENTER - radius * y1,
    z: z1,
    visible: z1 > -0.02,
  };
}

export function RealisticGlobe({ markers, focusMarkerId, onSelectMarker }: RealisticGlobeProps) {
  const [yaw, setYaw] = useState(() => Math.random() * 360 - 180);
  const [pitch, setPitch] = useState(() => (Math.random() - 0.5) * 36);
  const [zoom, setZoom] = useState(0.7);
  const [isDragging, setIsDragging] = useState(false);
  const lastDrag = useRef({ x: 0, y: 0 });
  const radius = BASE_RADIUS * zoom;

  useEffect(() => {
    if (isDragging || focusMarkerId) return;
    const interval = setInterval(() => {
      setYaw((prev) => (prev + 0.3) % 360);
    }, 50);
    return () => clearInterval(interval);
  }, [isDragging, focusMarkerId]);

  useEffect(() => {
    if (!focusMarkerId) return;
    const m = markers.find((item) => item.id === focusMarkerId);
    if (!m) return;
    setYaw(-m.lon);
    setPitch(m.lat);
    setZoom(1.8);
  }, [focusMarkerId, markers]);

  const panResponder = useRef(
    PanResponder.create({
      onStartShouldSetPanResponder: () => true,
      onMoveShouldSetPanResponder: () => true,
      onPanResponderGrant: () => {
        setIsDragging(true);
        lastDrag.current = { x: 0, y: 0 };
      },
      onPanResponderMove: (_evt, gestureState) => {
        const dx = gestureState.dx - lastDrag.current.x;
        const dy = gestureState.dy - lastDrag.current.y;
        lastDrag.current = { x: gestureState.dx, y: gestureState.dy };
        setYaw((prev) => prev + dx * 0.45);
        setPitch((prev) => Math.max(-65, Math.min(65, prev + dy * 0.35)));
      },
      onPanResponderRelease: () => setIsDragging(false),
      onPanResponderTerminate: () => setIsDragging(false),
    })
  ).current;

  const projectedLand = useMemo(() => {
    return LANDMASSES.map((land) => {
      const pts = land.coords.map(([lat, lon]) => projectPoint(lat, lon, yaw, pitch, radius));
      if (pts.filter((p) => p.visible).length < 2) return null;
      const polyStr = pts
        .map((p) => {
          if (p.z >= 0) return `${p.x.toFixed(1)},${p.y.toFixed(1)}`;
          const dx = p.x - CENTER;
          const dy = p.y - CENTER;
          const norm = Math.sqrt(dx * dx + dy * dy) || 1;
          return `${(CENTER + (dx / norm) * radius).toFixed(1)},${(CENTER + (dy / norm) * radius).toFixed(1)}`;
        })
        .join(" ");
      return { name: land.name, fill: land.fill, points: polyStr };
    }).filter((c): c is NonNullable<typeof c> => c !== null);
  }, [yaw, pitch, radius]);

  const projectedPlaces = useMemo(() => {
    return markers
      .map((m) => ({ marker: m, ...projectPoint(m.lat, m.lon, yaw, pitch, radius) }))
      .filter((item) => item.visible)
      .sort((a, b) => a.z - b.z);
  }, [markers, yaw, pitch, radius]);

  return (
    <View style={styles.frame}>
      <View style={styles.globeBox} {...panResponder.panHandlers}>
        <Svg width={GLOBE_SIZE} height={GLOBE_SIZE}>
          <Defs>
            <ClipPath id="earthClip">
              <Circle cx={CENTER} cy={CENTER} r={radius} />
            </ClipPath>
            <RadialGradient id="oceanSphere" cx="34%" cy="28%" r="74%">
              <Stop offset="0%" stopColor="#4FA3E3" />
              <Stop offset="48%" stopColor="#1C5EA3" />
              <Stop offset="85%" stopColor="#0D2F59" />
              <Stop offset="100%" stopColor="#06172E" />
            </RadialGradient>
          </Defs>

          <Circle cx={CENTER} cy={CENTER} r={radius} fill="url(#oceanSphere)" />

          <G clipPath="url(#earthClip)">
            {projectedLand.map((land) => (
              <Polygon
                key={land.name}
                points={land.points}
                fill={land.fill}
                fillOpacity={0.92}
                stroke="rgba(255,255,255,0.18)"
                strokeWidth={0.6}
              />
            ))}
          </G>

          {projectedPlaces.map((item) => (
            <G key={item.marker.id} onPress={() => onSelectMarker(item.marker.id)}>
              <Circle cx={item.x} cy={item.y} r={9} fill="rgba(229, 57, 53, 0.35)" />
              <Circle cx={item.x} cy={item.y} r={4.5} fill="#E53935" stroke="#FFFFFF" strokeWidth={1.2} />
              <SvgText x={item.x + 8} y={item.y + 4} fontSize={11} fontWeight="700" fill="#FFFFFF">
                {item.marker.name}
              </SvgText>
            </G>
          ))}
        </Svg>
      </View>

      <View style={styles.controls}>
        <Pressable style={styles.ctrlBtn} onPress={() => setZoom((z) => Math.min(2.6, Number((z + 0.35).toFixed(2))))}>
          <Text style={styles.ctrlText}>+</Text>
        </Pressable>
        <Pressable style={styles.ctrlBtn} onPress={() => setZoom((z) => Math.max(0.85, Number((z - 0.35).toFixed(2))))}>
          <Text style={styles.ctrlText}>−</Text>
        </Pressable>
        <Pressable style={[styles.ctrlBtn, styles.resetBtn]} onPress={() => setZoom(1)}>
          <Text style={styles.resetText}>{zoom.toFixed(1)}x</Text>
        </Pressable>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  frame: {
    width: "100%",
    height: 350,
    borderRadius: 28,
    overflow: "hidden",
    backgroundColor: "#070D18",
    alignItems: "center",
    justifyContent: "center",
    position: "relative",
  },
  globeBox: { alignItems: "center", justifyContent: "center" },
  controls: {
    position: "absolute",
    top: 14,
    right: 14,
    gap: 6,
    alignItems: "center",
  },
  ctrlBtn: {
    width: 34,
    height: 34,
    borderRadius: 17,
    backgroundColor: "rgba(15, 23, 38, 0.82)",
    borderWidth: 1,
    borderColor: "rgba(255,255,255,0.16)",
    alignItems: "center",
    justifyContent: "center",
  },
  ctrlText: { color: "#FFFFFF", fontSize: 18, fontWeight: "600", lineHeight: 20 },
  resetBtn: { width: 38, height: 26, borderRadius: 13, marginTop: 2 },
  resetText: { color: "#9BB8E8", fontSize: 10, fontWeight: "700" },
});
