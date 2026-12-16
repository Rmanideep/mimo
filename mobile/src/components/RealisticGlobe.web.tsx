import React, { useEffect, useRef, useState } from "react";
import { Pressable, StyleSheet, Text, View } from "react-native";
import * as THREE from "three";

import { theme } from "../theme";
import { GlobeMarker, RealisticGlobeProps } from "./RealisticGlobe.types";

// eslint-disable-next-line @typescript-eslint/no-var-requires
const earthDayMod = require("../../assets/earth-day.jpg");
// eslint-disable-next-line @typescript-eslint/no-var-requires
const earthBumpMod = require("../../assets/earth-bump.png");

function resolveAssetUri(mod: unknown): string {
  if (typeof mod === "string") return mod;
  if (mod && typeof mod === "object") {
    const obj = mod as Record<string, unknown>;
    if (typeof obj.uri === "string") return obj.uri;
    if (typeof obj.default === "string") return obj.default;
  }
  return "";
}

function latLonToVec3(latDeg: number, lonDeg: number, radius = 1): THREE.Vector3 {
  const phi = ((90 - latDeg) * Math.PI) / 180;
  const theta = ((lonDeg + 180) * Math.PI) / 180;
  const x = -radius * Math.sin(phi) * Math.cos(theta);
  const y = radius * Math.cos(phi);
  const z = radius * Math.sin(phi) * Math.sin(theta);
  return new THREE.Vector3(x, y, z);
}

interface ProjectedLabel {
  id: string;
  name: string;
  x: number;
  y: number;
  visible: boolean;
}

const MIN_DIST = 1.32;
const MAX_DIST = 4.2;
const DEFAULT_DIST = 2.55;
const INITIAL_DIST = DEFAULT_DIST / 0.7; // 0.7x default magnification

export function RealisticGlobe({ markers, focusMarkerId, onSelectMarker }: RealisticGlobeProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const [labels, setLabels] = useState<ProjectedLabel[]>([]);
  const [zoomFactor, setZoomFactor] = useState(1);

  const markersRef = useRef<GlobeMarker[]>(markers);
  markersRef.current = markers;

  const onSelectRef = useRef(onSelectMarker);
  onSelectRef.current = onSelectMarker;

  // Shared animation/camera state — start from a random point on the globe
  const initialRotX = useRef((Math.random() - 0.5) * 0.7).current;
  const initialRotY = useRef(Math.random() * Math.PI * 2 - Math.PI).current;
  const stateRef = useRef({
    rotX: initialRotX,
    rotY: initialRotY,
    targetRotX: initialRotX,
    targetRotY: initialRotY,
    dist: INITIAL_DIST,
    targetDist: INITIAL_DIST,
    dragging: false,
    autoSpin: true,
    lastX: 0,
    lastY: 0,
    dragMoved: 0,
    pinchDist: 0,
  });

  const pinGroupRef = useRef<THREE.Group | null>(null);
  const pinMeshesRef = useRef<THREE.Mesh[]>([]);

  // Rebuild 3D red pins whenever markers change
  const syncPins = (group: THREE.Group, items: GlobeMarker[]) => {
    while (group.children.length > 0) {
      const child = group.children[0];
      group.remove(child);
    }
    pinMeshesRef.current = [];

    const headGeo = new THREE.SphereGeometry(0.015, 14, 14);
    const headMat = new THREE.MeshBasicMaterial({ color: 0xe53935 });

    for (const m of items) {
      const surfacePos = latLonToVec3(m.lat, m.lon, 1.004);
      const normal = surfacePos.clone().normalize();

      const holder = new THREE.Group();
      holder.position.copy(surfacePos);
      holder.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), normal);

      // Small red dot on surface
      const head = new THREE.Mesh(headGeo, headMat);
      head.position.y = 0.008;
      head.userData = { markerId: m.id };
      holder.add(head);

      // Invisible larger hit target for easy clicking
      const hitGeo = new THREE.SphereGeometry(0.055, 10, 10);
      const hitMat = new THREE.MeshBasicMaterial({ visible: false });
      const hit = new THREE.Mesh(hitGeo, hitMat);
      hit.position.y = 0.03;
      hit.userData = { markerId: m.id };
      holder.add(hit);

      pinMeshesRef.current.push(head, hit);
      group.add(holder);
    }
  };

  useEffect(() => {
    if (pinGroupRef.current) {
      syncPins(pinGroupRef.current, markers);
    }
  }, [markers]);

  // Fly & zoom to a marker when requested, and resume 0.8x spin when closed
  useEffect(() => {
    if (!focusMarkerId) {
      stateRef.current.autoSpin = true;
      return;
    }
    const target = markers.find((m) => m.id === focusMarkerId);
    if (!target) return;
    const v = latLonToVec3(target.lat, target.lon, 1);
    const ry = Math.atan2(-v.x, v.z);
    const rx = (target.lat * Math.PI) / 180;
    stateRef.current.targetRotY = ry;
    stateRef.current.targetRotX = Math.max(-1.25, Math.min(1.25, rx));
    stateRef.current.targetDist = 1.62;
    stateRef.current.autoSpin = false;
  }, [focusMarkerId, markers]);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;

    const width = host.clientWidth || 340;
    const height = host.clientHeight || 340;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 100);
    camera.position.z = stateRef.current.dist;

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    host.innerHTML = "";
    host.appendChild(renderer.domElement);

    // Lighting
    const ambient = new THREE.AmbientLight(0xdbe8ff, 0.85);
    scene.add(ambient);

    const sunLight = new THREE.DirectionalLight(0xfff8ee, 1.55);
    sunLight.position.set(4, 2.5, 5);
    scene.add(sunLight);

    const rimLight = new THREE.DirectionalLight(0x5da9ff, 0.45);
    rimLight.position.set(-4, -2, -3);
    scene.add(rimLight);

    // Earth Group (rotates as one)
    const earthGroup = new THREE.Group();
    earthGroup.rotation.order = "XYZ";
    earthGroup.rotation.x = stateRef.current.rotX;
    earthGroup.rotation.y = stateRef.current.rotY;
    scene.add(earthGroup);

    const texLoader = new THREE.TextureLoader();
    const dayTex = texLoader.load(resolveAssetUri(earthDayMod));
    dayTex.colorSpace = THREE.SRGBColorSpace;
    const bumpTex = texLoader.load(resolveAssetUri(earthBumpMod));

    const earthGeo = new THREE.SphereGeometry(1, 72, 72);
    const earthMat = new THREE.MeshPhongMaterial({
      map: dayTex,
      bumpMap: bumpTex,
      bumpScale: 0.032,
      specular: new THREE.Color(0x23466e),
      shininess: 14,
    });
    const earthMesh = new THREE.Mesh(earthGeo, earthMat);
    earthGroup.add(earthMesh);

    const pinGroup = new THREE.Group();
    earthGroup.add(pinGroup);
    pinGroupRef.current = pinGroup;
    syncPins(pinGroup, markersRef.current);

    // Pointer & Wheel Handlers
    const raycaster = new THREE.Raycaster();
    const canvas = renderer.domElement;
    canvas.style.touchAction = "none";
    canvas.style.cursor = "grab";

    const onPointerDown = (e: PointerEvent) => {
      stateRef.current.dragging = true;
      stateRef.current.autoSpin = false;
      stateRef.current.lastX = e.clientX;
      stateRef.current.lastY = e.clientY;
      stateRef.current.dragMoved = 0;
      canvas.style.cursor = "grabbing";
    };

    const onPointerMove = (e: PointerEvent) => {
      if (!stateRef.current.dragging) return;
      const dx = e.clientX - stateRef.current.lastX;
      const dy = e.clientY - stateRef.current.lastY;
      stateRef.current.lastX = e.clientX;
      stateRef.current.lastY = e.clientY;
      stateRef.current.dragMoved += Math.abs(dx) + Math.abs(dy);

      const sensitivity = 0.0052 * (stateRef.current.dist / DEFAULT_DIST);
      stateRef.current.targetRotY += dx * sensitivity;
      stateRef.current.targetRotX = Math.max(
        -1.35,
        Math.min(1.35, stateRef.current.targetRotX + dy * sensitivity)
      );
    };

    const onPointerUp = (e: PointerEvent) => {
      if (!stateRef.current.dragging) return;
      stateRef.current.dragging = false;
      canvas.style.cursor = "grab";

      if (stateRef.current.dragMoved < 6) {
        const rect = canvas.getBoundingClientRect();
        const ndc = new THREE.Vector2(
          ((e.clientX - rect.left) / rect.width) * 2 - 1,
          -((e.clientY - rect.top) / rect.height) * 2 + 1
        );
        raycaster.setFromCamera(ndc, camera);
        const hits = raycaster.intersectObjects(pinMeshesRef.current, false);
        if (hits.length > 0) {
          const markerId = hits[0].object.userData?.markerId as string | undefined;
          if (markerId) onSelectRef.current(markerId);
        }
      }
    };

    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      stateRef.current.autoSpin = false;
      const delta = e.deltaY * 0.0018;
      stateRef.current.targetDist = Math.max(
        MIN_DIST,
        Math.min(MAX_DIST, stateRef.current.targetDist + delta)
      );
    };

    const onTouchStart = (e: TouchEvent) => {
      if (e.touches.length === 2) {
        const dx = e.touches[0].clientX - e.touches[1].clientX;
        const dy = e.touches[0].clientY - e.touches[1].clientY;
        stateRef.current.pinchDist = Math.hypot(dx, dy);
      }
    };

    const onTouchMove = (e: TouchEvent) => {
      if (e.touches.length === 2 && stateRef.current.pinchDist > 0) {
        e.preventDefault();
        const dx = e.touches[0].clientX - e.touches[1].clientX;
        const dy = e.touches[0].clientY - e.touches[1].clientY;
        const nextDist = Math.hypot(dx, dy);
        const diff = stateRef.current.pinchDist - nextDist;
        stateRef.current.pinchDist = nextDist;
        stateRef.current.targetDist = Math.max(
          MIN_DIST,
          Math.min(MAX_DIST, stateRef.current.targetDist + diff * 0.006)
        );
      }
    };

    canvas.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerUp);
    canvas.addEventListener("wheel", onWheel, { passive: false });
    canvas.addEventListener("touchstart", onTouchStart, { passive: true });
    canvas.addEventListener("touchmove", onTouchMove, { passive: false });

    const onResize = () => {
      if (!host) return;
      const w = host.clientWidth || 340;
      const h = host.clientHeight || 340;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener("resize", onResize);

    let frameId = 0;
    let tick = 0;
    const animate = () => {
      frameId = requestAnimationFrame(animate);
      const st = stateRef.current;

      if (st.autoSpin && !st.dragging) {
        st.targetRotY += 0.0016;
      }

      st.rotX += (st.targetRotX - st.rotX) * 0.12;
      st.rotY += (st.targetRotY - st.rotY) * 0.12;
      st.dist += (st.targetDist - st.dist) * 0.14;

      earthGroup.rotation.x = st.rotX;
      earthGroup.rotation.y = st.rotY;
      camera.position.z = st.dist;

      // Scale pins slightly smaller as we zoom in so they stay crisp
      const pinScale = Math.max(0.45, Math.min(1.05, (st.dist - 0.85) * 0.55));
      for (const holder of pinGroup.children) {
        holder.scale.setScalar(pinScale);
      }

      renderer.render(scene, camera);

      // Update floating HTML labels every 3 frames
      tick += 1;
      if (tick % 3 === 0) {
        const w = host.clientWidth || 340;
        const h = host.clientHeight || 340;
        const nextLabels: ProjectedLabel[] = [];
        for (const m of markersRef.current) {
          const localPos = latLonToVec3(m.lat, m.lon, 1.045);
          const worldPos = localPos.clone().applyEuler(earthGroup.rotation);
          const visible = worldPos.z > 0.14;
          const projected = worldPos.project(camera);
          nextLabels.push({
            id: m.id,
            name: m.name,
            x: (projected.x * 0.5 + 0.5) * w,
            y: (-projected.y * 0.5 + 0.5) * h,
            visible,
          });
        }
        setLabels(nextLabels);
        setZoomFactor(Number((DEFAULT_DIST / st.dist).toFixed(1)));
      }
    };
    animate();

    return () => {
      cancelAnimationFrame(frameId);
      canvas.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerUp);
      canvas.removeEventListener("wheel", onWheel);
      canvas.removeEventListener("touchstart", onTouchStart);
      canvas.removeEventListener("touchmove", onTouchMove);
      window.removeEventListener("resize", onResize);
      earthGeo.dispose();
      earthMat.dispose();
      renderer.dispose();
    };
  }, []);

  const handleZoom = (delta: number) => {
    stateRef.current.targetDist = Math.max(
      MIN_DIST,
      Math.min(MAX_DIST, stateRef.current.targetDist + delta)
    );
  };

  const handleReset = () => {
    stateRef.current.targetDist = INITIAL_DIST;
    stateRef.current.targetRotX = (Math.random() - 0.5) * 0.6;
    stateRef.current.targetRotY = Math.random() * Math.PI * 2 - Math.PI;
    stateRef.current.autoSpin = true;
  };

  return (
    <View style={styles.frame}>
      <div
        ref={hostRef}
        style={{
          width: "100%",
          height: "100%",
          position: "relative",
          overflow: "hidden",
        }}
      />

      {/* Floating Place Labels */}
      <View pointerEvents="box-none" style={StyleSheet.absoluteFill}>
        {labels.map((lbl) =>
          lbl.visible ? (
            <Pressable
              key={lbl.id}
              onPress={() => onSelectMarker(lbl.id)}
              style={[
                styles.pinLabel,
                {
                  left: lbl.x + 8,
                  top: lbl.y - 12,
                },
              ]}
            >
              <View style={styles.pinDot} />
              <Text style={styles.pinText}>{lbl.name}</Text>
            </Pressable>
          ) : null
        )}
      </View>

      {/* Zoom Controls */}
      <View style={styles.controls}>
        <Pressable style={styles.ctrlBtn} onPress={() => handleZoom(-0.38)}>
          <Text style={styles.ctrlText}>+</Text>
        </Pressable>
        <Pressable style={styles.ctrlBtn} onPress={() => handleZoom(0.38)}>
          <Text style={styles.ctrlText}>−</Text>
        </Pressable>
        <Pressable style={[styles.ctrlBtn, styles.resetBtn]} onPress={handleReset}>
          <Text style={styles.resetText}>{zoomFactor}x</Text>
        </Pressable>
      </View>

      <View pointerEvents="none" style={styles.hintPill}>
        <Text style={styles.hintText}>Drag to spin · Scroll or +/− to zoom</Text>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  frame: {
    width: "100%",
    height: 430,
    backgroundColor: "transparent",
    position: "relative",
  },
  pinLabel: {
    position: "absolute",
    flexDirection: "row",
    alignItems: "center",
    gap: 5,
    backgroundColor: "rgba(255, 255, 255, 0.78)",
    paddingHorizontal: 7,
    paddingVertical: 2,
    borderRadius: theme.radius.pill,
  },
  pinDot: {
    width: 6,
    height: 6,
    borderRadius: 3,
    backgroundColor: "#E53935",
  },
  pinText: {
    color: theme.colors.textPrimary,
    fontSize: 11,
    fontWeight: "600",
  },
  controls: {
    position: "absolute",
    top: 8,
    right: 6,
    gap: 6,
    alignItems: "center",
  },
  ctrlBtn: {
    width: 34,
    height: 34,
    borderRadius: 17,
    ...theme.glassCard,
    alignItems: "center",
    justifyContent: "center",
  },
  ctrlText: {
    color: theme.colors.textPrimary,
    fontSize: 18,
    fontWeight: "600",
    lineHeight: 20,
  },
  resetBtn: {
    width: 38,
    height: 26,
    borderRadius: 13,
    marginTop: 2,
  },
  resetText: {
    color: theme.colors.accentSage,
    fontSize: 10,
    fontWeight: "700",
  },
  hintPill: {
    position: "absolute",
    bottom: 6,
    alignSelf: "center",
    ...theme.glassCard,
    paddingHorizontal: 12,
    paddingVertical: 4,
    borderRadius: theme.radius.pill,
  },
  hintText: {
    color: theme.colors.textSecondary,
    fontSize: 11,
    fontWeight: "500",
  },
});
