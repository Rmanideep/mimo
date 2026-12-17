import React, { useEffect, useMemo, useRef, useState } from "react";
import { Animated, Easing, Pressable, ScrollView, StyleSheet, Text, View } from "react-native";

import { RealisticGlobe } from "../components/RealisticGlobe";
import { GlobeMarker } from "../components/RealisticGlobe.types";
import { getServerUrl, listLocalMemories } from "../db/localQueue";
import { fetchEntities, fetchEntityDetail, fetchRemoteMemories } from "../services/api";
import { theme } from "../theme";
import { feel } from "../utils/feel";
import { EntityItem, LocalMemoryItem, RemoteMemory } from "../types";

const KNOWN_PLACE_COORDS: Record<string, { lat: number; lon: number }> = {
  hyderabad: { lat: 17.385, lon: 78.4867 },
  goa: { lat: 15.2993, lon: 74.124 },
  bangalore: { lat: 12.9716, lon: 77.5946 },
  bengaluru: { lat: 12.9716, lon: 77.5946 },
  mumbai: { lat: 19.076, lon: 72.8777 },
  delhi: { lat: 28.6139, lon: 77.209 },
  chennai: { lat: 13.0827, lon: 80.2707 },
  kolkata: { lat: 22.5726, lon: 88.3639 },
  pune: { lat: 18.5204, lon: 73.8567 },
  jaipur: { lat: 26.9124, lon: 75.7873 },
  london: { lat: 51.5074, lon: -0.1278 },
  "new york": { lat: 40.7128, lon: -74.006 },
  "san francisco": { lat: 37.7749, lon: -122.4194 },
  tokyo: { lat: 35.6762, lon: 139.6503 },
  paris: { lat: 48.8566, lon: 2.3522 },
  singapore: { lat: 1.3521, lon: 103.8198 },
  dubai: { lat: 25.2048, lon: 55.2708 },
};

interface PlaceCluster {
  id: string;
  name: string;
  lat: number;
  lon: number;
  entityId?: string;
  memories: { id: string; recordedAt: string; text: string }[];
}

interface Props {
  onOpenSourceId: (sourceId: string) => void;
}

export function GlobeScreen({ onOpenSourceId }: Props) {
  const [places, setPlaces] = useState<EntityItem[]>([]);
  const [remoteMemories, setRemoteMemories] = useState<RemoteMemory[]>([]);
  const [localMemories, setLocalMemories] = useState<LocalMemoryItem[]>([]);
  const [selectedPlace, setSelectedPlace] = useState<PlaceCluster | null>(null);
  const [selectedDateKey, setSelectedDateKey] = useState<string | null>(null);
  const [expandedMonths, setExpandedMonths] = useState<Record<string, boolean>>({});
  const [focusMarkerId, setFocusMarkerId] = useState<string | null>(null);

  const sheetAnim = useRef(new Animated.Value(380)).current;

  useEffect(() => {
    (async () => {
      setLocalMemories(await listLocalMemories());
      try {
        const serverUrl = await getServerUrl();
        const [entList, memRes] = await Promise.all([
          fetchEntities(serverUrl, "place"),
          fetchRemoteMemories(serverUrl),
        ]);
        setPlaces(entList);
        setRemoteMemories(memRes.items);
      } catch {
        // Offline — localMemories still render
      }
    })();
  }, []);

  useEffect(() => {
    if (selectedPlace) {
      feel("open");
      sheetAnim.setValue(380);
      Animated.spring(sheetAnim, {
        toValue: 0,
        friction: 8,
        tension: 68,
        useNativeDriver: true,
      }).start();
    }
  }, [selectedPlace, sheetAnim]);

  const closeSheet = () => {
    feel("tap");
    Animated.timing(sheetAnim, {
      toValue: 380,
      duration: 220,
      easing: Easing.in(Easing.cubic),
      useNativeDriver: true,
    }).start(() => {
      setSelectedPlace(null);
      setSelectedDateKey(null);
      setFocusMarkerId(null);
    });
  };

  // Collapse nearby points (~0.35 deg) into 1 red dot per place
  const placeClusters: PlaceCluster[] = useMemo(() => {
    const clusters: PlaceCluster[] = [];

    const addPoint = (
      id: string,
      name: string,
      lat: number,
      lon: number,
      memory?: { id: string; recordedAt: string; text: string },
      entityId?: string
    ) => {
      const cleanName = name.trim().replace(/\s+district$/i, "").trim();
      const existing = clusters.find(
        (c) =>
          c.name.toLowerCase() === cleanName.toLowerCase() ||
          (Math.abs(c.lat - lat) < 0.35 && Math.abs(c.lon - lon) < 0.35)
      );
      if (existing) {
        if (entityId && !existing.entityId) existing.entityId = entityId;
        if (memory && !existing.memories.some((m) => m.id === memory.id)) {
          existing.memories.push(memory);
        }
        return;
      }
      clusters.push({
        id,
        name: cleanName,
        lat,
        lon,
        entityId,
        memories: memory ? [memory] : [],
      });
    };

    for (const m of remoteMemories) {
      if (m.captured_latitude != null && m.captured_longitude != null) {
        addPoint(
          `mem-${m.id}`,
          m.captured_place_name || "Current Place",
          m.captured_latitude,
          m.captured_longitude,
          {
            id: m.id,
            recordedAt: m.recorded_at,
            text: m.raw_text || m.transcript_text || "",
          }
        );
      }
    }

    for (const m of localMemories) {
      if (m.capturedLatitude != null && m.capturedLongitude != null) {
        addPoint(
          `loc-${m.clientId}`,
          m.capturedPlaceName || "Current Place",
          m.capturedLatitude,
          m.capturedLongitude,
          {
            id: m.serverId || m.clientId,
            recordedAt: m.recordedAt,
            text: m.rawText || m.transcriptText || "",
          }
        );
      }
    }

    return clusters;
  }, [remoteMemories, localMemories]);

  const markers: GlobeMarker[] = useMemo(
    () => placeClusters.map((d) => ({ id: d.id, name: d.name, lat: d.lat, lon: d.lon })),
    [placeClusters]
  );

  // Group all memories by calendar date (newest date first, chronological conversations within each date)
  const groupedByDate = useMemo(() => {
    if (!selectedPlace) return [];
    const sorted = [...selectedPlace.memories].sort(
      (a, b) => new Date(b.recordedAt).getTime() - new Date(a.recordedAt).getTime()
    );
    const byDate = new Map<
      string,
      {
        dateKey: string;
        label: string;
        items: { id: string; recordedAt: string; text: string }[];
      }
    >();
    for (const mem of sorted) {
      const d = new Date(mem.recordedAt);
      const isValid = !Number.isNaN(d.getTime());
      const dateKey = isValid
        ? `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(
            d.getDate()
          ).padStart(2, "0")}`
        : mem.recordedAt;
      const label = isValid
        ? d.toLocaleDateString(undefined, {
            year: "numeric",
            month: "short",
            day: "numeric",
          })
        : mem.recordedAt;
      const group = byDate.get(dateKey);
      if (group) {
        group.items.push(mem);
      } else {
        byDate.set(dateKey, { dateKey, label, items: [mem] });
      }
    }
    const groups = Array.from(byDate.values());
    for (const g of groups) {
      g.items.sort(
        (a, b) => new Date(a.recordedAt).getTime() - new Date(b.recordedAt).getTime()
      );
    }
    return groups;
  }, [selectedPlace]);

  const groupedByMonth = useMemo(() => {
    const byMonth = new Map<
      string,
      {
        monthKey: string;
        monthLabel: string;
        dates: typeof groupedByDate;
        totalMemories: number;
      }
    >();
    for (const g of groupedByDate) {
      const firstDate = g.items[0]?.recordedAt;
      const d = firstDate ? new Date(firstDate) : new Date(NaN);
      const isValid = !Number.isNaN(d.getTime());
      const monthKey = isValid
        ? `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}`
        : "unknown";
      const monthLabel = isValid
        ? d.toLocaleDateString(undefined, { year: "numeric", month: "long" })
        : "Other";
      const existing = byMonth.get(monthKey);
      if (existing) {
        existing.dates.push(g);
        existing.totalMemories += g.items.length;
      } else {
        byMonth.set(monthKey, {
          monthKey,
          monthLabel,
          dates: [g],
          totalMemories: g.items.length,
        });
      }
    }
    return Array.from(byMonth.values());
  }, [groupedByDate]);

  const activeDateGroup = useMemo(
    () => groupedByDate.find((g) => g.dateKey === selectedDateKey) ?? null,
    [groupedByDate, selectedDateKey]
  );

  const openPlace = async (markerId: string) => {
    const cluster = placeClusters.find((d) => d.id === markerId);
    if (!cluster) return;
    setSelectedDateKey(null);
    setExpandedMonths({});
    setFocusMarkerId(markerId);
    if (cluster.entityId) {
      try {
        const serverUrl = await getServerUrl();
        const detail = await fetchEntityDetail(serverUrl, cluster.entityId);
        const merged = [...cluster.memories];
        for (const s of detail.sources) {
          if (!merged.some((m) => m.id === s.id)) {
            merged.push({
              id: s.id,
              recordedAt: s.recorded_at,
              text: s.raw_text || s.transcript_text || "",
            });
          }
        }
        setSelectedPlace({
          ...cluster,
          memories: merged,
        });
        return;
      } catch {
        // Fallback to cluster
      }
    }
    setSelectedPlace(cluster);
  };

  return (
    <View style={styles.root}>
      <View style={styles.content}>
        <Text style={styles.headlineMuted}>
          Places <Text style={styles.headlineBold}>Visited.</Text>
        </Text>

        <View style={styles.globeStage}>
          <RealisticGlobe
            markers={markers}
            focusMarkerId={focusMarkerId}
            onSelectMarker={openPlace}
          />
        </View>
      </View>

      {/* Bottom-up Sliding Place Sheet when a red dot is tapped */}
      {selectedPlace ? (
        <View style={styles.sheetOverlay}>
          <Pressable style={styles.backdrop} onPress={closeSheet} />
          <Animated.View style={[styles.sheet, { transform: [{ translateY: sheetAnim }] }]}>
            <View style={styles.sheetHandle} />
            <View style={styles.cardHeader}>
              {activeDateGroup ? (
                <Pressable style={styles.titleRow} onPress={() => setSelectedDateKey(null)}>
                  <Text style={styles.backArrow}>←</Text>
                  <Text style={styles.placeTitle}>{activeDateGroup.label}</Text>
                </Pressable>
              ) : (
                <View style={styles.titleRow}>
                  <View style={styles.redDot} />
                  <Text style={styles.placeTitle}>{selectedPlace.name}</Text>
                </View>
              )}
              <Pressable style={styles.closeBtn} onPress={closeSheet}>
                <Text style={styles.closeText}>✕</Text>
              </Pressable>
            </View>

            <ScrollView style={styles.sheetScroll} showsVerticalScrollIndicator={false}>
              {activeDateGroup ? (
                activeDateGroup.items.map((item) => (
                  <Pressable
                    key={item.id}
                    style={styles.conversationCard}
                    onPress={() => {
                      closeSheet();
                      onOpenSourceId(item.id);
                    }}
                  >
                    <Text style={styles.timeText}>
                      {new Date(item.recordedAt).toLocaleTimeString([], {
                        hour: "numeric",
                        minute: "2-digit",
                      })}
                    </Text>
                    <Text style={styles.bodyText}>
                      {item.text.trim() || "Recorded memory"}
                    </Text>
                  </Pressable>
                ))
              ) : groupedByDate.length === 0 ? (
                <Text style={styles.emptyText}>No dated memories recorded here yet.</Text>
              ) : groupedByMonth.length > 1 ? (
                groupedByMonth.map((month, idx) => {
                  const isOpen = expandedMonths[month.monthKey] ?? idx === 0;
                  return (
                    <View key={month.monthKey} style={styles.monthSection}>
                      <Pressable
                        style={styles.monthHeader}
                        onPress={() =>
                          setExpandedMonths((prev) => ({
                            ...prev,
                            [month.monthKey]: !isOpen,
                          }))
                        }
                      >
                        <View>
                          <Text style={styles.monthTitle}>{month.monthLabel}</Text>
                          <Text style={styles.monthMeta}>
                            {month.dates.length} {month.dates.length === 1 ? "day" : "days"} · {month.totalMemories}{" "}
                            {month.totalMemories === 1 ? "entry" : "entries"}
                          </Text>
                        </View>
                        <Text style={styles.openArrow}>{isOpen ? "⌄" : "›"}</Text>
                      </Pressable>
                      {isOpen
                        ? month.dates.map((group) => (
                            <Pressable
                              key={group.dateKey}
                              style={[styles.memoryRow, styles.nestedMemoryRow]}
                              onPress={() => setSelectedDateKey(group.dateKey)}
                            >
                              <Text style={styles.dateText}>{group.label}</Text>
                              <Text style={styles.openArrow}>→</Text>
                            </Pressable>
                          ))
                        : null}
                    </View>
                  );
                })
              ) : (
                groupedByDate.map((group) => (
                  <Pressable
                    key={group.dateKey}
                    style={styles.memoryRow}
                    onPress={() => setSelectedDateKey(group.dateKey)}
                  >
                    <Text style={styles.dateText}>{group.label}</Text>
                    <Text style={styles.openArrow}>→</Text>
                  </Pressable>
                ))
              )}
            </ScrollView>
          </Animated.View>
        </View>
      ) : null}
    </View>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: theme.colors.background },
  content: {
    flex: 1,
    paddingHorizontal: 20,
    paddingTop: 18,
    paddingBottom: 16,
    gap: 16,
  },
  headlineMuted: {
    ...theme.type.h1,
    fontFamily: theme.fonts.sans,
    fontWeight: "400",
    color: theme.colors.textMuted,
  },
  headlineBold: { fontWeight: "700", color: theme.colors.textPrimary },
  globeStage: { flex: 1, justifyContent: "center" },
  sheetOverlay: {
    ...StyleSheet.absoluteFillObject,
    justifyContent: "flex-end",
  },
  backdrop: {
    ...StyleSheet.absoluteFillObject,
    backgroundColor: "rgba(18, 17, 14, 0.28)",
  },
  sheet: {
    ...theme.glassDock,
    backgroundColor: "rgba(255, 255, 255, 0.72)",
    borderTopLeftRadius: 32,
    borderTopRightRadius: 32,
    paddingHorizontal: 22,
    paddingTop: 10,
    paddingBottom: 24,
    maxHeight: "62%",
    gap: 12,
  },
  sheetHandle: {
    width: 38,
    height: 4,
    borderRadius: 2,
    backgroundColor: theme.colors.border,
    alignSelf: "center",
    marginBottom: 4,
  },
  cardHeader: { flexDirection: "row", justifyContent: "space-between", alignItems: "center" },
  titleRow: { flexDirection: "row", alignItems: "center", gap: 8 },
  redDot: { width: 10, height: 10, borderRadius: 5, backgroundColor: "#E53935" },
  placeTitle: { ...theme.type.h2, fontFamily: theme.fonts.serif, color: theme.colors.textPrimary },
  closeBtn: {
    width: 30,
    height: 30,
    borderRadius: 15,
    backgroundColor: theme.colors.surfaceMuted,
    alignItems: "center",
    justifyContent: "center",
  },
  closeText: { fontSize: 13, fontWeight: "600", color: theme.colors.textSecondary },
  sheetScroll: { maxHeight: 280 },
  emptyText: { fontSize: 14, color: theme.colors.textMuted },
  monthSection: {
    borderTopWidth: 1,
    borderTopColor: theme.colors.border,
  },
  monthHeader: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    paddingVertical: 12,
  },
  monthTitle: {
    fontSize: 15,
    fontWeight: "700",
    color: theme.colors.textPrimary,
  },
  monthMeta: {
    fontSize: 12,
    color: theme.colors.textMuted,
    marginTop: 2,
  },
  memoryRow: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    borderTopWidth: 1,
    borderTopColor: theme.colors.border,
    paddingVertical: 12,
  },
  nestedMemoryRow: {
    paddingLeft: 14,
  },
  dateText: {
    fontSize: 15,
    fontWeight: "600",
    color: theme.colors.textPrimary,
  },
  openArrow: {
    fontSize: 16,
    fontWeight: "600",
    color: theme.colors.accentSage,
  },
  backArrow: {
    fontSize: 18,
    fontWeight: "600",
    color: theme.colors.accentSage,
  },
  conversationCard: {
    borderTopWidth: 1,
    borderTopColor: theme.colors.border,
    paddingVertical: 12,
    gap: 4,
  },
  timeText: {
    fontSize: 12,
    fontWeight: "600",
    color: theme.colors.textMuted,
  },
  bodyText: { fontSize: 14, lineHeight: 20, color: theme.colors.textPrimary },
});
