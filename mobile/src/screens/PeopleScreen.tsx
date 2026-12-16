import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Alert,
  Animated,
  Image,
  Pressable,
  RefreshControl,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
} from "react-native";
import * as ImagePicker from "expo-image-picker";
import Svg, { Defs, RadialGradient, Rect, Stop } from "react-native-svg";

import { getServerUrl } from "../db/localQueue";
import {
  addEntityFact,
  correctFact,
  deleteFact,
  deleteRelationship,
  fetchEntities,
  fetchEntityDetail,
  fetchSelfProfile,
  mergeEntities,
  updateEntity,
} from "../services/api";
import { theme } from "../theme";
import { EntityDetail, EntityItem, FactItem, RelationshipItem, SelfProfile } from "../types";

const WARM_SIGNALS = ["great", "good", "kind", "funny", "fun", "helped", "happy", "inspired", "friend", "warm", "amazing", "love"];
const DIFFICULT_SIGNALS = ["bad", "hurt", "stressed", "conflict", "argument", "disappointed", "difficult", "angry", "failed", "tense"];

interface AuraSummary {
  goodPct: number;
  neutralPct: number;
  badPct: number;
  fillPct: number; // 20% -> 100% as you get to know them
  dominantColor: string;
  softBg: string;
  borderTint: string;
  topTrait: string | null;
}

function colorForRole(
  rels: RelationshipItem[],
): { dominantColor: string; softBg: string; borderTint: string } | null {
  const types = rels.map((rel) => rel.relation_type.toLowerCase());
  const hit = (pattern: RegExp) => types.some((label) => pattern.test(label));
  if (hit(/grand|mother|father|\bmom\b|\bdad\b|brother|sister|\bson\b|daughter|spouse|wife|husband|\bfamily\b/)) {
    return { dominantColor: "#8C4A3A", softBg: "#F8F1EC", borderTint: "#E4CFC4" };
  }
  if (hit(/best/)) {
    return { dominantColor: "#285A68", softBg: "#ECF4F6", borderTint: "#C4DCE2" };
  }
  if (hit(/close/)) {
    return { dominantColor: "#2F6A5A", softBg: "#E7F3EE", borderTint: "#C5E0D4" };
  }
  if (hit(/friend/)) {
    return { dominantColor: "#4A7463", softBg: "#F0F6F2", borderTint: "#D2E3D9" };
  }
  return null;
}

function computeAura(detail?: EntityDetail | null, fallbackDesc?: string | null): AuraSummary {
  const facts = detail?.facts ?? [];
  const sources = detail?.sources ?? [];
  const rels = detail?.relationships ?? [];
  const vibeTag = (detail?.entity.description ?? fallbackDesc ?? "").toLowerCase();

  let good = vibeTag === "warm" ? 3 : 0;
  let bad = vibeTag === "difficult" ? 3 : 0;
  let neutral = vibeTag === "neutral" ? 2 : 0;
  let closeRelBonus = 0;

  for (const r of rels) {
    const rt = r.relation_type.toLowerCase();
    if (/(friend|family|brother|sister|partner|best|close)/.test(rt)) {
      good += 2;
      closeRelBonus += 8;
    }
  }

  for (const f of facts) {
    const t = `${f.predicate} ${f.object_value}`.toLowerCase();
    if (WARM_SIGNALS.some((w) => t.includes(w))) {
      good += 1;
      if (t.includes("friend")) closeRelBonus += 6;
    } else if (DIFFICULT_SIGNALS.some((w) => t.includes(w))) {
      bad += 1;
    } else {
      neutral += 1;
    }
  }
  for (const s of sources) {
    const t = (s.raw_text || s.transcript_text || "").toLowerCase();
    const g = WARM_SIGNALS.filter((w) => t.includes(w)).length;
    const b = DIFFICULT_SIGNALS.filter((w) => t.includes(w)).length;
    if (g > b) good += 1;
    else if (b > g) bad += 1;
    else neutral += 1;
  }

  const total = good + bad + neutral;
  const goodPct = total === 0 ? 0 : Math.round((good / total) * 100);
  const badPct = total === 0 ? 0 : Math.round((bad / total) * 100);
  const neutralPct = total === 0 ? 100 : Math.max(0, 100 - goodPct - badPct);

  const roleColor = colorForRole(rels);
  // Color follows the role the notes name. A pile of facts does not paint someone.
  const fillPct = roleColor
    ? Math.min(100, Math.max(42, sources.length * 10 + facts.length * 3 + closeRelBonus))
    : 0;

  let dominantColor = "#6E7E78";
  let softBg = "#F3F5F4";
  let borderTint = "#DCE2DF";
  if (roleColor) {
    dominantColor = roleColor.dominantColor;
    softBg = roleColor.softBg;
    borderTint = roleColor.borderTint;
  }

  const activeFacts = facts.filter((f) => {
    if (f.valid_until) return false;
    if (!["stated", "extracted"].includes(f.epistemic_status)) return false;
    const v = f.object_value.replace(/_/g, " ").trim();
    const vl = v.toLowerCase();
    if (!vl || ["true", "false", "yes", "no", "self"].includes(vl)) return false;
    // Skip bare numbers, bare dates, or raw location-only fragments
    if (/^\d+$/.test(vl)) return false;
    if (/^(january|february|march|april|may|june|july|august|september|october|november|december)\s+\d+/i.test(vl)) {
      return false;
    }
    return true;
  });

  // A card shows a recorded detail only. It does not turn that detail into a new sentence.
  const traitOrFillerPreds = new Set([
    "personality_trait",
    "has_trait",
    "trait",
    "personality",
    "physical_trait",
    "height",
    "appearance",
    "age_category",
    "attempt_count",
  ]);

  const factsByNewest = [...activeFacts].sort(
    (a, b) => new Date(b.valid_from).getTime() - new Date(a.valid_from).getTime()
  );
  const meaningfulFacts = factsByNewest.filter((f) => {
    const pred = f.predicate.toLowerCase();
    if (traitOrFillerPreds.has(pred)) return false;
    if (/relationship|girlfriend|boyfriend/.test(pred)) return false;
    return true;
  });
  const cardPriority = [
    "occupation",
    "works_as",
    "profession",
    "organization",
    "work_status",
    "preparing_for",
    "has_condition",
    "location",
    "current_location",
    "hometown",
    "staying_at",
  ];
  const highlightFact =
    cardPriority
      .map((pred) => meaningfulFacts.find((f) => f.predicate.toLowerCase() === pred))
      .find((fact) => fact != null) ?? meaningfulFacts[0];
  const statedHighlight =
    highlightFact && ["stated", "extracted"].includes(highlightFact.epistemic_status)
      ? highlightFact
      : null;
  const topTrait: string | null = statedHighlight
    ? statedHighlight.predicate.toLowerCase() === "staying_at"
      ? `Staying at ${statedHighlight.object_value.replace(/_/g, " ").trim()}`
      : statedHighlight.object_value.replace(/_/g, " ").trim()
    : null;

  return { goodPct, neutralPct, badPct, fillPct, dominantColor, softBg, borderTint, topTrait };
}

interface DossierRow {
  label: string;
  value: string;
}

interface Dossier {
  identity: string | null;
  note: string | null;
  traits: string[];
  rows: DossierRow[];
}

const ROW_LABELS: Record<string, string> = {
  birthday: "Birthday",
  has_birthday: "Birthday",
  has_birthdate: "Birthday",
  location: "Based in",
  current_location: "Based in",
  state: "State",
  hometown: "From",
  origin_location: "From",
  staying_at: "Staying",
  organization: "Organization",
  employer: "Organization",
  works_at: "Organization",
  works_for: "Organization",
  flies: "Aircraft",
  flies_vehicle: "Aircraft",
  operates_vehicle: "Aircraft",
  owns: "Owns",
  likes: "Likes",
  interest: "Likes",
  has_condition: "Health",
  has_injury: "Health",
  missed_event: "Missed",
  preparing_for: "Preparing",
  attempting_exam: "Preparing",
  current_goal: "Now",
  work_status: "Work",
  occupation_status: "Work",
  background: "Background",
  age_group: "Age",
  physical_attribute: "Appearance",
  physical_trait: "Appearance",
  height: "Appearance",
  recent_note: "Lately",
  visited_from: "Visited from",
};

const TRAIT_PREDS = new Set(["personality_trait", "has_trait", "trait", "personality", "leadership_quality"]);
const IDENTITY_PREDS = new Set(["occupation", "works_as", "profession", "rank", "role"]);

function composeDossier(
  name: string,
  facts: FactItem[],
  rels: RelationshipItem[],
  subjectId?: string,
): Dossier {
  const active = facts.filter((fact) => {
    if (subjectId && fact.subject_entity_id !== subjectId) return false;
    if (fact.valid_until) return false;
    if (!["stated", "extracted"].includes(fact.epistemic_status)) return false;
    const value = fact.object_value.replace(/_/g, " ").trim();
    if (!value || ["true", "false", "yes", "no", "self", "none"].includes(value.toLowerCase())) return false;
    if (new RegExp(`\\b${name}\\b`, "i").test(value) && value.toLowerCase() !== name.toLowerCase()) return false;
    return true;
  });

  const relToYou = rels
    .filter((rel) => (rel.from_entity_name === "SELF" || rel.to_entity_name === "SELF") && !isFamilyRelation(rel.relation_type))
    .map((rel) => rel.relation_type.replace(/_/g, " "))
    .sort((a, b) => {
      const rank = (label: string) =>
        label.includes("best") ? 4 : label.includes("close") ? 3 : label.includes("friend") ? 2 : 1;
      return rank(b) - rank(a);
    })[0];

  const occupation = active.find((fact) => IDENTITY_PREDS.has(fact.predicate.toLowerCase()));
  const identity = [relToYou, occupation?.object_value.replace(/_/g, " ").replace(/\s*\/\s*/g, " · ").trim()]
    .filter((part): part is string => Boolean(part))
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" · ");

  const noteFacts = active.filter((fact) => {
    const pred = fact.predicate.toLowerCase();
    return pred === "relationship_note" || pred === "past_relationship" || /^(girlfriend|boyfriend|wife|husband|partner)_/.test(pred);
  });
  const bareRole = active.find(
    (fact) =>
      ["has_relationship_with", "had_relationship_with"].includes(fact.predicate.toLowerCase()) &&
      ["girlfriend", "boyfriend", "partner"].includes(fact.object_value.trim().toLowerCase())
  );
  const noteParts = noteFacts.map((fact) => fact.object_value.replace(/_/g, " ").trim());
  if (bareRole && noteParts.length === 0) noteParts.push(bareRole.object_value.replace(/_/g, " ").trim());
  const note = noteParts.length ? noteParts.join(". ").replace(/\.\./g, ".") : null;

  const traits = active
    .filter((fact) => TRAIT_PREDS.has(fact.predicate.toLowerCase()))
    .map((fact) => fact.object_value.replace(/_/g, " ").trim())
    .filter((value, index, all) => all.findIndex((item) => item.toLowerCase() === value.toLowerCase()) === index);

  const used = new Set<string>([
    ...(occupation ? [occupation.id] : []),
    ...noteFacts.map((fact) => fact.id),
    ...(bareRole ? [bareRole.id] : []),
    ...active.filter((fact) => TRAIT_PREDS.has(fact.predicate.toLowerCase())).map((fact) => fact.id),
  ]);

  const rowOrder = Object.keys(ROW_LABELS);
  const rows = active
    .filter((fact) => !used.has(fact.id))
    .filter((fact) => !["has_relationship_with", "had_relationship_with", "mentioned", "relation", "role"].includes(fact.predicate.toLowerCase()))
    .map((fact) => ({
      fact,
      label: ROW_LABELS[fact.predicate.toLowerCase()] ?? fact.predicate.replace(/_/g, " "),
      value: fact.object_value.replace(/_/g, " ").trim(),
    }))
    .filter((row, index, all) => all.findIndex((item) => item.value.toLowerCase() === row.value.toLowerCase()) === index)
    .sort((a, b) => {
      const ai = rowOrder.indexOf(a.fact.predicate.toLowerCase());
      const bi = rowOrder.indexOf(b.fact.predicate.toLowerCase());
      return (ai === -1 ? 99 : ai) - (bi === -1 ? 99 : bi);
    })
    .map(({ label, value }) => ({ label, value }))
    .reduce<DossierRow[]>((merged, row) => {
      const existing = merged.find((item) => item.label === row.label);
      if (existing) {
        if (!existing.value.toLowerCase().includes(row.value.toLowerCase())) {
          existing.value = `${existing.value} · ${row.value}`;
        }
        return merged;
      }
      merged.push(row);
      return merged;
    }, []);

  return { identity: identity || null, note, traits, rows };
}

const ROW_SECTION: Record<string, string> = {
  Now: "Right now",
  Preparing: "Right now",
  Work: "Right now",
  Staying: "Right now",
  Lately: "Right now",
  Organization: "Work",
  Aircraft: "Work",
  Birthday: "Life",
  From: "Life",
  "Based in": "Life",
  State: "Life",
  "Visited from": "Life",
  Age: "Life",
  Appearance: "Life",
  Background: "Life",
  Health: "Life",
  Missed: "Life",
  Likes: "Likes",
  Owns: "Owns",
};

function groupRows(rows: DossierRow[]): { title: string; rows: DossierRow[] }[] {
  const order = ["Right now", "Work", "Life", "Likes", "Owns", "Details"];
  const groups = new Map<string, DossierRow[]>();
  for (const row of rows) {
    const title = ROW_SECTION[row.label] ?? "Details";
    const list = groups.get(title) ?? [];
    list.push(row);
    groups.set(title, list);
  }
  return order.filter((title) => groups.has(title)).map((title) => ({ title, rows: groups.get(title) ?? [] }));
}

function isFamilyRelation(relationType: string): boolean {
  return /\b(family|grandma|grandmother|grandfather|grandpa|grandson|granddaughter|grandchild|mother|father|mom|dad|brother|sister|son|daughter|sibling|spouse|wife|husband)\b/.test(
    relationType.toLowerCase().replace(/_/g, " "),
  );
}

function familyRole(relationType: string): string {
  const raw = relationType.toLowerCase().replace(/_/g, " ");
  if (/grandma|grandmother/.test(raw)) return "Grandmother";
  if (/grandpa|grandfather/.test(raw)) return "Grandfather";
  if (/grandson/.test(raw)) return "Grandson";
  if (/granddaughter/.test(raw)) return "Granddaughter";
  if (/grandchild/.test(raw)) return "Grandchild";
  if (/\bmom\b|mother/.test(raw)) return "Mother";
  if (/\bdad\b|father/.test(raw)) return "Father";
  if (/brother/.test(raw)) return "Brother";
  if (/sister/.test(raw)) return "Sister";
  if (/\bson\b/.test(raw)) return "Son";
  if (/daughter/.test(raw)) return "Daughter";
  if (/wife/.test(raw)) return "Wife";
  if (/husband/.test(raw)) return "Husband";
  return raw.replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function inverseFamilyRole(relationType: string, gender?: string | null): string {
  const raw = relationType.toLowerCase().replace(/_/g, " ");
  const g = (gender || "").trim().toLowerCase();
  const female = g === "female";
  const unspecified = g === "" || g === "male";
  if (/grandma|grandmother|grandpa|grandfather/.test(raw)) {
    if (female) return "Granddaughter";
    if (unspecified) return "Grandson";
    return "Grandchild";
  }
  if (/\bmom\b|mother|\bdad\b|father/.test(raw)) {
    if (female) return "Daughter";
    if (unspecified) return "Son";
    return "Child";
  }
  if (/brother|sister/.test(raw)) return female ? "Sister" : "Brother";
  if (/wife/.test(raw)) return female ? "Wife" : "Husband";
  if (/husband/.test(raw)) return female ? "Wife" : "Husband";
  if (/\bson\b|daughter/.test(raw)) return "Parent";
  return familyRole(relationType);
}

function roleOfPerson(rel: RelationshipItem, subjectId: string, gender?: string | null): string {
  const namedId = rel.from_entity_id === subjectId ? rel.to_entity_id : rel.from_entity_id;
  return namedId === rel.to_entity_id ? familyRole(rel.relation_type) : inverseFamilyRole(rel.relation_type, gender);
}

function groupedPeers(rels: RelationshipItem[], subjectId: string): { family: RelationshipItem[]; others: RelationshipItem[] } {
  const rank = (relationType: string) => {
    const label = relationType.toLowerCase();
    if (label.includes("best")) return 6;
    if (label.includes("close")) return 5;
    if (isFamilyRelation(relationType)) return 4;
    if (label.includes("friend")) return 3;
    if (label.includes("colleague") || label.includes("coworker")) return 2;
    return 1;
  };
  const byPeer = new Map<string, RelationshipItem>();
  for (const rel of rels) {
    if (/(will_|play|activity|invited|called|bought)/.test(rel.relation_type.toLowerCase())) continue;
    const peerId = rel.from_entity_id === subjectId ? rel.to_entity_id : rel.from_entity_id;
    const current = byPeer.get(peerId);
    if (!current || rank(rel.relation_type) > rank(current.relation_type)) byPeer.set(peerId, rel);
  }
  const links = Array.from(byPeer.values()).filter((rel) => {
    const other = rel.from_entity_id === subjectId ? rel.to_entity_name : rel.from_entity_name;
    return !/^(uncle|random uncle|uncle's son)$/i.test(other.trim());
  });
  return {
    family: links.filter((rel) => isFamilyRelation(rel.relation_type)),
    others: links.filter((rel) => !isFamilyRelation(rel.relation_type)),
  };
}

function ProfileSection({
  title,
  tone,
  children,
}: {
  title: string;
  tone?: "family";
  children: React.ReactNode;
}) {
  return (
    <View style={[styles.card, tone === "family" && { backgroundColor: "#F8F1EC", borderColor: "#E4CFC4" }]}>
      <Text style={[styles.sectionLabel, tone === "family" && { color: "#8C4A3A" }]}>{title}</Text>
      {children}
    </View>
  );
}

function AppleCardBackdrop({ aura, id }: { aura: AuraSummary; id: string }) {
  // Pure titanium white until you actually know them; peaceful sage -> teal blooms grow with familiarity
  if (aura.fillPct <= 0) {
    return (
      <View
        pointerEvents="none"
        style={[StyleSheet.absoluteFill, { backgroundColor: "#FAF9F6", zIndex: 0 }]}
      />
    );
  }
  const strength = aura.fillPct / 100;
  const primaryOpacity = Math.min(0.68, 0.14 + strength * 0.54);
  const secondaryOpacity = Math.min(0.48, 0.08 + strength * 0.4);

  return (
    <View pointerEvents="none" style={[StyleSheet.absoluteFill, { zIndex: 0 }]}>
      <Svg
        width="100%"
        height="100%"
        preserveAspectRatio="none"
        viewBox="0 0 100 100"
        pointerEvents="none"
      >
        <Defs>
          <RadialGradient id={`warm-${id}`} cx="18%" cy="22%" r="68%">
            <Stop offset="0%" stopColor={aura.dominantColor} stopOpacity={primaryOpacity} />
            <Stop offset="65%" stopColor={aura.softBg} stopOpacity={primaryOpacity * 0.4} />
            <Stop offset="100%" stopColor="#FAF9F6" stopOpacity={0} />
          </RadialGradient>
          <RadialGradient id={`calm-${id}`} cx="84%" cy="82%" r="70%">
            <Stop offset="0%" stopColor="#366D69" stopOpacity={secondaryOpacity} />
            <Stop offset="65%" stopColor="#CAE0DC" stopOpacity={secondaryOpacity * 0.35} />
            <Stop offset="100%" stopColor="#FAF9F6" stopOpacity={0} />
          </RadialGradient>
        </Defs>
        <Rect x="0" y="0" width="100" height="100" fill="#FAF9F6" />
        <Rect x="0" y="0" width="100" height="100" fill={`url(#calm-${id})`} />
        <Rect x="0" y="0" width="100" height="100" fill={`url(#warm-${id})`} />
      </Svg>
    </View>
  );
}

function AnimatedPersonCard({
  person,
  detail,
  index,
  onPress,
}: {
  person: EntityItem;
  detail?: EntityDetail;
  index: number;
  onPress: () => void;
}) {
  const enterAnim = useRef(new Animated.Value(0)).current;
  const aura = useMemo(() => computeAura(detail, person.description), [detail, person.description]);

  useEffect(() => {
    Animated.spring(enterAnim, {
      toValue: 1,
      delay: Math.min(index * 65, 390),
      useNativeDriver: false,
      friction: 7,
    }).start();
  }, [enterAnim, index]);

  const initial = person.canonical_name.slice(0, 1).toUpperCase();

  return (
    <Animated.View
      style={{
        opacity: enterAnim,
        transform: [
          {
            translateY: enterAnim.interpolate({
              inputRange: [0, 1],
              outputRange: [18, 0],
            }),
          },
        ],
      }}
    >
      <Pressable
        style={({ pressed }) => [
          styles.personCard,
          pressed && { opacity: 0.88, transform: [{ scale: 0.98 }] },
        ]}
        onPress={onPress}
      >
        {person.avatar_url ? (
          <Image
            source={{ uri: person.avatar_url }}
            style={[styles.avatarImg, { borderWidth: 2, borderColor: aura.dominantColor, zIndex: 1 }]}
          />
        ) : (
          <View
            style={[
              styles.avatarFallback,
              { backgroundColor: aura.softBg, borderWidth: 1, borderColor: aura.dominantColor, zIndex: 1 },
            ]}
          >
            <Text style={[styles.avatarInitial, { color: aura.dominantColor }]}>{initial}</Text>
          </View>
        )}
        <View style={[styles.personInfo, { zIndex: 1 }]}>
          <Text style={styles.personName}>{person.canonical_name}</Text>
          {aura.topTrait ? (
            <Text style={styles.personMeta} numberOfLines={1}>
              {aura.topTrait}
            </Text>
          ) : null}
        </View>
      </Pressable>
    </Animated.View>
  );
}

function classifyPossession(item: string, note: string): {
  icon: string;
  category: string;
  bg: string;
  border: string;
} {
  const low = item.toLowerCase();
  const nLow = (note || "").toLowerCase();
  if (nLow.includes("lent")) {
    return { icon: "🤝", category: "Lent", bg: "#FDF6EC", border: "#EAD7B7" };
  }
  if (/\b(bike|motorcycle|scooter|car|royal enfield|helmet|vehicle)\b/.test(low)) {
    return { icon: "🏍️", category: "Ride", bg: "#FAF3EB", border: "#E8D5C0" };
  }
  if (nLow === "book" || /\b(book|novel|hurt me|never lie|atomic habits|psychology of money)\b/.test(low)) {
    return { icon: "📚", category: "Book", bg: "#F2F7F4", border: "#D5E5DB" };
  }
  if (/\b(mouse)\b/.test(low)) {
    return { icon: "🖱️", category: "Accessory", bg: "#F1F5F8", border: "#D3DFE8" };
  }
  if (/\b(keyboard)\b/.test(low)) {
    return { icon: "⌨️", category: "Accessory", bg: "#F1F5F8", border: "#D3DFE8" };
  }
  if (/\b(watch|watches|smartwatch)\b/.test(low)) {
    return { icon: "⌚", category: "Wearable", bg: "#F1F5F8", border: "#D3DFE8" };
  }
  if (/\b(earphones|airpods|headphones|earbuds|speaker|audio)\b/.test(low)) {
    return { icon: "🎧", category: "Audio", bg: "#F4F2FA", border: "#DDD6EC" };
  }
  if (/\b(ipad|tablet|iphone|nokia|mobile|phone|smartphone)\b/.test(low)) {
    return { icon: "📱", category: "Device", bg: "#F1F5F8", border: "#D3DFE8" };
  }
  if (/\b(camera|gopro|dslr)\b/.test(low)) {
    return { icon: "📷", category: "Gear", bg: "#F1F5F8", border: "#D3DFE8" };
  }
  if (/\b(macbook|laptop|desktop|pc|monitor|charger|portronics|tonics|gadget)\b/.test(low)) {
    return { icon: "💻", category: "Tech", bg: "#F1F5F8", border: "#D3DFE8" };
  }
  return { icon: "✨", category: "Item", bg: "#F7F6F2", border: theme.colors.border };
}

export function PeopleScreen({ userName, userGender }: { userName?: string; userGender?: string | null }) {
  const [people, setPeople] = useState<EntityItem[]>([]);
  const [detailsMap, setDetailsMap] = useState<Record<string, EntityDetail>>({});
  const [selected, setSelected] = useState<EntityDetail | null>(null);
  const [viewingSelf, setViewingSelf] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [selfProfile, setSelfProfile] = useState<SelfProfile>({
    development: [],
    likes: [],
    dislikes: [],
    habits: [],
    possessions: [],
  });
  const [showMergePicker, setShowMergePicker] = useState(false);
  const [editMode, setEditMode] = useState(false);
  const [editPersonName, setEditPersonName] = useState("");
  const [editAliases, setEditAliases] = useState("");
  const [editDescription, setEditDescription] = useState("");
  const [newFactLabel, setNewFactLabel] = useState("");
  const [newFactValue, setNewFactValue] = useState("");
  const [editingFact, setEditingFact] = useState<FactItem | null>(null);
  const [factLabelDraft, setFactLabelDraft] = useState("");
  const [factDraft, setFactDraft] = useState("");
  const [refreshing, setRefreshing] = useState(false);

  const loadPeople = async () => {
    try {
      const serverUrl = await getServerUrl();
      const [list, selfData] = await Promise.all([
        fetchEntities(serverUrl, "person"),
        fetchSelfProfile(serverUrl).catch(() => null),
      ]);
      const filtered = list.filter((p) => {
        const lower = p.canonical_name.trim().toLowerCase();
        if (lower === "mimo" || lower === "memory palace") return false;
        if (userName && lower === userName.trim().toLowerCase()) return false;
        return true;
      });
      setPeople(filtered);
      if (selfData) setSelfProfile(selfData);

      // Hydrate details so each person is ranked by their true bond with the user
      const entries = await Promise.all(
        filtered.slice(0, 50).map(async (p) => {
          try {
            const d = await fetchEntityDetail(serverUrl, p.id);
            return [p.id, d] as const;
          } catch {
            return null;
          }
        })
      );
      const nextMap: Record<string, EntityDetail> = {};
      for (const item of entries) {
        if (item) nextMap[item[0]] = item[1];
      }
      setDetailsMap(nextMap);
    } catch {
      // Offline
    }
  };

  useEffect(() => {
    loadPeople();
  }, []);

  const handleRefresh = async () => {
    setRefreshing(true);
    await loadPeople();
    setRefreshing(false);
  };

  const openPerson = async (person: EntityItem) => {
    setSelected(
      detailsMap[person.id] ?? {
        entity: person,
        facts: [],
        relationships: [],
        sources: [],
      }
    );
    try {
      const serverUrl = await getServerUrl();
      const detail = await fetchEntityDetail(serverUrl, person.id);
      setSelected(detail);
      setDetailsMap((prev) => ({ ...prev, [person.id]: detail }));
    } catch {
      // Keep cached/initial if offline
    }
  };

  const pickPhoto = async () => {
    if (!selected) return;
    const res = await ImagePicker.launchImageLibraryAsync({
      mediaTypes: ["images"],
      allowsEditing: true,
      aspect: [1, 1],
      quality: 0.5,
      base64: true,
    });
    if (res.canceled || !res.assets?.[0]) return;
    const asset = res.assets[0];
    const uri = asset.base64 ? `data:image/jpeg;base64,${asset.base64}` : asset.uri;
    const serverUrl = await getServerUrl();
    const updated = await updateEntity(serverUrl, selected.entity.id, { avatar_url: uri });
    setSelected({ ...selected, entity: updated });
    loadPeople();
  };

  const handleSetVibe = async (vibe: "warm" | "neutral" | "difficult") => {
    if (!selected) return;
    try {
      const serverUrl = await getServerUrl();
      const updated = await updateEntity(serverUrl, selected.entity.id, { description: vibe });
      const nextDetail = { ...selected, entity: updated };
      setSelected(nextDetail);
      setDetailsMap((prev) => ({ ...prev, [updated.id]: nextDetail }));
    } catch {
      // Offline
    }
  };

  const startEditPerson = () => {
    if (!selected) return;
    setEditPersonName(selected.entity.canonical_name);
    setEditAliases((selected.entity.aliases || []).join(", "));
    setEditDescription(selected.entity.description || "");
    setEditMode((v) => !v);
    setShowMergePicker(false);
    setEditingFact(null);
  };

  const handleSavePersonEdits = async () => {
    if (!selected) return;
    try {
      const serverUrl = await getServerUrl();
      const aliasList = editAliases
        .split(",")
        .map((a) => a.trim())
        .filter(Boolean);
      const updated = await updateEntity(serverUrl, selected.entity.id, {
        canonical_name: editPersonName.trim() || selected.entity.canonical_name,
        aliases: aliasList,
        description: editDescription.trim(),
      });
      const nextDetail = { ...selected, entity: updated };
      setSelected(nextDetail);
      setDetailsMap((prev) => ({ ...prev, [updated.id]: nextDetail }));
      await loadPeople();
      setEditMode(false);
    } catch {
      // Offline
    }
  };

  const handleAddPersonDetail = async () => {
    if (!selected || !newFactLabel.trim() || !newFactValue.trim()) return;
    try {
      const serverUrl = await getServerUrl();
      await addEntityFact(serverUrl, selected.entity.id, newFactLabel.trim(), newFactValue.trim());
      const fresh = await fetchEntityDetail(serverUrl, selected.entity.id);
      setSelected(fresh);
      setDetailsMap((prev) => ({ ...prev, [fresh.entity.id]: fresh }));
      setNewFactLabel("");
      setNewFactValue("");
    } catch {
      // Offline
    }
  };

  const handleSaveFactEdit = async () => {
    if (!selected || !editingFact || !factDraft.trim()) return;
    try {
      const serverUrl = await getServerUrl();
      await correctFact(serverUrl, editingFact.id, {
        predicate: factLabelDraft.trim() || editingFact.predicate,
        object_value: factDraft.trim(),
      });
      const fresh = await fetchEntityDetail(serverUrl, selected.entity.id);
      setSelected(fresh);
      setDetailsMap((prev) => ({ ...prev, [fresh.entity.id]: fresh }));
      setEditingFact(null);
      setFactLabelDraft("");
      setFactDraft("");
    } catch {
      // Offline
    }
  };

  const handleDeleteFact = async (factId: string) => {
    if (!selected) return;
    try {
      const serverUrl = await getServerUrl();
      await deleteFact(serverUrl, factId);
      const fresh = await fetchEntityDetail(serverUrl, selected.entity.id);
      setSelected(fresh);
      setDetailsMap((prev) => ({ ...prev, [fresh.entity.id]: fresh }));
      if (editingFact?.id === factId) {
        setEditingFact(null);
        setFactLabelDraft("");
        setFactDraft("");
      }
    } catch {
      // Offline
    }
  };

  const handleDeleteRelationship = async (relId: string) => {
    if (!selected) return;
    try {
      const serverUrl = await getServerUrl();
      await deleteRelationship(serverUrl, relId);
      const fresh = await fetchEntityDetail(serverUrl, selected.entity.id);
      setSelected(fresh);
      setDetailsMap((prev) => ({ ...prev, [fresh.entity.id]: fresh }));
    } catch {
      // Offline
    }
  };

  const handleMergeInto = async (target: EntityItem) => {
    if (!selected) return;
    try {
      const serverUrl = await getServerUrl();
      await mergeEntities(serverUrl, selected.entity.id, target.id, "Merged duplicate in People");
      setShowMergePicker(false);
      await loadPeople();
      const updatedDetail = await fetchEntityDetail(serverUrl, target.id);
      setSelected(updatedDetail);
    } catch (err) {
      Alert.alert("Merge Failed", err instanceof Error ? err.message : "Could not merge profiles.");
    }
  };

  const computeBondScore = (detail?: EntityDetail): number => {
    if (!detail) return 0;
    let tierScore = 0;
    for (const r of detail.relationships) {
      const rt = r.relation_type.toLowerCase().replace(/_/g, " ");
      if (/\b(best friend|partner|spouse|wife|husband)\b/.test(rt)) {
        tierScore = Math.max(tierScore, 1200);
      } else if (/\b(family|grandma|grandmother|grandfather|mother|father|mom|dad|brother|sister|son|daughter|sibling)\b/.test(rt)) {
        tierScore = Math.max(tierScore, 1100);
      } else if (/\b(close friend)\b/.test(rt)) {
        tierScore = Math.max(tierScore, 800);
      } else if (/\b(friend)\b/.test(rt)) {
        tierScore = Math.max(tierScore, 600);
      } else if (/\b(colleague|coworker|classmate|teammate|mentor)\b/.test(rt)) {
        tierScore = Math.max(tierScore, 400);
      } else if (/\b(acquaintance)\b/.test(rt)) {
        tierScore = Math.max(tierScore, 200);
      }
    }
    const activeFacts = detail.facts.filter((f) => !f.valid_until).length;
    return tierScore + detail.sources.length * 15 + activeFacts * 5;
  };

  const prioritizedPeople = useMemo(() => {
    const base = searchQuery.trim()
      ? people.filter((p) => p.canonical_name.toLowerCase().includes(searchQuery.trim().toLowerCase()))
      : people;
    return [...base].sort((a, b) => {
      const scoreA = computeBondScore(detailsMap[a.id]);
      const scoreB = computeBondScore(detailsMap[b.id]);
      if (scoreB !== scoreA) return scoreB - scoreA;
      return a.canonical_name.localeCompare(b.canonical_name);
    });
  }, [people, detailsMap, searchQuery]);

  if (viewingSelf) {
    const youTitle = userName ? `${userName} (You)` : "You";
    const family = selfProfile.family ?? [];
    const portrait = selfProfile.portrait ?? [];
    const youColor = family.length > 0 ? "#8C4A3A" : "#2F5E4E";
    return (
      <ScrollView style={styles.container} contentContainerStyle={styles.content}>
        <Pressable onPress={() => setViewingSelf(false)}>
          <Text style={styles.backText}>← All People</Text>
        </Pressable>

        <View style={styles.profileHeader}>
          <View
            style={[
              styles.profileAvatarFallback,
              { backgroundColor: "#F8F1EC", borderWidth: 1.5, borderColor: youColor },
            ]}
          >
            <Text style={[styles.profileInitial, { color: youColor }]}>
              {(userName || "Y").slice(0, 1).toUpperCase()}
            </Text>
          </View>
          <Text style={styles.profileName}>{youTitle}</Text>
        </View>

        {family.length === 0 && portrait.length === 0 ? (
          <View style={styles.card}>
            <Text style={styles.legendText}>Important details from your notes will show up here.</Text>
          </View>
        ) : null}
        {family.length > 0 ? (
          <ProfileSection title="Family" tone="family">
            {family.map((person) => (
              <View key={`${person.role}-${person.name}`} style={styles.dossierRow}>
                <Text style={styles.dossierLabel}>{person.role}</Text>
                <Text style={styles.dossierValue}>{person.name}</Text>
              </View>
            ))}
          </ProfileSection>
        ) : null}
        {portrait.length > 0 ? (
          <ProfileSection title="Right now">
            {portrait.map((line) => (
              <View key={`${line.label}-${line.value}`} style={styles.dossierRow}>
                <Text style={styles.dossierLabel}>{line.label}</Text>
                <Text style={styles.dossierValue}>{line.value}</Text>
              </View>
            ))}
          </ProfileSection>
        ) : null}

        <View style={{ flexDirection: "row", gap: 10 }}>
          <View style={[styles.card, { flex: 1, backgroundColor: "#F2F7F4", borderColor: "#D8E5DD" }]}>
            <Text style={[styles.sectionLabel, { color: theme.colors.accentSage }]}>Likes</Text>
            {selfProfile.likes.length === 0 ? (
              <Text style={styles.legendText}>Nothing yet</Text>
            ) : (
              <View style={styles.pillWrap}>
                {selfProfile.likes.map((like) => (
                  <View key={like} style={[styles.traitPill, { backgroundColor: "#FFFFFF", borderColor: "#D8E5DD" }]}>
                    <Text style={styles.traitPillText}>{like}</Text>
                  </View>
                ))}
              </View>
            )}
          </View>
          <View style={[styles.card, { flex: 1, backgroundColor: "#FAF2F2", borderColor: "#ECD9D9" }]}>
            <Text style={[styles.sectionLabel, { color: theme.colors.danger }]}>Dislikes</Text>
            {selfProfile.dislikes.length === 0 ? (
              <Text style={styles.legendText}>Nothing yet</Text>
            ) : (
              <View style={styles.pillWrap}>
                {selfProfile.dislikes.map((dislike) => (
                  <View key={dislike} style={[styles.traitPill, { backgroundColor: "#FFFFFF", borderColor: "#ECD9D9" }]}>
                    <Text style={styles.traitPillText}>{dislike}</Text>
                  </View>
                ))}
              </View>
            )}
          </View>
        </View>

        <View style={styles.card}>
          <Text style={styles.sectionLabel}>Things You Own</Text>
          {selfProfile.possessions.length === 0 ? (
            <Text style={styles.legendText}>Books, tech, rides, and gear you own appear here.</Text>
          ) : (
            <View style={styles.possessionGrid}>
              {selfProfile.possessions.map((p, idx) => {
                const meta = classifyPossession(p.item, p.note);
                return (
                  <View
                    key={`${p.item}-${idx}`}
                    style={[
                      styles.possessionChip,
                      { backgroundColor: meta.bg, borderColor: meta.border },
                    ]}
                  >
                    <Text style={styles.possessionIcon}>{meta.icon}</Text>
                    <View style={{ flex: 1, gap: 2 }}>
                      <Text style={styles.possessionTitle} numberOfLines={3}>
                        {p.item}
                      </Text>
                      <Text style={styles.factChipLabel}>{meta.category}</Text>
                    </View>
                  </View>
                );
              })}
            </View>
          )}
        </View>

        {selfProfile.habits.length > 0 ? (
          <View style={styles.card}>
            <Text style={styles.sectionLabel}>Habits</Text>
            {selfProfile.habits.map((h) => (
              <Text key={h} style={styles.bodyText}>• {h}</Text>
            ))}
          </View>
        ) : null}
      </ScrollView>
    );
  }

  if (selected) {
    const otherPeople = people.filter((p) => p.id !== selected.entity.id);
    const aura = computeAura(selected);
    const dossier = composeDossier(
      selected.entity.canonical_name,
      selected.facts,
      selected.relationships,
      selected.entity.id,
    );
    const links = groupedPeers(selected.relationships, selected.entity.id);
    const sections = groupRows(dossier.rows);
    const activeVibe = (selected.entity.description || "").toLowerCase();

    return (
      <ScrollView style={styles.container} contentContainerStyle={styles.content}>
        <View style={styles.detailTopRow}>
          <Pressable onPress={() => { setSelected(null); setShowMergePicker(false); setEditMode(false); }}>
            <Text style={styles.backText}>← All People</Text>
          </Pressable>
          <View style={{ flexDirection: "row", gap: 14, alignItems: "center" }}>
            <Pressable onPress={startEditPerson}>
              <Text style={styles.backText}>{editMode ? "Done" : "Edit"}</Text>
            </Pressable>
            {otherPeople.length > 0 ? (
              <Pressable onPress={() => { setShowMergePicker((v) => !v); setEditMode(false); }}>
                <Text style={styles.mergeToggleText}>
                  {showMergePicker ? "Cancel Merge" : "Merge"}
                </Text>
              </Pressable>
            ) : null}
          </View>
        </View>

        {editMode ? (
          <View style={styles.card}>
            <Text style={styles.sectionLabel}>Edit Profile</Text>
            <TextInput
              style={styles.searchInput}
              value={editPersonName}
              onChangeText={setEditPersonName}
              placeholder="Name"
              placeholderTextColor={theme.colors.textMuted}
            />
            <TextInput
              style={styles.searchInput}
              value={editAliases}
              onChangeText={setEditAliases}
              placeholder="Nicknames (comma-separated, e.g. Manu, Manny)"
              placeholderTextColor={theme.colors.textMuted}
            />
            <TextInput
              style={[styles.searchInput, { minHeight: 68, textAlignVertical: "top" }]}
              value={editDescription}
              onChangeText={setEditDescription}
              placeholder="Notes / bio about this person..."
              placeholderTextColor={theme.colors.textMuted}
              multiline
            />
            <Pressable style={styles.saveEditBtn} onPress={handleSavePersonEdits}>
              <Text style={styles.saveEditText}>Save Profile</Text>
            </Pressable>

            <Text style={[styles.sectionLabel, { marginTop: 6 }]}>Add Detail</Text>
            <View style={{ flexDirection: "row", gap: 8 }}>
              <TextInput
                style={[styles.searchInput, { flex: 1 }]}
                value={newFactLabel}
                onChangeText={setNewFactLabel}
                placeholder="Label (e.g. works at)"
                placeholderTextColor={theme.colors.textMuted}
              />
              <TextInput
                style={[styles.searchInput, { flex: 1 }]}
                value={newFactValue}
                onChangeText={setNewFactValue}
                placeholder="Value (e.g. Google)"
                placeholderTextColor={theme.colors.textMuted}
              />
            </View>
            <Pressable
              style={[styles.photoBtn, { alignSelf: "flex-start" }]}
              onPress={handleAddPersonDetail}
            >
              <Text style={styles.photoBtnText}>+ Add Detail</Text>
            </Pressable>
          </View>
        ) : null}

        {showMergePicker ? (
          <View style={styles.card}>
            <Text style={styles.sectionLabel}>
              Merge "{selected.entity.canonical_name}" into:
            </Text>
            <View style={styles.pillWrap}>
              {otherPeople.map((target) => (
                <Pressable
                  key={target.id}
                  style={styles.photoBtn}
                  onPress={() => handleMergeInto(target)}
                >
                  <Text style={styles.photoBtnText}>{target.canonical_name}</Text>
                </Pressable>
              ))}
            </View>
          </View>
        ) : null}

        <View style={[styles.card, styles.appleCardSurface, styles.profileHeader, { borderColor: aura.borderTint }]}>
          <AppleCardBackdrop aura={aura} id={`detail-${selected.entity.id}`} />
          {selected.entity.avatar_url ? (
            <Image
              source={{ uri: selected.entity.avatar_url }}
              style={[styles.profileAvatar, { borderWidth: 3, borderColor: aura.dominantColor }]}
            />
          ) : (
            <View
              style={[
                styles.profileAvatarFallback,
                { backgroundColor: aura.softBg, borderWidth: 1.5, borderColor: aura.dominantColor },
              ]}
            >
              <Text style={[styles.profileInitial, { color: aura.dominantColor }]}>
                {selected.entity.canonical_name.slice(0, 1).toUpperCase()}
              </Text>
            </View>
          )}
          <Text style={styles.profileName}>{selected.entity.canonical_name}</Text>
          {dossier.identity ? <Text style={styles.identityLine}>{dossier.identity}</Text> : null}
          {selected.entity.aliases && selected.entity.aliases.length > 0 ? (
            <Text style={styles.legendText}>
              Also known as: {selected.entity.aliases.join(", ")}
            </Text>
          ) : null}
          {selected.entity.description ? (
            <Text style={[styles.bodyText, { textAlign: "center" }]}>
              {selected.entity.description}
            </Text>
          ) : null}
          <Pressable style={styles.photoBtn} onPress={pickPhoto}>
            <Text style={styles.photoBtnText}>
              {selected.entity.avatar_url ? "Change Photo" : "+ Add Photo"}
            </Text>
          </Pressable>
        </View>

        {!editMode && links.family.length > 0 ? (
          <ProfileSection title="Family" tone="family">
            {links.family.map((rel) => {
              const other = rel.from_entity_id === selected.entity.id ? rel.to_entity_name : rel.from_entity_name;
              return (
                <View key={rel.id} style={styles.dossierRow}>
                  <Text style={styles.dossierLabel}>{roleOfPerson(rel, selected.entity.id, userGender)}</Text>
                  <Text style={styles.dossierValue}>{other === "SELF" ? userName || "You" : other}</Text>
                </View>
              );
            })}
          </ProfileSection>
        ) : null}

        {/* About Person (Grouped Personality, Role & Interests — tap in Edit mode to edit any raw fact) */}
        {(() => {
          const fmt = (s: string) => s.replace(/_/g, " ").trim();
          const seenVals = new Set<string>();
          const cleanFacts = selected.facts.filter((f, idx, arr) => {
            if (f.valid_until) return false;
            if (!["stated", "extracted"].includes(f.epistemic_status)) return false;
            const predLow = f.predicate.toLowerCase();
            if (
              /(?:_cost|_fee|_fees|_price|_budget|_amount)$/.test(predLow) ||
              predLow.startsWith("son_education_") ||
              predLow.startsWith("daughter_education_")
            ) {
              return false;
            }
            const val = fmt(f.object_value).toLowerCase();
            if (!val || ["true", "false", "yes", "no", "none", "null"].includes(val)) return false;
            if (seenVals.has(val)) return false;
            const isSubset = arr.some(
              (other, j) =>
                j !== idx &&
                !other.valid_until &&
                fmt(other.object_value).length > fmt(f.object_value).length &&
                fmt(other.object_value).toLowerCase().includes(val)
            );
            if (isSubset) return false;
            seenVals.add(val);
            return true;
          });

          if (!editMode && !dossier.note && dossier.traits.length === 0) return null;

          return (
            <View style={styles.card}>
              <Text style={styles.sectionLabel}>
                {editMode ? `About ${selected.entity.canonical_name} (tap any detail to edit)` : "About"}
              </Text>
              {editMode ? (
                cleanFacts.length === 0 ? (
                  <Text style={styles.legendText}>No details recorded yet.</Text>
                ) : (
                  <View style={styles.factGrid}>
                    {cleanFacts.map((f) => {
                      const label = fmt(f.predicate);
                      const val = fmt(f.object_value);
                      const isWide = val.length > 18 || label.length > 18;
                      return (
                        <Pressable
                          key={f.id}
                          onPress={() => {
                            setEditingFact(f);
                            setFactLabelDraft(label);
                            setFactDraft(val);
                          }}
                          style={[
                            styles.factChip,
                            isWide ? styles.factChipWide : styles.factChipHalf,
                            { backgroundColor: aura.softBg, borderColor: aura.borderTint },
                          ]}
                        >
                          <Text style={styles.factChipLabel}>{label} ✎</Text>
                          <Text style={styles.factChipValue}>{val}</Text>
                        </Pressable>
                      );
                    })}
                  </View>
                )
              ) : !dossier.note && dossier.traits.length === 0 ? (
                <Text style={styles.legendText}>No details recorded yet.</Text>
              ) : (
                <View style={{ gap: 12 }}>
                  {dossier.note ? <Text style={styles.noteText}>{dossier.note}</Text> : null}
                  {dossier.traits.length > 0 ? (
                    <View style={styles.pillWrap}>
                      {dossier.traits.map((trait) => (
                        <View
                          key={trait}
                          style={[
                            styles.traitPill,
                            { backgroundColor: aura.softBg, borderColor: aura.borderTint },
                          ]}
                        >
                          <Text style={styles.traitPillText}>{trait}</Text>
                        </View>
                      ))}
                    </View>
                  ) : null}
                </View>
              )}
          {editingFact ? (
            <View style={{ gap: 8, marginTop: 6 }}>
              <View style={{ flexDirection: "row", gap: 8 }}>
                <TextInput
                  style={[styles.searchInput, { flex: 1 }]}
                  value={factLabelDraft}
                  onChangeText={setFactLabelDraft}
                  placeholder="Label..."
                  placeholderTextColor={theme.colors.textMuted}
                />
                <TextInput
                  style={[styles.searchInput, { flex: 1 }]}
                  value={factDraft}
                  onChangeText={setFactDraft}
                  placeholder="Value..."
                  placeholderTextColor={theme.colors.textMuted}
                />
              </View>
              <View style={{ flexDirection: "row", gap: 8, alignItems: "center" }}>
                <Pressable style={styles.photoBtn} onPress={() => setEditingFact(null)}>
                  <Text style={styles.photoBtnText}>Cancel</Text>
                </Pressable>
                <Pressable style={styles.photoBtn} onPress={() => handleDeleteFact(editingFact.id)}>
                  <Text style={[styles.photoBtnText, { color: theme.colors.danger }]}>Delete</Text>
                </Pressable>
                <Pressable style={styles.saveEditBtn} onPress={handleSaveFactEdit}>
                  <Text style={styles.saveEditText}>Save Detail</Text>
                </Pressable>
              </View>
            </View>
          ) : null}
        </View>
          );
        })()}

        {!editMode
          ? sections.map((group) => (
              <ProfileSection key={group.title} title={group.title}>
                {group.title === "Likes" ? (
                  <View style={styles.pillWrap}>
                    {group.rows.map((row) => (
                      <View key={row.value} style={[styles.traitPill, { backgroundColor: aura.softBg, borderColor: aura.borderTint }]}>
                        <Text style={styles.traitPillText}>{row.value}</Text>
                      </View>
                    ))}
                  </View>
                ) : (
                  group.rows.map((row) => (
                    <View key={`${row.label}-${row.value}`} style={styles.dossierRow}>
                      {group.title === "Owns" ? null : <Text style={styles.dossierLabel}>{row.label}</Text>}
                      <Text style={styles.dossierValue}>{row.value}</Text>
                    </View>
                  ))
                )}
              </ProfileSection>
            ))
          : null}

        {!editMode &&
        links.family.length === 0 &&
        !dossier.note &&
        dossier.traits.length === 0 &&
        sections.length === 0 ? (
          <View style={styles.card}>
            <Text style={styles.legendText}>No details recorded yet.</Text>
          </View>
        ) : null}

        {links.others.length > 0 ? (
          <View style={styles.card}>
            <Text style={styles.sectionLabel}>Connections</Text>
            <View style={styles.pillWrap}>
              {links.others.map((r) => {
                  const fromLabel = r.from_entity_name === "SELF" ? (userName || "You") : r.from_entity_name;
                  const toLabel = r.to_entity_name === "SELF" ? (userName || "You") : r.to_entity_name;
                  const isOutgoing = r.from_entity_id === selected.entity.id;
                  const otherLabel = isOutgoing ? toLabel : fromLabel;
                  const badgeLabel = r.relation_type.replace(/_/g, " ");
                  return (
                    <View
                      key={r.id}
                      style={[
                        styles.connectionPill,
                        { backgroundColor: aura.softBg, borderColor: aura.borderTint },
                      ]}
                    >
                      <View style={[styles.connectionBadge, { backgroundColor: aura.dominantColor }]}>
                        <Text style={styles.connectionBadgeText}>
                          {badgeLabel}
                        </Text>
                      </View>
                      <Text style={styles.connectionPeer}>{otherLabel}</Text>
                      {editMode ? (
                        <Pressable onPress={() => handleDeleteRelationship(r.id)} style={{ paddingLeft: 4 }}>
                          <Text style={[styles.photoBtnText, { color: theme.colors.danger }]}>✕</Text>
                        </Pressable>
                      ) : null}
                    </View>
                  );
                })}
            </View>
          </View>
        ) : null}
      </ScrollView>
    );
  }

  const visiblePeople = prioritizedPeople;

  return (
    <ScrollView
      style={styles.container}
      contentContainerStyle={styles.content}
      refreshControl={<RefreshControl refreshing={refreshing} onRefresh={handleRefresh} />}
    >
      <Text style={styles.headlineMuted}>
        Your <Text style={styles.headlineBold}>People.</Text>
      </Text>

      {people.length >= 3 ? (
        <TextInput
          style={styles.searchInput}
          placeholder="Find someone..."
          placeholderTextColor={theme.colors.textMuted}
          value={searchQuery}
          onChangeText={setSearchQuery}
        />
      ) : null}

      {/* "You" Personal Profile Card */}
      <Pressable
        style={[
          styles.personCard,
          styles.youCard,
          (selfProfile.family ?? []).length > 0 && { borderColor: "#E4CFC4" },
        ]}
        onPress={() => setViewingSelf(true)}
      >
        <View
          style={[
            styles.avatarFallback,
            styles.youAvatar,
            (selfProfile.family ?? []).length > 0 && { borderColor: "#E4CFC4" },
          ]}
        >
          <Text style={[styles.avatarInitial, { color: "#FFFFFF" }]}>
            {(userName || "Y").slice(0, 1).toUpperCase()}
          </Text>
        </View>
        <View style={styles.personInfo}>
          <Text style={[styles.personName, { color: "#FFFFFF" }]}>
            {userName ? `${userName} (You)` : "You"}
          </Text>
          {(selfProfile.portrait ?? [])[0] ? (
            <Text style={styles.youMeta} numberOfLines={1}>
              {(selfProfile.portrait ?? [])[0].value}
            </Text>
          ) : null}
        </View>
      </Pressable>

      {visiblePeople.length === 0 ? (
        <View style={styles.emptyBox}>
          <Text style={styles.emptyTitle}>Quiet circle</Text>
        </View>
      ) : (
        visiblePeople.map((p, idx) => (
          <AnimatedPersonCard
            key={p.id}
            person={p}
            detail={detailsMap[p.id]}
            index={idx}
            onPress={() => openPerson(p)}
          />
        ))
      )}
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: theme.colors.background },
  content: { flexGrow: 1, paddingHorizontal: 24, paddingTop: 18, paddingBottom: 24, gap: 14 },
  headlineMuted: {
    ...theme.type.h1,
    fontFamily: theme.fonts.sans,
    fontWeight: "400",
    color: theme.colors.textMuted,
  },
  headlineBold: { fontWeight: "700", color: theme.colors.textPrimary },
  searchInput: {
    ...theme.glassPill,
    borderRadius: theme.radius.pill,
    paddingHorizontal: 16,
    paddingVertical: 10,
    fontSize: 14,
    color: theme.colors.textPrimary,
    ...theme.webNoOutline,
  },
  personCard: {
    flexDirection: "row",
    alignItems: "center",
    gap: 14,
    ...theme.glassCard,
    borderRadius: theme.radius.lg,
    padding: 14,
  },
  appleCardSurface: {
    overflow: "hidden",
    backgroundColor: "#FAF9F6",
  },
  youCard: {
    backgroundColor: "rgba(17, 46, 36, 0.92)",
    borderColor: "rgba(182, 224, 204, 0.28)",
    shadowColor: "#0B2019",
    shadowOpacity: 0.22,
    shadowRadius: 18,
    shadowOffset: { width: 0, height: 8 },
  },
  youAvatar: {
    backgroundColor: "rgba(182, 224, 204, 0.14)",
    borderWidth: 1,
    borderColor: "rgba(182, 224, 204, 0.34)",
  },
  youMeta: { fontSize: 13, color: "rgba(255,255,255,0.72)" },
  avatarImg: { width: 52, height: 52, borderRadius: 26 },
  avatarFallback: {
    width: 52,
    height: 52,
    borderRadius: 26,
    backgroundColor: "#DCE5E0",
    alignItems: "center",
    justifyContent: "center",
  },
  avatarInitial: { fontSize: 22, fontWeight: "700", fontFamily: theme.fonts.serif, color: theme.colors.accentSage },
  personInfo: { flex: 1, gap: 5 },
  cardTopLine: { flexDirection: "row", justifyContent: "space-between", alignItems: "center" },
  personName: { fontSize: 17, fontWeight: "600", letterSpacing: -0.2, color: theme.colors.textPrimary },
  fillBadge: { fontSize: 11, fontWeight: "700" },
  personMeta: { ...theme.type.caption, color: theme.colors.textSecondary },
  colorTrack: {
    width: "100%",
    backgroundColor: "rgba(0,0,0,0.06)",
    overflow: "hidden",
    marginTop: 2,
  },
  colorFillWrap: { flexDirection: "row", height: "100%" },
  colorChunk: { height: "100%" },
  emptyBox: { flex: 1, alignItems: "center", justifyContent: "center", paddingBottom: 40 },
  emptyTitle: { fontSize: 16, fontWeight: "500", color: theme.colors.textMuted },
  backText: { fontSize: 16, fontWeight: "600", color: theme.colors.accent },
  detailTopRow: { flexDirection: "row", justifyContent: "space-between", alignItems: "center" },
  mergeToggleText: { fontSize: 13, color: theme.colors.textSecondary, fontWeight: "600" },
  profileHeader: { alignItems: "center", gap: 10, paddingVertical: 6 },
  profileAvatar: { width: 96, height: 96, borderRadius: 48 },
  profileAvatarFallback: {
    width: 96,
    height: 96,
    borderRadius: 48,
    backgroundColor: "#DCE5E0",
    alignItems: "center",
    justifyContent: "center",
  },
  profileInitial: { fontSize: 38, fontWeight: "700", fontFamily: theme.fonts.serif, color: theme.colors.accentSage },
  profileName: { ...theme.type.h1, fontFamily: theme.fonts.serif, color: theme.colors.textPrimary },
  identityLine: {
    fontSize: 15,
    lineHeight: 22,
    textAlign: "center",
    fontFamily: theme.fonts.serif,
    color: theme.colors.textSecondary,
  },
  noteText: {
    fontSize: 17,
    lineHeight: 24,
    fontFamily: theme.fonts.serif,
    color: theme.colors.textPrimary,
  },
  dossierRow: {
    flexDirection: "row",
    alignItems: "baseline",
    gap: 12,
    paddingVertical: 9,
    borderBottomWidth: StyleSheet.hairlineWidth,
    borderBottomColor: "rgba(22, 23, 21, 0.08)",
  },
  dossierLabel: {
    width: 108,
    flexShrink: 0,
    fontSize: 11,
    fontWeight: "700",
    letterSpacing: 0.6,
    textTransform: "uppercase",
    color: theme.colors.textMuted,
  },
  dossierValue: {
    flex: 1,
    fontSize: 16,
    lineHeight: 22,
    fontFamily: theme.fonts.serif,
    color: theme.colors.textPrimary,
  },
  photoBtn: {
    backgroundColor: theme.colors.surfaceMuted,
    paddingHorizontal: 14,
    paddingVertical: 7,
    borderRadius: theme.radius.pill,
  },
  photoBtnText: { fontSize: 13, fontWeight: "600", color: theme.colors.textPrimary },
  card: {
    ...theme.glassCard,
    borderRadius: theme.radius.lg,
    padding: theme.spacing.md,
    gap: 10,
  },
  sectionLabel: {
    fontSize: 11,
    fontWeight: "700",
    letterSpacing: 1.1,
    color: theme.colors.textSecondary,
    textTransform: "uppercase",
  },
  legendText: { fontSize: 12, color: theme.colors.textSecondary },
  vibeRow: { flexDirection: "row", gap: 8, paddingTop: 2 },
  vibeChip: {
    flexDirection: "row",
    alignItems: "center",
    gap: 6,
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: theme.radius.pill,
    backgroundColor: "#FFFFFF",
    borderWidth: 1,
    borderColor: theme.colors.border,
  },
  vibeDot: { width: 7, height: 7, borderRadius: 3.5 },
  vibeText: { fontSize: 12, fontWeight: "600", color: theme.colors.textPrimary },
  pillWrap: { flexDirection: "row", flexWrap: "wrap", gap: 8 },
  factGrid: {
    flexDirection: "row",
    flexWrap: "wrap",
    justifyContent: "space-between",
    rowGap: 10,
  },
  factChip: {
    borderWidth: 1,
    borderRadius: 16,
    paddingHorizontal: 13,
    paddingVertical: 10,
    gap: 3,
  },
  factChipHalf: { width: "48.4%" },
  factChipWide: { width: "100%" },
  traitPill: {
    borderWidth: 1,
    borderRadius: theme.radius.pill,
    paddingHorizontal: 13,
    paddingVertical: 7,
    maxWidth: "100%",
  },
  traitPillText: {
    fontSize: 14,
    fontWeight: "600",
    color: theme.colors.textPrimary,
    flexShrink: 1,
  },
  connectionPill: {
    flexDirection: "row",
    alignItems: "center",
    gap: 8,
    borderWidth: 1,
    borderRadius: theme.radius.pill,
    paddingLeft: 5,
    paddingRight: 12,
    paddingVertical: 5,
  },
  connectionBadge: {
    borderRadius: theme.radius.pill,
    paddingHorizontal: 9,
    paddingVertical: 4,
  },
  connectionBadgeText: {
    fontSize: 10,
    fontWeight: "700",
    color: "#FFFFFF",
    textTransform: "uppercase",
    letterSpacing: 0.6,
  },
  connectionPeer: {
    fontSize: 14,
    fontWeight: "600",
    color: theme.colors.textPrimary,
  },
  factChipLabel: { fontSize: 10, fontWeight: "700", color: theme.colors.textMuted, textTransform: "uppercase" },
  factChipValue: { fontSize: 14, fontWeight: "600", color: theme.colors.textPrimary },
  possessionGrid: {
    flexDirection: "row",
    flexWrap: "wrap",
    justifyContent: "space-between",
    rowGap: 10,
  },
  possessionChip: {
    width: "48.4%",
    minHeight: 62,
    flexDirection: "row",
    alignItems: "center",
    gap: 9,
    borderWidth: 1,
    borderRadius: 16,
    paddingHorizontal: 11,
    paddingVertical: 10,
  },
  possessionTitle: {
    fontSize: 13,
    lineHeight: 17,
    fontWeight: "600",
    color: theme.colors.textPrimary,
  },
  possessionIcon: { fontSize: 19 },
  bodyText: { fontSize: 15, lineHeight: 21, color: theme.colors.textPrimary },
  snippetDate: { fontSize: 12, color: theme.colors.textMuted },
  saveEditBtn: {
    backgroundColor: theme.colors.textPrimary,
    paddingHorizontal: 14,
    paddingVertical: 10,
    borderRadius: theme.radius.pill,
    alignItems: "center",
  },
  saveEditText: { color: "#FFFFFF", fontSize: 13, fontWeight: "700" },
});
