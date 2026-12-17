import React, { useEffect, useRef, useState } from "react";
import {
  AccessibilityInfo,
  ActivityIndicator,
  Animated,
  Easing,
  Image,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Switch,
  Text,
  TextInput,
  View,
} from "react-native";
import * as FileSystem from "expo-file-system";
import Svg, { Circle, Defs, Path, RadialGradient, Rect, Stop } from "react-native-svg";

import { AuthSession, getServerUrl, saveAuthSession } from "../db/localQueue";
import { requestOtp, updateUserBasics, verifyOtp } from "../services/api";
import { theme } from "../theme";
import { feel } from "../utils/feel";

const GENDERS = ["Male", "Female", "Non-binary", "Prefer not to say"] as const;

function computeAgeFromDob(dobStr: string): number | null {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(dobStr.trim())) return null;
  const dob = new Date(dobStr.trim());
  if (Number.isNaN(dob.getTime())) return null;
  const now = new Date();
  let age = now.getFullYear() - dob.getFullYear();
  const m = now.getMonth() - dob.getMonth();
  if (m < 0 || (m === 0 && now.getDate() < dob.getDate())) age -= 1;
  return age >= 0 && age < 130 ? age : null;
}

// eslint-disable-next-line @typescript-eslint/no-require-imports
const mimoPenguin = require("../../assets/mimo-penguin.png");

interface Props {
  onAuthenticated: (session: AuthSession) => void;
}

const AnimatedPath = Animated.createAnimatedComponent(Path);
const AnimatedCircle = Animated.createAnimatedComponent(Circle);

export function LoginScreen({ onAuthenticated }: Props) {
  const [introDone, setIntroDone] = useState(false);
  const [sheetOpen, setSheetOpen] = useState(false);
  const [authStep, setAuthStep] = useState<"choose" | "form" | "basics" | "storage">("choose");
  const [channel, setChannel] = useState<"phone" | "gmail" | "apple">("apple");
  const [pendingSession, setPendingSession] = useState<AuthSession | null>(null);
  const [displayName, setDisplayName] = useState("");
  const [gender, setGender] = useState("");
  const [dob, setDob] = useState("");
  const [storageLocation, setStorageLocation] = useState(
    Platform.OS === "web" ? "Local Browser Vault" : FileSystem.documentDirectory || "App Sandbox Vault"
  );
  const [googleDriveEnabled, setGoogleDriveEnabled] = useState(false);
  const [googleDriveFolder, setGoogleDriveFolder] = useState("Mimo Memory Palace");

  const [identifier, setIdentifier] = useState("");
  const [otp, setOtp] = useState("");
  const [otpSent, setOtpSent] = useState(false);
  const [devOtpHint, setDevOtpHint] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Opening choreography. One arrival, then a slow breath. No rocking loop.
  const penguinScale = useRef(new Animated.Value(0.86)).current;
  const penguinOpacity = useRef(new Animated.Value(0)).current;
  const penguinRise = useRef(new Animated.Value(18)).current;
  const haloBreath = useRef(new Animated.Value(1)).current;
  const cursiveStroke = useRef(new Animated.Value(760)).current;
  const iDotScale = useRef(new Animated.Value(0)).current;
  const fullStopScale = useRef(new Animated.Value(0)).current;
  const taglineFade = useRef(new Animated.Value(0)).current;
  const taglineRise = useRef(new Animated.Value(10)).current;
  const ctaFade = useRef(new Animated.Value(0)).current;
  const ctaSlide = useRef(new Animated.Value(16)).current;
  const buttonScale = useRef(new Animated.Value(1)).current;

  // Bottom sheet pop-up animation
  const sheetAnim = useRef(new Animated.Value(340)).current;
  const backdropFade = useRef(new Animated.Value(0)).current;

  useEffect(() => {
    let breath: Animated.CompositeAnimation | null = null;
    let cancelled = false;

    const rest = () => {
      penguinScale.setValue(1);
      penguinOpacity.setValue(1);
      penguinRise.setValue(0);
      cursiveStroke.setValue(0);
      iDotScale.setValue(1);
      fullStopScale.setValue(1);
      taglineFade.setValue(1);
      taglineRise.setValue(0);
      ctaFade.setValue(1);
      ctaSlide.setValue(0);
      if (!cancelled) setIntroDone(true);
    };

    const arrive = () => {
      Animated.sequence([
        Animated.parallel([
          Animated.spring(penguinScale, { toValue: 1, friction: 8, tension: 70, useNativeDriver: true }),
          Animated.timing(penguinOpacity, { toValue: 1, duration: 420, easing: Easing.out(Easing.cubic), useNativeDriver: true }),
          Animated.timing(penguinRise, { toValue: 0, duration: 520, easing: Easing.out(Easing.cubic), useNativeDriver: true }),
        ]),
        Animated.parallel([
          Animated.timing(cursiveStroke, { toValue: 0, duration: 1400, easing: Easing.inOut(Easing.cubic), useNativeDriver: false }),
          Animated.sequence([
            Animated.delay(620),
            Animated.parallel([
              Animated.timing(taglineFade, { toValue: 1, duration: 480, easing: Easing.out(Easing.cubic), useNativeDriver: true }),
              Animated.timing(taglineRise, { toValue: 0, duration: 480, easing: Easing.out(Easing.cubic), useNativeDriver: true }),
              Animated.timing(ctaFade, { toValue: 1, duration: 480, easing: Easing.out(Easing.cubic), useNativeDriver: true }),
              Animated.spring(ctaSlide, { toValue: 0, friction: 8, tension: 60, useNativeDriver: true }),
            ]),
          ]),
        ]),
        Animated.parallel([
          Animated.spring(iDotScale, { toValue: 1, friction: 6, tension: 120, useNativeDriver: false }),
          Animated.spring(fullStopScale, { toValue: 1, friction: 6, tension: 120, useNativeDriver: false }),
        ]),
      ]).start(() => {
        if (cancelled) return;
        setIntroDone(true);
        breath = Animated.loop(
          Animated.sequence([
            Animated.timing(haloBreath, { toValue: 1.045, duration: 2800, easing: Easing.inOut(Easing.sin), useNativeDriver: true }),
            Animated.timing(haloBreath, { toValue: 1, duration: 2800, easing: Easing.inOut(Easing.sin), useNativeDriver: true }),
          ])
        );
        breath.start();
      });
    };

    AccessibilityInfo.isReduceMotionEnabled()
      .then((reduce) => {
        if (cancelled) return;
        if (reduce) rest();
        else arrive();
      })
      .catch(() => {
        if (!cancelled) arrive();
      });

    const ready = setTimeout(() => {
      if (!cancelled) setIntroDone(true);
    }, 1200);

    return () => {
      cancelled = true;
      clearTimeout(ready);
      breath?.stop();
    };
  }, [
    penguinScale,
    penguinOpacity,
    penguinRise,
    haloBreath,
    cursiveStroke,
    iDotScale,
    fullStopScale,
    taglineFade,
    taglineRise,
    ctaFade,
    ctaSlide,
  ]);

  const openLoginSheet = () => {
    setSheetOpen(true);
    setAuthStep("choose");
    sheetAnim.setValue(340);
    backdropFade.setValue(0);
    Animated.parallel([
      Animated.timing(backdropFade, {
        toValue: 1,
        duration: 240,
        useNativeDriver: true,
      }),
      Animated.spring(sheetAnim, {
        toValue: 0,
        friction: 8,
        tension: 90,
        useNativeDriver: true,
      }),
    ]).start();
  };

  const closeLoginSheet = () => {
    Animated.parallel([
      Animated.timing(backdropFade, {
        toValue: 0,
        duration: 180,
        useNativeDriver: true,
      }),
      Animated.timing(sheetAnim, {
        toValue: 340,
        duration: 200,
        useNativeDriver: true,
      }),
    ]).start(() => setSheetOpen(false));
  };

  const handleRequestOtp = async () => {
    const trimmed = identifier.trim();
    if (!trimmed) return;
    setLoading(true);
    setError(null);
    try {
      const serverUrl = await getServerUrl();
      const res = await requestOtp(serverUrl, trimmed, channel);
      setOtpSent(true);
      setDevOtpHint(res.dev_otp_code);
    } catch (err) {
      setError(
        err instanceof Error
          ? `${err.message}. (Make sure Mimo backend is running)`
          : "Could not reach backend."
      );
    } finally {
      setLoading(false);
    }
  };

  const handleVerify = async () => {
    const trimmed = identifier.trim();
    if (!trimmed || !otp.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const serverUrl = await getServerUrl();
      const res = await verifyOtp(serverUrl, trimmed, channel, otp.trim());
      const session: AuthSession = {
        accessToken: res.access_token,
        identifier: res.user.email || res.user.phone_number || trimmed,
        channel,
        userId: res.user.id,
        isOffline: false,
        displayName: res.user.display_name ?? null,
        gender: res.user.gender ?? null,
        dateOfBirth: res.user.date_of_birth ?? null,
        age: res.user.age ?? null,
        storageLocation: res.user.storage_location ?? null,
        googleDriveEnabled: res.user.google_drive_enabled ?? false,
        googleDriveFolder: res.user.google_drive_folder ?? "Mimo Memory Palace",
      };
      setStorageLocation(
        session.storageLocation ||
          (Platform.OS === "web" ? "Local Browser Vault" : FileSystem.documentDirectory || "App Sandbox Vault")
      );
      setGoogleDriveEnabled(Boolean(session.googleDriveEnabled));
      setGoogleDriveFolder(session.googleDriveFolder || "Mimo Memory Palace");

      if (!session.displayName || !session.dateOfBirth) {
        setPendingSession(session);
        setDisplayName(session.displayName ?? "");
        setGender(session.gender ?? "");
        setDob(session.dateOfBirth ?? "");
        setAuthStep("basics");
      } else if (!session.storageLocation) {
        setPendingSession(session);
        setAuthStep("storage");
      } else {
        await saveAuthSession(session);
        onAuthenticated(session);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Invalid code.");
    } finally {
      setLoading(false);
    }
  };

  const handleSaveBasics = async (skip = false) => {
    if (!pendingSession) return;
    setLoading(true);
    setError(null);
    try {
      let updatedSession = pendingSession;
      if (!skip && (displayName.trim() || gender || dob.trim())) {
        const serverUrl = await getServerUrl();
        const res = await updateUserBasics(serverUrl, pendingSession.userId, {
          display_name: displayName.trim() || undefined,
          gender: gender || undefined,
          date_of_birth: dob.trim() || undefined,
        });
        updatedSession = {
          ...pendingSession,
          displayName: res.display_name ?? null,
          gender: res.gender ?? null,
          dateOfBirth: res.date_of_birth ?? null,
          age: res.age ?? null,
        };
      }
      setPendingSession(updatedSession);
      setAuthStep("storage");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not save profile.");
    } finally {
      setLoading(false);
    }
  };

  const pickDeviceFolder = async () => {
    if (Platform.OS === "android" && FileSystem.StorageAccessFramework) {
      try {
        const perm = await FileSystem.StorageAccessFramework.requestDirectoryPermissionsAsync();
        if (perm.granted && perm.directoryUri) {
          setStorageLocation(perm.directoryUri);
        }
      } catch {
        // Fallback to manual path
      }
    }
  };

  const handleSaveStorage = async (useDefaults = false) => {
    if (!pendingSession) return;
    setLoading(true);
    setError(null);
    const chosenLoc = useDefaults
      ? Platform.OS === "web"
        ? "Local Browser Vault"
        : FileSystem.documentDirectory || "App Sandbox Vault"
      : storageLocation.trim() || "App Sandbox Vault";
    const chosenDrive = useDefaults ? false : googleDriveEnabled;
    const chosenFolder = googleDriveFolder.trim() || "Mimo Memory Palace";

    try {
      const serverUrl = await getServerUrl();
      const res = await updateUserBasics(serverUrl, pendingSession.userId, {
        storage_location: chosenLoc,
        google_drive_enabled: chosenDrive,
        google_drive_folder: chosenFolder,
      });
      const finalSession: AuthSession = {
        ...pendingSession,
        storageLocation: res.storage_location ?? chosenLoc,
        googleDriveEnabled: res.google_drive_enabled ?? chosenDrive,
        googleDriveFolder: res.google_drive_folder ?? chosenFolder,
      };
      await saveAuthSession(finalSession);
      onAuthenticated(finalSession);
    } catch {
      const finalSession: AuthSession = {
        ...pendingSession,
        storageLocation: chosenLoc,
        googleDriveEnabled: chosenDrive,
        googleDriveFolder: chosenFolder,
      };
      await saveAuthSession(finalSession);
      onAuthenticated(finalSession);
    } finally {
      setLoading(false);
    }
  };

  const handleOfflineContinue = async () => {
    const trimmed = identifier.trim() || "founder@gmail.com";
    const session: AuthSession = {
      accessToken: "offline-local-session",
      identifier: trimmed,
      channel,
      userId: "00000000-0000-0000-0000-000000000001",
      isOffline: true,
    };
    await saveAuthSession(session);
    onAuthenticated(session);
  };

  const selectAuthProvider = (chosen: "phone" | "gmail" | "apple") => {
    setChannel(chosen);
    setAuthStep("form");
    setOtpSent(false);
    setOtp("");
    setError(null);
  };

  return (
    <View style={styles.root}>
      {/* Seamless Warm-Linen Paper Vignette */}
      <View style={styles.bgVignette} pointerEvents="none">
        <Svg width="100%" height="100%" preserveAspectRatio="none" viewBox="0 0 100 100">
          <Defs>
            <RadialGradient id="paperGlow" cx="50%" cy="38%" r="65%">
              <Stop offset="0%" stopColor="#FAF8F3" />
              <Stop offset="60%" stopColor="#F4F2EC" />
              <Stop offset="100%" stopColor="#EAE6DC" />
            </RadialGradient>
          </Defs>
          <Rect x="0" y="0" width="100" height="100" fill="url(#paperGlow)" />
        </Svg>
      </View>

      {/* Main Opening Stage: Penguin + Cursive "mimo." + Tagline + "Get Started" */}
      <View style={styles.openingContent}>
        <View style={styles.logoStage}>
          <View style={styles.mascotBox}>
            <Animated.View
              style={[
                styles.mascotHalo,
                {
                  opacity: penguinOpacity,
                  transform: [{ scale: haloBreath }],
                },
              ]}
            />
            <Animated.View
              style={[
                styles.penguinWrap,
                {
                  opacity: penguinOpacity,
                  transform: [{ translateY: penguinRise }, { scale: penguinScale }],
                },
              ]}
            >
              <Image source={mimoPenguin} style={styles.penguinImg} resizeMode="contain" />
            </Animated.View>
            <Animated.View style={[styles.ground, { opacity: penguinOpacity }]} />
          </View>

          <Svg width={236} height={78} viewBox="0 8 246 78">
            <AnimatedPath
              d="M 18 66 C 22 42, 30 30, 36 32 C 42 34, 42 54, 40 66 C 44 42, 52 30, 58 32 C 64 34, 62 56, 62 66 C 66 44, 72 32, 78 33 C 83 34, 80 62, 87 65 C 94 67, 100 50, 103 34 C 101 48, 100 62, 106 65 C 111 67, 117 50, 122 36 C 126 30, 132 32, 130 65 C 134 42, 142 30, 148 32 C 154 34, 152 54, 150 65 C 155 42, 163 30, 169 32 C 175 34, 171 59, 179 65 C 185 68, 193 52, 198 40 C 192 52, 194 66, 206 66 C 217 66, 223 53, 220 42 C 217 32, 205 31, 198 40 C 204 48, 217 47, 224 41"
              stroke={theme.colors.textPrimary}
              strokeWidth={3.4}
              strokeLinecap="round"
              strokeLinejoin="round"
              fill="none"
              strokeDasharray="760"
              strokeDashoffset={cursiveStroke}
            />
            <AnimatedCircle
              cx={104}
              cy={20}
              r={3.2}
              fill={theme.colors.accentSage}
              opacity={iDotScale}
            />
            <AnimatedCircle
              cx={232}
              cy={64}
              r={3.8}
              fill={theme.colors.accentSage}
              opacity={fullStopScale}
            />
          </Svg>

          <Animated.View
            style={[
              styles.copyLockup,
              { opacity: taglineFade, transform: [{ translateY: taglineRise }] },
            ]}
          >
            <Text style={styles.tagline}>Your life, quietly remembered.</Text>
            <Text style={styles.promise}>Only what you kept.</Text>
          </Animated.View>
        </View>

        <Animated.View
          style={[
            styles.ctaWrap,
            { opacity: ctaFade, transform: [{ translateY: ctaSlide }, { scale: buttonScale }] },
          ]}
          pointerEvents={introDone ? "auto" : "none"}
        >
          <Pressable
            style={styles.getStartedBtn}
            onPressIn={() => {
              Animated.spring(buttonScale, { toValue: 0.975, friction: 7, tension: 180, useNativeDriver: true }).start();
            }}
            onPressOut={() => {
              Animated.spring(buttonScale, { toValue: 1, friction: 6, tension: 140, useNativeDriver: true }).start();
            }}
            onPress={() => {
              feel("open");
              openLoginSheet();
            }}
          >
            <Text style={styles.getStartedText}>Get Started</Text>
          </Pressable>
        </Animated.View>
      </View>

      {/* Bottom Pop-Up Login Sheet */}
      {sheetOpen ? (
        <View style={styles.sheetOverlay}>
          <Animated.View style={[styles.backdrop, { opacity: backdropFade }]}>
            <Pressable style={StyleSheet.absoluteFill} onPress={closeLoginSheet} />
          </Animated.View>

          <Animated.View
            style={[styles.bottomSheet, { transform: [{ translateY: sheetAnim }] }]}
          >
            <View style={styles.sheetHandle} />

            <View style={styles.sheetHeader}>
              <Text style={styles.sheetTitle}>
                {authStep === "choose"
                  ? "Sign in to mimo."
                  : authStep === "basics"
                    ? "A little about you."
                    : authStep === "storage"
                      ? "Your storage & Drive."
                      : "Connect with mimo."}
              </Text>
              {authStep !== "basics" && authStep !== "storage" ? (
                <Pressable
                  style={styles.closeBtn}
                  onPress={authStep === "form" ? () => setAuthStep("choose") : closeLoginSheet}
                >
                  <Text style={styles.closeGlyph}>{authStep === "form" ? "←" : "✕"}</Text>
                </Pressable>
              ) : null}
            </View>

            {authStep === "choose" ? (
              <View style={styles.choiceStack}>
                <Pressable style={styles.applePill} onPress={() => selectAuthProvider("apple")}>
                  <Text style={styles.appleGlyph}></Text>
                  <Text style={styles.applePillText}>Continue with Apple</Text>
                </Pressable>

                <Pressable style={styles.googlePill} onPress={() => selectAuthProvider("gmail")}>
                  <View style={styles.gBadge}>
                    <Text style={styles.gBadgeText}>G</Text>
                  </View>
                  <Text style={styles.googlePillText}>Continue with Google</Text>
                </Pressable>

                <Pressable style={styles.phonePill} onPress={() => selectAuthProvider("phone")}>
                  <Text style={styles.phonePillText}>Continue with Mobile Number</Text>
                </Pressable>

                <Pressable style={styles.offlineLink} onPress={handleOfflineContinue}>
                  <Text style={styles.offlineLinkText}>Continue Offline</Text>
                </Pressable>
              </View>
            ) : (
              <ScrollView keyboardShouldPersistTaps="handled" contentContainerStyle={styles.formBox}>
                <Text style={styles.fieldLabel}>
                  {channel === "phone"
                    ? "Mobile Number"
                    : channel === "apple"
                      ? "Apple ID Email"
                      : "Google Email"}
                </Text>
                <TextInput
                  style={styles.input}
                  placeholder={channel === "phone" ? "+91 98765 43210" : "you@example.com"}
                  placeholderTextColor={theme.colors.textMuted}
                  keyboardType={channel === "phone" ? "phone-pad" : "email-address"}
                  autoCapitalize="none"
                  autoFocus
                  value={identifier}
                  onChangeText={setIdentifier}
                />

                {otpSent ? (
                  <>
                    {devOtpHint ? (
                      <Pressable style={styles.devOtpBanner} onPress={() => setOtp(devOtpHint)}>
                        <Text style={styles.devOtpText}>Code: {devOtpHint} (Tap to fill)</Text>
                      </Pressable>
                    ) : null}
                    <Text style={styles.fieldLabel}>Verification Code</Text>
                    <TextInput
                      style={styles.input}
                      placeholder="Enter 6-digit code"
                      placeholderTextColor={theme.colors.textMuted}
                      keyboardType="number-pad"
                      value={otp}
                      onChangeText={setOtp}
                    />
                    <Pressable
                      style={[styles.applePill, (!otp.trim() || loading) && styles.disabled]}
                      disabled={!otp.trim() || loading}
                      onPress={handleVerify}
                    >
                      {loading ? (
                        <ActivityIndicator color="#FFFFFF" />
                      ) : (
                        <Text style={styles.applePillText}>Sign In</Text>
                      )}
                    </Pressable>
                  </>
                ) : (
                  <Pressable
                    style={[styles.applePill, (!identifier.trim() || loading) && styles.disabled]}
                    disabled={!identifier.trim() || loading}
                    onPress={handleRequestOtp}
                  >
                    {loading ? (
                      <ActivityIndicator color="#FFFFFF" />
                    ) : (
                      <Text style={styles.applePillText}>Send Code</Text>
                    )}
                  </Pressable>
                )}

                {error ? <Text style={styles.errorText}>{error}</Text> : null}
              </ScrollView>
            )}

            {authStep === "basics" ? (
              <ScrollView keyboardShouldPersistTaps="handled" contentContainerStyle={styles.formBox}>
                <Text style={styles.fieldLabel}>Your Name</Text>
                <TextInput
                  style={styles.input}
                  placeholder="How should mimo know you?"
                  placeholderTextColor={theme.colors.textMuted}
                  value={displayName}
                  onChangeText={setDisplayName}
                />

                <Text style={styles.fieldLabel}>Gender</Text>
                <View style={styles.genderRow}>
                  {GENDERS.map((g) => (
                    <Pressable
                      key={g}
                      style={[styles.genderChip, gender === g && styles.genderChipActive]}
                      onPress={() => setGender(g)}
                    >
                      <Text style={[styles.genderText, gender === g && styles.genderTextActive]}>
                        {g}
                      </Text>
                    </Pressable>
                  ))}
                </View>

                <View style={styles.dobRow}>
                  <Text style={styles.fieldLabel}>Date of Birth (YYYY-MM-DD)</Text>
                  {computeAgeFromDob(dob) !== null ? (
                    <Text style={styles.agePill}>Age {computeAgeFromDob(dob)}</Text>
                  ) : null}
                </View>
                <TextInput
                  style={styles.input}
                  placeholder="2001-05-14"
                  placeholderTextColor={theme.colors.textMuted}
                  value={dob}
                  onChangeText={setDob}
                />

                <Pressable
                  style={[styles.applePill, loading && styles.disabled]}
                  disabled={loading}
                  onPress={() => handleSaveBasics(false)}
                >
                  {loading ? (
                    <ActivityIndicator color="#FFFFFF" />
                  ) : (
                    <Text style={styles.applePillText}>Save & Enter</Text>
                  )}
                </Pressable>

                <Pressable style={styles.offlineLink} onPress={() => handleSaveBasics(true)}>
                  <Text style={styles.offlineLinkText}>Skip for now</Text>
                </Pressable>
                {error ? <Text style={styles.errorText}>{error}</Text> : null}
              </ScrollView>
            ) : null}

            {authStep === "storage" ? (
              <ScrollView keyboardShouldPersistTaps="handled" contentContainerStyle={styles.formBox}>
                <Text style={styles.fieldLabel}>Device Storage Location</Text>
                <TextInput
                  style={styles.input}
                  value={storageLocation}
                  onChangeText={setStorageLocation}
                  placeholder="Folder path on your device"
                  placeholderTextColor={theme.colors.textMuted}
                />
                {Platform.OS === "android" ? (
                  <Pressable style={styles.googlePill} onPress={pickDeviceFolder}>
                    <Text style={styles.googlePillText}>Choose Device Folder</Text>
                  </Pressable>
                ) : null}

                <View style={styles.dobRow}>
                  <Text style={styles.fieldLabel}>Save Backups to Google Drive</Text>
                  <Switch value={googleDriveEnabled} onValueChange={setGoogleDriveEnabled} />
                </View>
                {googleDriveEnabled ? (
                  <>
                    <TextInput
                      style={styles.input}
                      value={googleDriveFolder}
                      onChangeText={setGoogleDriveFolder}
                      placeholder="Mimo Memory Palace"
                      placeholderTextColor={theme.colors.textMuted}
                    />
                    <Text style={styles.driveHint}>
                      Your portable archive exports as JSON so you can save it straight into your Google Drive folder.
                    </Text>
                  </>
                ) : null}

                <Pressable
                  style={[styles.applePill, loading && styles.disabled]}
                  disabled={loading}
                  onPress={() => handleSaveStorage(false)}
                >
                  {loading ? (
                    <ActivityIndicator color="#FFFFFF" />
                  ) : (
                    <Text style={styles.applePillText}>Finish Setup</Text>
                  )}
                </Pressable>

                <Pressable style={styles.offlineLink} onPress={() => handleSaveStorage(true)}>
                  <Text style={styles.offlineLinkText}>Use defaults</Text>
                </Pressable>
              </ScrollView>
            ) : null}
          </Animated.View>
        </View>
      ) : null}
    </View>
  );
}

const styles = StyleSheet.create({
  root: {
    flex: 1,
    backgroundColor: theme.colors.canvas,
    position: "relative",
    marginTop: Platform.OS === "web" ? -46 : 0,
    paddingTop: Platform.OS === "web" ? 46 : 0,
  },
  bgVignette: {
    position: "absolute",
    top: Platform.OS === "web" ? -46 : 0,
    right: 0,
    bottom: 0,
    left: 0,
  },
  openingContent: {
    flex: 1,
    justifyContent: "space-between",
    paddingHorizontal: 28,
    paddingTop: 18,
    paddingBottom: 28,
  },
  logoStage: {
    flex: 1,
    alignItems: "center",
    justifyContent: "center",
    gap: 18,
    paddingBottom: 28,
  },
  mascotBox: {
    width: 148,
    height: 148,
    alignItems: "center",
    justifyContent: "center",
  },
  mascotHalo: {
    position: "absolute",
    width: 128,
    height: 128,
    borderRadius: 64,
    backgroundColor: "rgba(47, 94, 78, 0.10)",
  },
  penguinWrap: {
    width: 118,
    height: 118,
    alignItems: "center",
    justifyContent: "center",
  },
  penguinImg: { width: 112, height: 112 },
  ground: {
    position: "absolute",
    bottom: 10,
    width: 72,
    height: 10,
    borderRadius: 36,
    backgroundColor: "rgba(22, 23, 21, 0.08)",
  },
  copyLockup: {
    alignItems: "center",
    gap: 8,
  },
  tagline: {
    fontSize: 16,
    lineHeight: 22,
    fontStyle: "italic",
    fontFamily: theme.fonts.serif,
    color: theme.colors.textSecondary,
    letterSpacing: 0.2,
    textAlign: "center",
  },
  promise: {
    fontSize: 11,
    lineHeight: 14,
    fontWeight: "600",
    letterSpacing: 1.6,
    textTransform: "uppercase",
    color: theme.colors.accentSage,
    textAlign: "center",
  },
  ctaWrap: { width: "100%", paddingBottom: 6 },
  getStartedBtn: {
    backgroundColor: theme.colors.textPrimary,
    minHeight: 54,
    paddingVertical: 16,
    borderRadius: theme.radius.pill,
    alignItems: "center",
    justifyContent: "center",
  },
  getStartedText: { color: "#FFFFFF", fontSize: 16, fontWeight: "600", letterSpacing: 0.3 },
  // Bottom Sheet
  sheetOverlay: {
    position: "absolute",
    top: 0,
    right: 0,
    bottom: 0,
    left: 0,
    justifyContent: "flex-end",
    zIndex: 20,
  },
  backdrop: {
    position: "absolute",
    top: 0,
    right: 0,
    bottom: 0,
    left: 0,
    backgroundColor: "rgba(22, 23, 21, 0.46)",
  },
  bottomSheet: {
    backgroundColor: theme.colors.surfaceSolid,
    borderTopLeftRadius: 28,
    borderTopRightRadius: 28,
    paddingHorizontal: 22,
    paddingTop: 10,
    paddingBottom: 28,
    gap: 18,
    shadowColor: "#14120E",
    shadowOpacity: 0.2,
    shadowRadius: 24,
    shadowOffset: { width: 0, height: -8 },
  },
  sheetHandle: {
    alignSelf: "center",
    width: 36,
    height: 4,
    borderRadius: 2,
    backgroundColor: "rgba(22, 23, 21, 0.16)",
    marginBottom: 2,
  },
  sheetHeader: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    gap: 12,
    minHeight: 40,
  },
  sheetTitle: {
    flex: 1,
    fontSize: 22,
    lineHeight: 28,
    fontWeight: "600",
    fontFamily: theme.fonts.serif,
    color: theme.colors.textPrimary,
  },
  closeBtn: {
    width: 36,
    height: 36,
    borderRadius: 18,
    backgroundColor: "#F3F0E8",
    alignItems: "center",
    justifyContent: "center",
  },
  closeGlyph: { fontSize: 14, color: theme.colors.textSecondary, fontWeight: "600" },
  choiceStack: { gap: 11 },
  applePill: {
    flexDirection: "row",
    backgroundColor: theme.colors.textPrimary,
    paddingVertical: 15,
    borderRadius: theme.radius.pill,
    alignItems: "center",
    justifyContent: "center",
    gap: 8,
  },
  appleGlyph: { fontSize: 17, color: "#FFFFFF", marginTop: -2 },
  applePillText: { color: "#FFFFFF", fontSize: 15, fontWeight: "600" },
  googlePill: {
    flexDirection: "row",
    backgroundColor: theme.colors.surfaceSolid,
    borderWidth: 1,
    borderColor: "rgba(22, 23, 21, 0.14)",
    paddingVertical: 14,
    borderRadius: theme.radius.pill,
    alignItems: "center",
    justifyContent: "center",
    gap: 10,
  },
  gBadge: {
    width: 22,
    height: 22,
    borderRadius: 11,
    backgroundColor: theme.colors.accentSoft,
    alignItems: "center",
    justifyContent: "center",
  },
  gBadgeText: { fontSize: 13, fontWeight: "700", color: theme.colors.accentSage },
  googlePillText: { color: theme.colors.textPrimary, fontSize: 15, fontWeight: "600" },
  phonePill: {
    backgroundColor: theme.colors.surfaceSolid,
    borderWidth: 1,
    borderColor: "rgba(22, 23, 21, 0.14)",
    paddingVertical: 15,
    borderRadius: theme.radius.pill,
    alignItems: "center",
    justifyContent: "center",
  },
  phonePillText: { color: theme.colors.textPrimary, fontSize: 15, fontWeight: "600" },
  offlineLink: { alignItems: "center", paddingTop: 4, paddingBottom: 4 },
  offlineLinkText: { fontSize: 13, fontWeight: "600", color: theme.colors.textSecondary },
  formBox: { gap: 12 },
  fieldLabel: { fontSize: 12, fontWeight: "600", color: theme.colors.textSecondary },
  input: {
    backgroundColor: theme.colors.background,
    borderWidth: 1,
    borderColor: theme.colors.border,
    borderRadius: theme.radius.md,
    paddingHorizontal: 14,
    paddingVertical: 13,
    fontSize: 15,
    color: theme.colors.textPrimary,
    ...theme.webNoOutline,
  },
  devOtpBanner: {
    backgroundColor: theme.colors.accentSoft,
    padding: 10,
    borderRadius: theme.radius.sm,
  },
  devOtpText: { fontSize: 13, fontWeight: "600", color: theme.colors.accentSage, textAlign: "center" },
  disabled: { opacity: 0.4 },
  errorText: { fontSize: 13, color: theme.colors.danger, textAlign: "center" },
  genderRow: { flexDirection: "row", flexWrap: "wrap", gap: 8 },
  genderChip: {
    paddingHorizontal: 12,
    paddingVertical: 7,
    borderRadius: theme.radius.pill,
    backgroundColor: theme.colors.background,
    borderWidth: 1,
    borderColor: theme.colors.border,
  },
  genderChipActive: { backgroundColor: theme.colors.textPrimary, borderColor: theme.colors.textPrimary },
  genderText: { fontSize: 12, fontWeight: "600", color: theme.colors.textSecondary },
  genderTextActive: { color: "#FFFFFF" },
  dobRow: { flexDirection: "row", justifyContent: "space-between", alignItems: "center" },
  agePill: {
    fontSize: 12,
    fontWeight: "700",
    color: theme.colors.accentSage,
    backgroundColor: theme.colors.accentSoft,
    paddingHorizontal: 10,
    paddingVertical: 3,
    borderRadius: theme.radius.pill,
  },
  driveHint: {
    fontSize: 12,
    lineHeight: 17,
    color: theme.colors.textMuted,
  },
});
