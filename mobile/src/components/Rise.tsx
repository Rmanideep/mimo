import React, { useEffect, useRef } from "react";
import { Animated, Easing, StyleProp, ViewStyle } from "react-native";

/** A short rise used when a line first appears. Already-visible lines stay still. */
export function Rise({
  children,
  delay = 0,
  play = true,
  style,
}: {
  children: React.ReactNode;
  delay?: number;
  play?: boolean;
  style?: StyleProp<ViewStyle>;
}) {
  const opacity = useRef(new Animated.Value(play ? 0 : 1)).current;
  const shift = useRef(new Animated.Value(play ? 12 : 0)).current;

  useEffect(() => {
    if (!play) return;
    Animated.parallel([
      Animated.timing(opacity, {
        toValue: 1,
        duration: 340,
        delay,
        easing: Easing.out(Easing.cubic),
        useNativeDriver: true,
      }),
      Animated.timing(shift, {
        toValue: 0,
        duration: 340,
        delay,
        easing: Easing.out(Easing.cubic),
        useNativeDriver: true,
      }),
    ]).start();
  }, [delay, opacity, play, shift]);

  return (
    <Animated.View style={[style, { opacity, transform: [{ translateY: shift }] }]}>
      {children}
    </Animated.View>
  );
}
