"use client";

import { useCallback, useSyncExternalStore } from "react";
import type { ThemeMode } from "@/types";

const STORAGE_KEY = "neyora-theme";
const listeners = new Set<() => void>();

function readTheme(): ThemeMode {
  if (typeof document === "undefined") return "light";
  return document.documentElement.classList.contains("dark") ? "dark" : "light";
}

function getServerSnapshot(): ThemeMode {
  return "light";
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

function applyTheme(next: ThemeMode): void {
  document.documentElement.classList.toggle("dark", next === "dark");
  try {
    localStorage.setItem(STORAGE_KEY, next);
  } catch {
    // Ignore storage access errors in restricted environments.
  }
  listeners.forEach((listener) => listener());
}

export function useTheme() {
  const theme = useSyncExternalStore(subscribe, readTheme, getServerSnapshot);

  const toggleTheme = useCallback(() => {
    const next: ThemeMode = readTheme() === "dark" ? "light" : "dark";
    applyTheme(next);
  }, []);

  return { theme, toggleTheme };
}
