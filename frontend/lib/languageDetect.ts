import type { LanguageCode } from "@/types";

export type DetectedLanguage = LanguageCode | "mixed" | "unknown";

export interface LanguageDetectionResult {
  detected: DetectedLanguage;
  devanagariCount: number;
  latinCount: number;
  devanagariRatio: number;
  latinRatio: number;
}

const DEVANAGARI_LETTER_RE = /[\u0904-\u0939\u0958-\u0961\u0972-\u097F]/g;
const LATIN_LETTER_RE = /[A-Za-z]/g;

/**
 * Deterministic Unicode-script language detector for English and Nepali.
 * Never guesses on short/numeric/ambiguous text and flags mixed-script input explicitly.
 */
export function detectLanguage(text: string): LanguageDetectionResult {
  const devanagariCount = (text.match(DEVANAGARI_LETTER_RE) ?? []).length;
  const latinCount = (text.match(LATIN_LETTER_RE) ?? []).length;
  const totalLetters = devanagariCount + latinCount;

  if (totalLetters < 2) {
    return {
      detected: "unknown",
      devanagariCount,
      latinCount,
      devanagariRatio: 0,
      latinRatio: 0,
    };
  }

  const devanagariRatio = devanagariCount / totalLetters;
  const latinRatio = latinCount / totalLetters;

  if (devanagariRatio >= 0.8) {
    return {
      detected: "ne",
      devanagariCount,
      latinCount,
      devanagariRatio,
      latinRatio,
    };
  }

  if (latinRatio >= 0.8) {
    return {
      detected: "en",
      devanagariCount,
      latinCount,
      devanagariRatio,
      latinRatio,
    };
  }

  return {
    detected: "mixed",
    devanagariCount,
    latinCount,
    devanagariRatio,
    latinRatio,
  };
}
