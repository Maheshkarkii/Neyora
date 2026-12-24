"use client";

import { ArrowLeftRight, ChevronDown } from "lucide-react";
import { LANGUAGE_LIST } from "@/lib/languages";
import type { LanguageCode } from "@/types";

interface LanguageSelectorProps {
  sourceLang: LanguageCode;
  targetLang: LanguageCode;
  onSourceChange: (lang: LanguageCode) => void;
  onTargetChange: (lang: LanguageCode) => void;
  onSwap: () => void;
  disabled?: boolean;
}

export function LanguageSelector({
  sourceLang,
  targetLang,
  onSourceChange,
  onTargetChange,
  onSwap,
  disabled = false,
}: LanguageSelectorProps) {
  return (
    <div
      role="group"
      aria-label="Language selection"
      className="grid grid-cols-[1fr_auto_1fr] items-center gap-2 rounded-xl border border-border-subtle bg-surface p-1.5 sm:gap-3"
    >
      {/* Source language */}
      <div className="relative flex min-w-0 items-center">
        <span
          aria-hidden="true"
          className="hidden pl-3 text-[11px] font-medium uppercase tracking-wider text-ink-tertiary sm:inline"
        >
          From
        </span>
        <label htmlFor="source-language" className="sr-only">
          Source language
        </label>
        <select
          id="source-language"
          value={sourceLang}
          disabled={disabled}
          onChange={(e) => onSourceChange(e.target.value as LanguageCode)}
          className="h-10 w-full min-w-0 cursor-pointer appearance-none rounded-lg bg-transparent pl-3 pr-8 text-sm font-medium text-ink transition-colors hover:bg-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent disabled:cursor-not-allowed disabled:opacity-60 sm:pl-2.5"
        >
          {LANGUAGE_LIST.map((lang) => (
            <option
              key={lang.code}
              value={lang.code}
              className="bg-surface text-ink"
            >
              {lang.name}
              {lang.nativeName !== lang.name ? ` (${lang.nativeName})` : ""}
            </option>
          ))}
        </select>
        <ChevronDown className="pointer-events-none absolute right-2.5 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-tertiary" />
      </div>

      {/* Swap button */}
      <button
        type="button"
        onClick={onSwap}
        disabled={disabled}
        aria-label="Swap source and target languages"
        title="Swap languages"
        className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-border-subtle bg-canvas text-ink-secondary transition-colors hover:border-accent/40 hover:bg-accent-soft hover:text-accent-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent disabled:cursor-not-allowed disabled:opacity-50"
      >
        <ArrowLeftRight className="h-4 w-4" />
      </button>

      {/* Target language */}
      <div className="relative flex min-w-0 items-center">
        <span
          aria-hidden="true"
          className="hidden pl-3 text-[11px] font-medium uppercase tracking-wider text-ink-tertiary sm:inline"
        >
          To
        </span>
        <label htmlFor="target-language" className="sr-only">
          Target language
        </label>
        <select
          id="target-language"
          value={targetLang}
          disabled={disabled}
          onChange={(e) => onTargetChange(e.target.value as LanguageCode)}
          className="h-10 w-full min-w-0 cursor-pointer appearance-none rounded-lg bg-transparent pl-3 pr-8 text-sm font-medium text-ink transition-colors hover:bg-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent disabled:cursor-not-allowed disabled:opacity-60 sm:pl-2.5"
        >
          {LANGUAGE_LIST.map((lang) => (
            <option
              key={lang.code}
              value={lang.code}
              className="bg-surface text-ink"
            >
              {lang.name}
              {lang.nativeName !== lang.name ? ` (${lang.nativeName})` : ""}
            </option>
          ))}
        </select>
        <ChevronDown className="pointer-events-none absolute right-2.5 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-tertiary" />
      </div>
    </div>
  );
}
