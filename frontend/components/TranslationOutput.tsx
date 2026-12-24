"use client";

import { useState } from "react";
import { AlertCircle, Check, Copy, X } from "lucide-react";
import { LANGUAGES } from "@/lib/languages";
import type { LanguageCode } from "@/types";
import { AudioPlayer } from "./AudioPlayer";

interface TranslationOutputProps {
  targetLang: LanguageCode;
  outputText: string | null;
  audioUrl?: string | null;
  isSamplePreview: boolean;
  isLoading: boolean;
  errorMessage: string | null;
}

export function TranslationOutput({
  targetLang,
  outputText,
  audioUrl = null,
  isSamplePreview,
  isLoading,
  errorMessage,
}: TranslationOutputProps) {
  const [copied, setCopied] = useState(false);
  const [audioError, setAudioError] = useState<{
    key: string;
    message: string;
  } | null>(null);
  const language = LANGUAGES[targetLang];
  const outputKey = `${targetLang}-${outputText ?? ""}-${audioUrl ?? ""}`;
  const visibleAudioError =
    audioError && audioError.key === outputKey ? audioError.message : null;

  async function handleCopy() {
    if (!outputText) return;
    try {
      await navigator.clipboard.writeText(outputText);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      const textarea = document.createElement("textarea");
      textarea.value = outputText;
      textarea.setAttribute("readonly", "");
      textarea.style.position = "absolute";
      textarea.style.left = "-9999px";
      document.body.appendChild(textarea);
      textarea.select();
      document.execCommand("copy");
      document.body.removeChild(textarea);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    }
  }

  return (
    <div className="flex flex-col rounded-2xl border border-border-subtle bg-surface">
      {/* Card header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border-subtle px-4 py-3">
        <div className="flex items-center gap-2">
          <span className="text-xs font-medium uppercase tracking-wider text-ink-secondary">
            {language.name}
          </span>
          {isSamplePreview && outputText && !isLoading && (
            <span className="rounded-full bg-accent-soft px-2 py-0.5 text-[11px] font-medium text-accent-text">
              Sample preview
            </span>
          )}
        </div>

        <div className="flex items-center gap-1">
          <AudioPlayer
            key={outputKey}
            text={outputText}
            targetLang={targetLang}
            audioUrl={audioUrl}
            disabled={isLoading}
            onError={(message) => setAudioError({ key: outputKey, message })}
            onClearError={() => setAudioError(null)}
          />

          <div className="mx-1 h-4 w-px bg-border-subtle" aria-hidden="true" />

          <button
            type="button"
            onClick={handleCopy}
            disabled={!outputText || isLoading}
            aria-label="Copy translation output"
            title={copied ? "Copied" : "Copy translation"}
            className="inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium text-ink-secondary transition-colors hover:bg-muted hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent disabled:cursor-not-allowed disabled:opacity-40"
          >
            {copied ? (
              <>
                <Check className="h-3.5 w-3.5 text-accent-text" />
                <span className="text-accent-text">Copied</span>
              </>
            ) : (
              <>
                <Copy className="h-3.5 w-3.5" />
                <span>Copy</span>
              </>
            )}
          </button>
        </div>
      </div>

      {/* Output body */}
      <div className="flex min-h-48 flex-1 flex-col justify-between px-4 py-4 sm:min-h-56">
        {isLoading ? (
          <div className="space-y-3 pt-1" aria-live="polite">
            <div className="h-4 w-4/5 animate-pulse rounded bg-muted" />
            <div className="h-4 w-3/5 animate-pulse rounded bg-muted" />
            <p className="pt-2 text-xs text-ink-tertiary">
              Translating with IndicTrans2…
            </p>
          </div>
        ) : outputText ? (
          <p
            lang={targetLang}
            className="whitespace-pre-wrap text-base leading-relaxed text-ink"
          >
            {outputText}
          </p>
        ) : errorMessage ? (
          <div
            role="alert"
            className="flex items-start gap-2.5 rounded-lg border border-rose-200 bg-rose-50 p-3.5 text-sm leading-relaxed text-rose-700 dark:border-rose-900/70 dark:bg-rose-950/30 dark:text-rose-300"
          >
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{errorMessage}</span>
          </div>
        ) : (
          <p className="text-sm text-ink-tertiary">
            Translation output will appear here.
          </p>
        )}
      </div>

      {/* Playback error banner */}
      {visibleAudioError && outputText && !isLoading && (
        <div
          role="alert"
          className="mx-4 mb-3 flex items-start justify-between gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs leading-relaxed text-amber-800 dark:border-amber-900/60 dark:bg-amber-950/30 dark:text-amber-300"
        >
          <div className="flex items-start gap-2">
            <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            <span>{visibleAudioError}</span>
          </div>
          <button
            type="button"
            onClick={() => setAudioError(null)}
            aria-label="Dismiss playback notice"
            className="rounded p-0.5 opacity-70 hover:opacity-100"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {/* Footer note */}
      <div className="border-t border-border-subtle px-4 py-3 text-xs text-ink-tertiary">
        {isSamplePreview && outputText
          ? "Static sample preview for UI verification — not AI-generated."
          : "Translated locally with AI4Bharat IndicTrans2."}
      </div>
    </div>
  );
}
