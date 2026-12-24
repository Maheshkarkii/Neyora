"use client";

import { useState } from "react";
import { AlertCircle, Check, Copy, Download, X } from "lucide-react";
import { buildTranslationFilename, downloadTextFile } from "@/lib/download";
import { LANGUAGES } from "@/lib/languages";
import type { LanguageCode } from "@/types";
import { AudioPlayer } from "./AudioPlayer";

interface TranslationOutputProps {
  sourceLang: LanguageCode;
  targetLang: LanguageCode;
  outputText: string | null;
  alternatives?: string[];
  isSamplePreview: boolean;
  isLoading: boolean;
  errorMessage: string | null;
}

async function copyToClipboard(text: string): Promise<void> {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const textarea = document.createElement("textarea");
    textarea.value = text;
    textarea.setAttribute("readonly", "");
    textarea.style.position = "absolute";
    textarea.style.left = "-9999px";
    document.body.appendChild(textarea);
    textarea.select();
    document.execCommand("copy");
    document.body.removeChild(textarea);
  }
}

export function TranslationOutput({
  sourceLang,
  targetLang,
  outputText,
  alternatives = [],
  isSamplePreview,
  isLoading,
  errorMessage,
}: TranslationOutputProps) {
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [audioError, setAudioError] = useState<{
    key: string;
    message: string;
  } | null>(null);
  const language = LANGUAGES[targetLang];
  const outputKey = `${targetLang}-${outputText ?? ""}`;
  const visibleAudioError =
    audioError && audioError.key === outputKey ? audioError.message : null;

  async function handleCopy(text: string, key: string) {
    if (!text) return;
    await copyToClipboard(text);
    setCopiedKey(key);
    window.setTimeout(() => {
      setCopiedKey((current) => (current === key ? null : current));
    }, 1800);
  }

  function handleDownload() {
    if (!outputText) return;
    downloadTextFile(
      outputText,
      buildTranslationFilename(sourceLang, targetLang)
    );
  }

  const isPrimaryCopied = copiedKey === "primary";

  return (
    <div className="flex flex-col rounded-2xl border border-border-subtle bg-surface">
      {/* Card header */}
      <div className="flex min-h-12 flex-wrap items-center justify-between gap-2 border-b border-border-subtle px-4 py-2">
        <div className="flex min-w-0 items-center gap-2">
          <span className="truncate text-xs font-medium uppercase tracking-wider text-ink-secondary">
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
            disabled={isLoading}
            onError={(message) =>
              setAudioError(message ? { key: outputKey, message } : null)
            }
            onClearError={() => setAudioError(null)}
          />

          <div className="mx-0.5 h-4 w-px bg-border-subtle" aria-hidden="true" />

          <button
            type="button"
            onClick={() => outputText && void handleCopy(outputText, "primary")}
            disabled={!outputText || isLoading}
            aria-label="Copy translation output"
            title={isPrimaryCopied ? "Copied to clipboard" : "Copy translation"}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg px-2.5 text-xs font-medium text-ink-secondary transition-colors hover:bg-muted hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent disabled:cursor-not-allowed disabled:opacity-40"
          >
            {isPrimaryCopied ? (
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

          <button
            type="button"
            onClick={handleDownload}
            disabled={!outputText || isLoading}
            aria-label="Download translation as text file"
            title="Download .txt"
            className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-ink-secondary transition-colors hover:bg-muted hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Download className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Screen-reader announcement for copy feedback */}
      <span className="sr-only" role="status" aria-live="polite">
        {copiedKey ? "Translation copied to clipboard." : ""}
      </span>

      {/* Output body */}
      <div className="flex max-h-96 min-h-48 flex-1 flex-col gap-4 overflow-y-auto px-4 py-4 sm:min-h-56">
        {isLoading ? (
          <div className="space-y-3 pt-1" aria-live="polite">
            <div className="h-4 w-4/5 animate-pulse rounded bg-muted" />
            <div className="h-4 w-3/5 animate-pulse rounded bg-muted" />
            <p className="pt-2 text-xs text-ink-tertiary">
              Translating with IndicTrans2…
            </p>
          </div>
        ) : outputText ? (
          <>
            <p
              lang={targetLang}
              className="whitespace-pre-wrap break-words text-base leading-relaxed text-ink"
            >
              {outputText}
            </p>

            {alternatives.length > 0 && (
              <div className="border-t border-border-subtle pt-3">
                <p className="mb-2 text-[11px] font-medium uppercase tracking-wider text-ink-tertiary">
                  Alternative translations (beam search)
                </p>
                <ul className="space-y-1.5">
                  {alternatives.map((alt, index) => {
                    const altKey = `alt-${index}`;
                    const isCopied = copiedKey === altKey;
                    return (
                      <li
                        key={`${index}-${alt}`}
                        className="flex items-start justify-between gap-2 rounded-lg border border-border-subtle bg-canvas px-3 py-2 text-sm text-ink-secondary"
                      >
                        <span
                          lang={targetLang}
                          className="min-w-0 flex-1 break-words leading-relaxed"
                        >
                          {alt}
                        </span>
                        <button
                          type="button"
                          onClick={() => void handleCopy(alt, altKey)}
                          aria-label={`Copy alternative translation ${index + 1}`}
                          title={isCopied ? "Copied" : "Copy alternative"}
                          className="shrink-0 rounded p-1 text-ink-tertiary hover:bg-surface hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                        >
                          {isCopied ? (
                            <Check className="h-3.5 w-3.5 text-accent-text" />
                          ) : (
                            <Copy className="h-3.5 w-3.5" />
                          )}
                        </button>
                      </li>
                    );
                  })}
                </ul>
              </div>
            )}
          </>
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
      <div className="flex min-h-16 items-center border-t border-border-subtle px-4 py-3 text-xs text-ink-tertiary">
        {isSamplePreview && outputText
          ? "Static sample preview for UI verification — not AI-generated."
          : "Translated locally with AI4Bharat IndicTrans2."}
      </div>
    </div>
  );
}
