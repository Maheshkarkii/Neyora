"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { AlertCircle, CheckCircle2, Loader2, X } from "lucide-react";
import { ApiError, transcribeAudio } from "@/lib/api";
import { detectLanguage } from "@/lib/languageDetect";
import { LANGUAGES } from "@/lib/languages";
import type { LanguageCode, RecordingState } from "@/types";
import { AudioRecorder } from "./AudioRecorder";

interface TranslationInputProps {
  value: string;
  sourceLang: LanguageCode;
  isLoading: boolean;
  workflowBusy?: boolean;
  includeAlternatives: boolean;
  onIncludeAlternativesChange: (next: boolean) => void;
  onApplyDetectedSource: (lang: LanguageCode) => void;
  onChange: (value: string) => void;
  onClear: () => void;
  onTranslate: () => void;
}

export function TranslationInput({
  value,
  sourceLang,
  isLoading,
  workflowBusy = false,
  includeAlternatives,
  onIncludeAlternativesChange,
  onApplyDetectedSource,
  onChange,
  onClear,
  onTranslate,
}: TranslationInputProps) {
  const [recordingState, setRecordingState] = useState<RecordingState>("idle");
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [audioNotice, setAudioNotice] = useState<{
    lang: LanguageCode;
    kind: "error" | "success" | "info";
    message: string;
  } | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const latestValueRef = useRef(value);

  useEffect(() => {
    latestValueRef.current = value;
  }, [value]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, [sourceLang]);

  const visibleAudioNotice =
    audioNotice && audioNotice.lang === sourceLang ? audioNotice : null;

  const detection = useMemo(() => detectLanguage(value), [value]);
  const showMismatchHint =
    (detection.detected === "en" || detection.detected === "ne") &&
    detection.detected !== sourceLang;
  const showMixedHint = detection.detected === "mixed";
  const isLongText = value.trim().length > 280;

  const language = LANGUAGES[sourceLang];
  const isAudioBusy =
    workflowBusy ||
    recordingState === "requesting" ||
    recordingState === "recording" ||
    isTranscribing;
  const canTranslate = value.trim().length > 0 && !isLoading && !isAudioBusy;

  function handleKeyDown(event: React.KeyboardEvent<HTMLTextAreaElement>) {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      if (canTranslate) {
        onTranslate();
      }
    }
  }

  async function handleRecordingComplete(audioBlob: Blob) {
    if (isTranscribing) return;
    abortRef.current?.abort();

    const controller = new AbortController();
    const requestLang = sourceLang;
    abortRef.current = controller;
    setIsTranscribing(true);
    setAudioNotice(null);

    try {
      const result = await transcribeAudio(audioBlob, requestLang, {
        signal: controller.signal,
      });

      if (controller.signal.aborted) return;

      const transcript = result.text.trim();
      if (!transcript) {
        setAudioNotice({
          lang: requestLang,
          kind: "info",
          message:
            "No speech was detected in the recording. Please try speaking clearly.",
        });
        return;
      }

      const existing = latestValueRef.current;
      const merged = existing.trim()
        ? `${existing.trimEnd()} ${transcript}`
        : transcript;

      // Insert editable transcript without triggering automatic translation.
      onChange(merged);
      setAudioNotice({
        lang: requestLang,
        kind: "success",
        message:
          "Transcription completed. Review the text and click Translate when ready.",
      });
    } catch (error) {
      if (error instanceof Error && error.name === "AbortError") return;
      if (error instanceof ApiError) {
        setAudioNotice({ lang: requestLang, kind: "error", message: error.message });
      } else {
        setAudioNotice({
          lang: requestLang,
          kind: "error",
          message: "Speech transcription failed. Please try again.",
        });
      }
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
        setIsTranscribing(false);
      }
    }
  }

  return (
    <div
      className={`flex flex-col rounded-2xl border bg-surface transition-colors ${
        recordingState === "recording"
          ? "border-rose-300 dark:border-rose-900"
          : "border-border-subtle focus-within:border-accent/50"
      }`}
    >
      {/* Card header */}
      <div className="flex min-h-12 items-center justify-between gap-2 border-b border-border-subtle px-4 py-2">
        <div className="flex min-w-0 items-center gap-2">
          <span className="truncate text-xs font-medium uppercase tracking-wider text-ink-secondary">
            {language.name}
          </span>
          {recordingState === "recording" && (
            <span className="rounded-full bg-rose-50 px-2 py-0.5 text-[11px] font-medium text-rose-700 dark:bg-rose-950/50 dark:text-rose-300">
              Recording
            </span>
          )}
          {isTranscribing && (
            <span className="rounded-full bg-accent-soft px-2 py-0.5 text-[11px] font-medium text-accent-text">
              Processing audio
            </span>
          )}
        </div>

        {value.length > 0 && (
          <button
            type="button"
            onClick={() => {
              abortRef.current?.abort();
              setAudioNotice(null);
              onClear();
            }}
            disabled={isLoading || isAudioBusy}
            aria-label="Clear input text"
            title="Clear input"
            className="inline-flex h-8 shrink-0 items-center gap-1 rounded-lg px-2.5 text-xs font-medium text-ink-secondary transition-colors hover:bg-muted hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent disabled:cursor-not-allowed disabled:opacity-40"
          >
            <X className="h-3.5 w-3.5" />
            <span>Clear</span>
          </button>
        )}
      </div>

      {/* Text area */}
      <textarea
        value={value}
        lang={sourceLang}
        maxLength={2000}
        onChange={(e) => {
          setAudioNotice(null);
          onChange(e.target.value);
        }}
        onKeyDown={handleKeyDown}
        placeholder={
          recordingState === "recording"
            ? "Listening… stop or cancel recording below."
            : isTranscribing
              ? "Transcribing audio…"
              : language.placeholder
        }
        rows={7}
        aria-label={`Text to translate in ${language.name}`}
        className="max-h-96 min-h-48 w-full flex-1 resize-y overflow-y-auto break-words bg-transparent px-4 py-4 text-base leading-relaxed text-ink placeholder:text-ink-tertiary focus:outline-none sm:min-h-56"
      />

      {/* Language detection / long-text hints */}
      {(showMismatchHint || showMixedHint) && (
        <div
          role="status"
          className="mx-4 mb-2.5 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border-subtle bg-canvas px-3 py-2 text-xs text-ink-secondary"
        >
          {showMismatchHint ? (
            <>
              <span>
                Detected{" "}
                <strong className="font-medium text-ink">
                  {detection.detected === "ne" ? "Nepali" : "English"}
                </strong>{" "}
                input.
              </span>
              <button
                type="button"
                disabled={isLoading || isAudioBusy}
                onClick={() =>
                  onApplyDetectedSource(detection.detected as LanguageCode)
                }
                className="font-medium text-accent-text hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent disabled:opacity-50"
              >
                Switch to{" "}
                {detection.detected === "ne" ? "NE → EN" : "EN → NE"}
              </button>
            </>
          ) : (
            <span>
              Mixed English and Nepali text detected. Verify the selected source
              language before translating.
            </span>
          )}
        </div>
      )}

      {/* Audio status / error banner */}
      {visibleAudioNotice && (
        <div
          role={visibleAudioNotice.kind === "error" ? "alert" : "status"}
          className={`mx-4 mb-3 flex items-start justify-between gap-2 rounded-lg border px-3 py-2 text-xs leading-relaxed ${
            visibleAudioNotice.kind === "error"
              ? "border-rose-200 bg-rose-50 text-rose-700 dark:border-rose-900/70 dark:bg-rose-950/30 dark:text-rose-300"
              : visibleAudioNotice.kind === "success"
                ? "border-accent/25 bg-accent-soft text-accent-text"
                : "border-border-subtle bg-canvas text-ink-secondary"
          }`}
        >
          <div className="flex items-start gap-2">
            {visibleAudioNotice.kind === "success" ? (
              <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            ) : (
              <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            )}
            <span>{visibleAudioNotice.message}</span>
          </div>
          <button
            type="button"
            onClick={() => setAudioNotice(null)}
            aria-label="Dismiss audio notice"
            className="rounded p-0.5 opacity-70 hover:opacity-100"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {/* Footer actions */}
      <div className="flex min-h-16 flex-wrap items-center justify-between gap-3 border-t border-border-subtle px-4 py-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <AudioRecorder
            sourceLang={sourceLang}
            disabled={isLoading || isTranscribing || workflowBusy}
            isTranscribing={isTranscribing}
            onStateChange={setRecordingState}
            onRecordingComplete={handleRecordingComplete}
            onError={(message) =>
              setAudioNotice({ lang: sourceLang, kind: "error", message })
            }
            onClearNotice={() => setAudioNotice(null)}
          />
          <span
            className={`text-xs tabular-nums ${
              value.length >= 1900
                ? "font-medium text-amber-700 dark:text-amber-300"
                : "text-ink-tertiary"
            }`}
          >
            {value.length} / 2000
          </span>
          {isLongText && (
            <span className="hidden text-[11px] text-ink-tertiary sm:inline">
              · Auto-chunked
            </span>
          )}
          <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-ink-secondary select-none">
            <input
              type="checkbox"
              checked={includeAlternatives}
              disabled={isLoading || isAudioBusy}
              onChange={(e) => onIncludeAlternativesChange(e.target.checked)}
              className="h-3.5 w-3.5 rounded border-border-subtle accent-teal-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
            />
            <span>Alternatives</span>
          </label>
        </div>

        <button
          type="button"
          onClick={onTranslate}
          disabled={!canTranslate}
          title="Translate (Ctrl + Enter)"
          className="inline-flex h-10 items-center justify-center gap-2 rounded-lg bg-accent px-5 text-sm font-medium text-white transition-colors hover:bg-accent-hover focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-surface disabled:cursor-not-allowed disabled:opacity-45 dark:text-zinc-950"
        >
          {isLoading ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" />
              <span>Translating…</span>
            </>
          ) : (
            <span>Translate</span>
          )}
        </button>
      </div>
    </div>
  );
}
