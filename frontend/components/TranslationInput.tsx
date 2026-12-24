"use client";

import { useEffect, useRef, useState } from "react";
import { AlertCircle, CheckCircle2, Loader2, X } from "lucide-react";
import { ApiError, transcribeAudio } from "@/lib/api";
import { LANGUAGES } from "@/lib/languages";
import type { LanguageCode, RecordingState } from "@/types";
import { AudioRecorder } from "./AudioRecorder";

interface TranslationInputProps {
  value: string;
  sourceLang: LanguageCode;
  isLoading: boolean;
  onChange: (value: string) => void;
  onClear: () => void;
  onTranslate: () => void;
}

export function TranslationInput({
  value,
  sourceLang,
  isLoading,
  onChange,
  onClear,
  onTranslate,
}: TranslationInputProps) {
  const [recordingState, setRecordingState] = useState<RecordingState>("idle");
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [audioNotice, setAudioNotice] = useState<{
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
  }, []);

  const language = LANGUAGES[sourceLang];
  const isAudioBusy =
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
    abortRef.current = controller;
    setIsTranscribing(true);
    setAudioNotice(null);

    try {
      const result = await transcribeAudio(audioBlob, sourceLang, {
        signal: controller.signal,
      });

      const transcript = result.text.trim();
      if (!transcript) {
        setAudioNotice({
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
        kind: "success",
        message: "Transcription completed. Review the text and click Translate when ready.",
      });
    } catch (error) {
      if (error instanceof Error && error.name === "AbortError") return;
      if (error instanceof ApiError) {
        setAudioNotice({ kind: "error", message: error.message });
      } else {
        setAudioNotice({
          kind: "error",
          message: "Speech transcription failed. Please try again.",
        });
      }
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
      }
      setIsTranscribing(false);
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
      <div className="flex items-center justify-between border-b border-border-subtle px-4 py-3">
        <div className="flex items-center gap-2">
          <span className="text-xs font-medium uppercase tracking-wider text-ink-secondary">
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
            className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs text-ink-tertiary transition-colors hover:bg-muted hover:text-ink disabled:opacity-50"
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
        className="min-h-48 w-full flex-1 resize-none bg-transparent px-4 py-4 text-base leading-relaxed text-ink placeholder:text-ink-tertiary focus:outline-none sm:min-h-56"
      />

      {/* Audio status / error banner */}
      {audioNotice && (
        <div
          role={audioNotice.kind === "error" ? "alert" : "status"}
          className={`mx-4 mb-3 flex items-start justify-between gap-2 rounded-lg border px-3 py-2 text-xs leading-relaxed ${
            audioNotice.kind === "error"
              ? "border-rose-200 bg-rose-50 text-rose-700 dark:border-rose-900/70 dark:bg-rose-950/30 dark:text-rose-300"
              : audioNotice.kind === "success"
                ? "border-accent/25 bg-accent-soft text-accent-text"
                : "border-border-subtle bg-canvas text-ink-secondary"
          }`}
        >
          <div className="flex items-start gap-2">
            {audioNotice.kind === "success" ? (
              <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            ) : (
              <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            )}
            <span>{audioNotice.message}</span>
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
      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-border-subtle px-4 py-3">
        <div className="flex items-center gap-2.5">
          <AudioRecorder
            sourceLang={sourceLang}
            disabled={isLoading || isTranscribing}
            isTranscribing={isTranscribing}
            onStateChange={setRecordingState}
            onRecordingComplete={handleRecordingComplete}
            onError={(message) => setAudioNotice({ kind: "error", message })}
            onClearNotice={() => setAudioNotice(null)}
          />
          <span className="text-xs text-ink-tertiary">
            {value.length} chars
          </span>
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
