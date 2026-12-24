"use client";

import {
  AlertCircle,
  CheckCircle2,
  Loader2,
  Mic,
  RotateCcw,
  Square,
  Volume2,
  X,
} from "lucide-react";
import { LANGUAGES } from "@/lib/languages";
import type { VoiceWorkflowStage } from "@/lib/voiceWorkflow";
import type { LanguageCode } from "@/types";

interface VoiceWorkflowBarProps {
  stage: VoiceWorkflowStage;
  sourceLang: LanguageCode;
  targetLang: LanguageCode;
  elapsedSeconds: number;
  errorMessage: string | null;
  warningMessage: string | null;
  disabled?: boolean;
  onStart: () => void;
  onStopRecording: () => void;
  onCancel: () => void;
  onStopPlayback: () => void;
  onTryAgain: () => void;
  onDismiss: () => void;
}

function formatDuration(totalSeconds: number): string {
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return `${minutes}:${seconds.toString().padStart(2, "0")}`;
}

export function VoiceWorkflowBar({
  stage,
  sourceLang,
  targetLang,
  elapsedSeconds,
  errorMessage,
  warningMessage,
  disabled = false,
  onStart,
  onStopRecording,
  onCancel,
  onStopPlayback,
  onTryAgain,
  onDismiss,
}: VoiceWorkflowBarProps) {
  const sourceName = LANGUAGES[sourceLang].name;
  const targetName = LANGUAGES[targetLang].name;

  if (stage === "recording") {
    return (
      <div
        role="status"
        aria-live="polite"
        className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-rose-300/80 bg-rose-50 px-4 py-2.5 text-rose-800 dark:border-rose-900 dark:bg-rose-950/35 dark:text-rose-200"
      >
        <div className="flex items-center gap-2.5 text-sm font-medium">
          <span className="h-2.5 w-2.5 animate-pulse rounded-full bg-rose-600 dark:bg-rose-400" />
          <span>Recording {sourceName}</span>
          <span className="font-mono text-xs tabular-nums opacity-80">
            {formatDuration(elapsedSeconds)}
          </span>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onCancel}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-rose-200 bg-white/70 px-3 text-xs font-medium text-rose-700 transition-colors hover:bg-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rose-500 dark:border-rose-800 dark:bg-rose-950/60 dark:text-rose-200 dark:hover:bg-rose-900/50"
          >
            <X className="h-3.5 w-3.5" />
            <span>Cancel</span>
          </button>

          <button
            type="button"
            onClick={onStopRecording}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-rose-600 px-3 text-xs font-medium text-white transition-colors hover:bg-rose-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rose-500 dark:bg-rose-500 dark:text-zinc-950 dark:hover:bg-rose-400"
          >
            <Square className="h-3 w-3 fill-current" />
            <span>Stop Recording</span>
          </button>
        </div>
      </div>
    );
  }

  if (stage === "transcribing" || stage === "translating") {
    const stepText = stage === "transcribing" ? "Step 1/3" : "Step 2/3";
    const label =
      stage === "transcribing"
        ? `Transcribing ${sourceName} audio…`
        : `Translating to ${targetName}…`;

    return (
      <div
        role="status"
        aria-live="polite"
        className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-border-subtle bg-surface px-4 py-2.5"
      >
        <div className="flex items-center gap-2.5 text-sm text-ink-secondary">
          <Loader2 className="h-4 w-4 animate-spin text-accent-text" />
          <span>{label}</span>
          <span className="hidden rounded-full bg-muted px-2 py-0.5 text-[11px] font-medium tabular-nums text-ink-tertiary sm:inline">
            {stepText}
          </span>
        </div>

        <button
          type="button"
          onClick={onCancel}
          className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-border-subtle bg-canvas px-3 text-xs font-medium text-ink-secondary transition-colors hover:bg-muted hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
        >
          <X className="h-3.5 w-3.5" />
          <span>Cancel</span>
        </button>
      </div>
    );
  }

  if (stage === "speaking") {
    return (
      <div
        role="status"
        aria-live="polite"
        className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-accent/30 bg-accent-soft px-4 py-2.5 text-accent-text"
      >
        <div className="flex items-center gap-2.5 text-sm font-medium">
          <Volume2 className="h-4 w-4" />
          <span>Speaking {targetName} translation…</span>
          <span className="hidden rounded-full bg-surface/70 px-2 py-0.5 text-[11px] font-medium tabular-nums text-accent-text sm:inline">
            Step 3/3
          </span>
        </div>

        <button
          type="button"
          onClick={onStopPlayback}
          aria-label="Stop spoken output"
          className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-accent px-3 text-xs font-medium text-white transition-colors hover:bg-accent-hover focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent dark:text-zinc-950"
        >
          <Square className="h-3 w-3 fill-current" />
          <span>Stop</span>
        </button>
      </div>
    );
  }

  if (stage === "error") {
    return (
      <div
        role="alert"
        className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-rose-200 bg-rose-50 px-4 py-2.5 text-rose-700 dark:border-rose-900/70 dark:bg-rose-950/30 dark:text-rose-300"
      >
        <div className="flex min-w-0 flex-1 items-start gap-2 text-xs leading-relaxed sm:items-center sm:text-sm">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 sm:mt-0" />
          <span>{errorMessage ?? "Voice translation failed."}</span>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onTryAgain}
            disabled={disabled}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-rose-200 bg-white/80 px-3 text-xs font-medium text-rose-700 transition-colors hover:bg-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rose-500 disabled:opacity-50 dark:border-rose-800 dark:bg-rose-950/60 dark:text-rose-200"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            <span>Try Again</span>
          </button>
          <button
            type="button"
            onClick={onDismiss}
            aria-label="Dismiss voice translation error"
            className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-rose-600 hover:bg-rose-100 dark:text-rose-300 dark:hover:bg-rose-900/40"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    );
  }

  if (stage === "completed") {
    return (
      <div
        role="status"
        aria-live="polite"
        className={`flex flex-wrap items-center justify-between gap-3 rounded-xl border px-4 py-2.5 ${
          warningMessage
            ? "border-amber-200 bg-amber-50 text-amber-800 dark:border-amber-900/60 dark:bg-amber-950/30 dark:text-amber-300"
            : "border-accent/25 bg-accent-soft text-accent-text"
        }`}
      >
        <div className="flex min-w-0 flex-1 items-start gap-2 text-xs leading-relaxed sm:items-center sm:text-sm">
          {warningMessage ? (
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 sm:mt-0" />
          ) : (
            <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 sm:mt-0" />
          )}
          <span>
            {warningMessage
              ? `Completed — ${warningMessage}`
              : "Voice translation completed."}
          </span>
        </div>

        <button
          type="button"
          onClick={onStart}
          disabled={disabled}
          className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-border-subtle bg-surface px-3 text-xs font-medium text-ink transition-colors hover:bg-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent disabled:cursor-not-allowed disabled:opacity-50"
        >
          <Mic className="h-3.5 w-3.5 text-accent-text" />
          <span>Start Voice Translation</span>
        </button>
      </div>
    );
  }

  return (
    <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-border-subtle bg-surface px-4 py-2.5">
      <div className="flex flex-col sm:flex-row sm:items-center sm:gap-2">
        <span className="text-xs font-medium text-ink-secondary">
          Voice Translation
        </span>
        <span className="text-xs text-ink-tertiary">
          {sourceName} speech → {targetName} text &amp; speech
        </span>
      </div>

      <button
        type="button"
        onClick={onStart}
        disabled={disabled}
        className="inline-flex h-9 items-center gap-2 rounded-lg border border-accent/35 bg-accent-soft px-3.5 text-xs font-medium text-accent-text transition-colors hover:border-accent/60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent disabled:cursor-not-allowed disabled:opacity-45"
      >
        <Mic className="h-3.5 w-3.5" />
        <span>Start Voice Translation</span>
      </button>
    </div>
  );
}
