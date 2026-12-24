"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Loader2, Mic, Square, X } from "lucide-react";
import type { LanguageCode, RecordingState } from "@/types";

interface AudioRecorderProps {
  sourceLang: LanguageCode;
  disabled?: boolean;
  isTranscribing?: boolean;
  onStateChange?: (state: RecordingState) => void;
  onRecordingComplete: (audioBlob: Blob, durationSeconds: number) => void;
  onError: (message: string) => void;
  onClearNotice: () => void;
}

const PREFERRED_MIME_TYPES = [
  "audio/webm;codecs=opus",
  "audio/webm",
  "audio/ogg;codecs=opus",
  "audio/ogg",
  "audio/mp4",
];

function getSupportedMimeType(): string | undefined {
  if (typeof MediaRecorder === "undefined") return undefined;
  if (typeof MediaRecorder.isTypeSupported !== "function") return undefined;
  return PREFERRED_MIME_TYPES.find((mime) =>
    MediaRecorder.isTypeSupported(mime)
  );
}

function formatDuration(totalSeconds: number): string {
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return `${minutes}:${seconds.toString().padStart(2, "0")}`;
}

export function AudioRecorder({
  sourceLang,
  disabled = false,
  isTranscribing = false,
  onStateChange,
  onRecordingComplete,
  onError,
  onClearNotice,
}: AudioRecorderProps) {
  const [state, setState] = useState<RecordingState>("idle");
  const [elapsedSeconds, setElapsedSeconds] = useState(0);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const intervalRef = useRef<number | null>(null);
  const elapsedRef = useRef(0);
  const actionRef = useRef<"stop" | "cancel">("cancel");

  const updateState = useCallback(
    (next: RecordingState) => {
      setState(next);
      onStateChange?.(next);
    },
    [onStateChange]
  );

  const stopTimers = useCallback(() => {
    if (intervalRef.current !== null) {
      window.clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
  }, []);

  const releaseStream = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    mediaRecorderRef.current = null;
  }, []);

  useEffect(() => {
    return () => {
      actionRef.current = "cancel";
      stopTimers();
      if (
        mediaRecorderRef.current &&
        mediaRecorderRef.current.state !== "inactive"
      ) {
        mediaRecorderRef.current.stop();
      }
      releaseStream();
    };
  }, [releaseStream, stopTimers]);

  async function handleStart() {
    if (
      disabled ||
      isTranscribing ||
      state === "requesting" ||
      state === "recording"
    ) {
      return;
    }
    onClearNotice();

    if (
      typeof window === "undefined" ||
      !navigator.mediaDevices?.getUserMedia ||
      typeof MediaRecorder === "undefined"
    ) {
      updateState("error");
      onError(
        "Microphone recording is not supported in this browser or context."
      );
      return;
    }

    updateState("requesting");

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;

      const mimeType = getSupportedMimeType();
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);

      mediaRecorderRef.current = recorder;
      chunksRef.current = [];
      elapsedRef.current = 0;
      setElapsedSeconds(0);
      actionRef.current = "stop";

      recorder.ondataavailable = (event: BlobEvent) => {
        if (event.data && event.data.size > 0) {
          chunksRef.current.push(event.data);
        }
      };

      recorder.onstop = () => {
        const finalDuration = elapsedRef.current;
        const intent = actionRef.current;
        const recordedMimeType =
          recorder.mimeType || mimeType || "audio/webm";
        const chunks = chunksRef.current;
        chunksRef.current = [];

        stopTimers();
        releaseStream();
        setElapsedSeconds(0);

        if (intent === "cancel") {
          updateState("idle");
          return;
        }

        const audioBlob = new Blob(chunks, { type: recordedMimeType });
        if (audioBlob.size === 0) {
          updateState("error");
          onError("No audio was captured. Please try recording again.");
          return;
        }

        updateState("idle");
        onRecordingComplete(audioBlob, finalDuration);
      };

      recorder.onerror = () => {
        chunksRef.current = [];
        stopTimers();
        releaseStream();
        setElapsedSeconds(0);
        updateState("error");
        onError("Could not capture audio. Please try again.");
      };

      recorder.start();
      updateState("recording");

      intervalRef.current = window.setInterval(() => {
        elapsedRef.current += 1;
        setElapsedSeconds(elapsedRef.current);
      }, 1000);
    } catch (error) {
      chunksRef.current = [];
      stopTimers();
      releaseStream();
      updateState("error");

      if (
        error instanceof DOMException &&
        (error.name === "NotAllowedError" ||
          error.name === "PermissionDeniedError")
      ) {
        onError(
          "Microphone access was denied. Allow microphone permission to record voice input."
        );
      } else if (
        error instanceof DOMException &&
        error.name === "NotFoundError"
      ) {
        onError("No microphone device was detected.");
      } else {
        onError("Unable to start voice recording.");
      }
    }
  }

  function handleStop() {
    if (!mediaRecorderRef.current) return;
    actionRef.current = "stop";
    if (mediaRecorderRef.current.state !== "inactive") {
      mediaRecorderRef.current.stop();
    }
  }

  function handleCancel() {
    actionRef.current = "cancel";
    if (
      mediaRecorderRef.current &&
      mediaRecorderRef.current.state !== "inactive"
    ) {
      mediaRecorderRef.current.stop();
      return;
    }
    chunksRef.current = [];
    stopTimers();
    releaseStream();
    setElapsedSeconds(0);
    updateState("idle");
  }

  if (state === "recording") {
    return (
      <div
        role="status"
        aria-live="polite"
        className="inline-flex h-10 items-center gap-2 rounded-lg border border-rose-300/80 bg-rose-50 px-2.5 text-rose-700 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-300"
      >
        <span className="flex items-center gap-1.5 pl-0.5 text-xs font-medium">
          <span className="h-2 w-2 animate-pulse rounded-full bg-rose-600 dark:bg-rose-400" />
          <span className="hidden sm:inline">Recording</span>
          <span className="font-mono tabular-nums">
            {formatDuration(elapsedSeconds)}
          </span>
        </span>

        <div className="h-4 w-px bg-rose-200 dark:bg-rose-900" />

        <button
          type="button"
          onClick={handleCancel}
          aria-label="Cancel recording"
          title="Cancel recording"
          className="inline-flex h-7 w-7 items-center justify-center rounded-md text-rose-700 transition-colors hover:bg-rose-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rose-500 dark:text-rose-300 dark:hover:bg-rose-900/50"
        >
          <X className="h-3.5 w-3.5" />
        </button>

        <button
          type="button"
          onClick={handleStop}
          aria-label="Stop recording"
          title="Stop recording and transcribe"
          className="inline-flex h-7 items-center gap-1 rounded-md bg-rose-600 px-2 text-xs font-medium text-white transition-colors hover:bg-rose-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rose-500 dark:bg-rose-500 dark:text-zinc-950 dark:hover:bg-rose-400"
        >
          <Square className="h-2.5 w-2.5 fill-current" />
          <span>Stop</span>
        </button>
      </div>
    );
  }

  if (state === "requesting" || isTranscribing) {
    return (
      <div
        role="status"
        aria-live="polite"
        className="inline-flex h-10 items-center gap-2 rounded-lg border border-border-subtle bg-canvas px-3 text-xs font-medium text-ink-secondary"
      >
        <Loader2 className="h-3.5 w-3.5 animate-spin text-ink-secondary" />
        <span>
          {state === "requesting" ? "Accessing mic…" : "Processing audio…"}
        </span>
      </div>
    );
  }

  const languageLabel = sourceLang === "ne" ? "Nepali" : "English";

  return (
    <button
      type="button"
      onClick={handleStart}
      disabled={disabled}
      aria-label={`Record ${languageLabel} voice input`}
      title={`Voice input (${languageLabel})`}
      className="inline-flex h-10 w-10 items-center justify-center rounded-lg border border-border-subtle bg-canvas text-ink-secondary transition-colors hover:bg-muted hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent disabled:cursor-not-allowed disabled:opacity-45"
    >
      <Mic className="h-4 w-4" />
    </button>
  );
}
