"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Loader2, Pause, Play, Square, Volume2 } from "lucide-react";
import { ApiError, synthesizeNepaliSpeech } from "@/lib/api";
import {
  createSpeechController,
  type SpeechController,
  type TtsStatus,
} from "@/lib/tts";
import type { LanguageCode } from "@/types";

interface AudioPlayerProps {
  text: string | null;
  targetLang: LanguageCode;
  disabled?: boolean;
  onError: (message: string | null) => void;
  onClearError: () => void;
}

type PlayerStatus = TtsStatus | "loading";

const STATUS_LABEL: Record<PlayerStatus, string> = {
  ready: "Ready",
  loading: "Loading",
  speaking: "Speaking",
  paused: "Paused",
  finished: "Finished",
  error: "Error",
};

export function AudioPlayer({
  text,
  targetLang,
  disabled = false,
  onError,
  onClearError,
}: AudioPlayerProps) {
  const [status, setStatus] = useState<PlayerStatus>("ready");
  const controllerRef = useRef<SpeechController | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const audioUrlRef = useRef<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const onErrorRef = useRef(onError);
  const onClearErrorRef = useRef(onClearError);

  useEffect(() => {
    onErrorRef.current = onError;
    onClearErrorRef.current = onClearError;
  }, [onError, onClearError]);

  const cleanupNepaliAudio = useCallback(() => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.onended = null;
      audioRef.current.onerror = null;
      audioRef.current.src = "";
      audioRef.current = null;
    }
    if (audioUrlRef.current) {
      URL.revokeObjectURL(audioUrlRef.current);
      audioUrlRef.current = null;
    }
  }, []);

  useEffect(() => {
    // Preserve native browser Web Speech API controller for English output.
    const controller = createSpeechController({
      onStatusChange: setStatus,
      onError: (message) => {
        if (message) {
          onErrorRef.current(message);
        } else {
          onClearErrorRef.current();
        }
      },
    });
    controllerRef.current = controller;

    return () => {
      cleanupNepaliAudio();
      controller.dispose();
      controllerRef.current = null;
    };
  }, [cleanupNepaliAudio]);

  const hasText = Boolean(text && text.trim().length > 0);
  const isDisabled = disabled || !hasText;
  const isLoading = status === "loading";
  const isSpeaking = status === "speaking";
  const isPaused = status === "paused";
  const isActive = isSpeaking || isPaused;

  async function playNepaliWithPiper(content: string) {
    cleanupNepaliAudio();
    controllerRef.current?.stop();
    onClearErrorRef.current();
    setStatus("loading");

    const abortController = new AbortController();
    abortRef.current = abortController;

    try {
      const wavBlob = await synthesizeNepaliSpeech(content, {
        signal: abortController.signal,
      });
      if (abortController.signal.aborted) return;

      const objectUrl = URL.createObjectURL(wavBlob);
      audioUrlRef.current = objectUrl;
      const audio = new Audio(objectUrl);
      audioRef.current = audio;

      audio.onended = () => {
        if (audioRef.current !== audio) return;
        setStatus("finished");
      };

      audio.onerror = () => {
        if (audioRef.current !== audio) return;
        cleanupNepaliAudio();
        setStatus("error");
        onErrorRef.current("Could not play the synthesized Nepali audio.");
      };

      await audio.play();
      if (audioRef.current === audio) {
        setStatus("speaking");
      }
    } catch (error) {
      if (error instanceof Error && error.name === "AbortError") return;
      cleanupNepaliAudio();
      setStatus("error");
      if (error instanceof ApiError) {
        onErrorRef.current(error.message);
      } else {
        onErrorRef.current(
          "Could not start Nepali speech playback. Please try again."
        );
      }
    } finally {
      if (abortRef.current === abortController) {
        abortRef.current = null;
      }
    }
  }

  function handlePrimaryClick() {
    if (isDisabled || !text || isLoading) return;

    if (targetLang === "ne") {
      if (isSpeaking && audioRef.current) {
        audioRef.current.pause();
        setStatus("paused");
      } else if (isPaused && audioRef.current) {
        audioRef.current
          .play()
          .then(() => setStatus("speaking"))
          .catch(() => {
            setStatus("error");
            onErrorRef.current("Could not resume Nepali audio playback.");
          });
      } else {
        void playNepaliWithPiper(text);
      }
      return;
    }

    if (!controllerRef.current) return;
    if (isSpeaking) {
      controllerRef.current.pause();
    } else if (isPaused) {
      controllerRef.current.resume();
    } else {
      cleanupNepaliAudio();
      controllerRef.current.play(text, targetLang);
    }
  }

  function handleStop() {
    cleanupNepaliAudio();
    controllerRef.current?.stop();
    setStatus("ready");
    onClearErrorRef.current();
  }

  const primaryLabel = isLoading
    ? "Loading…"
    : isSpeaking
      ? "Pause"
      : isPaused
        ? "Resume"
        : status === "finished"
          ? "Play again"
          : "Listen";

  return (
    <div
      className="inline-flex items-center gap-1"
      aria-label={`Speech playback status: ${STATUS_LABEL[status]}`}
    >
      <button
        type="button"
        onClick={handlePrimaryClick}
        disabled={isDisabled || isLoading}
        aria-label={
          isSpeaking
            ? "Pause translated audio"
            : isPaused
              ? "Resume translated audio"
              : "Listen to translated audio"
        }
        title={
          targetLang === "ne"
            ? `${primaryLabel} (Nepali · Local Piper TTS)`
            : `${primaryLabel} (English · Browser TTS)`
        }
        className={`inline-flex h-8 items-center gap-1.5 rounded-lg px-2.5 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent disabled:cursor-not-allowed disabled:opacity-40 ${
          isActive
            ? "bg-accent-soft text-accent-text"
            : "text-ink-secondary hover:bg-muted hover:text-ink"
        }`}
      >
        {isLoading ? (
          <Loader2 className="h-3.5 w-3.5 animate-spin" />
        ) : isSpeaking ? (
          <Pause className="h-3.5 w-3.5" />
        ) : isPaused ? (
          <Play className="h-3.5 w-3.5" />
        ) : (
          <Volume2 className="h-3.5 w-3.5" />
        )}
        <span>{primaryLabel}</span>
      </button>

      {(isActive || isLoading) && (
        <button
          type="button"
          onClick={handleStop}
          aria-label="Stop translated audio"
          title="Stop"
          className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-ink-secondary transition-colors hover:bg-muted hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
        >
          <Square className="h-3 w-3 fill-current" />
        </button>
      )}

      {status !== "ready" && (
        <span
          role="status"
          aria-live="polite"
          className={`hidden px-1 text-[11px] sm:inline ${
            status === "error"
              ? "text-amber-700 dark:text-amber-300"
              : status === "speaking"
                ? "text-accent-text"
                : "text-ink-tertiary"
          }`}
        >
          {STATUS_LABEL[status]}
        </span>
      )}
    </div>
  );
}
