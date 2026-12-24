"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Loader2, Pause, Play, RotateCcw, Volume2 } from "lucide-react";
import type { LanguageCode, PlaybackState } from "@/types";

interface AudioPlayerProps {
  text: string | null;
  targetLang: LanguageCode;
  audioUrl?: string | null;
  disabled?: boolean;
  onError: (message: string) => void;
  onClearError: () => void;
}

export function AudioPlayer({
  text,
  targetLang,
  audioUrl = null,
  disabled = false,
  onError,
  onClearError,
}: AudioPlayerProps) {
  const [state, setState] = useState<PlaybackState>("idle");
  const [progress, setProgress] = useState(0);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const utteranceRef = useRef<SpeechSynthesisUtterance | null>(null);

  const cleanupPlayback = useCallback(() => {
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.onended = null;
      audioRef.current.onerror = null;
      audioRef.current.ontimeupdate = null;
      audioRef.current.oncanplay = null;
      audioRef.current = null;
    }
    if (
      typeof window !== "undefined" &&
      "speechSynthesis" in window &&
      utteranceRef.current
    ) {
      utteranceRef.current.onstart = null;
      utteranceRef.current.onend = null;
      utteranceRef.current.onerror = null;
      window.speechSynthesis.cancel();
      utteranceRef.current = null;
    }
  }, []);

  useEffect(() => {
    return () => cleanupPlayback();
  }, [cleanupPlayback]);

  const isDisabled = disabled || !text;

  function playAudioUrl(url: string) {
    cleanupPlayback();
    onClearError();
    setState("loading");
    setProgress(0);

    const audio = new Audio(url);
    audioRef.current = audio;

    audio.oncanplay = () => {
      if (audioRef.current !== audio) return;
      audio
        .play()
        .then(() => {
          setState("playing");
        })
        .catch(() => {
          setState("error");
          onError("Could not start audio playback.");
        });
    };

    audio.ontimeupdate = () => {
      if (!audio.duration || Number.isNaN(audio.duration)) return;
      setProgress(Math.min(100, (audio.currentTime / audio.duration) * 100));
    };

    audio.onended = () => {
      setProgress(100);
      setState("ended");
    };

    audio.onerror = () => {
      cleanupPlayback();
      setState("error");
      onError("Audio playback failed. Please try again.");
    };
  }

  function playWithSpeechSynthesis(content: string) {
    onClearError();

    if (
      typeof window === "undefined" ||
      !("speechSynthesis" in window) ||
      typeof SpeechSynthesisUtterance === "undefined"
    ) {
      setState("error");
      onError(
        "Audio playback is not available in this browser yet. Backend TTS will be connected in a later stage."
      );
      return;
    }

    const voices = window.speechSynthesis.getVoices();
    const langPrefix = targetLang === "ne" ? "ne" : "en";
    const matchingVoice = voices.find((voice) =>
      voice.lang.toLowerCase().startsWith(langPrefix)
    );

    if (voices.length > 0 && !matchingVoice) {
      const langName = targetLang === "ne" ? "Nepali" : "English";
      setState("error");
      onError(
        `No ${langName} voice is installed in this browser. Backend TTS will be added in a later stage.`
      );
      return;
    }

    cleanupPlayback();
    setState("loading");
    setProgress(0);

    const utterance = new SpeechSynthesisUtterance(content);
    utterance.lang = matchingVoice?.lang ?? (targetLang === "ne" ? "ne-NP" : "en-US");
    if (matchingVoice) {
      utterance.voice = matchingVoice;
    }
    utteranceRef.current = utterance;

    utterance.onstart = () => {
      setState("playing");
    };

    utterance.onend = () => {
      utteranceRef.current = null;
      setProgress(100);
      setState("ended");
    };

    utterance.onerror = () => {
      utteranceRef.current = null;
      setState("error");
      onError(
        "Could not play audio in this browser. Backend TTS will be added in a later stage."
      );
    };

    window.speechSynthesis.speak(utterance);
  }

  function handlePrimaryAction() {
    if (isDisabled || !text) return;

    if (state === "playing") {
      if (audioRef.current) {
        audioRef.current.pause();
        setState("paused");
        return;
      }
      if (typeof window !== "undefined" && "speechSynthesis" in window) {
        window.speechSynthesis.pause();
        setState("paused");
      }
      return;
    }

    if (state === "paused") {
      if (audioRef.current) {
        audioRef.current
          .play()
          .then(() => setState("playing"))
          .catch(() => {
            setState("error");
            onError("Could not resume audio playback.");
          });
        return;
      }
      if (typeof window !== "undefined" && "speechSynthesis" in window) {
        window.speechSynthesis.resume();
        setState("playing");
      }
      return;
    }

    if (audioUrl) {
      playAudioUrl(audioUrl);
    } else {
      playWithSpeechSynthesis(text);
    }
  }

  function handleReplay() {
    if (isDisabled || !text) return;
    if (audioUrl) {
      playAudioUrl(audioUrl);
    } else {
      playWithSpeechSynthesis(text);
    }
  }

  const isActive = state === "playing" || state === "paused";
  const label =
    state === "loading"
      ? "Loading audio"
      : state === "playing"
        ? "Pause"
        : state === "paused"
          ? "Resume"
          : state === "ended"
            ? "Replay"
            : "Listen";

  return (
    <div className="inline-flex items-center gap-1.5">
      <button
        type="button"
        onClick={handlePrimaryAction}
        disabled={isDisabled || state === "loading"}
        aria-label={label === "Listen" ? "Play translated audio" : label}
        title={label}
        className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent disabled:cursor-not-allowed disabled:opacity-40 ${
          isActive
            ? "bg-accent-soft text-accent-text hover:bg-accent-soft"
            : "text-ink-secondary hover:bg-muted hover:text-ink"
        }`}
      >
        {state === "loading" ? (
          <Loader2 className="h-3.5 w-3.5 animate-spin" />
        ) : state === "playing" ? (
          <Pause className="h-3.5 w-3.5" />
        ) : state === "paused" ? (
          <Play className="h-3.5 w-3.5" />
        ) : state === "ended" ? (
          <RotateCcw className="h-3.5 w-3.5" />
        ) : (
          <Volume2 className="h-3.5 w-3.5" />
        )}
        <span>{label}</span>
      </button>

      {state === "paused" && (
        <button
          type="button"
          onClick={handleReplay}
          aria-label="Replay audio from start"
          title="Replay from start"
          className="inline-flex h-6 w-6 items-center justify-center rounded-md text-ink-tertiary transition-colors hover:bg-muted hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
        >
          <RotateCcw className="h-3 w-3" />
        </button>
      )}

      {(isActive || state === "ended") && audioUrl && (
        <div
          aria-hidden="true"
          className="hidden h-1 w-12 overflow-hidden rounded-full bg-muted sm:block"
        >
          <div
            className="h-full rounded-full bg-accent transition-[width] duration-150"
            style={{ width: `${progress}%` }}
          />
        </div>
      )}
    </div>
  );
}
