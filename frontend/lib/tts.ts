import type { LanguageCode } from "@/types";

export type TtsStatus = "ready" | "speaking" | "paused" | "finished" | "error";

export const TTS_LOCALES: Record<LanguageCode, string> = {
  en: "en-US",
  ne: "ne-NP",
};

export const TTS_LANGUAGE_NAMES: Record<LanguageCode, string> = {
  en: "English",
  ne: "Nepali",
};

export interface VoiceLike {
  name: string;
  lang: string;
  localService?: boolean;
  default?: boolean;
}

export interface UtteranceLike {
  text: string;
  lang: string;
  voice: VoiceLike | null;
  onstart: (() => void) | null;
  onend: (() => void) | null;
  onerror: ((event: { error?: string }) => void) | null;
  onpause: (() => void) | null;
  onresume: (() => void) | null;
}

export interface SpeechSynthesisLike {
  getVoices: () => VoiceLike[];
  speak: (utterance: UtteranceLike) => void;
  pause: () => void;
  resume: () => void;
  cancel: () => void;
  addEventListener?: (type: string, listener: () => void) => void;
  removeEventListener?: (type: string, listener: () => void) => void;
  onvoiceschanged?: (() => void) | null;
}

export interface SpeechEnvironment {
  speechSynthesis?: SpeechSynthesisLike;
  createUtterance?: (text: string) => UtteranceLike;
}

export function getBrowserSpeechEnvironment(): SpeechEnvironment {
  if (typeof window === "undefined") {
    return {};
  }
  const hasSynth = "speechSynthesis" in window && !!window.speechSynthesis;
  const hasUtterance = typeof SpeechSynthesisUtterance !== "undefined";

  return {
    speechSynthesis: hasSynth
      ? (window.speechSynthesis as unknown as SpeechSynthesisLike)
      : undefined,
    createUtterance: hasUtterance
      ? (text: string) =>
          new SpeechSynthesisUtterance(text) as unknown as UtteranceLike
      : undefined,
  };
}

export function isSpeechSynthesisSupported(
  env: SpeechEnvironment = getBrowserSpeechEnvironment()
): boolean {
  return Boolean(env.speechSynthesis && env.createUtterance);
}

/**
 * Strictly match a voice for the requested target language.
 * Never falls back to an unrelated language (e.g. Hindi or English for Nepali).
 */
export function selectVoiceForLanguage(
  voices: readonly VoiceLike[],
  targetLang: LanguageCode
): VoiceLike | null {
  if (!voices || voices.length === 0) return null;

  const preferredLocale = TTS_LOCALES[targetLang].toLowerCase();
  const langPrefix = targetLang.toLowerCase();

  const candidates = voices.filter((voice) => {
    const normalized = (voice.lang || "").replace("_", "-").toLowerCase();
    return normalized === langPrefix || normalized.startsWith(`${langPrefix}-`);
  });

  if (candidates.length === 0) {
    return null;
  }

  candidates.sort((a, b) => {
    const aNorm = a.lang.replace("_", "-").toLowerCase();
    const bNorm = b.lang.replace("_", "-").toLowerCase();

    const aExact = aNorm === preferredLocale ? 1 : 0;
    const bExact = bNorm === preferredLocale ? 1 : 0;
    if (aExact !== bExact) return bExact - aExact;

    const aLocal = a.localService ? 1 : 0;
    const bLocal = b.localService ? 1 : 0;
    if (aLocal !== bLocal) return bLocal - aLocal;

    return 0;
  });

  return candidates[0];
}

export function getMissingVoiceMessage(targetLang: LanguageCode): string {
  if (targetLang === "ne") {
    return "Nepali speech is unavailable on this device because no Nepali (ne-NP) voice is installed in your browser.";
  }
  return "English speech is unavailable on this device because no English (en-US) voice is installed in your browser.";
}

export function getUnsupportedSpeechMessage(): string {
  return "Speech synthesis is not supported in this browser.";
}

export function stopBrowserSpeech(
  env: SpeechEnvironment = getBrowserSpeechEnvironment()
): void {
  try {
    env.speechSynthesis?.cancel();
  } catch {
    // Ignore cancellation failures from detached browser contexts.
  }
}

export interface SpeechControllerCallbacks {
  onStatusChange: (status: TtsStatus) => void;
  onError: (message: string | null) => void;
}

export interface SpeechController {
  play: (text: string, targetLang: LanguageCode) => void;
  pause: () => void;
  resume: () => void;
  stop: () => void;
  dispose: () => void;
  getStatus: () => TtsStatus;
}

export function createSpeechController(
  callbacks: SpeechControllerCallbacks,
  env: SpeechEnvironment = getBrowserSpeechEnvironment()
): SpeechController {
  let status: TtsStatus = "ready";
  let activeUtterance: UtteranceLike | null = null;
  let pendingPlay: { text: string; targetLang: LanguageCode } | null = null;
  let voicesWaitTimer: ReturnType<typeof setTimeout> | null = null;
  let disposed = false;

  const setStatus = (next: TtsStatus) => {
    status = next;
    callbacks.onStatusChange(next);
  };

  const clearWaitTimer = () => {
    if (voicesWaitTimer !== null) {
      clearTimeout(voicesWaitTimer);
      voicesWaitTimer = null;
    }
  };

  const clearUtteranceHandlers = (utterance: UtteranceLike | null) => {
    if (!utterance) return;
    utterance.onstart = null;
    utterance.onend = null;
    utterance.onerror = null;
    utterance.onpause = null;
    utterance.onresume = null;
  };

  const cancelCurrent = () => {
    clearWaitTimer();
    pendingPlay = null;
    clearUtteranceHandlers(activeUtterance);
    activeUtterance = null;
    stopBrowserSpeech(env);
  };

  const speakWithResolvedVoice = (
    text: string,
    targetLang: LanguageCode,
    voice: VoiceLike | null
  ) => {
    const synth = env.speechSynthesis;
    const createUtterance = env.createUtterance;
    if (!synth || !createUtterance) {
      callbacks.onError(getUnsupportedSpeechMessage());
      setStatus("error");
      return;
    }

    if (!voice) {
      callbacks.onError(getMissingVoiceMessage(targetLang));
      setStatus("error");
      return;
    }

    // Always cancel any active utterance first to prevent overlap.
    if (activeUtterance) {
      cancelCurrent();
    }
    callbacks.onError(null);

    const utterance = createUtterance(text);
    utterance.lang = voice.lang || TTS_LOCALES[targetLang];
    utterance.voice = voice;
    activeUtterance = utterance;

    utterance.onstart = () => {
      if (disposed || activeUtterance !== utterance) return;
      setStatus("speaking");
    };

    utterance.onpause = () => {
      if (disposed || activeUtterance !== utterance) return;
      setStatus("paused");
    };

    utterance.onresume = () => {
      if (disposed || activeUtterance !== utterance) return;
      setStatus("speaking");
    };

    utterance.onend = () => {
      if (disposed || activeUtterance !== utterance) return;
      clearUtteranceHandlers(utterance);
      activeUtterance = null;
      setStatus("finished");
    };

    utterance.onerror = (event) => {
      if (disposed || activeUtterance !== utterance) return;
      clearUtteranceHandlers(utterance);
      activeUtterance = null;

      // Intentional cancel/interrupt calls should return quietly to ready.
      if (event?.error === "canceled" || event?.error === "interrupted") {
        setStatus("ready");
        return;
      }

      const langName = TTS_LANGUAGE_NAMES[targetLang];
      callbacks.onError(`Unable to play ${langName} audio in this browser.`);
      setStatus("error");
    };

    try {
      synth.speak(utterance);
      // Reflect speaking state immediately in browsers where onstart is delayed.
      if (activeUtterance === utterance && status !== "speaking") {
        setStatus("speaking");
      }
    } catch {
      clearUtteranceHandlers(utterance);
      activeUtterance = null;
      callbacks.onError("Unable to start speech playback in this browser.");
      setStatus("error");
    }
  };

  const handleVoicesChanged = () => {
    if (disposed || !pendingPlay || !env.speechSynthesis) return;
    const voices = env.speechSynthesis.getVoices();
    if (voices.length === 0) return;

    const { text, targetLang } = pendingPlay;
    pendingPlay = null;
    clearWaitTimer();

    const voice = selectVoiceForLanguage(voices, targetLang);
    speakWithResolvedVoice(text, targetLang, voice);
  };

  if (env.speechSynthesis) {
    if (typeof env.speechSynthesis.addEventListener === "function") {
      env.speechSynthesis.addEventListener("voiceschanged", handleVoicesChanged);
    } else {
      env.speechSynthesis.onvoiceschanged = handleVoicesChanged;
    }
  }

  return {
    play(rawText: string, targetLang: LanguageCode) {
      if (disposed) return;
      const text = rawText.trim();
      if (!text) return;

      const synth = env.speechSynthesis;
      if (!synth || !env.createUtterance) {
        callbacks.onError(getUnsupportedSpeechMessage());
        setStatus("error");
        return;
      }

      cancelCurrent();
      callbacks.onError(null);

      const voices = synth.getVoices();
      if (voices.length > 0) {
        const voice = selectVoiceForLanguage(voices, targetLang);
        speakWithResolvedVoice(text, targetLang, voice);
        return;
      }

      // Voices may load asynchronously after page load.
      pendingPlay = { text, targetLang };
      voicesWaitTimer = setTimeout(() => {
        if (disposed || !pendingPlay) return;
        const retryVoices = synth.getVoices();
        const request = pendingPlay;
        pendingPlay = null;
        voicesWaitTimer = null;
        const voice = selectVoiceForLanguage(retryVoices, request.targetLang);
        speakWithResolvedVoice(request.text, request.targetLang, voice);
      }, 600);
    },

    pause() {
      if (disposed || !env.speechSynthesis || status !== "speaking") return;
      try {
        env.speechSynthesis.pause();
        setStatus("paused");
      } catch {
        callbacks.onError("Could not pause speech playback.");
        setStatus("error");
      }
    },

    resume() {
      if (disposed || !env.speechSynthesis || status !== "paused") return;
      try {
        env.speechSynthesis.resume();
        setStatus("speaking");
      } catch {
        callbacks.onError("Could not resume speech playback.");
        setStatus("error");
      }
    },

    stop() {
      if (disposed) return;
      cancelCurrent();
      callbacks.onError(null);
      setStatus("ready");
    },

    dispose() {
      disposed = true;
      cancelCurrent();
      if (env.speechSynthesis) {
        if (typeof env.speechSynthesis.removeEventListener === "function") {
          env.speechSynthesis.removeEventListener(
            "voiceschanged",
            handleVoicesChanged
          );
        } else if (env.speechSynthesis.onvoiceschanged === handleVoicesChanged) {
          env.speechSynthesis.onvoiceschanged = null;
        }
      }
    },

    getStatus() {
      return status;
    },
  };
}
