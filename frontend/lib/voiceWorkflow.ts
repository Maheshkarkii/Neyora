import type { LanguageCode } from "@/types";

export type VoiceWorkflowStage =
  | "ready"
  | "recording"
  | "transcribing"
  | "translating"
  | "speaking"
  | "completed"
  | "error";

export type WorkflowTtsResult =
  | "started"
  | "unavailable"
  | "error"
  | "skipped";

export interface VoiceWorkflowCallbacks {
  onStageChange: (stage: VoiceWorkflowStage) => void;
  onTranscript: (transcript: string) => void;
  onTranslation: (translatedText: string) => void;
}

export interface VoiceWorkflowDeps {
  transcribe: (
    audioBlob: Blob,
    sourceLang: LanguageCode,
    signal: AbortSignal
  ) => Promise<{ text: string }>;
  translate: (
    text: string,
    sourceLang: LanguageCode,
    targetLang: LanguageCode,
    signal: AbortSignal
  ) => Promise<{ translated_text: string }>;
  speak: (
    text: string,
    targetLang: LanguageCode,
    signal?: AbortSignal
  ) => Promise<{ status: WorkflowTtsResult; message?: string }>;
}

export interface VoiceWorkflowOutcome {
  stage: "completed" | "error" | "cancelled";
  transcript: string | null;
  translatedText: string | null;
  ttsResult: WorkflowTtsResult;
  errorMessage: string | null;
  warningMessage: string | null;
}

function isAbortError(error: unknown): boolean {
  return error instanceof Error && error.name === "AbortError";
}

function getErrorMessage(error: unknown, fallback: string): string {
  if (error instanceof Error && error.message.trim()) {
    return error.message.trim();
  }
  return fallback;
}

/**
 * Executes the sequential voice translation workflow:
 * audio -> Whisper STT -> IndicTrans2 translation -> optional browser TTS.
 * Preserves transcript and translation if a later step fails or voice is missing.
 */
export async function runVoiceTranslationPipeline(
  audioBlob: Blob,
  sourceLang: LanguageCode,
  targetLang: LanguageCode,
  signal: AbortSignal,
  isCurrent: () => boolean,
  callbacks: VoiceWorkflowCallbacks,
  deps: VoiceWorkflowDeps
): Promise<VoiceWorkflowOutcome> {
  if (signal.aborted || !isCurrent()) {
    return {
      stage: "cancelled",
      transcript: null,
      translatedText: null,
      ttsResult: "skipped",
      errorMessage: null,
      warningMessage: null,
    };
  }

  if (!audioBlob || audioBlob.size === 0) {
    callbacks.onStageChange("error");
    return {
      stage: "error",
      transcript: null,
      translatedText: null,
      ttsResult: "skipped",
      errorMessage: "No audio was captured. Please try speaking again.",
      warningMessage: null,
    };
  }

  // Step 1: Speech-to-text (Whisper)
  callbacks.onStageChange("transcribing");
  let transcript = "";
  try {
    const sttResult = await deps.transcribe(audioBlob, sourceLang, signal);
    if (signal.aborted || !isCurrent()) {
      return {
        stage: "cancelled",
        transcript: null,
        translatedText: null,
        ttsResult: "skipped",
        errorMessage: null,
        warningMessage: null,
      };
    }
    transcript = (sttResult.text || "").trim();
  } catch (error) {
    if (isAbortError(error) || signal.aborted || !isCurrent()) {
      return {
        stage: "cancelled",
        transcript: null,
        translatedText: null,
        ttsResult: "skipped",
        errorMessage: null,
        warningMessage: null,
      };
    }
    callbacks.onStageChange("error");
    return {
      stage: "error",
      transcript: null,
      translatedText: null,
      ttsResult: "skipped",
      errorMessage: getErrorMessage(
        error,
        "Speech transcription failed. Please try again."
      ),
      warningMessage: null,
    };
  }

  if (!transcript) {
    callbacks.onStageChange("error");
    return {
      stage: "error",
      transcript: null,
      translatedText: null,
      ttsResult: "skipped",
      errorMessage:
        "No speech was detected in the recording. Please try speaking clearly.",
      warningMessage: null,
    };
  }

  callbacks.onTranscript(transcript);

  // Step 2: Translation (IndicTrans2)
  callbacks.onStageChange("translating");
  let translatedText = "";
  try {
    const translateResult = await deps.translate(
      transcript,
      sourceLang,
      targetLang,
      signal
    );
    if (signal.aborted || !isCurrent()) {
      return {
        stage: "cancelled",
        transcript,
        translatedText: null,
        ttsResult: "skipped",
        errorMessage: null,
        warningMessage: null,
      };
    }
    translatedText = (translateResult.translated_text || "").trim();
  } catch (error) {
    if (isAbortError(error) || signal.aborted || !isCurrent()) {
      return {
        stage: "cancelled",
        transcript,
        translatedText: null,
        ttsResult: "skipped",
        errorMessage: null,
        warningMessage: null,
      };
    }
    callbacks.onStageChange("error");
    return {
      stage: "error",
      transcript,
      translatedText: null,
      ttsResult: "skipped",
      errorMessage: getErrorMessage(
        error,
        "Translation failed. Your transcript has been preserved so you can try again."
      ),
      warningMessage: null,
    };
  }

  if (!translatedText) {
    callbacks.onStageChange("error");
    return {
      stage: "error",
      transcript,
      translatedText: null,
      ttsResult: "skipped",
      errorMessage:
        "Translation returned empty output. Your transcript has been preserved.",
      warningMessage: null,
    };
  }

  callbacks.onTranslation(translatedText);

  // Step 3: Text-to-speech (optional native browser voice)
  if (signal.aborted || !isCurrent()) {
    return {
      stage: "cancelled",
      transcript,
      translatedText,
      ttsResult: "skipped",
      errorMessage: null,
      warningMessage: null,
    };
  }

  let ttsOutcome: { status: WorkflowTtsResult; message?: string };
  try {
    ttsOutcome = await deps.speak(translatedText, targetLang, signal);
  } catch (error) {
    ttsOutcome = {
      status: "error",
      message: getErrorMessage(
        error,
        "Could not start speech playback on this device."
      ),
    };
  }

  if (signal.aborted || !isCurrent()) {
    return {
      stage: "cancelled",
      transcript,
      translatedText,
      ttsResult: "skipped",
      errorMessage: null,
      warningMessage: null,
    };
  }

  if (ttsOutcome.status === "started") {
    callbacks.onStageChange("speaking");
    return {
      stage: "completed",
      transcript,
      translatedText,
      ttsResult: "started",
      errorMessage: null,
      warningMessage: null,
    };
  }

  callbacks.onStageChange("completed");
  return {
    stage: "completed",
    transcript,
    translatedText,
    ttsResult: ttsOutcome.status,
    errorMessage: null,
    warningMessage: ttsOutcome.message ?? null,
  };
}
