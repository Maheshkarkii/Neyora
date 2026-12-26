"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  clearAllHistory,
  deleteHistoryItem,
  fetchBackendHealth,
  fetchHistory,
  renameHistoryItem,
  synthesizeNepaliSpeech,
  transcribeAudio,
  translateText,
} from "@/lib/api";
import { getOppositeLanguage } from "@/lib/languages";
import {
  createSpeechController,
  stopBrowserSpeech,
  type SpeechController,
} from "@/lib/tts";
import {
  runVoiceTranslationPipeline,
  type VoiceWorkflowStage,
  type WorkflowTtsResult,
} from "@/lib/voiceWorkflow";
import type {
  HistoryItem,
  LanguageCode,
  SampleTranslationPreview,
} from "@/types";
import { Header } from "./Header";
import { LanguageSelector } from "./LanguageSelector";
import { Sidebar } from "./Sidebar";
import { TranslationInput } from "./TranslationInput";
import { TranslationOutput } from "./TranslationOutput";
import { VoiceWorkflowBar } from "./VoiceWorkflowBar";
import { WelcomeScreen } from "./WelcomeScreen";

export type BackendStatus = "checking" | "ready" | "unavailable" | "offline";

const PREFERRED_MIME_TYPES = [
  "audio/webm;codecs=opus",
  "audio/webm",
  "audio/ogg;codecs=opus",
  "audio/ogg",
  "audio/mp4",
];

function getSupportedMimeType(): string | undefined {
  if (
    typeof MediaRecorder === "undefined" ||
    typeof MediaRecorder.isTypeSupported !== "function"
  ) {
    return undefined;
  }
  return PREFERRED_MIME_TYPES.find((mime) =>
    MediaRecorder.isTypeSupported(mime)
  );
}

export function TranslatorWorkspace() {
  const [isSidebarOpen, setIsSidebarOpen] = useState(false);
  const [sourceLang, setSourceLang] = useState<LanguageCode>("en");
  const [targetLang, setTargetLang] = useState<LanguageCode>("ne");
  const [inputText, setInputText] = useState("");
  const [outputText, setOutputText] = useState<string | null>(null);
  const [alternatives, setAlternatives] = useState<string[]>([]);
  const [includeAlternatives, setIncludeAlternatives] = useState(false);
  const [isSamplePreview, setIsSamplePreview] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [backendStatus, setBackendStatus] = useState<BackendStatus>("checking");

  // Saved translation history state
  const [historyItems, setHistoryItems] = useState<HistoryItem[]>([]);
  const [activeHistoryId, setActiveHistoryId] = useState<number | null>(null);
  const [isHistoryLoading, setIsHistoryLoading] = useState(true);
  const [historyError, setHistoryError] = useState<string | null>(null);

  // Voice translation workflow state
  const [workflowStage, setWorkflowStage] =
    useState<VoiceWorkflowStage>("ready");
  const [workflowElapsed, setWorkflowElapsed] = useState(0);
  const [workflowError, setWorkflowError] = useState<string | null>(null);
  const [workflowWarning, setWorkflowWarning] = useState<string | null>(null);

  const abortControllerRef = useRef<AbortController | null>(null);
  const requestIdRef = useRef(0);

  const workflowAbortRef = useRef<AbortController | null>(null);
  const workflowRunIdRef = useRef(0);
  const isRequestingMicRef = useRef(false);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const timerRef = useRef<number | null>(null);
  const stopIntentRef = useRef<"process" | "cancel">("cancel");
  const speechControllerRef = useRef<SpeechController | null>(null);
  const workflowAudioRef = useRef<HTMLAudioElement | null>(null);
  const workflowAudioUrlRef = useRef<string | null>(null);
  const ttsResolverRef = useRef<
    ((result: { status: WorkflowTtsResult; message?: string }) => void) | null
  >(null);

  const stopWorkflowTimer = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const releaseWorkflowStream = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    mediaRecorderRef.current = null;
  }, []);

  const resolvePendingTts = useCallback(
    (result: { status: WorkflowTtsResult; message?: string }) => {
      if (ttsResolverRef.current) {
        const resolve = ttsResolverRef.current;
        ttsResolverRef.current = null;
        resolve(result);
      }
    },
    []
  );

  const cancelActiveRequest = useCallback(() => {
    requestIdRef.current += 1;
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
  }, []);

  const stopAllSpeech = useCallback(() => {
    resolvePendingTts({ status: "skipped" });
    if (workflowAudioRef.current) {
      workflowAudioRef.current.pause();
      workflowAudioRef.current.onended = null;
      workflowAudioRef.current.onerror = null;
      workflowAudioRef.current.src = "";
      workflowAudioRef.current = null;
    }
    if (workflowAudioUrlRef.current) {
      URL.revokeObjectURL(workflowAudioUrlRef.current);
      workflowAudioUrlRef.current = null;
    }
    speechControllerRef.current?.stop();
    stopBrowserSpeech();
  }, [resolvePendingTts]);

  const cancelWorkflow = useCallback(
    (nextStage: VoiceWorkflowStage = "ready") => {
      workflowRunIdRef.current += 1;
      stopIntentRef.current = "cancel";
      stopWorkflowTimer();

      if (workflowAbortRef.current) {
        workflowAbortRef.current.abort();
        workflowAbortRef.current = null;
      }

      if (
        mediaRecorderRef.current &&
        mediaRecorderRef.current.state !== "inactive"
      ) {
        mediaRecorderRef.current.stop();
      } else {
        chunksRef.current = [];
        releaseWorkflowStream();
      }

      stopAllSpeech();
      setWorkflowElapsed(0);
      setWorkflowError(null);
      setWorkflowWarning(null);
      setWorkflowStage(nextStage);
    },
    [releaseWorkflowStream, stopAllSpeech, stopWorkflowTimer]
  );

  useEffect(() => {
    const controller = createSpeechController({
      onStatusChange: (status) => {
        if (status === "speaking") {
          resolvePendingTts({ status: "started" });
        } else if (status === "finished" || status === "ready") {
          setWorkflowStage((current) =>
            current === "speaking" ? "completed" : current
          );
        }
      },
      onError: (message) => {
        if (!message) return;
        const isMissing = /unavailable/i.test(message);
        resolvePendingTts({
          status: isMissing ? "unavailable" : "error",
          message,
        });
      },
    });
    speechControllerRef.current = controller;

    return () => {
      resolvePendingTts({ status: "skipped" });
      controller.dispose();
      speechControllerRef.current = null;
    };
  }, [resolvePendingTts]);

  const loadHistory = useCallback(async (signal?: AbortSignal) => {
    setIsHistoryLoading(true);
    setHistoryError(null);
    try {
      const data = await fetchHistory({ signal });
      setHistoryItems(data.items);
    } catch (error) {
      if (error instanceof Error && error.name === "AbortError") return;
      setHistoryError(
        error instanceof ApiError
          ? error.message
          : "Could not load saved history."
      );
    } finally {
      if (!signal?.aborted) {
        setIsHistoryLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    fetchBackendHealth({ signal: controller.signal })
      .then((health) => {
        const bothAvailable =
          health.models["en-indic"].available &&
          health.models["indic-en"].available;
        setBackendStatus(bothAvailable ? "ready" : "unavailable");
      })
      .catch((error) => {
        if (error instanceof Error && error.name === "AbortError") return;
        setBackendStatus("offline");
      });

    fetchHistory({ signal: controller.signal })
      .then((data) => {
        setHistoryItems(data.items);
        setHistoryError(null);
      })
      .catch((error) => {
        if (error instanceof Error && error.name === "AbortError") return;
        setHistoryError(
          error instanceof ApiError
            ? error.message
            : "Could not load saved history."
        );
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setIsHistoryLoading(false);
        }
      });

    return () => {
      controller.abort();
    };
  }, []);

  useEffect(() => {
    return () => {
      cancelActiveRequest();
      workflowRunIdRef.current += 1;
      isRequestingMicRef.current = false;
      stopIntentRef.current = "cancel";
      stopWorkflowTimer();
      workflowAbortRef.current?.abort();
      if (
        mediaRecorderRef.current &&
        mediaRecorderRef.current.state !== "inactive"
      ) {
        mediaRecorderRef.current.stop();
      }
      releaseWorkflowStream();
      stopAllSpeech();
    };
  }, [cancelActiveRequest, releaseWorkflowStream, stopAllSpeech, stopWorkflowTimer]);

  useEffect(() => {
    if (!isSidebarOpen) return;
    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        setIsSidebarOpen(false);
      }
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [isSidebarOpen]);

  const isWorkflowBusy =
    workflowStage === "recording" ||
    workflowStage === "transcribing" ||
    workflowStage === "translating";

  function handleSourceChange(nextSource: LanguageCode) {
    cancelWorkflow("ready");
    cancelActiveRequest();
    setIsLoading(false);
    setActiveHistoryId(null);
    setSourceLang(nextSource);
    setTargetLang(getOppositeLanguage(nextSource));
    setErrorMessage(null);
    if (isSamplePreview || outputText !== null) {
      setOutputText(null);
      setAlternatives([]);
      setIsSamplePreview(false);
    }
  }

  function handleTargetChange(nextTarget: LanguageCode) {
    cancelWorkflow("ready");
    cancelActiveRequest();
    setIsLoading(false);
    setActiveHistoryId(null);
    setTargetLang(nextTarget);
    setSourceLang(getOppositeLanguage(nextTarget));
    setErrorMessage(null);
    if (isSamplePreview || outputText !== null) {
      setOutputText(null);
      setAlternatives([]);
      setIsSamplePreview(false);
    }
  }

  function handleSwap() {
    cancelWorkflow("ready");
    cancelActiveRequest();
    setIsLoading(false);
    setActiveHistoryId(null);
    setSourceLang(targetLang);
    setTargetLang(sourceLang);
    setErrorMessage(null);
    setAlternatives([]);

    if (outputText !== null) {
      setInputText(outputText);
      setOutputText(inputText.trim() ? inputText : null);
    }
  }

  function handleInputChange(nextValue: string) {
    stopAllSpeech();
    if (workflowStage === "speaking") {
      setWorkflowStage("completed");
    }
    setInputText(nextValue);
    setErrorMessage(null);
    if (isSamplePreview) {
      setOutputText(null);
      setAlternatives([]);
      setIsSamplePreview(false);
    }
  }

  function handleClear() {
    cancelWorkflow("ready");
    cancelActiveRequest();
    setIsLoading(false);
    setActiveHistoryId(null);
    setInputText("");
    setOutputText(null);
    setAlternatives([]);
    setIsSamplePreview(false);
    setErrorMessage(null);
  }

  function handleSelectHistory(item: HistoryItem) {
    cancelWorkflow("ready");
    cancelActiveRequest();
    setIsLoading(false);
    setActiveHistoryId(item.id);
    setSourceLang(item.source_language);
    setTargetLang(item.target_language);
    setInputText(item.source_text);
    setOutputText(item.translated_text);
    setAlternatives([]);
    setIsSamplePreview(false);
    setErrorMessage(null);
  }

  async function handleRenameHistory(itemId: number, title: string) {
    const updated = await renameHistoryItem(itemId, title);
    setHistoryItems((prev) =>
      prev.map((item) => (item.id === itemId ? updated : item))
    );
  }

  async function handleDeleteHistory(itemId: number) {
    await deleteHistoryItem(itemId);
    setHistoryItems((prev) => prev.filter((item) => item.id !== itemId));
    if (activeHistoryId === itemId) {
      setActiveHistoryId(null);
    }
  }

  async function handleClearHistory() {
    await clearAllHistory();
    setHistoryItems([]);
    setActiveHistoryId(null);
  }

  function handleNewTranslation() {
    handleClear();
    setSourceLang("en");
    setTargetLang("ne");
  }

  function handleLoadSample(sample: SampleTranslationPreview) {
    cancelWorkflow("ready");
    cancelActiveRequest();
    setIsLoading(false);
    setActiveHistoryId(null);
    setSourceLang(sample.sourceLang);
    setTargetLang(sample.targetLang);
    setInputText(sample.sourceText);
    setOutputText(sample.sampleOutput);
    setAlternatives([]);
    setIsSamplePreview(true);
    setErrorMessage(null);
  }

  async function speakForWorkflow(
    text: string,
    lang: LanguageCode,
    signal?: AbortSignal
  ): Promise<{ status: WorkflowTtsResult; message?: string }> {
    if (signal?.aborted) {
      return { status: "skipped" };
    }

    // Use local offline Piper TTS for Nepali speech output.
    if (lang === "ne") {
      stopAllSpeech();
      try {
        const wavBlob = await synthesizeNepaliSpeech(text, { signal });
        if (signal?.aborted) {
          return { status: "skipped" };
        }
        const objectUrl = URL.createObjectURL(wavBlob);
        workflowAudioUrlRef.current = objectUrl;
        const audio = new Audio(objectUrl);
        workflowAudioRef.current = audio;

        audio.onended = () => {
          if (workflowAudioRef.current !== audio) return;
          if (workflowAudioUrlRef.current) {
            URL.revokeObjectURL(workflowAudioUrlRef.current);
            workflowAudioUrlRef.current = null;
          }
          workflowAudioRef.current = null;
          setWorkflowStage((current) =>
            current === "speaking" ? "completed" : current
          );
        };

        audio.onerror = () => {
          if (workflowAudioRef.current !== audio) return;
          stopAllSpeech();
          setWorkflowStage((current) =>
            current === "speaking" ? "completed" : current
          );
        };

        await audio.play();
        if (signal?.aborted || workflowAudioRef.current !== audio) {
          stopAllSpeech();
          return { status: "skipped" };
        }
        return { status: "started" };
      } catch (error) {
        stopAllSpeech();
        if (error instanceof Error && error.name === "AbortError") {
          return { status: "skipped" };
        }
        if (error instanceof ApiError) {
          return {
            status: error.kind === "unavailable" ? "unavailable" : "error",
            message: error.message,
          };
        }
        return {
          status: "error",
          message: "Could not start Nepali speech playback automatically.",
        };
      }
    }

    // Preserve native browser Web Speech API for English speech output.
    const controller = speechControllerRef.current;
    if (!controller) {
      return {
        status: "error",
        message: "Speech synthesis is not supported in this browser.",
      };
    }

    return new Promise((resolve) => {
      resolvePendingTts({ status: "skipped" });
      const timeout = window.setTimeout(() => {
        if (ttsResolverRef.current) {
          resolvePendingTts({
            status: "unavailable",
            message:
              "English speech is unavailable on this device because no English (en-US) voice is installed in your browser.",
          });
        }
      }, 900);

      ttsResolverRef.current = (result) => {
        window.clearTimeout(timeout);
        resolve(result);
      };

      controller.play(text, lang);
    });
  }

  async function handleStartVoiceWorkflow() {
    if (isWorkflowBusy || isLoading || isRequestingMicRef.current) return;

    cancelActiveRequest();
    stopAllSpeech();
    setErrorMessage(null);
    setWorkflowError(null);
    setWorkflowWarning(null);

    if (
      typeof window === "undefined" ||
      !navigator.mediaDevices?.getUserMedia ||
      typeof MediaRecorder === "undefined"
    ) {
      setWorkflowError(
        "Microphone recording is not supported in this browser or context."
      );
      setWorkflowStage("error");
      return;
    }

    const runId = workflowRunIdRef.current + 1;
    workflowRunIdRef.current = runId;
    isRequestingMicRef.current = true;
    const capturedSource = sourceLang;
    const capturedTarget = targetLang;

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (workflowRunIdRef.current !== runId) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }

      isRequestingMicRef.current = false;
      streamRef.current = stream;
      const mimeType = getSupportedMimeType();
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);

      mediaRecorderRef.current = recorder;
      chunksRef.current = [];
      stopIntentRef.current = "process";
      setWorkflowElapsed(0);

      recorder.ondataavailable = (event: BlobEvent) => {
        if (event.data && event.data.size > 0) {
          chunksRef.current.push(event.data);
        }
      };

      recorder.onerror = () => {
        stopWorkflowTimer();
        releaseWorkflowStream();
        chunksRef.current = [];
        if (workflowRunIdRef.current !== runId) return;
        setWorkflowElapsed(0);
        setWorkflowError("Could not capture audio. Please try again.");
        setWorkflowStage("error");
      };

      recorder.onstop = () => {
        const intent = stopIntentRef.current;
        const recordedMimeType = recorder.mimeType || mimeType || "audio/webm";
        const chunks = chunksRef.current;
        chunksRef.current = [];

        stopWorkflowTimer();
        releaseWorkflowStream();
        setWorkflowElapsed(0);

        if (intent === "cancel" || workflowRunIdRef.current !== runId) {
          return;
        }

        const audioBlob = new Blob(chunks, { type: recordedMimeType });
        const abortController = new AbortController();
        workflowAbortRef.current = abortController;

        void runVoiceTranslationPipeline(
          audioBlob,
          capturedSource,
          capturedTarget,
          abortController.signal,
          () => workflowRunIdRef.current === runId,
          {
            onStageChange: (stage) => {
              if (workflowRunIdRef.current === runId) {
                setWorkflowStage(stage);
              }
            },
            onTranscript: (transcript) => {
              if (workflowRunIdRef.current === runId) {
                setActiveHistoryId(null);
                setInputText(transcript);
                setAlternatives([]);
                setIsSamplePreview(false);
                setOutputText(null);
              }
            },
            onTranslation: (translatedText) => {
              if (workflowRunIdRef.current === runId) {
                setActiveHistoryId(null);
                setOutputText(translatedText);
                setAlternatives([]);
                setIsSamplePreview(false);
                setBackendStatus("ready");
                void loadHistory();
              }
            },
          },
          {
            transcribe: (blob, lang, signal) =>
              transcribeAudio(blob, lang, { signal }),
            translate: (text, src, tgt, signal) =>
              translateText(text, src, tgt, { signal }),
            speak: speakForWorkflow,
          }
        ).then((outcome) => {
          if (workflowRunIdRef.current !== runId) return;
          workflowAbortRef.current = null;

          if (outcome.stage === "error") {
            setWorkflowError(outcome.errorMessage);
            setWorkflowWarning(null);
          } else if (outcome.stage === "completed") {
            setWorkflowError(null);
            setWorkflowWarning(outcome.warningMessage);
          }
        });
      };

      recorder.start();
      setWorkflowStage("recording");

      timerRef.current = window.setInterval(() => {
        setWorkflowElapsed((prev) => prev + 1);
      }, 1000);
    } catch (error) {
      isRequestingMicRef.current = false;
      stopWorkflowTimer();
      releaseWorkflowStream();
      if (workflowRunIdRef.current !== runId) return;

      if (
        error instanceof DOMException &&
        (error.name === "NotAllowedError" ||
          error.name === "PermissionDeniedError")
      ) {
        setWorkflowError(
          "Microphone access was denied. Allow microphone permission to start voice translation."
        );
      } else if (
        error instanceof DOMException &&
        error.name === "NotFoundError"
      ) {
        setWorkflowError("No microphone device was detected.");
      } else {
        setWorkflowError("Unable to start voice recording.");
      }
      setWorkflowStage("error");
    }
  }

  function handleStopVoiceRecording() {
    if (
      mediaRecorderRef.current &&
      mediaRecorderRef.current.state !== "inactive"
    ) {
      stopIntentRef.current = "process";
      mediaRecorderRef.current.stop();
    }
  }

  function handleStopVoicePlayback() {
    stopAllSpeech();
    setWorkflowStage("completed");
  }

  async function handleTranslate() {
    if (isLoading || isWorkflowBusy) return;

    if (inputText.trim().length === 0) {
      setErrorMessage("Please enter text before translating.");
      return;
    }

    stopAllSpeech();
    cancelActiveRequest();
    if (workflowStage === "speaking") {
      setWorkflowStage("completed");
    }

    const requestId = requestIdRef.current;
    const controller = new AbortController();
    abortControllerRef.current = controller;

    setIsLoading(true);
    setOutputText(null);
    setAlternatives([]);
    setIsSamplePreview(false);
    setErrorMessage(null);

    try {
      const result = await translateText(inputText, sourceLang, targetLang, {
        signal: controller.signal,
        includeAlternatives,
      });

      if (requestId !== requestIdRef.current) return;

      setOutputText(result.translated_text);
      setAlternatives(result.alternatives ?? []);
      setIsSamplePreview(false);
      setBackendStatus("ready");
      setActiveHistoryId(null);
      void loadHistory();
    } catch (error) {
      if (error instanceof Error && error.name === "AbortError") return;
      if (requestId !== requestIdRef.current) return;

      if (error instanceof ApiError) {
        if (error.kind === "network") {
          setBackendStatus("offline");
        } else if (error.kind === "unavailable") {
          setBackendStatus("unavailable");
        }
        setErrorMessage(error.message);
      } else {
        setErrorMessage("An unexpected error occurred during translation.");
      }
    } finally {
      if (requestId === requestIdRef.current) {
        abortControllerRef.current = null;
        setIsLoading(false);
      }
    }
  }

  return (
    <div className="flex min-h-dvh bg-canvas text-ink">
      <a
        href="#main-translator"
        className="sr-only focus:not-sr-only focus:fixed focus:left-3 focus:top-3 focus:z-50 focus:rounded-lg focus:bg-accent focus:px-3 focus:py-2 focus:text-xs focus:font-medium focus:text-white focus:outline-none"
      >
        Skip to translator
      </a>

      <Sidebar
        isOpen={isSidebarOpen}
        onClose={() => setIsSidebarOpen(false)}
        onNewTranslation={handleNewTranslation}
        backendStatus={backendStatus}
        historyItems={historyItems}
        activeHistoryId={activeHistoryId}
        isHistoryLoading={isHistoryLoading}
        historyError={historyError}
        onSelectHistory={handleSelectHistory}
        onRenameHistory={handleRenameHistory}
        onDeleteHistory={handleDeleteHistory}
        onClearHistory={handleClearHistory}
        onRetryHistory={() => void loadHistory()}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        <Header
          sourceLang={sourceLang}
          targetLang={targetLang}
          isSidebarOpen={isSidebarOpen}
          onOpenSidebar={() => setIsSidebarOpen(true)}
        />

        <main
          id="main-translator"
          className="flex flex-1 flex-col px-4 py-5 sm:px-6 lg:px-10 lg:py-6"
        >
          <div className="mx-auto flex w-full max-w-5xl flex-1 flex-col justify-center">
            <WelcomeScreen onLoadSample={handleLoadSample} />

            <div className="space-y-4">
              <LanguageSelector
                sourceLang={sourceLang}
                targetLang={targetLang}
                onSourceChange={handleSourceChange}
                onTargetChange={handleTargetChange}
                onSwap={handleSwap}
                disabled={isLoading || isWorkflowBusy}
              />

              <VoiceWorkflowBar
                stage={workflowStage}
                sourceLang={sourceLang}
                targetLang={targetLang}
                elapsedSeconds={workflowElapsed}
                errorMessage={workflowError}
                warningMessage={workflowWarning}
                disabled={isLoading}
                onStart={() => void handleStartVoiceWorkflow()}
                onStopRecording={handleStopVoiceRecording}
                onCancel={() => cancelWorkflow("ready")}
                onStopPlayback={handleStopVoicePlayback}
                onTryAgain={() => void handleStartVoiceWorkflow()}
                onDismiss={() => {
                  setWorkflowError(null);
                  setWorkflowWarning(null);
                  setWorkflowStage("ready");
                }}
              />

              <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                <TranslationInput
                  value={inputText}
                  sourceLang={sourceLang}
                  isLoading={isLoading}
                  workflowBusy={isWorkflowBusy}
                  includeAlternatives={includeAlternatives}
                  onIncludeAlternativesChange={setIncludeAlternatives}
                  onApplyDetectedSource={handleSourceChange}
                  onChange={handleInputChange}
                  onClear={handleClear}
                  onTranslate={handleTranslate}
                />

                <TranslationOutput
                  sourceLang={sourceLang}
                  targetLang={targetLang}
                  outputText={outputText}
                  alternatives={alternatives}
                  isSamplePreview={isSamplePreview}
                  isLoading={isLoading || workflowStage === "translating"}
                  errorMessage={errorMessage}
                />
              </div>
            </div>
          </div>
        </main>
      </div>
    </div>
  );
}
