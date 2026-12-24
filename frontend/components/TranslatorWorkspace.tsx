"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, fetchBackendHealth, translateText } from "@/lib/api";
import { getOppositeLanguage } from "@/lib/languages";
import type { LanguageCode, SampleTranslationPreview } from "@/types";
import { Header } from "./Header";
import { LanguageSelector } from "./LanguageSelector";
import { Sidebar } from "./Sidebar";
import { TranslationInput } from "./TranslationInput";
import { TranslationOutput } from "./TranslationOutput";
import { WelcomeScreen } from "./WelcomeScreen";

export type BackendStatus = "checking" | "ready" | "unavailable" | "offline";

export function TranslatorWorkspace() {
  const [isSidebarOpen, setIsSidebarOpen] = useState(false);
  const [sourceLang, setSourceLang] = useState<LanguageCode>("en");
  const [targetLang, setTargetLang] = useState<LanguageCode>("ne");
  const [inputText, setInputText] = useState("");
  const [outputText, setOutputText] = useState<string | null>(null);
  const [isSamplePreview, setIsSamplePreview] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [backendStatus, setBackendStatus] = useState<BackendStatus>("checking");

  const abortControllerRef = useRef<AbortController | null>(null);
  const requestIdRef = useRef(0);

  const cancelActiveRequest = useCallback(() => {
    requestIdRef.current += 1;
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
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

    return () => {
      controller.abort();
    };
  }, []);

  useEffect(() => {
    return () => cancelActiveRequest();
  }, [cancelActiveRequest]);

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

  function handleSourceChange(nextSource: LanguageCode) {
    setSourceLang(nextSource);
    setTargetLang(getOppositeLanguage(nextSource));
    setErrorMessage(null);
    if (isSamplePreview || outputText !== null) {
      setOutputText(null);
      setIsSamplePreview(false);
    }
  }

  function handleTargetChange(nextTarget: LanguageCode) {
    setTargetLang(nextTarget);
    setSourceLang(getOppositeLanguage(nextTarget));
    setErrorMessage(null);
    if (isSamplePreview || outputText !== null) {
      setOutputText(null);
      setIsSamplePreview(false);
    }
  }

  function handleSwap() {
    setSourceLang(targetLang);
    setTargetLang(sourceLang);
    setErrorMessage(null);

    if (outputText !== null) {
      setInputText(outputText);
      setOutputText(inputText.trim() ? inputText : null);
    }
  }

  function handleInputChange(nextValue: string) {
    setInputText(nextValue);
    setErrorMessage(null);
    if (isSamplePreview) {
      setOutputText(null);
      setIsSamplePreview(false);
    }
  }

  function handleClear() {
    cancelActiveRequest();
    setIsLoading(false);
    setInputText("");
    setOutputText(null);
    setIsSamplePreview(false);
    setErrorMessage(null);
  }

  function handleNewTranslation() {
    handleClear();
    setSourceLang("en");
    setTargetLang("ne");
  }

  function handleLoadSample(sample: SampleTranslationPreview) {
    cancelActiveRequest();
    setIsLoading(false);
    setSourceLang(sample.sourceLang);
    setTargetLang(sample.targetLang);
    setInputText(sample.sourceText);
    setOutputText(sample.sampleOutput);
    setIsSamplePreview(true);
    setErrorMessage(null);
  }

  async function handleTranslate() {
    if (isLoading) return;

    if (inputText.trim().length === 0) {
      setErrorMessage("Please enter text before translating.");
      return;
    }

    cancelActiveRequest();
    const requestId = requestIdRef.current;
    const controller = new AbortController();
    abortControllerRef.current = controller;

    setIsLoading(true);
    setOutputText(null);
    setIsSamplePreview(false);
    setErrorMessage(null);

    try {
      const result = await translateText(inputText, sourceLang, targetLang, {
        signal: controller.signal,
      });

      // Ignore stale responses if a newer request or reset occurred.
      if (requestId !== requestIdRef.current) return;

      setOutputText(result.translated_text);
      setIsSamplePreview(false);
      setBackendStatus("ready");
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
      <Sidebar
        isOpen={isSidebarOpen}
        onClose={() => setIsSidebarOpen(false)}
        onNewTranslation={handleNewTranslation}
        backendStatus={backendStatus}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        <Header
          sourceLang={sourceLang}
          targetLang={targetLang}
          onOpenSidebar={() => setIsSidebarOpen(true)}
        />

        <main className="flex flex-1 flex-col px-4 py-6 sm:px-6 lg:px-10 lg:py-8">
          <div className="mx-auto flex w-full max-w-5xl flex-1 flex-col justify-center">
            <WelcomeScreen onLoadSample={handleLoadSample} />

            <div className="space-y-4">
              <LanguageSelector
                sourceLang={sourceLang}
                targetLang={targetLang}
                onSourceChange={handleSourceChange}
                onTargetChange={handleTargetChange}
                onSwap={handleSwap}
                disabled={isLoading}
              />

              <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                <TranslationInput
                  value={inputText}
                  sourceLang={sourceLang}
                  isLoading={isLoading}
                  onChange={handleInputChange}
                  onClear={handleClear}
                  onTranslate={handleTranslate}
                />

                <TranslationOutput
                  targetLang={targetLang}
                  outputText={outputText}
                  isSamplePreview={isSamplePreview}
                  isLoading={isLoading}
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
