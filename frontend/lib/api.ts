import { API_URL } from "./config";
import type {
  ClearHistoryResponse,
  HealthResponse,
  HistoryItem,
  HistoryListResponse,
  LanguageCode,
  TranscribeApiResponse,
  TranslateApiRequest,
  TranslateApiResponse,
} from "@/types";

export type ApiErrorKind = "network" | "validation" | "unavailable" | "server";

export class ApiError extends Error {
  readonly status: number | null;
  readonly kind: ApiErrorKind;

  constructor(message: string, kind: ApiErrorKind, status: number | null = null) {
    super(message);
    this.name = "ApiError";
    this.kind = kind;
    this.status = status;
  }
}

interface TranslateOptions {
  signal?: AbortSignal;
  baseUrl?: string;
  fetchImpl?: typeof fetch;
  includeAlternatives?: boolean;
}

function parseErrorDetail(body: unknown): string | null {
  if (!body || typeof body !== "object") return null;
  const detail = (body as { detail?: unknown }).detail;

  if (typeof detail === "string" && detail.trim()) {
    return detail.trim();
  }

  if (Array.isArray(detail) && detail.length > 0) {
    const first = detail[0];
    if (first && typeof first === "object" && "msg" in first) {
      const msg = (first as { msg?: unknown }).msg;
      if (typeof msg === "string" && msg.trim()) {
        return msg.trim();
      }
    }
  }

  return null;
}

function classifyStatus(status: number): ApiErrorKind {
  if (status === 400 || status === 422) return "validation";
  if (status === 503) return "unavailable";
  return "server";
}

function isAbortError(error: unknown): boolean {
  return error instanceof Error && error.name === "AbortError";
}

function createRequestSignal(
  timeoutMs: number,
  callerSignal?: AbortSignal
): { signal: AbortSignal; cleanup: () => void; didTimeout: () => boolean } {
  const controller = new AbortController();
  let timedOut = false;

  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  const onCallerAbort = () => {
    controller.abort();
  };

  if (callerSignal) {
    if (callerSignal.aborted) {
      controller.abort();
    } else {
      callerSignal.addEventListener("abort", onCallerAbort, { once: true });
    }
  }

  return {
    signal: controller.signal,
    didTimeout: () => timedOut,
    cleanup: () => {
      clearTimeout(timer);
      callerSignal?.removeEventListener("abort", onCallerAbort);
    },
  };
}

async function fetchWithTimeout(
  fetchFn: typeof fetch,
  url: string,
  init: RequestInit,
  timeoutMs: number,
  callerSignal?: AbortSignal,
  timeoutMessage?: string,
  networkMessage?: string
): Promise<Response> {
  const { signal, cleanup, didTimeout } = createRequestSignal(
    timeoutMs,
    callerSignal
  );
  try {
    return await fetchFn(url, { ...init, signal });
  } catch (error) {
    if (didTimeout()) {
      throw new ApiError(
        timeoutMessage ?? "The request timed out. Please try again.",
        "network",
        null
      );
    }
    if (isAbortError(error)) {
      throw error;
    }
    throw new ApiError(
      networkMessage ?? "Unable to reach the server.",
      "network",
      null
    );
  } finally {
    cleanup();
  }
}

export async function translateText(
  text: string,
  sourceLanguage: LanguageCode,
  targetLanguage: LanguageCode,
  options: TranslateOptions = {}
): Promise<TranslateApiResponse> {
  const cleaned = text.trim();
  if (!cleaned) {
    throw new ApiError(
      "Please enter text before translating.",
      "validation",
      null
    );
  }
  if (sourceLanguage === targetLanguage) {
    throw new ApiError(
      "Source and target languages must be different.",
      "validation",
      null
    );
  }

  const baseUrl = (options.baseUrl ?? API_URL).replace(/\/+$/, "");
  const fetchFn = options.fetchImpl ?? globalThis.fetch;
  const payload: TranslateApiRequest = {
    text: cleaned,
    source_language: sourceLanguage,
    target_language: targetLanguage,
    ...(options.includeAlternatives ? { include_alternatives: true } : {}),
  };

  const response = await fetchWithTimeout(
    fetchFn,
    `${baseUrl}/api/v1/translate`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
    },
    30_000,
    options.signal,
    "Translation request timed out. Please try shorter text or try again.",
    `Unable to reach the translation server at ${baseUrl}. Make sure the FastAPI backend is running.`
  );

  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }

  if (!response.ok) {
    const detail = parseErrorDetail(body);
    const kind = classifyStatus(response.status);
    const fallback =
      kind === "unavailable"
        ? "The translation model is currently unavailable on the server."
        : kind === "validation"
          ? "The translation request could not be validated."
          : "The translation server encountered an error. Please try again.";
    throw new ApiError(detail ?? fallback, kind, response.status);
  }

  if (
    !body ||
    typeof body !== "object" ||
    typeof (body as TranslateApiResponse).translated_text !== "string"
  ) {
    throw new ApiError(
      "Received an unexpected response format from the translation server.",
      "server",
      response.status
    );
  }

  return body as TranslateApiResponse;
}

export async function fetchBackendHealth(
  options: Pick<TranslateOptions, "signal" | "baseUrl" | "fetchImpl"> = {}
): Promise<HealthResponse> {
  const baseUrl = (options.baseUrl ?? API_URL).replace(/\/+$/, "");
  const fetchFn = options.fetchImpl ?? globalThis.fetch;

  let response: Response;
  try {
    response = await fetchFn(`${baseUrl}/health`, {
      method: "GET",
      signal: options.signal,
    });
  } catch (error) {
    if (isAbortError(error)) {
      throw error;
    }
    throw new ApiError(
      `Backend health check failed at ${baseUrl}.`,
      "network",
      null
    );
  }

  if (!response.ok) {
    throw new ApiError(
      "Backend health check returned an error.",
      "server",
      response.status
    );
  }

  return (await response.json()) as HealthResponse;
}

function getAudioExtension(mimeType: string): string {
  const base = mimeType.split(";", 1)[0].trim().toLowerCase();
  if (base === "audio/ogg" || base === "audio/opus") return "ogg";
  if (base === "audio/mp4" || base === "audio/m4a" || base === "audio/x-m4a") {
    return "m4a";
  }
  if (base === "audio/wav" || base === "audio/x-wav" || base === "audio/wave") {
    return "wav";
  }
  if (base === "audio/mpeg" || base === "audio/mp3") return "mp3";
  if (base === "audio/flac" || base === "audio/x-flac") return "flac";
  return "webm";
}

export async function transcribeAudio(
  audioBlob: Blob,
  language: LanguageCode,
  options: TranslateOptions = {}
): Promise<TranscribeApiResponse> {
  if (!audioBlob || audioBlob.size === 0) {
    throw new ApiError(
      "The audio recording is empty. Please try speaking again.",
      "validation",
      null
    );
  }

  const baseUrl = (options.baseUrl ?? API_URL).replace(/\/+$/, "");
  const fetchFn = options.fetchImpl ?? globalThis.fetch;
  const extension = getAudioExtension(audioBlob.type);
  const formData = new FormData();
  formData.append("audio", audioBlob, `recording.${extension}`);
  formData.append("language", language);

  const response = await fetchWithTimeout(
    fetchFn,
    `${baseUrl}/api/v1/transcribe`,
    {
      method: "POST",
      body: formData,
    },
    90_000,
    options.signal,
    "Speech transcription timed out. Please try a shorter recording.",
    `Unable to reach the transcription server at ${baseUrl}. Make sure the FastAPI backend is running.`
  );

  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }

  if (!response.ok) {
    const detail = parseErrorDetail(body);
    const kind = classifyStatus(response.status);
    const fallback =
      kind === "unavailable"
        ? "The speech-to-text model is currently unavailable on the server."
        : kind === "validation"
          ? "The uploaded audio could not be processed."
          : "Speech transcription failed. Please try again.";
    throw new ApiError(detail ?? fallback, kind, response.status);
  }

  if (
    !body ||
    typeof body !== "object" ||
    typeof (body as TranscribeApiResponse).text !== "string"
  ) {
    throw new ApiError(
      "Received an unexpected response format from the transcription server.",
      "server",
      response.status
    );
  }

  return body as TranscribeApiResponse;
}

export async function fetchHistory(
  options: TranslateOptions & { limit?: number } = {}
): Promise<HistoryListResponse> {
  const baseUrl = (options.baseUrl ?? API_URL).replace(/\/+$/, "");
  const fetchFn = options.fetchImpl ?? globalThis.fetch;
  const limit = options.limit ?? 50;

  let response: Response;
  try {
    response = await fetchFn(`${baseUrl}/api/v1/history?limit=${limit}`, {
      method: "GET",
      signal: options.signal,
    });
  } catch (error) {
    if (isAbortError(error)) throw error;
    throw new ApiError(
      `Unable to load translation history from ${baseUrl}.`,
      "network",
      null
    );
  }

  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }

  if (!response.ok) {
    throw new ApiError(
      parseErrorDetail(body) ?? "Failed to load translation history.",
      classifyStatus(response.status),
      response.status
    );
  }

  return body as HistoryListResponse;
}

export async function renameHistoryItem(
  itemId: number,
  title: string,
  options: TranslateOptions = {}
): Promise<HistoryItem> {
  const cleaned = title.trim();
  if (!cleaned) {
    throw new ApiError("Title must not be empty.", "validation", null);
  }

  const baseUrl = (options.baseUrl ?? API_URL).replace(/\/+$/, "");
  const fetchFn = options.fetchImpl ?? globalThis.fetch;

  let response: Response;
  try {
    response = await fetchFn(`${baseUrl}/api/v1/history/${itemId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: cleaned }),
      signal: options.signal,
    });
  } catch (error) {
    if (isAbortError(error)) throw error;
    throw new ApiError(
      `Unable to rename history entry at ${baseUrl}.`,
      "network",
      null
    );
  }

  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }

  if (!response.ok) {
    throw new ApiError(
      parseErrorDetail(body) ?? "Failed to rename history entry.",
      classifyStatus(response.status),
      response.status
    );
  }

  return body as HistoryItem;
}

export async function deleteHistoryItem(
  itemId: number,
  options: TranslateOptions = {}
): Promise<void> {
  const baseUrl = (options.baseUrl ?? API_URL).replace(/\/+$/, "");
  const fetchFn = options.fetchImpl ?? globalThis.fetch;

  let response: Response;
  try {
    response = await fetchFn(`${baseUrl}/api/v1/history/${itemId}`, {
      method: "DELETE",
      signal: options.signal,
    });
  } catch (error) {
    if (isAbortError(error)) throw error;
    throw new ApiError(
      `Unable to delete history entry at ${baseUrl}.`,
      "network",
      null
    );
  }

  if (!response.ok) {
    let body: unknown = null;
    try {
      body = await response.json();
    } catch {
      body = null;
    }
    throw new ApiError(
      parseErrorDetail(body) ?? "Failed to delete history entry.",
      classifyStatus(response.status),
      response.status
    );
  }
}

export async function clearAllHistory(
  options: TranslateOptions = {}
): Promise<ClearHistoryResponse> {
  const baseUrl = (options.baseUrl ?? API_URL).replace(/\/+$/, "");
  const fetchFn = options.fetchImpl ?? globalThis.fetch;

  let response: Response;
  try {
    response = await fetchFn(`${baseUrl}/api/v1/history`, {
      method: "DELETE",
      signal: options.signal,
    });
  } catch (error) {
    if (isAbortError(error)) throw error;
    throw new ApiError(
      `Unable to clear translation history at ${baseUrl}.`,
      "network",
      null
    );
  }

  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }

  if (!response.ok) {
    throw new ApiError(
      parseErrorDetail(body) ?? "Failed to clear translation history.",
      classifyStatus(response.status),
      response.status
    );
  }

  return body as ClearHistoryResponse;
}

export async function synthesizeNepaliSpeech(
  text: string,
  options: TranslateOptions = {}
): Promise<Blob> {
  const cleaned = text.trim();
  if (!cleaned) {
    throw new ApiError("Text must not be empty.", "validation", null);
  }

  const baseUrl = (options.baseUrl ?? API_URL).replace(/\/+$/, "");
  const fetchFn = options.fetchImpl ?? globalThis.fetch;

  const response = await fetchWithTimeout(
    fetchFn,
    `${baseUrl}/api/v1/tts`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: cleaned, language: "ne" }),
    },
    30_000,
    options.signal,
    "Nepali speech synthesis timed out. Please try again.",
    `Unable to reach the Nepali speech service at ${baseUrl}. Make sure the FastAPI backend is running.`
  );

  if (!response.ok) {
    let body: unknown = null;
    try {
      body = await response.json();
    } catch {
      body = null;
    }
    const detail = parseErrorDetail(body);
    const kind = classifyStatus(response.status);
    const fallback =
      kind === "unavailable"
        ? "Local Nepali speech model is unavailable on the server."
        : kind === "validation"
          ? "The Nepali text could not be synthesized."
          : "Nepali speech synthesis failed. Please try again.";
    throw new ApiError(detail ?? fallback, kind, response.status);
  }

  const audioBlob = await response.blob();
  if (!audioBlob || audioBlob.size === 0) {
    throw new ApiError(
      "Received empty audio from the Nepali speech service.",
      "server",
      response.status
    );
  }

  return audioBlob;
}
