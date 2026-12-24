export interface ModelHealthStatus {
  available: boolean;
  loaded: boolean;
}

export interface HealthResponse {
  status: string;
  device: string;
  models: {
    "en-indic": ModelHealthStatus;
    "indic-en": ModelHealthStatus;
  };
}

export interface TranslateApiRequest {
  text: string;
  source_language: LanguageCode;
  target_language: LanguageCode;
  include_alternatives?: boolean;
}

export interface TranslateApiResponse {
  translated_text: string;
  source_language: LanguageCode;
  target_language: LanguageCode;
  alternatives?: string[];
}

export interface TranscribeApiResponse {
  text: string;
  language: LanguageCode;
  detected_language: string;
  duration_seconds: number;
  audio_duration_seconds: number;
}

export type LanguageCode = "en" | "ne";

export type ThemeMode = "light" | "dark";

export interface LanguageOption {
  code: LanguageCode;
  name: string;
  nativeName: string;
  placeholder: string;
}

export interface HistoryPlaceholder {
  id: string;
  title: string;
  direction: string;
  timestamp: string;
}

export interface HistoryItem {
  id: number;
  title: string;
  source_text: string;
  translated_text: string;
  source_language: LanguageCode;
  target_language: LanguageCode;
  created_at: string;
}

export interface HistoryListResponse {
  items: HistoryItem[];
  total: number;
}

export interface ClearHistoryResponse {
  deleted_count: number;
}

export interface SampleTranslationPreview {
  id: string;
  label: string;
  sourceLang: LanguageCode;
  targetLang: LanguageCode;
  sourceText: string;
  sampleOutput: string;
}

export type RecordingState =
  | "idle"
  | "requesting"
  | "recording"
  | "processing"
  | "error";

export type PlaybackState =
  | "idle"
  | "loading"
  | "playing"
  | "paused"
  | "ended"
  | "error";
