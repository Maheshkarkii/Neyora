# Neyora Architecture

## Overview

Neyora is a decoupled local-first monorepo for bidirectional English ↔ Nepali AI translation with voice input, speech playback, and persistent SQLite history. No authentication, external translation APIs, PostgreSQL, Redis, or cloud deployment infrastructure exist in the current implementation.

```mermaid
flowchart LR
    User["Browser User"] --> UI["Next.js Frontend\n(React 19, TypeScript, Tailwind)"]
    UI -- "Web Speech API (en-US)" --> BrowserTTS["Browser English TTS"]
    UI -- "MediaRecorder audio" --> API["FastAPI Backend\n(--workers 1)"]
    UI -- "HTTP JSON / multipart\n(timeouts + AbortController)" --> API

    API --> RL["SlidingWindowRateLimiter\n+ Security Headers + CORS"]
    RL --> Health["/health & /api/health"]
    RL --> Trans["/api/v1/translate"]
    RL --> STT["/api/v1/transcribe"]
    RL --> TTS["/api/v1/tts"]
    RL --> Hist["/api/v1/history"]

    Trans --> IT2["IndicTrans2 Service\n(lazy CPU FP32, single-slot lock)"]
    Trans --> DB[("SQLite History\nbackend/data/neyora_history.db")]
    Hist --> DB
    STT --> Whisper["faster-whisper small\n(lazy CPU INT8 + PyAV validation)"]
    TTS --> Piper["Piper Nepali TTS\n(ne_NP-chitwan-medium ONNX)"]
```

## Components

### Frontend (`frontend/`)
- **Framework:** Next.js `16.5.3` (App Router, Turbopack), React `19.3.1`, TypeScript `5`, Tailwind CSS `4.3.3`.
- **Entry & theming:** `app/layout.tsx` loads `Geist`, `Geist_Mono`, and `Noto_Sans_Devanagari`, and injects an inline theme-init script to avoid dark/light flash. `hooks/useTheme.ts` syncs the `dark` class with `localStorage` (`neyora-theme`).
- **Workspace state:** `components/TranslatorWorkspace.tsx` coordinates language pair state, translation requests, beam alternatives toggle, sample previews, backend health status, SQLite history sync, and the sequential voice translation pipeline (`lib/voiceWorkflow.ts`).
- **API client:** `lib/api.ts` communicates with `NEXT_PUBLIC_API_URL` (fallback `NEXT_PUBLIC_API_BASE_URL`, default `http://localhost:8000`) via a shared `fetchWithTimeout` helper.
- **Voice input/output:**
  - `components/AudioRecorder.tsx` captures microphone audio via `MediaRecorder` and uploads to `/api/v1/transcribe`.
  - `components/VoiceWorkflowBar.tsx` runs record → transcribe → translate → speak automatically, guarding duplicate starts (`isRequestingMicRef`) and preserving transcripts if translation or TTS fails.
  - `components/AudioPlayer.tsx` plays Nepali output via `/api/v1/tts` (Piper WAV Blob URL) and English output via `lib/tts.ts` (browser Web Speech API, strict locale matching, async `voiceschanged` handling).
- **Client utilities:** `lib/languageDetect.ts` performs deterministic Unicode-script detection (`en`, `ne`, `mixed`, `unknown`); `lib/download.ts` exports translations as dated `.txt` files.

### Backend (`backend/`)
- **Entrypoint:** `app/main.py` builds the FastAPI app, registers security headers middleware and CORS middleware, and mounts:
  - `GET /health` and `GET /api/health` (neither triggers model loading)
  - `/api/v1/translate`, `/api/v1/transcribe`, `/api/v1/tts`, `/api/v1/history`
- **Configuration:** `app/core/config.py` (`pydantic-settings`, reads `backend/.env`, cached via `@lru_cache`).

### Translation Pipeline (`backend/app/services/translation/`)
- **Lazy model loader (`model_loader.py`):** Loads `ai4bharat/indictrans2-en-indic-dist-200M` (`en-indic`) or `ai4bharat/indictrans2-indic-en-dist-200M` (`indic-en`) from disk (`local_files_only=True`, `trust_remote_code=True`, `torch.float32`, `attn_implementation="eager"`). Uses a `threading.RLock()` and evicts the inactive direction when `KEEP_BOTH_MODELS_LOADED=false` (`gc.collect()`).
- **Preprocessing (`preprocessing.py`):**
  - NFC Unicode, CRLF, and NBSP normalization (`normalize_input_text`).
  - Sentence-boundary chunking (`split_paragraph_sentences`, `max_chunk_chars=280`) and paragraph reassembly (`reassemble_paragraphs`).
  - Uses `IndicTransToolkit.processor.IndicProcessor` when installed (non-Windows), or falls back transparently to `PurePythonIndicProcessor` (using `indic-nlp-library-itt`, `sacremoses`, and `regex`).
  - Protects emails, URLs (excluding pure numeric schemeless strings), comma-grouped Western/South Asian numbers, short `H:MM` clock times, dates, and `#`/`@` tokens via `<IDn>` placeholders; clears pending placeholder queues before each batch and on inference failure; restores longer keys first to avoid prefix collisions.
  - Guards against `indic-nlp-library-itt`'s double-escaped `DevanagariNormalizer.visarga_pattern` bug (which otherwise corrupts `[0-9uf]:` into `\1ः`).
- **Orchestration (`translation_service.py`):** Runs under `model_loader.lock`. Requests `num_return_sequences` (up to `min(max_alternatives, num_beams)`, default `3`) only when `include_alternatives=true` and input fits in a single segment, deduplicating returned candidates.

### Speech-to-Text (`backend/app/services/transcription/stt_service.py`)
- Uses `faster-whisper` (`small`, CPU `int8`, `vad_filter=True`, `beam_size=5`), lazily loaded under `threading.RLock()`.
- Validates language (`en` or `ne`), reads at most `max_file_size_bytes + 1` in the route before writing to a temporary file, validates audio MIME/extension, verifies decodability and duration via `av` (`PyAV`), and always unlinks the temp file in `finally`.

### Text-to-Speech
- **Nepali (`backend/app/services/tts/piper_service.py`):** Lazy `piper_tts.PiperVoice` wrapper around `ne_NP-chitwan-medium.onnx` and its JSON config. Synthesizes in-memory WAV bytes (`audio/wav`) and returns duration and sample rate headers (`X-Audio-Duration`, `X-Audio-Sample-Rate`).
- **English (`frontend/lib/tts.ts`):** Handled entirely client-side with `window.speechSynthesis`, selecting `en-US` preferentially and refusing unrelated fallback languages.

### SQLite History (`backend/app/services/history/repository.py`)
- Local SQLite database (`HISTORY_DB_PATH`, default `backend/data/neyora_history.db`) with `translations` table and `(created_at DESC, id DESC)` index.
- Protected by `threading.RLock()`, opens and closes connections per operation with `PRAGMA busy_timeout = 5000` and atomic commit/rollback.
- Stores text and language metadata only (never audio). Successful `POST /api/v1/translate` calls auto-save; history save failures log a warning without failing the translation response.

## Error Handling, Cancellation & Timeouts

- **Client-side timeouts (`frontend/lib/api.ts`):**
  - Health check: `10s`
  - History endpoints (`GET`, `PATCH`, `DELETE`): `15s`
  - Translation & Nepali TTS: `30s`
  - Transcription: `90s`
- **Cancellation:** `AbortController` signals cancel stale translation, transcription, and Nepali Piper TTS requests when users switch languages, swap, clear, cancel workflows, or unmount components. Blob URLs for Piper audio are revoked on stop, error, and unmount.
- **Error classification:** `ApiError` classifies failures into `network`, `validation` (`400`/`422`), `unavailable` (`503`), and `server` (others). Backend inference errors return generic client-safe messages without exposing internal filesystem paths.

## Rate Limiting, Security Headers & CORS

- **Rate limiting (`app/core/rate_limit.py`):** Thread-safe in-memory `SlidingWindowRateLimiter` (60s window, keyed by `(client_host, bucket)`, prunes stale keys when map exceeds 512 entries). Returns `429 Too Many Requests` with `Retry-After`.
  - Default limits: translate `30/min`, transcribe `15/min`, TTS `30/min`.
- **Security headers (`app/main.py`):**
  - `X-Content-Type-Options: nosniff`
  - `X-Frame-Options: DENY`
  - `Referrer-Policy: no-referrer`
  - `Permissions-Policy: microphone=(self)`
- **CORS (`app/main.py`, `app/core/config.py`):** Configured from `CORS_ORIGINS` (`allow_credentials=False`, methods `GET/POST/PATCH/DELETE/OPTIONS`, header `Content-Type`, exposed headers `X-Audio-Duration`, `X-Audio-Sample-Rate`, `Retry-After`). Wildcard `*` entries are stripped when `APP_ENV=production`.

## Model Loading & CPU Memory Considerations

- All three AI engines load lazily on first use and are serialized internally with `RLock`s.
- With `KEEP_BOTH_MODELS_LOADED=false` (default), switching between `en-indic` and `indic-en` evicts the previously loaded checkpoint and triggers `gc.collect()`.
- Uvicorn must run with `--workers 1`; multiple worker processes duplicate model memory and isolate in-memory rate-limit counters.

## Directory Responsibilities

| Path | Responsibility |
| --- | --- |
| `frontend/` | Standalone Next.js client, tests, and env templates |
| `backend/` | Standalone FastAPI service, ML/audio services, SQLite history, pytest suite |
| `evaluation/` | 100-example EN ↔ NE dataset, `evaluate_translations.py`, saved JSON reports |
| `scripts/` | `download_indictrans2.py` model download and verification utility |
| `research/custom_transformer/` | Isolated research directory (never imported by `backend/app/`) |
| `docs/` | Architecture, API, model, and deployment documentation |
