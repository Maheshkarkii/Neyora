# Neyora

Local-first English ↔ Nepali AI translation application combining text translation, speech-to-text, text-to-speech, and persistent translation history.

## 🚀 Project Status & Deployment

Neyora's core development is complete, and the application is ready to run locally. You can clone this repository, follow the installation instructions, configure the required dependencies and models, and run the application on your own device.

**Why isn't Neyora deployed yet?**

Neyora has not been deployed to a public server due to the infrastructure requirements and hosting costs associated with running its AI models. The application relies on multiple machine learning models for translation, speech recognition, and speech synthesis, which require considerable disk storage, RAM, and CPU resources.

Deploying the complete application would require a suitable server with persistent storage and sufficient computing resources to handle model inference reliably. Hosting these resources also introduces ongoing infrastructure costs.

For now, I have prioritized completing the core functionality, testing the application locally, and making the project reproducible for anyone interested in exploring or running it.

**Current status:**
- Core development: Completed
- Local execution: Ready
- Automated testing: Passed
- Public deployment: Not yet available
- Future deployment: Possible when suitable infrastructure and resources are available.

**You are welcome to clone the repository, set it up, and run Neyora locally on your own machine!**

## Key Features

- **Bidirectional translation (`en` ↔ `ne`):** Local AI4Bharat IndicTrans2 distilled 200M checkpoints with automatic long-paragraph sentence chunking (`>280` chars) and optional beam-search alternatives for single-segment input.
- **Deterministic input helpers:** Client-side Unicode-script language detection (flags mismatches and mixed-script text) and `.txt` export of translation output.
- **Speech-to-text (`en` & `ne`):** Local `faster-whisper` (`small`, CPU `int8`) audio transcription supporting WebM, OGG, Opus, WAV, MP3, M4A, MP4, AAC, and FLAC uploads.
- **Text-to-speech:**
  - **Nepali (`ne`):** Local offline Piper ONNX voice (`ne_NP-chitwan-medium`) served as `audio/wav`.
  - **English (`en`):** Native browser Web Speech API (`en-US` preferred, no backend call).
- **Complete voice workflow:** Sequential record → transcribe → translate → speak pipeline with cancellation and partial-result preservation.
- **Translation history:** Automatic SQLite persistence of successful translations (text only; no audio stored) with list, restore, rename, delete, and clear-all actions.
- **Reliability & security:** Lazy model loading with single-active-model eviction by default, sliding-window per-IP rate limiting, security response headers, production CORS wildcard stripping, and client-side request timeouts/cancellation.
- **Theme & accessibility:** Light/dark theme with persistence (`localStorage`), Devanagari font loading (`Noto Sans Devanagari`), keyboard shortcuts (`Ctrl+Enter` to translate, `Escape` to close sidebar/rename), and skip-to-content navigation.

## Supported Translation Directions

| Direction | Source → Target | FLORES-200 Codes | Model Checkpoint |
| --- | --- | --- | --- |
| English → Nepali | `en` → `ne` | `eng_Latn` → `npi_Deva` | `ai4bharat/indictrans2-en-indic-dist-200M` |
| Nepali → English | `ne` → `en` | `npi_Deva` → `eng_Latn` | `ai4bharat/indictrans2-indic-en-dist-200M` |

## Technology Stack

- **Frontend:** Next.js `16.5.3` (App Router, Turbopack), React `19.3.1`, TypeScript `5`, Tailwind CSS `4.3.3`, `lucide-react`
- **Backend:** Python `>=3.11`, FastAPI, Uvicorn, Pydantic Settings, SQLite (standard library `sqlite3`)
- **AI / Audio:** AI4Bharat IndicTrans2 (PyTorch CPU FP32 + `transformers` `4.44–4.46`), `indic-nlp-library-itt` / `sacremoses` fallback (or `IndicTransToolkit` on non-Windows), `faster-whisper` (`small`, INT8), `av`, `piper-tts` (`ne_NP-chitwan-medium` ONNX)
- **Evaluation:** `sacrebleu` (BLEU, chrF, chrF++)

## System Requirements

- **Python:** `>=3.11` (verified locally with Python `3.13.13` on Windows)
- **Node.js & npm:** Compatible with Next.js `16.5.3` and ESLint `10` (verified locally with Node.js `v24.16.0`, npm `11.15.0`)
- **Hardware (CPU local setup):** ~2.85 GB disk for downloaded models (plus ~1.1 GB virtualenv); 4 GB RAM minimum (8 GB+ recommended for comfortable CPU headroom). No GPU required.

## Project Structure

```text
neyora/
├── frontend/                     # Next.js App Router client (TypeScript, Tailwind CSS)
│   ├── app/                      # Root layout, theme init script, globals.css, page
│   ├── components/               # Workspace, input/output, audio, sidebar, header, theme UI
│   ├── hooks/                    # useTheme (localStorage + system preference)
│   ├── lib/                      # API client, config, TTS, voice workflow, lang detect, download
│   ├── types/                    # Shared TypeScript interfaces
│   └── tests/                    # Node test runner suites (*.test.mjs)
├── backend/                      # FastAPI service
│   ├── app/
│   │   ├── api/                  # /health, /api/health, and /api/v1/* routes
│   │   ├── core/                 # Pydantic settings & sliding-window rate limiter
│   │   ├── schemas/              # Request/response models & validation
│   │   └── services/             # translation/, transcription/, tts/, history/
│   ├── models/                   # Local AI model weights (gitignored)
│   ├── tests/                    # pytest unit & API tests
│   └── pyproject.toml            # Python package & optional extras
├── evaluation/                   # 100-example EN<->NE eval dataset, runner, saved reports
├── research/custom_transformer/  # Isolated experimental workspace (never imported by backend)
├── scripts/                      # IndicTrans2 download & verification script
├── docs/                         # Architecture, API, model, and deployment docs
├── .env.example                  # Root environment variable reference
└── README.md
```

Additional documentation:
- [docs/architecture.md](docs/architecture.md) — system architecture, data flows, memory & security design
- [docs/api.md](docs/api.md) — complete REST API contract, validation limits, and error codes
- [docs/model.md](docs/model.md) — IndicTrans2 setup, Hugging Face auth, and verification
- [docs/deployment.md](docs/deployment.md) — measured footprint, hosting comparison, and production guide
- [docs/release-checklist.md](docs/release-checklist.md) — Stage 20 release-readiness audit checklist

## Local Setup (Windows PowerShell)

### 1. Backend Setup

```powershell
cd "C:\Users\Mahesh Karki\Downloads\neyora\backend"
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Core API + dev test tools
pip install -e ".[dev]"

# CPU PyTorch + IndicTrans2 inference deps
pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[ml]"

# Optional voice & evaluation extras
pip install -e ".[stt,tts,eval]"

Copy-Item .env.example .env
```

> On Linux/macOS, `IndicTransToolkit>=1.1` installs automatically via `.[ml]`. On Windows, `backend/app/services/translation/preprocessing.py` falls back transparently to `PurePythonIndicProcessor` (using `indic-nlp-library-itt`, `sacremoses`, and `regex`).

### 2. Model Setup & Downloads

Model weights are excluded from Git and stored locally under `backend/models/`:

- **IndicTrans2 (`en-indic` & `indic-en`, gated MIT repos on Hugging Face):** Accept terms on both model pages, set `$env:HF_TOKEN = "<your_read_token>"`, and run:
  ```powershell
  cd "C:\Users\Mahesh Karki\Downloads\neyora"
  pip install huggingface_hub
  python scripts/download_indictrans2.py
  python scripts/download_indictrans2.py --verify
  ```
  See [docs/model.md](docs/model.md) for full details.
- **Whisper (`faster-whisper` `small`, INT8):** Downloads lazily on first `/api/v1/transcribe` request into `STT_DOWNLOAD_ROOT` (default: `backend/models/whisper/`).
- **Piper Nepali TTS:** Place `ne_NP-chitwan-medium.onnx` and `ne_NP-chitwan-medium.onnx.json` in `backend/models/tts/piper/` (or override `TTS_PIPER_MODEL_PATH` / `TTS_PIPER_CONFIG_PATH`).

### 3. Frontend Setup

```powershell
cd "C:\Users\Mahesh Karki\Downloads\neyora\frontend"
npm install
Copy-Item .env.example .env.local
```

## Environment Variables

Configure backend settings in `backend/.env` (from `backend/.env.example`) and frontend settings in `frontend/.env.local` (from `frontend/.env.example`).

| Variable | Side | Default | Purpose |
| --- | --- | --- | --- |
| `NEXT_PUBLIC_API_URL` | Frontend | `http://localhost:8000` | Backend API base URL (`NEXT_PUBLIC_API_BASE_URL` also accepted as fallback) |
| `APP_NAME` | Backend | `Neyora API` | FastAPI application title |
| `APP_ENV` | Backend | `development` | Set to `production` to strip wildcard `*` CORS origins |
| `APP_HOST` / `APP_PORT` | Backend | `0.0.0.0` / `8000` | Server bind address and port |
| `CORS_ORIGINS` | Backend | `http://localhost:3000,http://127.0.0.1:3000` | Comma-separated allowed origins |
| `INDICTRANS_EN_INDIC_PATH` | Backend | `backend/models/indictrans2/en-indic` | Local EN → NE checkpoint path |
| `INDICTRANS_INDIC_EN_PATH` | Backend | `backend/models/indictrans2/indic-en` | Local NE → EN checkpoint path |
| `TRANSLATION_DEVICE` | Backend | `cpu` | Inference device |
| `TRANSLATION_NUM_BEAMS` | Backend | `5` | Beam-search width |
| `TRANSLATION_MAX_LENGTH` | Backend | `256` | Max generated token length per chunk |
| `TRANSLATION_MAX_INPUT_CHARS` | Backend | `2000` | Service-level max input characters (API schema also enforces `2000`) |
| `KEEP_BOTH_MODELS_LOADED` | Backend | `false` | Evict inactive direction when `false` to save RAM |
| `STT_MODEL_SIZE` / `STT_DEVICE` / `STT_COMPUTE_TYPE` | Backend | `small` / `cpu` / `int8` | `faster-whisper` configuration |
| `STT_DOWNLOAD_ROOT` | Backend | `backend/models/whisper` | Local Whisper cache directory |
| `STT_BEAM_SIZE` | Backend | `5` | Whisper decoding beam size |
| `STT_MAX_FILE_SIZE_BYTES` | Backend | `10485760` (10 MB) | Max uploaded audio size |
| `STT_MAX_DURATION_SECONDS` | Backend | `120` | Max validated audio duration |
| `HISTORY_DB_PATH` | Backend | `backend/data/neyora_history.db` | Local SQLite database path |
| `TTS_PIPER_MODEL_PATH` | Backend | `backend/models/tts/piper/ne_NP-chitwan-medium.onnx` | Piper ONNX model path |
| `TTS_PIPER_CONFIG_PATH` | Backend | `backend/models/tts/piper/ne_NP-chitwan-medium.onnx.json` | Piper voice config path |
| `TTS_MAX_CHARS` | Backend | `1000` | Max characters synthesized per request |
| `RATE_LIMIT_ENABLED` | Backend | `true` | Enable sliding-window rate limiter |
| `RATE_LIMIT_TRANSLATE_PER_MIN` | Backend | `30` | Max requests/min/IP for `/api/v1/translate` |
| `RATE_LIMIT_TRANSCRIBE_PER_MIN` | Backend | `15` | Max requests/min/IP for `/api/v1/transcribe` |
| `RATE_LIMIT_TTS_PER_MIN` | Backend | `30` | Max requests/min/IP for `/api/v1/tts` |

## Running Locally

Start the backend (use `--workers 1` so ML models are loaded once):

```powershell
cd "C:\Users\Mahesh Karki\Downloads\neyora\backend"
.\.venv\Scripts\uvicorn.exe app.main:app --reload --host 127.0.0.1 --port 8000 --workers 1
```

In a second terminal, start the frontend:

```powershell
cd "C:\Users\Mahesh Karki\Downloads\neyora\frontend"
npm run dev
```

- **App UI:** `http://localhost:3000`
- **Health check:** `http://localhost:8000/health` (also mounted at `/api/health`)
- **Interactive OpenAPI docs:** `http://localhost:8000/docs`

## Testing & Verification Commands

```powershell
# Backend unit & API tests
cd "C:\Users\Mahesh Karki\Downloads\neyora"
backend\.venv\Scripts\pytest.exe backend\tests -q

# Frontend checks & build (note: frontend/package.json has no "test" script)
cd "C:\Users\Mahesh Karki\Downloads\neyora\frontend"
npx tsc --noEmit
npm run lint
node --test tests/*.test.mjs
npm run build

# Optional: run 100-example EN<->NE translation evaluation
cd "C:\Users\Mahesh Karki\Downloads\neyora"
backend\.venv\Scripts\python.exe evaluation\evaluate_translations.py --output evaluation\results_check.json
```

## Evaluation Summary (100-Example Dataset)

Latest recorded scores from [evaluation/results_stage17.json](evaluation/results_stage17.json) (AI4Bharat IndicTrans2 distilled 200M, local CPU FP32, `sacrebleu`):

| Direction | Examples | BLEU | chrF | chrF++ | Avg Latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| **EN → NE** | 50 | 28.16 | 61.83 | 58.13 | 0.679s/item |
| **NE → EN** | 50 | 48.23 | 70.48 | 69.44 | 0.616s/item |

## Release Status & Licensing

- **Status:** Ready for **local / personal / demo use**. Not yet hardened for public multi-user production (see [docs/release-checklist.md](docs/release-checklist.md) for blockers such as authentication, proxy-aware rate limiting, server-side inference timeouts, automated backups, and cross-browser/physical-device voice QA).
- **Model & dependency licenses:** IndicTrans2 checkpoints are **MIT** (`gated` on Hugging Face); the `ne_NP-chitwan-medium` voice dataset/base model is **CC0**; `piper-tts` is **`GPL-3.0-or-later`** (review before closed-source/commercial redistribution). Neyora does not yet include a root `LICENSE` file.

## Current Limitations

- **Mixed-language input:** IndicTrans2 distilled 200M may drop or misspell Devanagari words inside English-tagged text.
- **Idioms & proverbs:** Translated too literally in both directions.
- **Grammar, honorifics & polarity:** Occasional register mismatches (`तपाईँ`/`तिमी`/`हजुर`), Hindi lexical leakage (e.g., `सेब` instead of `स्याउ`), and rare polarity flips (observed on `ne-13`).
- **Emoji:** May be dropped by IndicTrans2 during generation.
- **Whisper `small` Nepali accuracy:** Phonetic errors can occur on Nepali speech.
- **English TTS:** Depends on browser/OS installed Web Speech API voices (no backend English TTS).
- **Rate limiter scope:** In-memory, single-process, keyed on `request.client.host`.
- **No authentication:** Intended for local/trusted use unless gated behind a reverse proxy.
- **No server-side inference timeout:** Long CPU inference requests rely on client-side `AbortSignal` timeouts (`30s` translation/TTS, `90s` transcription).
- **Latin numerals in EN → NE:** Protected placeholders preserve Western digits (e.g., `5:00 PM`, `8,848.86`, `1,500`) rather than converting to Devanagari digits.
