# Neyora Deployment Guide

> **Status:** Prepared for deployment review only. **No cloud resources have been provisioned and no remote deployment has been executed.**

## 1. Tested Local Behavior vs. Untested Deployment Steps

| Area | Status | Notes |
| --- | --- | --- |
| FastAPI health, translate, transcribe, TTS, history endpoints | **Tested locally** | Automated tests + live local CPU inference verified |
| Production CORS wildcard stripping (`APP_ENV=production`) | **Tested locally** | Verified via unit test (`test_production_cors_strips_wildcard`) |
| Sliding-window rate limiter & security headers | **Tested locally** | Verified via `TestClient` (direct client IP, no reverse proxy) |
| SQLite persistence across service restart & concurrent writes | **Tested locally** | Verified on Windows with temp DBs |
| Next.js production build (`npm run build`) | **Tested locally** | Static prerendered `/` and `/_not-found` succeeded |
| Linux `IndicTransToolkit` wheel installation | **Not executed** | Configured in `backend/pyproject.toml` (`sys_platform != 'win32'`); tested locally on Windows fallback |
| Vercel frontend deploy & env vars | **Not executed** | Requires external account setup |
| VPS provisioning, Caddy/Nginx TLS, systemd service | **Not executed** | Guide only |
| Reverse-proxy `X-Forwarded-For` handling & rate limiting | **Not executed** | Must be verified behind the actual proxy |
| Daily SQLite backup automation & restore test | **Not executed** | Must be configured on the target host |

## 2. Measured Resource Footprint (Local Windows Machine)

| Component | Measured Disk | Runtime RAM | Notes |
| --- | ---: | ---: | --- |
| IndicTrans2 `en-indic` (dist-200M) | 1,055.3 MB (1.03 GB) | ~1.2 GB peak | Lazily loaded; evicted when switching directions |
| IndicTrans2 `indic-en` (dist-200M) | 878.8 MB (0.86 GB) | ~1.0 GB peak | Shares single-active-model slot (`KEEP_BOTH_MODELS_LOADED=false`) |
| `faster-whisper` `small` (INT8) | 927.4 MB (0.91 GB) | ~0.6–1.0 GB | Reused across requests |
| Piper `ne_NP-chitwan-medium` (ONNX) | 60.3 MB (0.06 GB) | ~0.1–0.2 GB | Local offline Nepali WAV synthesis |
| **Total AI Models** | **2,921.8 MB (2.85 GB)** | — | Stored locally, excluded from Git |
| Python virtualenv (`backend/.venv`) | 1,096.3 MB (1.07 GB) | ~48 MB idle | Run with `--workers 1` to avoid duplicating models |
| Next.js production build (`.next`) | ~79 MB | — | Static prerendered `/` and `/_not-found` |
| SQLite history (`backend/data/`) | <1 MB initially | negligible | Text only (no audio stored) |

### Minimum Practical Backend Server
- **CPU:** 2 vCPU minimum (**4 vCPU recommended** for concurrent STT + translation).
- **RAM:** 4 GB minimum (**8 GB recommended** for comfortable headroom).
- **Persistent Disk:** 15 GB minimum (40–80 GB NVMe typical on VPS plans).
- **Workers:** **Must run `--workers 1`** so models load once in memory and the in-memory rate limiter shares one state.

## 3. Target Architecture (Not Yet Provisioned)

```text
Browser (HTTPS)
   ├──► Vercel / Static Node Host (Next.js frontend)
   └──► VPS Reverse Proxy (Caddy or Nginx, TLS termination)
            └──► Uvicorn (--workers 1, 127.0.0.1:8000)
                    ├── IndicTrans2 (lazy CPU FP32, /srv/neyora/models/indictrans2)
                    ├── faster-whisper small INT8 (/srv/neyora/models/whisper)
                    ├── Piper ne_NP-chitwan-medium (/srv/neyora/models/tts/piper)
                    └── SQLite history (/srv/neyora/data/neyora_history.db)
```

*(Note: Hosting provider pricing tiers change frequently; verify current pricing directly with Vercel, Hetzner, Render, Railway, or Hugging Face before provisioning.)*

## 4. Production Environment Configuration

1. **Backend:** Copy [backend/.env.production.example](../backend/.env.production.example) to `backend/.env` on the server and set:
   - `APP_ENV=production` (strips `*` from `CORS_ORIGINS`)
   - `CORS_ORIGINS=https://your-frontend.example` (exact HTTPS origin(s), comma-separated)
   - Persistent model paths (`INDICTRANS_EN_INDIC_PATH`, `INDICTRANS_INDIC_EN_PATH`, `STT_DOWNLOAD_ROOT`, `TTS_PIPER_MODEL_PATH`, `TTS_PIPER_CONFIG_PATH`)
   - Persistent DB path (`HISTORY_DB_PATH=/srv/neyora/data/neyora_history.db`)
   - Keep `KEEP_BOTH_MODELS_LOADED=false` on 4–8 GB RAM hosts.
2. **Frontend:** Set `NEXT_PUBLIC_API_URL=https://api.your-domain.example` (see [frontend/.env.production.example](../frontend/.env.production.example)) in your frontend hosting environment. Never place secrets in `NEXT_PUBLIC_*` variables.

## 5. Model Storage, Startup & Health Check

1. Download models once onto persistent disk (never commit weights to Git):
   - IndicTrans2 `en-indic` & `indic-en` via `scripts/download_indictrans2.py` (requires your Hugging Face read token `HF_TOKEN`).
   - Whisper `small` (downloaded lazily on first request into `STT_DOWNLOAD_ROOT`, or pre-warmed once).
   - Piper `ne_NP-chitwan-medium.onnx` & `.onnx.json` into `TTS_PIPER_MODEL_PATH` / `TTS_PIPER_CONFIG_PATH`.
2. Start FastAPI bound to localhost with **1 worker**:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

3. Terminate HTTPS at Caddy or Nginx, proxy to `http://127.0.0.1:8000`, enforce a request body size cap matching `STT_MAX_FILE_SIZE_BYTES` (e.g., `12M` multipart overhead), and configure proxy read timeout ≥ `90s` for CPU transcription requests.
4. Point health probes at `GET /health` (returns `200 OK` immediately without loading models or leaking paths).
5. Back up `HISTORY_DB_PATH` daily using SQLite's online backup API (e.g., `sqlite3 /srv/neyora/data/neyora_history.db ".backup '/srv/neyora/backups/neyora_$(date +%F).db'"`) and periodically verify restores.

## 6. Important Limitations & Risks

- **Rate limiter behind reverse proxy:** `app/core/rate_limit.py` is in-memory, single-process, and keys directly on `request.client.host`. Behind Caddy/Nginx without proxy header configuration (`--proxy-headers --forwarded-allow-ips=127.0.0.1`), all users appear as `127.0.0.1` and share one rate-limit bucket. Enforce rate limits at the reverse proxy or configure trusted forwarded headers carefully before launch.
- **No server-side inference timeout:** Long CPU inference calls rely on client-side `AbortSignal` timeouts (`30s` translate/TTS, `90s` transcribe).
- **History endpoints are not rate-limited:** Only `/api/v1/translate`, `/api/v1/transcribe`, and `/api/v1/tts` currently have rate-limit dependencies.
- **No authentication:** Any client that discovers the backend URL can consume CPU within rate limits. Gate access at the reverse proxy if needed.
- **Single-node SQLite:** Suitable for one VPS/worker; scaling to multiple replicas requires migrating away from local SQLite and in-memory rate limiting.
- **Piper license:** `piper-tts` is `GPL-3.0-or-later`; confirm license compatibility before closed-source commercial redistribution.
- **Serverless / ephemeral PaaS incompatibility:** Serverless functions and sleeping free tiers lack the persistent disk and RAM needed for local IndicTrans2 + Whisper + SQLite.
