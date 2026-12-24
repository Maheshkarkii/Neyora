# Neyora Deployment Guide

> **Status:** Prepared for deployment review. No cloud resources have been provisioned yet.

## 1. Measured Resource Footprint

| Component | Measured Disk | Runtime RAM | Notes |
| --- | ---: | ---: | --- |
| IndicTrans2 `en-indic` (dist-200M) | 1,055.3 MB (1.03 GB) | ~1.2 GB peak | Lazily loaded; evicted when switching directions |
| IndicTrans2 `indic-en` (dist-200M) | 878.8 MB (0.86 GB) | ~1.0 GB peak | Shares single-active-model slot (`KEEP_BOTH_MODELS_LOADED=false`) |
| `faster-whisper` `small` (INT8) | 927.4 MB (0.91 GB) | ~0.6–1.0 GB | Reused across requests |
| Piper `ne_NP-chitwan-medium` (ONNX) | 60.3 MB (0.06 GB) | ~0.1–0.2 GB | Very fast (~28–32× real-time on CPU) |
| **Total AI Models** | **2,921.8 MB (2.85 GB)** | — | Stored locally, excluded from Git |
| Python virtualenv (`backend/.venv`) | 1,096.3 MB (1.07 GB) | ~48 MB idle | Run with `--workers 1` to avoid duplicating models |
| Next.js production build (`.next`) | 79.0 MB (0.08 GB) | — | Static prerendered `/` and `/_not-found` |
| SQLite history (`backend/data/`) | <1 MB initially | negligible | Grows slowly with text only (no audio stored) |

### Minimum Practical Backend Server
- **CPU:** 2 vCPU minimum (**4 vCPU recommended** for concurrent STT + translation).
- **RAM:** 4 GB minimum (**8 GB recommended** for comfortable headroom with zero OOM risk).
- **Persistent Disk:** 15 GB minimum (40–80 GB NVMe standard on VPS plans).
- **Workers:** **Must run `--workers 1`** so all three models are loaded once in memory instead of duplicated per worker process.

## 2. Hosting Comparison

| Provider | Role | Current Pricing | RAM / CPU / Disk | Persistence & Caveats |
| --- | --- | --- | --- | --- |
| **Vercel** | Frontend (Next.js) | **Hobby:** `$0/mo` (non-commercial) / **Pro:** `$20/mo` | Managed CDN + SSR | Ideal for Next.js; cannot host Neyora's 2.85 GB backend models |
| **Hetzner Cloud VPS** | Backend (FastAPI + AI) | **CX22:** `~€3.79/mo` (2 vCPU, 4 GB, 40 GB NVMe) / **CX32:** `~€6.80/mo` (4 vCPU, 8 GB, 80 GB NVMe) | Dedicated always-on VM, full NVMe | **Best price/performance** for models + SQLite; requires basic Linux & reverse-proxy setup (HTTPS via Caddy/Nginx) |
| **Render** | Backend (Web Service) | Free (`512 MB`, sleeps) unusable; `1c-2g`: `$25/mo` (tight); **Pro `2c-4g`:** `$85/mo` + disk `$0.25/GB/mo` | Managed container | Easy deploys, but expensive for 4–8 GB RAM CPU ML workloads |
| **Railway** | Backend (Container) | Free (`0.5 GB`, sleeps) unusable; **Hobby:** `$5/mo` base + metered `$10/GB RAM/mo`, `$20/vCPU/mo`, `$0.15/GB volume/mo` | Flexible up to 48 GB / 48 vCPU | Always-on 4 GB RAM + 1 vCPU + 10 GB volume ≈ **`$61.50/mo`** metered (lower if idle usage scales down) |
| **Hugging Face Spaces** | Backend demo | **CPU Basic:** `$0` (2 vCPU, 16 GB RAM) / **Upgrade:** `$0.03/hr` (`~$22/mo`, 8 vCPU, 32 GB) | High RAM | Legacy persistent storage add-ons discontinued; ephemeral disk wipes SQLite unless paired with Storage Buckets; sleeps on idle |

*(Prices verified December 2026 from official provider pricing docs; taxes/VAT may apply and providers update tiers over time.)*

## 3. Recommended Architecture

- **Frontend:** **Vercel** (`Hobby` `$0/mo` for personal/testing, `Pro` `$20/mo` for commercial production)
  - Set `NEXT_PUBLIC_API_URL=https://api.your-domain.example`.
- **Backend:** **Hetzner Cloud VPS `CX32`** (4 vCPU, 8 GB RAM, 80 GB NVMe, `~€6.80/mo`) — or `CX22` (`~€3.79/mo`) for tight budgets.
  - Run FastAPI on `127.0.0.1:8000` behind an HTTPS reverse proxy (e.g., Caddy or Nginx + Let's Encrypt).
  - Keep models and SQLite DB under a persistent directory (e.g., `/srv/neyora/models/` and `/srv/neyora/data/neyora_history.db`).
  - Back up `/srv/neyora/data/neyora_history.db` daily (SQLite `.backup` command).
  - **Linux advantage:** On Linux, `IndicTransToolkit` installs its prebuilt native wheel automatically (already configured with `sys_platform != 'win32'` in `backend/pyproject.toml`).

```text
Browser (HTTPS)
   ├──► Vercel (Next.js frontend, CDN)
   └──► VPS Reverse Proxy (HTTPS, TLS termination)
            └──► Uvicorn (--workers 1, 127.0.0.1:8000)
                    ├── IndicTrans2 (lazy CPU FP32, /srv/neyora/models/indictrans2)
                    ├── faster-whisper small INT8 (/srv/neyora/models/whisper)
                    ├── Piper ne_NP-chitwan-medium (/srv/neyora/models/tts/piper)
                    └── SQLite history (/srv/neyora/data/neyora_history.db)
```

## 4. Production Configuration & Startup Command

1. Copy [backend/.env.production.example](../backend/.env.production.example) to `backend/.env` and set your exact frontend HTTPS origin(s) in `CORS_ORIGINS` (wildcards are stripped when `APP_ENV=production`).
2. Download all local models once into `/srv/neyora/models/` (never commit weights to Git):
   - IndicTrans2 `en-indic` & `indic-en` via `scripts/download_indictrans2.py` (requires your `HF_TOKEN`).
   - Whisper `small` (downloaded lazily on first request into `STT_DOWNLOAD_ROOT`, or pre-warmed once).
   - Piper `ne_NP-chitwan-medium.onnx` & `.onnx.json` into `/srv/neyora/models/tts/piper/`.
3. Start the backend with **exactly 1 worker**:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

4. Configure your platform health probe to hit `GET /health` (returns `200 OK` immediately without loading any ML models, exposing only `status`, `device`, and per-model `available`/`loaded` booleans — no filesystem paths).
5. On Vercel, set `NEXT_PUBLIC_API_URL` (see [frontend/.env.production.example](../frontend/.env.production.example)) and deploy `frontend/` as the root directory.

## 5. Remaining Deployment Risks

- **Reverse-proxy client IP:** FastAPI's in-memory rate limiter reads `request.client.host`. Behind a reverse proxy, add trusted proxy `X-Forwarded-For` handling (`--proxy-headers --forwarded-allow-ips=127.0.0.1` in Uvicorn) or enforce rate limits at Caddy/Nginx.
- **No authentication / public exposure:** Anyone who discovers the API URL can consume CPU within rate limits. Add reverse-proxy basic auth or API-key gating if restricting access before public launch.
- **SQLite single-node limit:** Works well for single-VPS personal/small-team usage; migrate to PostgreSQL only if running multiple backend replicas.
- **Piper `GPL-3.0-or-later` package license:** Acceptable for open-source/personal deployments; evaluate Azure AI Speech or Google Cloud TTS if distributing commercially under a closed license.
- **HF Spaces / serverless incompatibility:** Avoid serverless functions or sleeping free-tier PaaS for the backend—they either run out of RAM or lose SQLite history on restart.
