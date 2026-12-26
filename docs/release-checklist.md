# Neyora Release Checklist

> **Current Overall Status:** **Ready for local / personal / demo use** · **Not ready for public multi-user production** without addressing the blockers marked `[ ]` below (authentication/access control, proxy-aware rate limiting, legal review, Linux/cloud deployment verification, and real-device voice QA).

Legend: `[x]` verified during Stages 16–20 · `[ ]` outstanding manual/pre-deployment requirement

---

## 1. Local Installation Verification
- [x] Python `>=3.11` environment verified (`backend/.venv`, Python `3.13.13` on Windows).
- [x] Backend dependencies (`fastapi`, `uvicorn`, `pydantic-settings`, `ml`, `stt`, `tts`, `dev`, `eval`) installed and importable (`piper_tts`, `faster_whisper`, `torch`, `transformers`, `av`).
- [x] Node.js & npm verified (`v24.16.0` / `11.15.0`) and `frontend/node_modules` installed.
- [ ] Clean-machine install test from scratch (Windows & Linux target host).
- [ ] Verify native `IndicTransToolkit>=1.1` wheel installation on Linux (`sys_platform != 'win32'`).

## 2. Model Download Verification
- [x] IndicTrans2 `en-indic` (`ai4bharat/indictrans2-en-indic-dist-200M`) verified present locally (`available: true`).
- [x] IndicTrans2 `indic-en` (`ai4bharat/indictrans2-indic-en-dist-200M`) verified present locally (`available: true`).
- [x] Piper Nepali voice (`ne_NP-chitwan-medium.onnx` + `.onnx.json`) present and producing valid `22050 Hz` WAV audio.
- [x] `faster-whisper` `small` (INT8) cached locally and transcribing audio.
- [ ] Pre-download and verify all models on the target production persistent volume (never committed to Git).
- [ ] Confirm filesystem permissions restrict write access on `INDICTRANS_*_PATH` (required because `trust_remote_code=True`).

## 3. Environment Configuration
- [x] `.env.example`, `backend/.env.example`, `backend/.env.production.example`, and `README.md` verified to have 100% parity with `Settings.model_fields`.
- [x] Production wildcard CORS stripping verified (`APP_ENV=production`).
- [ ] Create real `backend/.env` and frontend hosting env (`NEXT_PUBLIC_API_URL`) on target deployment hosts (never commit `.env` files).
- [ ] Confirm exact HTTPS origins in `CORS_ORIGINS` (no `localhost` or `*` in production).

## 4. Backend & Frontend Startup
- [x] FastAPI starts with `--workers 1`; `GET /health` and `GET /api/health` return `200 OK` without loading ML models.
- [x] Next.js production build (`npm run build`) succeeds and serves static `/` and `/_not-found`.
- [ ] Configure process supervisor (e.g., `systemd`) for automatic restart on crash/reboot on the target VPS.

## 5. Translation Testing (Both Directions)
- [x] EN → NE and NE → EN verified with live IndicTrans2 and 100-example `sacrebleu` evaluation (`evaluation/results_stage17.json`).
- [x] Short text, long paragraphs (`>280` chars chunking), numbers, comma-grouped Western/South Asian numbers, short clock times (`3:00`, `5:00`), dates, URLs, IP URLs, emails, and Devanagari Unicode verified.
- [x] Beam-search alternatives, language swap, sample preview clearing stale alternatives, empty/oversized input rejection (`422`), and failed-inference placeholder queue reset verified.
- [ ] Human native-speaker spot review of translation quality for your target domain (especially idioms, honorifics, mixed-script input, and polarity-sensitive sentences like `ne-13`).

## 6. Voice Testing
- [x] Live `POST /api/v1/tts` (Piper Nepali) verified (`200`, `audio/wav`, `X-Audio-Duration`, `X-Audio-Sample-Rate`, CORS).
- [x] Live `POST /api/v1/transcribe` (faster-whisper) verified with Piper Nepali WAV, corrupt WAV (`400`), unsupported MIME (`415`), empty audio (`400`), and invalid language (`422`).
- [x] Permission denied, missing device, and duplicate rapid double-click guards verified in headless Chrome (mocked `getUserMedia`).
- [x] Automated tests cover Web Speech API voice selection, pause/resume/stop, abort forwarding, and partial-result preservation.
- [ ] **Physical microphone test:** grant, deny, unplug, record, stop, and cancel in `AudioRecorder` and `VoiceWorkflowBar`.
- [ ] **Live human speech STT:** English and Nepali recordings with realistic room noise.
- [ ] **Audible playback test:** Piper Nepali WAV and browser English Web Speech API (pause/resume/stop/replay, missing voice, autoplay blocking, unmount cleanup).

## 7. Browser Compatibility
- [x] Google Chrome `159.0.8154.113` (headless CDP): `28/28` checks passed, zero console/page errors.
- [ ] Interactive visual & functional check in **Microsoft Edge**.
- [ ] Interactive visual & functional check in **Firefox**.
- [ ] Interactive visual & functional check in **Safari** (desktop & iOS, especially `MediaRecorder` MIME types and Web Speech API).

## 8. Responsive Layout
- [x] No horizontal overflow verified in headless Chrome at `1440x900` (desktop), `768x1024` (tablet), and `375x812` (mobile).
- [x] Screenshots reviewed visually for desktop light/dark, desktop EN→NE alternatives, tablet stacked layout, mobile layout, and mobile open sidebar drawer.
- [ ] Verify on physical phone/tablet screens (soft keyboard open, safe-area insets, touch target sizing).

## 9. Accessibility
- [x] Skip link (`#main-translator`) focused on first `Tab`.
- [x] All buttons and form controls have accessible names/labels; single `<h1>`; ARIA live regions present.
- [x] `Escape` closes mobile sidebar drawer and history rename mode; closed mobile sidebar hidden from tab order (`visibility: hidden`).
- [x] Light/dark theme toggles, sets `color-scheme`, persists to `localStorage`, and survives reload.
- [ ] Screen-reader pass (NVDA / Windows Narrator / VoiceOver) verifying `aria-live` announcements for loading, errors, copy feedback, and voice stages.

## 10. Security
- [x] No secrets, tokens, `.env`, weights, or SQLite DBs tracked in Git (`git ls-files` scan clean).
- [x] Security headers (`nosniff`, `DENY`, `no-referrer`, `microphone=(self)`) verified.
- [x] Parameterized SQLite queries, bounded file uploads (`max_bytes + 1`), temp file cleanup, and client-safe error messages verified.
- [ ] **Blocker for public launch:** Add authentication or reverse-proxy access gating if exposing publicly (current app has no auth and shares one SQLite history across all callers).
- [ ] **Blocker for public launch:** Configure proxy-aware rate limiting (Caddy/Nginx limit or trusted `--forwarded-allow-ips=127.0.0.1`) so users behind a proxy do not share one `127.0.0.1` bucket.
- [ ] Add rate limiting on `/api/v1/history` if exposed publicly.
- [ ] Add HSTS (at HTTPS proxy) and review CSP policy (note inline theme-init script in `frontend/app/layout.tsx`).
- [ ] Run online dependency vulnerability scans (`pip-audit` / `npm audit`) prior to public release.
- [ ] Schedule periodic cleanup of orphaned `neyora_stt_*` temp files on the host in case of hard crashes.

## 11. Licensing
- [x] IndicTrans2 checkpoints verified **MIT** (`Copyright (c) AI4Bharat`); gated access terms accepted on Hugging Face.
- [x] Piper Nepali voice `ne_NP-chitwan-medium` dataset verified **CC0** (finetuned from **CC0** `rdh` base model).
- [x] `piper-tts` `1.9.2` verified **`GPL-3.0-or-later`** (copyleft).
- [x] Python & npm direct dependency licenses inventoried (MIT, BSD-3-Clause, Apache-2.0, ISC, plus `regex` `CNRI-Python`).
- [ ] **Legal review before commercial/closed redistribution:** Confirm `piper-tts` (`GPL-3.0-or-later`), `IndicTransToolkit` (Linux install), `Systran/faster-whisper-small` model weights, and `regex` (`CNRI-Python`) obligations.
- [ ] Add a root `LICENSE` file for the Neyora repository itself.

## 12. Backup & Recovery
- [x] SQLite persistence across repository restart and concurrent thread writes verified locally.
- [ ] Configure automated daily SQLite backup (`.backup` command) on persistent storage.
- [ ] Test restoring a backup into a clean instance and verify `/api/v1/history` integrity.

## 13. Deployment
- [x] Deployment guide documented ([docs/deployment.md](deployment.md)).
- [ ] Provision VPS (recommended `4 vCPU`, `8 GB RAM`, `40–80 GB NVMe`) and frontend host.
- [ ] Configure TLS/HTTPS reverse proxy (Caddy or Nginx) with request body cap `>=12M` and read timeout `>=90s`.
- [ ] Smoke-test live HTTPS origin, CORS, `/health`, translation, STT, TTS, and history end-to-end.

## 14. Post-Deployment Monitoring
- [ ] Configure uptime monitoring against `GET /health`.
- [ ] Monitor RAM/CPU/disk usage (watch peak IndicTrans2 + Whisper RAM and SQLite growth).
- [ ] Configure log rotation and verify server logs do not retain sensitive user text longer than intended (note: corrupted-audio decode warning logs the temp path server-side).
- [ ] Track `429` rate-limit responses and `5xx` error rates.
