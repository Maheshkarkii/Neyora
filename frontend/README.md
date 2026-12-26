# Neyora Frontend

Next.js (App Router, TypeScript, Tailwind CSS) client for Neyora's English ↔ Nepali AI translation workspace.

## Setup

```powershell
npm install
Copy-Item .env.example .env.local
```

Configure `NEXT_PUBLIC_API_URL` in `.env.local` (default: `http://localhost:8000`).

## Scripts & Verification

```powershell
npm run dev                 # Start development server at http://localhost:3000
npx tsc --noEmit            # TypeScript type check
npm run lint                # ESLint check
node --test tests/*.test.mjs  # Run unit/client tests (no "test" script in package.json)
npm run build               # Production build
npm run start               # Serve production build
```

## Notes

- Fonts (`Geist`, `Geist_Mono`, `Noto_Sans_Devanagari`) are configured in `app/layout.tsx`.
- English TTS uses the browser Web Speech API (`lib/tts.ts`). Nepali TTS calls the backend Piper endpoint (`POST /api/v1/tts`).
- See the root [README.md](../README.md), [docs/architecture.md](../docs/architecture.md), and [docs/api.md](../docs/api.md) for full details.
