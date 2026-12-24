# Neyora

Modern English ↔ Nepali AI translation application.

> **Status:** Foundation setup only. AI4Bharat IndicTrans2 integration and translation endpoints are planned for a later stage.

## Project Structure

```text
neyora/
├── frontend/                     # Next.js (App Router), TypeScript, Tailwind CSS
├── backend/                      # Python, FastAPI backend (PyTorch planned for inference)
├── research/
│   └── custom_transformer/       # Isolated custom Transformer research
├── scripts/                      # Development and model utility scripts
├── docs/                         # Technical documentation
├── .env.example                  # Root environment variable reference
└── .gitignore
```

See [docs/architecture.md](docs/architecture.md) for architecture details, [docs/model.md](docs/model.md) for model setup, and [docs/deployment.md](docs/deployment.md) for deployment research and production configuration.

## Tech Stack

- **Frontend:** Next.js (App Router), TypeScript, Tailwind CSS
- **Backend:** Python, FastAPI, Pydantic Settings (PyTorch reserved for future inference)
- **Planned Model:** AI4Bharat IndicTrans2 (not yet integrated; no weights included)

## Setup

### Backend (FastAPI)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
```

Run the API server:

```powershell
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Verify health endpoint: `http://localhost:8000/api/health` (OpenAPI docs at `http://localhost:8000/docs`).

Run backend tests:

```powershell
pytest
```

> **Note:** PyTorch is listed as an optional `ml` extra in `backend/pyproject.toml` (`pip install -e ".[ml]"`) and is intentionally not installed during foundation setup.

### Frontend (Next.js)

```powershell
cd frontend
npm install
Copy-Item .env.example .env.local
```

Run the development server:

```powershell
npm run dev
```

Open `http://localhost:3000`.
