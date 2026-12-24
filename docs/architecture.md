# Neyora Architecture

## Overview

Neyora is structured as a decoupled monorepo for an English ↔ Nepali AI translation application. At this stage, only the foundation is implemented—no model weights, translation endpoints, database, or authentication exist yet.

## Directory Responsibilities

| Path | Responsibility |
| --- | --- |
| `frontend/` | Standalone Next.js (App Router) + TypeScript + Tailwind CSS client. Communicates with the backend via HTTP using `NEXT_PUBLIC_API_BASE_URL`. |
| `frontend/app/` | App Router pages, layouts, and global styles. |
| `frontend/components/` | Reusable UI components. |
| `frontend/hooks/` | Custom React hooks. |
| `frontend/lib/` | API client helpers, configuration, and shared frontend utilities. |
| `frontend/types/` | Shared TypeScript interfaces and types. |
| `backend/` | Standalone Python FastAPI service configured via `pyproject.toml` and `.env`. |
| `backend/app/api/` | HTTP route definitions (currently only `GET /api/health`). |
| `backend/app/core/` | Environment settings and core application infrastructure. |
| `backend/app/models/` | Pydantic request/response schemas and future domain models. |
| `backend/app/services/` | Business logic and future AI4Bharat IndicTrans2 inference service. |
| `backend/app/utils/` | Shared helper functions. |
| `backend/tests/` | Automated backend tests (`pytest`). |
| `research/custom_transformer/` | Experimental custom Transformer work, kept separate from production code. |
| `scripts/` | Development and future model utility scripts. |
| `docs/` | Technical documentation and architectural decisions. |

## Separation of Concerns

- **Frontend / Backend Independence:** The two apps have separate dependency manifests, `.env` files, and `.gitignore` rules.
- **Research Isolation:** Custom Transformer experiments in `research/custom_transformer/` must never be imported by `backend/app/`.
- **Future Model Integration:** AI4Bharat IndicTrans2 (via PyTorch, listed as the optional `ml` extra in `backend/pyproject.toml`) will live behind `backend/app/services/` in a later stage.
