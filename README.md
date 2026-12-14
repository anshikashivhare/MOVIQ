# MOVIQ

**AI-Powered Unified Multimodal Urban Mobility Platform**

**Pilot City:** Bhopal, Madhya Pradesh, India

---

## Project Overview

**MOVIQ** is an AI-powered unified multimodal urban mobility platform built to unify urban public transit, intermediate public transport, and last-mile connections into a single intelligent mobility ecosystem. Designed around the transit landscape of **Bhopal, Madhya Pradesh, India**, MOVIQ focuses on multimodal route planning, predictive arrival estimation, spatiotemporal demand forecasting, and operational visibility for commuters and transit planners.

## Architecture & Design Principles

- **Clean Monorepo Separation:** Frontend, backend API, routing engine, ML lifecycle, data pipelines, documentation, and cross-module tests are isolated into dedicated top-level modules.
- **Single Frontend Routing System:** Uses **Next.js App Router** (`frontend/src/app/`) exclusively—avoiding competing routing conventions.
- **Strict Backend Layering:** API transport (`api/v1/`), domain/ORM models (`models/`), validation (`schemas/`), business services (`services/`), graph routing (`routing/`), ML pipeline (`ml/`), and persistence (`database/`) remain decoupled.
- **Modular ML Lifecycle:** Machine learning workflows are structured cleanly into `preprocessing/`, `features/`, `training/`, `evaluation/`, and `prediction/`.
- **Data Isolation:** Synthetic test datasets (`data/raw/synthetic/`) and verified real datasets (`data/raw/real/`) are strictly separated and excluded from version control.

## Main Modules

| Module | Path | Responsibility |
| --- | --- | --- |
| **Frontend Client** | `frontend/` | Next.js App Router UI, interactive Leaflet/OpenStreetMap views, dashboards, hooks, and typed API clients. |
| **Backend API & Core** | `backend/app/api/v1/`, `core/`, `schemas/`, `services/` | Versioned FastAPI endpoints, Pydantic validation, application settings, and service orchestration. |
| **Multimodal Routing** | `backend/app/routing/` | Multimodal transit graph construction and shortest-path computation using NetworkX (Dijkstra, A*). |
| **ML Pipeline** | `backend/app/ml/` | End-to-end ETA prediction and demand forecasting across preprocessing, features, training, evaluation, and inference. |
| **Database & Geospatial** | `backend/app/database/`, `models/` | PostgreSQL + PostGIS persistence models, spatial queries, and database session management. |
| **Integrations & Utils** | `backend/app/integrations/`, `utils/` | External transit feed adapters and shared backend helper utilities. |
| **Data Storage** | `data/` | Isolated storage layout for synthetic, verified real, processed, and external datasets (ignored in Git). |
| **Data Scripts** | `scripts/` | Offline `data_ingestion/` and `data_validation/` utilities. |
| **Documentation** | `docs/` | Technical notes for `architecture/`, `api/`, `ml/`, and `data/`. |
| **Tests** | `tests/`, `backend/tests/` | End-to-end monorepo tests and backend unit/integration test suites. |

## Technology Stack

- **Frontend:** Next.js (App Router), React, TypeScript, Tailwind CSS, Leaflet, OpenStreetMap
- **Backend:** Python, FastAPI, Pydantic
- **Database:** PostgreSQL, PostGIS
- **Machine Learning:** Pandas, NumPy, Scikit-learn, XGBoost
- **Routing & Graph Algorithms:** NetworkX, Dijkstra, A*
- **Geospatial Processing:** GeoPandas, Shapely
- **Optional Future Technologies:** Redis, FastAPI WebSockets, Docker

## Repository Structure

```text
MOVIQ/
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── app/
│   │   ├── components/
│   │   ├── dashboard/
│   │   ├── maps/
│   │   ├── services/
│   │   ├── hooks/
│   │   ├── types/
│   │   └── styles/
│   ├── package.json
│   ├── tsconfig.json
│   └── README.md
│
├── backend/
│   ├── app/
│   │   ├── api/v1/
│   │   ├── core/
│   │   ├── models/
│   │   ├── schemas/
│   │   ├── services/
│   │   ├── routing/
│   │   ├── ml/
│   │   │   ├── preprocessing/
│   │   │   ├── features/
│   │   │   ├── training/
│   │   │   ├── evaluation/
│   │   │   └── prediction/
│   │   ├── database/
│   │   ├── integrations/
│   │   ├── utils/
│   │   ├── __init__.py
│   │   └── main.py
│   ├── tests/
│   ├── requirements.txt
│   └── README.md
│
├── data/
│   ├── raw/
│   │   ├── synthetic/
│   │   └── real/
│   ├── processed/
│   ├── external/
│   └── README.md
│
├── docs/
│   ├── architecture/
│   ├── api/
│   ├── ml/
│   └── data/
│
├── scripts/
│   ├── data_ingestion/
│   └── data_validation/
│
├── tests/
├── .env.example
├── .gitignore
├── README.md
└── docker-compose.yml
```

---

> **Project Status:** Repository architecture initialized. No application logic, datasets, or trained ML artifacts are included in this initial setup.
