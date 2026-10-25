# 🔍 RootLens: An Evidence-Grounded AI Platform for Root Cause Analysis in Microservices

> **Graduation Project 2026–2027** | Faculty of Computer and Information Sciences, Ain Shams University (FCIS ASU)  
> **Department:** Information Systems  
> **Supervisor:** Dr. Soha Nabil

---

## 📌 Executive Summary

Modern microservice architectures introduce severe operational complexity. When a failure occurs, cascading alerts across dozens of services lead to **alert fatigue** and prolonged **Mean Time to Resolution (MTTR)**.

**RootLens** is an end-to-end, web-based Root Cause Analysis (RCA) platform designed to ingest multi-source telemetry (time-series metrics, system logs, and dependency topologies) and pinpoint the exact root-cause service. Uniquely, RootLens pairs large language model (LLM) summaries with **synthesized evidence packets** and an automated **Evidence Validator**, guaranteeing that all diagnostic claims are grounded in factual metrics and logs without hallucination.

---

## ✨ Key Features

- **Multi-Source Telemetry Analysis:** Ingests and standardizes time-series metrics (`Parquet`/`JSON`), system logs, and microservice call topologies (`YAML`/`JSON`).
- **Graph-Aware Anomaly Ranking:** Uses **NetworkX** directed graphs and **Personalized PageRank** over robust $Z$-score metric anomalies and log template error signals to identify top candidate services.
- **Evidence-Grounded AI Summaries:** Generates natural language summaries citing structured evidence packets (`[P1]`, `[P2]`) with confidence scoring.
- **Evidence Validator (Anti-Hallucination):** Automatically parses and verifies every numerical and metric assertion made by the LLM against source telemetry data before presentation.
- **Data Leakage Safeguard:** Strict database schema isolation (`labels` schema) preventing the RCA engine from accessing benchmark ground-truth data during analysis.
- **Evaluation Dashboard:** Built-in benchmarking harness for comparing RootLens against baselines across Top-$k$ and Avg@5 metrics.

---

## 🛠️ Tech Stack & Architecture

- **Frontend:** React, Vite, TypeScript, Tailwind CSS, Recharts / ECharts, Cytoscape.js / React Flow.
- **Backend:** Python 3.12, FastAPI, Pydantic v2, SQLAlchemy 2.0, Alembic, JWT Authentication.
- **Data & RCA Engine:** Pandas, NetworkX, RCAEval Utility, OpenAI API / Local Ollama integration.
- **Database:** PostgreSQL (dual-schema for runtime engine and restricted label store).
- **DevOps & Infrastructure:** Docker & Docker Compose, GitHub Actions (CI/CD), Pytest.

---

## 📂 Repository Structure

```text
rootlens/
├── .github/workflows/       # GitHub Actions CI/CD pipelines
├── backend/                  # FastAPI backend application & RCA engine
│   ├── app/
│   │   ├── api/v1/           # REST API routes (Auth, Datasets, Incidents, Runs, Eval)
│   │   ├── core/             # Security, JWT, DB session & Pydantic config
│   │   ├── db/               # SQLAlchemy models & Alembic migrations
│   │   ├── engine/           # Loaders, Analytics, NetworkX Graph, LLM & Validator
│   │   └── main.py           # FastAPI entrypoint
│   ├── tests/                # Unit, API, and Role-Based Access tests
│   └── Dockerfile
├── frontend/                 # React + Vite frontend application
│   ├── src/                  # Components, Pages, API Client, Routes, Types
│   └── Dockerfile
├── data/                     # Local data storage (Ignored by Git)
├── docs/                     # Architectural decisions, API examples, & evaluation plans
├── docker-compose.yml        # Multi-container orchestration
├── .env.example              # Environment configuration template
└── README.md                 # Project documentation
```
