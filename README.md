# ARCANA Knowledge Base

A Neo4j knowledge graph service for document question answering. It ingests documents and meeting transcripts, links them into a graph, and answers questions with citations using hybrid Graph + Vector retrieval (GraphRAG).

> Built around a government knowledge-management use case. The original documents, transcripts, and evaluation sets are confidential and **not included**. To run this project, supply your own data.

## Features

- Ingestion of PDF, DOCX, PPTX, XLSX, CSV, TXT, and Markdown
- Hierarchical chunking linked to organizations, units, tags, and references in Neo4j
- Hybrid retrieval combined with reciprocal rank fusion, plus cross-document retrieval
- FastAPI service and Streamlit chat UI
- Optional answer generation through Groq

## Tech stack

Python, Neo4j 5 (APOC), FastAPI, Streamlit, sentence-transformers, Docker Compose

## Quick start

1. Copy `.env.example` to `.env` and set `NEO4J_PASSWORD`. To generate answers, also set `USE_LLM=true` and `GROQ_API_KEY`.
2. Add your own data (see [Using your own data](#using-your-own-data)).
3. Start Neo4j: `docker compose --profile local-db up -d neo4j`
4. Load the data: `docker compose run --rm loader`
5. Start the API and UI: `docker compose up -d kb-api streamlit-ui`

API docs: <http://localhost:8000/docs> · UI: <http://localhost:8501> · Neo4j Browser: <http://localhost:7474>

## Using your own data

| Content | Location |
|---|---|
| Document catalog and seed Q&A | `data/bappenas/metadata_bappenas.json`, `seed_qa.json` |
| Source documents | `data/bappenas/documents/` |
| Transcripts and matching metadata | `data/notetaker/markdown/`, `data/notetaker/json/` |

These paths are ignored by git. Evaluation scripts need your own golden set (`evaluation/golden_set_*.json`).

## API

`POST /kb/ask`, `POST /kb/retrieve/cross-document`, `GET /kb/questions`, `GET /kb/entities`, `POST /kb/feedback`, `GET /kb/health`

Authentication is off by default. Set `KB_API_AUTH_REQUIRED=true` and `KB_API_KEY` before exposing the service.

## Documentation

[Architecture](docs/ARCHITECTURE.md) · [Graph contract](docs/GRAPH_CONTRACT.md) · [Cross-document retrieval](docs/CROSS_DOCUMENT_RETRIEVAL.md)