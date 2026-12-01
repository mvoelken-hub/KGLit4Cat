# KGLit4Cat Frontend

A React/Vite workflow UI for the KGLit4Cat metadata extraction pipeline.

## Quick Start

Use the `kglit4cat` CLI from the repository root:

```bash
kglit4cat up      # Production mode (frontend served via nginx in Docker)
kglit4cat dev     # Development mode (frontend runs locally with Vite hot reload)
```

See the root [`README.md`](../README.md) for full setup instructions and prerequisites.

## Run locally without Docker

```bash
cd frontend
npm install
npm run dev
```

By default the frontend calls `/api/v1`. The Vite dev server proxies these requests to `VITE_PROXY_TARGET` (default `http://127.0.0.1:8000`), and the Docker image serves them through the nginx proxy (`API_PROXY_TARGET`). To call a backend on another origin directly, set `VITE_API_BASE_URL`, for example in a local environment file:

```bash
VITE_API_BASE_URL=http://127.0.0.1:8000/api/v1
```

## Current scope

The home page follows the extraction workflow:

1. Upload a dataset ZIP, inspect its files, and create chunks.
2. Run the initial file understanding.
3. Extract chunk evidence.
4. Select, register, or remove an extraction profile; generate, validate, and curate the profile document, with draft downloads.
5. Run vocabulary grounding and validation, with knowledge-graph downloads; vocabularies are managed in this step.

The sidebar shows the Ollama runtime settings and the context budget. Runtime edits apply to future calls only and reset when the API restarts.
