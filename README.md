## AI Enterprise Operations Copilot

This project is a full-stack implementation of an internal AI assistant for enterprise operations, built with:

- **Backend**: `FastAPI` + `SQLite`
- **AI**: Google **Gemini** (text + embeddings) + **Pinecone** (vector database)
- **Frontend**: `Streamlit`

It demonstrates:

- **RAG knowledge assistant** over uploaded documents
- **AI ticket workflow automation** (classification & prioritisation)
- A simple **agent layer** for tool-based reporting over tickets

---

### 1. Setup

From the project root:

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows

pip install -r requirements.txt
```

Create a `.env` file (or set environment variables another way) with:

```bash
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL_NAME=gemini-1.5-flash
GEMINI_EMBEDDING_MODEL=models/text-embedding-004

PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX_HOST=your-pinecone-index-host  # e.g. your-index-xxxx.svc.aped-xxxxx-0.pinecone.io
PINECONE_NAMESPACE=enterprise-docs

ENVIRONMENT=development
DATABASE_URL=sqlite:///./app.db
SIMILARITY_THRESHOLD=0.75
```

> **Note**: You must create a Pinecone index in the Pinecone console and copy its **Index host** into `PINECONE_INDEX_HOST`. The backend uses the gRPC client (`pinecone-client[grpc]`).

---

### 2. Running the Backend (FastAPI)

From the project root:

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

- Open `http://localhost:8000/docs` for interactive API docs.
- Health check: `GET http://localhost:8000/health`

On startup, the backend:

- Creates SQLite tables (`documents`, `tickets`, `ai_logs`)
- Configures CORS for local Streamlit access

---

### 3. Running the Frontend (Streamlit)

From the project root:

```bash
set BACKEND_URL=http://localhost:8000  # PowerShell: $env:BACKEND_URL="http://localhost:8000"
streamlit run frontend/app.py
```

The sidebar provides:

- **Health**: Checks backend `/health`.
- **Upload Documents**: Upload PDFs / text files to feed the RAG index.
- **Knowledge Assistant**: Ask questions strictly answered from uploaded docs.
- **Submit Ticket**: Create tickets that the AI auto-classifies & prioritises.
- **Ticket Dashboard**: View ticket table and summary charts.
- **AI Agent**: Run commands like “Generate weekly high-priority ticket summary.”

---

### 4. RAG Workflow (Module 1)

**Backend endpoints:**

- `POST /api/rag/upload`
  - Accepts `UploadFile` (PDF or text).
  - Extracts text (via `pypdf` for PDFs).
  - Chunks text into overlapping windows.
  - Generates **Gemini embeddings** (`models/text-embedding-004`) for each chunk.
  - Upserts vectors + metadata into **Pinecone** (namespace `PINECONE_NAMESPACE`).
  - Records an `ai_logs` entry for observability.

- `POST /api/rag/query`
  - Embeds the question as a **retrieval query**.
  - Queries Pinecone (`top_k` adjustable).
  - Applies a **similarity threshold** (`SIMILARITY_THRESHOLD`):
    - If no matches or below threshold → returns “Insufficient information” with sources/context.
  - Builds a context string from retrieved chunks.
  - Calls **Gemini** (`GEMINI_MODEL_NAME`) with strict guardrails:
    - “Answer only from the provided context. If not present, say ‘Insufficient information.’”
  - Returns answer, context, and source citations + logs scores in `ai_logs`.

---

### 5. Ticket Workflow Automation (Module 2)

**Backend endpoints:**

- `POST /api/tickets`
  - Accepts `{title, description}`.
  - Calls Gemini to classify into:
    - `category` (IT, HR, Finance, Infrastructure, General)
    - `priority` (Low, Medium, High, Critical)
    - `summary`
    - `suggested_response`
  - Robust JSON parsing with fallback classification if the LLM output is malformed.
  - Persists a `Ticket` row in SQLite.
  - Logs classification to `ai_logs`.

- `GET /api/tickets`
  - Returns all tickets (optionally filtered by `status`).

- `GET /api/tickets/stats`
  - Returns:
    - `total_open`
    - `by_priority` counts
    - `by_category` counts
  - Used by the Streamlit dashboard for bar charts.

---

### 6. Agent Layer (Module 3)

**Backend endpoint:**

- `POST /api/agent/command`
  - Currently supports commands like:
    - “Generate weekly high-priority ticket summary.”
  - Workflow:
    - Detects weekly/high-priority intent with simple heuristics.
    - Tool: queries the `tickets` table for last 7 days with `High`/`Critical` priority.
    - Computes stats (`total_high_critical`, `by_category`) and serialises ticket summaries.
    - Calls Gemini to generate an **executive summary** narrative.
    - Returns `summary` + structured `data` for UI / further tooling.
    - Logs the event and summary snippet in `ai_logs`.

This provides a starting point for richer agent-style orchestration (additional tools, intents, and workflows can be plugged in).

---

### 7. Observability & Reliability

- All AI-related flows (`RAG`, `tickets`, `agent`) log to the `ai_logs` table.
- RAG includes:
  - **Similarity thresholding** and explicit “Insufficient information” path.
  - Source citations and raw context returned to the frontend.
- Ticket classification and agent commands:
  - Catch and log Gemini/Pinecone/API failures.
  - Provide safe fallbacks to avoid backend crashes.

If the backend configuration is incomplete (e.g. missing API keys), the FastAPI app still starts and returns clear `HTTP 500` errors for affected endpoints instead of crashing on import.

---

### 8. Extending the System

- Add more tool-like functions to the agent (e.g. ticket auto-closure suggestions, SLA breach detection).
- Add authentication and role-based access control for multi-tenant setups.
- Wire logs into external observability (Prometheus/Grafana, etc.).

