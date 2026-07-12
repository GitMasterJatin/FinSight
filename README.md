# FinSight — AI Financial Document Analyst

An agentic RAG application: upload annual reports or filings (PDF), ask questions in plain
English, and get cited answers grounded in the documents — with live market data pulled in
when the question needs it.

**Stack:** FastAPI · Claude API (tool use + adaptive thinking + streaming) · ChromaDB · yfinance

## How it works

```
Browser ──SSE──▶ FastAPI ──▶ Agent loop (Claude claude-opus-4-8)
                                │
                    ┌───────────┼──────────────┐
             search_documents  list_documents  get_stock_data
                    │                              │
              ChromaDB (local                 Yahoo Finance
              MiniLM embeddings)
```

1. **Ingestion** — PDFs are parsed page-by-page (`pypdf`), split into ~1400-char overlapping
   chunks at sentence boundaries, and embedded into a persistent ChromaDB collection with
   `{doc, page}` metadata so every answer can cite its source page.
2. **Agent loop** — each chat turn runs a manual tool-use loop: Claude streams its answer;
   when it emits `tool_use` blocks, the backend executes them (vector search / market data),
   feeds results back, and continues until `end_turn`. Text deltas and tool calls stream to
   the browser as Server-Sent Events.
3. **Citations** — the system prompt requires `(DocName, p. N)` citations for every
   document-derived claim, and the search tool returns page metadata to make that possible.

## Run it

```bash
cd finsight
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env   # add your ANTHROPIC_API_KEY

uvicorn app.main:app --reload
# open http://localhost:8000
```

First document upload downloads a small local embedding model (one-time, ~80 MB).

## Design decisions (interview talking points)

- **Chunking**: fixed-size with overlap, breaking at sentence boundaries — overlap prevents
  answers being split across chunk edges; page-level metadata enables citations.
- **Local embeddings** (all-MiniLM-L6-v2 via Chroma): zero embedding cost, no second API
  dependency; trade-off is lower retrieval quality than large hosted embedders.
- **Manual agent loop instead of the SDK tool runner**: needed per-token streaming to the
  browser between tool calls.
- **Strict tool schemas** (`strict: true`, `additionalProperties: false`): guarantees the
  model's tool inputs validate, so executors don't need defensive parsing.
- **Hallucination control**: retrieval-grounded prompting + mandatory citations + explicit
  "say so if the documents don't contain the answer" instruction.

## Possible extensions

- Compare mode: ask one question across multiple companies' reports side by side
- Table extraction from PDFs (financial statements) into structured data
- Evaluation harness: golden Q&A pairs per document, measure retrieval hit-rate
- Auth + per-user document collections; Postgres/pgvector instead of Chroma
