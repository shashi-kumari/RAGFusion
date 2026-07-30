# hybrid-search-engine

Production-ready enterprise RAG backend using Hybrid Search (BM25 + FAISS), CrossEncoder reranking, and citation-aware grounded answers.

## Features

- FastAPI service with clean architecture modules
- Document ingestion for PDF, DOCX, and TXT
- Recursive text chunking with configurable size and overlap
- SentenceTransformer embeddings with FAISS vector index
- BM25 keyword retrieval
- Hybrid weighted retrieval and score normalization
- CrossEncoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
- Citation manager with inline references (`[Document.pdf, p.12]`)
- Environment-based configuration via `.env`
- Structured response with answer, citations, and retrieved chunks
- Unit tests for chunking, retrieval, reranking, and citation formatting

## Project Structure

```text
app/
  api/
  config/
  ingestion/
  retrieval/
  reranking/
  llm/
  citation/
  models/
  services/
  utils/

tests/
data/
  documents/
  vector_store/
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

## Run API

```bash
uvicorn app.main:app --reload
```

## Endpoints

- `POST /documents/upload`
- `POST /documents/index`
- `POST /search`
- `GET /health`

## Example API Requests

### Upload document

```bash
curl -X POST "http://localhost:8000/documents/upload" \
  -F "file=@data/documents/sample_policy.txt"
```

### Build index

```bash
curl -X POST "http://localhost:8000/documents/index"
```

### Search

```bash
curl -X POST "http://localhost:8000/search" \
  -H "Content-Type: application/json" \
  -d '{"query":"What is the leave policy?","top_k":3}'
```

## Example Search Result

```json
{
  "query": "What is the leave policy?",
  "answer": "... [Employee_Handbook.pdf, p.12]",
  "citations": [
    {
      "document": "Employee_Handbook.pdf",
      "page": 12,
      "chunk": 14
    }
  ],
  "retrieved_chunks": [
    {
      "chunk_id": 14,
      "document": "Employee_Handbook.pdf",
      "page": 12,
      "text": "Leave policy ...",
      "score": 0.92,
      "char_start": 130,
      "char_end": 385
    }
  ]
}
```

## Testing

```bash
pytest -q
```

## Docker

```bash
docker build -t hybrid-search-engine .
docker run --rm -p 8000:8000 hybrid-search-engine
```

## Extensibility

`EmbeddingProvider`, `RerankerProvider`, and service composition are decoupled so embedding models, vector stores (Qdrant/Pinecone/Chroma), rerankers, and LLM providers can be swapped with minimal changes.
