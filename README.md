# Neural Search

Production-grade semantic search API with embeddings and vector search.

## Features

- **REST API with FastAPI** - Modern async API with automatic OpenAPI documentation
- **Text Embeddings** - Sentence-transformers for high-quality text embeddings
- **Vector Storage** - FAISS (in-memory) and Qdrant (persistent) backends
- **Hybrid Search** - Combine dense vectors with BM25 sparse retrieval
- **Re-ranking** - Cross-encoder models for improved result quality
- **Metadata Filtering** - Filter search results by document metadata
- **Async Processing** - Celery workers for background document ingestion
- **Caching** - Redis caching for embeddings and search results
- **Rate Limiting** - Per-client-IP request limit, returns 429 with `Retry-After` (in-memory, per process)
- **Prometheus Metrics** - Full observability with Prometheus and Grafana

### Not implemented yet

- **Shared rate limits** - Each API process counts requests on its own, so with N workers a client gets up to N times the limit.
- **Search latency numbers** - No script measures search latency against a large collection yet, so none are published.

## Quick Start

### Using Docker Compose (Recommended)

```bash
# Start the full stack
docker-compose up -d

# View logs
docker-compose logs -f api

# Access the API
curl http://localhost:8000/health
```

### Local Development

```bash
# Install dependencies
pip install -e ".[dev]"

# Start Redis (required for caching/workers)
docker run -d -p 6379:6379 redis:7-alpine

# Run the API
make run

# In another terminal, start the worker
make worker
```

## API Usage

### Create a Collection

```bash
curl -X POST http://localhost:8000/api/v1/collections \
  -H "Content-Type: application/json" \
  -d '{"name": "my-collection"}'
```

### Index Documents

```bash
curl -X POST http://localhost:8000/api/v1/documents \
  -H "Content-Type: application/json" \
  -d '{
    "collection": "my-collection",
    "documents": [
      {
        "id": "doc1",
        "content": "Machine learning is a subset of AI...",
        "metadata": {"category": "technology"}
      }
    ]
  }'
```

### Search

```bash
curl -X POST http://localhost:8000/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How does neural network training work?",
    "collection": "my-collection",
    "top_k": 10,
    "hybrid": true,
    "rerank": true
  }'
```

## Configuration

Configuration is done via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `NEURAL_SEARCH_API_HOST` | `0.0.0.0` | API host |
| `NEURAL_SEARCH_API_PORT` | `8000` | API port |
| `NEURAL_SEARCH_EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Embedding model |
| `NEURAL_SEARCH_VECTOR_STORE_TYPE` | `faiss` | `faiss` or `qdrant` |
| `NEURAL_SEARCH_QDRANT_HOST` | `localhost` | Qdrant host |
| `NEURAL_SEARCH_REDIS_URL` | `redis://localhost:6379/0` | Redis URL |
| `NEURAL_SEARCH_RATE_LIMIT_REQUESTS` | `100` | Requests per client IP per window; `0` disables. `/health` and `/metrics` are exempt |
| `NEURAL_SEARCH_RATE_LIMIT_WINDOW` | `60` | Window length in seconds |

See `src/neural_search/config.py` for all options.

## Architecture

```
                     ┌─────────────────┐
                     │   FastAPI API   │
                     │   (Port 8000)   │
                     └────────┬────────┘
                              │
         ┌────────────────────┼────────────────────┐
         │                    │                    │
         ▼                    ▼                    ▼
┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐
│    Embedding    │  │   Celery        │  │     Redis       │
│    Model        │  │   Workers       │  │   (Cache)       │
└─────────────────┘  └────────┬────────┘  └─────────────────┘
                              │
                     ┌────────▼────────┐
                     │  Vector Store   │
                     │ (FAISS/Qdrant)  │
                     └─────────────────┘
```

## Development

```bash
# Install dev dependencies
make dev

# Run tests
make test

# Run tests with coverage
make test-cov

# Lint code
make lint

# Format code
make format
```

## Benchmarks

Run benchmarks:

```bash
make benchmark
```

The scripts download the embedding model on first run.

### Embedding speed (all-MiniLM-L6-v2)

Measured by `benchmarks/embedding_speed.py` on a GitHub Actions `ubuntu-latest` runner, CPU only, 1000 texts. The Benchmarks workflow reruns it on every pull request; expect different numbers on other hardware.

| Batch size | Throughput | P50 latency | P99 latency |
|------------|------------|-------------|-------------|
| 1 | 71 docs/s | 14 ms | 16 ms |
| 8 | 206 docs/s | 39 ms | 49 ms |
| 16 | 223 docs/s | 70 ms | 88 ms |
| 32 | 226 docs/s | 137 ms | 171 ms |
| 64 | 192 docs/s | 324 ms | 400 ms |

`benchmarks/search_accuracy.py` runs against a 10-document sample, which is enough to check that the pipeline works but too small to say anything about retrieval quality.

## Examples

See the `examples/` directory:

- `quickstart.py` - Basic API usage
- `batch_ingestion.py` - Large-scale document ingestion
- `rag_example.py` - RAG pipeline integration

## License

MIT License - see LICENSE file.
