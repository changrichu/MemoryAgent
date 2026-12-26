# 🧠 MemoryAgent: Hierarchical Memory Agentic RAG Conversational System

> L1/L2/L3 three-layer memory · Agentic RAG routing · vector recall + re-ranking · memory lifecycle (dedupe / conflict versioning / decay / forget)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![LangGraph](https://img.shields.io/badge/LangGraph-latest-orange.svg)](https://langchain-ai.github.io/langgraph/)
[![CI](https://github.com/changrichu/MemoryAgent/actions/workflows/ci.yml/badge.svg)](https://github.com/changrichu/MemoryAgent/actions/workflows/ci.yml)

English | [简体中文](./README.md)

---

## ✨ Highlights

| Module | Approach | Status |
|------|---------|------|
| **Three-layer memory** | L1 Redis working memory + L2 PostgreSQL/pgvector episodic memory + L3 Milvus long-term memory & profile | ✅ Implemented, per-layer graceful degradation |
| **Memory lifecycle** | Write dedupe, same-key conflict versioning (old version kept as superseded), recall time decay, one-click forget (all layers + profile) | ✅ New in v0.2.0 |
| **Agentic RAG** | LangGraph: Router → Rewriter → Retriever → Verifier → Generate → Memorize; sequential fallback without LangGraph | ✅ Implemented |
| **Retrieval & re-ranking** | L2/L3 vector recall + profile + BGE-Reranker (lazy-loaded, can be disabled) | ✅ Implemented |
| **Memory eval golden set** | 26 scenario cases, offline fake mode runs in CI, honestly named metrics | ✅ New in v0.2.0 |
| **Web UI** | Streamlit, 4 tabs: chat / memory / evaluation / LoRA | ✅ Implemented |
| **GraphRAG** | Neo4j entity extraction + multi-hop traversal (standalone module) | ⚠️ Experimental, not wired into main path |
| **LoRA hook** | Feedback collection + PEFT training/merge | ⚠️ Experimental, loop not wired, needs GPU validation |
| BM25 hybrid / semantic cache / Langfuse / Ragas | — | 🛣️ Roadmap, not implemented |

> About effect numbers: this project does not claim unmeasured recall /
> hallucination / latency figures. Reproducible evaluation lives in
> [eval/](eval/README.md): offline mode validates the memory pipeline;
> for real-model results run `make eval-llm` and note model + date.

---

## 🚀 Quick Start

```bash
git clone https://github.com/changrichu/MemoryAgent.git
cd MemoryAgent
cp .env.example .env   # fill in LLM API key; change all passwords + set API_KEY for public deployment
docker compose up -d   # Redis / PostgreSQL+pgvector / Milvus / API (8000)
```

Local development:

```bash
pip install -e ".[core,embeddings]"
make dev    # FastAPI
make ui     # Streamlit (needs ".[ui]")
```

Tests / offline eval only (lightweight, no external services):

```bash
pip install -e ".[dev]"
make test
make eval
```

API:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"user_id": "user_123", "query": "What coffee did I say I like?"}'

# One-click forget: delete L1 + L2 + L3 facts (incl. history) + profile
curl -X DELETE http://localhost:8000/memory/user_123 -H "X-API-Key: $API_KEY"
```

When `API_KEY` is set, `/chat` and `/memory/*` require the `X-API-Key`
header; unset means no auth (local development only).

---

## 🧠 Memory Lifecycle (v0.2.0)

- **Dedupe**: exact duplicates or cosine similarity ≥
  `MEMORY_DEDUPE_THRESHOLD` (default 0.95) are skipped on write.
- **Conflict versioning**: a keyed fact (e.g. `coffee: americano` →
  `coffee: latte`) supersedes the old value; the old version is kept as
  `superseded`, retrieval returns only the latest, `version` increments.
- **Time decay**: recall scores get a half-life decay
  (`MEMORY_DECAY_HALF_LIFE_DAYS`, default 30; 0 disables).
- **Forget**: `DELETE /memory/{user_id}` deletes all layers;
  `DELETE /memory/{user_id}/facts/{fact_id}` deletes a single fact.

---

## 📊 Evaluation

26 scenario cases in [eval/](eval/README.md) covering layered recall,
profile, conflict, dedupe, refusal, forget and decay. Metrics:
`pass_rate`, `answer_keyword_coverage`, `evidence_hit_rate`,
`refusal_accuracy`, `conflict_latest_rate`, `forget_success_rate`.

```bash
make eval       # offline fake mode (same as CI); validates pipeline, not model quality
make eval-llm   # real LLM + storage, isolated eval users, auto-cleanup
```

---

## 🛣️ Roadmap

- [x] Three-layer memory
- [x] Agentic RAG routing
- [x] Vector recall + re-ranking
- [x] Memory lifecycle (dedupe / conflict versioning / decay / forget)
- [x] Memory eval golden set + CI
- [x] Web UI
- [ ] Wire GraphRAG into main path
- [ ] BM25 hybrid retrieval
- [ ] LoRA loop wiring + GPU validation
- [ ] Semantic cache / Langfuse tracing / Ragas evaluation
- [ ] Streaming output (SSE)
- [ ] Multi-agent collaboration

## 📖 Docs

- [Architecture](docs/architecture.md)
- [API Reference](docs/api_reference.md)
- [Evaluation](docs/evaluation.md)
- [Deployment](docs/deployment.md)

## 📄 License

MIT — see [LICENSE](LICENSE)
