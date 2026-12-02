# Architecture Decisions - Haystack Multi-Agent Research Assistant

## Overview
This document captures key architectural decisions made during the development of the production-grade Haystack-based Multi-Agent Academic Research Assistant, designed for AI/GenAI/Agentic AI Engineer interviews (₹18-28 LPA Bengaluru).

---

## 1. Framework Choice: Haystack 2.x/3.x over LangChain

**Decision**: Use Haystack as the primary orchestration framework instead of LangChain.

**Rationale**:
- **Pipeline-first architecture**: Haystack's Pipeline abstraction maps naturally to RAG workflows (ingestion → retrieval → generation)
- **Component modularity**: Built-in Document, Retriever, Generator, Ranker components with clear interfaces
- **Production readiness**: Native support for async, streaming, and deployment patterns
- **Less abstraction overhead**: More transparent control flow vs LangChain's Runnable/LCEL complexity

**Trade-offs**:
- Smaller ecosystem/community than LangChain
- Fewer pre-built integrations (mitigated by custom components)

---

## 2. Multi-Agent Orchestration: LangGraph over Custom State Machine

**Decision**: Use LangGraph for multi-agent orchestration (Planner → Executor → Critic → Reporter).

**Rationale**:
- **Explicit state management**: Graph-based state with clear node/edge definitions
- **Built-in checkpointing**: Resume interrupted research flows
- **Human-in-the-loop**: Native support for interrupt/approval patterns
- **Observability**: LangSmith integration for tracing agent interactions

**Alternative Considered**: Custom asyncio state machine
- **Rejected**: Reinventing workflow engine; LangGraph handles retries, timeouts, parallel execution

---

## 3. Multi-Vector Retrieval Strategy

**Decision**: Implement three specialized embedding pathways with Reciprocal Rank Fusion (RRF):

| Content Type | Embedder | Model | Dimension |
|--------------|----------|-------|-----------|
| Text/Sections | BGE-M3 | `BAAI/bge-m3` | 1024 |
| Tables | TableBERT | `microsoft/tablebert-base` | 768 |
| Figures/Images | CLIP | `openai/clip-vit-base-patch32` | 512 |

**RRF Configuration**: k=60 (standard for combining 3 retrievers)

**Rationale**:
- **Domain-specific embeddings**: TableBERT understands tabular structure; CLIP handles visual content
- **Late fusion**: RRF combines rankings without score normalization issues
- **Cross-encoder reranking**: BGE-reranker-v2-m3 for final precision boost

**Fallback Strategy**: TableBERT is gated on HF → graceful fallback to BGE-M3 for tables

---

## 4. LLM Provider Routing: Multi-Provider with Task Classification

**Decision**: Implement intelligent routing across Ollama (local), Groq, OpenAI, Anthropic.

**Architecture**:
```
TaskClassifier → ProviderRegistry → Selected Provider
```

**Routing Rules**:
| Task Type | Preferred Provider | Fallback |
|-----------|-------------------|----------|
| Extraction | Groq (fast, structured output) | OpenAI |
| Planning | Anthropic (reasoning) | OpenAI |
| Reasoning | OpenAI (o1/gpt-4o) | Anthropic |
| Summarization | Local Ollama (cost) | Groq |
| Code/Structured | OpenAI (function calling) | Anthropic |

**Rationale**:
- **Cost optimization**: Local models for high-volume/low-stakes tasks
- **Capability matching**: Provider strengths aligned to task requirements
- **Resilience**: Automatic fallback on rate limits/errors

---

## 5. Storage Architecture: Hybrid PostgreSQL + Qdrant

**Decision**: PostgreSQL (metadata, jobs, feedback) + Qdrant (vector search) + MinIO (documents).

**Schema Design**:
```
PostgreSQL:
├── documents (metadata, source, chunks)
├── research_jobs (status, config, results)
├── feedback (ratings, corrections)
└── citations (graph edges for traversal)

Qdrant Collections:
├── text_chunks (BGE-M3 vectors)
├── table_chunks (TableBERT vectors)
└── figure_chunks (CLIP vectors)

MinIO Buckets:
├── raw-pdfs (original documents)
└── extracted-content (parsed JSON)
```

**Rationale**:
- **ACID transactions** for job state management (PostgreSQL)
- **Vector-native operations** (filtering, payload) in Qdrant
- **Object storage** for large binary documents (MinIO)
- **Separation of concerns**: Each store optimized for its access pattern

---

## 6. Ingestion Pipeline: Source-Agnostic Factory Pattern

**Decision**: Factory pattern with source-specific pipelines (ArXiv, PubMed, Patent, Web, Local PDF).

**Component Structure**:
```
IngestionPipelineFactory
├── ArXivIngestionPipeline (OAI-PMH + PDF parsing)
├── PubMedIngestionPipeline (Entrez API + XML parsing)
├── PatentIngestionPipeline (Google Patents / USPTO)
├── WebIngestionPipeline (Trafilatura + readability)
└── LocalPDFIngestionPipeline (PyMuPDF + table/figure extraction)
```

**Shared Components**:
- `AcademicDocumentSplitter` - Section-aware chunking
- `TableAwareChunker` - Camelot/tabula integration
- `FigureAwareChunker` - CLIP-based figure embedding
- Multi-vector embedding in single pass

**Rationale**:
- **Extensibility**: New sources via factory registration
- **Consistency**: Unified output format (Document objects with embeddings)
- **Parallelism**: Independent source processing

---

## 7. Citation Graph Traversal

**Decision**: Build explicit citation graph with forward/backward/co-citation traversal.

**Graph Model**:
```
Paper A --cites--> Paper B (backward: B cited by A)
Paper A --cited_by--> Paper C (forward: A cites C)
Paper B --co_cited_with--> Paper D (co-citation: both cited by same paper)
```

**Implementation**:
- PostgreSQL adjacency list with recursive CTEs
- Configurable hop depth (default: 3)
- Semantic filtering on traversal (rerank by relevance)

**Rationale**:
- **Literature discovery**: Find related work beyond vector similarity
- **Research completeness**: Ensure no seminal papers missed
- **Interview talking point**: Demonstrates graph algorithm knowledge

---

## 8. API Design: FastAPI with Async Dependency Injection

**Decision**: FastAPI with explicit dependency injection for services.

**Key Patterns**:
```python
# Dependency providers
async def get_retriever() -> MultiVectorRetriever: ...
async def get_llm_router() -> LLMRouter: ...
async def get_orchestrator() -> ResearchOrchestrator: ...

# Route handlers
@router.post("/research")
async def start_research(
    request: ResearchRequest,
    orchestrator: ResearchOrchestrator = Depends(get_orchestrator),
): ...
```

**Rationale**:
- **Testability**: Easy mocking via `dependency_overrides`
- **Lifecycle management**: Startup/shutdown events for connections
- **OpenAPI generation**: Automatic docs for frontend integration
- **Async-native**: Proper async/await throughout

---

## 9. Configuration: Pydantic Settings with YAML

**Decision**: Hierarchical configuration via `config.yaml` + environment overrides.

**Structure**:
```yaml
app:
  host: "0.0.0.0"
  port: 8000
database:
  url: "postgresql+asyncpg://..."
  pool_size: 10
qdrant:
  url: "http://localhost:6333"
embedders:
  text: "BAAI/bge-m3"
  table: "microsoft/tablebert-base"
  figure: "openai/clip-vit-base-patch32"
llm:
  default_provider: "ollama"
  routing_rules: ...
```

**Rationale**:
- **Type safety**: Pydantic validation on load
- **Environment separation**: Dev/staging/prod via env vars
- **Documentation**: Self-documenting config schema

---

## 10. Evaluation Framework: RAGAS + Custom Metrics

**Decision**: Comprehensive evaluation with 8 metrics (4 RAGAS + 4 custom).

**Metrics**:
| Category | Metric | Threshold |
|----------|--------|-----------|
| RAGAS | Faithfulness | ≥0.85 |
| RAGAS | Answer Relevancy | ≥0.80 |
| RAGAS | Context Precision | ≥0.75 |
| RAGAS | Context Recall | ≥0.75 |
| Custom | Citation Accuracy | ≥0.90 |
| Custom | Table Extraction F1 | ≥0.80 |
| Custom | Multi-hop Completeness | ≥0.70 |
| Custom | Hallucination Rate | ≤0.05 |

**CI/CD Gate**: Evaluation runs on PR merge; thresholds enforced via `check_thresholds.py`

---

## 11. Observability: Structured Logging + Metrics

**Decision**: Prometheus metrics + structured JSON logging + optional Langfuse.

**Instrumentation**:
- Request latency histograms
- Token usage counters per provider
- Retrieval precision/recall gauges
- Agent step duration tracking
- Error rate by component

**Rationale**:
- **Production debugging**: Correlate logs with metrics
- **Cost tracking**: Per-provider token accounting
- **Performance baselines**: Detect regressions

---

## 12. Deployment: Docker Compose (Dev) → Terraform + ECS (Prod)

**Decision**: Multi-stage Dockerfiles with docker-compose for local; Terraform for AWS.

**Local Stack**:
```yaml
services:
  postgres: # pgvector enabled
  redis: # caching, Celery broker
  qdrant: # vector DB
  minio: # S3-compatible object store
  api: # FastAPI app
  worker: # Celery for async jobs
```

**Production** (Terraform):
- ECS Fargate for API/workers
- RDS PostgreSQL + pgvector
- ElastiCache Redis
- Qdrant Cloud or self-managed EC2
- S3 for MinIO replacement
- ALB + WAF + CloudWatch

---

## Summary for Interview Discussion

**Key Talking Points**:
1. **"Why Haystack over LangChain?"** → Pipeline abstraction, production maturity, less magic
2. **"How do you handle multi-modal retrieval?"** → Specialized embedders + RRF + cross-encoder
3. **"How do you route between LLM providers?"** → Task classifier + registry + fallback chains
4. **"How do you evaluate RAG quality?"** → RAGAS + 4 custom metrics with CI gates
5. **"How does the multi-agent system work?"** → LangGraph with Planner/Executor/Critic/Reporter
6. **"How do you handle citations?"** → Explicit graph with recursive traversal
7. **"What's your deployment strategy?"** → Docker Compose → Terraform/ECS with infra-as-code

**Demonstrates**:
- System design at scale
- ML/AI infrastructure knowledge
- Production engineering practices
- Cost/performance trade-off reasoning