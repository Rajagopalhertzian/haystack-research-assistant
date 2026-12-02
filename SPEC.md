# Haystack Research Assistant — SPEC.md

**Project**: Multi-Agent Academic Research Assistant
**Stack**: Haystack 2.x + LangGraph + Multi-Provider LLM Routing + Terraform Cloud Deploy
**Domain**: Academic/Scientific (arXiv, PubMed, Patents, Technical Docs)
**Target**: AI/GenAI/Agentic AI Engineer interviews (₹18-28 LPA Bengaluru)

---

## 1. Project Vision

Build a **production-grade, multi-agent research assistant** that autonomously conducts literature reviews, extracts structured insights, and generates cited reports from academic papers, patents, and technical documentation. Demonstrates: agentic RAG, multi-agent orchestration, multi-provider LLM routing, domain-specific retrieval, evaluation-driven development, and cloud-native deployment.

---

## 2. Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        USER QUERY (Natural Language)                         │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                      PLANNER AGENT (LangGraph)                               │
│  • Decomposes query into sub-tasks                                          │
│  • Selects data sources (arXiv, PubMed, Patents, Web)                       │
│  • Creates execution plan with dependencies                                 │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                    ┌─────────────────┼─────────────────┐
                    ▼                 ▼                 ▼
         ┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
         │ EXECUTOR AGENT 1 │ │ EXECUTOR AGENT 2 │ │ EXECUTOR AGENT N│
         │ (Haystack Pipeline)│ │ (Haystack Pipeline)│ │ (Haystack Pipeline)│
         │ • Retrieval     │ │ • Retrieval     │ │ • Retrieval     │
         │ • Extraction    │ │ • Extraction    │ │ • Extraction    │
         │ • Synthesis     │ │ • Synthesis     │ │ • Synthesis     │
         └────────┬────────┘ └────────┬────────┘ └────────┬────────┘
                  │                   │                   │
                  └───────────────────┼───────────────────┘
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                      CRITIC AGENT (LangGraph)                                │
│  • Validates citations & factual consistency                                │
│  • Checks completeness vs. original query                                   │
│  • Triggers re-planning if gaps detected                                    │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                      REPORT GENERATOR (Haystack)                             │
│  • Structured report with citations, tables, figures                        │
│  • Export: PDF, Markdown, JSON, Notion                                      │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Core Components

### 3.1 Multi-Agent System (LangGraph + Haystack)

| Agent | Responsibility | Tools |
|-------|---------------|-------|
| **Planner** | Query decomposition, source selection, task graph creation | `TaskDecomposer`, `SourceSelector`, `DependencyAnalyzer` |
| **Executor** | Executes research subtasks via Haystack pipelines | `ArxivRetriever`, `PubMedRetriever`, `PatentRetriever`, `WebSearch`, `PDFExtractor`, `TableExtractor`, `CitationExtractor`, `Summarizer` |
| **Critic** | Validates output quality, triggers refinement | `CitationValidator`, `FactChecker`, `CompletenessChecker`, `HallucinationDetector` |
| **Reporter** | Generates final structured report | `ReportComposer`, `CitationFormatter`, `ExportManager` |

### 3.2 Haystack 2.x Pipelines (Per Executor)

```
Academic Paper Pipeline:
ArxivSearch → PDFDownload → LayoutAnalysis → Chunking → Embedding → VectorStore
                    ↘ TableExtractor → TableStore
                    ↘ FigureCaptioner → ImageStore

Patent Pipeline:
PatentSearch → FullTextFetch → ClaimsExtractor → CitationGraph → VectorStore

Web/Technical Pipeline:
WebSearch → ContentExtractor → Cleaner → Chunker → Embedder → VectorStore
```

### 3.3 Multi-Provider LLM Router (Fully Configurable)

```python
class LLMRouter:
    """Routes requests to optimal provider based on task complexity.
    
    All providers, models, and routing rules configurable via YAML/env.
    """
    
    # Default routing rules (overridable via config)
    DEFAULT_ROUTING_RULES = {
        "simple_extraction": "local",
        "summarization": "local", 
        "complex_reasoning": "anthropic",
        "code_generation": "openai",
        "citation_formatting": "local",
        "hallucination_check": "anthropic",
        "fast_classification": "groq",        # Groq for speed-critical tasks
        "structured_output": "openai",        # Best JSON schema adherence
    }
    
    # Default provider catalog (overridable via config)
    DEFAULT_PROVIDERS = {
        "local": {
            "type": "ollama",
            "model": "llama3.1:8b-instruct-q4_K_M",
            "base_url": "http://ollama:11434",
            "cost_per_1k_in": 0.0,
            "cost_per_1k_out": 0.0,
            "max_tokens": 8192,
            "supports_structured_output": True,
            "supports_streaming": True,
        },
        "groq": {
            "type": "groq",
            "model": "llama-3.1-70b-versatile",
            "api_key_env": "GROQ_API_KEY",
            "cost_per_1k_in": 0.00059,   # $0.59/M tokens
            "cost_per_1k_out": 0.00079,  # $0.79/M tokens
            "max_tokens": 8192,
            "supports_structured_output": True,
            "supports_streaming": True,
        },
        "openai": {
            "type": "openai",
            "model": "gpt-4o-2024-08-06",
            "api_key_env": "OPENAI_API_KEY",
            "cost_per_1k_in": 0.0025,
            "cost_per_1k_out": 0.010,
            "max_tokens": 128000,
            "supports_structured_output": True,
            "supports_streaming": True,
        },
        "anthropic": {
            "type": "anthropic",
            "model": "claude-3-5-sonnet-20241022",
            "api_key_env": "ANTHROPIC_API_KEY",
            "cost_per_1k_in": 0.003,
            "cost_per_1k_out": 0.015,
            "max_tokens": 8192,
            "supports_structured_output": True,
            "supports_streaming": True,
        },
        # Extensible: add vllm, together.ai, fireworks, etc.
    }
```

### 3.4 Configuration Schema (YAML)

```yaml
# config/llm_routing.yaml
providers:
  local:
    type: ollama
    model: "llama3.1:8b-instruct-q4_K_M"
    base_url: "http://ollama:11434"
    enabled: true
  
  groq:
    type: groq
    model: "llama-3.1-70b-versatile"
    api_key_env: "GROQ_API_KEY"
    enabled: true
    # Optional overrides:
    # model: "mixtral-8x7b-32768"
    # model: "gemma2-9b-it"
  
  openai:
    type: openai
    model: "gpt-4o-2024-08-06"
    api_key_env: "OPENAI_API_KEY"
    enabled: true
    # Optional: organization, base_url for Azure
  
  anthropic:
    type: anthropic
    model: "claude-3-5-sonnet-20241022"
    api_key_env: "ANTHROPIC_API_KEY"
    enabled: true

routing_rules:
  # Task type → provider key (must match enabled provider)
  simple_extraction: "local"
  summarization: "local"
  complex_reasoning: "anthropic"
  code_generation: "openai"
  citation_formatting: "local"
  hallucination_check: "anthropic"
  fast_classification: "groq"
  structured_output: "openai"
  
  # Fallback chain if primary fails
  fallbacks:
    complex_reasoning: ["openai", "groq", "local"]
    code_generation: ["anthropic", "groq"]
    fast_classification: ["local", "openai"]

cost_controls:
  daily_budget_usd: 10.0
  per_query_limit_usd: 0.50
  prefer_local_when_possible: true
  log_all_costs: true
```

---

## 4. Data Sources & Ingestion

| Source | API/Method | Volume | Update Freq | Key Fields |
|--------|------------|--------|-------------|------------|
| **arXiv** | OAI-PMH / REST | 2M+ papers | Daily | title, abstract, authors, categories, PDF URL, citations |
| **PubMed** | Entrez API | 35M+ papers | Daily | title, abstract, authors, MeSH terms, DOI, references |
| **Patents** | USPTO / Google Patents | 10M+ | Weekly | title, abstract, claims, description, citations, assignee |
| **Crossref** | REST API | 140M+ DOIs | Real-time | metadata, references, citations |
| **Semantic Scholar** | REST API | 200M+ | Daily | abstract, citations, influential citations, TLDR |

### Ingestion Pipeline (Celery + Redis)

```
Scheduled (daily) → Fetch new papers → Download PDFs → Extract (text/tables/figures)
                                           → Embed (multi-vector: text + table + image)
                                           → Store (Qdrant + PostgreSQL metadata)
                                           → Update search indices
```

---

## 5. Retrieval Strategy

### Hybrid Multi-Vector Search

```python
# Per document, store multiple vector representations:
class MultiVectorDocument:
    text_chunks: List[Vector]           # BGE-M3 / E5-large-v2
    table_chunks: List[Vector]          # Table-specific embedding (TableBERT)
    figure_chunks: List[Vector]         # CLIP / SigLIP for images
    metadata: Dict                      # source, date, authors, citations
```

### Fusion Strategy
1. **Query routing** → Determine relevant sources
2. **Parallel retrieval** from each collection (text/table/figure)
3. **RRF Fusion** (k=60) across collections
4. **Cross-encoder rerank** (BGE-reranker-v2-m3)
5. **Citation-aware diversification** (MMR with citation graph)

---

## 6. Evaluation Framework (CI Gate)

### Golden Dataset
- **50 multi-hop questions** from academic benchmarks (QASPER, SciFact, PubMedQA)
- **20 citation verification tasks** (check if citation supports claim)
- **15 table/figure interpretation tasks**

### Metrics & Thresholds (Block Merge if Failed)

| Metric | Threshold | Purpose |
|--------|-----------|---------|
| **Answer Faithfulness (RAGAS)** | ≥ 0.85 | No hallucination |
| **Answer Relevancy (RAGAS)** | ≥ 0.80 | Addresses query |
| **Context Precision (RAGAS)** | ≥ 0.75 | Relevant retrieval |
| **Citation Accuracy** | ≥ 0.90 | Citations support claims |
| **Table Extraction F1** | ≥ 0.85 | Structured data quality |
| **Multi-hop Completeness** | ≥ 0.80 | All sub-questions answered |
| **Latency P95** | < 30s | User experience |
| **Cost per Query** | < $0.10 | Budget control |

### Nightly Evaluation
- Full RAGAS suite + custom metrics
- Langfuse dashboard for trend tracking
- Regression alerts on metric drops

---

## 7. API Design

```yaml
# OpenAPI 3.1 spec - key endpoints

POST /api/v1/research
  Request:
    query: string
    domain: ["cs", "physics", "biology", "medicine", "engineering"]
    depth: "quick" | "standard" | "deep"
    sources: ["arxiv", "pubmed", "patents", "web"]
    max_papers: int (default 50)
    output_format: "report" | "json" | "markdown"
  
  Response (async):
    job_id: string
    status: "queued" | "planning" | "executing" | "critiquing" | "completed" | "failed"
    estimated_time_seconds: int

GET /api/v1/research/{job_id}
  Response:
    status: string
    progress: {planned: int, completed: int, current_step: string}
    result: ResearchReport (when completed)

GET /api/v1/research/{job_id}/stream
  SSE stream of agent events (planning, tool calls, findings, critique)

POST /api/v1/feedback
  Request:
    job_id: string
    rating: 1-5
    correction: string (optional)
    missing_aspects: string[]

GET /api/v1/sources/stats
  Returns: indexed paper counts, last update, coverage by domain
```

---

## 8. Infrastructure (Terraform → AWS)

```
AWS Resources:
├── VPC (3 AZs, public/private subnets)
├── ECS Fargate Cluster (services: api, workers, scheduler)
├── RDS PostgreSQL (metadata, job tracking, feedback)
├── ElastiCache Redis (Celery broker, caching, rate limiting)
├── Qdrant Cloud / Self-managed EKS (vector search)
├── S3 (PDF storage, report exports, model artifacts)
├── Application Load Balancer + WAF
├── CloudWatch + X-Ray (observability)
├── Secrets Manager (API keys, DB passwords)
└── Route53 + ACM (custom domain, TLS)

CI/CD (GitHub Actions):
├── Lint/Typecheck (ruff, mypy)
├── Unit Tests (pytest)
├── Integration Tests (with testcontainers)
├── Evaluation Tests (golden set - nightly)
├── Docker Build (multi-arch)
├── Security Scan (Trivy, Gitleaks)
├── Terraform Plan/Apply (staging → prod)
└── Blue/Green Deploy (ECS)
```

---

## 9. Project Structure

```
haystack-research-assistant/
├── .github/
│   └── workflows/
│       ├── ci.yml
│       ├── cd-staging.yml
│       ├── cd-prod.yml
│       └── eval-nightly.yml
├── docker/
│   ├── Dockerfile.api
│   ├── Dockerfile.worker
│   ├── Dockerfile.scheduler
│   └── docker-compose.yml
├── infra/
│   └── terraform/
│       ├── modules/
│       │   ├── vpc/
│       │   ├── ecs/
│       │   ├── rds/
│       │   ├── redis/
│       │   ├── qdrant/
│       │   ├── s3/
│       │   ├── alb/
│       │   └── monitoring/
│       ├── environments/
│       │   ├── staging/
│       │   └── prod/
│       └── main.tf
├── src/
│   └── haystack_research/
│       ├── __init__.py
│       ├── config.py                 # Pydantic Settings
│       ├── main.py                   # FastAPI app
│       ├── agents/
│       │   ├── __init__.py
│       │   ├── planner.py            # LangGraph planner
│       │   ├── executor.py           # Haystack executor
│       │   ├── critic.py             # LangGraph critic
│       │   ├── reporter.py           # Report generator
│       │   └── state.py              # Shared agent state
│       ├── pipelines/
│       │   ├── __init__.py
│       │   ├── arxiv_pipeline.py
│       │   ├── pubmed_pipeline.py
│       │   ├── patent_pipeline.py
│       │   ├── web_pipeline.py
│       │   └── components/
│       │       ├── __init__.py
│       │       ├── retrievers.py
│       │       ├── extractors.py
│       │       ├── chunkers.py
│       │       ├── embedders.py
│       │       └── routers.py
│       ├── llm/
│       │   ├── __init__.py
│       │   ├── router.py             # Multi-provider routing
│       │   ├── local.py              # Ollama client
│       │   ├── anthropic.py
│       │   └── openai.py
│       ├── retrieval/
│       │   ├── __init__.py
│       │   ├── hybrid_search.py
│       │   ├── reranker.py
│       │   └── citation_graph.py
│       ├── evaluation/
│       │   ├── __init__.py
│       │   ├── metrics.py
│       │   ├── golden_set.py
│       │   └── runner.py
│       ├── api/
│       │   ├── __init__.py
│       │   ├── routes/
│       │   │   ├── research.py
│       │   │   ├── feedback.py
│       │   │   └── sources.py
│       │   ├── models.py
│       │   └── dependencies.py
│       ├── workers/
│       │   ├── __init__.py
│       │   ├── celery_app.py
│       │   ├── tasks/
│       │   │   ├── ingestion.py
│       │   │   ├── research_job.py
│       │   │   └── evaluation.py
│       │   └── scheduler.py
│       ├── storage/
│       │   ├── __init__.py
│       │   ├── database.py
│       │   ├── vector_store.py
│       │   ├── models/
│       │   │   ├── paper.py
│       │   │   ├── job.py
│       │   │   └── feedback.py
│       │   └── repositories/
│       └── observability/
│           ├── __init__.py
│           ├── langfuse.py
│           ├── metrics.py
│           └── tracing.py
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── evaluation/
│   └── conftest.py
├── scripts/
│   ├── ingest_arxiv.py
│   ├── ingest_pubmed.py
│   ├── ingest_patents.py
│   ├── run_evaluation.py
│   └── bootstrap.sh
├── docs/
│   ├── architecture.md
│   ├── api.md
│   ├── deployment.md
│   ├── evaluation.md
│   ├── tradeoff_cards.md
│   ├── failure_stories.md
│   └── scaling_answers.md
├── pyproject.toml
├── uv.lock
├── Makefile
├── .env.example
├── README.md
└── SPEC.md
```

---

## 10. Implementation Phases

### Phase 1: Foundation (Week 1)
- [ ] Project scaffolding, config, logging, Docker Compose
- [ ] PostgreSQL schema, Qdrant collections, Redis setup
- [ ] FastAPI skeleton with health checks
- [ ] CI pipeline: lint → unit test → typecheck

### Phase 2: Ingestion Pipelines (Week 1-2)
- [ ] ArXiv, PubMed, Patent ingesters (async, resumable)
- [ ] PDF extraction: text + tables (TableTransformer) + figures (CLIP)
- [ ] Multi-vector embedding pipeline (BGE-M3 + TableBERT + CLIP)
- [ ] Celery workers + scheduled ingestion

### Phase 3: Retrieval & Reranking (Week 2)
- [ ] Hybrid search (text + table + figure vectors)
- [ ] Cross-encoder reranker (BGE-reranker-v2-m3)
- [ ] Citation graph traversal for related papers
- [ ] Retrieval evaluation harness

### Phase 4: Multi-Agent System (Week 2-3)
- [ ] Planner Agent (LangGraph): task decomposition, source selection
- [ ] Executor Agents (Haystack): per-source pipelines
- [ ] Critic Agent (LangGraph): validation, hallucination detection
- [ ] Reporter: structured report generation

### Phase 5: LLM Router & Cost Tracking (Week 3)
- [ ] Multi-provider router with complexity classification
- [ ] Local (Ollama) + Cloud (Anthropic/OpenAI) clients
- [ ] Cost tracking middleware + daily budgets
- [ ] Token counting per provider/model

### Phase 6: API & Streaming (Week 3-4)
- [ ] Research job submission + status polling
- [ ] SSE streaming of agent events
- [ ] Feedback collection endpoint
- [ ] Export: PDF, Markdown, JSON

### Phase 7: Evaluation & Observability (Week 4)
- [ ] Golden set creation (50 QA pairs)
- [ ] RAGAS + custom metrics (citation accuracy, table F1)
- [ ] CI gate: block merge on threshold failure
- [ ] Langfuse integration for tracing
- [ ] Nightly eval workflow

### Phase 8: Infrastructure & Deploy (Week 4)
- [ ] Terraform modules (VPC, ECS, RDS, Redis, Qdrant, ALB)
- [ ] GitHub Actions: CI → Staging → Prod
- [ ] Blue/Green deploy on ECS Fargate
- [ ] Monitoring: CloudWatch + X-Ray + custom dashboards

### Phase 9: Polish & Interview Prep (Week 4-5)
- [ ] Tradeoff cards (15)
- [ ] Failure stories (3)
- [ ] Scaling answers (1K → 10M papers)
- [ ] Live demo script
- [ ] Resume bullets + portfolio writeup

---

## 11. Interview Talking Points (Prepare These)

| Category | Your Narrative |
|----------|----------------|
| **Multi-Agent Architecture** | "LangGraph orchestrates 4 agents: Planner decomposes query → parallel Executors run Haystack pipelines per source → Critic validates → Reporter composes. Each agent has clear boundaries and communicates via typed state." |
| **Haystack 2.x Pipelines** | "Built modular pipelines per source (ArXiv, PubMed, Patents). Custom components: LayoutAnalyzer, TableExtractor, FigureCaptioner. Composable, testable, reusable." |
| **Multi-Vector Retrieval** | "Each paper indexed as text chunks + table chunks + figure embeddings. Hybrid search with RRF fusion + cross-encoder rerank. Citation graph for diversification." |
| **LLM Routing** | "Classifier routes by task complexity: local (Ollama) for extraction/summarization, cloud (Claude/GPT-4o) for reasoning/validation. 90% cost reduction vs cloud-only." |
| **Evaluation-Driven** | "Golden set of 50 multi-hop QA. CI gate: faithfulness ≥0.85, citation accuracy ≥0.9. Nightly RAGAS + custom metrics on Langfuse. Regression detection." |
| **Production Ops** | "Terraform → AWS ECS Fargate Blue/Green. Celery for async ingestion. Cost tracking per query. Circuit breakers, dead letter queues, HPA." |
| **Domain Expertise** | "Academic domain: handles citations, MeSH terms, patent claims, arXiv categories. Structured extraction from tables/figures. Multi-hop reasoning across papers." |

---

## 12. Success Criteria

- [ ] **All unit tests pass** (target: >90% coverage)
- [ ] **Integration tests pass** with real APIs (arXiv, PubMed, Patents)
- [ ] **Evaluation CI gate passes** on main branch
- [ ] **Deploys to staging** via GitHub Actions
- [ ] **End-to-end demo**: "Compare transformer architectures for protein folding" → 5-page cited report in <60s
- [ ] **Cost per query** < $0.10 (mixed local/cloud)
- [ ] **Latency P95** < 30s for deep research
- [ ] **Documentation complete**: architecture, API, deployment, tradeoffs

---

## 13. Risk Mitigation

| Risk | Mitigation |
|------|------------|
| API rate limits (arXiv, PubMed) | Exponential backoff, caching, multiple API keys, local mirror |
| PDF extraction failures | Multiple extractors (pdfplumber, PyMuPDF, Docling), fallback chain |
| LLM provider outages | Multi-provider fallback, local-only degraded mode |
| Vector DB scaling | Qdrant clustering, sharding by domain, HNSW tuning |
| Cost overruns | Daily budget alerts, per-query cost tracking, local-first routing |

---

**Next Step**: Review and approve this SPEC. Once approved, I'll orchestrate the full implementation with sub-agents following the phase plan above.

---

*Generated for: Haystack Research Assistant — Production-Grade Portfolio Project*
*Target Role: AI Engineer / GenAI Engineer / Agentic AI Engineer*
*Market: Bengaluru (₹18-28 LPA)*