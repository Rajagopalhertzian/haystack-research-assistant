# Scaling Answers - System Design for Interviews

## Overview
Prepared answers for scaling questions commonly asked in AI/GenAI/Agentic AI Engineer interviews (₹18-28 LPA Bengaluru).

---

## 1. "How would you scale the vector search to 100M+ documents?"

### Current Architecture
- **Qdrant** single-node with HNSW index
- 3 collections (text, tables, figures) ~1024/768/512 dims
- RRF fusion at query time

### Scaling Strategy

#### Phase 1: Vertical Optimization (1M → 10M)
```yaml
Qdrant Config:
  hnsw_config:
    m: 32              # Increase from 16 for better recall
    ef_construct: 256  # Higher build quality
    ef: 128            # Query-time search depth
  quantization:
    scalar:
      type: int8       # 4x memory reduction, <2% recall loss
    # OR product quantization for 10M+
    product:
      compression: 16  # 16x compression
  payload_indexing:
    - field: "source_type"
    - field: "document_id"
```

**Expected**: 10M vectors, <100ms p99, 4GB RAM with int8

#### Phase 2: Horizontal Sharding (10M → 100M)
```
Sharding Strategy: By document_id hash (consistent hashing)
                    │
                    ▼
        ┌───────────┴───────────┐
        ▼                       ▼
   Shard 1 (Qdrant)         Shard 2 (Qdrant)
   text_0, table_0          text_1, table_1
   figure_0                 figure_1
        │                       │
        └───────────┬───────────┘
                    ▼
         Query Router (stateless)
         - Fan-out to all shards
         - Merge top-k via RRF
         - Cross-encoder rerank
```

**Implementation**:
- **Query Router**: Custom service or Qdrant's built-in sharding (cluster mode)
- **Shard Count**: Start with 4, scale to 16+ based on QPS
- **Replication**: 3x for HA (Qdrant handles automatically in cluster mode)

#### Phase 3: Distributed (100M+)
- **Qdrant Cluster**: 3+ nodes per shard group
- **Read Replicas**: Separate query nodes from indexing nodes
- **Tiered Storage**: Hot vectors in RAM, cold in disk (Qdrant supports)
- **Approximate Search**: HNSW + PQ for 100M+ with <50ms latency

### Cost Estimate (AWS)
| Scale | Architecture | Monthly Cost |
|-------|--------------|--------------|
| 1M | Single r6g.2xlarge | ~$500 |
| 10M | 4x r6g.4xlarge (sharded) | ~$4,000 |
| 100M | 12x r6g.8xlarge (cluster) | ~$35,000 |

### Key Talking Points
- "Start with quantization before sharding - 4x savings for free"
- "RRF fusion works naturally with sharded results - merge top-k from each shard"
- "Cross-encoder reranking only on final merged top-50, not per-shard"
- "Qdrant's payload filtering pushes metadata filters to shards, reducing network"

---

## 2. "How do you handle LLM provider rate limits and failures at scale?"

### Current Architecture
- Multi-provider routing (Ollama, Groq, OpenAI, Anthropic)
- Simple fallback chain per task type
- No rate limiting, queuing, or circuit breaking

### Production-Grade Resilience Pattern

```python
# Resilient LLM Router with all patterns
class ResilientLLMRouter:
    def __init__(self):
        self.providers = ProviderRegistry()
        self.rate_limiters = {}  # Token bucket per provider
        self.circuit_breakers = {}  # Per provider
        self.request_queue = asyncio.PriorityQueue()
        
    async def chat(self, messages, task_type, **kwargs):
        # 1. Select primary + fallback providers
        primary, fallbacks = self._select_providers(task_type)
        
        # 2. Check circuit breaker
        if self.circuit_breakers[primary].is_open:
            primary = fallbacks.pop(0)
            
        # 3. Rate limit check (token bucket)
        await self.rate_limiters[primary].acquire(tokens=estimated_tokens)
        
        # 4. Execute with retry + fallback
        for attempt, provider in enumerate([primary] + fallbacks):
            try:
                result = await self._execute_with_timeout(
                    provider, messages, **kwargs
                )
                self.circuit_breakers[provider].record_success()
                return result
            except RateLimitError:
                self.circuit_breakers[provider].record_failure()
                await asyncio.sleep(2 ** attempt)  # Exponential backoff
            except ProviderError as e:
                self.circuit_breakers[provider].record_failure()
                if attempt == len(fallbacks):  # Last provider
                    raise
```

### Patterns Implemented

| Pattern | Implementation | Config |
|---------|---------------|--------|
| **Token Bucket** | Redis-backed for distributed | 1000 req/min, burst 200 |
| **Circuit Breaker** | 5 failures → open 60s → half-open | Failure threshold: 5 |
| **Priority Queue** | High-priority (user-facing) vs batch | 3 priority levels |
| **Request Hedging** | Duplicate to 2 providers, return first | For latency-critical paths |
| **Semantic Caching** | Embedding-based cache for repeated queries | TTL 1hr, similarity >0.95 |

### Provider-Specific Strategies

| Provider | Rate Limit | Strategy |
|----------|------------|----------|
| **Groq** | 30k TPM | Aggressive batching, prefer for extraction |
| **OpenAI** | 10k TPM | Hedging + caching, prefer for reasoning |
| **Anthropic** | 5k TPM | Queue with priority, prefer for planning |
| **Ollama (local)** | Unlimited | Default for summarization, no rate limit |

### Cost Optimization
```python
# Dynamic provider selection based on cost/latency
async def select_provider(self, task_type, budget_tier="standard"):
    candidates = self.routing_rules[task_type]
    
    if budget_tier == "economy":
        # Prefer local, then cheapest API
        return sorted(candidates, key=lambda p: p.cost_per_1k_tokens)[0]
    elif budget_tier == "premium":
        # Prefer lowest latency, highest quality
        return sorted(candidates, key=lambda p: p.avg_latency_ms)[0]
    else:  # standard
        # Balance: cost * 0.6 + latency * 0.4
        return min(candidates, key=lambda p: p.cost_score * 0.6 + p.latency_score * 0.4)
```

---

## 3. "How would you scale the multi-agent orchestration?"

### Current Bottleneck
- LangGraph single-process execution
- Sequential agent steps (Planner → Executor → Critic → Reporter)
- No parallelism within agent steps

### Scaling Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    API Gateway (FastAPI)                     │
└─────────────────────────┬───────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────┐
│              Job Queue (Redis + Celery / RabbitMQ)           │
│  Priority: user-facing > batch > background                  │
└─────────────────────────┬───────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────┐
│              Orchestrator Workers (Horizontal Scale)         │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐          │
│  │ Worker 1    │  │ Worker 2    │  │ Worker N    │          │
│  │ LangGraph   │  │ LangGraph   │  │ LangGraph   │          │
│  │ Checkpoint  │  │ Checkpoint  │  │ Checkpoint  │          │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘          │
└─────────┼────────────────┼────────────────┼──────────────────┘
          │                │                │
          ▼                ▼                ▼
┌─────────────────────────────────────────────────────────────┐
│              Shared State (PostgreSQL + Redis)               │
│  - Job state (PostgreSQL)                                    │
│  - Agent checkpoints (Redis/PostgreSQL)                     │
│  - Inter-agent messages (Redis Streams)                     │
└─────────────────────────────────────────────────────────────┘
```

### Parallelization Opportunities

#### 1. Executor Agent: Parallel Task Execution
```python
# Current: Sequential
for task in plan.tasks:
    result = await executor.execute(task)

# Scaled: Parallel with semaphore
semaphore = asyncio.Semaphore(max_concurrent=5)
async def execute_task(task):
    async with semaphore:
        return await executor.execute(task)

results = await asyncio.gather(*[execute_task(t) for t in plan.tasks])
```

#### 2. Retrieval: Parallel Multi-Vector Search
```python
# Current: Sequential retrievers
text_results = await text_retriever.search(query)
table_results = await table_retriever.search(query)
figure_results = await figure_retriever.search(query)

# Scaled: Parallel
text_task = asyncio.create_task(text_retriever.search(query))
table_task = asyncio.create_task(table_retriever.search(query))
figure_task = asyncio.create_task(figure_retriever.search(query))
text_results, table_results, figure_results = await asyncio.gather(
    text_task, table_task, figure_task
)
```

#### 3. Critic: Parallel Review
```python
# Multiple critics in parallel for different aspects
critics = [
    FactualityCritic(),
    CitationCritic(),
    CompletenessCritic(),
    CoherenceCritic()
]
critiques = await asyncio.gather(*[c.critique(answer, context) for c in critics])
```

### State Management at Scale

```python
# LangGraph checkpointing to PostgreSQL
from langgraph.checkpoint.postgres import PostgresSaver

checkpointer = PostgresSaver.from_conn_string(POSTGRES_URL)
graph = build_research_graph().compile(checkpointer=checkpointer)

# Resume interrupted job
config = {"configurable": {"thread_id": job_id}}
state = await graph.aget_state(config)
await graph.ainvoke(None, config=config)  # Resumes from checkpoint
```

### Horizontal Scaling Metrics
| Metric | Target | Scaling Trigger |
|--------|--------|-----------------|
| Queue depth | <100 | Add workers |
| Worker CPU | <70% | Scale down |
| Job latency p99 | <5min | Add workers |
| Checkpoint lag | <1s | Optimize DB |

---

## 4. "How do you handle ingestion pipeline at scale?"

### Current: Sequential single-process
### Target: 10,000 PDFs/day

### Architecture
```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Source     │     │  Ingestion  │     │  Storage    │
│  Queue      │────▶│  Workers    │────▶│  (Qdrant +  │
│  (Kafka/    │     │  (K8s Job/  │     │   PostgreSQL)│
│   Redis)    │     │   Celery)   │     │             │
└─────────────┘     └─────────────┘     └─────────────┘
                          │
              ┌───────────┼───────────┐
              ▼           ▼           ▼
         ┌─────────┐ ┌─────────┐ ┌─────────┐
         │ Text    │ │ Tables  │ │ Figures │
         │ Chunker │ │ Chunker │ │ Chunker │
         └────┬────┘ └────┬────┘ └────┬────┘
              │           │           │
              ▼           ▼           ▼
         ┌─────────────────────────────┐
         │  Embedding Workers (GPU)    │
         │  - BGE-M3 (text)            │
         │  - TableBERT (tables)       │
         │  - CLIP (figures)           │
         └─────────────────────────────┘
```

### Batch Processing Pattern
```python
# Batch embed for throughput
class BatchedEmbedder:
    def __init__(self, batch_size=32):
        self.batch_size = batch_size
        self.buffer = []
        
    async def embed(self, documents):
        self.buffer.extend(documents)
        if len(self.buffer) >= self.batch_size:
            await self._flush()
            
    async def _flush(self):
        texts = [d.content for d in self.buffer]
        embeddings = self.model.encode(texts, batch_size=self.batch_size)
        for doc, emb in zip(self.buffer, embeddings):
            doc.embedding = emb
        await self.vector_store.upsert(self.buffer)
        self.buffer.clear()
```

### Incremental Updates
```python
# Change detection for re-ingestion
async def ingest_incremental(source, last_checkpoint):
    changes = await source.get_changes(since=last_checkpoint)
    for change in changes:
        if change.type == "deleted":
            await vector_store.delete(change.doc_id)
        elif change.type in ("created", "updated"):
            await ingestion_pipeline.run(change.doc_id)
    return new_checkpoint
```

---

## 5. "How do you manage costs at scale?"

### Cost Breakdown (Estimated at 1000 DAU)
| Component | Monthly Cost | Optimization |
|-----------|-------------|--------------|
| **LLM API** | $2,000-5,000 | Caching, routing, local models |
| **Vector DB** | $500-2,000 | Quantization, tiered storage |
| **Compute (API/Workers)** | $1,000-3,000 | Spot instances, autoscaling |
| **Storage (MinIO/S3)** | $100-500 | Lifecycle policies |
| **Monitoring** | $200-500 | Sampling, retention |

### Cost Optimization Strategies

#### 1. Semantic Caching (Highest ROI)
```python
# Cache similar queries
async def cached_chat(self, messages, threshold=0.95):
    query_embedding = embed(messages[-1].content)
    cached = await cache.query(query_embedding, top_k=1, threshold=threshold)
    if cached:
        return cached.response  # Skip LLM call
    response = await llm.chat(messages)
    await cache.store(query_embedding, response)
    return response
```
**Impact**: 30-50% cache hit rate → 40% cost reduction

#### 2. Intelligent Model Routing
```python
# Route by task complexity
def select_model(task_complexity, user_tier):
    if task_complexity == "simple" and user_tier == "free":
        return "ollama/llama3"  # Free local
    elif task_complexity == "complex":
        return "openai/o1"  # Best reasoning
    else:
        return "groq/llama3-70b"  # Fast, cheap
```

#### 3. Batch Inference for Background Jobs
```python
# Accumulate requests, batch to provider
async def batched_generate(requests, batch_size=20):
    batch = []
    async for req in requests:
        batch.append(req)
        if len(batch) >= batch_size:
            results = await provider.batch_chat(batch)
            for r, result in zip(batch, results):
                r.future.set_result(result)
            batch.clear()
```

#### 4. Spot Instances for Workers
```yaml
# Kubernetes: Spot instance node pool
nodePools:
  - name: spot-workers
    instanceType: r6g.2xlarge
    spot: true
    maxPrice: 0.50  # 70% discount
    taints:
      - spot=true:NoSchedule
    tolerations:
      - spot=true:NoSchedule
```

---

## 6. "How do you ensure consistency in distributed RAG?"

### Challenges
- Vector DB eventual consistency (async indexing)
- PostgreSQL ↔ Qdrant dual-write
- Cache invalidation across services

### Solutions

#### 1. Dual-Write with Outbox Pattern
```python
async def upsert_document(doc, embedding):
    async with db.transaction():
        # 1. Write to PostgreSQL
        await db.execute("INSERT INTO documents ...", doc)
        # 2. Write to outbox table
        await db.execute(
            "INSERT INTO outbox (event_type, payload) VALUES (?, ?)",
            "document_upsert", json.dumps({"doc_id": doc.id, "embedding": embedding})
        )
    
    # 3. Separate process publishes to Qdrant
    # Guarantees at-least-once delivery
```

#### 2. Read-After-Write Consistency
```python
async def search_after_ingest(doc_id, query):
    # Wait for indexing with timeout
    for _ in range(10):  # 10s max wait
        results = await qdrant.search(query, filter={"doc_id": doc_id})
        if results:
            return results
        await asyncio.sleep(1)
    # Fallback: search without filter
    return await qdrant.search(query)
```

#### 3. Cache Invalidation via Redis Pub/Sub
```python
# On document update
await redis.publish("doc_updates", json.dumps({"doc_id": doc_id, "action": "upsert"}))

# Cache invalidator subscriber
async def invalidate_cache():
    async for msg in redis.pubsub().listen("doc_updates"):
        data = json.loads(msg.data)
        await cache.delete_pattern(f"*{data['doc_id']}*")
```

---

## 7. "How do you handle multi-tenancy?"

### Architecture
```
┌─────────────────────────────────────────────────────────────┐
│                      API Gateway                             │
│  - JWT validation → tenant_id                                │
│  - Rate limiting per tenant                                  │
└─────────────────────────┬───────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────┐
│              Shared Infrastructure (K8s)                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐       │
│  │ Tenant A     │  │ Tenant B     │  │ Tenant N     │       │
│  │ (Namespace)  │  │ (Namespace)  │  │ (Namespace)  │       │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘       │
└─────────┼─────────────────┼─────────────────┼────────────────┘
          │                 │                 │
          ▼                 ▼                 ▼
   ┌─────────────┐   ┌─────────────┐   ┌─────────────┐
   │ Qdrant      │   │ Qdrant      │   │ Qdrant      │
   │ Collection  │   │ Collection  │   │ Collection  │
   │ tenant_a_*  │   │ tenant_b_*  │   │ tenant_n_*  │
   └─────────────┘   └─────────────┘   └─────────────┘
```

### Data Isolation
```python
# Tenant-aware repository
class TenantAwareRepository:
    def __init__(self, tenant_id: str):
        self.tenant_id = tenant_id
        
    async def search(self, query, **filters):
        # Inject tenant filter automatically
        filters["tenant_id"] = self.tenant_id
        return await qdrant.search(query, filter=filters)
    
    async def upsert(self, documents):
        for doc in documents:
            doc.meta["tenant_id"] = self.tenant_id
        await qdrant.upsert(documents)
```

### Resource Quotas
```yaml
# Per-tenant limits
tenant_limits:
  tenant_a:
    max_documents: 100000
    max_queries_per_minute: 100
    max_vector_storage_gb: 10
  tenant_b:
    max_documents: 10000
    max_queries_per_minute: 20
    max_vector_storage_gb: 1
```

---

## Summary: Key Scaling Principles for Interview

1. **Measure first, scale second** - "We instrumented latency at p50/p95/p99 before optimizing"
2. **Vertical before horizontal** - "Quantization gave 4x vector capacity before we needed sharding"
3. **Cache aggressively** - "Semantic caching reduced LLM costs by 40%"
4. **Graceful degradation** - "Circuit breakers + fallbacks mean partial degradation, not outage"
5. **Cost-aware routing** - "Task classifier routes to cheapest adequate model"
6. **Async everywhere** - "Parallel retrieval + batched embedding = 10x throughput"
7. **Observability-driven** - "Every scaling decision backed by metrics, not guesswork"
8. **Infrastructure as Code** - "Terraform + K8s = reproducible, reviewable scaling"

### Interview Talking Points
- "At my current scale (X), we're doing Y. For 10x, I'd do Z because..."
- "The bottleneck we hit was [specific metric], solved by [specific technique]"
- "We use [tool] for [purpose] because [trade-off reasoning]"
- "Cost per query is [$X] at current scale, targeting [$Y] at 10x via [optimizations]"