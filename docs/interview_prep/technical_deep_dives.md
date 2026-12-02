# Technical Deep Dives - Implementation Details

## Overview
Deep technical implementation details for the Haystack Multi-Agent Research Assistant. Each section covers algorithms, data structures, and code patterns used.

---

## 1. Reciprocal Rank Fusion (RRF) Implementation

### Algorithm
RRF combines ranked lists from multiple retrievers without score normalization:

```
RRF(d) = Σ 1 / (k + rank_i(d))

where:
- k = 60 (constant, empirically optimal)
- rank_i(d) = rank of document d in retriever i's results (1-indexed)
- Sum over all retrievers that returned d
```

### Implementation (`haystack_research/pipelines/components/retrievers.py`)

```python
class ReciprocalRankFusion:
    """Fuse multiple ranked result lists using RRF."""
    
    def __init__(self, k: int = 60):
        self.k = k
    
    def fuse(self, results: List[List[Document]], top_k: int = 50) -> List[Document]:
        """
        results: List of ranked document lists from each retriever
        Returns: Fused and re-ranked documents
        """
        # Track scores per document
        doc_scores: Dict[str, float] = {}
        doc_objects: Dict[str, Document] = {}
        
        for retriever_results in results:
            for rank, doc in enumerate(retriever_results, 1):
                doc_id = doc.id
                score = 1.0 / (self.k + rank)
                
                if doc_id in doc_scores:
                    doc_scores[doc_id] += score
                else:
                    doc_scores[doc_id] = score
                    doc_objects[doc_id] = doc
        
        # Sort by fused score
        sorted_docs = sorted(
            doc_objects.values(),
            key=lambda d: doc_scores[d.id],
            reverse=True
        )
        
        # Attach fusion scores for debugging
        for doc in sorted_docs:
            doc.meta["rrf_score"] = doc_scores[doc.id]
        
        return sorted_docs[:top_k]
```

### Why RRF over Score Normalization?
| Approach | Pros | Cons |
|----------|------|------|
| **RRF** | No score calibration needed; robust to different score distributions; theoretically grounded | Loses absolute score information |
| **Min-Max Norm** | Preserves relative scores | Sensitive to outliers; requires score distribution knowledge |
| **Z-Score** | Statistical rigor | Assumes normal distribution; fails with skewed scores |
| **Learned Fusion** | Optimal for domain | Needs training data; overfits; not interpretable |

**Decision**: RRF with k=60 is parameter-free, robust, and works well for 3 retrievers.

---

## 2. Cross-Encoder Reranking

### Architecture
```
Bi-Encoder (Retrieval)          Cross-Encoder (Reranking)
┌─────────────────┐             ┌─────────────────┐
│ Query → [BGE-M3] │             │ Query + Doc     │
│ Doc  → [BGE-M3]  │      ──▶    │ → [BGE-rerank]  │
│ cos_sim(q, d)    │             │ → relevance logit│
└─────────────────┘             └─────────────────┘
   Fast (pre-computed)           Slow (joint attention)
   10M docs/sec                  100 pairs/sec
```

### Implementation

```python
class CrossEncoderReranker:
    """Rerank documents using cross-encoder."""
    
    def __init__(
        self, 
        model_name: str = "BAAI/bge-reranker-v2-m3",
        batch_size: int = 32,
        device: str = "cuda"
    ):
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, 
            torch_dtype=torch.float16
        ).to(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.batch_size = batch_size
        self.device = device
    
    def rerank(
        self, 
        query: str, 
        documents: List[Document], 
        top_k: int = 20
    ) -> List[Document]:
        if not documents:
            return []
        
        # Prepare pairs
        pairs = [(query, doc.content) for doc in documents]
        
        # Batch inference
        scores = []
        for i in range(0, len(pairs), self.batch_size):
            batch = pairs[i:i + self.batch_size]
            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                logits = self.model(**inputs).logits
                batch_scores = logits.squeeze(-1).cpu().numpy()
                scores.extend(batch_scores)
        
        # Sort by score
        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        # Attach rerank scores
        for doc, score in scored_docs[:top_k]:
            doc.meta["rerank_score"] = float(score)
        
        return [doc for doc, _ in scored_docs[:top_k]]
```

### Optimization Notes
- **FP16 inference**: 2x speedup, negligible quality loss
- **Batch size 32**: Optimal for GPU memory/throughput trade-off
- **Max length 512**: BGE-reranker supports up to 512 tokens
- **Top-k only**: Rerank only fused top-50, not all candidates

---

## 3. Multi-Vector Embedding Pipeline

### Single-Pass Multi-Modal Embedding

```python
class MultiVectorEmbedder:
    """Embed text, tables, figures in single pipeline pass."""
    
    def __init__(self, config: EmbedderConfig):
        self.text_embedder = BGEM3Embedder(config.text_model)
        self.table_embedder = TableBERTEmbedder(
            config.table_model, 
            fallback=self.text_embedder  # Graceful fallback
        )
        self.figure_embedder = CLIPEmbedder(config.figure_model)
        
        # Document classifiers
        self.table_classifier = TableAwareChunker()
        self.figure_classifier = FigureAwareChunker()
    
    def embed_documents(self, documents: List[Document]) -> Dict[str, List[Document]]:
        """Route documents to appropriate embedders."""
        
        # Classify chunks
        text_chunks = []
        table_chunks = []
        figure_chunks = []
        
        for doc in documents:
            if self.table_classifier.is_table(doc.content):
                table_chunks.append(doc)
            elif self.figure_classifier.is_figure(doc.content):
                figure_chunks.append(doc)
            else:
                text_chunks.append(doc)
        
        # Parallel embedding
        with ThreadPoolExecutor(max_workers=3) as executor:
            text_future = executor.submit(self.text_embedder.embed, text_chunks)
            table_future = executor.submit(self.table_embedder.embed, table_chunks)
            figure_future = executor.submit(self.figure_embedder.embed, figure_chunks)
            
            text_results = text_future.result()
            table_results = table_future.result()
            figure_results = figure_future.result()
        
        return {
            "text": text_results,
            "tables": table_results,
            "figures": figure_results
        }
```

### TableBERT Fallback Implementation

```python
class TableBERTEmbedder(DocumentEmbedder):
    """TableBERT embedder with BGE-M3 fallback for gated model."""
    
    def __init__(
        self, 
        model_name: str = "microsoft/tablebert-base",
        fallback_embedder: Optional[DocumentEmbedder] = None
    ):
        self.model_name = model_name
        self.fallback = fallback_embedder or BGEM3Embedder()
        self.model = None
        self._load_model()
    
    def _load_model(self):
        try:
            self.model = SentenceTransformer(self.model_name)
            logger.info(f"Loaded TableBERT: {self.model_name}")
        except Exception as e:
            logger.warning(f"TableBERT load failed ({e}). Using fallback.")
            self.model = self.fallback.model  # Share fallback's model
    
    def embed(self, documents: List[Document]) -> List[Document]:
        if self.model is self.fallback.model:
            return self.fallback.embed(documents)
        
        # TableBERT expects linearized table format
        texts = [self._linearize_table(doc) for doc in documents]
        embeddings = self.model.encode(texts, batch_size=16, show_progress_bar=False)
        
        for doc, emb in zip(documents, embeddings):
            doc.embedding = emb
            doc.meta["embedder"] = "tablebert"
        
        return documents
    
    def _linearize_table(self, doc: Document) -> str:
        """Convert table to TableBERT input format."""
        table_data = doc.meta.get("table_data", [])
        if not table_data:
            return doc.content
        
        # Header + rows with [SEP] tokens
        header = " | ".join(table_data[0])
        rows = " [SEP] ".join(" | ".join(row) for row in table_data[1:])
        return f"{header} [SEP] {rows}"
```

---

## 4. Citation Graph Traversal

### Database Schema

```sql
-- Documents table (metadata)
CREATE TABLE documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source VARCHAR(50),           -- 'arxiv', 'pubmed', 'patent', 'web', 'local'
    source_id VARCHAR(255),       -- ArXiv ID, PMID, Patent number, URL
    title TEXT,
    authors JSONB,
    published_date TIMESTAMP,
    abstract TEXT,
    full_text TEXT,
    chunk_count INTEGER,
    created_at TIMESTAMP DEFAULT NOW()
);

-- Chunks with embeddings reference
CREATE TABLE chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID REFERENCES documents(id),
    chunk_index INTEGER,
    content TEXT,
    section_title VARCHAR(255),
    chunk_type VARCHAR(20),       -- 'text', 'table', 'figure'
    qdrant_point_id UUID,         -- Reference to Qdrant
    meta JSONB,
    created_at TIMESTAMP DEFAULT NOW()
);

-- Citation graph edges
CREATE TABLE citations (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    citing_doc_id UUID REFERENCES documents(id),
    cited_doc_id UUID REFERENCES documents(id),
    citing_chunk_id UUID REFERENCES chunks(id),
    citation_context TEXT,        -- Text around citation
    citation_type VARCHAR(20),    -- 'direct', 'indirect', 'co-citation'
    confidence FLOAT,             -- Extraction confidence
    created_at TIMESTAMP DEFAULT NOW(),
    
    UNIQUE(citing_doc_id, cited_doc_id, citing_chunk_id)
);

-- Indexes for traversal
CREATE INDEX idx_citations_citing ON citations(citing_doc_id);
CREATE INDEX idx_citations_cited ON citations(cited_doc_id);
CREATE INDEX idx_chunks_document ON chunks(document_id);
```

### Recursive CTE for Graph Traversal

```python
class CitationGraphTraverser:
    """Traverse citation graph with configurable depth."""
    
    def __init__(self, session: AsyncSession):
        self.session = session
    
    async def get_backward_citations(
        self, 
        doc_id: UUID, 
        max_hops: int = 3,
        min_confidence: float = 0.5
    ) -> List[Dict]:
        """Find papers that cite this paper (backward)."""
        
        query = text("""
        WITH RECURSIVE citation_path AS (
            -- Base case: direct citations
            SELECT 
                c.citing_doc_id as doc_id,
                1 as hop,
                c.citation_context,
                c.confidence,
                ARRAY[c.citing_doc_id] as path
            FROM citations c
            WHERE c.cited_doc_id = :doc_id
              AND c.confidence >= :min_confidence
            
            UNION ALL
            
            -- Recursive case: citations of citations
            SELECT 
                c.citing_doc_id,
                cp.hop + 1,
                c.citation_context,
                c.confidence,
                cp.path || c.citing_doc_id
            FROM citations c
            JOIN citation_path cp ON c.cited_doc_id = cp.doc_id
            WHERE cp.hop < :max_hops
              AND c.confidence >= :min_confidence
              AND NOT c.citing_doc_id = ANY(cp.path)  -- Avoid cycles
        )
        SELECT DISTINCT ON (doc_id) 
            doc_id, hop, citation_context, confidence
        FROM citation_path
        ORDER BY doc_id, hop;
        """)
        
        result = await self.session.execute(query, {
            "doc_id": doc_id,
            "max_hops": max_hops,
            "min_confidence": min_confidence
        })
        
        return [dict(row) for row in result.mappings()]
    
    async def get_forward_citations(
        self, 
        doc_id: UUID, 
        max_hops: int = 3
    ) -> List[Dict]:
        """Find papers this paper cites (forward)."""
        # Similar structure, reverse citing/cited
    
    async def get_co_citations(
        self, 
        doc_id: UUID, 
        min_shared: int = 2
    ) -> List[Dict]:
        """Find papers frequently co-cited with this paper."""
        
        query = text("""
        SELECT 
            c2.citing_doc_id as co_cited_doc,
            COUNT(*) as shared_citations,
            ARRAY_AGG(c1.cited_doc_id) as shared_papers
        FROM citations c1
        JOIN citations c2 ON c1.cited_doc_id = c2.cited_doc_id
        WHERE c1.citing_doc_id = :doc_id
          AND c2.citing_doc_id != :doc_id
        GROUP BY c2.citing_doc_id
        HAVING COUNT(*) >= :min_shared
        ORDER BY shared_citations DESC;
        """)
        
        result = await self.session.execute(query, {
            "doc_id": doc_id,
            "min_shared": min_shared
        })
        
        return [dict(row) for row in result.mappings()]
```

### Semantic Filtering on Traversal
```python
async def semantic_filter_traversal(
    self,
    seed_doc_id: UUID,
    query_embedding: List[float],
    max_hops: int = 3,
    similarity_threshold: float = 0.7
) -> List[Document]:
    """Traverse graph but filter by semantic similarity to query."""
    
    # Get candidate docs from graph traversal
    candidates = await self.get_backward_citations(seed_doc_id, max_hops)
    candidate_ids = [c["doc_id"] for c in candidates]
    
    if not candidate_ids:
        return []
    
    # Fetch embeddings from Qdrant
    points = await self.qdrant.retrieve(
        collection_name="text_chunks",
        ids=candidate_ids,
        with_vectors=True
    )
    
    # Filter by cosine similarity
    filtered = []
    for point in points:
        sim = cosine_similarity(query_embedding, point.vector)
        if sim >= similarity_threshold:
            doc = await self.get_document(point.payload["document_id"])
            doc.meta["traversal_similarity"] = sim
            filtered.append(doc)
    
    return filtered
```

---

## 5. LangGraph Multi-Agent State Machine

### State Definition

```python
from typing import TypedDict, List, Optional, Literal
from langgraph.graph import StateGraph

class ResearchState(TypedDict):
    """State passed between agents."""
    # Input
    question: str
    context: Dict
    depth: Literal["quick", "standard", "comprehensive"]
    
    # Planner output
    plan: Optional[ResearchPlan]
    task_type: Optional[TaskType]
    
    # Executor output
    retrieved_docs: List[Document]
    extracted_evidence: List[Evidence]
    reasoning_chain: List[ReasoningStep]
    tables: List[Table]
    figures: List[Figure]
    
    # Critic output
    critique: Optional[CritiqueResult]
    revision_needed: bool
    revision_feedback: List[str]
    
    # Reporter output
    final_report: Optional[str]
    citations: List[Citation]
    confidence_score: float
    
    # Metadata
    job_id: str
    start_time: datetime
    current_agent: str
    iteration: int
    max_iterations: int = 3
```

### Graph Construction

```python
def build_research_graph() -> StateGraph:
    """Build the multi-agent research workflow."""
    
    workflow = StateGraph(ResearchState)
    
    # Add agent nodes
    workflow.add_node("planner", planner_agent)
    workflow.add_node("executor", executor_agent)
    workflow.add_node("critic", critic_agent)
    workflow.add_node("reporter", reporter_agent)
    
    # Define edges
    workflow.add_edge("planner", "executor")
    workflow.add_edge("executor", "critic")
    
    # Conditional edge: critic decides next step
    workflow.add_conditional_edges(
        "critic",
        should_revise,
        {
            "revise": "executor",      # Loop back for revision
            "report": "reporter",      # Proceed to final report
            "fail": END                # Max iterations reached
        }
    )
    
    workflow.add_edge("reporter", END)
    
    # Entry point
    workflow.set_entry_point("planner")
    
    # Compile with checkpointing
    checkpointer = PostgresSaver.from_conn_string(DATABASE_URL)
    return workflow.compile(checkpointer=checkpointer)

def should_revise(state: ResearchState) -> Literal["revise", "report", "fail"]:
    """Critic decides whether to revise, report, or fail."""
    if state["iteration"] >= state["max_iterations"]:
        return "fail"
    
    if state["critique"] and state["critique"].passed:
        return "report"
    
    return "revise"
```

### Agent Implementations

#### Planner Agent
```python
async def planner_agent(state: ResearchState) -> ResearchState:
    """Decompose question into executable plan."""
    
    llm = get_llm_for_task(TaskType.PLANNING)
    
    prompt = PLANNING_PROMPT.format(
        question=state["question"],
        context=json.dumps(state["context"]),
        depth=state["depth"]
    )
    
    response = await llm.ainvoke(prompt)
    plan = parse_plan(response.content)
    
    return {
        **state,
        "plan": plan,
        "task_type": classify_task(state["question"]),
        "current_agent": "planner",
        "iteration": 0
    }
```

#### Executor Agent (Parallel Task Execution)
```python
async def executor_agent(state: ResearchState) -> ResearchState:
    """Execute retrieval and extraction for each sub-question."""
    
    plan = state["plan"]
    semaphore = asyncio.Semaphore(5)  # Max 5 concurrent
    
    async def execute_subtask(task: SubTask) -> TaskResult:
        async with semaphore:
            # Multi-vector retrieval
            docs = await multi_vector_retrieve(task.question)
            
            # Cross-encoder rerank
            docs = cross_encoder_rerank(task.question, docs, top_k=20)
            
            # Citation graph expansion
            docs = await expand_citations(docs, hops=2)
            
            # Extract evidence with citations
            evidence = await extract_evidence(task.question, docs)
            
            return TaskResult(
                task_id=task.id,
                question=task.question,
                documents=docs,
                evidence=evidence
            )
    
    # Parallel execution
    tasks = [execute_subtask(t) for t in plan.tasks]
    results = await asyncio.gather(*tasks)
    
    # Aggregate
    all_docs = []
    all_evidence = []
    all_tables = []
    all_figures = []
    
    for result in results:
        all_docs.extend(result.documents)
        all_evidence.extend(result.evidence)
        all_tables.extend(result.tables)
        all_figures.extend(result.figures)
    
    return {
        **state,
        "retrieved_docs": all_docs,
        "extracted_evidence": all_evidence,
        "tables": all_tables,
        "figures": all_figures,
        "reasoning_chain": build_reasoning_chain(results),
        "current_agent": "executor",
        "iteration": state["iteration"] + 1
    }
```

#### Critic Agent
```python
async def critic_agent(state: ResearchState) -> ResearchState:
    """Critique the research quality."""
    
    llm = get_llm_for_task(TaskType.REASONING)
    
    prompt = CRITIQUE_PROMPT.format(
        question=state["question"],
        plan=state["plan"].json(),
        evidence=format_evidence(state["extracted_evidence"]),
        docs=format_docs(state["retrieved_docs"])
    )
    
    response = await llm.ainvoke(prompt)
    critique = parse_critique(response.content)
    
    return {
        **state,
        "critique": critique,
        "revision_needed": not critique.passed,
        "revision_feedback": critique.issues,
        "current_agent": "critic"
    }
```

#### Reporter Agent
```python
async def reporter_agent(state: ResearchState) -> ResearchState:
    """Generate final report with citations."""
    
    llm = get_llm_for_task(TaskType.SUMMARIZATION)
    
    prompt = REPORTER_PROMPT.format(
        question=state["question"],
        evidence=format_evidence(state["extracted_evidence"]),
        reasoning_chain=format_chain(state["reasoning_chain"]),
        tables=format_tables(state["tables"]),
        figures=format_figures(state["figures"])
    )
    
    response = await llm.ainvoke(prompt)
    report = parse_report(response.content)
    
    return {
        **state,
        "final_report": report.content,
        "citations": report.citations,
        "confidence_score": report.confidence,
        "current_agent": "reporter"
    }
```

---

## 6. Async FastAPI with Dependency Injection

### Service Layer Pattern

```python
# dependencies.py
from functools import lru_cache
from haystack_research.pipelines.retrieval import MultiVectorRetriever
from haystack_research.agents.orchestrator import ResearchOrchestrator
from haystack_research.storage.database import get_session_factory
from haystack_research.llm.router import LLMRouter

@lru_cache()
def get_retriever() -> MultiVectorRetriever:
    """Singleton retriever with connection pooling."""
    return MultiVectorRetriever(
        qdrant_url=settings.qdrant.url,
        text_embedder=BGEM3Embedder(),
        table_embedder=TableBERTEmbedder(),
        figure_embedder=CLIPEmbedder(),
        reranker=CrossEncoderReranker()
    )

@lru_cache()
def get_llm_router() -> LLMRouter:
    """Singleton LLM router with provider registry."""
    return LLMRouter(
        providers={
            "ollama": OllamaProvider(settings.ollama),
            "groq": GroqProvider(settings.groq),
            "openai": OpenAIProvider(settings.openai),
            "anthropic": AnthropicProvider(settings.anthropic),
        },
        default="ollama"
    )

@lru_cache()
def get_orchestrator(
    retriever: MultiVectorRetriever = Depends(get_retriever),
    llm_router: LLMRouter = Depends(get_llm_router),
) -> ResearchOrchestrator:
    """Orchestrator with injected dependencies."""
    return ResearchOrchestrator(
        retriever=retriever,
        llm_router=llm_router,
        session_factory=get_session_factory()
    )
```

### Route Handlers

```python
# routes.py
router = APIRouter()

@router.post("/api/v1/research", response_model=ResearchResponse)
async def start_research(
    request: ResearchRequest,
    orchestrator: ResearchOrchestrator = Depends(get_orchestrator),
    background_tasks: BackgroundTasks = BackgroundTasks()
):
    """Start async research job."""
    
    job = await orchestrator.create_job(
        question=request.question,
        context=request.context,
        depth=request.depth
    )
    
    # Run in background
    background_tasks.add_task(orchestrator.run_research, job.id)
    
    return ResearchResponse(job_id=job.id, status="started")

@router.get("/api/v1/research/{job_id}", response_model=ResearchStatus)
async def get_research_status(
    job_id: UUID,
    repo: JobRepository = Depends(get_job_repository)
):
    """Get job status and results."""
    
    job = await repo.get_by_id(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    
    return ResearchStatus(
        job_id=job.id,
        status=job.status,
        result=job.result,
        progress=job.progress,
        error=job.error
    )

@router.get("/api/v1/research/{job_id}/stream")
async def stream_research_progress(
    job_id: UUID,
    orchestrator: ResearchOrchestrator = Depends(get_orchestrator)
):
    """SSE stream for real-time progress."""
    
    async def event_generator():
        async for event in orchestrator.stream_progress(job_id):
            yield f"data: {event.json()}\n\n"
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
    )
```

### Testing with Dependency Overrides

```python
# conftest.py
@pytest.fixture
def mock_orchestrator():
    mock = MagicMock(spec=ResearchOrchestrator)
    mock.create_job = AsyncMock(return_value=Job(id=uuid4(), status="started"))
    mock.run_research = AsyncMock()
    mock.stream_progress = AsyncMock()
    return mock

@pytest.fixture
def client(mock_orchestrator):
    app.dependency_overrides[get_orchestrator] = lambda: mock_orchestrator
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()
```

---

## 7. Configuration Management

### Pydantic Settings with YAML

```python
# config.py
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from typing import List, Optional
import yaml

class DatabaseSettings(BaseSettings):
    url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/haystack"
    pool_size: int = 10
    max_overflow: int = 20
    echo: bool = False

class QdrantSettings(BaseSettings):
    url: str = "http://localhost:6333"
    api_key: Optional[str] = None
    timeout: int = 30

class EmbedderSettings(BaseSettings):
    text_model: str = "BAAI/bge-m3"
    table_model: str = "microsoft/tablebert-base"
    figure_model: str = "openai/clip-vit-base-patch32"
    batch_size: int = 32
    device: str = "cuda"

class LLMSettings(BaseSettings):
    default_provider: str = "ollama"
    routing_rules: Dict[str, List[str]] = Field(default_factory=dict)
    
    # Provider configs
    ollama: OllamaSettings = Field(default_factory=OllamaSettings)
    groq: GroqSettings = Field(default_factory=GroqSettings)
    openai: OpenAISettings = Field(default_factory=OpenAISettings)
    anthropic: AnthropicSettings = Field(default_factory=AnthropicSettings)

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_nested_delimiter="__",
        extra="ignore"
    )
    
    app: AppSettings = Field(default_factory=AppSettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    qdrant: QdrantSettings = Field(default_factory=QdrantSettings)
    embedders: EmbedderSettings = Field(default_factory=EmbedderSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)

# Load YAML config
def load_config(path: str = "config.yaml") -> Settings:
    with open(path) as f:
        yaml_config = yaml.safe_load(f)
    return Settings(**yaml_config)

settings = load_config()
```

### YAML Configuration (config.yaml)

```yaml
app:
  host: "0.0.0.0"
  port: 8000
  debug: false
  log_level: "INFO"

database:
  url: "postgresql+asyncpg://${DB_USER}:${DB_PASS}@${DB_HOST}:5432/${DB_NAME}"
  pool_size: 20
  max_overflow: 10

qdrant:
  url: "http://${QDRANT_HOST}:6333"
  api_key: "${QDRANT_API_KEY}"

embedders:
  text_model: "BAAI/bge-m3"
  table_model: "microsoft/tablebert-base"
  figure_model: "openai/clip-vit-base-patch32"
  batch_size: 32
  device: "cuda"

llm:
  default_provider: "ollama"
  routing_rules:
    extraction: ["groq", "openai", "ollama"]
    planning: ["anthropic", "openai", "ollama"]
    reasoning: ["openai", "anthropic", "ollama"]
    summarization: ["ollama", "groq", "openai"]
    coding: ["openai", "anthropic", "groq"]
  
  ollama:
    base_url: "http://localhost:11434"
    model: "llama3:70b"
    timeout: 120
  
  groq:
    api_key: "${GROQ_API_KEY}"
    model: "llama3-70b-8192"
    timeout: 60
  
  openai:
    api_key: "${OPENAI_API_KEY}"
    model: "gpt-4o"
    timeout: 120
  
  anthropic:
    api_key: "${ANTHROPIC_API_KEY}"
    model: "claude-3-5-sonnet-20241022"
    timeout: 120

evaluation:
  golden_set_path: "tests/evaluation/golden_set.jsonl"
  thresholds:
    faithfulness: 0.85
    answer_relevancy: 0.80
    context_precision: 0.75
    context_recall: 0.75
    citation_accuracy: 0.90
    table_extraction_f1: 0.80
    multi_hop_completeness: 0.70
    hallucination_rate: 0.05
```

---

## 8. Evaluation Metrics Implementation Details

### Custom Citation Accuracy

```python
@staticmethod
def citation_accuracy(
    answer: str,
    contexts: List[str],
    ground_truth_citations: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Three-component score:
    1. Coverage: % of claims with citations
    2. Validity: % of citations referencing existing docs
    3. Ground Truth Match: % overlap with expected citations
    """
    
    # Extract citations: [Doc 1], [1], [Doc 1, Doc 2]
    citation_pattern = r'\[(?:Doc\s*)?(\d+(?:\s*,\s*\d+)*)\]'
    found_citations = re.findall(citation_pattern, answer)
    
    # Parse into individual doc IDs
    cited_doc_ids = set()
    for citation_group in found_citations:
        ids = [int(x.strip()) for x in citation_group.split(",")]
        cited_doc_ids.update(ids)
    
    # Claim detection: split by sentences, filter substantial ones
    sentences = re.split(r'[.!?]+', answer)
    claims = [s.strip() for s in sentences if len(s.strip()) > 30]
    
    # Coverage: claims with at least one citation
    claims_with_citations = sum(
        1 for claim in claims 
        if re.search(citation_pattern, claim)
    )
    coverage = claims_with_citations / len(claims) if claims else 1.0
    
    # Validity: cited docs exist in contexts
    valid_citations = sum(1 for doc_id in cited_doc_ids if 0 <= doc_id < len(contexts))
    validity = valid_citations / len(cited_doc_ids) if cited_doc_ids else 1.0
    
    # Ground truth match
    gt_match = 1.0
    if ground_truth_citations:
        gt_set = set(ground_truth_citations)
        found_set = set(str(d) for d in cited_doc_ids)
        gt_match = len(found_set & gt_set) / len(gt_set) if gt_set else 1.0
    
    overall = (coverage + validity + gt_match) / 3
    
    return {
        "score": overall,
        "citation_coverage": coverage,
        "citation_validity": validity,
        "ground_truth_match": gt_match,
        "details": {
            "total_claims": len(claims),
            "cited_claims": claims_with_citations,
            "cited_doc_ids": list(cited_doc_ids),
            "coverage_pct": f"{coverage:.1%}",
            "validity_pct": f"{validity:.1%}",
            "gt_match_pct": f"{gt_match:.1%}",
        }
    }
```

### Table Extraction F1

```python
@staticmethod
def table_extraction_f1(
    predicted_tables: List[Dict[str, Any]],
    ground_truth_tables: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Match tables by page, compare structure (rows, cols, headers, cells).
    """
    
    if not ground_truth_tables:
        return {"score": 1.0 if not predicted_tables else 0.0, ...}
    
    if not predicted_tables:
        return {"score": 0.0, ...}
    
    matched = 0
    total_pred_cells = 0
    total_gt_cells = 0
    matched_cells = 0
    
    for gt_table in ground_truth_tables:
        gt_page = gt_table.get("page", 0)
        gt_data = gt_table.get("data", [])
        gt_cells = sum(len(row) for row in gt_data) if gt_data else 0
        total_gt_cells += gt_cells
        
        best_match = None
        best_score = 0
        
        for pred_table in predicted_tables:
            pred_page = pred_table.get("page", 0)
            pred_data = pred_table.get("data", [])
            pred_cells = sum(len(row) for row in pred_data) if pred_data else 0
            total_pred_cells += pred_cells
            
            # Must be on same page
            if pred_page != gt_page:
                continue
            
            # Structural similarity
            score = CustomMetrics._compare_tables(gt_data, pred_data)
            if score > best_score:
                best_score = score
                best_match = pred_table
        
        if best_match and best_score > 0.5:
            matched += 1
            pred_data = best_match.get("data", [])
            pred_cells_matched = sum(len(row) for row in pred_data) if pred_data else 0
            matched_cells += min(gt_cells, pred_cells_matched) * best_score
    
    precision = matched_cells / total_pred_cells if total_pred_cells else 0
    recall = matched_cells / total_gt_cells if total_gt_cells else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
    
    return {
        "score": f1,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tables_detected": len(predicted_tables),
        "tables_ground_truth": len(ground_truth_tables),
        "tables_matched": matched,
    }
```

---

## 9. Docker Multi-Stage Build

### Dockerfile.api

```dockerfile
# Build stage
FROM python:3.11-slim AS builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY pyproject.toml poetry.lock ./
RUN pip install --no-cache-dir poetry && \
    poetry config virtualenvs.create false && \
    poetry install --only=main --no-interaction

# Runtime stage
FROM python:3.11-slim AS runtime

WORKDIR /app

# Install runtime dependencies only
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application code
COPY haystack_research ./haystack_research
COPY config.yaml ./

# Non-root user
RUN useradd --create-home --shell /bin/bash app && \
    chown -R app:app /app
USER app

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000

CMD ["python", "-m", "haystack_research.main"]
```

### docker-compose.yml

```yaml
version: '3.8'

services:
  postgres:
    image: pgvector/pgvector:pg16
    environment:
      POSTGRES_DB: haystack
      POSTGRES_USER: postgres
      POSTGRES_PASSWORD: postgres
    volumes:
      - postgres_data:/var/lib/postgresql/data
      - ./docker/init-db.sql:/docker-entrypoint-initdb.d/init-db.sql
    ports:
      - "5432:5432"
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U postgres"]
      interval: 10s
      timeout: 5s
      retries: 5

  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"
    volumes:
      - redis_data:/data
    healthcheck:
      test: ["CMD", "redis-cli", "ping"]
      interval: 10s
      timeout: 5s
      retries: 5

  qdrant:
    image: qdrant/qdrant:v1.8.0
    ports:
      - "6333:6333"
      - "6334:6334"
    volumes:
      - qdrant_data:/qdrant/storage
    environment:
      QDRANT__SERVICE__HTTP_PORT: 6333
      QDRANT__SERVICE__GRPC_PORT: 6334

  minio:
    image: minio/minio:latest
    command: server /data --console-address ":9001"
    ports:
      - "9000:9000"
      - "9001:9001"
    environment:
      MINIO_ROOT_USER: minioadmin
      MINIO_ROOT_PASSWORD: minioadmin
    volumes:
      - minio_data:/data
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:9000/minio/health/live"]
      interval: 30s
      timeout: 20s
      retries: 3

  api:
    build:
      context: ..
      dockerfile: docker/Dockerfile.api
    ports:
      - "8000:8000"
    environment:
      - DATABASE_URL=postgresql+asyncpg://postgres:postgres@postgres:5432/haystack
      - QDRANT_URL=http://qdrant:6333
      - REDIS_URL=redis://redis:6379
      - MINIO_ENDPOINT=minio:9000
      - MINIO_ACCESS_KEY=minioadmin
      - MINIO_SECRET_KEY=minioadmin
    depends_on:
      postgres:
        condition: service_healthy
      redis:
        condition: service_healthy
      qdrant:
        condition: service_started
      minio:
        condition: service_healthy
    deploy:
      resources:
        limits:
          memory: 4G
        reservations:
          memory: 2G

  worker:
    build:
      context: ..
      dockerfile: docker/Dockerfile.worker
    environment:
      - DATABASE_URL=postgresql+asyncpg://postgres:postgres@postgres:5432/haystack
      - QDRANT_URL=http://qdrant:6333
      - REDIS_URL=redis://redis:6379
      - MINIO_ENDPOINT=minio:9000
    depends_on:
      - postgres
      - redis
      - qdrant
    deploy:
      replicas: 2
      resources:
        limits:
          memory: 2G

volumes:
  postgres_data:
  redis_data:
  qdrant_data:
  minio_data:
```

---

## 10. Terraform AWS Infrastructure

### Main Module Structure

```
terraform/
├── main.tf
├── variables.tf
├── outputs.tf
├── modules/
│   ├── vpc/
│   ├── ecs/
│   ├── rds/
│   ├── elasticache/
│   ├── alb/
│   └── monitoring/
└── environments/
    ├── dev/
    ├── staging/
    └── prod/
```

### ECS Service Module

```hcl
# modules/ecs/main.tf
resource "aws_ecs_cluster" "main" {
  name = "${var.environment}-haystack-cluster"
  
  setting {
    name  = "containerInsights"
    value = "enabled"
  }
}

resource "aws_ecs_task_definition" "api" {
  family                   = "${var.environment}-haystack-api"
  network_mode             = "awsvpc"
  requires_compatibilities = ["FARGATE"]
  cpu                      = var.api_cpu
  memory                   = var.api_memory
  execution_role_arn       = aws_iam_role.ecs_execution.arn
  task_role_arn            = aws_iam_role.ecs_task.arn
  
  container_definitions = jsonencode([
    {
      name      = "api"
      image     = var.api_image
      cpu       = var.api_cpu
      memory    = var.api_memory
      portMappings = [{
        containerPort = 8000
        protocol      = "tcp"
      }]
      environment = [
        { name = "DATABASE_URL", value = var.database_url },
        { name = "QDRANT_URL", value = var.qdrant_url },
        { name = "REDIS_URL", value = var.redis_url },
      ]
      secrets = [
        { name = "OPENAI_API_KEY", valueFrom = aws_secretsmanager_secret.openai.arn },
        { name = "ANTHROPIC_API_KEY", valueFrom = aws_secretsmanager_secret.anthropic.arn },
      ]
      logConfiguration = {
        logDriver = "awslogs"
        options = {
          "awslogs-group"         = aws_cloudwatch_log_group.api.name
          "awslogs-region"        = var.aws_region
          "awslogs-stream-prefix" = "api"
        }
      }
      healthCheck = {
        command  = ["CMD-SHELL", "curl -f http://localhost:8000/health || exit 1"]
        interval = 30
        timeout  = 10
        retries  = 3
      }
    }
  ])
}

resource "aws_ecs_service" "api" {
  name            = "${var.environment}-haystack-api"
  cluster         = aws_ecs_cluster.main.id
  task_definition = aws_ecs_task_definition.api.arn
  desired_count   = var.api_desired_count
  launch_type     = "FARGATE"
  
  network_configuration {
    subnets         = var.private_subnet_ids
    security_groups = [aws_security_group.ecs_tasks.id]
    assign_public_ip = false
  }
  
  load_balancer {
    target_group_arn = aws_lb_target_group.api.arn
    container_name   = "api"
    container_port   = 8000
  }
  
  deployment_controller {
    type = "ECS"
  }
  
  deployment_circuit_breaker {
    enable   = true
    rollback = true
  }
}

# Auto-scaling
resource "aws_appautoscaling_target" "api" {
  max_capacity       = var.api_max_capacity
  min_capacity       = var.api_min_capacity
  resource_id        = "service/${aws_ecs_cluster.main.name}/${aws_ecs_service.api.name}"
  scalable_dimension = "ecs:service:DesiredCount"
  service_namespace  = "ecs"
}

resource "aws_appautoscaling_policy" "api_cpu" {
  name               = "${var.environment}-haystack-api-cpu-scaling"
  policy_type        = "TargetTrackingScaling"
  resource_id        = aws_appautoscaling_target.api.resource_id
  scalable_dimension = aws_appautoscaling_target.api.scalable_dimension
  service_namespace  = aws_appautoscaling_target.api.service_namespace
  
  target_tracking_scaling_policy_configuration {
    target_value       = 70.0
    predefined_metric_specification {
      predefined_metric_type = "ECSServiceAverageCPUUtilization"
    }
    scale_in_cooldown  = 300
    scale_out_cooldown = 60
  }
}
```

---

## Summary: Technical Talking Points

### "Explain your RAG pipeline"
1. **Ingestion**: Source-specific pipelines → Section-aware chunking → Table/Figure extraction → Multi-vector embedding (BGE-M3/TableBERT/CLIP) → Qdrant + PostgreSQL
2. **Retrieval**: Parallel multi-vector search → RRF(k=60) fusion → Cross-encoder rerank (top-50) → Citation graph expansion (±3 hops)
3. **Generation**: 4-agent LangGraph pipeline (Plan→Execute→Critique→Report) with structured prompts, citation enforcement, revision loop
4. **Evaluation**: RAGAS (4 metrics) + Custom (4 metrics) on golden set, CI/CD gates

### "How do you handle multi-modal content?"
- **Tables**: TableAwareChunker (Camelot) → TableBERT embedder (linearized format) → Separate Qdrant collection
- **Figures**: FigureAwareChunker (CLIP-based detection) → CLIP embedder → Image-text alignment
- **Fusion**: RRF combines all three modalities; cross-encoder reranks joint query+content

### "What's your agent architecture?"
- **LangGraph** for stateful, checkpointed workflows
- **4 specialized agents**: Planner (decomposition), Executor (parallel retrieval/extraction), Critic (verification), Reporter (synthesis)
- **Conditional edges**: Critic controls revision loop (max 3 iterations)
- **Checkpointing**: PostgreSQL-based, enables resume after failure

### "How do you ensure quality?"
- **Evaluation**: 8 metrics with thresholds, golden set of 10+ academic QA pairs
- **CI/CD**: Evaluation runs on every PR, blocks merge on threshold failure
- **Observability**: Prometheus metrics, structured logging, SSE progress streaming
- **Critic Agent**: LLM-as-judge with structured critique (factuality, citations, completeness, coherence)

### "How do you scale?"
- **Vertical**: Quantization (int8/PQ) for vectors, batch embedding, connection pooling
- **Horizontal**: Qdrant sharding by document_id, ECS Fargate autoscaling (CPU/queue depth), Celery workers for ingestion
- **Cost**: Semantic caching (30-50% hit rate), multi-provider routing (local→cheap→premium), spot instances for workers