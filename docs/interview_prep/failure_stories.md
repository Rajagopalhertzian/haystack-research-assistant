# Failure Stories & Lessons Learned

## Overview
Real incidents, bugs, and architectural mistakes encountered during development of the Haystack Multi-Agent Research Assistant. Each story includes root cause, impact, fix, and prevention.

---

## 1. The Format String Injection Bug

### Incident
**Error**: `KeyError: 'claim, issue, suggested_fix'` in CriticAgent during synthesis

**Context**: Multi-agent orchestrator running full research flow; CriticAgent generating critique prompts

**Root Cause**:
```python
# PROBLEMATIC CODE in multi_agent.py
CRITIQUE_PROMPT = """
Analyze the following extraction:
Claim: {claim}
Evidence: {evidence_doc_ids}
Confidence: {confidence}

Issues found: {issue}
Suggested fixes: {suggested_fix}
"""
# Later: prompt.format(claim=..., evidence_doc_ids=..., confidence=...)
# But template has {issue} and {suggested_fix} not in format args!
```

Python's `str.format()` raises `KeyError` for any `{placeholder}` not in kwargs.

**Impact**: Complete pipeline failure on critique step; 100% failure rate for multi-agent flow

**Fix**: Escape all curly braces not meant as placeholders:
```python
# FIXED: Double braces for literal curly braces in JSON examples
CRITIQUE_PROMPT = """
Analyze the following extraction:
Claim: {claim}
Evidence: {evidence_doc_ids}
Confidence: {confidence}

Return JSON with this structure:
{{
  "claim": "...",
  "evidence_doc_ids": [...],
  "confidence": 0.0,
  "issue": "...",
  "suggested_fix": "..."
}}
"""
```

**Prevention**:
- Add unit test for prompt formatting with dummy data
- Use `string.Template` (safer, $-syntax) for complex templates
- Code review checklist: "All `{` in prompts escaped or parameterized?"

---

## 2. The Mock Side-Effect Order Mismatch

### Incident
**Error**: `AssertionError: assert 'failed' == 'completed'` in `test_full_research_flow`

**Context**: Integration test for ResearchOrchestrator with mocked LLM providers

**Root Cause**: Mock `side_effect` sequence didn't match actual call order:
```python
# TEST CODE - WRONG ORDER
mock_llm.chat.side_effect = [
    planner_response,      # 1st call: Planner
    critic_response,       # 2nd call: Critic (WRONG - Executor called first!)
    executor_response,     # 3rd call: Executor
    reporter_response,     # 4th call: Reporter
]
```

Actual orchestrator flow: Planner → Executor → Critic → Reporter

**Impact**: Test flakiness; false confidence in broken code

**Fix**: Align mock sequence with actual execution order:
```python
mock_llm.chat.side_effect = [
    planner_response,      # 1. Planner creates plan
    executor_response,     # 2. Executor runs tasks
    critic_response,       # 3. Critic reviews results
    reporter_response,     # 4. Reporter generates final report
]
```

**Prevention**:
- Document expected call sequence in test docstring
- Use `mock.call_args_list` assertion to verify order
- Integration tests should mirror production flow exactly

---

## 3. The Database Connection Leak in Tests

### Incident
**Error**: `ConnectionRefusedError: [WinError 10061] No connection could be made` during test runs

**Context**: Tests requiring database (API, multi-agent) failing on CI/local without Docker

**Root Cause**: Tests attempted real PostgreSQL connections instead of mocking:
```python
# CONFT.PY - MISSING AUTOUSE FIXTURE
@pytest.fixture
def mock_db_session():
    # Only used when explicitly requested
    ...
```

Tests without explicit `mock_db_session` dependency got real DB connection attempts.

**Impact**: Entire test suite blocked without running PostgreSQL; CI pipeline failures

**Fix**: Autouse fixture that patches at module level:
```python
# CONFT.PY - FIXED
@pytest.fixture(autouse=True)
def mock_database(monkeypatch):
    """Auto-mock database for ALL tests."""
    mock_session = AsyncMock()
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=None)
    
    monkeypatch.setattr(
        "haystack_research.storage.database.get_session_factory",
        lambda: mock_session
    )
```

**Prevention**:
- Default to mocked external dependencies
- Require explicit opt-in for integration tests with real services
- Use `autouse=True` for cross-cutting mocks

---

## 4. The Async Mock Coroutine Attribute Error

### Incident
**Error**: `'coroutine' object has no attribute 'id'` in API tests

**Context**: `test_start_research` - creating research job via FastAPI TestClient

**Root Cause**: Incorrect mocking of async repository method:
```python
# WRONG - returns coroutine, not awaited value
mock_repo.create = AsyncMock(return_value=job)  # job is a coroutine!
```

When FastAPI calls `await repo.create(...)`, it gets a coroutine object, not the Job instance.

**Impact**: All API tests failing with confusing attribute errors

**Fix**: Proper async mock with MagicMock for return value:
```python
# CORRECT
mock_repo = MagicMock()
mock_repo.create = AsyncMock(return_value=job_instance)  # job_instance is actual object
mock_repo.get_by_id = AsyncMock(return_value=job_instance)
```

**Prevention**:
- Pattern: `MagicMock` for the object, `AsyncMock` only for async methods
- Test helper: `create_async_mock(return_value=obj)` utility
- Type-check mock return values in test setup

---

## 5. The UUID Validation Failure

### Incident
**Error**: `ValueError: badly formed hexadecimal UUID string` in API tests

**Context**: `test_get_research_not_found` - testing 404 for invalid job ID

**Root Cause**: Test used string "invalid-uuid" instead of valid UUID format:
```python
# WRONG
response = client.get("/api/v1/research/invalid-uuid")
# FastAPI's UUID path parameter validates format!
```

**Impact**: Test failure masking actual 404 logic

**Fix**: Use valid UUID that doesn't exist:
```python
# CORRECT
import uuid
non_existent_id = uuid.uuid4()  # Valid format, guaranteed not in DB
response = client.get(f"/api/v1/research/{non_existent_id}")
assert response.status_code == 404
```

**Prevention**:
- Always use `uuid.uuid4()` for test IDs
- Never hardcode "invalid" strings for UUID parameters
- Add UUID validation test cases

---

## 6. The Datetime Serialization Bug

### Incident
**Error**: `AttributeError: 'str' object has no attribute 'isoformat'` in ingestion tests

**Context**: `test_run_success` for LocalPDFIngestionPipeline

**Root Cause**: Mock document had string `published_date` instead of datetime:
```python
# WRONG - string instead of datetime
mock_doc = Document(
    content="...",
    meta={"published_date": "2024-01-15"}  # String!
)
# Later code: doc.meta["published_date"].isoformat()  # FAILS
```

**Impact**: Ingestion pipeline tests failing

**Fix**: Use proper datetime objects in test fixtures:
```python
from datetime import datetime
mock_doc = Document(
    content="...",
    meta={"published_date": datetime(2024, 1, 15)}
)
```

**Prevention**:
- Type hints on Document.meta fields
- Factory functions for test documents with correct types
- Pydantic models for document metadata

---

## 7. The Repository Method Signature Mismatch

### Incident
**Error**: `TypeError: BaseRepository.create() takes 1 positional argument but 2 were given`

**Context**: API tests calling `repo.create(job_data)` with dict

**Root Cause**: Repository expected keyword arguments, not dict:
```python
# REPOSITORY SIGNATURE
async def create(self, **kwargs) -> Model:  # Expects kwargs
    ...

# TEST CALL - WRONG
await repo.create(job_dict)  # Passes dict as positional arg
```

**Impact**: All repository-based tests failing

**Fix**: Unpack dict in calls:
```python
# CORRECT
await repo.create(**job_dict)
# Or update repository to accept dict
async def create(self, data: dict) -> Model:
    ...
```

**Prevention**:
- Consistent repository interface (either `**kwargs` or `data: dict`)
- Type hints on all repository methods
- Integration test for repository CRUD operations

---

## 8. The Haystack 3.x Import Breakage

### Incident
**Error**: `ImportError: cannot import name 'SentenceTransformersDocumentEmbedder' from 'haystack.components.embedders'`

**Context**: Upgrading to Haystack 3.x; embedder imports changed

**Root Cause**: Haystack 3.x restructured component imports:
```python
# HAYSTACK 2.x
from haystack.components.embedders import SentenceTransformersDocumentEmbedder

# HAYSTACK 3.x - Different structure or removed
# Need to use native sentence-transformers directly
```

**Impact**: All embedding components broken; ingestion pipeline non-functional

**Fix**: Direct sentence-transformers integration with custom Haystack components:
```python
# Custom BGEM3Embedder wrapping sentence-transformers
class BGEM3Embedder(DocumentEmbedder):
    def __init__(self, model_name="BAAI/bge-m3"):
        self.model = SentenceTransformer(model_name)
    
    def run(self, documents):
        embeddings = self.model.encode([d.content for d in documents])
        for doc, emb in zip(documents, embeddings):
            doc.embedding = emb
        return {"documents": documents}
```

**Prevention**:
- Pin Haystack version in requirements (`haystack-ai==2.x`)
- Abstract embedder interface; swap implementations without pipeline changes
- Integration test for embedder components

---

## 9. The Ollama Mock Response Format Error

### Incident
**Error**: `AttributeError: 'coroutine' object has no attribute 'get'` in LLM provider tests

**Context**: `TestOllamaProvider::test_chat` with mocked aiohttp response

**Root Cause**: Incorrect async mock for aiohttp response:
```python
# WRONG - mock_response is a coroutine, not a response object
mock_response = AsyncMock()
mock_response.json = AsyncMock(return_value={"message": {"content": "test"}})
mock_session.post.return_value.__aenter__.return_value = mock_response
```

**Impact**: Ollama provider tests failing

**Fix**: Proper aiohttp response mocking:
```python
# CORRECT
mock_response = MagicMock()
mock_response.status = 200
mock_response.json = AsyncMock(return_value={"message": {"content": "test"}})
mock_session.post.return_value.__aenter__.return_value = mock_response
```

**Prevention**:
- Use `MagicMock` for response objects, `AsyncMock` only for async methods
- Test helper for common aiohttp mock patterns

---

## 10. The Pydantic Validation Error on LLM Responses

### Incident
**Error**: `ValidationError: finish_reason should be string` in Groq/OpenAI provider tests

**Context**: Mock LLM responses missing required fields

**Root Cause**: Mock response structure didn't match provider's Pydantic model:
```python
# MOCK - MISSING finish_reason on choice
mock_response = {
    "choices": [{
        "message": {"content": "test", "role": "assistant"}
        # Missing: "finish_reason": "stop"
    }]
}
```

**Impact**: Provider tests failing with validation errors

**Fix**: Complete mock response matching API schema:
```python
mock_response = {
    "choices": [{
        "message": {"content": "test", "role": "assistant"},
        "finish_reason": "stop",
        "index": 0
    }],
    "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
}
```

**Prevention**:
- Use actual provider SDK response objects in tests when possible
- Schema validation on mock data
- Contract tests for provider response formats

---

## 11. The Missing Method on Ingestion Pipeline

### Incident
**Error**: `AttributeError: 'LocalPDFIngestionPipeline' object has no attribute 'extract_pdf_content'`

**Context**: Ingestion test calling method that didn't exist

**Root Cause**: Test assumed method existed based on interface design, but implementation incomplete:
```python
# TEST EXPECTATION
content = pipeline.extract_pdf_content(pdf_path)

# ACTUAL CLASS - METHOD MISSING
class LocalPDFIngestionPipeline:
    def run(self, ...): ...
    # No extract_pdf_content method!
```

**Impact**: Integration test failure; API contract broken

**Fix**: Implement the missing method:
```python
class LocalPDFIngestionPipeline:
    def extract_pdf_content(self, pdf_path: str) -> List[Document]:
        """Extract text, tables, figures from PDF."""
        doc = fitz.open(pdf_path)
        documents = []
        for page_num, page in enumerate(doc):
            # Extract text with section detection
            text = page.get_text()
            # Extract tables
            tables = self.table_chunker.extract_tables(page)
            # Extract figures
            figures = self.figure_chunker.extract_figures(page)
            # Create Document objects
            ...
        return documents
```

**Prevention**:
- TDD: Write test first, implement to make it pass
- Interface validation in CI
- Abstract base class with `@abstractmethod` for required methods

---

## 12. The TableBERT Gated Model Access

### Incident
**Error**: `401 Unauthorized: Repository microsoft/tablebert-base is gated` during embedding

**Context**: TableBERT embedder trying to load gated HuggingFace model

**Root Cause**: `microsoft/tablebert-base` requires authentication/approval on HF Hub

**Impact**: Table embedding fails in production; fallback needed

**Fix**: Graceful fallback with warning:
```python
class TableBERTEmbedder(DocumentEmbedder):
    def __init__(self, model_name="microsoft/tablebert-base", fallback_embedder=None):
        try:
            self.model = SentenceTransformer(model_name)
        except Exception as e:
            logger.warning(f"TableBERT load failed: {e}. Using fallback.")
            self.model = fallback_embedder or BGEM3Embedder()
```

**Prevention**:
- Check model accessibility before committing to dependency
- Always implement fallback for external model dependencies
- Document gated model requirements in setup docs

---

## 13. The NLTK Missing Dependency

### Incident
**Error**: `ModuleNotFoundError: No module named 'nltk'` in semantic chunking

**Context**: AcademicDocumentSplitter using NLTK for sentence tokenization

**Root Cause**: `nltk` not in requirements.txt but used in production code

**Impact**: Runtime import error in production

**Fix**: Add to requirements and handle gracefully:
```python
# requirements.txt
nltk>=3.9.1

# In code - lazy import with fallback
try:
    import nltk
    nltk.data.find('tokenizers/punkt')
except (ImportError, LookupError):
    # Fallback to simple split
    sentences = text.split('. ')
```

**Prevention**:
- `pip-audit` or `pipdeptree` in CI to catch missing deps
- Dependency scanning in pre-commit hooks
- Vendor critical small dependencies if needed

---

## Summary: Prevention Checklist for Interviews

### Testing
- [ ] Mock external dependencies by default (autouse fixtures)
- [ ] Align mock side_effect order with actual call sequence
- [ ] Use valid UUIDs, datetimes, proper types in test data
- [ ] MagicMock for objects, AsyncMock for async methods only

### Prompt Engineering
- [ ] Escape all literal `{` as `{{` in format strings
- [ ] Use string.Template for complex prompts
- [ ] Unit test prompt formatting with sample data

### Dependencies
- [ ] Verify model accessibility (gated/private) before use
- [ ] Implement fallbacks for all external model loads
- [ ] Pin versions; test upgrades in isolation

### Architecture
- [ ] Define clear interfaces (abstract base classes)
- [ ] Dependency injection for testability
- [ ] Separate interface from implementation

### Observability
- [ ] Structured logging with correlation IDs
- [ ] Metrics on all critical paths
- [ ] Distributed tracing for multi-agent flows