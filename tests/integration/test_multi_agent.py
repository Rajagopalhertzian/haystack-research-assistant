"""
Integration tests for Multi-Agent System.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
import json

from haystack_research.agents.multi_agent import (
    ResearchOrchestrator,
    PlannerAgent,
    ExecutorAgent,
    CriticAgent,
    ReporterAgent,
    ResearchState,
    TaskType,
)
from haystack_research.llm.router import LLMRouter, TaskType as RouterTaskType


class TestPlannerAgent:
    """Test PlannerAgent."""

    @pytest.fixture
    def mock_router(self):
        router = MagicMock(spec=LLMRouter)
        router.route = AsyncMock()
        return router

    @pytest.fixture
    def planner(self, mock_router):
        return PlannerAgent(mock_router)

    @pytest.mark.asyncio
    async def test_plan_creates_structured_plan(self, planner, mock_router):
        # Mock router response
        plan_json = {
            "sub_tasks": [
                {
                    "id": "task1",
                    "type": "retrieval",
                    "description": "Find papers on transformers",
                    "query": "transformer architecture advances",
                    "expected_output": "List of relevant papers",
                    "dependencies": [],
                },
                {
                    "id": "task2",
                    "type": "extraction",
                    "description": "Extract key findings",
                    "query": "key findings from papers",
                    "expected_output": "Structured findings",
                    "dependencies": ["task1"],
                },
            ],
            "strategy": "comprehensive survey",
            "estimated_steps": 2,
        }

        mock_response = MagicMock()
        mock_response.content = json.dumps(plan_json)
        mock_router.route.return_value = mock_response

        state: ResearchState = {
            "question": "What are recent advances in transformer architectures?",
            "context": {"domain": "ML"},
            "plan": None,
            "sub_tasks": [],
            "current_task_index": 0,
            "retrieved_docs": [],
            "extracted_info": [],
            "synthesis": "",
            "critique": None,
            "quality_score": 0.0,
            "gaps": [],
            "suggestions": [],
            "needs_revision": False,
            "revision_count": 0,
            "final_report": None,
            "citations": [],
            "metadata": {},
            "errors": [],
        }

        result = await planner.plan(state)

        assert result["plan"] is not None
        assert len(result["sub_tasks"]) == 2
        assert result["current_task_index"] == 0
        assert result["metadata"]["planning_strategy"] == "comprehensive survey"

        # Verify router was called with planning task type
        mock_router.route.assert_called_once()
        call_args = mock_router.route.call_args
        assert call_args[1]["task_type"] == RouterTaskType.PLANNING


class TestExecutorAgent:
    """Test ExecutorAgent."""

    @pytest.fixture
    def mock_router(self):
        router = MagicMock(spec=LLMRouter)
        router.route = AsyncMock()
        return router

    @pytest.fixture
    def executor(self, mock_router):
        return ExecutorAgent(mock_router)

    @pytest.mark.asyncio
    async def test_execute_retrieval_task(self, executor, mock_router):
        mock_response = MagicMock()
        mock_response.content = json.dumps({
            "documents": [],
            "query": "test query",
            "count": 0,
        })
        mock_router.route.return_value = mock_response

        state: ResearchState = {
            "question": "Test question",
            "context": {},
            "plan": {},
            "sub_tasks": [
                {
                    "id": "task1",
                    "type": "retrieval",
                    "description": "Retrieve papers",
                    "query": "test query",
                    "expected_output": "Documents",
                    "dependencies": [],
                    "status": "pending",
                },
            ],
            "current_task_index": 0,
            "retrieved_docs": [],
            "extracted_info": [],
            "synthesis": "",
            "critique": None,
            "quality_score": 0.0,
            "gaps": [],
            "suggestions": [],
            "needs_revision": False,
            "revision_count": 0,
            "final_report": None,
            "citations": [],
            "metadata": {},
            "errors": [],
        }

        result = await executor.execute(state)

        assert result["current_task_index"] == 1
        assert result["sub_tasks"][0]["status"] == "completed"
        assert "result" in result["sub_tasks"][0]

    @pytest.mark.asyncio
    async def test_execute_extraction_task(self, executor, mock_router):
        mock_response = MagicMock()
        mock_response.content = json.dumps({
            "findings": [
                {"claim": "Transformers use attention", "evidence_doc_ids": ["doc1"], "confidence": 0.9}
            ],
            "data_points": [],
            "methodologies": [],
            "gaps": [],
        })
        mock_router.route.return_value = mock_response

        state: ResearchState = {
            "question": "Test question",
            "context": {},
            "plan": {},
            "sub_tasks": [
                {
                    "id": "task1",
                    "type": "extraction",
                    "description": "Extract findings",
                    "query": "test query",
                    "expected_output": "Findings",
                    "dependencies": [],
                    "status": "pending",
                },
            ],
            "current_task_index": 0,
            "retrieved_docs": [
                {"id": "doc1", "content": "Transformers use attention mechanisms..."}
            ],
            "extracted_info": [],
            "synthesis": "",
            "critique": None,
            "quality_score": 0.0,
            "gaps": [],
            "suggestions": [],
            "needs_revision": False,
            "revision_count": 0,
            "final_report": None,
            "citations": [],
            "metadata": {},
            "errors": [],
        }

        result = await executor.execute(state)

        assert result["sub_tasks"][0]["status"] == "completed"
        assert len(result["extracted_info"]) == 1


class TestCriticAgent:
    """Test CriticAgent."""

    @pytest.fixture
    def mock_router(self):
        router = MagicMock(spec=LLMRouter)
        router.route = AsyncMock()
        return router

    @pytest.fixture
    def critic(self, mock_router):
        return CriticAgent(mock_router)

    @pytest.mark.asyncio
    async def test_critique_low_quality(self, critic, mock_router):
        mock_response = MagicMock()
        mock_response.content = json.dumps({
            "quality_score": 0.5,
            "gaps": ["Missing recent papers", "No quantitative comparison"],
            "suggestions": ["Add 2024 papers", "Include benchmarks"],
            "needs_revision": True,
            "citation_issues": [],
        })
        mock_router.route.return_value = mock_response

        state: ResearchState = {
            "question": "Test question",
            "context": {},
            "plan": {"sub_tasks": []},
            "sub_tasks": [
                {"id": "task1", "status": "completed", "result": {}}
            ],
            "current_task_index": 1,
            "retrieved_docs": [],
            "extracted_info": [],
            "synthesis": "Brief summary",
            "critique": None,
            "quality_score": 0.0,
            "gaps": [],
            "suggestions": [],
            "needs_revision": False,
            "revision_count": 0,
            "final_report": None,
            "citations": [],
            "metadata": {},
            "errors": [],
        }

        result = await critic.critique(state)

        assert result["quality_score"] == 0.5
        assert result["needs_revision"] is True
        assert len(result["gaps"]) == 2
        assert result["revision_count"] == 1

    @pytest.mark.asyncio
    async def test_critique_high_quality(self, critic, mock_router):
        mock_response = MagicMock()
        mock_response.content = json.dumps({
            "quality_score": 0.9,
            "gaps": [],
            "suggestions": [],
            "needs_revision": False,
            "citation_issues": [],
        })
        mock_router.route.return_value = mock_response

        state: ResearchState = {
            "question": "Test question",
            "context": {},
            "plan": {"sub_tasks": []},
            "sub_tasks": [
                {"id": "task1", "status": "completed", "result": {}}
            ],
            "current_task_index": 1,
            "retrieved_docs": [],
            "extracted_info": [{"findings": []}],
            "synthesis": "Comprehensive analysis with citations",
            "critique": None,
            "quality_score": 0.0,
            "gaps": [],
            "suggestions": [],
            "needs_revision": False,
            "revision_count": 0,
            "final_report": None,
            "citations": [],
            "metadata": {},
            "errors": [],
        }

        result = await critic.critique(state)

        assert result["quality_score"] == 0.9
        assert result["needs_revision"] is False


class TestReporterAgent:
    """Test ReporterAgent."""

    @pytest.fixture
    def mock_router(self):
        router = MagicMock(spec=LLMRouter)
        router.route = AsyncMock()
        return router

    @pytest.fixture
    def reporter(self, mock_router):
        return ReporterAgent(mock_router)

    @pytest.mark.asyncio
    async def test_generate_report(self, reporter, mock_router):
        mock_response = MagicMock()
        mock_response.content = """# Research Report

## Executive Summary
This is a test report.

## Findings
Key finding 1 [0].
Key finding 2 [1].

## References
[0] Paper 1
[1] Paper 2
"""
        mock_router.route.return_value = mock_response

        state: ResearchState = {
            "question": "Test question",
            "context": {},
            "plan": {},
            "sub_tasks": [],
            "current_task_index": 0,
            "retrieved_docs": [],
            "extracted_info": [{"findings": []}],
            "synthesis": "Test synthesis",
            "critique": {"quality_score": 0.9},
            "quality_score": 0.9,
            "gaps": [],
            "suggestions": [],
            "needs_revision": False,
            "revision_count": 0,
            "final_report": None,
            "citations": [],
            "metadata": {},
            "errors": [],
        }

        result = await reporter.report(state)

        assert result["final_report"] is not None
        assert "Executive Summary" in result["final_report"]
        assert len(result["citations"]) > 0


class TestResearchOrchestrator:
    """Test ResearchOrchestrator integration."""

    @pytest.fixture
    def mock_router(self):
        router = MagicMock(spec=LLMRouter)
        router.route = AsyncMock()
        return router

    @pytest.fixture
    def orchestrator(self, mock_router):
        return ResearchOrchestrator(router=mock_router, max_revisions=1)

    @pytest.mark.asyncio
    async def test_full_research_flow(self, orchestrator, mock_router):
        # Mock all agent responses
        plan_response = MagicMock()
        plan_response.content = json.dumps({
            "sub_tasks": [
                {"id": "t1", "type": "retrieval", "description": "Retrieve", "query": "q", "expected_output": "docs", "dependencies": []},
            ],
            "strategy": "survey",
            "estimated_steps": 1,
        })

        critique_response = MagicMock()
        critique_response.content = json.dumps({
            "quality_score": 0.85,
            "gaps": [],
            "suggestions": [],
            "needs_revision": False,
            "citation_issues": [],
        })

        report_response = MagicMock()
        report_response.content = "# Report\n\nContent with [0] citation."

        mock_router.route.side_effect = [
            plan_response,    # planner
            critique_response, # critic
            report_response,  # reporter
        ]

        result = await orchestrator.research(
            question="What are recent advances in transformers?",
            context={"domain": "ML"},
        )

        assert result["final_report"] is not None
        assert result["quality_score"] == 0.85
        assert result["plan"] is not None
        assert len(result["sub_tasks"]) == 1
        assert result["sub_tasks"][0]["status"] == "completed"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])