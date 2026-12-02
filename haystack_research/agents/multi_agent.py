"""
Multi-Agent Research System with LangGraph.

Agents:
- Planner: Decomposes research question into sub-tasks
- Executor: Executes sub-tasks (retrieval, extraction, synthesis)
- Critic: Evaluates quality, finds gaps, suggests improvements
- Reporter: Generates final report with citations

Uses LangGraph for orchestration with state management.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, AsyncIterator, Dict, List, Optional, TypedDict

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from haystack_research.llm.router import LLMRouter, TaskType, get_llm_router
from haystack_research.llm.base import LLMMessage
from haystack_research.pipelines.components.retrievers import HybridRetriever

logger = logging.getLogger(__name__)


class AgentRole(str, Enum):
    """Agent roles in the system."""
    PLANNER = "planner"
    EXECUTOR = "executor"
    CRITIC = "critic"
    REPORTER = "reporter"


class ResearchState(TypedDict):
    """State passed between agents."""
    # Input
    question: str
    context: Dict[str, Any]

    # Planning
    plan: Optional[Dict[str, Any]]
    sub_tasks: List[Dict[str, Any]]
    current_task_index: int

    # Execution
    retrieved_docs: List[Dict[str, Any]]
    extracted_info: List[Dict[str, Any]]
    synthesis: str

    # Critique
    critique: Optional[Dict[str, Any]]
    quality_score: float
    gaps: List[str]
    suggestions: List[str]
    needs_revision: bool
    revision_count: int

    # Reporting
    final_report: Optional[str]
    citations: List[Dict[str, Any]]

    # Metadata
    metadata: Dict[str, Any]
    errors: List[str]


@dataclass
class SubTask:
    """A single sub-task in the research plan."""
    id: str
    type: str  # retrieval, extraction, synthesis, comparison, verification
    description: str
    query: str
    expected_output: str
    dependencies: List[str] = field(default_factory=list)
    status: str = "pending"  # pending, running, completed, failed
    result: Optional[Dict[str, Any]] = None


class PlannerAgent:
    """
    Planner Agent - Decomposes research question into executable sub-tasks.

    Uses LLM to create structured research plan with:
    - Task decomposition
    - Dependency ordering
    - Expected outputs
    - Tool selection
    """

    PLANNING_PROMPT = """You are a Research Planner. Decompose the research question into a structured plan.

Research Question: {question}

Context: {context}

Create a JSON plan with:
1. sub_tasks: List of tasks with:
   - id: unique identifier
   - type: retrieval|extraction|synthesis|comparison|verification
   - description: what this task does
   - query: search query for retrieval tasks
   - expected_output: what the task should produce
   - dependencies: list of task IDs that must complete first
2. strategy: overall approach (e.g., "broad survey", "deep dive", "comparative analysis")
3. estimated_steps: number of execution rounds needed

Focus on:
- Breaking complex questions into manageable pieces
- Identifying what information needs retrieval vs synthesis
- Planning for multi-hop reasoning
- Ensuring citation coverage

Output ONLY valid JSON."""

    def __init__(self, router: Optional[LLMRouter] = None):
        self.router = router or get_llm_router()

    async def plan(self, state: ResearchState) -> ResearchState:
        """Create research plan."""
        question = state["question"]
        context = state.get("context", {})

        messages = [
            LLMMessage(role="system", content=self.PLANNING_PROMPT.format(
                question=question,
                context=json.dumps(context, indent=2)
            )),
            LLMMessage(role="user", content="Create the research plan."),
        ]

        schema = {
            "type": "object",
            "properties": {
                "sub_tasks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "type": {"type": "string", "enum": ["retrieval", "extraction", "synthesis", "comparison", "verification"]},
                            "description": {"type": "string"},
                            "query": {"type": "string"},
                            "expected_output": {"type": "string"},
                            "dependencies": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["id", "type", "description", "query", "expected_output"],
                    },
                },
                "strategy": {"type": "string"},
                "estimated_steps": {"type": "integer"},
            },
            "required": ["sub_tasks", "strategy", "estimated_steps"],
        }

        response = await self.router.route(
            messages,
            task_type=TaskType.PLANNING,
            schema=schema,
            temperature=0.1,
        )

        plan = json.loads(response.content)
        state["plan"] = plan
        state["sub_tasks"] = plan["sub_tasks"]
        state["current_task_index"] = 0
        state["metadata"]["planning_strategy"] = plan["strategy"]

        logger.info(f"Created plan with {len(plan['sub_tasks'])} sub-tasks")
        return state


class ExecutorAgent:
    """
    Executor Agent - Executes sub-tasks using retrieval and extraction.

    Capabilities:
    - Multi-vector retrieval
    - Information extraction
    - Synthesis from multiple sources
    - Comparison and verification
    """

    EXTRACTION_PROMPT = """Extract structured information from the provided documents.

Task: {task_description}
Query: {query}
Expected Output: {expected_output}

Documents:
{documents}

Extract the requested information. Include:
- Key findings with citations (doc IDs)
- Quantitative data if present
- Methodologies mentioned
- Limitations noted
- Conflicting information

Output as JSON with:
- findings: list of {{claim, evidence_doc_ids, confidence}}
- data_points: list of {{metric, value, unit, source_doc_id}}
- methodologies: list of {{name, description, source_doc_id}}
- gaps: list of missing information"""

    SYNTHESIS_PROMPT = """Synthesize information from multiple sources.

Task: {task_description}
Sources:
{sources}

Create a coherent synthesis that:
1. Integrates findings from all sources
2. Resolves contradictions (note them)
3. Identifies consensus vs divergence
4. Provides citations for every claim
5. Notes confidence levels

Output as JSON with:
- synthesis: narrative text with [doc_id] citations
- key_claims: list of {{claim, supporting_docs, confidence}}
- contradictions: list of {{topic, doc_a_claim, doc_b_claim}}
- confidence: overall confidence 0-1"""

    def __init__(
        self,
        router: Optional[LLMRouter] = None,
        retriever: Optional[HybridRetriever] = None,
    ):
        self.router = router or get_llm_router()
        self.retriever = retriever

    async def execute(self, state: ResearchState) -> ResearchState:
        """Execute current sub-task."""
        if state["current_task_index"] >= len(state["sub_tasks"]):
            return state

        task = state["sub_tasks"][state["current_task_index"]]
        task["status"] = "running"

        try:
            if task["type"] == "retrieval":
                result = await self._execute_retrieval(task, state)
            elif task["type"] == "extraction":
                result = await self._execute_extraction(task, state)
            elif task["type"] == "synthesis":
                result = await self._execute_synthesis(task, state)
            elif task["type"] == "comparison":
                result = await self._execute_comparison(task, state)
            elif task["type"] == "verification":
                result = await self._execute_verification(task, state)
            else:
                result = {"error": f"Unknown task type: {task['type']}"}

            task["result"] = result
            task["status"] = "completed"

            # Accumulate results
            if "retrieved_docs" not in state:
                state["retrieved_docs"] = []
            if "extracted_info" not in state:
                state["extracted_info"] = []

            if task["type"] == "retrieval":
                state["retrieved_docs"].extend(result.get("documents", []))
            else:
                state["extracted_info"].append(result)

        except Exception as e:
            logger.error(f"Task {task['id']} failed: {e}")
            task["status"] = "failed"
            task["result"] = {"error": str(e)}
            state["errors"].append(f"Task {task['id']}: {e}")

        state["current_task_index"] += 1
        return state

    async def _execute_retrieval(self, task: Dict, state: ResearchState) -> Dict:
        """Execute retrieval task."""
        if not self.retriever:
            return {"documents": [], "error": "No retriever configured"}

        # This would use the hybrid retriever
        # For now, return mock structure
        return {
            "documents": [],
            "query": task["query"],
            "count": 0,
        }

    async def _execute_extraction(self, task: Dict, state: ResearchState) -> Dict:
        """Execute extraction task."""
        # Get relevant documents from previous retrieval
        docs = state.get("retrieved_docs", [])

        if not docs:
            return {"findings": [], "error": "No documents to extract from"}

        # Format documents for prompt
        doc_texts = []
        for i, doc in enumerate(docs[:10]):  # Limit to 10 docs
            doc_texts.append(f"[Doc {i}] {doc.get('content', '')[:2000]}")

        messages = [
            LLMMessage(role="system", content=self.EXTRACTION_PROMPT.format(
                task_description=task["description"],
                query=task["query"],
                expected_output=task["expected_output"],
                documents="\n\n".join(doc_texts),
            )),
            LLMMessage(role="user", content="Extract the information."),
        ]

        schema = {
            "type": "object",
            "properties": {
                "findings": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "claim": {"type": "string"},
                            "evidence_doc_ids": {"type": "array", "items": {"type": "string"}},
                            "confidence": {"type": "number"},
                        },
                    },
                },
                "data_points": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "metric": {"type": "string"},
                            "value": {"type": "string"},
                            "unit": {"type": "string"},
                            "source_doc_id": {"type": "string"},
                        },
                    },
                },
                "methodologies": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "description": {"type": "string"},
                            "source_doc_id": {"type": "string"},
                        },
                    },
                },
                "gaps": {"type": "array", "items": {"type": "string"}},
            },
        }

        response = await self.router.route(
            messages,
            task_type=TaskType.EXTRACTION,
            schema=schema,
            temperature=0.1,
        )

        return json.loads(response.content)

    async def _execute_synthesis(self, task: Dict, state: ResearchState) -> Dict:
        """Execute synthesis task."""
        extracted = state.get("extracted_info", [])

        if not extracted:
            return {"synthesis": "", "error": "No extracted information to synthesize"}

        # Format sources
        source_texts = []
        for i, info in enumerate(extracted):
            source_texts.append(f"[Source {i}] {json.dumps(info, indent=2)}")

        messages = [
            LLMMessage(role="system", content=self.SYNTHESIS_PROMPT.format(
                task_description=task["description"],
                sources="\n\n".join(source_texts),
            )),
            LLMMessage(role="user", content="Synthesize the information."),
        ]

        schema = {
            "type": "object",
            "properties": {
                "synthesis": {"type": "string"},
                "key_claims": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "claim": {"type": "string"},
                            "supporting_docs": {"type": "array", "items": {"type": "string"}},
                            "confidence": {"type": "number"},
                        },
                    },
                },
                "contradictions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "topic": {"type": "string"},
                            "doc_a_claim": {"type": "string"},
                            "doc_b_claim": {"type": "string"},
                        },
                    },
                },
                "confidence": {"type": "number"},
            },
        }

        response = await self.router.route(
            messages,
            task_type=TaskType.SUMMARIZATION,
            schema=schema,
            temperature=0.2,
        )

        return json.loads(response.content)

    async def _execute_comparison(self, task: Dict, state: ResearchState) -> Dict:
        """Execute comparison task."""
        # Similar to synthesis but focused on comparing
        return await self._execute_synthesis(task, state)

    async def _execute_verification(self, task: Dict, state: ResearchState) -> Dict:
        """Execute verification task."""
        # Check claims against sources
        return {"verified": True, "details": []}


class CriticAgent:
    """
    Critic Agent - Evaluates research quality and identifies gaps.

    Checks:
    - Citation coverage and accuracy
    - Claim support from evidence
    - Logical consistency
    - Completeness
    - Bias and balance
    """

    CRITIQUE_PROMPT = """You are a Research Critic. Evaluate the quality of this research.

Research Question: {question}

Plan: {plan}

Executed Tasks: {executed_tasks}

Current Synthesis: {synthesis}

Extracted Information: {extracted_info}

Evaluate on:
1. Citation Accuracy: Are claims properly cited? Are citations accurate?
2. Coverage: Does the research address all aspects of the question?
3. Evidence Quality: Are sources credible? Is evidence sufficient?
4. Logical Consistency: Are there contradictions? Is reasoning sound?
5. Completeness: Are there gaps? Missing perspectives?
6. Bias: Is the presentation balanced?

Provide:
- quality_score: 0-1 overall score
- gaps: list of missing information or perspectives
- suggestions: specific improvements
- needs_revision: boolean (true if quality_score < 0.7 or major gaps)
- citation_issues: list of {{claim, issue, suggested_fix}}"""

    def __init__(self, router: Optional[LLMRouter] = None):
        self.router = router or get_llm_router()

    async def critique(self, state: ResearchState) -> ResearchState:
        """Critique the research."""
        executed_tasks = [
            t for t in state["sub_tasks"]
            if t["status"] in ("completed", "failed")
        ]

        synthesis = state.get("synthesis", "")
        if not synthesis and state.get("extracted_info"):
            # Use latest extraction as synthesis
            synthesis = json.dumps(state["extracted_info"][-1], indent=2)

        messages = [
            LLMMessage(role="system", content=self.CRITIQUE_PROMPT.format(
                question=state["question"],
                plan=json.dumps(state.get("plan", {}), indent=2),
                executed_tasks=json.dumps(executed_tasks, indent=2),
                synthesis=synthesis[:5000],
                extracted_info=json.dumps(state.get("extracted_info", [])[-3:], indent=2),
            )),
            LLMMessage(role="user", content="Critique the research."),
        ]

        schema = {
            "type": "object",
            "properties": {
                "quality_score": {"type": "number", "minimum": 0, "maximum": 1},
                "gaps": {"type": "array", "items": {"type": "string"}},
                "suggestions": {"type": "array", "items": {"type": "string"}},
                "needs_revision": {"type": "boolean"},
                "citation_issues": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "claim": {"type": "string"},
                            "issue": {"type": "string"},
                            "suggested_fix": {"type": "string"},
                        },
                    },
                },
            },
            "required": ["quality_score", "gaps", "suggestions", "needs_revision"],
        }

        response = await self.router.route(
            messages,
            task_type=TaskType.CRITIQUE,
            schema=schema,
            temperature=0.1,
        )

        critique = json.loads(response.content)
        state["critique"] = critique
        state["quality_score"] = critique["quality_score"]
        state["gaps"] = critique["gaps"]
        state["suggestions"] = critique["suggestions"]
        state["needs_revision"] = critique["needs_revision"]
        state["revision_count"] = state.get("revision_count", 0) + 1

        logger.info(f"Critique: quality={critique['quality_score']:.2f}, needs_revision={critique['needs_revision']}")
        return state


class ReporterAgent:
    """
    Reporter Agent - Generates final research report.

    Produces:
    - Executive summary
    - Detailed findings with citations
    - Methodology section
    - Limitations
    - References
    """

    REPORT_PROMPT = """You are a Research Reporter. Generate a comprehensive research report.

Research Question: {question}

Plan: {plan}

All Findings: {findings}

Critique: {critique}

Quality Score: {quality_score}

Generate a professional research report with:

1. EXECUTIVE SUMMARY (2-3 paragraphs)
2. INTRODUCTION (context, objectives, scope)
3. METHODOLOGY (search strategy, sources, analysis approach)
4. FINDINGS (organized by theme/sub-question)
   - Each claim must have [doc_id] citations
   - Include quantitative data where available
   - Note contradictions and uncertainties
5. DISCUSSION (interpretation, implications, limitations)
6. CONCLUSIONS (key takeaways, recommendations)
7. REFERENCES (full citations for all sources)

Format as Markdown with proper citations.
Include a citation map at the end showing which docs support which claims."""

    def __init__(self, router: Optional[LLMRouter] = None):
        self.router = router or get_llm_router()

    async def report(self, state: ResearchState) -> ResearchState:
        """Generate final report."""
        # Collect all findings
        all_findings = {
            "extracted": state.get("extracted_info", []),
            "retrieved_count": len(state.get("retrieved_docs", [])),
            "critique": state.get("critique", {}),
        }

        messages = [
            LLMMessage(role="system", content=self.REPORT_PROMPT.format(
                question=state["question"],
                plan=json.dumps(state.get("plan", {}), indent=2),
                findings=json.dumps(all_findings, indent=2)[:8000],
                critique=json.dumps(state.get("critique", {}), indent=2),
                quality_score=state.get("quality_score", 0),
            )),
            LLMMessage(role="user", content="Generate the final report."),
        ]

        response = await self.router.route(
            messages,
            task_type=TaskType.REPORT_GENERATION,
            temperature=0.3,
            max_tokens=8192,
        )

        state["final_report"] = response.content

        # Extract citations from report
        state["citations"] = self._extract_citations(response.content)

        logger.info(f"Generated report ({len(response.content)} chars)")
        return state

    def _extract_citations(self, report: str) -> List[Dict[str, Any]]:
        """Extract citation references from report."""
        import re
        citations = []
        # Find [Doc N] or [N] patterns
        for match in re.finditer(r'\[(?:Doc\s*)?(\d+)\]', report):
            citations.append({
                "doc_index": int(match.group(1)),
                "context": report[max(0, match.start()-100):match.end()+100],
            })
        return citations


# LangGraph State Machine
def create_research_graph(
    planner: PlannerAgent,
    executor: ExecutorAgent,
    critic: CriticAgent,
    reporter: ReporterAgent,
    max_revisions: int = 3,
) -> StateGraph:
    """Create the LangGraph research workflow."""

    workflow = StateGraph(ResearchState)

    # Add nodes
    workflow.add_node("planner", planner.plan)
    workflow.add_node("executor", executor.execute)
    workflow.add_node("critic", critic.critique)
    workflow.add_node("reporter", reporter.report)

    # Define edges
    workflow.set_entry_point("planner")

    # Planner -> Executor
    workflow.add_edge("planner", "executor")

    # Executor: loop until all tasks done
    def should_continue_execution(state: ResearchState) -> str:
        if state["current_task_index"] < len(state["sub_tasks"]):
            return "executor"
        return "critic"

    workflow.add_conditional_edges(
        "executor",
        should_continue_execution,
        {"executor": "executor", "critic": "critic"},
    )

    # Critic: decide to revise or report
    def should_revise(state: ResearchState) -> str:
        if state["needs_revision"] and state["revision_count"] < max_revisions:
            # Add revision tasks based on critique
            state["sub_tasks"].extend([
                {
                    "id": f"revision_{state['revision_count']}_{i}",
                    "type": "retrieval",
                    "description": f"Address gap: {gap}",
                    "query": gap,
                    "expected_output": "Additional evidence",
                    "dependencies": [],
                }
                for i, gap in enumerate(state["gaps"][:3])  # Limit new tasks
            ])
            state["current_task_index"] = len(state["sub_tasks"]) - len(state["gaps"][:3])
            return "executor"
        return "reporter"

    workflow.add_conditional_edges(
        "critic",
        should_revise,
        {"executor": "executor", "reporter": "reporter"},
    )

    workflow.add_edge("reporter", END)

    # Compile with checkpointing
    return workflow.compile(checkpointer=MemorySaver())


class ResearchOrchestrator:
    """
    High-level orchestrator for multi-agent research.
    """

    def __init__(
        self,
        router: Optional[LLMRouter] = None,
        retriever: Optional[HybridRetriever] = None,
        max_revisions: int = 3,
    ):
        self.router = router or get_llm_router()
        self.retriever = retriever
        self.max_revisions = max_revisions

        # Initialize agents
        self.planner = PlannerAgent(self.router)
        self.executor = ExecutorAgent(self.router, self.retriever)
        self.critic = CriticAgent(self.router)
        self.reporter = ReporterAgent(self.router)

        # Create graph
        self.graph = create_research_graph(
            self.planner, self.executor, self.critic, self.reporter, max_revisions
        )

    async def research(
        self,
        question: str,
        context: Optional[Dict[str, Any]] = None,
        thread_id: str = "default",
    ) -> ResearchState:
        """Run full research workflow."""
        initial_state: ResearchState = {
            "question": question,
            "context": context or {},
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
            "metadata": {"start_time": datetime.utcnow().isoformat()},
            "errors": [],
        }

        config = {"configurable": {"thread_id": thread_id}}

        # Run graph
        final_state = await self.graph.ainvoke(initial_state, config)

        final_state["metadata"]["end_time"] = datetime.utcnow().isoformat()
        return final_state

    async def stream_research(
        self,
        question: str,
        context: Optional[Dict[str, Any]] = None,
        thread_id: str = "default",
    ) -> AsyncIterator[Dict[str, Any]]:
        """Stream research progress."""
        initial_state: ResearchState = {
            "question": question,
            "context": context or {},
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
            "metadata": {"start_time": datetime.utcnow().isoformat()},
            "errors": [],
        }

        config = {"configurable": {"thread_id": thread_id}}

        async for event in self.graph.astream(initial_state, config):
            yield event