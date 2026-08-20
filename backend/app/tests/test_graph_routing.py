"""
Tests for the Gap 4 fix: the verification retry loop must not re-enter the
web_researcher/knowledge_retriever fan-out (fan-in deadlock risk flagged in
the original graph.py comment). Covers:

  1. route_after_verification sends the retry to "gather_more_evidence",
     never back to "web_researcher" directly.
  2. gather_more_evidence_node calls both underlying node functions and
     correctly merges their partial state updates (list fields concatenate,
     non-list fields don't silently clobber each other in a way that loses
     data).
  3. The MAX_VERIFICATION_PASSES cap still terminates the loop.

These are unit tests against the routing/merge logic directly — they don't
compile or run the actual StateGraph (no checkpointer, no LLM calls needed).
"""
import pytest

from agent.graph import (
    MAX_VERIFICATION_PASSES,
    gather_more_evidence_node,
    route_after_verification,
)


class TestRouteAfterVerification:
    def test_low_confidence_under_cap_routes_to_gather_more_evidence(self):
        state = {"low_confidence_claim_ids": ["c1"], "verification_pass": 0}
        assert route_after_verification(state) == "gather_more_evidence"

    def test_low_confidence_at_cap_routes_to_report_generator(self):
        state = {
            "low_confidence_claim_ids": ["c1"],
            "verification_pass": MAX_VERIFICATION_PASSES,
        }
        assert route_after_verification(state) == "report_generator"

    def test_no_low_confidence_routes_to_report_generator(self):
        state = {"low_confidence_claim_ids": [], "verification_pass": 0}
        assert route_after_verification(state) == "report_generator"

    def test_missing_keys_default_to_report_generator(self):
        # low_confidence_claim_ids/verification_pass are absent on a
        # fresh/never-looped state — must not KeyError.
        assert route_after_verification({}) == "report_generator"

    def test_never_routes_directly_to_web_researcher(self):
        """Regression guard for the original bug: the retry key must be
        'gather_more_evidence', not 'web_researcher' — routing straight back
        to web_researcher is exactly the fan-in deadlock risk this fixes."""
        state = {"low_confidence_claim_ids": ["c1"], "verification_pass": 0}
        assert route_after_verification(state) != "web_researcher"


class TestGatherMoreEvidenceNode:
    """gather_more_evidence_node is async (Gap 1 made knowledge_retriever_node
    async too, since it awaits an MCP tool call) — these tests must await it
    and stub knowledge_retriever_node with an async fake to match its real
    signature `(state, tools=None) -> dict`."""

    @pytest.mark.asyncio
    async def test_calls_both_underlying_nodes_and_merges_list_fields(self, monkeypatch):
        def fake_web_researcher(state):
            return {"research_results": ["web-finding-1"], "errors": []}

        async def fake_knowledge_retriever(state, tools=None):
            return {"retrieved_docs": ["kb-doc-1"], "errors": ["kb warning"]}

        monkeypatch.setattr("agent.graph.web_researcher_node", fake_web_researcher)
        monkeypatch.setattr("agent.graph.knowledge_retriever_node", fake_knowledge_retriever)

        result = await gather_more_evidence_node({"query": "test query"})

        assert result["research_results"] == ["web-finding-1"]
        assert result["retrieved_docs"] == ["kb-doc-1"]
        # both nodes' "errors" lists must be concatenated, not overwritten
        assert result["errors"] == ["kb warning"]

    @pytest.mark.asyncio
    async def test_merges_overlapping_list_keys_from_both_nodes(self, monkeypatch):
        monkeypatch.setattr(
            "agent.graph.web_researcher_node",
            lambda state: {"errors": ["web error"]},
        )

        async def fake_kb(state, tools=None):
            return {"errors": ["kb error"]}

        monkeypatch.setattr("agent.graph.knowledge_retriever_node", fake_kb)

        result = await gather_more_evidence_node({})

        assert result["errors"] == ["web error", "kb error"]

    @pytest.mark.asyncio
    async def test_both_underlying_nodes_receive_the_same_state(self, monkeypatch):
        received = {}

        def fake_web_researcher(state):
            received["web"] = state
            return {}

        async def fake_knowledge_retriever(state, tools=None):
            received["kb"] = state
            return {}

        monkeypatch.setattr("agent.graph.web_researcher_node", fake_web_researcher)
        monkeypatch.setattr("agent.graph.knowledge_retriever_node", fake_knowledge_retriever)

        input_state = {"query": "shared state test", "verification_pass": 1}
        await gather_more_evidence_node(input_state)

        assert received["web"] == input_state
        assert received["kb"] == input_state

    @pytest.mark.asyncio
    async def test_forwards_tools_param_to_knowledge_retriever(self, monkeypatch):
        received_tools = {}

        async def fake_knowledge_retriever(state, tools=None):
            received_tools["tools"] = tools
            return {}

        monkeypatch.setattr("agent.graph.web_researcher_node", lambda state: {})
        monkeypatch.setattr("agent.graph.knowledge_retriever_node", fake_knowledge_retriever)

        sentinel_tools = ["fake-tool"]
        await gather_more_evidence_node({}, tools=sentinel_tools)

        assert received_tools["tools"] is sentinel_tools

    @pytest.mark.asyncio
    async def test_empty_updates_from_both_nodes_returns_empty_dict(self, monkeypatch):
        monkeypatch.setattr("agent.graph.web_researcher_node", lambda state: {})

        async def fake_kb(state, tools=None):
            return {}

        monkeypatch.setattr("agent.graph.knowledge_retriever_node", fake_kb)

        assert await gather_more_evidence_node({}) == {}


class TestGraphWiring:
    """Structural checks on the compiled graph itself: the retry loop must
    go through gather_more_evidence and must NOT contain a direct
    evidence_verifier -> web_researcher edge (the original deadlock risk)."""

    @pytest.fixture
    def compiled_graph(self, monkeypatch):
        # ModelRouter needs real API keys to construct in some setups —
        # stub it so this test only exercises graph wiring, not routing/LLM
        # behavior.
        class _StubRouter:
            pass

        from agent.graph import build_graph

        return build_graph(router=_StubRouter())

    def test_gather_more_evidence_node_present(self, compiled_graph):
        node_names = set(compiled_graph.get_graph().nodes.keys())
        assert "gather_more_evidence" in node_names

    def test_no_direct_evidence_verifier_to_web_researcher_edge(self, compiled_graph):
        edges = compiled_graph.get_graph().edges
        direct_retry_edge = any(
            e.source == "evidence_verifier" and e.target == "web_researcher" for e in edges
        )
        assert not direct_retry_edge, (
            "evidence_verifier must not route directly back to web_researcher — "
            "that's the fan-in deadlock risk this fix removes."
        )

    def test_gather_more_evidence_loops_back_to_evidence_verifier(self, compiled_graph):
        edges = compiled_graph.get_graph().edges
        loop_back = any(
            e.source == "gather_more_evidence" and e.target == "evidence_verifier" for e in edges
        )
        assert loop_back