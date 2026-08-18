"""
Tests for the Gap 1 fix: knowledge_retriever_node now calls the MCP
search_documents tool instead of rag/retriever.py directly, with a
backwards-compat fallback when no tools are supplied.
"""
from types import SimpleNamespace

import pytest

from agent.nodes.knowledge_retriever import knowledge_retriever_node


def _subtask(id_="s1", kind="kb", description="test query"):
    return SimpleNamespace(id=id_, kind=kind, description=description)


def _fake_tool(name, ainvoke_result):
    async def _ainvoke(args):
        return ainvoke_result

    return SimpleNamespace(name=name, ainvoke=_ainvoke)


class TestMCPPath:
    @pytest.mark.asyncio
    async def test_uses_search_documents_tool_and_maps_fields(self):
        mcp_result = {
            "results": [
                {
                    "chunk_id": "c1",
                    "document_id": "d1",
                    "source_path": "documents/technical_docs/foo.md",
                    "category": "technical_docs",
                    "content": "some chunk content",
                    "distance": 0.12,
                }
            ]
        }
        tool = _fake_tool("search_documents", mcp_result)
        state = {"plan": [_subtask()]}

        result = await knowledge_retriever_node(state, tools=[tool])

        assert result["errors"] == []
        assert len(result["retrieved_docs"]) == 1
        doc = result["retrieved_docs"][0]
        assert doc.subtask_id == "s1"
        assert doc.source_path == "documents/technical_docs/foo.md"
        assert doc.content == "some chunk content"
        assert doc.distance == 0.12

    @pytest.mark.asyncio
    async def test_handles_json_string_result(self):
        import json

        mcp_result = {
            "results": [
                {
                    "chunk_id": "c1",
                    "document_id": "d1",
                    "source_path": "documents/notes/n.md",
                    "category": "notes",
                    "content": "note content",
                    "distance": 0.3,
                }
            ]
        }
        tool = _fake_tool("search_documents", json.dumps(mcp_result))
        state = {"plan": [_subtask()]}

        result = await knowledge_retriever_node(state, tools=[tool])

        assert len(result["retrieved_docs"]) == 1
        assert result["retrieved_docs"][0].content == "note content"

    @pytest.mark.asyncio
    async def test_only_queries_kb_and_both_subtasks(self):
        tool = _fake_tool("search_documents", {"results": []})
        state = {
            "plan": [
                _subtask("s1", kind="kb"),
                _subtask("s2", kind="web"),
                _subtask("s3", kind="both"),
            ]
        }

        called_with = []

        async def _ainvoke(args):
            called_with.append(args)
            return {"results": []}

        tool.ainvoke = _ainvoke

        await knowledge_retriever_node(state, tools=[tool])

        assert len(called_with) == 2  # s1 (kb) and s3 (both), not s2 (web)

    @pytest.mark.asyncio
    async def test_missing_search_documents_tool_produces_error_not_crash(self):
        other_tool = _fake_tool("retrieve_document", {})
        state = {"plan": [_subtask()]}

        result = await knowledge_retriever_node(state, tools=[other_tool])

        assert result["retrieved_docs"] == []
        assert len(result["errors"]) == 1
        assert "search_documents" in result["errors"][0]

    @pytest.mark.asyncio
    async def test_tool_call_exception_recorded_as_error_not_raised(self):
        async def _raise(args):
            raise RuntimeError("MCP server unreachable")

        tool = SimpleNamespace(name="search_documents", ainvoke=_raise)
        state = {"plan": [_subtask()]}

        result = await knowledge_retriever_node(state, tools=[tool])

        assert result["retrieved_docs"] == []
        assert "MCP server unreachable" in result["errors"][0]

    @pytest.mark.asyncio
    async def test_no_kb_subtasks_returns_empty_without_calling_tool(self):
        called = []

        async def _ainvoke(args):
            called.append(args)
            return {"results": []}

        tool = SimpleNamespace(name="search_documents", ainvoke=_ainvoke)
        state = {"plan": [_subtask(kind="web")]}

        result = await knowledge_retriever_node(state, tools=[tool])

        assert result["retrieved_docs"] == []
        assert called == []


class TestFallbackPath:
    @pytest.mark.asyncio
    async def test_falls_back_to_rag_retriever_when_tools_is_none(self, monkeypatch):
        fake_result = SimpleNamespace(source_path="documents/papers/p.md", content="c", distance=0.4)

        def fake_retrieve(query):
            return [fake_result]

        monkeypatch.setattr("rag.retriever.retrieve", fake_retrieve)

        state = {"plan": [_subtask()]}
        result = await knowledge_retriever_node(state, tools=None)

        assert len(result["retrieved_docs"]) == 1
        assert result["retrieved_docs"][0].source_path == "documents/papers/p.md"

    @pytest.mark.asyncio
    async def test_fallback_records_retrieve_exception_as_error(self, monkeypatch):
        def fake_retrieve(query):
            raise ConnectionError("db down")

        monkeypatch.setattr("rag.retriever.retrieve", fake_retrieve)

        state = {"plan": [_subtask()]}
        result = await knowledge_retriever_node(state, tools=None)

        assert result["retrieved_docs"] == []
        assert "db down" in result["errors"][0]