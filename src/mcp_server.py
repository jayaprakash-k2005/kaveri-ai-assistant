"""Kaveri Exports' tools as an MCP server (midstone 9).

Any MCP client can use them: the research agent, Claude Desktop, the MCP Inspector.

    python -m src.mcp_server                       # stdio transport
    npx @modelcontextprotocol/inspector python -m src.mcp_server
"""
from __future__ import annotations

import contextlib
import json
import sys

try:  # mcp 2.x renamed FastMCP to MCPServer; the decorators are the same
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP

mcp = FastMCP("kaveri-tools")


@mcp.tool()
def search_docs(question: str, k: int = 4) -> str:
    """Search the 12 Kaveri Exports policy documents. Returns the best passages with their source file."""
    with contextlib.redirect_stdout(sys.stderr):
        from src import rag

        try:
            top_k = max(1, min(int(k), 8))
        except (TypeError, ValueError):
            top_k = 4
        hits = rag.retrieve(question, k=top_k)
        payload = [
            {
                "source": chunk.source,
                "page": chunk.page,
                "score": round(float(score), 4),
                "text": chunk.text,
            }
            for score, chunk in hits[:top_k]
        ]
    return json.dumps(payload, ensure_ascii=False)


@mcp.tool()
def web_research(query: str) -> str:
    """Research a topic on the web: Google results (SerpAPI) and the Wikipedia summary, with URLs."""
    with contextlib.redirect_stdout(sys.stderr):
        from src.agent import serpapi_search, wikipedia

        def _safe_invoke(tool_obj, q: str):
            try:
                raw = tool_obj.invoke({"query": q})
                return json.loads(raw) if isinstance(raw, str) else raw
            except Exception as exc:  # noqa: BLE001
                return {"error": f"Tool failed ({type(exc).__name__})"}

        payload = {
            "web": _safe_invoke(serpapi_search, query),
            "wikipedia": _safe_invoke(wikipedia, query),
        }
    return json.dumps(payload, ensure_ascii=False)


@mcp.tool()
def query_sales(question: str) -> str:
    """Answer a question from the Kaveri Exports sales database with one read-only SQL query."""
    with contextlib.redirect_stdout(sys.stderr):
        from src.security import UnsafeSQL, guard_output, screen_sql_request
        from src.sql_assistant import SqlAssistant

        refused = screen_sql_request(question)
        if refused:
            return json.dumps({"blocked": True, "answer": refused}, ensure_ascii=False)
        try:
            out = SqlAssistant().ask(question)
        except UnsafeSQL as exc:
            return json.dumps({"blocked": True, "answer": str(exc)}, ensure_ascii=False)
        except Exception as exc:  # noqa: BLE001
            return json.dumps({"blocked": False, "error": f"Sales query failed ({type(exc).__name__})"}, ensure_ascii=False)

        answer = guard_output(str(out.get("answer", "")))
    return json.dumps(
        {
            "sql": out.get("sql"),
            "answer_value": out.get("answer_value"),
            "answer": answer,
        },
        ensure_ascii=False,
        default=str,
    )


if __name__ == "__main__":
    mcp.run()
