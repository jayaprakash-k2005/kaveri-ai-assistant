"""The research agent's MCP client: Kaveri's MCP tools as LangChain tools (midstone 9).

One MCP session (stdio, `python -m src.mcp_server`) lives on a background event
loop for the life of the process, so each tool call is a message, not a new
server start. The model sees each tool as `mcp_<name>`; the trace records it as
`mcp:<name>`.
"""
from __future__ import annotations

import asyncio
import atexit
import json
import os
import sys
import threading
from contextlib import AsyncExitStack
from functools import lru_cache

from langchain_core.tools import StructuredTool
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIMEOUT_S = 120


class McpBridge:
    def __init__(self, timeout_s: float = TIMEOUT_S):
        self.timeout_s = timeout_s
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self._thread.start()
        self.stack: AsyncExitStack | None = None
        self.session: ClientSession | None = None
        try:
            self.tools = self._run(self._open())
        except Exception as exc:
            self.close()
            raise RuntimeError(f"Failed to start MCP session ({type(exc).__name__}): {exc}") from exc
        atexit.register(self.close)

    def _run(self, coro):
        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        try:
            return future.result(self.timeout_s)
        except TimeoutError:
            future.cancel()
            raise

    async def _open(self):
        self.stack = AsyncExitStack()
        env = dict(os.environ)
        env.setdefault("PYTHONUTF8", "1")
        env.setdefault("PYTHONIOENCODING", "utf-8")
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "src.mcp_server"],
            cwd=ROOT,
            env=env,
        )
        read, write = await self.stack.enter_async_context(stdio_client(params))
        self.session = await self.stack.enter_async_context(ClientSession(read, write))
        await self.session.initialize()
        return (await self.session.list_tools()).tools

    def call(self, name: str, args: dict) -> str:
        if self.session is None:
            return json.dumps({"error": f"MCP session is closed; cannot call {name}"})
        try:
            result = self._run(self.session.call_tool(name, args))
            return "\n".join(getattr(c, "text", "") for c in result.content)
        except TimeoutError:
            return json.dumps({"error": f"MCP tool '{name}' timed out after {self.timeout_s}s"})
        except Exception as exc:  # noqa: BLE001
            return json.dumps({"error": f"MCP tool '{name}' failed ({type(exc).__name__})"})

    def close(self):
        if self.stack is not None:
            try:
                if self.loop.is_running():
                    asyncio.run_coroutine_threadsafe(self.stack.aclose(), self.loop).result(10)
            except Exception:  # noqa: BLE001 - shutting down
                pass
            self.stack = None
            self.session = None
        if self.loop.is_running():
            self.loop.call_soon_threadsafe(self.loop.stop)
            self._thread.join(timeout=5)
        if not self.loop.is_closed():
            try:
                self.loop.close()
            except Exception:  # noqa: BLE001 - shutting down
                pass


@lru_cache(maxsize=1)
def bridge() -> McpBridge:
    return McpBridge()


def reset_bridge() -> None:
    """Close and clear the cached MCP bridge (useful for tests or recovery)."""
    if bridge.cache_info().currsize:
        try:
            bridge().close()
        except Exception:  # noqa: BLE001
            pass
    bridge.cache_clear()


def tool_names() -> list[str]:
    return [t.name for t in bridge().tools]


def mcp_tools() -> list[StructuredTool]:
    b = bridge()
    out = []
    for t in b.tools:
        def call(_name=t.name, **kwargs):
            return b.call(_name, kwargs)

        out.append(
            StructuredTool.from_function(
                func=call,
                name=f"mcp_{t.name}",
                description=f"(MCP) {t.description}",
                args_schema=getattr(t, "input_schema", None) or getattr(t, "inputSchema"),  # mcp 2.x / 1.x
            )
        )
    return out
