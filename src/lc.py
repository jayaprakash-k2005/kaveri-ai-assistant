"""The LangChain chat model, pointed at the same free provider as src/llm_client.py."""
from __future__ import annotations

import json
import os
import urllib.request
import uuid
from typing import Any

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_openai import ChatOpenAI

load_dotenv()


def _to_ollama_messages(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            out.append({"role": "system", "content": str(msg.content)})
        elif isinstance(msg, HumanMessage):
            out.append({"role": "user", "content": str(msg.content)})
        elif isinstance(msg, ToolMessage):
            out.append({"role": "tool", "content": str(msg.content)})
        elif isinstance(msg, AIMessage):
            item: dict[str, Any] = {"role": "assistant", "content": str(msg.content or "")}
            if msg.tool_calls:
                item["tool_calls"] = [
                    {
                        "id": tc.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                        "function": {"name": tc["name"], "arguments": tc.get("args") or {}},
                    }
                    for tc in msg.tool_calls
                ]
            out.append(item)
        else:
            out.append({"role": "user", "content": str(msg.content)})
    return out


class _OllamaNativeChat(BaseChatModel):
    """Minimal native /api/chat adapter so explicit OLLAMA_NUM_GPU settings are honored."""

    base_url: str
    model: str
    temperature: float = 0.0
    timeout: float = 300.0
    num_ctx: int = 4096
    num_gpu: int = 0
    bound_tools: list[dict[str, Any]] = []

    @property
    def _llm_type(self) -> str:
        return "ollama-native-chat"

    def bind_tools(self, tools, **kwargs):
        formatted = [convert_to_openai_tool(t) for t in tools]
        return self.model_copy(update={"bound_tools": formatted})

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        base = self.base_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": _to_ollama_messages(messages),
            "stream": False,
            "options": {
                "num_gpu": self.num_gpu,
                "num_ctx": self.num_ctx,
                "temperature": self.temperature,
            },
        }
        if self.bound_tools:
            payload["tools"] = self.bound_tools
        req = urllib.request.Request(
            f"{base}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        msg = data.get("message") or {}
        content = msg.get("content") or ""
        tool_calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            tool_calls.append(
                {
                    "id": tc.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                    "name": fn.get("name", ""),
                    "args": args,
                    "type": "tool_call",
                }
            )
        usage_meta = None
        if data.get("prompt_eval_count") is not None and data.get("eval_count") is not None:
            p_tok = int(data["prompt_eval_count"])
            c_tok = int(data["eval_count"])
            usage_meta = {"input_tokens": p_tok, "output_tokens": c_tok, "total_tokens": p_tok + c_tok}
        ai = AIMessage(content=content, tool_calls=tool_calls, usage_metadata=usage_meta)
        return ChatResult(generations=[ChatGeneration(message=ai)])


def chat_model(temperature: float = 0):
    settings = {name: os.getenv(name) for name in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")}
    missing = [name for name, value in settings.items() if not value]
    if missing:
        names = ", ".join(missing)
        raise RuntimeError(f"Configure {names} in the local .env file before using the model.")
    local_ollama = "localhost:11434" in settings["LLM_BASE_URL"] or \
        "127.0.0.1:11434" in settings["LLM_BASE_URL"]
    if local_ollama and os.getenv("OLLAMA_NUM_GPU", "").strip() != "":
        return _OllamaNativeChat(
            base_url=settings["LLM_BASE_URL"],
            model=settings["LLM_MODEL"],
            temperature=temperature,
            timeout=float(os.getenv("LLM_TIMEOUT", "300")),
            num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "4096")),
            num_gpu=int(os.getenv("OLLAMA_NUM_GPU")),
        )
    options = {}
    if local_ollama:
        # Keep the local model's KV cache within the available host/GPU memory.
        options["extra_body"] = {"options": {"num_ctx": int(os.getenv("OLLAMA_NUM_CTX", "4096"))}}
    return ChatOpenAI(
        base_url=settings["LLM_BASE_URL"],
        api_key=settings["LLM_API_KEY"],
        model=settings["LLM_MODEL"],
        temperature=temperature,
        timeout=float(os.getenv("LLM_TIMEOUT", "300")),
        max_retries=0 if local_ollama else 4,
        **options,
    )
