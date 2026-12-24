"""Small OpenAI-compatible client adapter for the starter's LLMClient interface."""
from __future__ import annotations

import os
from types import SimpleNamespace

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


class LLMClient:
    def __init__(self):
        self.model = os.getenv("LLM_MODEL", "")
        base_url = os.getenv("LLM_BASE_URL")
        api_key = os.getenv("LLM_API_KEY")
        if not self.model or not base_url or not api_key:
            raise RuntimeError("Configure LLM_BASE_URL, LLM_API_KEY and LLM_MODEL in the environment.")
        local_ollama = "localhost:11434" in base_url or "127.0.0.1:11434" in base_url
        self._client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=float(os.getenv("LLM_TIMEOUT", "300")),
            max_retries=0 if local_ollama else int(os.getenv("LLM_MAX_RETRIES", "2")),
        )
        self.usage = {"tokens_in": 0, "tokens_out": 0}
        self.usage_available = False
        self._usage_seen = False
        self._usage_incomplete = False

    def chat(self, messages, stream=False, temperature=None):
        if stream:
            raise ValueError("Streaming is not supported by this adapter.")
        kwargs = {"model": self.model, "messages": messages}
        if temperature is not None:
            kwargs["temperature"] = temperature
        local_ollama = "localhost:11434" in os.getenv("LLM_BASE_URL", "") or "127.0.0.1:11434" in os.getenv("LLM_BASE_URL", "")
        if local_ollama and os.getenv("OLLAMA_NUM_GPU", "").strip() != "":
            import json as _json
            import urllib.error as _urllib_error
            import urllib.request as _urllib_request

            base = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/")
            if base.endswith("/v1"):
                base = base[:-3]
            opts = {"num_gpu": int(os.getenv("OLLAMA_NUM_GPU"))}
            if os.getenv("OLLAMA_NUM_CTX", "").strip() != "":
                opts["num_ctx"] = int(os.getenv("OLLAMA_NUM_CTX"))
            if temperature is not None:
                opts["temperature"] = float(temperature)
            payload = {"model": self.model, "messages": messages, "stream": False, "options": opts}
            url = f"{base}/api/chat"
            req = _urllib_request.Request(
                url,
                data=_json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            try:
                with _urllib_request.urlopen(req, timeout=float(os.getenv("LLM_TIMEOUT", "300"))) as resp:
                    data = _json.loads(resp.read().decode("utf-8"))
            except _urllib_error.HTTPError as exc:
                self._usage_incomplete = True
                self.usage_available = False
                detail = exc.read().decode("utf-8", errors="replace").strip()[:300]
                raise RuntimeError(f"Ollama HTTP {exc.code} from {url}: {detail}") from exc
            p_tok = data.get("prompt_eval_count")
            c_tok = data.get("eval_count")
            if p_tok is None or c_tok is None:
                self._usage_incomplete = True
                self.usage_available = False
            else:
                self.usage["tokens_in"] += int(p_tok)
                self.usage["tokens_out"] += int(c_tok)
                self._usage_seen = True
                self.usage_available = self._usage_seen and not self._usage_incomplete
            usage = SimpleNamespace(prompt_tokens=p_tok, completion_tokens=c_tok) if (p_tok is not None and c_tok is not None) else None
            content = (data.get("message") or {}).get("content", "") or ""
            return SimpleNamespace(content=content, usage=usage, model=data.get("model", self.model))
        try:
            response = self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            self._usage_incomplete = True
            self.usage_available = False
            text = str(exc).casefold()
            oom = "out of memory" in text or "failed to allocate" in text or ("cuda" in text and "memory" in text)
            if not (local_ollama and oom):
                raise
            # One bounded retry lowers the context allocation while preserving
            # the configured model. If it still fails, surface the real error.
            retry_ctx = max(1024, int(os.getenv("OLLAMA_OOM_RETRY_NUM_CTX", "2048")))
            kwargs["extra_body"] = {"options": {"num_ctx": retry_ctx}}
            response = self._client.chat.completions.create(**kwargs)
        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None) if usage else None
        completion_tokens = getattr(usage, "completion_tokens", None) if usage else None
        if prompt_tokens is None or completion_tokens is None:
            self._usage_incomplete = True
            self.usage_available = False
        else:
            self.usage["tokens_in"] += int(prompt_tokens)
            self.usage["tokens_out"] += int(completion_tokens)
            self._usage_seen = True
            self.usage_available = self._usage_seen and not self._usage_incomplete
        return SimpleNamespace(content=response.choices[0].message.content or "",
                               usage=usage, model=getattr(response, "model", self.model))
