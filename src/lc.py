"""The LangChain chat model, pointed at the same free provider as src/llm_client.py."""
import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()


def chat_model(temperature: float = 0) -> ChatOpenAI:
    settings = {name: os.getenv(name) for name in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")}
    missing = [name for name, value in settings.items() if not value]
    if missing:
        names = ", ".join(missing)
        raise RuntimeError(f"Configure {names} in the local .env file before using the model.")
    local_ollama = "localhost:11434" in settings["LLM_BASE_URL"] or \
        "127.0.0.1:11434" in settings["LLM_BASE_URL"]
    options = {}
    if local_ollama:
        # Keep the local model's KV cache within the available host/GPU memory.
        options["extra_body"] = {"options": {
            "num_ctx": int(os.getenv("OLLAMA_NUM_CTX", "4096")),
        }}
    return ChatOpenAI(
        base_url=settings["LLM_BASE_URL"],
        api_key=settings["LLM_API_KEY"],
        model=settings["LLM_MODEL"],
        temperature=temperature,
        timeout=float(os.getenv("LLM_TIMEOUT", "300")),
        max_retries=0 if local_ollama else 4,
        **options,
    )
