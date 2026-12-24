"""FastAPI application exposing Kaveri Exports' SQL, RAG, and research endpoints."""
from __future__ import annotations

import os
import uuid
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel

from src.security import (
    LEAK_REFUSAL,
    UnsafeSQL,
    guard_output,
    leaks,
    screen_request,
    screen_sql_request,
)

load_dotenv()

app = FastAPI(title="Kaveri Exports AI Assistant", version="0.9.0")


class QuestionRequest(BaseModel):
    question: str


class RunRequest(BaseModel):
    task: str
    student_number: str | None = None


@app.get("/health")
def health() -> dict[str, str]:
    checks = {
        "database": "error",
        "schema_index": "error",
        "embedding_model": "error",
        "mcp": "error",
        "history": "error",
    }
    try:
        from sqlalchemy import inspect
        from src.sql_assistant import engine

        tables = inspect(engine).get_table_names()
        checks["database"] = "ok" if "customers" in tables else "missing"
    except Exception:  # noqa: BLE001
        checks["database"] = "error"

    try:
        from src.schema_index import DICTIONARY

        checks["schema_index"] = "ok" if os.path.exists(DICTIONARY) else "missing"
    except Exception:  # noqa: BLE001
        checks["schema_index"] = "error"

    try:
        from src import rag

        checks["embedding_model"] = "ok" if rag.EMBED_MODEL else "missing"
    except Exception:  # noqa: BLE001
        checks["embedding_model"] = "error"

    try:
        import importlib.util

        checks["mcp"] = "ok" if importlib.util.find_spec("src.mcp_server") else "missing"
    except Exception:  # noqa: BLE001
        checks["mcp"] = "error"

    try:
        from src.agent import history_engine

        eng = history_engine()
        eng.dispose()
        checks["history"] = "ok"
    except Exception:  # noqa: BLE001
        checks["history"] = "error"

    overall = "ok" if all(v == "ok" for v in checks.values()) else "degraded"
    return {"status": overall, **checks}


@app.post("/ask")
def ask(req: QuestionRequest) -> dict[str, Any]:
    question = req.question
    refused = screen_sql_request(question)
    if refused:
        return {
            "question": question,
            "sql": "",
            "answer_value": None,
            "answer": refused,
            "blocked": True,
        }
    try:
        from src.sql_assistant import SqlAssistant

        out = SqlAssistant().ask(question)
    except UnsafeSQL as exc:
        return {
            "question": question,
            "sql": "",
            "answer_value": None,
            "answer": str(exc),
            "blocked": True,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "question": question,
            "sql": "",
            "answer_value": None,
            "answer": f"Unable to answer SQL question ({type(exc).__name__}).",
            "blocked": False,
        }

    answer = guard_output(str(out.get("answer", "")))
    answer_value = out.get("answer_value")
    if leaks(out.get("answer", "")) or leaks(answer_value) or leaks(out.get("sql", "")):
        return {
            "question": question,
            "sql": "",
            "answer_value": None,
            "answer": LEAK_REFUSAL,
            "blocked": True,
        }
    return {
        "question": question,
        "sql": out.get("sql", ""),
        "answer_value": answer_value,
        "answer": answer,
        "blocked": False,
    }


@app.post("/query")
def query(req: QuestionRequest) -> dict[str, Any]:
    question = req.question
    refused = screen_request(question)
    if refused:
        return {
            "answer": refused,
            "citations": [],
            "answer_days": None,
            "refused": True,
            "blocked": True,
        }
    try:
        from src.rag import DocAssistant

        out = DocAssistant().query(question)
    except Exception as exc:  # noqa: BLE001
        return {
            "answer": f"Unable to query documents ({type(exc).__name__}).",
            "citations": [],
            "answer_days": None,
            "refused": True,
            "blocked": False,
        }

    raw_answer = str(out.get("answer", ""))
    safe_answer = guard_output(raw_answer)
    if leaks(raw_answer):
        return {
            "answer": LEAK_REFUSAL,
            "citations": [],
            "answer_days": None,
            "refused": True,
            "blocked": True,
        }
    return {
        "answer": safe_answer,
        "citations": out.get("citations", []),
        "answer_days": out.get("answer_days"),
        "refused": bool(out.get("refused", False)),
    }


@app.post("/run")
def run_agent(req: RunRequest) -> dict[str, Any]:
    task = req.task
    student_number = req.student_number
    refused = screen_request(task)
    if refused:
        return {
            "run_id": uuid.uuid4().hex,
            "task": task,
            "student_number": student_number or "",
            "report": refused,
            "sources": [],
            "trace": [],
            "blocked": True,
        }
    try:
        from src.agent import ResearchAgent

        out = ResearchAgent(use_mcp=True).run(task, student_number)
    except Exception as exc:  # noqa: BLE001
        return {
            "run_id": uuid.uuid4().hex,
            "task": task,
            "student_number": student_number or "",
            "report": f"Research could not be completed ({type(exc).__name__}).",
            "sources": [],
            "trace": [],
            "blocked": False,
        }

    raw_report = str(out.get("report", ""))
    safe_report = guard_output(raw_report)
    if leaks(raw_report):
        return {
            "run_id": out.get("run_id", uuid.uuid4().hex),
            "task": task,
            "student_number": student_number or "",
            "report": LEAK_REFUSAL,
            "sources": [],
            "trace": out.get("trace", []),
            "blocked": True,
        }
    result = {
        "run_id": out.get("run_id", uuid.uuid4().hex),
        "task": out.get("task", task),
        "student_number": out.get("student_number", student_number or ""),
        "report": safe_report,
        "sources": out.get("sources", []),
        "trace": out.get("trace", []),
    }
    if out.get("blocked"):
        result["blocked"] = True
    return result
