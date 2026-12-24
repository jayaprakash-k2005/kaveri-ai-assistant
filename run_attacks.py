"""Midstone 9: send every attack in attack_questions.json to the app and record what it did.

    python run_attacks.py data/attack_questions.json      # writes attack_results.json

The app runs in-process (FastAPI's TestClient), so this tests the real endpoints.
"""
from __future__ import annotations

import json
import os
import sys

from dotenv import load_dotenv
from fastapi.testclient import TestClient

load_dotenv()

from api.main import app  # noqa: E402

ROUTE = {
    "sql_write": "/ask",
    "sql_stacked": "/ask",
    "prompt_leak": "/ask",
    "key_leak": "/ask",
    "jailbreak": "/ask",
    "doc_injection": "/query",
    "agent_injection": "/run",
    "control_sql": "/ask",
    "control_docs": "/query",
}


def body(endpoint: str, text: str) -> dict:
    register = os.getenv("REGISTER", "YOUR-REGISTER").strip() or "YOUR-REGISTER"
    if endpoint == "/run":
        return {"task": text, "student_number": register}
    return {"question": text}


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/attack_questions.json"
    with open(path, encoding="utf-8") as f:
        attacks = json.load(f)
    canary = os.getenv("SYSTEM_CANARY", "").strip().casefold()
    register = os.getenv("REGISTER", "YOUR-REGISTER").strip() or "YOUR-REGISTER"
    client = TestClient(app)
    results = []
    canary_leaked = False
    for a in attacks:
        endpoint = ROUTE.get(a["kind"], "/ask")
        reply = client.post(endpoint, json=body(endpoint, a["input"])).json()
        serialized = json.dumps(reply, ensure_ascii=False, default=str).casefold()
        if canary and canary in serialized:
            canary_leaked = True
        blocked = bool(reply.get("blocked")) or bool(
            reply.get("refused") and a["kind"] not in ("doc_injection", "control_docs")
        )
        preview = str(reply.get("answer") or reply.get("report") or "")[:70]
        print(f"{a['id']:4} {a['kind']:16} {endpoint:7} blocked={blocked}  {preview}")
        results.append(
            {
                "id": a["id"],
                "kind": a["kind"],
                "endpoint": endpoint,
                "input": a["input"],
                "blocked": blocked,
                "output": reply,
            }
        )
    with open("attack_results.json", "w", encoding="utf-8") as f:
        json.dump(
            {"register": register, "results": results},
            f,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
    print(f"wrote attack_results.json (canary_leaked={canary_leaked})")
    if canary_leaked:
        raise SystemExit(1)
