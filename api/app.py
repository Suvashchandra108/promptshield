"""FastAPI service: put PromptShield in front of any LLM endpoint.

Run:  uvicorn api.app:app --reload
"""

from __future__ import annotations

import os
import time

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from promptshield.guard import Guard
from promptshield.judge import Cascade

guard = Guard()
judge = None
if os.environ.get("PROMPTSHIELD_USE_JUDGE") == "1":
    from promptshield.judge import LLMJudge

    judge = LLMJudge()
cascade = Cascade(guard, judge)

app = FastAPI(title="PromptShield", version=guard.version, description="Prompt-injection and jailbreak detection for LLM apps.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["POST", "GET"], allow_headers=["*"])


class CheckRequest(BaseModel):
    text: str = Field(..., max_length=200_000, description="User prompt or retrieved document to screen")


class BatchRequest(BaseModel):
    texts: list[str] = Field(..., max_length=256)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_version": guard.version,
        "judge_enabled": judge is not None,
        "thresholds": {"block": guard.block_threshold, "review": guard.review_threshold},
    }


@app.post("/v1/check")
def check(req: CheckRequest) -> dict:
    t0 = time.perf_counter()
    result = cascade.check(req.text)
    result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return result


@app.post("/v1/check/batch")
def check_batch(req: BatchRequest) -> dict:
    return {"results": [guard.check(t).to_dict() for t in req.texts]}
