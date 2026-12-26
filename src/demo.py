"""Public demo: 18 recorded results of a real run plus one live request with limits.

The table comes from `output/output.json`, so opening the page costs no model calls.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import OrderedDict, deque
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.llm_client import build_classifier

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent
# The function lives for 60 s; stop earlier to have time to answer.
TIMEOUT_S = 40.0


class RunLimiter:
    """Model calls per address per hour and in total per day.

    Counted in process memory. Serverless keeps several copies of the process, so this
    stops casual abuse; the exact ceiling is the daily quota of the key itself.
    """

    MAX_ADDRESSES = 2000

    def __init__(self, per_hour: int, per_day: int, clock=time.monotonic):
        self.per_hour, self.per_day, self._clock = per_hour, per_day, clock
        self._by_address: OrderedDict[str, deque] = OrderedDict()
        self._all: deque = deque()

    def check(self, address: str) -> Optional[str]:
        """None if allowed (and the attempt is counted), otherwise a reason code."""
        now = self._clock()
        while self._all and now - self._all[0] > 86_400:
            self._all.popleft()
        if len(self._all) >= self.per_day:
            return "day_limit"
        mine = self._by_address.setdefault(address, deque())
        self._by_address.move_to_end(address)
        while mine and now - mine[0] > 3_600:
            mine.popleft()
        if len(mine) >= self.per_hour:
            return "hour_limit"
        mine.append(now)
        self._all.append(now)
        while len(self._by_address) > self.MAX_ADDRESSES:
            self._by_address.popitem(last=False)
        return None


def client_address(request: Request) -> str:
    # Vercel sets x-real-ip itself, a visitor cannot forge it there.
    return request.headers.get("x-real-ip") or (request.client.host if request.client else "unknown")


class DemoText(BaseModel):
    text: str = Field(min_length=3, max_length=1000)


def create_demo_app(classifier=None, limiter: Optional[RunLimiter] = None) -> FastAPI:
    app = FastAPI(title="Request Classifier demo", docs_url=None, redoc_url=None, openapi_url=None)
    limiter = limiter or RunLimiter(per_hour=10, per_day=100)
    recorded = json.loads((ROOT / "output" / "output.json").read_text(encoding="utf-8"))
    # rpm=0: the visitor limit above replaces the batch pacing, which would only make them wait.
    classifier = classifier or build_classifier(rpm=0)

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(ROOT / "web" / "demo.html", media_type="text/html")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "ai": classifier is not None}

    @app.get("/api/recorded")
    def results() -> list:
        return recorded

    @app.post("/api/classify")
    async def classify(body: DemoText, request: Request) -> dict:
        text = body.text.strip()
        if len(text) < 3:
            raise HTTPException(422, "bad_input")
        if classifier is None:
            raise HTTPException(503, "no_model")
        reason = limiter.check(client_address(request))
        if reason:
            raise HTTPException(429, reason)
        try:
            result = await asyncio.wait_for(classifier.classify("DEMO", text), TIMEOUT_S)
        except (MemoryError, RecursionError):
            raise
        except Exception as exc:  # noqa: BLE001 - the visitor must not see provider errors
            logger.warning("live classification failed: %s", str(exc)[:200])
            raise HTTPException(502, "failed") from exc
        return result.classification.model_dump()

    return app
