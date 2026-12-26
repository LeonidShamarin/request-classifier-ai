"""The public demo: recorded results, limits, no provider errors on the page. No network."""

from fastapi.testclient import TestClient

from src.demo import RunLimiter, create_demo_app
from src.llm_client import ClassificationResult
from src.schema import LLMClassification


class Fake:
    calls = 0

    def __init__(self, error=None):
        self.error = error

    async def classify(self, request_id, raw_text, max_retries=1):
        self.calls += 1
        if self.error:
            raise self.error
        return ClassificationResult(LLMClassification(category="автоматизація", priority="low", short_summary="x",
                                    needs_clarification=False, language="uk", confidence=0.9), 0)


def client(fake, per_hour=10, per_day=100):
    return TestClient(create_demo_app(fake, RunLimiter(per_hour, per_day)))


def test_recorded_results_cost_no_model_calls():
    fake = Fake()
    assert len(client(fake).get("/api/recorded").json()) == 18
    assert fake.calls == 0


def test_live_request_and_hour_limit():
    fake = Fake()
    c = client(fake, per_hour=1)
    assert c.post("/api/classify", json={"text": "треба бот"}).json()["category"] == "автоматизація"
    r = c.post("/api/classify", json={"text": "треба бот"})
    assert r.status_code == 429 and r.json()["detail"] == "hour_limit" and fake.calls == 1


def test_bad_text_does_not_reach_the_model():
    fake = Fake()
    c = client(fake)
    assert [c.post("/api/classify", json={"text": x}).status_code for x in ("", "     ", "x" * 1001)] == [422] * 3
    assert fake.calls == 0


def test_provider_error_is_not_shown():
    r = client(Fake(RuntimeError("secret detail"))).post("/api/classify", json={"text": "треба бот"})
    assert r.status_code == 502 and "secret" not in r.text
