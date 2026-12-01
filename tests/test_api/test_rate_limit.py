"""Tests for the rate limiter and its middleware."""

from fastapi.testclient import TestClient

from neural_search.main import rate_limiter
from neural_search.utils.rate_limit import RateLimiter


def test_limiter_blocks_after_limit_and_resets_next_window():
    limiter = RateLimiter(limit=2, window=60)
    assert limiter.hit("a", now=0) is None
    assert limiter.hit("a", now=1) is None
    assert limiter.hit("a", now=10) == 50  # seconds until the window at t=60
    assert limiter.hit("b", now=10) is None  # counted per client
    assert limiter.hit("a", now=60) is None  # new window


def test_api_returns_429_with_retry_after(client: TestClient, monkeypatch):
    monkeypatch.setattr(rate_limiter, "limit", 2)

    assert client.get("/").status_code == 200
    assert client.get("/").status_code == 200
    response = client.get("/")

    assert response.status_code == 429
    assert response.json()["error_code"] == "RATE_LIMITED"
    assert 1 <= int(response.headers["Retry-After"]) <= rate_limiter.window


def test_health_and_metrics_are_not_limited(client: TestClient, monkeypatch):
    monkeypatch.setattr(rate_limiter, "limit", 1)
    client.get("/")  # use up the budget

    assert client.get("/metrics").status_code == 200
    assert client.get("/health").status_code == 200


def test_zero_limit_disables(client: TestClient, monkeypatch):
    monkeypatch.setattr(rate_limiter, "limit", 0)
    assert all(client.get("/").status_code == 200 for _ in range(5))
