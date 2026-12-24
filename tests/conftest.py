import pytest

from src import tools


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Tests never use the real internet (fast, same result every time)."""
    monkeypatch.setattr(tools, "_ddgs_search", lambda q, region, n: [])
    monkeypatch.setattr(tools, "_fetch_page", lambda url, **k: None)
