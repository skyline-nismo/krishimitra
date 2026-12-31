from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from krishimitra.app import create_app
from krishimitra.config import Settings

INDEX = "<!doctype html><title>KrishiMitra fixture</title>"


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.chdir(tmp_path)
    dist = tmp_path / "web" / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text(INDEX, encoding="utf-8")
    (dist / "assets" / "app.js").write_text("const fixture = true;", encoding="utf-8")
    (dist.parent / "outside.txt").write_text("outside the build", encoding="utf-8")
    with TestClient(create_app(Settings(_env_file=None, environment="production"))) as http:
        yield http


def test_serves_static_asset(client: TestClient) -> None:
    response = client.get("/assets/app.js")
    assert response.status_code == 200
    assert "javascript" in response.headers["content-type"]
    assert response.text == "const fixture = true;"


@pytest.mark.parametrize("path", ["/", "/scans/history"])
def test_spa_fallback(client: TestClient, path: str) -> None:
    response = client.get(path)
    assert response.status_code == 200
    assert response.text == INDEX
    head = client.head(path)
    assert head.status_code == 200
    assert head.headers["content-type"].startswith("text/html")
    assert head.headers["content-length"] == str(len(INDEX))
    assert head.content == b""


@pytest.mark.parametrize(
    "path",
    [
        "/%2e%2e/outside.txt",
        "/assets/%2e%2e/index.html",
        "/assets%2fapp.js",
        "/assets%5capp.js",
        "/assets/missing.js",
        "/api/v1/missing",
        "/docs",
    ],
)
def test_rejects_paths_without_public_content(client: TestClient, path: str) -> None:
    response = client.get(path)
    assert response.status_code == 404
    assert response.json() == {"detail": "Not Found"}


def test_api_routes_keep_their_responses(client: TestClient) -> None:
    assert client.get("/health").json()["environment"] == "production"
    assert client.get("/healthz").json() == {"status": "ok"}
    readiness = client.get("/readyz")
    assert readiness.status_code == 503
    assert readiness.json() == {"detail": "Scan model is unavailable."}
    assert client.get("/api/v1/crops").json() == []
    assert client.get("/api/v1/scans").status_code == 405
    assert "/api/v1/crops" in client.get("/openapi.json").json()["paths"]
    assert client.post("/scans/history").status_code == 404
