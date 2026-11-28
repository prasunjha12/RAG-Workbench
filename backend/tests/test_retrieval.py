"""Tests for the retrieval pipeline: vector search, scoring, and config tracking."""
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import provider  # noqa: E402
import app.main  # noqa: E402


class FakeConn:
    def __init__(self, rows=None):
        self._rows = rows or []
        self.closed = False

    def execute(self, *args, **kwargs):
        return self

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class TestRetrieval:
    def test_retrieve_returns_ranked_chunks_with_scores(self):
        fake_embedding = [0.1] * 1536
        fake_rows = [
            {
                "id": "c1", "document_id": "d1", "filename": "a.txt",
                "chunk_index": 0, "text": "chunk one", "page": 1,
                "score": 0.95,
            },
            {
                "id": "c2", "document_id": "d1", "filename": "a.txt",
                "chunk_index": 1, "text": "chunk two", "page": 1,
                "score": 0.80,
            },
        ]

        fake_conn = FakeConn(rows=fake_rows)

        with patch.object(provider, "embed", return_value=[fake_embedding]), \
             patch.object(app.main, "connect", return_value=fake_conn), \
             patch("app.main.uuid.uuid4", return_value="fixed-id"):
            from fastapi.testclient import TestClient
            client = TestClient(app.main.app)
            resp = client.post("/api/retrievals", json={"question": "test query", "top_k": 5})

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["id"] == "fixed-id"
        assert body["question"] == "test query"
        assert len(body["retrieved"]) == 2
        assert body["retrieved"][0]["score"] == 0.95
        assert body["retrieved"][1]["score"] == 0.80
        assert body["config"]["top_k"] == 5

    def test_retrieve_with_document_filter(self):
        fake_embedding = [0.2] * 1536
        fake_conn = FakeConn(rows=[])

        with patch.object(provider, "embed", return_value=[fake_embedding]), \
             patch.object(app.main, "connect", return_value=fake_conn):
            from fastapi.testclient import TestClient
            client = TestClient(app.main.app)
            resp = client.post("/api/retrievals", json={
                "question": "filtered query",
                "document_ids": ["doc-1", "doc-2"],
                "top_k": 3,
            })

        assert resp.status_code == 200
        body = resp.json()
        assert body["config"]["top_k"] == 3

    def test_empty_retrieval(self):
        fake_embedding = [0.3] * 1536
        fake_conn = FakeConn(rows=[])

        with patch.object(provider, "embed", return_value=[fake_embedding]), \
             patch.object(app.main, "connect", return_value=fake_conn):
            from fastapi.testclient import TestClient
            client = TestClient(app.main.app)
            resp = client.post("/api/retrievals", json={"question": "nothing here"})

        assert resp.status_code == 200
        body = resp.json()
        assert body["retrieved"] == []

    def test_embedding_failure_returns_502(self):
        with patch.object(provider, "embed", side_effect=RuntimeError("down")):
            from fastapi.testclient import TestClient
            client = TestClient(app.main.app)
            resp = client.post("/api/retrievals", json={"question": "boom"})

        assert resp.status_code == 502
        assert "Query embedding failed" in resp.json()["detail"]
