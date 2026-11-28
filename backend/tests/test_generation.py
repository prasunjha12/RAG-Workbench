"""Tests for the answer-generation pipeline: context assembly, metrics, and run recording."""
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import provider  # noqa: E402
import main  # noqa: E402


class FakeConn:
    def __init__(self, rows=None, rowcount=1):
        self._rows = rows or []
        self._rowcount = rowcount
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


class TestGeneration:
    def test_generate_returns_answer_with_metrics(self):
        retrieval_row = {
            "id": "ret-1",
            "question": "How do I fix Wi-Fi?",
            "document_ids": ["doc-1"],
            "retrieved": [
                {"id": "c1", "document_id": "doc-1", "filename": "wifi.txt",
                 "chunk_index": 0, "text": "Restart the router.", "page": 1,
                 "score": 0.9},
                {"id": "c2", "document_id": "doc-1", "filename": "wifi.txt",
                 "chunk_index": 1, "text": "Check DNS settings.", "page": 2,
                 "score": 0.8},
            ],
            "config": {"top_k": 5},
            "retrieval_ms": 45.0,
        }
        docs_rows = [
            {"id": "doc-1", "filename": "wifi.txt", "chunk_size": 1000, "chunk_overlap": 150},
        ]

        fake_conn = FakeConn(rows=[retrieval_row, docs_rows[0]])

        def fake_connect(*args, **kwargs):
            return fake_conn

        with patch.object(main, "connect", side_effect=fake_connect), \
             patch.object(provider, "answer", return_value=("Restart the router to fix Wi-Fi.", "openai/gpt-5-nano")), \
             patch("app.main.uuid.uuid4", return_value="run-123"), \
             patch("app.main.datetime") as mock_dt:
            mock_dt.now.return_value.isoformat.return_value = "2026-01-01T00:00:00+00:00"
            from fastapi.testclient import TestClient
            client = TestClient(main.app)
            resp = client.post("/api/runs", json={"retrieval_id": "ret-1"})

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["id"] == "run-123"
        assert body["answer"] == "Restart the router to fix Wi-Fi."
        assert body["metrics"]["recall_at_k"] is None  # no case provided
        assert body["timings"]["retrieval_ms"] == 45.0
        assert body["timings"]["generation_ms"] >= 0

    def test_generate_with_case_computes_metrics(self):
        retrieval_row = {
            "id": "ret-2",
            "question": "Fix Wi-Fi",
            "document_ids": ["doc-1"],
            "retrieved": [
                {"id": "c1", "document_id": "doc-1", "filename": "wifi.txt",
                 "chunk_index": 0, "text": "Restart the router now.", "page": 1,
                 "score": 0.9},
            ],
            "config": {"top_k": 5},
            "retrieval_ms": 30.0,
        }
        docs_rows = [{"id": "doc-1", "filename": "wifi.txt", "chunk_size": 1000, "chunk_overlap": 150}]
        case_row = {
            "id": "case-1", "name": "wifi-case", "question": "Fix Wi-Fi",
            "expected_answer": "Restart the router",
            "relevant_chunk_ids": ["c1"],
        }

        fake_conn = FakeConn(rows=[retrieval_row, docs_rows[0], case_row])

        def fake_connect(*args, **kwargs):
            return fake_conn

        with patch.object(main, "connect", side_effect=fake_connect), \
             patch.object(provider, "answer", return_value=("Restart the router now to fix Wi-Fi.", "openai/gpt-5-nano")), \
             patch("app.main.uuid.uuid4", return_value="run-456"), \
             patch("app.main.datetime") as mock_dt:
            mock_dt.now.return_value.isoformat.return_value = "2026-01-01T00:00:00+00:00"
            from fastapi.testclient import TestClient
            client = TestClient(main.app)
            resp = client.post("/api/runs", json={"retrieval_id": "ret-2", "case_id": "case-1"})

        assert resp.status_code == 200, resp.text
        body = resp.json()
        metrics = body["metrics"]
        assert metrics["recall_at_k"] == 1.0  # c1 was retrieved and is relevant
        assert metrics["answer_token_overlap"] is not None
        assert metrics["answer_token_overlap"] > 0

    def test_generate_no_context_returns_422(self):
        retrieval_row = {
            "id": "ret-empty",
            "question": "Empty query",
            "document_ids": [],
            "retrieved": [],
            "config": {"top_k": 5},
            "retrieval_ms": 10.0,
        }
        fake_conn = FakeConn(rows=[retrieval_row])

        def fake_connect(*args, **kwargs):
            return fake_conn

        with patch.object(main, "connect", side_effect=fake_connect):
            from fastapi.testclient import TestClient
            client = TestClient(main.app)
            resp = client.post("/api/runs", json={"retrieval_id": "ret-empty"})

        assert resp.status_code == 422
        assert "No context was retrieved" in resp.json()["detail"]

    def test_generate_missing_retrieval_returns_404(self):
        fake_conn = FakeConn(rows=[])

        def fake_connect(*args, **kwargs):
            return fake_conn

        with patch.object(main, "connect", side_effect=fake_connect):
            from fastapi.testclient import TestClient
            client = TestClient(main.app)
            resp = client.post("/api/runs", json={"retrieval_id": "missing"})

        assert resp.status_code == 404
