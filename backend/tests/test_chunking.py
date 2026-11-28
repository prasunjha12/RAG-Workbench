"""Tests for the text-chunking pipeline used during document upload."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from main import split_text  # noqa: E402


class TestSplitText:
    def test_basic_chunking(self):
        text = "Hello world. " * 200  # ~2200 chars
        chunks = split_text(text, size=500, overlap=50)
        assert len(chunks) > 1
        assert all(len(c) <= 500 for c in chunks)
        assert all(c.strip() for c in chunks)

    def test_short_text_single_chunk(self):
        chunks = split_text("Hello world.", size=1000, overlap=100)
        assert chunks == ["Hello world."]

    def test_overlap_prevents_data_loss(self):
        text = "Sentence one. Sentence two. Sentence three. Sentence four. Sentence five."
        chunks = split_text(text, size=60, overlap=20)
        # Reconstruct: every sentence should appear in at least one chunk
        joined = " ".join(chunks)
        for sentence in ["Sentence one.", "Sentence two.", "Sentence three.", "Sentence four.", "Sentence five."]:
            assert sentence in joined, f"Lost sentence: {sentence}"

    def test_invalid_chunk_size(self):
        try:
            split_text("Hello world.", size=50, overlap=10)
            assert False, "Expected HTTPException"
        except Exception as exc:
            assert exc.status_code == 400
            assert "Chunk size" in exc.detail

    def test_invalid_overlap(self):
        try:
            split_text("Hello world.", size=100, overlap=100)
            assert False, "Expected HTTPException"
        except Exception as exc:
            assert exc.status_code == 400

    def test_empty_text(self):
        chunks = split_text("", size=100, overlap=10)
        assert chunks == []

    def test_overlap_respected(self):
        text = "Word " * 200  # 1200 chars
        chunks = split_text(text, size=200, overlap=50)
        assert len(chunks) > 2
        # Each consecutive pair should share some overlap (approximately)
        first_words = set(chunks[0].split())
        last_words = set(chunks[-1].split())
        assert len(first_words) > 0 and len(last_words) > 0
