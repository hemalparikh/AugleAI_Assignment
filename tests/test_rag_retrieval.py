import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.llm_auditor import build_auditor


@pytest.fixture(scope="module")
def vector_store():
    """Build the RAG vector store once for the test module."""
    return build_auditor()


@pytest.mark.parametrize(
    "query",
    [
        "robotic arm bounding box area",
        "training loss validation Dice IoU",
        "dataset annotation category distribution",
    ],
)
def test_rag_retrieval_returns_results(vector_store, query):
    """Verify that RAG retrieval returns valid documents."""
    results = vector_store.retrieve(query, top_k=3)

    assert results, f"No results retrieved for query: {query}"

    for result in results:
        assert "document" in result
        assert isinstance(result["document"], str)
        assert result["document"].strip()

        assert "score" in result
        assert isinstance(result["score"], (int, float))