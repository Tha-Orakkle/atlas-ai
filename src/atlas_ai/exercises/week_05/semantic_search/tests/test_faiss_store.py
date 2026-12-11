
import numpy as np
import pytest

from atlas_ai.exercises.week_05.semantic_search.faiss_store import (
    FAISSVectorStore,
)
from atlas_ai.exercises.week_05.semantic_search.models import (
    DocumentChunk,
)


@pytest.fixture
def store():
    return FAISSVectorStore(dimension=3)


@pytest.fixture
def chunks():
    return [
        DocumentChunk(
            id="chunk_1",
            document_id="doc_1",
            content="Python is a programming language.",
        ),
        DocumentChunk(
            id="chunk_2",
            document_id="doc_1",
            content="Python supports object-oriented programming.",
        ),
        DocumentChunk(
            id="chunk_3",
            document_id="doc_2",
            content="The weather is sunny today.",
        ),
    ]


@pytest.fixture
def embeddings():
    return [
        [1.0, 0.0, 0.0],
        [0.9, 0.1, 0.0],
        [0.0, 0.0, 1.0],
    ]


def test_add_stores_chunks(store, chunks, embeddings):
    store.add(chunks, embeddings)

    assert store._index.ntotal == 3
    assert len(store._records) == 3
    assert len(store._chunk_ids) == 3


def test_search_returns_results_in_similarity_order(
    store,
    chunks,
    embeddings,
):
    store.add(chunks, embeddings)

    results = store.search([1.0, 0.0, 0.0], top_k=2)

    assert len(results) == 2
    assert results[0].chunk.id == "chunk_1"
    assert results[1].chunk.id == "chunk_2"
    assert results[0].score >= results[1].score


def test_search_returns_empty_list_for_empty_index(store):
    assert store.search([1.0, 0.0, 0.0]) == []


def test_search_limits_results_to_top_k(
    store,
    chunks,
    embeddings,
):
    store.add(chunks, embeddings)

    results = store.search([1.0, 0.0, 0.0], top_k=1)

    assert len(results) == 1


def test_add_normalizes_embeddings_without_mutating_input(
    store,
    chunks,
):
    embeddings = np.array(
        [
            [3.0, 0.0, 0.0],
            [0.0, 4.0, 0.0],
            [0.0, 0.0, 5.0],
        ],
        dtype=np.float32,
    )

    original = embeddings.copy()

    store.add(chunks, embeddings)

    np.testing.assert_array_equal(embeddings, original)


def test_delete_removes_chunk_from_index_and_records(
    store,
    chunks,
    embeddings,
):
    store.add(chunks, embeddings)

    store.delete(["chunk_1"])

    assert store._index.ntotal == 2
    assert "chunk_1" not in store._chunk_ids
    assert all(
        chunk.id != "chunk_1"
        for chunk in store._records.values()
    )


def test_delete_document_removes_all_document_chunks(
    store,
    chunks,
    embeddings,
):
    store.add(chunks, embeddings)

    store.delete_document("doc_1")

    assert store._index.ntotal == 1
    assert "chunk_1" not in store._chunk_ids
    assert "chunk_2" not in store._chunk_ids
    assert "chunk_3" in store._chunk_ids


def test_delete_unknown_chunk_is_safe(
    store,
    chunks,
    embeddings,
):
    store.add(chunks, embeddings)

    store.delete(["unknown_chunk"])

    assert store._index.ntotal == 3
