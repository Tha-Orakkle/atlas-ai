from atlas_ai.exercises.week_05.chapter_07_retrieval_evaluation.metrics import (
    evaluate_retrieval,
)
from atlas_ai.exercises.week_05.semantic_search.engine import (
    SemanticSearchEngine,
)
from atlas_ai.exercises.week_05.semantic_search.faiss_store import (
    FAISSVectorStore,
)
from atlas_ai.exercises.week_05.semantic_search.models import Document
from atlas_ai.exercises.week_05.semantic_search.processor import (
    DocumentProcessor,
)


class DeterministicEmbeddingGenerator:
    """Small deterministic embedding model for offline integration tests."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        embeddings = []

        for text in texts:
            normalized = text.lower().split()

            if any(token in normalized for token in (
                "cat", "feline", "kitten"
            )):
                embeddings.append([1.0, 0.0, 0.0])
            elif any(token in normalized for token in (
                "dog", "canine", "puppy"
            )):
                embeddings.append([0.0, 1.0, 0.0])
            else:
                embeddings.append([0.0, 0.0, 1.0])

        return embeddings


def build_engine() -> SemanticSearchEngine:
    return SemanticSearchEngine(
        processor=DocumentProcessor(chunk_size=100, overlap=20),
        embedding_generator=DeterministicEmbeddingGenerator(),
        vector_store=FAISSVectorStore(dimension=3),
    )


def build_documents() -> list[Document]:
    return [
        Document(
            id="doc_cats",
            content=(
                "Cats are curious animals. A cat may purr when it is "
                "comfortable and relaxed."
            ),
            metadata={"source": "cats.txt", "topic": "animals"},
        ),
        Document(
            id="doc_dogs",
            content=(
                "Dogs are social animals. A dog may bark when it wants "
                "attention or senses danger."
            ),
            metadata={"source": "dogs.txt", "topic": "animals"},
        ),
    ]


def test_full_ingestion_and_semantic_retrieval_pipeline():
    engine = build_engine()
    documents = build_documents()

    ingested_chunks = [
        chunk
        for document in documents
        for chunk in engine.ingest(document)
    ]

    assert len(ingested_chunks) == 2

    results = engine.search("Tell me about a feline", top_k=2)

    assert len(results) == 2
    assert results[0].chunk.document_id == "doc_cats"
    assert results[0].chunk.metadata["source"] == "cats.txt"
    assert results[0].chunk.metadata["topic"] == "animals"
    assert results[0].score > results[1].score


def test_end_to_end_retrieval_can_be_evaluated_with_week_five_metrics():
    engine = build_engine()

    for document in build_documents():
        engine.ingest(document)

    cat_results = engine.search("feline", top_k=2)
    dog_results = engine.search("canine", top_k=2)

    cat_relevant_id = "doc_cats_chunk_0000"
    dog_relevant_id = "doc_dogs_chunk_0000"

    evaluation = evaluate_retrieval(
        [
            {
                "query_id": "q_cat",
                "retrieved": [result.chunk.id for result in cat_results],
                "relevance": {
                    cat_relevant_id: 3,
                    dog_relevant_id: 0,
                },
            },
            {
                "query_id": "q_dog",
                "retrieved": [result.chunk.id for result in dog_results],
                "relevance": {
                    cat_relevant_id: 0,
                    dog_relevant_id: 3,
                },
            },
        ],
        k=1,
    )

    assert evaluation["aggregate"]["precision_at_k"] == 1.0
    assert evaluation["aggregate"]["recall_at_k"] == 1.0
    assert evaluation["aggregate"]["mrr"] == 1.0
    assert evaluation["aggregate"]["ndcg_at_k"] == 1.0
