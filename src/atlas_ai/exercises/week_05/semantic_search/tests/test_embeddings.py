
import pytest

from atlas_ai.exercises.week_05.semantic_search.embeddings import (
    EmbeddingGenerator,
)


def test_embedding_generator_is_abstract():
    with pytest.raises(TypeError):
        EmbeddingGenerator()


def test_embedding_generator_requires_embed_implementation():
    class IncompleteGenerator(EmbeddingGenerator):
        pass

    with pytest.raises(TypeError):
        IncompleteGenerator()
