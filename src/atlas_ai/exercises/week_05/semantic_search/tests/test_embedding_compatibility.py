from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from atlas_ai.embeddings.base import EmbeddingGenerator
from atlas_ai.embeddings.openai import OpenAIEmbeddingGenerator
from atlas_ai.exercises.week_05.semantic_search.embeddings import (
    EmbeddingGenerator as LegacyEmbeddingGenerator,
)
from atlas_ai.exercises.week_05.semantic_search.openai_embeddings import (
    OpenAIEmbeddingGenerator as LegacyOpenAIEmbeddingGenerator,
)


def test_legacy_abstraction_is_shared_class():
    assert LegacyEmbeddingGenerator is EmbeddingGenerator


def test_legacy_adapter_is_shared_class():
    assert LegacyOpenAIEmbeddingGenerator is OpenAIEmbeddingGenerator


def test_shared_abstraction_cannot_be_instantiated():
    with pytest.raises(TypeError):
        EmbeddingGenerator()


def test_subclass_must_implement_embed():
    class IncompleteGenerator(EmbeddingGenerator):
        pass

    with pytest.raises(TypeError):
        IncompleteGenerator()


@pytest.mark.parametrize(
    "adapter_class",
    [OpenAIEmbeddingGenerator, LegacyOpenAIEmbeddingGenerator],
    ids=["shared", "legacy"],
)
def test_adapter_conforms_to_both_import_paths(adapter_class):
    instance = adapter_class(client=Mock())

    assert isinstance(instance, EmbeddingGenerator)
    assert isinstance(instance, LegacyEmbeddingGenerator)


@pytest.mark.parametrize(
    "adapter_class",
    [OpenAIEmbeddingGenerator, LegacyOpenAIEmbeddingGenerator],
    ids=["shared", "legacy"],
)
def test_adapter_behaviour_through_both_import_paths(adapter_class):
    client = Mock()

    client.embeddings.create.return_value = SimpleNamespace(
        data=[
            SimpleNamespace(index=1, embedding=[0.3, 0.4]),
            SimpleNamespace(index=0, embedding=[0.1, 0.2]),
        ]
    )

    generator = adapter_class(client=client, dimensions=2)

    assert generator.embed(["first", "second"]) == [
        [0.1, 0.2],
        [0.3, 0.4],
    ]

    client.embeddings.create.assert_called_once_with(
        model="text-embedding-3-small",
        input=["first", "second"],
        dimensions=2,
    )


def test_legacy_subclass_satisfies_shared_contract():
    class FakeGenerator(LegacyEmbeddingGenerator):
        def embed(self, texts: list[str]) -> list[list[float]]:
            return [[float(len(text))] for text in texts]

    generator = FakeGenerator()

    assert isinstance(generator, EmbeddingGenerator)
    assert generator.embed(["a", "abc"]) == [[1.0], [3.0]]


def test_shared_subclass_satisfies_legacy_contract():
    class FakeGenerator(EmbeddingGenerator):
        def embed(self, texts: list[str]) -> list[list[float]]:
            return [[float(len(text))] for text in texts]

    generator = FakeGenerator()

    assert isinstance(generator, LegacyEmbeddingGenerator)
    assert generator.embed(["a", "abc"]) == [[1.0], [3.0]]
