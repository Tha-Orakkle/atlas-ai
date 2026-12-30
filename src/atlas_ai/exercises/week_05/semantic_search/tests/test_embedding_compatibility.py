from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from atlas_ai.embeddings.base import EmbeddingGenerator
from atlas_ai.embeddings.models import EmbeddingSpace
from atlas_ai.embeddings.openai import OpenAIEmbeddingGenerator
from atlas_ai.exercises.week_05.semantic_search.embeddings import (
    EmbeddingGenerator as LegacyEmbeddingGenerator,
)
from atlas_ai.exercises.week_05.semantic_search.openai_embeddings import (
    OpenAIEmbeddingGenerator as LegacyOpenAIEmbeddingGenerator,
)


def test_abstract_class():
    with pytest.raises(TypeError):
        EmbeddingGenerator()


def test_missing_embed():
    class Incomplete(EmbeddingGenerator):
        @property
        def embedding_space(self):
            return EmbeddingSpace('fake', 'test', 1)
    with pytest.raises(TypeError):
        Incomplete()


def test_missing_space():
    class Incomplete(EmbeddingGenerator):
        def embed(self, texts):
            return []
    with pytest.raises(TypeError):
        Incomplete()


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


@pytest.mark.parametrize(
    'adapter',
    [OpenAIEmbeddingGenerator, LegacyOpenAIEmbeddingGenerator],
    ids=['shared', 'legacy']
)
def test_adapter_compatibility(adapter):
    client = Mock()
    client.embeddings.create.return_value = SimpleNamespace(
        data=[
            SimpleNamespace(index=1, embedding=[3, 4]),
            SimpleNamespace(index=0, embedding=[1, 2])
        ])
    g = adapter(client=client, dimensions=2)
    assert isinstance(g, EmbeddingGenerator)
    assert isinstance(g, LegacyEmbeddingGenerator)
    assert g.embedding_space == EmbeddingSpace(
        'openai', 'text-embedding-3-small', 2)
    assert g.embed(['a', 'b']) == [[1., 2.], [3., 4.]]
    client.embeddings.create.assert_called_once_with(
        model='text-embedding-3-small', input=['a', 'b'], dimensions=2)


@pytest.mark.parametrize(
    'base',
    [EmbeddingGenerator, LegacyEmbeddingGenerator],
    ids=['shared', 'legacy']
)
def test_subclass_compatibility(base):
    class Fake(base):
        @property
        def embedding_space(self):
            return EmbeddingSpace('fake', 'length', 1)

        def embed(self, texts):
            return [[float(len(t))] for t in texts]
    g = Fake()
    assert isinstance(g, EmbeddingGenerator)
    assert isinstance(g, LegacyEmbeddingGenerator)
    assert g.embedding_space == EmbeddingSpace('fake', 'length', 1)
    assert g.embed(['a', 'abc']) == [[1.], [3.]]
