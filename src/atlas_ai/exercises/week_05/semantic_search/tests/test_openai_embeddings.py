from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from atlas_ai.exercises.week_05.semantic_search.openai_embeddings import (
    OpenAIEmbeddingGenerator,
)


def make_response(vectors, indices=None):
    if indices is None:
        indices = list(range(len(vectors)))
    return SimpleNamespace(data=[
        SimpleNamespace(index=index, embedding=vector)
        for index, vector in zip(indices, vectors)
    ])


@pytest.fixture
def client():
    mock = Mock()
    mock.embeddings.create = Mock()
    return mock


def generator(client, **kwargs):
    return OpenAIEmbeddingGenerator(client=client, **kwargs)


def test_constructor_uses_injected_client_without_api_key(client):
    instance = generator(client)
    assert instance.client is client


def test_constructor_accepts_configured_model_dimensions_and_batch_size(client):
    instance = generator(client, model="text-embedding-3-large", dimensions=256, batch_size=8)
    assert instance.model == "text-embedding-3-large"
    assert instance.dimensions == 256
    assert instance.batch_size == 8


@pytest.mark.parametrize("kwargs", [
    {"model": ""}, {"model": "   "}, {"model": None},
    {"batch_size": 0}, {"batch_size": -1}, {"batch_size": True},
    {"batch_size": 1.5}, {"dimensions": 0}, {"dimensions": -2},
    {"dimensions": True}, {"dimensions": 2.5},
])
def test_constructor_rejects_invalid_configuration(client, kwargs):
    with pytest.raises((TypeError, ValueError)):
        generator(client, **kwargs)


def test_constructor_rejects_non_string_api_key(client):
    with pytest.raises(TypeError):
        OpenAIEmbeddingGenerator(api_key=123, client=client)


def test_constructor_rejects_blank_api_key_even_when_client_is_injected(client):
    with pytest.raises(ValueError):
        OpenAIEmbeddingGenerator(api_key="   ", client=client)


def test_constructor_requires_api_key_or_client():
    with pytest.raises(ValueError):
        OpenAIEmbeddingGenerator()


def test_embed_returns_empty_list_without_calling_provider(client):
    assert generator(client).embed([]) == []
    client.embeddings.create.assert_not_called()


@pytest.mark.parametrize("texts", ["hello", ("hello",), None, 1])
def test_embed_requires_a_list(texts, client):
    with pytest.raises(TypeError):
        generator(client).embed(texts)
    client.embeddings.create.assert_not_called()


@pytest.mark.parametrize("texts", [[1], ["hello", None], [True]])
def test_embed_rejects_non_string_items(texts, client):
    with pytest.raises(TypeError):
        generator(client).embed(texts)
    client.embeddings.create.assert_not_called()


@pytest.mark.parametrize("texts", [[""], ["   "], ["valid", "\n\t"]])
def test_embed_rejects_blank_text(texts, client):
    with pytest.raises(ValueError):
        generator(client).embed(texts)
    client.embeddings.create.assert_not_called()


def test_embed_sends_model_input_and_dimensions_to_provider(client):
    client.embeddings.create.return_value = make_response([[0.1, 0.2]])
