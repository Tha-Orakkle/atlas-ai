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


def test_constructor_accepts_configured_model_dimensions_and_batch_size(
    client
):
    instance = generator(
        client,
        model="text-embedding-3-large",
        dimensions=256,
        batch_size=8
    )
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


def test_constructor_rejects_blank_api_key_even_when_client_is_injected(
    client
):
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
    instance = generator(client, model="text-embedding-3-small", dimensions=2)
    assert instance.embed(["first text"]) == [[0.1, 0.2]]
    client.embeddings.create.assert_called_once_with(
        model="text-embedding-3-small", input=["first text"], dimensions=2
    )


def test_embed_sends_none_dimensions_when_not_configured(client):
    client.embeddings.create.return_value = make_response([[0.1, 0.2]])
    assert generator(client).embed(["text"]) == [[0.1, 0.2]]
    client.embeddings.create.assert_called_once_with(
        model="text-embedding-3-small", input=["text"], dimensions=None
    )


def test_embed_preserves_input_order_using_response_indices(client):
    client.embeddings.create.return_value = make_response(
        [[0.3, 0.4], [0.1, 0.2], [0.5, 0.6]], indices=[2, 0, 1]
    )
    result = generator(client).embed(["first", "second", "third"])
    assert result == [[0.1, 0.2], [0.5, 0.6], [0.3, 0.4]]


def test_embed_converts_numeric_values_to_floats(client):
    client.embeddings.create.return_value = make_response([[1, 2.5]])
    result = generator(client).embed(["text"])
    assert result == [[1.0, 2.5]]
    assert all(type(value) is float for value in result[0])


def test_embed_splits_inputs_into_configured_batches(client):
    client.embeddings.create.side_effect = [
        make_response([[1.0], [2.0]]),
        make_response([[3.0], [4.0]]),
        make_response([[5.0]]),
    ]
    result = generator(client, batch_size=2).embed(["a", "b", "c", "d", "e"])
    assert result == [[1.0], [2.0], [3.0], [4.0], [5.0]]
    assert [
        call.kwargs["input"]
        for call in client.embeddings.create.call_args_list
    ] == [["a", "b"], ["c", "d"], ["e"]]
    assert client.embeddings.create.call_count == 3


def test_embed_uses_single_request_when_input_fits_batch(client):
    client.embeddings.create.return_value = make_response([[1.0], [2.0]])
    generator(client, batch_size=2).embed(["a", "b"])
    client.embeddings.create.assert_called_once()


def test_embed_rejects_missing_embedding_results(client):
    client.embeddings.create.return_value = make_response([[1.0]])
    with pytest.raises(ValueError, match="count"):
        generator(client).embed(["a", "b"])


@pytest.mark.parametrize("indices", [[0, 0], [0, 2], [1, 2], [True, 1]])
def test_embed_rejects_duplicate_missing_out_of_range_or_non_integer_indices(
    client, indices
):
    client.embeddings.create.return_value = make_response(
        [[1.0], [2.0]], indices=indices
    )
    with pytest.raises((ValueError, TypeError)):
        generator(client).embed(["a", "b"])


def test_embed_rejects_empty_vectors(client):
    client.embeddings.create.return_value = make_response([[]])
    with pytest.raises(ValueError, match="empty"):
        generator(client).embed(["a"])


def test_embed_rejects_vectors_with_unexpected_configured_dimensions(client):
    client.embeddings.create.return_value = make_response([[1.0, 2.0]])
    with pytest.raises(ValueError, match="dimensions"):
        generator(client, dimensions=3).embed(["a"])


@pytest.mark.parametrize(
    "vector",
    [
        [1.0, "2"], [1.0, None], [True, 0.2],
        [float("nan")], [float("inf")], [-float("inf")]
    ]
)
def test_embed_rejects_non_numeric_boolean_or_non_finite_values(
    client,
    vector
):
    client.embeddings.create.return_value = make_response([vector])
    with pytest.raises(ValueError, match="invalid"):
        generator(client).embed(["a"])


def test_embed_rejects_inconsistent_dimensions_within_one_batch(
    client
):
    client.embeddings.create.return_value = make_response(
        [[1.0, 2.0], [3.0, 4.0, 5.0]]
    )
    with pytest.raises(ValueError, match="dimensions"):
        generator(client).embed(["a", "b"])


def test_embed_rejects_inconsistent_dimensions_across_batches(client):
    client.embeddings.create.side_effect = [
        make_response([[1.0, 2.0], [3.0, 4.0]]),
        make_response([[5.0, 6.0, 7.0]]),
    ]
    with pytest.raises(ValueError, match="dimensions"):
        generator(client, batch_size=2).embed(["a", "b", "c"])


def test_embed_propagates_provider_exception(client):
    error = RuntimeError("provider unavailable")
    client.embeddings.create.side_effect = error
    with pytest.raises(RuntimeError, match="provider unavailable") as exc:
        generator(client).embed(["a"])
    assert exc.value is error


def test_embed_stops_after_failed_batch(client):
    client.embeddings.create.side_effect = [
        make_response([[1.0], [2.0]]),
        RuntimeError("second batch failed"),
    ]
    with pytest.raises(RuntimeError, match="second batch failed"):
        generator(client, batch_size=2).embed(["a", "b", "c", "d"])
    assert client.embeddings.create.call_count == 2


def test_constructor_disables_sdk_retries_to_avoid_retry_amplification(
    monkeypatch
):
    from atlas_ai.exercises.week_05.semantic_search import openai_embeddings
    created = Mock()
    monkeypatch.setattr(openai_embeddings, "OpenAI", created)
    OpenAIEmbeddingGenerator(api_key="test-key")
    created.assert_called_once_with(api_key="test-key", max_retries=0)


def test_embed_rejects_boolean_false_as_response_index(client):
    client.embeddings.create.return_value = make_response(
        [[1.0], [2.0]], indices=[False, 1]
    )
    with pytest.raises((ValueError, TypeError)):
        generator(client).embed(["a", "b"])
