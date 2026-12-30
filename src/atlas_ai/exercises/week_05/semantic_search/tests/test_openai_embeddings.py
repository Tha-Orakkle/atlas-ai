from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from atlas_ai.embeddings.models import EmbeddingSpace
from atlas_ai.embeddings.openai import OpenAIEmbeddingGenerator


def response(vectors, indices=None):
    if indices is None:
        indices = range(len(vectors))
    return SimpleNamespace(data=[
        SimpleNamespace(index=i, embedding=v)
        for i, v in zip(indices, vectors)
    ])


@pytest.fixture
def client():
    return Mock()


def generator(client, **kwargs):
    return OpenAIEmbeddingGenerator(client=client, **kwargs)


@pytest.mark.parametrize(
    'model,requested,effective',
    [
        ('text-embedding-3-small', None, 1536),
        ('text-embedding-3-large', None, 3072),
        ('text-embedding-ada-002', None, 1536),
        ('text-embedding-3-small', 256, 256),
        ('custom', 2, 2)
    ]
)
def test_configuration_and_request(client, model, requested, effective):
    g = generator(client, model=model, dimensions=requested, batch_size=8)
    assert g.client is client
    assert g.embedding_space == EmbeddingSpace('openai', model, effective)
    assert (g.model, g.dimensions, g.batch_size) == (model, effective, 8)
    vector = [0.25]*effective
    client.embeddings.create.return_value = response([vector])
    assert g.embed(['text']) == [vector]
    client.embeddings.create.assert_called_once_with(
        model=model, input=['text'], dimensions=requested)


@pytest.mark.parametrize(
    'field,value',
    [
        ('model', 'other'), ('dimensions', 3),
        ('batch_size', 2), ('embedding_space', None)
    ]
)
def test_read_only(client, field, value):
    g = generator(client)
    with pytest.raises(AttributeError):
        setattr(g, field, value)


@pytest.mark.parametrize(
    'kwargs,error,match',
    [({'model': v}, TypeError, 'model') for v in [None, 1, [], True]] +
    [({'model': v}, ValueError, 'model') for v in ['', '  ']] +
    [({'batch_size': v}, TypeError, 'batch_size') for v in [True, 1.5, None]] +
    [({'batch_size': v}, ValueError, 'batch_size') for v in [0, -1]] +
    [({'dimensions': v}, TypeError, 'dimensions') for v in [True, 2.5, '2']] +
    [({'dimensions': v}, ValueError, 'dimensions') for v in [0, -2]] +
    [({'model': 'custom'}, ValueError, 'Dimensions')]
)
def test_invalid_configuration(client, kwargs, error, match):
    with pytest.raises(error, match=match):
        generator(client, **kwargs)
    client.embeddings.create.assert_not_called()


def test_invalid_api_keys(client):
    with pytest.raises(TypeError):
        generator(client, api_key=123)
    with pytest.raises(ValueError):
        generator(client, api_key='  ')
    with pytest.raises(ValueError):
        OpenAIEmbeddingGenerator()


def test_sdk_retries_disabled(monkeypatch):
    from atlas_ai.embeddings import openai
    created = Mock()
    monkeypatch.setattr(openai, 'OpenAI', created)
    OpenAIEmbeddingGenerator(api_key='test-key')
    created.assert_called_once_with(api_key='test-key', max_retries=0)


def test_empty_input(client):
    assert generator(client).embed([]) == []
    client.embeddings.create.assert_not_called()


@pytest.mark.parametrize(
    'texts,error',
    [(v, TypeError) for v in [
        'hello', ('hello',), None, 1, [1], ['hello', None], [True]
    ]] +
    [(v, ValueError) for v in [[''], ['  '], ['valid', '\n\t']]]
)
def test_invalid_input(client, texts, error):
    with pytest.raises(error):
        generator(client).embed(texts)
    client.embeddings.create.assert_not_called()


def test_order_and_numeric_conversion(client):
    client.embeddings.create.return_value = response(
        [[3, 4], [1, 2], [5, 6]], [1, 0, 2])
    result = generator(client, dimensions=2).embed(['a', 'b', 'c'])
    assert result == [[1., 2.], [3., 4.], [5., 6.]]
    assert all(type(v) is float for row in result for v in row)


def test_batches(client):
    client.embeddings.create.side_effect = [
        response([[1], [2]]), response([[3], [4]]), response([[5]])]
    assert generator(client, dimensions=1, batch_size=2).embed(
        list('abcde')) == [[1.], [2.], [3.], [4.], [5.]]
    assert (
        [c.kwargs['input'] for c in client.embeddings.create.call_args_list]
     ) == [['a', 'b'], ['c', 'd'], ['e']]


def test_single_batch(client):
    client.embeddings.create.return_value = response([[1], [2]])
    generator(client, dimensions=1, batch_size=2).embed(['a', 'b'])
    client.embeddings.create.assert_called_once()


@pytest.mark.parametrize('vectors', [[[1]], [[1], [2], [3]]])
def test_count(client, vectors):
    client.embeddings.create.return_value = response(vectors)
    with pytest.raises(ValueError, match='count'):
        generator(client, dimensions=1).embed(['a', 'b'])


@pytest.mark.parametrize(
    'indices',
    [[0, 0], [0, 2], [1, 2], [True, 1], [False, 1], [0.0, 1]]
)
def test_indices(client, indices):
    client.embeddings.create.return_value = response([[1], [2]], indices)
    with pytest.raises((TypeError, ValueError)):
        generator(client, dimensions=1).embed(['a', 'b'])


@pytest.mark.parametrize(
    'vector,match',
    [
        ([], 'empty'), ([1, 2], 'dimensions'), (['2'], 'invalid'),
        ([None], 'invalid'), ([True], 'invalid'), ([float('nan')], 'invalid'),
        ([float('inf')], 'invalid'), ([-float('inf')], 'invalid')
    ]
)
def test_invalid_vector(client, vector, match):
    client.embeddings.create.return_value = response([vector])
    with pytest.raises(ValueError, match=match):
        generator(client, dimensions=1).embed(['a'])


def test_dimensions_within_batch(client):
    client.embeddings.create.return_value = response([[1, 2], [3, 4, 5]])
    with pytest.raises(ValueError, match='dimensions'):
        generator(client, dimensions=2).embed(['a', 'b'])


def test_dimensions_across_batches(client):
    client.embeddings.create.side_effect = [
        response([[1, 2], [3, 4]]), response([[5, 6, 7]])]
    with pytest.raises(ValueError, match='dimensions'):
        generator(client, dimensions=2, batch_size=2).embed(['a', 'b', 'c'])
    assert client.embeddings.create.call_count == 2


@pytest.mark.parametrize('requested,expected', [(None, 1536), (2, 2)])
def test_dimensions_across_invocations(client, requested, expected):
    g = generator(client, dimensions=requested)
    client.embeddings.create.side_effect = [
        response([[1.]*expected]),
        response([[1.]*(expected+1)]),
        response([[2.]*expected])
    ]
    assert g.embed(['a']) == [[1.]*expected]
    with pytest.raises(ValueError, match='dimensions'):
        g.embed(['b'])
    assert g.embed(['c']) == [[2.]*expected]
    assert g.dimensions == expected


def test_default_rejects_wrong_first_response(client):
    client.embeddings.create.return_value = response([[1, 2]])
    with pytest.raises(ValueError, match='dimensions'):
        generator(client).embed(['a'])


def test_provider_error(client):
    error = RuntimeError('provider unavailable')
    client.embeddings.create.side_effect = error
    with pytest.raises(RuntimeError) as exc:
        generator(client).embed(['a'])
    assert exc.value is error


def test_failed_batch_stops_pipeline(client):
    client.embeddings.create.side_effect = [
        response([[1], [2]]),
        RuntimeError('second batch failed'),
        response([[5]])
    ]
    with pytest.raises(RuntimeError, match='second batch failed'):
        generator(client, dimensions=1, batch_size=2).embed(list('abcde'))
    assert client.embeddings.create.call_count == 2
