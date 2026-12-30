from dataclasses import FrozenInstanceError

import pytest

from atlas_ai.embeddings.models import EmbeddingSpace


def test_value_identity():
    space = EmbeddingSpace('openai', 'model', 2)
    assert space == EmbeddingSpace('openai', 'model', 2)
    assert hash(space) == hash(EmbeddingSpace('openai', 'model', 2))
    assert space != EmbeddingSpace('other', 'model', 2)
    assert space != EmbeddingSpace('openai', 'other', 2)
    assert space != EmbeddingSpace('openai', 'model', 3)


@pytest.mark.parametrize(
    'field,value',
    [
        ('provider', 'other'),
        ('model', 'other'),
        ('dimensions', 3)
    ]
)
def test_frozen(field, value):
    with pytest.raises(FrozenInstanceError):
        setattr(EmbeddingSpace('openai', 'model', 2), field, value)


@pytest.mark.parametrize('field', ['provider', 'model'])
@pytest.mark.parametrize(
    'value,error',
    [
        (None, TypeError), (1, TypeError),
        ([], TypeError), ('', ValueError),
        ('  ', ValueError)
    ]
)
def test_invalid_names(field, value, error):
    kwargs = {'provider': 'openai', 'model': 'model', 'dimensions': 2}
    kwargs[field] = value
    with pytest.raises(error, match=field):
        EmbeddingSpace(**kwargs)


@pytest.mark.parametrize(
    'value,error',
    [
        (True, TypeError), (False, TypeError),
        (None, TypeError), (1.5, TypeError),
        ('2', TypeError), (0, ValueError),
        (-1, ValueError)
    ]
)
def test_invalid_dimensions(value, error):
    with pytest.raises(error, match='dimensions'):
        EmbeddingSpace('openai', 'model', value)
