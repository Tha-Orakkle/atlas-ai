import math

from openai import OpenAI

from .base import EmbeddingGenerator
from .models import EmbeddingSpace


class OpenAIEmbeddingGenerator(EmbeddingGenerator):
    _DEFAULT_DIMENSIONS = {  # noqa: RUF012
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "text-embedding-ada-002": 1536,
    }

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "text-embedding-3-small",
        dimensions: int | None = None,
        batch_size: int = 100,
        client: OpenAI | None = None,
    ):
        if api_key and not isinstance(api_key, str):
            raise TypeError("api_key must be a string")

        if api_key and not api_key.strip():
            raise ValueError("api_key must be a non-empty string")

        if not isinstance(batch_size, int) or isinstance(batch_size, bool):
            raise TypeError("batch_size must be an integer")

        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")

        if not api_key and not client:
            raise ValueError(
                "client must be provided if api_key is None"
            )

        effective_dimensions = (
            dimensions
            if dimensions is not None
            else self._DEFAULT_DIMENSIONS.get(model)
        )

        if effective_dimensions is None:
            raise ValueError(
                "Dimensions must be specified for an unknown model"
            )

        self._embeddding_space = EmbeddingSpace(
            provider="openai",
            model=model,
            dimensions=effective_dimensions
        )

        self._requested_dimensions = dimensions
        self._batch_size = batch_size

        if client is None:
            client = OpenAI(
                api_key=api_key,
                max_retries=0
            )
        self.client = client

    @property
    def embedding_space(self) -> EmbeddingSpace:
        return self._embeddding_space

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def model(self) -> str:
        return self._embeddding_space.model

    @property
    def dimensions(self) -> int:
        return self._embeddding_space.dimensions

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not isinstance(texts, list):
            raise TypeError("texts must be a list")

        if not texts:
            return []

        for text in texts:
            if not isinstance(text, str):
                raise TypeError("Every input must be string")

            if not text.strip():
                raise ValueError("Input texts must not be empty")

        embeddings = []

        for start in range(0, len(texts), self.batch_size):
            batch = texts[start: start + self.batch_size]

            response = self.client.embeddings.create(
                model=self.model,
                input=batch,
                dimensions=self._requested_dimensions
            )

            if len(response.data) != len(batch):
                raise ValueError(
                    "Embedding response count does not match input count"
                )

            ordered_data = sorted(
                response.data,
                key=lambda item: item.index
            )

            if [item.index for item in ordered_data] != list(
                range(len(batch))
            ):
                raise ValueError("Invalid embedding response indices")

            batch_embeddings = []

            for item in ordered_data:
                if (
                    not isinstance(item.index, int)
                    or isinstance(item.index, bool)
                ):
                    raise TypeError(
                        "Embedding response indices are not integers"
                    )

                vector = item.embedding

                if not vector:
                    raise ValueError("Embedding vector must not be empty")

                if len(vector) != self.dimensions:
                    raise ValueError("Unexpected embedding dimensions")

                if not all(
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(value)
                    for value in vector
                ):
                    raise ValueError("Embedding contains invalid values")

                batch_embeddings.append(
                    [float(value) for value in vector]
                )

            if embeddings and len(embeddings[0]) != len(batch_embeddings[0]):
                raise ValueError(
                    "Embedding dimensions differ between batches"
                )

            embeddings.extend(batch_embeddings)

        return embeddings
