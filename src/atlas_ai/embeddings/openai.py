import math

from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    OpenAI,
    RateLimitError,
)

from atlas_ai.errors import (
    EmbeddingAPIError,
    EmbeddingAuthenticationError,
    EmbeddingBadRequestError,
    EmbeddingBadResponseError,
    EmbeddingConnectionError,
    EmbeddingRateLimitError,
    EmbeddingTimeoutError,
)
from atlas_ai.reliability.retry import RetryPolicy, _parse_retry_after, retry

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
        retry_policy: RetryPolicy | None = None,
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

        if not isinstance(model, str):
            raise TypeError("model must be a string")

        if not model.strip():
            raise ValueError("model must be a non-empty string")

        if (
            retry_policy is not None
            and not isinstance(retry_policy, RetryPolicy)
        ):
            raise TypeError("retry_policy must be a RetryPolicy instance")

        effective_dimensions = (
            dimensions
            if dimensions is not None
            else self._DEFAULT_DIMENSIONS.get(model)
        )

        if effective_dimensions is None:
            raise ValueError(
                "Dimensions must be specified for an unknown model"
            )

        self._embedding_space = EmbeddingSpace(
            provider="openai",
            model=model,
            dimensions=effective_dimensions
        )

        self._requested_dimensions = dimensions
        self._batch_size = batch_size

        self._retry_policy = (
            retry_policy
            if retry_policy is not None
            else RetryPolicy()
        )

        if client is None:
            client = OpenAI(
                api_key=api_key,
                max_retries=0
            )
        self.client = client

    def _validate_texts(self, texts: list[str]) -> None:
        if not isinstance(texts, list):
            raise TypeError("texts must be a list")

        for text in texts:
            if not isinstance(text, str):
                raise TypeError("Every input must be string")

            if not text.strip():
                raise ValueError("Input texts must not be empty")

    def _parse_response(
        self,
        response,
        expected_count: int,
    ) -> list[list[float]]:
        if len(response.data) != expected_count:
            raise EmbeddingBadResponseError(
                "Embedding response count does not match input count"
            )

        ordered_data = sorted(
            response.data,
            key=lambda item: item.index
        )

        if [item.index for item in ordered_data] != list(
            range(expected_count)
        ):
            raise EmbeddingBadResponseError(
                "Invalid embedding response indices"
            )

        batch_embeddings = []

        for item in ordered_data:
            if (
                not isinstance(item.index, int)
                or isinstance(item.index, bool)
            ):
                raise EmbeddingBadResponseError(
                    "Embedding response indices are not integers"
                )

            vector = item.embedding

            if not vector:
                raise EmbeddingBadResponseError(
                    "Embedding vector must not be empty"
                )

            if len(vector) != self.dimensions:
                raise EmbeddingBadResponseError(
                    "Unexpected embedding dimensions"
                )

            if not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                for value in vector
            ):
                raise EmbeddingBadResponseError(
                    "Embedding contains invalid values"
                )

            batch_embeddings.append(
                [float(value) for value in vector]
            )

        return batch_embeddings

    def _embed_batch(
        self,
        batch: list[str],
    ) -> list[list[float]]:
        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=batch,
                dimensions=self._requested_dimensions,
            )

            return self._parse_response(response, len(batch))

        except RateLimitError as exc:
            retry_after = _parse_retry_after(
                exc.response.headers.get("Retry-After")
            )
            raise EmbeddingRateLimitError(
                "Embedding rate limit was exceeded",
                retry_after=retry_after
            ) from exc

        except APITimeoutError as exc:
            raise EmbeddingTimeoutError(
                "Embedding request timed out"
            ) from exc

        except APIConnectionError as exc:
            raise EmbeddingConnectionError(
                "Embedding connection failed"
            ) from exc

        except AuthenticationError as exc:
            raise EmbeddingAuthenticationError(
                "Unable to authenticate with the embedding model provider."
            ) from exc

        except BadRequestError as exc:
            raise EmbeddingBadRequestError(
                f"Invalid request to embedding model provider: {exc}"
            ) from exc

        except APIStatusError as exc:
            raise EmbeddingBadRequestError(
                f"Embedding model provider returned an error: {exc}"
            ) from exc

        except APIError as exc:
            raise EmbeddingAPIError(
                f"Embedding model provider API returned an error: {exc}"
            ) from exc

    @property
    def embedding_space(self) -> EmbeddingSpace:
        return self._embedding_space

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def model(self) -> str:
        return self._embedding_space.model

    @property
    def dimensions(self) -> int:
        return self._embedding_space.dimensions

    def embed(self, texts: list[str]) -> list[list[float]]:
        self._validate_texts(texts)

        if not texts:
            return []

        embeddings = []

        for start in range(0, len(texts), self.batch_size):
            batch = texts[start: start + self.batch_size]

            batch_embeddings = retry(
                lambda batch=batch: self._embed_batch(batch),
                policy=self._retry_policy
            )

            embeddings.extend(batch_embeddings)

        return embeddings
