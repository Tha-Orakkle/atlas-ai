from dataclasses import dataclass


@dataclass(frozen=True)
class EmbeddingSpace:
    provider: str
    model: str
    dimensions: int

    def __post_init__(self):
        if not isinstance(self.provider, str):
            raise TypeError("provider must be a string")

        if not self.provider.strip():
            raise ValueError("provider must be a non-empty string")

        if not isinstance(self.model, str):
            raise TypeError("model must be a string")

        if not self.model.strip():
            raise ValueError("model must be a non-empty string")

        if not isinstance(self.dimensions, int) or isinstance(
            self.dimensions, bool
        ):
            raise TypeError("dimensions must be an integer")

        if self.dimensions < 1:
            raise ValueError("dimensions must be greater than zero")
