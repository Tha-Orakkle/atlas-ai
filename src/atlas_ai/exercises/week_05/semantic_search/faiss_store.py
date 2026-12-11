import faiss
import numpy as np

from .models import DocumentChunk, SearchResult
from .vector_store import VectorStore


class FAISSVectorStore(VectorStore):
    def __init__(self, dimension: int):
        if not isinstance(dimension, int) or isinstance(dimension, bool):
            raise TypeError("dimension must be an integer")

        if dimension <= 0:
            raise ValueError("dimension must be greater then zero")

        self.dimension = dimension
        self._index = faiss.IndexIDMap2(
            faiss.IndexFlatIP(dimension)
        )
        self._records: dict[int, DocumentChunk] = {}
        self._chunk_ids: dict[str, int] = {}
        self._next_vector_id = 0

    def _reconcile_records(
        self,
        vector_ids: list[int],
        chunks: list[DocumentChunk]
    ) -> set[int]:

        remaining_ids = set(
            faiss.vector_to_array(self._index.id_map).tolist()
        )

        for vector_id, chunk in zip(vector_ids, chunks):
            if vector_id in remaining_ids:
                self._records[vector_id] = chunk
                self._chunk_ids[chunk.id] = vector_id

            else:
                self._records.pop(vector_id)

                if self._chunk_ids.get(chunk.id) == vector_id:
                    self._chunk_ids.pop(chunk.id, None)

        return remaining_ids

    def add(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]]
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(
                "chunks and embeddings must have the same length"
            )

        if not chunks:
            return

        chunk_ids = []

        for chunk in chunks:
            if not isinstance(chunk, DocumentChunk):
                raise TypeError("Every item must be a DocumentChunk")

            if not isinstance(chunk.id, str) or not chunk.id.strip():
                raise ValueError("Chunk IDs must be non-empty strings")

            if (
                not isinstance(chunk.document_id, str)
                or not chunk.document_id.strip()
            ):
                raise ValueError("Document IDs must be non-empty strings")

            chunk_ids.append(chunk.id)

        if len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError("Duplicate chunk IDs in batch")

        for chunk_id in chunk_ids:
            if chunk_id in self._chunk_ids:
                raise ValueError(
                    f"Chunk already exists: {chunk_id}"
                )

        vectors = np.asarray(embeddings, dtype=np.float32)

        if vectors.ndim != 2:
            raise ValueError("Embeddings must be a 2D array")

        if vectors.shape != (len(chunks), self.dimension):
            raise ValueError(
                f"Expected embeddings with shape "
                f"({len(chunks)}, {self.dimension})"
            )

        if not np.isfinite(vectors).all():
            raise ValueError("Embeddings must contain finite values")

        vectors = np.ascontiguousarray(vectors.copy(), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1)

        if np.any(norms == 0):
            raise ValueError("Zero vectors cannot be normalized")

        vectors /= norms[:, np.newaxis]

        start_id = self._next_vector_id

        vector_ids = np.arange(
            start_id,
            start_id + len(chunks),
            dtype=np.int64,
        )

        self._next_vector_id += len(chunks)

        try:
            self._index.add_with_ids(vectors, vector_ids)

            for vector_id, chunk in zip(vector_ids, chunks):
                vector_id = int(vector_id)
                self._records[vector_id] = chunk
                self._chunk_ids[chunk.id] = vector_id

        except Exception as exc:
            rollback_error = None

            try:
                self._index.remove_ids(vector_ids)
            except Exception as error:  # noqa: BLE001
                rollback_error = error

            try:
                remaining_ids = self._reconcile_records(
                    [int(vector_id) for vector_id in vector_ids],
                    chunks
                )
            except Exception as reconciliation_error:
                raise RuntimeError(
                    "Insertion failed and storage state "
                    "could not be reconciled"
                ) from reconciliation_error

            failed_ids = set(map(int, vector_ids)) & remaining_ids

            if rollback_error or failed_ids:
                raise RuntimeError(
                    "Insertion failed; rollback was incomplete. "
                    "Record mappings were reconciled with FAISS"
                ) from exc

            raise RuntimeError(
                "Insertion failed; changes were rolled back"
            ) from exc

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5
    ) -> list[SearchResult]:
        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise TypeError("top_k must be an integer")

        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")

        query = np.asarray(query_embedding, dtype=np.float32)

        if query.ndim != 1 or query.shape[0] != self.dimension:
            raise ValueError(
                f"Query embedding must have {self.dimension} dimensions"
            )

        if not np.isfinite(query).all():
            raise ValueError("Query embeddings must contain finite values")

        query = np.ascontiguousarray(query.reshape(1, -1))

        norm = np.linalg.norm(query)

        if norm == 0:
            raise ValueError(
                "Query embedding cannot be a zero vector"
            )

        query /= norm

        if self._index.ntotal == 0:
            return []

        k = min(top_k, self._index.ntotal)

        scores, vector_ids = self._index.search(query, k)

        results = []

        for score, vector_id in zip(scores[0], vector_ids[0]):
            if vector_id == -1:
                continue

            chunk = self._records.get(vector_id)
            if chunk is not None:
                results.append(
                    SearchResult(
                        chunk=chunk,
                        score=score
                    )
                )

        return results

    def delete(self, chunk_ids: list[str]) -> None:
        if not isinstance(chunk_ids, list):
            raise TypeError("chunk_ids must be a list")

        vector_ids = []

        for chunk_id in chunk_ids:
            if not isinstance(chunk_id, str):
                raise TypeError("chunk_id must be a string")

            vector_id = self._chunk_ids.get(chunk_id)

            if vector_id is not None:
                vector_ids.append(vector_id)

        if not vector_ids:
            return

        vector_ids = list(dict.fromkeys(vector_ids))
        ids = np.asarray(vector_ids, dtype=np.int64)

        removal_error = None
        removed = 0

        try:
            removed = self._index.remove_ids(ids)
        except Exception as exc:  # noqa: BLE001
            removal_error = exc

        try:
            remaining_ids = self._reconcile_records(
                vector_ids,
                [
                    self._records[vector_id]
                    for vector_id in vector_ids
                ],
            )
        except Exception as exc:
            raise RuntimeError(
                "Deletion failed and storage state "
                "could not be reconciled"
            ) from exc

        failed_ids = set(vector_ids) & remaining_ids

        if removal_error or removed != len(vector_ids) or failed_ids:
            raise RuntimeError(
                "FAISS deletion was incomplete; "
                "record mappings were reconciled with the index"
            ) from removal_error

    def delete_document(self, document_id: str) -> None:
        if not isinstance(document_id, str):
            raise TypeError("document_id must be a string")

        chunk_ids = [
            chunk.id
            for chunk in self._records.values()
            if chunk.document_id == document_id
        ]

        self.delete(chunk_ids)
