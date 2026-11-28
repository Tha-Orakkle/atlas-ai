import math
from collections.abc import Hashable, Iterable
from numbers import Real


def _validate_k(k):
    if not isinstance(k, int) or isinstance(k, bool):
        raise TypeError("k must be an integer")

    if k <= 0:
        raise ValueError("k must be a positive integer")


def _validate_ids(values, name):
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must contain document IDs, not a string")

    if not isinstance(values, Iterable):
        raise TypeError(f"{name} must be an iterable")

    values = list(values)

    try:
        if len(set(values)) != len(values):
            raise ValueError(f"{name} contains duplicate IDs")
    except TypeError as exc:
        raise TypeError("document IDs must be hashable") from exc

    return values


def _validate_input(retrieved, relevant, k):
    _validate_k(k)

    retrieved = _validate_ids(retrieved, "retrieved")
    relevant = _validate_ids(relevant, "relevant")

    return retrieved, relevant


def precision_at_k(retrieved, relevant, k):
    retrieved, relevant = _validate_input(retrieved, relevant, k)

    if not retrieved:
        return 0.0

    top_k = retrieved[:k]
    relevant_set = set(relevant)

    relevant_count = sum(
        document_id in relevant_set
        for document_id in top_k
    )

    return relevant_count / len(top_k)


def recall_at_k(retrieved, relevant, k):
    retrieved, relevant = _validate_input(retrieved, relevant, k)

    if not relevant:
        raise ValueError("relevant must not be empty")

    top_k = retrieved[:k]
    relevant_set = set(relevant)

    relevant_count = sum(
        document_id in relevant_set
        for document_id in top_k
    )

    return relevant_count / len(relevant_set)


def mean_reciprocal_rank(
    retrieved_results: Iterable[Iterable[Hashable]],
    relevant_documents: Iterable[Iterable[Hashable]]
) -> float:
    """
    Calculate the Mean Reciprocal Rank across multiple queries.
    """
    if isinstance(retrieved_results, (str, bytes)):
        raise TypeError(
            "retrieved_results must be an iterable of query results"
        )

    if isinstance(relevant_documents, (str, bytes)):
        raise TypeError(
            "relevant_documents must be an interable of relevant sets"
        )

    if not isinstance(retrieved_results, Iterable):
        raise TypeError("retrieved_results must be an iterable")

    if not isinstance(relevant_documents, Iterable):
        raise TypeError("relevant_documents must be an iterable")

    retrieved_results = list(retrieved_results)
    relevant_documents = list(relevant_documents)

    if len(retrieved_results) != len(relevant_documents):
        raise ValueError(
            "Retrieved results and relevant documents "
            "must have the same number of queries."
        )

    if not retrieved_results:
        raise ValueError("Att least one query is required")

    reciprocal_sum = 0.0

    for query_result, relevant_docs in zip(
        retrieved_results, relevant_documents
    ):
        query_result = _validate_ids(query_result, "retrieved query results")
        relevant_docs = _validate_ids(relevant_docs, "relevant documents")

        for rank, document_id in enumerate(query_result, start=1):
            if document_id in relevant_docs:
                reciprocal_sum += (1 / rank)
                break

    return reciprocal_sum / len(retrieved_results)


def _calculate_dcg(scores: list[Real]) -> float:
    """
    Calculate Discounted Cumulative Gain(DCG)
    """
    return sum(
        (2 ** score - 1) / math.log2(rank + 1)
        for rank, score in enumerate(scores, start=1)
    )


def _validate_ndcg_input(relevance_scores, k):
    _validate_k(k)

    if isinstance(relevance_scores, (str, bytes)):
        raise TypeError(
            "relevance_scores must be an iterable of numeric scores"
        )

    if not isinstance(relevance_scores, Iterable):
        raise TypeError("relevance_scores must be an iterable")

    scores = list(relevance_scores)

    if not scores:
        raise ValueError("relevance_scores must not be empty")

    for score in scores:
        if isinstance(score, bool) or not isinstance(score, Real):
            raise TypeError("relevance_scores must be real numbers")

        if not math.isfinite(score):
            raise ValueError("relevance_scores must be finite")

        if score < 0:
            raise ValueError("relevance_scores must be non-negative")

    return scores


def ndcg_at_k(relevance_scores, k):
    """
    Calculate Normalized Discounted Cumulative Gain (nDCG).
    """
    scores = _validate_ndcg_input(relevance_scores, k)

    top_k = scores[:k]
    ideal_scores = sorted(scores, reverse=True)[:k]

    dcg = _calculate_dcg(top_k)
    idcg = _calculate_dcg(ideal_scores)

    if idcg == 0:
        raise ValueError(
            "nDCG is undefined when all relevance scores are zero."
        )

    return dcg / idcg


retrieved = [
    ["doc_1", "doc_2", "doc_3"],
    ["doc_4", "doc_5", "doc_6"],
    ["doc_7", "doc_8", "doc_9"],
]

relevant = [
    {"doc_2", "doc_3"},
    {"doc_5"},
    {"doc_10"},
]

print(mean_reciprocal_rank(
    retrieved,
    relevant,
))
