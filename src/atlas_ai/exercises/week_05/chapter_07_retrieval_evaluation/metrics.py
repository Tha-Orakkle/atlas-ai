import math
from collections.abc import Hashable, Iterable, Mapping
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
            "relevant_documents must be an iterable of relevant sets"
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
        raise ValueError("At least one query is required")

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


def _validate_ndcg_input(relevance_scores, name):
    if isinstance(relevance_scores, (str, bytes)):
        raise TypeError(
            f"{name} must be an iterable of numeric scores"
        )

    if not isinstance(relevance_scores, Iterable):
        raise TypeError(f"{name} must be an iterable")

    scores = list(relevance_scores)

    if not scores and name == "ideal_relevance":
        raise ValueError(f"{name} must not be empty")

    for score in scores:
        if isinstance(score, bool) or not isinstance(score, Real):
            raise TypeError(f"{name} must be real numbers")

        if not math.isfinite(score):
            raise ValueError(f"{name} must be finite")

        if score < 0:
            raise ValueError(f"{name} must be non-negative")

    return scores


def ndcg_at_k(retrieved_relevance, ideal_relevance, k):
    """
    Calculate Normalized Discounted Cumulative Gain (nDCG).
    """
    _validate_k(k)
    validated_scores = _validate_ndcg_input(
        retrieved_relevance, "retrieved_relevance"
    )
    validated_ideal_scores = _validate_ndcg_input(
        ideal_relevance, "ideal_relevance"
    )

    dcg = _calculate_dcg(validated_scores[:k])
    idcg = _calculate_dcg(
        sorted(validated_ideal_scores, reverse=True)[:k]
    )

    if idcg == 0:
        raise ValueError(
            "nDCG is undefined when all relevance scores are zero."
        )

    return dcg / idcg


def evaluate_retrieval(evaluation_dataset, k):
    """
    Evaluate retrieval performance across multiple queries.

    Returns per-query metrics and macro-averaged aggregate metrics.
    """
    _validate_k(k)

    if isinstance(evaluation_dataset, (str, bytes)):
        raise TypeError("evaluation_dataset must be an iterable")

    if not isinstance(evaluation_dataset, Iterable):
        raise TypeError("evaluation_dataset must be an iterable")

    evaluation_dataset = list(evaluation_dataset)

    if not evaluation_dataset:
        raise ValueError("evaluation_dataset must not be empty")

    per_query = {}
    aggregate_total = {
        "precision_at_k": 0.0,
        "recall_at_k": 0.0,
        "reciprocal_rank": 0.0,
        "ndcg_at_k": 0.0,
    }

    for query in evaluation_dataset:
        if not isinstance(query, Mapping):
            raise TypeError("Each query must be a mapping")

        required_fields = {"query_id", "retrieved", "relevance"}

        if not required_fields.issubset(query):
            raise ValueError(f"Each query must contain: {required_fields}")

        query_id = query["query_id"]
        retrieved = _validate_ids(
            query["retrieved"],
            "retrieved"
        )
        relevance = query["relevance"]

        if not isinstance(relevance, Mapping):
            raise TypeError("relevance must be a mapping")

        try:
            if query_id in per_query:
                raise ValueError("Duplicate query IDs are not allowed")
        except TypeError as exc:
            raise TypeError("query_id must be hashable") from exc

        if not relevance:
            raise ValueError("relevance must not be empty")

        ideal_relevance = _validate_ndcg_input(
            relevance.values(),
            "ideal_relevance"
        )
        relevant_documents = {
            document_id
            for document_id, score in zip(
                relevance.keys(),
                ideal_relevance
            )
            if score > 0
        }

        if not relevant_documents:
            raise ValueError(
                "Each query must have at least one relevant document"
            )

        for document_id in retrieved:
            if document_id not in relevance:
                raise ValueError(
                    f"Retrieved document {document_id!r} "
                    "has no relevance judgment"
                )

        retrieved_relevance = [
            relevance[document_id]
            for document_id in relevance
        ]

        precision = precision_at_k(
            retrieved,
            relevant_documents,
            k
        )

        recall = recall_at_k(
            retrieved,
            relevant_documents,
            k
        )

        reciprocal_rank = mean_reciprocal_rank(
            [retrieved],
            [relevant_documents]
        )

        ndcg = ndcg_at_k(
            retrieved_relevance,
            ideal_relevance,
            k
        )

        query_metrics = {
            "precision_at_k": precision,
            "recall_at_k": recall,
            "reciprocal_rank": reciprocal_rank,
            "ndcg_at_k": ndcg
        }

        per_query[query_id] = query_metrics

        for metric, score in query_metrics.items():
            aggregate_total[metric] += score

    query_count = len(evaluation_dataset)

    aggregate = {
        metric: total / query_count
        for metric, total in aggregate_total.items()
    }

    aggregate["mrr"] = aggregate.pop("reciprocal_rank")

    return {
        "per_query": per_query,
        "aggregate": aggregate
    }


evaluation_dataset = [
    {
        "query_id": "q1",
        "retrieved": ["doc_a", "doc_b", "doc_c"],
        "relevance": {
            "doc_a": 3,
            "doc_b": 0,
            "doc_c": 2,
            "doc_d": 3,
        },
    },
    {
        "query_id": "q2",
        "retrieved": ["doc_e", "doc_f", "doc_g"],
        "relevance": {
            "doc_e": 2,
            "doc_f": 3,
            "doc_g": 0,
            "doc_h": 1,
        },
    },
    {
        "query_id": "q3",
        "retrieved": ["doc_i", "doc_j", "doc_k"],
        "relevance": {
            "doc_i": 0,
            "doc_j": 0,
            "doc_k": 0,
            "doc_l": 3,
        },
    },
]

# results = evaluate_retrieval(evaluation_dataset, k=3)
# print(results)
