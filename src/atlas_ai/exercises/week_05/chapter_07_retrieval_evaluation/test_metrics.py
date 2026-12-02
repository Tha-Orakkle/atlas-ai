
import pytest

from .metrics import (
    evaluate_retrieval,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


# ============================================================
# Precision@k
# ============================================================
def test_precision_at_k():
    assert precision_at_k(
        ["doc_1", "doc_2", "doc_3"],
        {"doc_1", "doc_3"},
        3,
    ) == pytest.approx(2 / 3)


def test_precision_perfect():
    assert precision_at_k(
        ["doc_1", "doc_2"],
        {"doc_1", "doc_2"},
        2,
    ) == 1.0


def test_precision_zero_relevant_results():
    assert precision_at_k(
        ["doc_1", "doc_2"],
        {"doc_3"},
        2,
    ) == 0.0


def test_precision_ignores_relevant_documents_outside_top_k():
    assert precision_at_k(
        ["doc_1", "doc_2", "doc_3"],
        {"doc_3"},
        2,
    ) == 0.0


def test_precision_with_k_larger_than_retrieved():
    assert precision_at_k(
        ["doc_1", "doc_2"],
        {"doc_1"},
        5,
    ) == 0.5


def test_precision_with_empty_retrieved():
    assert precision_at_k([], {"doc_1"}, 3) == 0.0


def test_precision_with_generator():
    retrieved = (doc for doc in ["doc_1", "doc_2"])

    assert precision_at_k(retrieved, {"doc_1"}, 2) == 0.5


@pytest.mark.parametrize("k", [True, False, 1.5, "2"])
def test_precision_rejects_invalid_k_type(k):
    with pytest.raises(TypeError):
        precision_at_k(["doc_1"], {"doc_1"}, k)


@pytest.mark.parametrize("k", [0, -1])
def test_precision_rejects_non_positive_k(k):
    with pytest.raises(ValueError):
        precision_at_k(["doc_1"], {"doc_1"}, k)


def test_precision_rejects_duplicate_retrieved_ids():
    with pytest.raises(ValueError):
        precision_at_k(
            ["doc_1", "doc_1"],
            {"doc_1"},
            2,
        )


def test_precision_rejects_duplicate_relevant_ids():
    with pytest.raises(ValueError):
        precision_at_k(
            ["doc_1"],
            ["doc_1", "doc_1"],
            1,
        )


def test_precision_rejects_unhashable_ids():
    with pytest.raises(TypeError):
        precision_at_k(
            [["doc_1"]],
            {"doc_1"},
            1,
        )


def test_precision_rejects_string_input():
    with pytest.raises(TypeError):
        precision_at_k("doc_1", {"doc_1"}, 1)


def test_precision_does_not_mutate_inputs():
    retrieved = ["doc_1", "doc_2"]
    relevant = {"doc_1"}
    original_retrieved = retrieved.copy()
    original_relevant = relevant.copy()

    precision_at_k(retrieved, relevant, 2)

    assert retrieved == original_retrieved
    assert relevant == original_relevant


# ============================================================
# Recall@k
# ============================================================

def test_recall_at_k():
    assert recall_at_k(
        ["doc_1", "doc_2", "doc_3"],
        {"doc_1", "doc_3", "doc_4"},
        3,
    ) == pytest.approx(2 / 3)


def test_recall_perfect():
    assert recall_at_k(
        ["doc_1", "doc_2"],
        {"doc_1", "doc_2"},
        2,
    ) == 1.0


def test_recall_zero_relevant_results():
    assert recall_at_k(
        ["doc_1", "doc_2"],
        {"doc_3"},
        2,
    ) == 0.0


def test_recall_with_k_larger_than_retrieved():
    assert recall_at_k(
        ["doc_1"],
        {"doc_1", "doc_2"},
        5,
    ) == 0.5


def test_recall_with_empty_retrieved():
    assert recall_at_k([], {"doc_1"}, 3) == 0.0


def test_recall_with_generator():
    retrieved = (doc for doc in ["doc_1", "doc_2"])

    assert recall_at_k(
        retrieved,
        {"doc_1", "doc_3"},
        2,
    ) == 0.5


def test_recall_rejects_empty_relevant():
    with pytest.raises(ValueError):
        recall_at_k(["doc_1"], set(), 1)


@pytest.mark.parametrize("k", [True, False, 1.5, "2"])
def test_recall_rejects_invalid_k_type(k):
    with pytest.raises(TypeError):
        recall_at_k(["doc_1"], {"doc_1"}, k)


@pytest.mark.parametrize("k", [0, -1])
def test_recall_rejects_non_positive_k(k):
    with pytest.raises(ValueError):
        recall_at_k(["doc_1"], {"doc_1"}, k)


def test_recall_rejects_duplicate_retrieved_ids():
    with pytest.raises(ValueError):
        recall_at_k(
            ["doc_1", "doc_1"],
            {"doc_1"},
            2,
        )


def test_recall_rejects_duplicate_relevant_ids():
    with pytest.raises(ValueError):
        recall_at_k(
            ["doc_1"],
            ["doc_1", "doc_1"],
            1,
        )


def test_recall_rejects_unhashable_ids():
    with pytest.raises(TypeError):
        recall_at_k(
            [["doc_1"]],
            {"doc_1"},
            1,
        )


def test_recall_does_not_mutate_inputs():
    retrieved = ["doc_1", "doc_2"]
    relevant = {"doc_1"}
    original_retrieved = retrieved.copy()
    original_relevant = relevant.copy()

    recall_at_k(retrieved, relevant, 2)

    assert retrieved == original_retrieved
    assert relevant == original_relevant


# ============================================================
# Mean Reciprocal Rank
# ============================================================

def test_mrr():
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

    assert mean_reciprocal_rank(
        retrieved,
        relevant,
    ) == pytest.approx(1 / 3)


def test_mrr_first_relevant_at_first_position():
    assert mean_reciprocal_rank(
        [["doc_1", "doc_2"]],
        [{"doc_1"}],
    ) == 1.0


def test_mrr_first_relevant_at_third_position():
    assert mean_reciprocal_rank(
        [["doc_1", "doc_2", "doc_3"]],
        [{"doc_3"}],
    ) == pytest.approx(1 / 3)


def test_mrr_no_relevant_document_retrieved():
    assert mean_reciprocal_rank(
        [["doc_1", "doc_2"]],
        [{"doc_3"}],
    ) == 0.0


def test_mrr_empty_relevant_set_contributes_zero():
    assert mean_reciprocal_rank(
        [["doc_1"], ["doc_2"]],
        [{"doc_1"}, set()],
    ) == 0.5


def test_mrr_empty_query_results_contribute_zero():
    assert mean_reciprocal_rank(
        [[], ["doc_1"]],
        [{"doc_1"}, {"doc_1"}],
    ) == 0.5


def test_mrr_multiple_queries_are_averaged():
    assert mean_reciprocal_rank(
        [
            ["doc_1"],
            ["doc_2", "doc_3"],
            ["doc_4", "doc_5", "doc_6"],
        ],
        [
            {"doc_1"},
            {"doc_3"},
            {"doc_6"},
        ],
    ) == pytest.approx((1 + 1 / 2 + 1 / 3) / 3)


def test_mrr_rejects_empty_query_collection():
    with pytest.raises(ValueError):
        mean_reciprocal_rank([], [])


def test_mrr_rejects_mismatched_query_counts():
    with pytest.raises(ValueError):
        mean_reciprocal_rank(
            [["doc_1"], ["doc_2"]],
            [{"doc_1"}],
        )


def test_mrr_rejects_duplicate_retrieved_ids():
    with pytest.raises(ValueError):
        mean_reciprocal_rank(
            [["doc_1", "doc_1"]],
            [{"doc_1"}],
        )


def test_mrr_rejects_duplicate_relevant_ids():
    with pytest.raises(ValueError):
        mean_reciprocal_rank(
            [["doc_1"]],
            [["doc_1", "doc_1"]],
        )


def test_mrr_rejects_unhashable_document_ids():
    with pytest.raises(TypeError):
        mean_reciprocal_rank(
            [[["doc_1"]]],
            [{"doc_1"}],
        )


def test_mrr_rejects_invalid_outer_input():
    with pytest.raises(TypeError):
        mean_reciprocal_rank("doc_1", [{"doc_1"}])


def test_mrr_does_not_mutate_inputs():
    retrieved = [["doc_1", "doc_2"]]
    relevant = [{"doc_1"}]

    original_retrieved = [result.copy() for result in retrieved]
    original_relevant = [docs.copy() for docs in relevant]

    mean_reciprocal_rank(retrieved, relevant)

    assert retrieved == original_retrieved
    assert relevant == original_relevant


# ============================================================
# nDCG
# ============================================================

def test_ndcg_perfect_ranking():
    assert ndcg_at_k(
        [3, 2, 1, 0],
        [3, 2, 1, 0],
        4
    ) == 1.0


def test_ndcg_reversed_ranking():
    score = ndcg_at_k(
        [0, 1, 2, 3],
        [3, 2, 1, 0],
        4
    )

    assert 0 < score < 1


def test_ndcg_known_result():
    assert ndcg_at_k(
        [0, 3, 1, 2],
        [3, 2, 1, 0],
        4
    ) == pytest.approx(0.6609898057851442)


def test_ndcg_with_k_equal_to_one():
    assert ndcg_at_k(
        [3, 2, 1],
        [3, 2, 1],
        1
    ) == 1.0


def test_ndcg_with_k_larger_than_scores():
    assert ndcg_at_k([3, 2], [3, 2], 5) == 1.0


def test_ndcg_with_zero_relevance_documents():
    assert ndcg_at_k(
        [3, 0, 2, 0],
        [3, 2],
        4) == pytest.approx(0.95583)


def test_ndcg_with_generator():
    scores = (score for score in [3, 2, 1])
    ideal_scores = (score for score in [3, 2, 1])

    assert ndcg_at_k(
        scores,
        ideal_scores,
        3) == 1.0


def test_ndcg_rejects_empty_scores():
    with pytest.raises(ValueError):
        ndcg_at_k([], [], 3)


def test_ndcg_rejects_all_zero_scores():
    with pytest.raises(ValueError):
        ndcg_at_k([0, 0, 0], [0], 3)


@pytest.mark.parametrize("k", [True, False, 1.5, "2"])
def test_ndcg_rejects_invalid_k_type(k):
    with pytest.raises(TypeError):
        ndcg_at_k([3, 2, 1], [3, 2, 1], k)


@pytest.mark.parametrize("k", [0, -1])
def test_ndcg_rejects_non_positive_k(k):
    with pytest.raises(ValueError):
        ndcg_at_k([3, 2, 1], [3, 2, 1], k)


@pytest.mark.parametrize(
    "scores",
    [
        [-1, 2, 3],
        [float("nan"), 2, 3],
        [float("inf"), 2, 3],
        [-float("inf"), 2, 3],
    ],
)
def test_ndcg_rejects_invalid_numeric_scores(scores):
    with pytest.raises(ValueError):
        ndcg_at_k(scores, scores, 3)


@pytest.mark.parametrize(
    "scores",
    [
        [True, 2, 3],
        ["high", 2, 3],
        [None, 2, 3],
    ],
)
def test_ndcg_rejects_non_numeric_scores(scores):
    with pytest.raises(TypeError):
        ndcg_at_k(scores, [3, 2, 1, 0], 3)


def test_ndcg_rejects_string_input():
    with pytest.raises(TypeError):
        ndcg_at_k("321", [3, 2, 1, 0], 3)


def test_ndcg_does_not_mutate_inputs():
    scores = [0, 3, 1, 2]
    original_scores = scores.copy()

    ndcg_at_k(scores, [3, 2, 1, 0], 4)

    assert scores == original_scores


def test_evaluate_retrieval_returns_per_query_and_aggregate():
    dataset = [
        {
            "query_id": "q1",
            "retrieved": ["a", "b", "c"],
            "relevance": {
                "a": 3,
                "b": 0,
                "c": 2,
                "d": 3,
            },
        },
        {
            "query_id": "q2",
            "retrieved": ["e", "f", "g"],
            "relevance": {
                "e": 2,
                "f": 3,
                "g": 1,
            },
        },
    ]

    result = evaluate_retrieval(dataset, 3)

    assert set(result) == {"per_query", "aggregate"}
    assert set(result["per_query"]) == {"q1", "q2"}

    per_query = result["per_query"]
    assert per_query["q1"]["precision_at_k"] == pytest.approx(2 / 3)
    assert per_query["q1"]["recall_at_k"] == pytest.approx(2 / 3)

    assert per_query["q2"]["precision_at_k"] == 1.0
    assert per_query["q2"]["recall_at_k"] == 1.0

    aggregate = result["aggregate"]
    assert aggregate["precision_at_k"] == pytest.approx((2 / 3 + 1) / 2)
    assert aggregate["recall_at_k"] == pytest.approx((2 / 3 + 1) / 2)


def test_evaluate_retrieval_query_with_no_relevant_results():
    dataset = [
        {
            "query_id": "q1",
            "retrieved": ["a", "b"],
            "relevance": {
                "a": 0,
                "b": 0,
                "c": 3,
            },
        },
    ]

    result = evaluate_retrieval(dataset, 2)

    assert result["per_query"]["q1"] == {
        "precision_at_k": 0.0,
        "recall_at_k": 0.0,
        "reciprocal_rank": 0.0,
        "ndcg_at_k": 0.0,
    }


def test_evaluate_retrieval_perfect_ranking():
    dataset = [
        {
            "query_id": "q1",
            "retrieved": ["a", "b", "c"],
            "relevance": {
                "a": 3,
                "b": 2,
                "c": 1,
            },
        },
    ]

    result = evaluate_retrieval(dataset, 3)

    assert result["aggregate"]["precision_at_k"] == 1.0
    assert result["aggregate"]["recall_at_k"] == 1.0
    assert result["aggregate"]["mrr"] == 1.0
    assert result["aggregate"]["ndcg_at_k"] == 1.0


def test_evaluate_retrieval_rejects_empty_dataset():
    with pytest.raises(ValueError):
        evaluate_retrieval([], 3)


def test_evaluate_retrieval_rejects_duplicate_query_ids():
    dataset = [
        {
            "query_id": "q1",
            "retrieved": ["a"],
            "relevance": {"a": 3},
        },
        {
            "query_id": "q1",
            "retrieved": ["b"],
            "relevance": {"b": 2},
        },
    ]

    with pytest.raises(ValueError):
        evaluate_retrieval(dataset, 3)


def test_evaluate_retrieval_rejects_ungrounded_retrieved_document():
    dataset = [
        {
            "query_id": "q1",
            "retrieved": ["a", "unknown"],
            "relevance": {"a": 3},
        },
    ]

    with pytest.raises(ValueError):
        evaluate_retrieval(dataset, 3)


def test_evaluate_retrieval_rejects_query_without_relevant_documents():
    dataset = [
        {
            "query_id": "q1",
            "retrieved": ["a"],
            "relevance": {"a": 0, "b": 0},
        },
    ]

    with pytest.raises(ValueError):
        evaluate_retrieval(dataset, 3)


def test_evaluate_retrieval_does_not_mutate_dataset():
    dataset = [
        {
            "query_id": "q1",
            "retrieved": ["a", "b"],
            "relevance": {"a": 3, "b": 1},
        },
    ]

    original = [
        {
            "query_id": query["query_id"],
            "retrieved": query["retrieved"].copy(),
            "relevance": query["relevance"].copy(),
        }
        for query in dataset
    ]

    evaluate_retrieval(dataset, 2)

    assert dataset == original


def test_evaluate_retrieval_uses_retrieval_order_for_ndcg():
    dataset = [
        {
            "query_id": "q1",
            "retrieved": ["doc_b", "doc_a"],
            "relevance": {
                "doc_a": 3,
                "doc_b": 1,
            },
        },
    ]

    result = evaluate_retrieval(dataset, 2)

    expected = ndcg_at_k(
        retrieved_relevance=[1, 3],
        ideal_relevance=[3, 1],
        k=2,
    )

    assert result["per_query"]["q1"]["ndcg_at_k"] == pytest.approx(
        expected
    )
    assert result["per_query"]["q1"]["ndcg_at_k"] < 1.0
