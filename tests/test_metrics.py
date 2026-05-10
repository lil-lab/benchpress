"""Tests for benchpress.metrics."""

import pytest
from benchpress.metrics import (
    normalize,
    match_score,
    exact_match_score,
    f1_score,
    evaluate,
    aggregate,
    teacher_normalized_score,
)


class TestNormalize:
    def test_basic(self):
        assert normalize("The quick, brown fox.") == "quick brown fox"

    def test_articles(self):
        assert normalize("A cat and an owl and the dog") == "cat and owl and dog"

    def test_punctuation(self):
        assert normalize("hello, world!") == "hello world"

    def test_whitespace(self):
        assert normalize("  too   many   spaces  ") == "too many spaces"

    def test_empty(self):
        assert normalize("") == ""

    def test_case(self):
        assert normalize("UPPER lower MiXeD") == "upper lower mixed"


class TestMatchScore:
    def test_match(self):
        assert match_score("The answer is Paris", ["Paris"]) == 1.0

    def test_no_match(self):
        assert match_score("The answer is London", ["Paris"]) == 0.0

    def test_multiple_refs(self):
        assert match_score("The answer is Paris", ["London", "Paris"]) == 1.0

    def test_empty_prediction(self):
        assert match_score("", ["Paris"]) == 0.0

    def test_empty_references(self):
        assert match_score("Paris", []) == 0.0


class TestExactMatchScore:
    def test_exact(self):
        assert exact_match_score("Paris", ["Paris"]) == 1.0

    def test_not_exact(self):
        assert exact_match_score("The answer is Paris", ["Paris"]) == 0.0

    def test_multiple_refs(self):
        assert exact_match_score("Paris", ["London", "Paris"]) == 1.0

    def test_empty_prediction(self):
        assert exact_match_score("", ["Paris"]) == 0.0

    def test_empty_references(self):
        assert exact_match_score("Paris", []) == 0.0

    def test_case_insensitive(self):
        assert exact_match_score("paris", ["Paris"]) == 1.0


class TestF1Score:
    def test_perfect(self):
        f1, prec, rec = f1_score("Paris", ["Paris"])
        assert f1 == 1.0
        assert prec == 1.0
        assert rec == 1.0

    def test_partial(self):
        f1, prec, rec = f1_score("the capital is Paris France", ["Paris"])
        assert prec > 0
        assert rec == 1.0
        assert f1 > 0

    def test_no_overlap(self):
        f1, prec, rec = f1_score("London", ["Paris"])
        assert f1 == 0.0
        assert prec == 0.0
        assert rec == 0.0

    def test_empty_prediction(self):
        assert f1_score("", ["Paris"]) == (0.0, 0.0, 0.0)

    def test_empty_references(self):
        assert f1_score("Paris", []) == (0.0, 0.0, 0.0)

    def test_multiple_refs_best_f1(self):
        # Should pick the reference with highest F1
        f1, _, _ = f1_score("Paris is great", ["Paris is great", "London"])
        assert f1 == 1.0

    def test_independent_maximization(self):
        # Each metric should be independently maximized across references.
        # ref1 "a b" vs pred "a b c": prec=2/3, rec=1.0, f1=0.8
        # ref2 "a b c" vs pred "a b c": prec=1.0, rec=1.0, f1=1.0
        # Both should give same result here, but test the principle:
        # ref1 "a" vs pred "a b": prec=0.5, rec=1.0
        # ref2 "a b" vs pred "a b": prec=1.0, rec=1.0
        # Independent max: prec=1.0, rec=1.0
        f1, prec, rec = f1_score("a b", ["a", "a b"])
        assert prec == 1.0
        assert rec == 1.0


class TestEvaluate:
    def test_basic(self):
        preds = ["Paris", "London"]
        refs = [["Paris"], ["Paris"]]
        result = evaluate(preds, refs)
        assert set(result.keys()) == {"M", "EM", "F1", "Precision", "Recall"}
        assert len(result["M"]) == 2
        assert result["EM"][0] == 1.0
        assert result["EM"][1] == 0.0

    def test_empty_prediction(self):
        result = evaluate([""], [["Paris"]])
        assert result["M"][0] == 0.0
        assert result["EM"][0] == 0.0
        assert result["F1"][0] == 0.0

    def test_empty_references(self):
        result = evaluate(["Paris"], [[]])
        assert result["M"][0] == 0.0
        assert result["EM"][0] == 0.0
        assert result["F1"][0] == 0.0

    def test_assert_references_format(self):
        with pytest.raises(AssertionError):
            evaluate(["Paris"], ["Paris"])  # type: ignore

    def test_length_mismatch(self):
        with pytest.raises(ValueError, match="same length"):
            evaluate(["Paris", "London"], [["Paris"]])


class TestAggregate:
    def test_basic(self):
        scores = {"M": [1.0, 0.0], "EM": [1.0, 0.0]}
        result = aggregate(scores)
        assert result["M"] == 0.5
        assert result["EM"] == 0.5

    def test_empty(self):
        result = aggregate({"M": []})
        assert result["M"] == 0.0


class TestTeacherNormalizedScore:
    def test_basic(self):
        result = teacher_normalized_score(0.8, 0.9, 0.3)
        assert abs(result - 0.8333333333333334) < 1e-10

    def test_zero_denom(self):
        assert teacher_normalized_score(0.5, 0.3, 0.3) == 0.0

    def test_perfect(self):
        assert teacher_normalized_score(0.9, 0.9, 0.3) == 1.0
