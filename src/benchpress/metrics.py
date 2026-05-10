"""Evaluation metrics for context compression benchmarks.

Provides Match (M), Exact Match (EM), token-level F1, and
teacher-normalized scoring.
"""

import string
from collections import Counter

import regex


def normalize(text: str) -> str:
    """Normalize: lowercase, remove articles (a/an/the), remove punctuation, fix whitespace."""

    def remove_articles(text):
        return regex.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(text))))


def match_score(prediction: str, references: list[str]) -> float:
    """1.0 if any normalized reference is contained in normalized prediction, else 0.0.

    Returns 0.0 for empty prediction or empty references list.
    """
    if not prediction or not references:
        return 0.0
    norm_pred = normalize(prediction)
    return max(float(normalize(ref) in norm_pred) for ref in references)


def exact_match_score(prediction: str, references: list[str]) -> float:
    """1.0 if normalized prediction equals any normalized reference, else 0.0.

    Returns 0.0 for empty references list.
    """
    if not references:
        return 0.0
    norm_pred = normalize(prediction)
    return max(float(norm_pred == normalize(ref)) for ref in references)


def _f1_single(prediction: str, ground_truth: str) -> tuple[float, float, float]:
    """Token-level F1 between a single prediction and ground truth."""
    prediction_tokens = normalize(prediction).split()
    ground_truth_tokens = normalize(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0, 0.0, 0.0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1, precision, recall


def f1_score(prediction: str, references: list[str]) -> tuple[float, float, float]:
    """Token-level (F1, precision, recall), each independently maximized over references.

    Returns (0.0, 0.0, 0.0) for empty prediction/references.
    """
    if not prediction or not references:
        return 0.0, 0.0, 0.0
    scores = [_f1_single(prediction, ref) for ref in references]
    # Independently maximize each metric across all references
    best_f1, best_prec, best_rec = [max(values) for values in zip(*scores)]
    return best_f1, best_prec, best_rec


def evaluate(
    predictions: list[str],
    references: list[list[str]],
) -> dict[str, list[float]]:
    """Compute M, EM, F1, Precision, Recall for each sample.

    Args:
        predictions: List of model output strings.
        references: List of lists of valid reference answers.

    Returns:
        Dict with keys "M", "EM", "F1", "Precision", "Recall",
        each mapping to a list of per-sample scores.
    """
    if len(predictions) != len(references):
        raise ValueError(
            f"predictions and references must have the same length, "
            f"got {len(predictions)} and {len(references)}"
        )
    assert all(isinstance(ref, list) for ref in references), (
        "references must be list[list[str]]"
    )
    m_scores = []
    em_scores = []
    f1_scores = []
    precision_scores = []
    recall_scores = []

    for pred, refs in zip(predictions, references):
        if not pred or not refs:
            m_scores.append(0.0)
            em_scores.append(0.0)
            f1_scores.append(0.0)
            precision_scores.append(0.0)
            recall_scores.append(0.0)
        else:
            m_scores.append(match_score(pred, refs))
            em_scores.append(exact_match_score(pred, refs))
            f1, prec, rec = f1_score(pred, refs)
            f1_scores.append(f1)
            precision_scores.append(prec)
            recall_scores.append(rec)

    return {
        "M": m_scores,
        "EM": em_scores,
        "F1": f1_scores,
        "Precision": precision_scores,
        "Recall": recall_scores,
    }


def aggregate(scores: dict[str, list[float]]) -> dict[str, float]:
    """Average per-sample scores into dataset-level means."""
    return {key: sum(vals) / len(vals) if vals else 0.0 for key, vals in scores.items()}


def teacher_normalized_score(
    score: float,
    teacher_score: float,
    no_context_score: float,
) -> float:
    """Compute teacher-normalized score.

    Formula: (score - no_context_score) / (teacher_score - no_context_score)
    Returns 0.0 if denominator is 0.
    """
    denom = teacher_score - no_context_score
    if denom == 0:
        return 0.0
    return (score - no_context_score) / denom
