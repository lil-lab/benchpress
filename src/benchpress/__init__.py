"""BenchPress: A Standardized Evaluation Suite for Context Compression."""

from benchpress.datasets import (
    load,
    DatasetConfig,
    DATASET_CONFIGS,
    SHORT_CONTEXT_DATASETS,
    MID_RANGE_DATASETS,
    IN_DOMAIN_DATASETS,
    OUT_OF_DOMAIN_DATASETS,
    ALL_DATASETS,
)
from benchpress.templates import (
    get_templates,
    sample_template,
    apply_template,
    prepare_prompt,
)
from benchpress.metrics import (
    evaluate,
    aggregate,
    teacher_normalized_score,
    normalize,
    match_score,
    exact_match_score,
    f1_score,
)

__all__ = [
    # datasets
    "load",
    "DatasetConfig",
    "DATASET_CONFIGS",
    "SHORT_CONTEXT_DATASETS",
    "MID_RANGE_DATASETS",
    "IN_DOMAIN_DATASETS",
    "OUT_OF_DOMAIN_DATASETS",
    "ALL_DATASETS",
    # templates
    "get_templates",
    "sample_template",
    "apply_template",
    "prepare_prompt",
    # metrics
    "evaluate",
    "aggregate",
    "teacher_normalized_score",
    "normalize",
    "match_score",
    "exact_match_score",
    "f1_score",
]
