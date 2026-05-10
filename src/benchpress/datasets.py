"""Dataset loading, filtering, and subset definitions for BenchPress."""

import dataclasses
import logging
from typing import Literal

import datasets as hf_datasets

logger = logging.getLogger(__name__)


HF_DATASET_ID = "yairfeldman/benchpress"

SHORT_CONTEXT_DATASETS = [
    "squad",
    "narrativeqa",
    "hotpotqa",
    "adversarial_qa",
    "triviaqa_verified",
    "paraphrase_rc",
]
MID_RANGE_DATASETS = [
    "longbench_qasper_e",
    "longbench_multifieldqa_en_e",
    "longbench_hotpotqa_e",
    "longbench_2wikimqa_e",
]
IN_DOMAIN_DATASETS = ["squad", "narrativeqa", "hotpotqa"]
OUT_OF_DOMAIN_DATASETS = ["adversarial_qa", "triviaqa_verified", "paraphrase_rc"]
ALL_DATASETS = SHORT_CONTEXT_DATASETS + MID_RANGE_DATASETS


@dataclasses.dataclass
class DatasetConfig:
    """Configuration for a single BenchPress dataset."""

    name: str
    subset: str  # "short" or "mid_range"
    split: str  # HF split used (validation/dev/test)
    max_generation_tokens: int
    template_type: str  # "extractive_qa", "qa", or "inline"
    hf_source: str  # Original HF dataset path
    hf_source_name: str | None = None  # HF dataset config name


DATASET_CONFIGS: dict[str, DatasetConfig] = {
    "squad": DatasetConfig(
        name="squad",
        subset="short",
        split="validation",
        max_generation_tokens=32,
        template_type="extractive_qa",
        hf_source="rajpurkar/squad_v2",
    ),
    "narrativeqa": DatasetConfig(
        name="narrativeqa",
        subset="short",
        split="validation",
        max_generation_tokens=64,
        template_type="qa",
        hf_source="yairfeldman/narrativeqa_summaries",
    ),
    "hotpotqa": DatasetConfig(
        name="hotpotqa",
        subset="short",
        split="validation",
        max_generation_tokens=32,
        template_type="extractive_qa",
        hf_source="yairfeldman/hotpotqa",
        hf_source_name="distractor",
    ),
    "adversarial_qa": DatasetConfig(
        name="adversarial_qa",
        subset="short",
        split="validation",
        max_generation_tokens=32,
        template_type="extractive_qa",
        hf_source="UCLNLP/adversarial_qa",
        hf_source_name="droberta",
    ),
    "triviaqa_verified": DatasetConfig(
        name="triviaqa_verified",
        subset="short",
        split="dev",
        max_generation_tokens=32,
        template_type="extractive_qa",
        hf_source="yairfeldman/triviaqa-verified",
        hf_source_name="All",
    ),
    "paraphrase_rc": DatasetConfig(
        name="paraphrase_rc",
        subset="short",
        split="validation",
        max_generation_tokens=64,
        template_type="qa",
        hf_source="ibm-research/duorc",
        hf_source_name="ParaphraseRC",
    ),
    "longbench_qasper_e": DatasetConfig(
        name="longbench_qasper_e",
        subset="mid_range",
        split="test",
        max_generation_tokens=64,
        template_type="inline",
        hf_source="yairfeldman/LongBench",
        hf_source_name="qasper_e",
    ),
    "longbench_multifieldqa_en_e": DatasetConfig(
        name="longbench_multifieldqa_en_e",
        subset="mid_range",
        split="test",
        max_generation_tokens=64,
        template_type="inline",
        hf_source="yairfeldman/LongBench",
        hf_source_name="multifieldqa_en_e",
    ),
    "longbench_hotpotqa_e": DatasetConfig(
        name="longbench_hotpotqa_e",
        subset="mid_range",
        split="test",
        max_generation_tokens=32,
        template_type="inline",
        hf_source="yairfeldman/LongBench",
        hf_source_name="hotpotqa_e",
    ),
    "longbench_2wikimqa_e": DatasetConfig(
        name="longbench_2wikimqa_e",
        subset="mid_range",
        split="test",
        max_generation_tokens=32,
        template_type="inline",
        hf_source="yairfeldman/LongBench",
        hf_source_name="2wikimqa_e",
    ),
}


def load(
    datasets: str | list[str] | None = None,
    *,
    subset: Literal["short", "mid_range", "all"] | None = None,
    split_type: Literal["in_domain", "out_of_domain"] | None = None,
    path: str | None = None,
    max_context_tokens: int | None = None,
    tokenizer: str | None = None,
) -> hf_datasets.Dataset:
    """Load BenchPress samples.

    Args:
        datasets: Dataset name(s) to load. If None, determined by subset.
        subset: "short", "mid_range", or "all" (default: "all").
        split_type: "in_domain" or "out_of_domain" (only for short-context).
        path: HF dataset path or local dir. Defaults to HF hub path.
        max_context_tokens: Drop samples exceeding this token count.
        tokenizer: HF tokenizer ID for token counting (required if
            max_context_tokens is set and num_context_tokens column is missing).

    Returns:
        datasets.Dataset with columns: id, context, question, answer,
        answers (list[str]), dataset_name, num_context_tokens, domain.
    """
    # Resolve path
    load_path = path or HF_DATASET_ID

    # Try loading from disk first, fall back to HF hub
    try:
        ds = hf_datasets.load_from_disk(load_path)
    except FileNotFoundError:
        ds = hf_datasets.load_dataset(load_path, split="train")

    # Determine which dataset names to keep
    if datasets is not None:
        if isinstance(datasets, str):
            target_names = [datasets]
        else:
            target_names = list(datasets)
    elif split_type == "in_domain":
        target_names = IN_DOMAIN_DATASETS
    elif split_type == "out_of_domain":
        target_names = OUT_OF_DOMAIN_DATASETS
    elif subset == "short":
        target_names = SHORT_CONTEXT_DATASETS
    elif subset == "mid_range":
        target_names = MID_RANGE_DATASETS
    else:
        target_names = None  # Keep all

    # Validate dataset names
    if target_names is not None:
        invalid = [n for n in target_names if n not in ALL_DATASETS]
        if invalid:
            logger.warning(
                "Unknown dataset name(s): %s. Valid names: %s",
                invalid,
                ALL_DATASETS,
            )

        target_set = set(target_names)
        ds = ds.filter(lambda x: x["dataset_name"] in target_set)

    # Filter by max context tokens
    if max_context_tokens is not None:
        if "num_context_tokens" in ds.column_names:
            ds = ds.filter(lambda x: x["num_context_tokens"] <= max_context_tokens)
        elif tokenizer is not None:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(tokenizer)

            def add_token_count(examples):
                token_ids = tok(
                    examples["context"],
                    truncation=False,
                    return_tensors=None,
                    add_special_tokens=False,
                )["input_ids"]
                return {"num_context_tokens": [len(ids) for ids in token_ids]}

            ds = ds.map(add_token_count, batched=True, batch_size=100)
            ds = ds.filter(lambda x: x["num_context_tokens"] <= max_context_tokens)
        else:
            raise ValueError(
                "max_context_tokens requires either a num_context_tokens column "
                "in the dataset or a tokenizer argument"
            )

    return ds
