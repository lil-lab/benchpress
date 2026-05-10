"""Template system for prompt construction.

Loads prompt templates from JSON files and provides deterministic
template sampling and application for each dataset.
"""

import json
import random
from pathlib import Path

_TEMPLATES_DIR = Path(__file__).parent / "templates"

CONTEXT_PLACEHOLDER = "{<<C>>}"
QUERY_PLACEHOLDER = "{<<Q>>}"
ANSWER_PLACEHOLDER = "{<<A>>}"

# Mapping: dataset_name -> template_type
DATASET_TO_TEMPLATE_TYPE: dict[str, str] = {
    "squad": "extractive_qa",
    "narrativeqa": "qa",
    "hotpotqa": "extractive_qa",
    "adversarial_qa": "extractive_qa",
    "triviaqa_verified": "extractive_qa",
    "paraphrase_rc": "qa",
    "longbench_qasper_e": "inline",
    "longbench_multifieldqa_en_e": "inline",
    "longbench_hotpotqa_e": "inline",
    "longbench_2wikimqa_e": "inline",
}

# LongBench inline templates (verbatim from source)
LONGBENCH_TEMPLATES: dict[str, str] = {
    "qasper": f"You are given a scientific article and a question. Answer the question as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nArticle: {CONTEXT_PLACEHOLDER}\n\n Answer the question based on the above article as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nQuestion: {QUERY_PLACEHOLDER}\n\nAnswer: {ANSWER_PLACEHOLDER}",
    "multifieldqa_en": f"Read the following text and answer briefly.\n\n{CONTEXT_PLACEHOLDER}\n\nNow, answer the following question based on the above text, only give me the answer and do not output any other words.\n\nQuestion: {QUERY_PLACEHOLDER}\nAnswer: {ANSWER_PLACEHOLDER}",
    "hotpotqa": f"Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{CONTEXT_PLACEHOLDER}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {QUERY_PLACEHOLDER}\nAnswer: {ANSWER_PLACEHOLDER}",
    "2wikimqa": f"Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{CONTEXT_PLACEHOLDER}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {QUERY_PLACEHOLDER}\nAnswer: {ANSWER_PLACEHOLDER}",
}

# Map longbench dataset names to their template keys
_LONGBENCH_DATASET_TO_KEY: dict[str, str] = {
    "longbench_qasper_e": "qasper",
    "longbench_multifieldqa_en_e": "multifieldqa_en",
    "longbench_hotpotqa_e": "hotpotqa",
    "longbench_2wikimqa_e": "2wikimqa",
}

# Cache for loaded JSON templates
_template_cache: dict[str, list[str]] = {}


def _load_json_templates(template_type: str) -> list[str]:
    """Load templates from a JSON file, with caching."""
    if template_type not in _template_cache:
        path = _TEMPLATES_DIR / f"{template_type}.json"
        with open(path) as f:
            _template_cache[template_type] = json.load(f)
    return _template_cache[template_type]


def get_templates(dataset_name: str) -> list[str]:
    """Return the list of prompt templates for a given dataset."""
    if dataset_name not in DATASET_TO_TEMPLATE_TYPE:
        valid = sorted(DATASET_TO_TEMPLATE_TYPE.keys())
        raise ValueError(
            f"Unknown dataset name {dataset_name!r}. "
            f"Valid dataset names: {valid}"
        )
    template_type = DATASET_TO_TEMPLATE_TYPE[dataset_name]
    if template_type == "inline":
        key = _LONGBENCH_DATASET_TO_KEY[dataset_name]
        return [LONGBENCH_TEMPLATES[key]]
    return _load_json_templates(template_type)


def sample_template(
    dataset_name: str,
    context: str,
    question: str,
    base_seed: int = 0,
) -> str:
    """Deterministically sample a template for a given sample.

    Seed = len(context) + len(question) + base_seed.
    Same sample always gets the same template across runs.

    NOTE: base_seed=0 was used in paper experiments.
    """
    templates = get_templates(dataset_name)
    seed = len(context) + len(question) + base_seed
    rng = random.Random(seed)
    return rng.choice(templates)


def apply_template(
    template: str,
    context: str,
    question: str,
    answer: str = "",
) -> str:
    """Fuse a template with context, question, and (optionally) answer.

    Replaces {<<C>>}, {<<Q>>}, {<<A>>} placeholders using str.replace()
    to avoid issues with curly braces in content.
    """
    result = template.replace(CONTEXT_PLACEHOLDER, context)
    result = result.replace(QUERY_PLACEHOLDER, question)
    result = result.replace(ANSWER_PLACEHOLDER, answer)
    return result


def prepare_prompt(
    dataset_name: str,
    context: str,
    question: str,
    answer: str = "",
    base_seed: int = 0,
) -> str:
    """Convenience: sample a template and apply it in one call."""
    template = sample_template(dataset_name, context, question, base_seed)
    return apply_template(template, context, question, answer)
