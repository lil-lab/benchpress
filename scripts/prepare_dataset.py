"""Build the unified BenchPress HuggingFace dataset from source datasets.

Usage:
    python scripts/prepare_dataset.py --output-dir ./benchpress_data
"""

import argparse
import hashlib

import datasets
from transformers import AutoTokenizer
from tqdm import tqdm


TOKENIZER_ID = "Qwen/Qwen3-1.7B"
LONGBENCH_MAX_CONTEXT_TOKENS = 8192
HOTPOTQA_MAX_CHARS = 7000


def process_squad(split: str = "validation") -> datasets.Dataset:
    """Load and process SQuAD v2."""
    ds = datasets.load_dataset("rajpurkar/squad_v2", split=split)

    records = []
    for example in tqdm(ds, desc="squad"):
        answers_text = example["answers"]["text"]
        if len(answers_text) == 0:
            continue
        records.append({
            "id": example["id"],
            "context": example["context"],
            "question": example["question"],
            "answer": answers_text[0],
            "answers": answers_text,
            "dataset_name": "squad",
            "domain": None,
        })

    return datasets.Dataset.from_list(records)


def process_narrativeqa(split: str = "validation") -> datasets.Dataset:
    """Load and process NarrativeQA (summaries)."""
    ds = datasets.load_dataset("yairfeldman/narrativeqa_summaries", split=split)

    records = []
    for example in tqdm(ds, desc="narrativeqa"):
        context = example["document"]["summary"]["text"]
        question = example["question"]["text"]
        canonical_answer = example["answers"][0]["text"]
        all_answers = [a["text"] for a in example["answers"]]
        domain = example["document"]["kind"]

        # ID: document id + md5(query + "_" + answer) with no separator
        hash_string = f"{question}_{canonical_answer}"
        question_answer_hash = hashlib.md5(hash_string.encode("utf-8")).hexdigest()
        sample_id = example["document"]["id"] + question_answer_hash

        records.append({
            "id": sample_id,
            "context": context,
            "question": question,
            "answer": canonical_answer,
            "answers": all_answers,
            "dataset_name": "narrativeqa",
            "domain": domain,
        })

    return datasets.Dataset.from_list(records)


def process_hotpotqa(split: str = "validation") -> datasets.Dataset:
    """Load and process HotpotQA (distractor)."""
    ds = datasets.load_dataset("yairfeldman/hotpotqa", "distractor", split=split)

    records = []
    for example in tqdm(ds, desc="hotpotqa"):
        # Merge context from supporting facts
        titles = example["supporting_facts"]["title"]
        context_idxs = [example["context"]["title"].index(t) for t in titles]
        contexts_sentences = [example["context"]["sentences"][j] for j in context_idxs]
        context = "\n".join(["".join(sents) for sents in contexts_sentences])

        # Filter by max chars
        if len(context) > HOTPOTQA_MAX_CHARS:
            continue

        records.append({
            "id": example["id"],
            "context": context,
            "question": example["question"],
            "answer": example["answer"],
            "answers": [example["answer"]],
            "dataset_name": "hotpotqa",
            "domain": example["type"],
        })

    return datasets.Dataset.from_list(records)


def process_adversarial_qa(split: str = "validation") -> datasets.Dataset:
    """Load and process AdversarialQA (droberta)."""
    ds = datasets.load_dataset("UCLNLP/adversarial_qa", "droberta", split=split)

    records = []
    for example in tqdm(ds, desc="adversarial_qa"):
        answers_text = example["answers"]["text"]
        if len(answers_text) == 0:
            continue
        records.append({
            "id": example["id"],
            "context": example["context"],
            "question": example["question"],
            "answer": answers_text[0],
            "answers": answers_text,
            "dataset_name": "adversarial_qa",
            "domain": None,
        })

    return datasets.Dataset.from_list(records)


def process_triviaqa_verified(split: str = "dev") -> datasets.Dataset:
    """Load and process TriviaQA verified."""
    ds = datasets.load_dataset("yairfeldman/triviaqa-verified", "All", split=split)

    records = []
    for example in tqdm(ds, desc="triviaqa_verified"):
        sample_id = example["question_id"] + "__" + example["filename"]
        records.append({
            "id": sample_id,
            "context": example["context"],
            "question": example["question"],
            "answer": example["answer"],
            "answers": [example["answer"]],
            "dataset_name": "triviaqa_verified",
            "domain": None,
        })

    return datasets.Dataset.from_list(records)


def process_paraphrase_rc(split: str = "validation") -> datasets.Dataset:
    """Load and process ParaphraseRC (DuoRC)."""
    ds = datasets.load_dataset("ibm-research/duorc", "ParaphraseRC", split=split)

    records = []
    for example in tqdm(ds, desc="paraphrase_rc"):
        answers = example["answers"]
        # Filter empty/None answers
        if not answers or len(answers) == 0:
            continue
        # Filter None values in answers list
        answers = [a for a in answers if a is not None]
        if len(answers) == 0:
            continue

        records.append({
            "id": str(example["question_id"]),
            "context": example["plot"],  # NOTE: plot, not context
            "question": example["question"],
            "answer": answers[0],
            "answers": answers,
            "dataset_name": "paraphrase_rc",
            "domain": None,
        })

    return datasets.Dataset.from_list(records)


def process_longbench(
    subset: str,
    dataset_name: str,
    tokenizer,
    split: str = "test",
) -> datasets.Dataset:
    """Load and process a LongBench subset."""
    ds = datasets.load_dataset("yairfeldman/LongBench", subset, split=split)

    records = []
    for example in tqdm(ds, desc=dataset_name):
        answers = example["answers"]
        if not answers or len(answers) == 0:
            continue

        context = example["context"]

        # Truncate from middle at LONGBENCH_MAX_CONTEXT_TOKENS
        token_ids = tokenizer(
            context, truncation=False, return_tensors=None, add_special_tokens=False
        )["input_ids"]
        if len(token_ids) > LONGBENCH_MAX_CONTEXT_TOKENS:
            half = LONGBENCH_MAX_CONTEXT_TOKENS // 2
            token_ids = token_ids[:half] + token_ids[-half:]
            context = tokenizer.decode(token_ids, skip_special_tokens=True)

        records.append({
            "id": str(example["_id"]),
            "context": context,
            "question": example["input"],  # NOTE: input, not question
            "answer": answers[0],
            "answers": answers,
            "dataset_name": dataset_name,
            "domain": None,
        })

    return datasets.Dataset.from_list(records)


def add_token_counts(dataset: datasets.Dataset, tokenizer) -> datasets.Dataset:
    """Add num_context_tokens column by tokenizing all contexts."""

    def tokenize_batch(examples):
        token_ids = tokenizer(
            examples["context"],
            truncation=False,
            return_tensors=None,
            add_special_tokens=False,
        )["input_ids"]
        return {"num_context_tokens": [len(ids) for ids in token_ids]}

    return dataset.map(tokenize_batch, batched=True, batch_size=100, desc="Tokenizing contexts")


def main():
    parser = argparse.ArgumentParser(description="Build the unified BenchPress dataset")
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Output directory for the prepared dataset",
    )
    args = parser.parse_args()

    print(f"Loading tokenizer: {TOKENIZER_ID}")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)

    # Process all datasets
    print("\n=== Processing short-context datasets ===")
    all_datasets = []

    print("\n--- squad ---")
    all_datasets.append(process_squad())

    print("\n--- narrativeqa ---")
    all_datasets.append(process_narrativeqa())

    print("\n--- hotpotqa ---")
    all_datasets.append(process_hotpotqa())

    print("\n--- adversarial_qa ---")
    all_datasets.append(process_adversarial_qa())

    print("\n--- triviaqa_verified ---")
    all_datasets.append(process_triviaqa_verified())

    print("\n--- paraphrase_rc ---")
    all_datasets.append(process_paraphrase_rc())

    print("\n=== Processing mid-range datasets (LongBench) ===")

    longbench_subsets = [
        ("qasper_e", "longbench_qasper_e"),
        ("multifieldqa_en_e", "longbench_multifieldqa_en_e"),
        ("hotpotqa_e", "longbench_hotpotqa_e"),
        ("2wikimqa_e", "longbench_2wikimqa_e"),
    ]

    for subset, name in longbench_subsets:
        print(f"\n--- {name} ---")
        all_datasets.append(process_longbench(subset, name, tokenizer))

    # Concatenate all datasets
    print("\n=== Concatenating datasets ===")
    combined = datasets.concatenate_datasets(all_datasets)
    print(f"Total samples before tokenization: {len(combined)}")

    # Add token counts
    print("\n=== Adding token counts ===")
    combined = add_token_counts(combined, tokenizer)

    # Print summary
    print("\n=== Dataset Summary ===")
    for name in combined.unique("dataset_name"):
        subset = combined.filter(lambda x: x["dataset_name"] == name)
        print(f"  {name}: {len(subset)} samples")
    print(f"  TOTAL: {len(combined)} samples")

    # Save
    print(f"\n=== Saving to {args.output_dir} ===")
    combined.save_to_disk(args.output_dir)
    print("Done!")


if __name__ == "__main__":
    main()
