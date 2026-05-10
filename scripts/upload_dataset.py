"""Upload the prepared BenchPress dataset to HuggingFace Hub.

Usage:
    python scripts/upload_dataset.py --dataset-dir ./benchpress_data --repo-id <hf_repo_id>
"""

import argparse

import datasets


def main():
    parser = argparse.ArgumentParser(
        description="Upload prepared BenchPress dataset to HuggingFace Hub"
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        required=True,
        help="Path to the prepared dataset directory",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        required=True,
        help="HuggingFace Hub repository ID (e.g., 'username/benchpress')",
    )
    args = parser.parse_args()

    print(f"Loading dataset from {args.dataset_dir}")
    ds = datasets.load_from_disk(args.dataset_dir)
    print(f"Dataset has {len(ds)} samples")

    print(f"Pushing to {args.repo_id}")
    ds.push_to_hub(args.repo_id)
    print("Done!")


if __name__ == "__main__":
    main()
