import argparse

from src.config import load_config
from src.qa_dataset import generate_qa_dataset


def main():
    parser = argparse.ArgumentParser(
        description="Generate stratified & random-sampled filtered QA pairs JSON from AI-Pedia documents."
    )
    parser.add_argument(
        "--count",
        type=int,
        default=100,
        help="Total number of filtered QA pairs to generate (default: 100).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sampling (default: 42).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output JSON path (defaults to qa_dataset_path in config.yaml).",
    )
    args = parser.parse_args()

    config = load_config()
    out_path = args.output or str(config["qa_dataset_path"])
    dataset = generate_qa_dataset(
        knowledge_base_path=config["knowledge_base_path"],
        output_path=out_path,
        total_count=args.count,
        chunk_size=config["chunk_size"],
        chunk_overlap=config["chunk_overlap"],
        seed=args.seed,
        cache_dir=str(config["cache_dir"]),
    )
    meta = dataset["metadata"]
    print(f"Generated {meta['total_pairs']} filtered QA pairs -> {out_path}")
    print(f"Style counts: {meta['counts_by_style']}")
    print(f"Style percentages: {meta['percentages_by_style']}")


if __name__ == "__main__":
    main()
