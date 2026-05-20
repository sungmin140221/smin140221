#!/usr/bin/env python3
"""Download datasets for training"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.preprocessing import DataProcessor


def main():
    parser = argparse.ArgumentParser(description="Download datasets")
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["wikitext", "openwebtext"],
        default="wikitext",
        help="Dataset to download",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./data/processed",
        help="Output directory",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of samples",
    )

    args = parser.parse_args()

    processor = DataProcessor(output_dir=args.output)
    processor.process_dataset(
        dataset_name=args.dataset,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
