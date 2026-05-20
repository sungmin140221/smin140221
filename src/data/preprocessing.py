"""Data Preprocessing Module"""

import os
from pathlib import Path
from typing import Optional
from datasets import load_dataset, DatasetDict
from tqdm import tqdm


class DataProcessor:
    """Process datasets for model training"""

    def __init__(self, output_dir: str = "./data/processed"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def download_wikitext(self, config: str = "wikitext-103-v1") -> DatasetDict:
        """Download WikiText dataset"""
        print(f"Downloading WikiText ({config})...")
        dataset = load_dataset("wikitext", config)
        return dataset

    def download_openwebtext(self) -> DatasetDict:
        """Download OpenWebText dataset"""
        print("Downloading OpenWebText...")
        dataset = load_dataset("openwebtext", split="train")
        return dataset

    def process_dataset(
        self,
        dataset_name: str = "wikitext",
        max_samples: Optional[int] = None,
        chunk_size: int = 512,
    ) -> None:
        """Process and save dataset"""
        if dataset_name == "wikitext":
            dataset = self.download_wikitext()
        elif dataset_name == "openwebtext":
            dataset = self.download_openwebtext()
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")

        # Process and save
        print(f"Processing {dataset_name}...")
        for split, data in dataset.items():
            if max_samples:
                data = data.select(range(min(max_samples, len(data))))

            output_path = self.output_dir / f"{split}.txt"
            with open(output_path, "w") as f:
                for sample in tqdm(data):
                    text = sample.get("text", "")
                    if text:
                        f.write(text + "\n\n")

            print(f"Saved to {output_path}")
