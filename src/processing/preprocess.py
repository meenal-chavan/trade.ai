"""
Preprocessing runner.
For each filing in the manifest, parses the document, extracts sections,
and saves a {ticker}_{filing_date}_sections.json file to processed_dir.
Run this after ingestion and before training.
"""

import json
import logging
from pathlib import Path

import pandas as pd
import yaml

from src.processing.pdf_parser import parse_filing_from_config, get_full_text
from src.processing.section_extractor import extract_sections
from src.processing.text_cleaner import clean_text

logger = logging.getLogger(__name__)


def _load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def preprocess_all(
    labels_path: str = "data/labels/labels.csv",
    processed_dir: str = "data/processed",
    config_path: str = "config.yaml",
    overwrite: bool = False,
) -> None:
    cfg = _load_config(config_path)
    labels_df = pd.read_csv(labels_path, encoding="utf-8")
    processed = Path(processed_dir)
    processed.mkdir(parents=True, exist_ok=True)

    total = len(labels_df)
    done = 0
    skipped = 0

    for _, row in labels_df.iterrows():
        out_file = processed / f"{row['ticker']}_{row['filing_date']}_sections.json"
        if out_file.exists() and not overwrite:
            done += 1
            continue

        local_path = row.get("local_path", "")
        if not local_path or not Path(local_path).exists():
            logger.warning("Missing file for %s %s — skipping", row["ticker"], row["filing_date"])
            skipped += 1
            continue

        chunks = parse_filing_from_config(
            local_path,
            metadata={"ticker": row["ticker"], "filing_date": row["filing_date"]},
            config_path=config_path,
        )
        raw_text = clean_text(get_full_text(chunks))
        sections = extract_sections(raw_text)

        if not sections.get("mda") and not sections.get("results_of_operations"):
            logger.warning(
                "No earnings content (mda/results_of_operations) for %s %s — skipping",
                row["ticker"], row["filing_date"],
            )
            skipped += 1
            continue

        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(sections, f, ensure_ascii=False, indent=2)
        done += 1

        if done % 100 == 0:
            logger.info("Progress: %d/%d processed (%d skipped)", done, total, skipped)

    logger.info("Preprocessing complete: %d processed, %d skipped", done, skipped)


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Preprocess SEC filings into section JSON files.")
    parser.add_argument("--overwrite", action="store_true", help="Re-process files that already exist.")
    parser.add_argument("--labels", default="data/labels/labels.csv", metavar="PATH")
    parser.add_argument("--processed-dir", default="data/processed", metavar="PATH")
    parser.add_argument("--config", default="config.yaml", metavar="PATH")
    args = parser.parse_args()

    preprocess_all(
        labels_path=args.labels,
        processed_dir=args.processed_dir,
        config_path=args.config,
        overwrite=args.overwrite,
    )
