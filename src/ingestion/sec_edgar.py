"""
SEC EDGAR filing downloader.
Uses the public EDGAR full-text search API (no auth required).
Targets 8-K, 10-Q, 10-K filings for a list of tickers.
"""

import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import requests
import yaml

logger = logging.getLogger(__name__)

EDGAR_BASE = "https://data.sec.gov"
EDGAR_SUBMISSIONS = f"{EDGAR_BASE}/submissions"
EDGAR_ARCHIVES = "https://www.sec.gov/Archives/edgar"
SEARCH_API = "https://efts.sec.gov/LATEST/search-index"

# EDGAR rate-limit: 10 req/s; stay under with a small sleep
REQUEST_DELAY = 0.12


def _load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class FilingRecord:
    ticker: str
    cik: str
    form_type: str
    filed_date: str          # YYYY-MM-DD
    period_of_report: str    # YYYY-MM-DD
    accession_number: str    # formatted: XXXXXXXXXX-YY-ZZZZZZ
    primary_document: str    # filename within the filing
    local_path: Optional[str] = field(default=None)


class EdgarClient:
    def __init__(self, user_agent: str, raw_dir: str = "data/raw"):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": user_agent,
            "Accept-Encoding": "gzip, deflate",
        })
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # CIK lookup
    # ------------------------------------------------------------------

    def get_cik(self, ticker: str) -> Optional[str]:
        url = f"https://www.sec.gov/cgi-bin/browse-edgar?company=&CIK={ticker}&type=&dateb=&owner=include&count=1&search_text=&action=getcompany&output=atom"
        resp = self.session.get(url, timeout=15)
        resp.raise_for_status()
        # Parse the CIK from the response URL redirect or content
        # Faster alternative: use the company_tickers.json mapping
        url2 = "https://www.sec.gov/files/company_tickers.json"
        resp2 = self.session.get(url2, timeout=15)
        resp2.raise_for_status()
        mapping = resp2.json()
        ticker_upper = ticker.upper()
        for entry in mapping.values():
            if entry.get("ticker", "").upper() == ticker_upper:
                cik = str(entry["cik_str"]).zfill(10)
                return cik
        logger.warning("CIK not found for ticker %s", ticker)
        return None

    # ------------------------------------------------------------------
    # Filing index
    # ------------------------------------------------------------------

    def get_filings(
        self,
        ticker: str,
        form_types: list[str],
        start_date: str,
    ) -> list[FilingRecord]:
        cik = self.get_cik(ticker)
        if not cik:
            return []
        time.sleep(REQUEST_DELAY)

        url = f"{EDGAR_SUBMISSIONS}/CIK{cik}.json"
        resp = self.session.get(url, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        time.sleep(REQUEST_DELAY)

        recent = data.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        periods = recent.get("reportDate", [])
        accessions = recent.get("accessionNumber", [])
        primary_docs = recent.get("primaryDocument", [])
        items_list = recent.get("items") or [""] * len(forms)

        records: list[FilingRecord] = []
        for form, filed, period, acc, doc, items in zip(
            forms, dates, periods, accessions, primary_docs, items_list
        ):
            if form not in form_types:
                continue
            if filed < start_date:
                continue
            if form == "8-K" and "2.02" not in items:
                continue
            records.append(FilingRecord(
                ticker=ticker,
                cik=cik,
                form_type=form,
                filed_date=filed,
                period_of_report=period or filed,
                accession_number=acc,
                primary_document=doc,
            ))

        # Also check older filings pages if they exist
        if "files" in data.get("filings", {}):
            for fpage in data["filings"]["files"]:
                extra = self._fetch_filing_page(cik, fpage["name"])
                extra_forms = extra.get("form", [])
                extra_items = extra.get("items") or [""] * len(extra_forms)
                for form, filed, period, acc, doc, items in zip(
                    extra_forms,
                    extra.get("filingDate", []),
                    extra.get("reportDate", []),
                    extra.get("accessionNumber", []),
                    extra.get("primaryDocument", []),
                    extra_items,
                ):
                    if form not in form_types:
                        continue
                    if filed < start_date:
                        continue
                    if form == "8-K" and "2.02" not in items:
                        continue
                    records.append(FilingRecord(
                        ticker=ticker,
                        cik=cik,
                        form_type=form,
                        filed_date=filed,
                        period_of_report=period or filed,
                        accession_number=acc,
                        primary_document=doc,
                    ))

        logger.info("Found %d %s filings for %s since %s", len(records), form_types, ticker, start_date)
        return records

    def _fetch_filing_page(self, cik: str, filename: str) -> dict:
        url = f"{EDGAR_SUBMISSIONS}/{filename}"
        resp = self.session.get(url, timeout=30)
        resp.raise_for_status()
        time.sleep(REQUEST_DELAY)
        return resp.json()

    # ------------------------------------------------------------------
    # Document download
    # ------------------------------------------------------------------

    def _get_exhibit_document(self, cik: str, accession_number: str) -> Optional[str]:
        """Returns the filename of EX-99.1 in the filing index, or None if not found."""
        acc_no_dashes = accession_number.replace("-", "")
        url = (
            f"{EDGAR_ARCHIVES}/data/{cik.lstrip('0') or cik}"
            f"/{acc_no_dashes}/{acc_no_dashes}-index.json"
        )
        try:
            resp = self.session.get(url, timeout=15)
            resp.raise_for_status()
            index = resp.json()
            time.sleep(REQUEST_DELAY)
            for item in index.get("directory", {}).get("item", []):
                if item.get("type") == "EX-99.1":
                    return item["name"]
        except Exception as e:
            logger.warning("Could not fetch filing index for %s: %s", accession_number, e)
        return None

    def download_filing(self, record: FilingRecord, overwrite: bool = False) -> Optional[str]:
        acc_no_dashes = record.accession_number.replace("-", "")
        dest_dir = self.raw_dir / record.ticker / record.form_type / record.filed_date
        dest_dir.mkdir(parents=True, exist_ok=True)

        # For 8-K filings, the earnings content is in Exhibit 99.1, not the primary document
        doc_to_download = record.primary_document
        if record.form_type == "8-K":
            exhibit = self._get_exhibit_document(record.cik, record.accession_number)
            if exhibit:
                doc_to_download = exhibit
            else:
                logger.warning("No EX-99.1 found for 8-K %s %s", record.ticker, record.filed_date)

        dest_file = dest_dir / doc_to_download
        if dest_file.exists() and not overwrite:
            record.local_path = str(dest_file)
            return str(dest_file)

        url = (
            f"{EDGAR_ARCHIVES}/data/{record.cik.lstrip('0') or record.cik}"
            f"/{acc_no_dashes}/{doc_to_download}"
        )
        try:
            resp = self.session.get(url, timeout=60)
            resp.raise_for_status()
            dest_file.write_bytes(resp.content)
            record.local_path = str(dest_file)
            time.sleep(REQUEST_DELAY)
            return str(dest_file)
        except requests.HTTPError as e:
            logger.error("Failed to download %s: %s", url, e)
            return None

    # ------------------------------------------------------------------
    # Manifest persistence
    # ------------------------------------------------------------------

    def save_manifest(self, records: list[FilingRecord], path: str = "data/raw/manifest.jsonl") -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r.__dict__) + "\n")
        logger.info("Manifest saved to %s (%d records)", path, len(records))

    @staticmethod
    def load_manifest(path: str = "data/raw/manifest.jsonl") -> list[FilingRecord]:
        records = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                records.append(FilingRecord(**d))
        return records


# ------------------------------------------------------------------
# CLI entry point
# ------------------------------------------------------------------

def run_ingestion(
    config_path: str = "config.yaml",
    tickers: Optional[list[str]] = None,
    quarters: Optional[int] = None,
) -> list[FilingRecord]:
    """
    Download filings and write manifest.jsonl.

    Args:
        tickers:  Override the sector_tickers list from config (e.g. ["AAPL"]).
        quarters: How many quarters back to fetch (overrides lookback_years).
                  5 quarters ≈ 15 months.
    """
    cfg = _load_config(config_path)
    ing = cfg["ingestion"]
    client = EdgarClient(
        user_agent=ing["edgar_user_agent"],
        raw_dir=cfg["data"]["raw_dir"],
    )

    if quarters is not None:
        lookback_date = (
            datetime.today() - timedelta(days=quarters * 91)
        ).strftime("%Y-%m-%d")
    else:
        lookback_date = (
            datetime.today() - timedelta(days=ing["lookback_years"] * 365)
        ).strftime("%Y-%m-%d")

    active_tickers = tickers if tickers else ing["sector_tickers"]
    form_types = ing["filing_types"]

    logger.info(
        "Fetching %s for tickers %s since %s",
        form_types, active_tickers, lookback_date,
    )

    all_records: list[FilingRecord] = []
    for ticker in active_tickers:
        logger.info("Processing ticker: %s", ticker)
        records = client.get_filings(ticker, form_types, lookback_date)
        for rec in records:
            path = client.download_filing(rec)
            if path:
                logger.debug("Downloaded: %s", path)
        all_records.extend(records)

    client.save_manifest(all_records)
    return all_records


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Download SEC EDGAR filings.")
    parser.add_argument(
        "--tickers", nargs="+", metavar="TICKER",
        help="One or more ticker symbols (e.g. --tickers AAPL MSFT). "
             "Defaults to the full sector list in config.yaml.",
    )
    parser.add_argument(
        "--quarters", type=int, metavar="N",
        help="How many quarters back to fetch (e.g. --quarters 5). "
             "Overrides lookback_years in config.yaml.",
    )
    parser.add_argument(
        "--config", default="config.yaml", metavar="PATH",
        help="Path to config file (default: config.yaml).",
    )
    args = parser.parse_args()

    run_ingestion(
        config_path=args.config,
        tickers=args.tickers,
        quarters=args.quarters,
    )
