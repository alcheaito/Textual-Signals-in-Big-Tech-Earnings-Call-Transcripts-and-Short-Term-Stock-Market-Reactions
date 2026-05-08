#!/usr/bin/env python3
"""Organize transcript links from the workbook into company/year folders."""

from __future__ import annotations

import csv
import re
import sys
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / ".vendor"
if VENDOR.exists():
    sys.path.insert(0, str(VENDOR))

from openpyxl import load_workbook


WORKBOOK_PATH = ROOT / "data" / "Big_Tech_Earnings_Call_Analysis_Template.xlsx"
OUTPUT_ROOT = ROOT / "data" / "transcripts"
SHEET_NAME = "Call Data Template"


def slugify(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9]+", "_", text.strip())
    return text.strip("_")


def parse_date(value: object) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return datetime.strptime(value[:10], "%Y-%m-%d").date()
    raise ValueError(f"Unsupported date value: {value!r}")


def write_text(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def main() -> None:
    wb = load_workbook(WORKBOOK_PATH, data_only=True)
    ws = wb[SHEET_NAME]
    headers = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
    idx = {header: i + 1 for i, header in enumerate(headers)}

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    grouped_rows: Dict[str, Dict[int, List[dict]]] = defaultdict(lambda: defaultdict(list))
    manifest_rows: List[dict] = []

    for r in range(2, ws.max_row + 1):
        ticker = ws.cell(r, idx["Ticker"]).value
        if not ticker:
            continue
        transcript_url = ws.cell(r, idx["Transcript URL"]).value
        if not transcript_url:
            continue

        company = str(ws.cell(r, idx["Company"]).value)
        fiscal_year = int(ws.cell(r, idx["Fiscal Year"]).value)
        fiscal_quarter = str(ws.cell(r, idx["Fiscal Quarter"]).value)
        observation_id = str(ws.cell(r, idx["Observation ID"]).value)
        call_date = parse_date(ws.cell(r, idx["Call Date"]).value)
        earnings_time = str(ws.cell(r, idx["Earnings Time"]).value or "")
        ir_url = str(ws.cell(r, idx["Investor Relations URL"]).value or "")
        notes = str(ws.cell(r, idx["Notes / Issues"]).value or "")

        row = {
            "observation_id": observation_id,
            "company": company,
            "ticker": str(ticker).upper(),
            "fiscal_year": fiscal_year,
            "fiscal_quarter": fiscal_quarter,
            "call_date": call_date.isoformat(),
            "earnings_time": earnings_time,
            "transcript_url": str(transcript_url),
            "investor_relations_url": ir_url,
            "notes": notes,
        }
        grouped_rows[row["ticker"]][fiscal_year].append(row)
        manifest_rows.append(row)

    root_readme = OUTPUT_ROOT / "README.txt"
    write_text(
        root_readme,
        "\n".join(
            [
                "Transcript Link Organization",
                "",
                "This folder organizes transcript metadata from the workbook.",
                "Structure:",
                "- one folder per ticker",
                "- inside each ticker, one folder per fiscal year",
                "- inside each fiscal-year folder, one text file per earnings call",
                "- each fiscal-year folder also includes a manifest CSV",
                "",
                "Note:",
                "These files currently store transcript links and metadata, not the raw transcript text.",
            ]
        ),
    )

    for ticker, year_map in grouped_rows.items():
        company_name = next(iter(next(iter(year_map.values()))))["company"]
        company_folder = OUTPUT_ROOT / f"{ticker}_{slugify(company_name)}"
        company_folder.mkdir(parents=True, exist_ok=True)

        company_readme_lines = [
            f"Company: {company_name}",
            f"Ticker: {ticker}",
            "",
            "Subfolders are organized by fiscal year as recorded in the workbook.",
        ]
        write_text(company_folder / "README.txt", "\n".join(company_readme_lines))

        for fiscal_year, rows in sorted(year_map.items()):
            year_folder = company_folder / f"FY{fiscal_year}"
            year_folder.mkdir(parents=True, exist_ok=True)
            rows.sort(key=lambda row: (row["call_date"], row["fiscal_quarter"], row["observation_id"]))

            manifest_path = year_folder / "transcripts_index.csv"
            with manifest_path.open("w", newline="", encoding="utf-8") as csvfile:
                writer = csv.DictWriter(
                    csvfile,
                    fieldnames=[
                        "observation_id",
                        "company",
                        "ticker",
                        "fiscal_year",
                        "fiscal_quarter",
                        "call_date",
                        "earnings_time",
                        "transcript_url",
                        "investor_relations_url",
                        "notes",
                    ],
                )
                writer.writeheader()
                writer.writerows(rows)

            for row in rows:
                filename = f"{row['observation_id']}_{row['call_date']}.txt"
                content = "\n".join(
                    [
                        f"Observation ID: {row['observation_id']}",
                        f"Company: {row['company']}",
                        f"Ticker: {row['ticker']}",
                        f"Fiscal Year: {row['fiscal_year']}",
                        f"Fiscal Quarter: {row['fiscal_quarter']}",
                        f"Call Date: {row['call_date']}",
                        f"Earnings Time: {row['earnings_time']}",
                        f"Transcript URL: {row['transcript_url']}",
                        f"Investor Relations URL: {row['investor_relations_url']}",
                        f"Notes: {row['notes']}",
                    ]
                )
                write_text(year_folder / filename, content)

    master_manifest = OUTPUT_ROOT / "all_transcript_links.csv"
    with master_manifest.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(
            csvfile,
            fieldnames=[
                "observation_id",
                "company",
                "ticker",
                "fiscal_year",
                "fiscal_quarter",
                "call_date",
                "earnings_time",
                "transcript_url",
                "investor_relations_url",
                "notes",
            ],
        )
        writer.writeheader()
        writer.writerows(sorted(manifest_rows, key=lambda row: (row["ticker"], row["call_date"])))

    print(f"Organized {len(manifest_rows)} transcript-link rows into {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
