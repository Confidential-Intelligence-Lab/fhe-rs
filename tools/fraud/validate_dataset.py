#!/usr/bin/env python3
"""Validate the IBM TabFormer transaction input schema."""

import argparse
import csv
import datetime as dt
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path

REQUIRED = (
    "User", "Card", "Year", "Month", "Day",
    "Time", "Amount", "Use Chip",
    "Merchant Name", "MCC", "Is Fraud?"
)


def validate(path, limit):
    rows = 0
    fraud = 0
    cards = set()
    earliest = None
    latest = None

    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = [c for c in REQUIRED
                   if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Missing columns: {missing}")

        for row in reader:
            if limit and rows >= limit:
                break

            try:
                user = int(row["User"])
                card = int(row["Card"])
                stamp = dt.datetime.strptime(
                    f'{row["Year"]}-{row["Month"]}-'
                    f'{row["Day"]} {row["Time"]}',
                    "%Y-%m-%d %H:%M"
                )
                amount = Decimal(
                    row["Amount"].replace("$", "").replace(",", "")
                )
                if not amount.is_finite():
                    raise ValueError("Non-finite amount")
                if not row["Merchant Name"].strip():
                    raise ValueError("Empty merchant")
                if not row["MCC"].strip():
                    raise ValueError("Empty MCC")
                label = row["Is Fraud?"].strip().lower()
                if label not in ("yes", "no"):
                    raise ValueError(f"Invalid fraud label: {label}")
            except (ValueError, KeyError, InvalidOperation) as exc:
                raise ValueError(
                    f"Invalid CSV record at data row {rows + 1}: {exc}"
                ) from exc

            rows += 1
            fraud += int(label == "yes")
            cards.add((user, card))
            earliest = stamp if earliest is None else min(earliest, stamp)
            latest = stamp if latest is None else max(latest, stamp)

    if not rows:
        raise ValueError("No transaction records found")

    return {
        "status": "PASS",
        "rows_scanned": rows,
        "fraud_rows": fraud,
        "fraud_rate": fraud / rows,
        "unique_user_cards": len(cards),
        "earliest": earliest.isoformat(),
        "latest": latest.isoformat(),
        "partial_scan": bool(limit),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit must be nonnegative")

    print(json.dumps(
        validate(args.csv_path, args.limit),
        indent=2,
        sort_keys=True
    ))


if __name__ == "__main__":
    main()
