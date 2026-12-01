#!/usr/bin/env python3
"""Characterize IBM TabFormer without extracting its CSV."""

import argparse
import collections
import csv
import datetime
import hashlib
import io
import json
import math
import tarfile
from pathlib import Path

REQUIRED = [
    "User", "Card", "Year", "Month", "Day",
    "Time", "Amount", "Use Chip", "Merchant Name",
    "MCC", "Is Fraud?"
]

MEMBER = "card_transaction.v1.csv"


def profile(path):
    digest = hashlib.file_digest(
        path.open("rb"), "sha256"
    ).hexdigest()

    total = 0
    fraud = 0
    users = set()
    cards = set()
    merchants = set()
    mccs = set()
    years = collections.Counter()
    fraud_years = collections.Counter()
    modes = collections.Counter()
    earliest = None
    latest = None
    amount_total = 0.0
    fraud_amount_total = 0.0

    with tarfile.open(path, "r:gz") as archive:
        member = archive.getmember(MEMBER)
        stream = archive.extractfile(member)
        if stream is None:
            raise ValueError("CSV member unavailable")

        with io.TextIOWrapper(
            stream, encoding="utf-8-sig", newline=""
        ) as text:
            reader = csv.DictReader(text)

            missing = [
                c for c in REQUIRED
                if c not in (reader.fieldnames or [])
            ]
            if missing:
                raise ValueError(f"Missing fields: {missing}")

            print("DATASET_COLUMNS=" +
                  json.dumps(reader.fieldnames), flush=True)

            for row in reader:
                total += 1
                try:
                    user = int(row["User"])
                    card = int(row["Card"])
                    year = int(row["Year"])
                    month = int(row["Month"])
                    day = int(row["Day"])
                    date = datetime.date(year, month, day)

                    clock = row["Time"].strip()
                    hour, minute = map(int, clock.split(":"))
                    if not (0 <= hour < 24 and 0 <= minute < 60):
                        raise ValueError("Invalid time")

                    amount = float(
                        row["Amount"].replace("$", "")
                        .replace(",", "")
                    )
                    if not math.isfinite(amount):
                        raise ValueError("Nonfinite amount")

                    label = row["Is Fraud?"].strip().lower()
                    if label not in ("yes", "no"):
                        raise ValueError("Invalid fraud label")

                    merchant = row["Merchant Name"].strip()
                    mcc = row["MCC"].strip()
                    if not merchant or not mcc:
                        raise ValueError("Missing merchant or MCC")

                except (ValueError, TypeError, AttributeError) as e:
                    raise ValueError(
                        f"Invalid record {total}: {e}"
                    ) from e

                timestamp = (date.toordinal(), hour, minute)
                earliest = (
                    timestamp if earliest is None
                    else min(earliest, timestamp)
                )
                latest = (
                    timestamp if latest is None
                    else max(latest, timestamp)
                )

                users.add(user)
                cards.add((user, card))
                merchants.add(merchant)
                mccs.add(mcc)
                years[year] += 1
                modes[row["Use Chip"].strip()] += 1
                amount_total += amount

                if label == "yes":
                    fraud += 1
                    fraud_years[year] += 1
                    fraud_amount_total += amount

                if total % 5_000_000 == 0:
                    print(
                        f"ROWS_PROCESSED={total}",
                        flush=True
                    )

    if total == 0:
        raise ValueError("Empty dataset")

    def format_time(value):
        ordinal, hour, minute = value
        return (
            datetime.date.fromordinal(ordinal).isoformat()
            + f"T{hour:02d}:{minute:02d}:00"
        )

    return {
        "status": "PASS",
        "source": "IBM/TabFormer",
        "archive_sha256": digest,
        "archive_member": MEMBER,
        "transactions": total,
        "fraud_transactions": fraud,
        "fraud_prevalence": fraud / total,
        "unique_users": len(users),
        "unique_user_cards": len(cards),
        "unique_merchants": len(merchants),
        "unique_mccs": len(mccs),
        "earliest_timestamp": format_time(earliest),
        "latest_timestamp": format_time(latest),
        "transactions_by_year": dict(sorted(years.items())),
        "fraud_by_year": dict(sorted(fraud_years.items())),
        "transaction_modes": dict(sorted(modes.items())),
        "amount_sum": amount_total,
        "fraud_amount_sum": fraud_amount_total,
        "note": "Full-dataset descriptive statistics; "
                "no train/test split applied."
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    result = profile(args.archive)

    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8"
    )

    print("=== DATASET CHARACTERIZATION ===")
    print(json.dumps(result, indent=2, sort_keys=True))
    print("FRAUD_M0_3_PROFILE_STATUS=PASS")


if __name__ == "__main__":
    main()
