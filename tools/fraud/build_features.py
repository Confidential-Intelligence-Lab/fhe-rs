#!/usr/bin/env python3
"""Chronological historical features for IBM TabFormer."""

import collections
import csv
import gzip
import hashlib
import io
import itertools
import json
import math
import sys
import tarfile
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

COLUMNS = [
    "institution", "user", "card", "year",
    "fraud", "amount_asinh", "amount_delta",
    "merchant_seen", "mcc_rate", "online",
    "history_log_count", "gap_log_hours"
]

SPLITS = {
    "train": lambda y: y <= 2017,
    "validation": lambda y: y == 2018,
    "test": lambda y: y == 2019,
    "supplementary_holdout": lambda y: y == 2020,
}


def institution(user, seed):
    value = f"fraud-institution-v1:{seed}:{user}"
    digest = hashlib.sha256(value.encode()).digest()
    return int.from_bytes(digest[:8], "big") % 4


def timestamp(row):
    return datetime(
        int(row["Year"]), int(row["Month"]),
        int(row["Day"]),
        *map(int, row["Time"].split(":"))
    )


def amount_value(row):
    return float(
        row["Amount"].replace("$", "").replace(",", "")
    )


def split_for(year):
    for name, condition in SPLITS.items():
        if condition(year):
            return name
    raise ValueError(f"Unexpected year: {year}")


class History:
    def __init__(self):
        self.count = 0
        self.amount_sum = 0.0
        self.merchants = set()
        self.mcc = collections.Counter()
        self.last_time = None

    def features(self, row, stamp):
        amount = amount_value(row)
        merchant = row["Merchant Name"].strip()
        mcc = row["MCC"].strip()

        if self.count:
            mean = self.amount_sum / self.count
        else:
            mean = 0.0

        if self.last_time is None:
            gap = 0.0
        else:
            gap = (stamp - self.last_time).total_seconds() / 3600
            if gap < 0:
                raise ValueError("Temporal inversion")

        return {
            "amount_asinh": math.asinh(amount / 100.0),
            "amount_delta": math.asinh(
                (amount - mean) / 100.0
            ),
            "merchant_seen": int(merchant in self.merchants),
            "mcc_rate": (
                self.mcc[mcc] / self.count
                if self.count else 0.0
            ),
            "online": int(
                row["Use Chip"].strip()
                == "Online Transaction"
            ),
            "history_log_count": math.log1p(self.count),
            "gap_log_hours": math.log1p(gap),
        }

    def update(self, row, stamp):
        self.count += 1
        self.amount_sum += amount_value(row)
        self.merchants.add(row["Merchant Name"].strip())
        self.mcc[row["MCC"].strip()] += 1
        self.last_time = stamp


def record_key(row):
    return (
        row["User"], row["Card"],
        row["Year"], row["Month"],
        row["Day"], row["Time"]
    )


def build(archive_path, manifest, output):
    expected = manifest["splits"]
    seed = manifest["partition_policy"]["assignment_seed"]

    counts = collections.Counter()
    positives = collections.Counter()
    total = 0
    equal_timestamp_groups = 0
    max_group_size = 0
    previous_card = None
    history = None
    completed_cards = set()

    with ExitStack() as stack:
        outputs = {}
        for split in SPLITS:
            path = output / f"{split}.csv.gz"
            handle = stack.enter_context(
                gzip.open(path, "wt", newline="",
                          compresslevel=1)
            )
            writer = csv.DictWriter(
                handle, fieldnames=COLUMNS
            )
            writer.writeheader()
            outputs[split] = writer

        tar = stack.enter_context(
            tarfile.open(archive_path, "r:gz")
        )
        member = manifest["dataset"]["archive_member"]
        binary = tar.extractfile(member)
        if binary is None:
            raise ValueError("Missing CSV member")

        text = stack.enter_context(
            io.TextIOWrapper(
                binary, encoding="utf-8-sig", newline=""
            )
        )
        reader = csv.DictReader(text)

        for _, group in itertools.groupby(reader, record_key):
            rows = list(group)
            first = rows[0]

            card_key = (
                int(first["User"]), int(first["Card"])
            )
            stamp = timestamp(first)

            if card_key != previous_card:
                if card_key in completed_cards:
                    raise ValueError("Card history reopened")
                if previous_card is not None:
                    completed_cards.add(previous_card)
                previous_card = card_key
                history = History()

            if len(rows) > 1:
                equal_timestamp_groups += 1
            max_group_size = max(max_group_size, len(rows))

            # Compute all features before updating history.
            pending = []
            for row in rows:
                year = int(row["Year"])
                split = split_for(year)

                label = row["Is Fraud?"].strip().lower()
                if label not in ("yes", "no"):
                    raise ValueError("Invalid fraud label")

                positive = int(label == "yes")
                features = history.features(row, stamp)

                output_row = {
                    "institution": institution(
                        card_key[0], seed
                    ),
                    "user": card_key[0],
                    "card": card_key[1],
                    "year": year,
                    "fraud": positive,
                    **features,
                }

                pending.append((split, output_row))
                counts[split] += 1
                positives[split] += positive
                total += 1

            for split, row in pending:
                outputs[split].writerow(row)

            for row in rows:
                history.update(row, stamp)

            if total and total % 5_000_000 < len(rows):
                print(
                    f"FEATURE_ROWS={total}", flush=True
                )

    for split in SPLITS:
        assert counts[split] == \
            expected[split]["transactions"], split
        assert positives[split] == \
            expected[split]["fraud_transactions"], split

    assert total == sum(counts.values())

    return {
        "status": "PASS",
        "protocol_version":
            manifest["protocol_version"],
        "transactions": total,
        "counts": dict(counts),
        "fraud": dict(positives),
        "timestamp_groups_with_multiple_records":
            equal_timestamp_groups,
        "maximum_timestamp_group_size": max_group_size,
        "features": COLUMNS[5:],
        "same_timestamp_policy":
            "Features use only strictly earlier timestamps",
        "labels_used_for_features": False,
        "history_scope": "Individual user/card",
    }


def main():
    archive = Path(sys.argv[1])
    manifest_path = Path(sys.argv[2])
    output = Path(sys.argv[3])

    manifest = json.loads(manifest_path.read_text())
    output.mkdir(parents=True, exist_ok=False)

    report = build(archive, manifest, output)
    (output / "feature_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True)
        + "\n"
    )

    print("=== FEATURE REPORT ===")
    print(json.dumps(report, indent=2, sort_keys=True))
    print("FRAUD_M1_2_EXTRACTION_STATUS=PASS")


if __name__ == "__main__":
    main()
