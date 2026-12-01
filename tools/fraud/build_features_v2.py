#!/usr/bin/env python3
"""Leakage-controlled enhanced fraud features."""

import collections
import csv
import gzip
import io
import itertools
import json
import math
import sys
import tarfile
from contextlib import ExitStack
from datetime import datetime, timedelta
from pathlib import Path

from build_features import (
    History, COLUMNS, SPLITS, institution,
    timestamp, record_key, split_for, amount_value
)

EXTRA = [
    "velocity_24h_log",
    "velocity_7d_log",
    "merchant_seen_7d",
    "merchant_seen_30d",
    "mcc_seen_7d",
    "mcc_seen_30d",
    "amount_std_asinh",
    "amount_z_asinh",
]

FIELDS = COLUMNS + EXTRA


class Recent:
    def __init__(self):
        self.day = collections.deque()
        self.week = collections.deque()
        self.month = collections.deque()
        self.week_merchants = collections.Counter()
        self.month_merchants = collections.Counter()
        self.week_mcc = collections.Counter()
        self.month_mcc = collections.Counter()

    @staticmethod
    def remove(queue, cutoff, merchant_counts=None,
               mcc_counts=None):
        while queue and queue[0][0] <= cutoff:
            _, merchant, mcc = queue.popleft()
            if merchant_counts is not None:
                merchant_counts[merchant] -= 1
                if merchant_counts[merchant] == 0:
                    del merchant_counts[merchant]
                mcc_counts[mcc] -= 1
                if mcc_counts[mcc] == 0:
                    del mcc_counts[mcc]

    def expire(self, now):
        self.remove(self.day, now - timedelta(hours=24))
        self.remove(
            self.week, now - timedelta(days=7),
            self.week_merchants, self.week_mcc
        )
        self.remove(
            self.month, now - timedelta(days=30),
            self.month_merchants, self.month_mcc
        )

    def features(self, row):
        merchant = row["Merchant Name"].strip()
        mcc = row["MCC"].strip()
        return {
            "velocity_24h_log": math.log1p(len(self.day)),
            "velocity_7d_log": math.log1p(len(self.week)),
            "merchant_seen_7d":
                int(self.week_merchants[merchant] > 0),
            "merchant_seen_30d":
                int(self.month_merchants[merchant] > 0),
            "mcc_seen_7d":
                int(self.week_mcc[mcc] > 0),
            "mcc_seen_30d":
                int(self.month_mcc[mcc] > 0),
        }

    def update(self, row, now):
        merchant = row["Merchant Name"].strip()
        mcc = row["MCC"].strip()
        entry = (now, merchant, mcc)

        self.day.append(entry)
        self.week.append(entry)
        self.month.append(entry)

        self.week_merchants[merchant] += 1
        self.month_merchants[merchant] += 1
        self.week_mcc[mcc] += 1
        self.month_mcc[mcc] += 1


class EnhancedHistory(History):
    def __init__(self):
        super().__init__()
        self.m2 = 0.0
        self.recent = Recent()

    def features(self, row, now):
        self.recent.expire(now)
        result = super().features(row, now)

        amount = amount_value(row)
        mean = (
            self.amount_sum / self.count
            if self.count else 0.0
        )

        std = math.sqrt(
            max(self.m2, 0.0) / (self.count - 1)
        ) if self.count > 1 else 0.0

        result.update(self.recent.features(row))
        result["amount_std_asinh"] = math.asinh(std / 100.0)
        result["amount_z_asinh"] = math.asinh(
            (amount - mean) / max(std, 10.0)
        )

        return result

    def update(self, row, now):
        amount = amount_value(row)

        old_count = self.count
        old_mean = (
            self.amount_sum / old_count
            if old_count else 0.0
        )
        new_mean = old_mean + (
            amount - old_mean
        ) / (old_count + 1)

        self.m2 += (
            (amount - old_mean) * (amount - new_mean)
        )

        super().update(row, now)
        self.recent.update(row, now)


def generate(rows, seed):
    previous_card = None
    history = None
    completed = set()

    for _, group in itertools.groupby(rows, record_key):
        group = list(group)
        first = group[0]
        card = (int(first["User"]), int(first["Card"]))
        now = timestamp(first)

        if card != previous_card:
            if card in completed:
                raise ValueError("Card history reopened")
            if previous_card is not None:
                completed.add(previous_card)
            previous_card = card
            history = EnhancedHistory()

        pending = []

        # Same-timestamp records read identical prior history.
        for row in group:
            label = row["Is Fraud?"].strip().lower()
            if label not in ("yes", "no"):
                raise ValueError("Invalid fraud label")

            result = {
                "institution": institution(card[0], seed),
                "user": card[0],
                "card": card[1],
                "year": int(row["Year"]),
                "fraud": int(label == "yes"),
                **history.features(row, now),
            }
            pending.append((split_for(int(row["Year"])), result))

        # Update only after every member has been evaluated.
        for row in group:
            history.update(row, now)

        yield from pending


def self_test():
    def row(day, time, merchant, mcc):
        return {
            "User": "0", "Card": "0", "Year": "2017",
            "Month": "1", "Day": str(day), "Time": time,
            "Amount": "$20.00", "Use Chip": "Chip Transaction",
            "Merchant Name": merchant, "MCC": mcc,
            "Is Fraud?": "No",
        }

    rows = [
        row(1, "08:00", "A", "1000"),
        row(1, "08:00", "A", "1000"),
        row(1, "09:00", "A", "1000"),
        row(10, "09:00", "A", "1000"),
    ]

    output = [v for _, v in generate(rows, 2027)]

    assert len(output) == 4
    assert output[0]["merchant_seen"] == 0
    assert output[1]["merchant_seen"] == 0
    assert output[0]["velocity_24h_log"] == 0
    assert output[1]["velocity_24h_log"] == 0

    assert output[2]["merchant_seen"] == 1
    assert output[2]["merchant_seen_7d"] == 1
    assert output[2]["velocity_24h_log"] == math.log1p(2)

    assert output[3]["merchant_seen"] == 1
    assert output[3]["merchant_seen_7d"] == 0
    assert output[3]["merchant_seen_30d"] == 1
    assert output[3]["velocity_7d_log"] == 0

    print("FRAUD_M1_5A_SYNTHETIC_TEST=PASS")


def main(root, output):
    manifest = json.loads(
        (root / "experiment_manifest.json").read_text()
    )
    seed = manifest["partition_policy"]["assignment_seed"]
    archive_path = (
        root / "TabFormer/data/credit_card/transactions.tgz"
    )

    counts = collections.Counter()
    positives = collections.Counter()

    output.mkdir(parents=True, exist_ok=False)

    with ExitStack() as stack:
        writers = {}

        for split in SPLITS:
            handle = stack.enter_context(
                gzip.open(
                    output / f"{split}.csv.gz",
                    "wt", newline="", compresslevel=1
                )
            )
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writers[split] = writer

        archive = stack.enter_context(
            tarfile.open(archive_path, "r:gz")
        )
        binary = archive.extractfile(
            manifest["dataset"]["archive_member"]
        )
        if binary is None:
            raise ValueError("Missing CSV member")

        text = stack.enter_context(
            io.TextIOWrapper(
                binary, encoding="utf-8-sig", newline=""
            )
        )

        for split, row in generate(csv.DictReader(text), seed):
            writers[split].writerow(row)
            counts[split] += 1
            positives[split] += row["fraud"]

            total = sum(counts.values())
            if total % 5_000_000 == 0:
                print(f"FEATURE_ROWS={total}", flush=True)

    for split, reference in manifest["splits"].items():
        assert counts[split] == reference["transactions"]
        assert positives[split] == reference["fraud_transactions"]

    report = {
        "status": "PASS",
        "version": "features-v2",
        "features": FIELDS[5:],
        "counts": dict(counts),
        "fraud": dict(positives),
        "timestamp_policy": "strictly earlier history",
        "test_partition_used_for_training": False,
    }

    (output / "feature_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )

    print("FRAUD_M1_5A_EXTRACTION_STATUS=PASS")


if __name__ == "__main__":
    self_test()
    if len(sys.argv) == 3:
        main(Path(sys.argv[1]), Path(sys.argv[2]))
