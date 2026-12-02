#!/usr/bin/env python3
"""Characterize historical card behavior independently of models."""

import collections
import csv
import datetime as dt
import io
import itertools
import json
import math
import sys
import tarfile
from pathlib import Path

MEMBER = "card_transaction.v1.csv"


def quantiles(values):
    a = sorted(values)
    if not a:
        return {}

    def q(p):
        index = (len(a) - 1) * p
        lo = int(index)
        hi = min(lo + 1, len(a) - 1)
        fraction = index - lo
        return a[lo] * (1 - fraction) + a[hi] * fraction

    return {
        "count": len(a),
        "mean": sum(a) / len(a),
        "min": a[0],
        "p50": q(0.50),
        "p90": q(0.90),
        "p99": q(0.99),
        "max": a[-1],
    }


def stamp(row):
    return dt.datetime(
        int(row["Year"]),
        int(row["Month"]),
        int(row["Day"]),
        *map(int, row["Time"].split(":"))
    )


def characterize(archive):
    card_records = []
    novelty = collections.Counter()
    velocity = collections.Counter()
    total = 0
    fraud = 0

    with tarfile.open(archive, "r:gz") as tar:
        binary = tar.extractfile(MEMBER)
        if binary is None:
            raise ValueError("Missing dataset CSV")

        with io.TextIOWrapper(
            binary, encoding="utf-8-sig", newline=""
        ) as stream:
            reader = csv.DictReader(stream)

            def card_key(row):
                return int(row["User"]), int(row["Card"])

            for key, card_rows in itertools.groupby(
                reader, card_key
            ):
                history_merchants = set()
                history_mcc = set()
                recent = collections.deque()
                count = 0
                positives = 0

                def timestamp_key(row):
                    return stamp(row)

                for moment, time_rows in itertools.groupby(
                    card_rows, timestamp_key
                ):
                    rows = [
                        r for r in time_rows
                        if int(r["Year"]) <= 2017
                    ]

                    if not rows:
                        continue

                    cutoff_7d = moment - dt.timedelta(days=7)
                    cutoff_24h = moment - dt.timedelta(hours=24)

                    while recent and recent[0] < cutoff_7d:
                        recent.popleft()

                    n7 = len(recent)
                    n24 = sum(
                        t >= cutoff_24h for t in recent
                    )

                    # All same-timestamp records read prior history.
                    for row in rows:
                        label = (
                            row["Is Fraud?"].strip().lower()
                            == "yes"
                        )
                        merchant = row["Merchant Name"].strip()
                        mcc = row["MCC"].strip()

                        merchant_new = (
                            merchant not in history_merchants
                        )
                        mcc_new = mcc not in history_mcc

                        novelty[
                            ("merchant_new", label, merchant_new)
                        ] += 1
                        novelty[
                            ("mcc_new", label, mcc_new)
                        ] += 1

                        for name, value in [
                            ("24h", n24),
                            ("7d", n7),
                        ]:
                            bucket = (
                                "0" if value == 0
                                else "1" if value == 1
                                else "2-4" if value < 5
                                else "5-19" if value < 20
                                else "20+"
                            )
                            velocity[(name, bucket, label)] += 1

                        count += 1
                        total += 1
                        positives += int(label)
                        fraud += int(label)

                    # Update history after computing the group.
                    for row in rows:
                        history_merchants.add(
                            row["Merchant Name"].strip()
                        )
                        history_mcc.add(row["MCC"].strip())
                        recent.append(moment)

                    if total and total % 5_000_000 < len(rows):
                        print(
                            f"CHARACTERIZED_ROWS={total}",
                            flush=True
                        )

                if count:
                    card_records.append({
                        "transactions": count,
                        "fraud": positives,
                        "distinct_merchants":
                            len(history_merchants),
                        "distinct_mcc":
                            len(history_mcc),
                    })

    result = {
        "status": "PASS",
        "scope": "training_only_1991_2017",
        "transactions": total,
        "fraud": fraud,
        "cards": len(card_records),
        "distributions": {
            name: quantiles([r[name] for r in card_records])
            for name in [
                "transactions",
                "fraud",
                "distinct_merchants",
                "distinct_mcc",
            ]
        },
        "cards_with_fraud": sum(
            r["fraud"] > 0 for r in card_records
        ),
        "novelty": {
            name: {
                label: {
                    "new": novelty[(name, positive, True)],
                    "seen": novelty[(name, positive, False)],
                }
                for label, positive in [
                    ("fraud", True),
                    ("legitimate", False),
                ]
            }
            for name in ["merchant_new", "mcc_new"]
        },
        "velocity": {
            window: {
                bucket: {
                    "fraud": velocity[
                        (window, bucket, True)
                    ],
                    "legitimate": velocity[
                        (window, bucket, False)
                    ],
                }
                for bucket in [
                    "0", "1", "2-4", "5-19", "20+"
                ]
            }
            for window in ["24h", "7d"]
        },
        "storage_projection": {
            "description": (
                "Illustrative raw key/coordinate payloads only; "
                "excludes container, indexing, metadata, "
                "serialization and cryptographic overhead."
            ),
            "exact_merchant_ids_bytes_per_card": {
                "mean": sum(
                    r["distinct_merchants"] * 8
                    for r in card_records
                ) / len(card_records)
            },
            "sketch_bytes_per_card": {
                str(d): d * 4
                for d in [512, 2048, 8192]
            },
        },
    }

    assert total == 20604847
    assert fraud == 25179

    return result


def main():
    archive = Path(sys.argv[1])
    out = Path(sys.argv[2])

    result = characterize(archive)

    out.write_text(
        json.dumps(result, indent=2, sort_keys=True)
        + "\n"
    )

    print("=== CHARACTERIZATION SUMMARY ===")
    print(json.dumps(result, indent=2, sort_keys=True))
    print("FRAUD_M1_4C_CHARACTERIZATION_STATUS=PASS")


if __name__ == "__main__":
    main()
