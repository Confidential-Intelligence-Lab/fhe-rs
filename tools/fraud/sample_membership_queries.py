#!/usr/bin/env python3
"""Sample real IBM merchant-membership queries with prior histories."""

import collections
import csv
import gzip
import io
import itertools
import json
import sys
import tarfile
from pathlib import Path

STRIDES = {
    "fraud_new": 8,
    "fraud_seen": 8,
    "legitimate_new": 500,
    "legitimate_seen": 10000,
}


def card_key(row):
    return int(row["User"]), int(row["Card"])


def time_key(row):
    return (
        int(row["Year"]),
        int(row["Month"]),
        int(row["Day"]),
        row["Time"],
    )


def main(root, output, report_path):
    archive_path = (
        root / "TabFormer/data/credit_card/transactions.tgz"
    )

    manifest = json.loads(
        (root / "experiment_manifest.json").read_text()
    )

    observed = collections.Counter()
    sampled = collections.Counter()
    total = 0
    fraud_total = 0

    with tarfile.open(archive_path, "r:gz") as archive:
        binary = archive.extractfile(
            manifest["dataset"]["archive_member"]
        )
        if binary is None:
            raise ValueError("Missing transaction CSV")

        with io.TextIOWrapper(
            binary, encoding="utf-8-sig", newline=""
        ) as text, gzip.open(
            output, "wt", encoding="utf-8", compresslevel=1
        ) as destination:

            reader = csv.DictReader(text)

            for card, card_rows in itertools.groupby(
                reader, card_key
            ):
                history = set()

                for _, group in itertools.groupby(
                    card_rows, time_key
                ):
                    rows = list(group)

                    # Training partition only.
                    rows = [
                        row for row in rows
                        if int(row["Year"]) <= 2017
                    ]

                    if not rows:
                        continue

                    pending = []

                    # Evaluate before same-timestamp updates.
                    for row in rows:
                        merchant = row["Merchant Name"].strip()
                        label = row["Is Fraud?"].strip().lower()

                        if label not in ("yes", "no"):
                            raise ValueError("Invalid fraud label")

                        positive = label == "yes"
                        present = merchant in history

                        name = (
                            ("fraud" if positive else "legitimate")
                            + ("_seen" if present else "_new")
                        )

                        observed[name] += 1
                        total += 1
                        fraud_total += int(positive)

                        if observed[name] % STRIDES[name] == 0:
                            pending.append({
                                "stratum": name,
                                "user": card[0],
                                "card": card[1],
                                "year": int(row["Year"]),
                                "merchant": merchant,
                                "fraud": int(positive),
                                "exact_membership": int(present),
                                "history_cardinality": len(history),
                                "history_merchants": sorted(history),
                            })

                            sampled[name] += 1

                    for record in pending:
                        destination.write(
                            json.dumps(
                                record,
                                separators=(",", ":"),
                                sort_keys=True
                            ) + "\n"
                        )

                    for row in rows:
                        history.add(
                            row["Merchant Name"].strip()
                        )

                    if total and total % 5_000_000 < len(rows):
                        print(
                            f"QUERY_SOURCE_ROWS={total}",
                            flush=True
                        )

    expected = manifest["splits"]["train"]
    assert total == expected["transactions"]
    assert fraud_total == expected["fraud_transactions"]

    assert sum(sampled.values()) > 0
    assert all(sampled[name] > 0 for name in STRIDES)

    report = {
        "status": "PASS",
        "scope": "1991-2017 training only",
        "source_transactions": total,
        "source_fraud": fraud_total,
        "sampling": "deterministic periodic within stratum",
        "strides": STRIDES,
        "observed_counts": dict(observed),
        "sample_counts": dict(sampled),
        "sample_total": sum(sampled.values()),
        "same_timestamp_policy":
            "Queries see strictly earlier history",
        "note":
            "Stratified diagnostic sample, not a "
            "representative prevalence estimate."
    }

    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )

    print("=== QUERY SAMPLE REPORT ===")
    print(json.dumps(report, indent=2, sort_keys=True))
    print("FRAUD_M2_1B1_SAMPLING_STATUS=PASS")


if __name__ == "__main__":
    main(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        Path(sys.argv[3])
    )
