#!/usr/bin/env python3
"""Replay merchant membership on the frozen 2018 validation stream.

All same-timestamp queries are evaluated before history updates.
No model retraining and no test-set label evaluation.
"""

import collections
import csv
import gzip
import hashlib
import io
import itertools
import json
import sys
import tarfile
import time
from contextlib import ExitStack
from pathlib import Path

from bloom_membership import Bloom

BPI = (8, 12)

COLUMNS = [
    "institution", "user", "card", "year", "fraud",
    "exact_membership", "bloom_8", "bloom_12",
    "history_cardinality",
]


def card_key(row):
    return int(row["User"]), int(row["Card"])


def time_key(row):
    return (
        int(row["Year"]), int(row["Month"]),
        int(row["Day"]), row["Time"]
    )


class MembershipState:
    def __init__(self):
        self.exact = set()
        self.filters = None
        self.capacity = 0
        self.rebuilds = 0
        self.insertions = 0

    def initialize(self):
        assert self.filters is None
        self.rebuild(max(8, len(self.exact)))

    def rebuild(self, minimum):
        capacity = max(8, self.capacity)
        while capacity < minimum:
            capacity *= 2

        self.capacity = capacity
        self.filters = {
            bpi: Bloom(capacity, bpi)
            for bpi in BPI
        }

        for merchant in self.exact:
            for bf in self.filters.values():
                bf.add(merchant)

        self.rebuilds += 1

    def query(self, merchant):
        if self.filters is None:
            self.initialize()

        truth = int(merchant in self.exact)
        approximate = {
            bpi: int(self.filters[bpi].contains(merchant))
            for bpi in BPI
        }

        # No false negatives are permitted for inserted items.
        for bpi in BPI:
            if truth and not approximate[bpi]:
                raise AssertionError(
                    f"Bloom false negative: {bpi}"
                )

        return truth, approximate

    def add(self, merchant):
        if merchant in self.exact:
            return

        self.exact.add(merchant)
        self.insertions += 1

        if self.filters is None:
            return

        if len(self.exact) > self.capacity:
            self.rebuild(len(self.exact))
        else:
            for bf in self.filters.values():
                bf.add(merchant)

    def bytes(self, bpi):
        if self.filters is None:
            return 0
        return len(self.filters[bpi].bits)


def synthetic_test():
    state = MembershipState()
    state.add("A")

    assert state.query("A")[0] == 1
    assert state.query("B")[0] == 0

    for i in range(40):
        state.add(f"M{i}")

    assert state.rebuilds >= 2
    for merchant in state.exact:
        exact, approximate = state.query(merchant)
        assert exact == 1
        assert all(approximate.values())

    # Snapshot isolation: two simultaneous queries see
    # unchanged history until the group is updated.
    before = [
        state.query("NEW")[0],
        state.query("NEW")[0],
    ]
    assert before == [0, 0]
    state.add("NEW")
    assert state.query("NEW")[0] == 1

    print("FRAUD_M2_2B_SYNTHETIC_STATUS=PASS")


def main(root, destination):
    manifest_path = root / "experiment_manifest.json"
    manifest_bytes = manifest_path.read_bytes()

    expected_sha = (
        "e8b1832358e5d05e4b193c26d951bd4fb14de62"
        "bf0b9dcc96a6de4028a7d2b1c"
    )
    assert hashlib.sha256(manifest_bytes).hexdigest() == expected_sha

    manifest = json.loads(manifest_bytes)
    archive_path = (
        root / "TabFormer/data/credit_card/transactions.tgz"
    )

    destination.mkdir(parents=True, exist_ok=False)
    output_path = destination / "validation.csv.gz"

    counts = collections.Counter()
    years = collections.Counter()
    errors = collections.Counter()
    rebuilds = 0
    peak_bytes = {8: 0, 12: 0}
    allocated_bytes_sum = {8: 0, 12: 0}
    history_cardinality_sum = 0
    started = time.perf_counter()

    with ExitStack() as stack:
        archive = stack.enter_context(
            tarfile.open(archive_path, "r:gz")
        )
        binary = archive.extractfile(
            manifest["dataset"]["archive_member"]
        )
        assert binary is not None

        raw = stack.enter_context(
            io.TextIOWrapper(
                binary, encoding="utf-8-sig", newline=""
            )
        )

        existing = stack.enter_context(
            gzip.open(
                root / "features_v2/validation.csv.gz",
                "rt", newline=""
            )
        )
        reference = iter(csv.DictReader(existing))

        output = stack.enter_context(
            gzip.open(
                output_path, "xt", newline="",
                compresslevel=1
            )
        )
        writer = csv.DictWriter(
            output, fieldnames=COLUMNS
        )
        writer.writeheader()

        reader = csv.DictReader(raw)

        for card, card_rows in itertools.groupby(
            reader, card_key
        ):
            state = MembershipState()

            for stamp, group in itertools.groupby(
                card_rows, time_key
            ):
                year = stamp[0]
                rows = list(group)

                if year > 2018:
                    continue

                if year < 2018:
                    for row in rows:
                        state.add(
                            row["Merchant Name"].strip()
                        )
                    years["training_rows"] += len(rows)
                    continue

                # Evaluate all rows at this timestamp before
                # inserting any of their merchants.
                pending = []

                for row in rows:
                    merchant = row["Merchant Name"].strip()
                    truth, approximate = state.query(merchant)

                    label = int(
                        row["Is Fraud?"].strip().lower() == "yes"
                    )

                    existing_row = next(reference)

                    identity = (
                        int(existing_row["user"]),
                        int(existing_row["card"]),
                        int(existing_row["year"]),
                        int(existing_row["fraud"]),
                    )
                    actual = (
                        card[0], card[1], year, label
                    )
                    assert identity == actual, (
                        "Validation row alignment failure",
                        identity, actual
                    )

                    assert int(
                        existing_row["merchant_seen"]
                    ) == truth, (
                        "Historical membership mismatch",
                        card, stamp, merchant
                    )

                    assert int(existing_row["institution"]) in (
                        0, 1, 2, 3
                    )

                    result = {
                        "institution":
                            int(existing_row["institution"]),
                        "user": card[0],
                        "card": card[1],
                        "year": year,
                        "fraud": label,
                        "exact_membership": truth,
                        "bloom_8": approximate[8],
                        "bloom_12": approximate[12],
                        "history_cardinality": len(state.exact),
                    }

                    pending.append(result)
                    counts["validation_rows"] += 1
                    counts["validation_fraud"] += label
                    history_cardinality_sum += len(state.exact)

                    for bpi in BPI:
                        if not truth and approximate[bpi]:
                            errors[f"false_positive_{bpi}"] += 1
                            errors[
                                f"fraud_false_positive_{bpi}"
                            ] += label
                        size = state.bytes(bpi)
                        allocated_bytes_sum[bpi] += size
                        peak_bytes[bpi] = max(
                            peak_bytes[bpi], size
                        )

                for result in pending:
                    writer.writerow(result)

                for row in rows:
                    state.add(
                        row["Merchant Name"].strip()
                    )

                if (
                    counts["validation_rows"] >= 500_000
                    and counts["validation_rows"] % 500_000
                        < len(rows)
                ):
                    print(
                        "VALIDATION_OVERLAY_ROWS="
                        f"{counts['validation_rows']}",
                        flush=True
                    )

            rebuilds += state.rebuilds

        assert next(reference, None) is None

    expected = manifest["splits"]["validation"]
    assert counts["validation_rows"] == expected["transactions"]
    assert counts["validation_fraud"] == \
        expected["fraud_transactions"]
    assert years["training_rows"] == \
        manifest["splits"]["train"]["transactions"]

    n = counts["validation_rows"]

    report = {
        "status": "PASS",
        "manifest_sha256":
            hashlib.sha256(manifest_bytes).hexdigest(),
        "validation_rows": n,
        "validation_fraud": counts["validation_fraud"],
        "warmup_training_rows": years["training_rows"],
        "mean_history_cardinality":
            history_cardinality_sum / n,
        "errors": dict(errors),
        "bloom_parameters": {
            "bits_per_capacity_item": list(BPI),
            "hash_count": 7,
            "capacity_policy": "doubling",
            "minimum_capacity": 8,
            "rebuilds_including_initialization": rebuilds,
        },
        "mean_allocated_bytes": {
            str(bpi): allocated_bytes_sum[bpi] / n
            for bpi in BPI
        },
        "max_per_card_allocated_bytes": {
            str(bpi): peak_bytes[bpi] for bpi in BPI
        },
        "elapsed_seconds": time.perf_counter() - started,
        "same_timestamp_isolation": True,
        "frozen_feature_alignment": "verified per row",
        "test_labels_evaluated": False,
        "note": (
            "Full validation overlay. Bloom capacity grows "
            "geometrically; sizes are not directly comparable "
            "to exact-sized snapshot Bloom representations."
        ),
    }

    (destination / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )

    print("=== VALIDATION OVERLAY SUMMARY ===")
    print(f"VALIDATION_ROWS={n}")
    print(
        "VALIDATION_FRAUD="
        f"{counts['validation_fraud']}"
    )
    print(
        "BLOOM_8_FALSE_POSITIVES="
        f"{errors['false_positive_8']}"
    )
    print(
        "BLOOM_12_FALSE_POSITIVES="
        f"{errors['false_positive_12']}"
    )
    print(
        "BLOOM_8_FRAUD_FALSE_POSITIVES="
        f"{errors['fraud_false_positive_8']}"
    )
    print(
        "BLOOM_12_FRAUD_FALSE_POSITIVES="
        f"{errors['fraud_false_positive_12']}"
    )
    print(
        "MEAN_BLOOM_8_BYTES="
        f"{report['mean_allocated_bytes']['8']:.2f}"
    )
    print(
        "MEAN_BLOOM_12_BYTES="
        f"{report['mean_allocated_bytes']['12']:.2f}"
    )
    print("FRAUD_M2_2B_OVERLAY_STATUS=PASS")


if __name__ == "__main__":
    synthetic_test()
    if len(sys.argv) == 3:
        main(Path(sys.argv[1]), Path(sys.argv[2]))
