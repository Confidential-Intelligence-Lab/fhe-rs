#!/usr/bin/env python3
"""Audit temporal ordering and simulated institutions."""

import collections
import csv
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path


def institution(user, seed):
    value = f"fraud-institution-v1:{seed}:{user}"
    digest = hashlib.sha256(value.encode()).digest()
    return int.from_bytes(digest[:8], "big") % 4


def split_name(year):
    if year <= 2017:
        return "train"
    if year == 2018:
        return "validation"
    if year == 2019:
        return "test"
    if year == 2020:
        return "supplementary_holdout"
    raise ValueError(f"Unexpected year: {year}")


def audit(archive_path, manifest):
    seed = manifest["partition_policy"]["assignment_seed"]

    transactions = collections.Counter()
    fraud = collections.Counter()
    inst_transactions = collections.Counter()
    inst_fraud = collections.Counter()

    users_by_inst = collections.defaultdict(set)
    cards_by_inst = collections.defaultdict(set)

    last_timestamp = {}
    previous_card = None
    closed_cards = set()

    temporal_inversions = 0
    equal_timestamps = 0
    reopened_card_runs = 0
    inversion_examples = []
    reopened_examples = []

    total = 0

    with tarfile.open(archive_path, "r:gz") as tar:
        stream = tar.extractfile(
            manifest["dataset"]["archive_member"]
        )
        if stream is None:
            raise ValueError("Missing CSV member")

        with io.TextIOWrapper(
            stream, encoding="utf-8-sig", newline=""
        ) as text:
            reader = csv.DictReader(text)

            for row in reader:
                total += 1

                user = int(row["User"])
                card = int(row["Card"])
                key = (user, card)

                year = int(row["Year"])
                month = int(row["Month"])
                day = int(row["Day"])

                hour, minute = map(
                    int, row["Time"].strip().split(":")
                )

                stamp = (year, month, day, hour, minute)

                if key in last_timestamp:
                    prior = last_timestamp[key]

                    if stamp < prior:
                        temporal_inversions += 1

                        if len(inversion_examples) < 5:
                            inversion_examples.append({
                                "row": total,
                                "user": user,
                                "card": card,
                                "previous": prior,
                                "current": stamp,
                            })

                    elif stamp == prior:
                        equal_timestamps += 1

                last_timestamp[key] = stamp

                if key != previous_card:
                    if previous_card is not None:
                        closed_cards.add(previous_card)

                    if key in closed_cards:
                        reopened_card_runs += 1

                        if len(reopened_examples) < 5:
                            reopened_examples.append({
                                "row": total,
                                "user": user,
                                "card": card,
                            })

                    previous_card = key

                split = split_name(year)
                inst = institution(user, seed)
                positive = (
                    row["Is Fraud?"].strip().lower()
                    == "yes"
                )

                transactions[split] += 1
                inst_transactions[(split, inst)] += 1

                users_by_inst[inst].add(user)
                cards_by_inst[inst].add(key)

                if positive:
                    fraud[split] += 1
                    inst_fraud[(split, inst)] += 1

                if total % 5_000_000 == 0:
                    print(
                        f"AUDITED_ROWS={total}",
                        flush=True
                    )

    expected = manifest["splits"]

    for split, reference in expected.items():
        assert transactions[split] == \
            reference["transactions"], split

        assert fraud[split] == \
            reference["fraud_transactions"], split

    assert total == sum(
        entry["transactions"]
        for entry in expected.values()
    )

    actual_user_counts = {
        str(i): len(users_by_inst[i])
        for i in range(4)
    }

    expected_user_counts = manifest[
        "partition_policy"
    ]["sample_user_counts"]

    assert actual_user_counts == expected_user_counts, (
        "Actual user identifiers differ from "
        "the manifest's expected mapping"
    )

    institutions = {}

    for i in range(4):
        name = str(i)

        institutions[name] = {
            "users": len(users_by_inst[i]),
            "cards": len(cards_by_inst[i]),
            "splits": {},
        }

        for split in expected:
            n = inst_transactions[(split, i)]
            f = inst_fraud[(split, i)]

            institutions[name]["splits"][split] = {
                "transactions": n,
                "fraud": f,
                "fraud_prevalence": f / n if n else None,
            }

    return {
        "status": "PASS",
        "records_audited": total,
        "distinct_card_histories": len(last_timestamp),
        "temporal_inversions": temporal_inversions,
        "equal_timestamps": equal_timestamps,
        "reopened_card_runs": reopened_card_runs,
        "inversion_examples": inversion_examples,
        "reopened_examples": reopened_examples,
        "institutions": institutions,
        "chronological_processing_safe": (
            temporal_inversions == 0
        ),
        "contiguous_card_processing_safe": (
            reopened_card_runs == 0
        ),
        "note": (
            "Audits input ordering and partition balance. "
            "Equal timestamps require a defined tie policy."
        ),
    }


def main():
    archive = Path(sys.argv[1])
    manifest_path = Path(sys.argv[2])
    output = Path(sys.argv[3])

    manifest = json.loads(manifest_path.read_text())

    result = audit(archive, manifest)

    output.write_text(
        json.dumps(result, indent=2, sort_keys=True)
        + "\n"
    )

    print("=== HISTORY AUDIT RESULTS ===")
    print(json.dumps(result, indent=2, sort_keys=True))

    print("FRAUD_M1_1_AUDIT_STATUS=PASS")


if __name__ == "__main__":
    main()
