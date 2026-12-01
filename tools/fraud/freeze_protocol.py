#!/usr/bin/env python3
"""Freeze the IBM fraud-sketch experimental protocol."""

import hashlib
import json
import sys
from pathlib import Path

EXPECTED_SHA256 = (
    "e9f589a0958f40d60f81b1a2e8428db86e00c057"
    "55caf44fb055827976c0efa2"
)


def institution(user_id, seed=2027):
    """Stable simulated institution assignment."""
    value = f"fraud-institution-v1:{seed}:{user_id}"
    digest = hashlib.sha256(value.encode()).digest()
    return int.from_bytes(digest[:8], "big") % 4


def build(profile):
    assert profile["status"] == "PASS"
    assert profile["archive_sha256"] == EXPECTED_SHA256

    yearly = {
        int(k): v
        for k, v in profile["transactions_by_year"].items()
    }
    fraud = {
        int(k): v
        for k, v in profile["fraud_by_year"].items()
    }

    definitions = {
        "train": (1991, 2017),
        "validation": (2018, 2018),
        "test": (2019, 2019),
        "supplementary_holdout": (2020, 2020),
    }

    splits = {}

    for name, (first, last) in definitions.items():
        years = range(first, last + 1)
        count = sum(yearly.get(y, 0) for y in years)
        positives = sum(fraud.get(y, 0) for y in years)

        splits[name] = {
            "first_year": first,
            "last_year": last,
            "transactions": count,
            "fraud_transactions": positives,
            "fraud_prevalence": (
                positives / count if count else None
            ),
        }

    assert sum(
        s["transactions"] for s in splits.values()
    ) == profile["transactions"]

    assert sum(
        s["fraud_transactions"] for s in splits.values()
    ) == profile["fraud_transactions"]

    assert splits["train"]["fraud_transactions"] > 0
    assert splits["validation"]["fraud_transactions"] > 0
    assert splits["test"]["fraud_transactions"] > 0
    assert splits["supplementary_holdout"]["fraud_transactions"] == 0

    # Test mapping determinism and basic distribution.
    mapping = [institution(user) for user in range(2000)]
    assert all(0 <= value < 4 for value in mapping)

    counts = {
        str(i): mapping.count(i)
        for i in range(4)
    }
    assert sum(counts.values()) == 2000

    return {
        "protocol_version": "fraud-sketch-v1",
        "dataset": {
            "source": "IBM/TabFormer",
            "repository_revision":
                "ebb7cd68ee1897599568107740bc452104bbbaf8",
            "archive_sha256": EXPECTED_SHA256,
            "archive_member": "card_transaction.v1.csv",
            "synthetic_data": True,
        },
        "splits": splits,
        "partition_policy": {
            "institution_count": 4,
            "assignment": "SHA256 user-id mapping",
            "assignment_seed": 2027,
            "sample_user_counts": counts,
            "note": "Simulated institutions, not actual banks",
        },
        "feature_policy": {
            "history": "strictly earlier transactions",
            "labels": "historically available confirmed labels only",
            "identity_scope": "user and card",
            "no_future_information": True,
            "no_test_set_model_selection": True,
        },
        "sketch": {
            "candidate_dimensions": [512, 2048, 8192],
            "seeds": [11, 23, 47, 89, 131],
            "initial_features": [
                "merchant_set",
                "merchant_category_set",
            ],
            "comparison": "dot_product",
        },
        "metrics": {
            "detection": [
                "average_precision",
                "precision_at_alert_budget",
                "recall_at_alert_budget",
                "false_positives_per_true_positive",
                "fraud_amount_captured_at_alert_budget",
            ],
            "approximation": [
                "sketch_estimation_error",
                "ckks_numerical_error",
                "ranking_changes",
                "alert_decision_changes",
            ],
            "systems": [
                "sketch_construction_time",
                "encryption_time",
                "evaluation_time",
                "decryption_time",
                "ciphertext_bytes",
                "evaluation_key_bytes",
                "peak_memory_bytes",
            ],
        },
        "evaluation_policy": {
            "primary_test_year": 2019,
            "validation_year": 2018,
            "supplementary_holdout_year": 2020,
            "holdout_primary_purpose":
                "false-alert and inference-throughput characterization",
            "threshold_fhe_rebenchmark":
                "reuse identical dataset, splits, sketches, "
                "models, and workloads",
        },
    }


def main():
    profile_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2])

    profile = json.loads(profile_path.read_text())
    manifest = build(profile)

    assert not output_path.exists(), (
        "Manifest already exists; refusing overwrite"
    )

    output_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )

    print(json.dumps(manifest["splits"], indent=2))
    print("INSTITUTION_COUNTS=" +
          json.dumps(
              manifest["partition_policy"]["sample_user_counts"],
              sort_keys=True
          ))
    print("MANIFEST_SHA256=" +
          hashlib.sha256(output_path.read_bytes()).hexdigest())
    print("FRAUD_M0_4_PROTOCOL_STATUS=PASS")


if __name__ == "__main__":
    main()
