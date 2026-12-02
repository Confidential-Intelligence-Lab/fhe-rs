#!/usr/bin/env python3
"""Measure Bloom membership error propagation into frozen classifiers."""

import collections
import csv
import gzip
import hashlib
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

BATCH = 50000
BUDGETS = (0.001, 0.005, 0.01)
VARIANTS = ("Exact", "Bloom-8", "Bloom-12")
MODELS = ("A0", "A1-Full")


def load_contracts(root):
    a0_models = json.loads(
        (root / "baseline_a_v1/models.json").read_text()
    )
    a0_meta = json.loads(
        (root / "baseline_a_v1/validation_metrics.json")
        .read_text()
    )
    a1_models = json.loads(
        (root / "ablation_a1_v1/models.json").read_text()
    )
    a1_meta = json.loads(
        (root / "ablation_a1_v1/validation_metrics.json")
        .read_text()
    )

    a0 = {
        "features": a0_meta["feature_names"],
        "scales": a0_meta["feature_scales"],
        "weights": a0_models["pooled"]["weights"],
        "bias": a0_models["pooled"]["bias"],
    }
    a1 = a1_models["A1-Full"]

    contracts = {"A0": a0, "A1-Full": a1}

    for name, contract in contracts.items():
        features = contract["features"]
        n = len(features)

        assert len(contract["scales"]) == n
        assert len(contract["weights"]) == n
        assert "merchant_seen" in features
        assert len(features) == (7 if name == "A0" else 15)

        for key in ("scales", "weights"):
            assert all(
                math.isfinite(float(value))
                for value in contract[key]
            )

        assert all(
            float(value) > 0
            for value in contract["scales"]
        )

        assert math.isfinite(float(contract["bias"]))

    references = {
        "A0": a0_meta["validation"]["pooled"],
        "A1-Full": a1_meta["results"]["A1-Full"],
    }

    return contracts, references


def exact_score(raw, contract):
    scales = np.asarray(
        contract["scales"], dtype=np.float64
    )
    weights = np.asarray(
        contract["weights"], dtype=np.float64
    )

    normalized = np.clip(raw / scales, -1.0, 1.0)

    return normalized @ weights + float(contract["bias"])


def membership_adjustment(exact, approximate, contract):
    index = contract["features"].index("merchant_seen")
    scale = float(contract["scales"][index])
    weight = float(contract["weights"][index])

    exact_normalized = np.clip(
        exact.astype(np.float64) / scale, -1.0, 1.0
    )
    approximate_normalized = np.clip(
        approximate.astype(np.float64) / scale, -1.0, 1.0
    )

    return weight * (
        approximate_normalized - exact_normalized
    )


def synthetic_test():
    contract = {
        "features": ["amount_asinh", "merchant_seen"],
        "scales": [6.0, 1.0],
        "weights": [2.0, -3.0],
        "bias": 0.5,
    }

    raw = np.array([
        [3.0, 0.0],
        [3.0, 1.0],
    ])

    exact = np.array([0, 1], dtype=np.int8)
    bloom = np.array([1, 1], dtype=np.int8)

    original = exact_score(raw, contract)
    corrected = original + membership_adjustment(
        exact, bloom, contract
    )

    changed = raw.copy()
    changed[:, 1] = bloom
    direct = exact_score(changed, contract)

    assert np.allclose(corrected, direct, rtol=0, atol=1e-12)
    assert np.isclose(corrected[0] - original[0], -3.0)
    assert np.isclose(corrected[1], original[1])

    print("FRAUD_M2_2C_SYNTHETIC_STATUS=PASS")


def batches(root, fields):
    feature_path = (
        root / "features_v2/validation.csv.gz"
    )
    overlay_path = (
        root /
        "membership_overlay_2018_v1/validation.csv.gz"
    )

    with gzip.open(
        feature_path, "rt", newline=""
    ) as features_file, gzip.open(
        overlay_path, "rt", newline=""
    ) as overlay_file:

        features = csv.DictReader(features_file)
        overlay = csv.DictReader(overlay_file)

        assert all(
            field in features.fieldnames
            for field in fields
        )

        paired = itertools.zip_longest(
            features, overlay, fillvalue=None
        )

        while True:
            pairs = list(itertools.islice(paired, BATCH))
            if not pairs:
                break

            raw = np.empty(
                (len(pairs), len(fields)),
                dtype=np.float64
            )
            labels = np.empty(len(pairs), dtype=np.int8)
            exact = np.empty(len(pairs), dtype=np.int8)
            bloom8 = np.empty(len(pairs), dtype=np.int8)
            bloom12 = np.empty(len(pairs), dtype=np.int8)

            for i, (feature, membership) in enumerate(pairs):
                if feature is None or membership is None:
                    raise AssertionError(
                        "Feature/overlay row count mismatch"
                    )

                for key in (
                    "institution", "user",
                    "card", "year", "fraud"
                ):
                    assert feature[key] == membership[key], (
                        "Row alignment mismatch", key, i
                    )

                truth = int(feature["merchant_seen"])
                assert truth == int(
                    membership["exact_membership"]
                )

                labels[i] = int(feature["fraud"])
                exact[i] = truth
                bloom8[i] = int(membership["bloom_8"])
                bloom12[i] = int(membership["bloom_12"])

                if truth:
                    assert bloom8[i] == 1
                    assert bloom12[i] == 1

                raw[i] = [
                    float(feature[field])
                    for field in fields
                ]

            assert np.isfinite(raw).all()

            yield raw, labels, exact, bloom8, bloom12


def evaluate_ranking(y, scores):
    n = len(y)
    positive = int(y.sum())

    assert n == 1721615
    assert positive == 2491
    assert np.isfinite(scores).all()

    ranking = np.argsort(-scores, kind="stable")

    result = {
        "average_precision": float(
            average_precision_score(y, scores)
        ),
        "budgets": {},
    }

    for fraction in BUDGETS:
        k = max(1, int(n * fraction))
        selected = ranking[:k]
        tp = int(y[selected].sum())

        result["budgets"][str(fraction)] = {
            "alerts": k,
            "true_positives": tp,
            "false_positives": k - tp,
            "precision": tp / k,
            "recall": tp / positive,
        }

    return result, ranking


def main(root, output):
    manifest_bytes = (
        root / "experiment_manifest.json"
    ).read_bytes()

    expected_manifest = (
        "e8b1832358e5d05e4b193c26d951bd4fb14de62"
        "bf0b9dcc96a6de4028a7d2b1c"
    )
    assert hashlib.sha256(
        manifest_bytes
    ).hexdigest() == expected_manifest

    contracts, references = load_contracts(root)

    fields = list(
        dict.fromkeys(
            feature
            for name in MODELS
            for feature in contracts[name]["features"]
        )
    )
    indices = {
        field: i for i, field in enumerate(fields)
    }

    score_parts = {
        (name, variant): []
        for name in MODELS
        for variant in VARIANTS
    }

    label_parts = []
    membership_stats = collections.Counter()
    rows = 0
    started = time.perf_counter()

    print("=== SCORE FROZEN MODELS ===", flush=True)

    for raw, y, exact, bloom8, bloom12 in batches(
        root, fields
    ):
        label_parts.append(y)

        approximate = {
            "Exact": exact,
            "Bloom-8": bloom8,
            "Bloom-12": bloom12,
        }

        for variant in ("Bloom-8", "Bloom-12"):
            changed = approximate[variant] != exact

            membership_stats[
                f"{variant}_changed"
            ] += int(changed.sum())

            membership_stats[
                f"{variant}_fraud_changed"
            ] += int(y[changed].sum())

        for name in MODELS:
            contract = contracts[name]
            columns = [
                indices[field]
                for field in contract["features"]
            ]

            baseline = exact_score(
                raw[:, columns], contract
            )

            score_parts[(name, "Exact")].append(
                baseline
            )

            for variant in ("Bloom-8", "Bloom-12"):
                corrected = baseline + membership_adjustment(
                    exact,
                    approximate[variant],
                    contract
                )
                score_parts[(name, variant)].append(
                    corrected
                )

        rows += len(y)

        if rows // 500000 != (
            (rows - len(y)) // 500000
        ):
            print(
                f"CLASSIFIER_ROWS={rows}",
                flush=True
            )

    y = np.concatenate(label_parts)

    assert rows == 1721615
    assert int(y.sum()) == 2491

    assert membership_stats["Bloom-8_changed"] == 332
    assert membership_stats["Bloom-12_changed"] == 73
    assert membership_stats["Bloom-8_fraud_changed"] == 8
    assert membership_stats["Bloom-12_fraud_changed"] == 2

    scores = {
        key: np.concatenate(parts)
        for key, parts in score_parts.items()
    }

    results = {}
    rankings = {}

    for name in MODELS:
        results[name] = {}

        for variant in VARIANTS:
            result, ranking = evaluate_ranking(
                y, scores[(name, variant)]
            )

            results[name][variant] = result
            rankings[(name, variant)] = ranking

        # Reproduce the frozen exact baseline before
        # allowing any approximate comparisons.
        obtained = results[name]["Exact"]
        expected = references[name]

        assert abs(
            obtained["average_precision"]
            - expected["average_precision"]
        ) < 1e-7, (
            "Frozen AP reproduction failed",
            name,
            obtained["average_precision"],
            expected["average_precision"],
        )

        old_budget = expected["budget_0.01"]
        new_budget = obtained["budgets"]["0.01"]

        assert (
            new_budget["true_positives"]
            == old_budget["true_positives"]
        ), (
            "Frozen 1% alert-budget reproduction failed",
            name
        )

        print(
            f"EXACT_REPRODUCTION_{name}=PASS",
            flush=True
        )

    comparisons = {}

    for name in MODELS:
        comparisons[name] = {}
        reference = results[name]["Exact"]

        for variant in ("Bloom-8", "Bloom-12"):
            current = results[name][variant]
            changes = {}

            for fraction in BUDGETS:
                key = str(fraction)

                k = reference["budgets"][key]["alerts"]
                reference_ids = set(
                    rankings[(name, "Exact")][:k].tolist()
                )
                approximate_ids = set(
                    rankings[(name, variant)][:k].tolist()
                )

                changes[key] = {
                    "true_positive_delta":
                        current["budgets"][key][
                            "true_positives"
                        ] -
                        reference["budgets"][key][
                            "true_positives"
                        ],
                    "alerts_entering_top_k":
                        len(
                            approximate_ids - reference_ids
                        ),
                    "alerts_leaving_top_k":
                        len(
                            reference_ids - approximate_ids
                        ),
                }

            comparisons[name][variant] = {
                "average_precision_delta":
                    current["average_precision"]
                    - reference["average_precision"],
                "average_precision_relative_change":
                    (
                        current["average_precision"]
                        / reference["average_precision"] - 1.0
                    ),
                "alert_budget_changes": changes,
            }

    summary = {
        "status": "PASS",
        "experiment": "M2.2C",
        "validation_year": 2018,
        "validation_rows": rows,
        "validation_fraud": int(y.sum()),
        "manifest_sha256":
            hashlib.sha256(manifest_bytes).hexdigest(),
        "models": list(MODELS),
        "representations": list(VARIANTS),
        "membership_changes": dict(membership_stats),
        "results": results,
        "comparisons": comparisons,
        "exact_baseline_reproduced": True,
        "frozen_coefficients": True,
        "retraining_performed": False,
        "test_set_accessed": False,
        "runtime_seconds":
            time.perf_counter() - started,
        "limitations": [
            "Cleartext classifier evaluation",
            "Sketch membership replaces only merchant_seen",
            "No encrypted membership lookup measured",
            "Historical Bloom size based on capacity doubling",
            "No new model training or threshold selection",
        ],
    }

    output.mkdir(parents=True, exist_ok=False)

    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True)
        + "\n"
    )

    print("=== M2.2C CLASSIFIER COMPARISON ===")

    for name in MODELS:
        for variant in VARIANTS:
            m = results[name][variant]
            top = m["budgets"]["0.01"]

            print(
                f"MODEL={name} "
                f"MEMBERSHIP={variant} "
                f"AP={m['average_precision']:.9f} "
                f"TP_AT_1PCT={top['true_positives']} "
                f"RECALL_AT_1PCT={top['recall']:.8f}"
            )

        for variant in ("Bloom-8", "Bloom-12"):
            c = comparisons[name][variant]

            print(
                f"MODEL={name} "
                f"MEMBERSHIP={variant} "
                f"AP_DELTA={c['average_precision_delta']:+.9f} "
                f"RELATIVE_AP_CHANGE="
                f"{100 * c['average_precision_relative_change']:+.5f}%"
            )

            for fraction in BUDGETS:
                key = str(fraction)
                change = c["alert_budget_changes"][key]

                print(
                    f"  ALERT_BUDGET={fraction:.3%} "
                    f"TP_DELTA={change['true_positive_delta']:+d} "
                    f"ALERTS_ENTERING="
                    f"{change['alerts_entering_top_k']}"
                )

    print("FRAUD_M2_2C_EVALUATION_STATUS=PASS")


if __name__ == "__main__":
    synthetic_test()

    if len(sys.argv) == 3:
        main(
            Path(sys.argv[1]),
            Path(sys.argv[2])
        )
