#!/usr/bin/env python3
"""Frozen-model assessment of DotHash membership approximation."""

import csv
import gzip
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from evaluate_membership_impact import (
    load_contracts,
    exact_score,
    membership_adjustment,
    evaluate_ranking,
)

DIMENSIONS = (512, 2048, 8192)
MODES = ("binary", "continuous")
MODELS = ("A0", "A1-Full")
BATCH = 50000


def records(root):
    paths = [
        root / "features_v2/validation.csv.gz",
        root / "membership_overlay_2018_v1/validation.csv.gz",
        root / "dothash_overlay_2018_seed11_v1.csv.gz",
    ]

    with (
        gzip.open(paths[0], "rt", newline="") as fa,
        gzip.open(paths[1], "rt", newline="") as fb,
        gzip.open(paths[2], "rt", newline="") as fc,
    ):
        readers = [
            csv.DictReader(fa),
            csv.DictReader(fb),
            csv.DictReader(fc),
        ]

        for index, triple in enumerate(
            itertools.zip_longest(*readers)
        ):
            assert all(r is not None for r in triple)
            feature, bloom, dot = triple

            for field in ("user", "card"):
                assert (
                    feature[field]
                    == bloom[field]
                    == dot[field]
                ), (index, field)

            assert int(dot["row_index"]) == index
            assert (
                int(feature["merchant_seen"])
                == int(bloom["exact_membership"])
                == int(dot["exact_membership"])
            )

            assert (
                int(dot["history_cardinality"])
                == int(bloom["history_cardinality"])
            )

            yield feature, dot


def main(root, out):
    contracts, references = load_contracts(root)

    fields = list(dict.fromkeys(
        f
        for model in MODELS
        for f in contracts[model]["features"]
    ))

    column = {name: i for i, name in enumerate(fields)}

    names = ["Exact"] + [
        f"DotHash-{d}-{mode}"
        for d in DIMENSIONS
        for mode in MODES
    ]

    parts = {
        (model, name): []
        for model in MODELS
        for name in names
    }
    labels = []
    errors = Counter()
    total = 0

    iterator = iter(records(root))

    while True:
        batch = list(itertools.islice(iterator, BATCH))
        if not batch:
            break

        feature_rows = [item[0] for item in batch]
        dot_rows = [item[1] for item in batch]

        raw = np.asarray([
            [float(row[f]) for f in fields]
            for row in feature_rows
        ], dtype=np.float64)

        y = np.asarray([
            int(row["fraud"])
            for row in feature_rows
        ], dtype=np.int8)

        exact = np.asarray([
            int(row["merchant_seen"])
            for row in feature_rows
        ], dtype=np.int8)

        assert np.isfinite(raw).all()

        estimates = {}
        variants = {"Exact": exact}

        for d in DIMENSIONS:
            values = np.asarray([
                float(row[f"dothash_{d}"])
                for row in dot_rows
            ], dtype=np.float64)

            assert np.isfinite(values).all()

            binary = (values >= 0.5).astype(np.int8)
            continuous = np.clip(values, 0.0, 1.0)

            estimates[d] = values
            variants[f"DotHash-{d}-binary"] = binary
            variants[f"DotHash-{d}-continuous"] = continuous

            mismatch = binary != exact
            errors[f"{d}_total"] += int(mismatch.sum())
            errors[f"{d}_fraud"] += int(y[mismatch].sum())
            errors[f"{d}_fp"] += int(
                ((exact == 0) & (binary == 1)).sum()
            )
            errors[f"{d}_fn"] += int(
                ((exact == 1) & (binary == 0)).sum()
            )

        for model in MODELS:
            contract = contracts[model]
            indices = [
                column[f] for f in contract["features"]
            ]

            reference_scores = exact_score(
                raw[:, indices], contract
            )

            parts[(model, "Exact")].append(reference_scores)

            for name in names[1:]:
                altered = variants[name]
                adjustment = membership_adjustment(
                    exact, altered, contract
                )
                parts[(model, name)].append(
                    reference_scores + adjustment
                )

        labels.append(y)
        total += len(y)

        if total // 500000 != (
            (total - len(y)) // 500000
        ):
            print(f"SCORED_ROWS={total}", flush=True)

    y = np.concatenate(labels)

    assert total == 1721615
    assert int(y.sum()) == 2491

    expected_errors = {
        512: (9054, 338546, 493),
        2048: (2413, 137993, 125),
        8192: (120, 5260, 9),
    }

    for d, (fp, fn, fraud) in expected_errors.items():
        assert errors[f"{d}_fp"] == fp
        assert errors[f"{d}_fn"] == fn
        assert errors[f"{d}_fraud"] == fraud

    print("=== RANKING EVALUATION ===", flush=True)

    results = {}
    rankings = {}

    for model in MODELS:
        results[model] = {}

        for name in names:
            scores = np.concatenate(parts[(model, name)])
            result, rank = evaluate_ranking(y, scores)

            results[model][name] = result
            rankings[(model, name)] = rank

        exact_result = results[model]["Exact"]
        frozen = references[model]

        assert abs(
            exact_result["average_precision"]
            - frozen["average_precision"]
        ) < 1e-7

        assert (
            exact_result["budgets"]["0.01"]["true_positives"]
            == frozen["budget_0.01"]["true_positives"]
        )

        print(
            f"EXACT_REPRODUCTION_{model}=PASS",
            flush=True
        )

    comparison = {}

    for model in MODELS:
        comparison[model] = {}
        baseline = results[model]["Exact"]

        for name in names[1:]:
            current = results[model][name]

            budget_changes = {}

            for fraction in (0.001, 0.005, 0.01):
                key = str(fraction)
                k = baseline["budgets"][key]["alerts"]

                old = set(
                    rankings[(model, "Exact")][:k].tolist()
                )
                new = set(
                    rankings[(model, name)][:k].tolist()
                )

                budget_changes[key] = {
                    "tp_delta": (
                        current["budgets"][key]["true_positives"]
                        - baseline["budgets"][key]["true_positives"]
                    ),
                    "alerts_entering": len(new - old),
                    "alerts_leaving": len(old - new),
                }

            comparison[model][name] = {
                "ap_delta": (
                    current["average_precision"]
                    - baseline["average_precision"]
                ),
                "relative_ap_change_pct": 100.0 * (
                    current["average_precision"]
                    / baseline["average_precision"] - 1.0
                ),
                "budget_changes": budget_changes,
            }

    out.mkdir(parents=True, exist_ok=False)

    summary = {
        "status": "PASS",
        "milestone": "M2.2D3",
        "validation_rows": total,
        "validation_fraud": int(y.sum()),
        "seed": 11,
        "dimensions": list(DIMENSIONS),
        "membership_errors": dict(errors),
        "results": results,
        "comparisons": comparison,
        "exact_reproduction": True,
        "frozen_coefficients": True,
        "retraining": False,
        "test_accessed": False,
        "continuous_feature_policy": (
            "clip(DotHash estimate, 0, 1); "
            "exploratory numerical substitution"
        ),
    }

    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )

    print("=== DOTHASH FRAUD IMPACT SUMMARY ===")

    for model in MODELS:
        for name in names:
            r = results[model][name]
            tp = r["budgets"]["0.01"]["true_positives"]

            if name == "Exact":
                delta = 0.0
            else:
                delta = comparison[model][name][
                    "relative_ap_change_pct"
                ]

            print(
                f"MODEL={model} METHOD={name} "
                f"AP={r['average_precision']:.9f} "
                f"AP_CHANGE_PCT={delta:+.4f} "
                f"TP_AT_1PCT={tp}"
            )

    print("FRAUD_M2_2D3_EVALUATION_STATUS=PASS")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
