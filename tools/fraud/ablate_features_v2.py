#!/usr/bin/env python3
"""Controlled streaming feature ablation for fraud detection."""

import csv
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score

BASE = [
    "amount_asinh", "amount_delta",
    "merchant_seen", "mcc_rate", "online",
    "history_log_count", "gap_log_hours"
]

VELOCITY = [
    "velocity_24h_log", "velocity_7d_log"
]

NOVELTY = [
    "merchant_seen_7d", "merchant_seen_30d",
    "mcc_seen_7d", "mcc_seen_30d"
]

SPENDING = [
    "amount_std_asinh", "amount_z_asinh"
]

ALL = BASE + VELOCITY + NOVELTY + SPENDING

GROUPS = {
    "A1-V": BASE + VELOCITY,
    "A1-N": BASE + NOVELTY,
    "A1-S": BASE + SPENDING,
    "A1-Full": ALL,
}

SCALES = {
    "amount_asinh": 6.0,
    "amount_delta": 6.0,
    "merchant_seen": 1.0,
    "mcc_rate": 1.0,
    "online": 1.0,
    "history_log_count": 12.0,
    "gap_log_hours": 12.0,
    "velocity_24h_log": 6.0,
    "velocity_7d_log": 6.0,
    "merchant_seen_7d": 1.0,
    "merchant_seen_30d": 1.0,
    "mcc_seen_7d": 1.0,
    "mcc_seen_30d": 1.0,
    "amount_std_asinh": 6.0,
    "amount_z_asinh": 6.0,
}

BATCH = 50000
SEED = 2027
POSITIVE_WEIGHT = 25.0

INDEX = {
    feature: i for i, feature in enumerate(ALL)
}


def batches(path):
    with gzip.open(path, "rt", newline="") as stream:
        reader = csv.DictReader(stream)
        assert all(f in reader.fieldnames for f in ALL)

        while True:
            rows = []
            for _, row in zip(range(BATCH), reader):
                rows.append(row)

            if not rows:
                break

            X = np.asarray(
                [[float(r[f]) for f in ALL] for r in rows],
                dtype=np.float64
            )
            y = np.asarray(
                [int(r["fraud"]) for r in rows],
                dtype=np.int8
            )

            assert np.isfinite(X).all()
            assert np.isin(y, [0, 1]).all()

            yield X, y


def transformed(X, features):
    indices = [INDEX[f] for f in features]
    scales = np.asarray(
        [SCALES[f] for f in features],
        dtype=np.float64
    )
    return np.clip(X[:, indices] / scales, -1, 1)


def model():
    return SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=1e-5,
        learning_rate="constant",
        eta0=0.002,
        average=True,
        random_state=SEED,
        fit_intercept=True,
    )


def evaluate(y, scores):
    assert len(y) == len(scores)
    assert np.isfinite(scores).all()

    positives = int(y.sum())
    result = {
        "transactions": int(len(y)),
        "fraud": positives,
        "average_precision": float(
            average_precision_score(y, scores)
        ),
    }

    order = np.argsort(-scores, kind="stable")

    for fraction in [0.001, 0.005, 0.01]:
        k = max(1, int(len(y) * fraction))
        tp = int(y[order[:k]].sum())
        result[f"budget_{fraction:g}"] = {
            "alerts": k,
            "true_positives": tp,
            "false_positives": k - tp,
            "precision": tp / k,
            "recall": tp / positives,
        }

    return result


def main(root, output):
    manifest_path = root / "experiment_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha = hashlib.sha256(
        manifest_bytes
    ).hexdigest()

    assert manifest_sha == (
        "e8b1832358e5d05e4b193c26d951bd4fb14de62bf0b9dcc"
        "96a6de4028a7d2b1c"
    )

    manifest = json.loads(manifest_bytes)
    feature_root = root / "features_v2"

    report = json.loads(
        (feature_root / "feature_report.json").read_text()
    )
    assert report["status"] == "PASS"
    assert set(report["features"]) == set(ALL)

    models = {name: model() for name in GROUPS}
    classes = np.array([0, 1], dtype=np.int8)

    rows_seen = 0
    fraud_seen = 0
    start = time.perf_counter()

    print("=== TRAIN FOUR A1 MODELS ===", flush=True)

    for batch_number, (X, y) in enumerate(
        batches(feature_root / "train.csv.gz"), 1
    ):
        weights = np.where(
            y == 1, POSITIVE_WEIGHT, 1.0
        )

        rng = np.random.default_rng(SEED + batch_number)
        order = rng.permutation(len(y))

        X = X[order]
        y = y[order]
        weights = weights[order]

        for name, features in GROUPS.items():
            models[name].partial_fit(
                transformed(X, features),
                y,
                classes=classes,
                sample_weight=weights,
            )

        rows_seen += len(y)
        fraud_seen += int(y.sum())

        if batch_number % 100 == 0:
            print(
                f"TRAIN_ROWS={rows_seen}",
                flush=True
            )

    training_seconds = time.perf_counter() - start

    assert rows_seen == \
        manifest["splits"]["train"]["transactions"]
    assert fraud_seen == \
        manifest["splits"]["train"]["fraud_transactions"]

    print("=== VALIDATE ON 2018 ===", flush=True)

    labels = []
    scores = {name: [] for name in GROUPS}

    validation_start = time.perf_counter()

    for X, y in batches(
        feature_root / "validation.csv.gz"
    ):
        labels.append(y)

        for name, features in GROUPS.items():
            values = models[name].decision_function(
                transformed(X, features)
            )
            scores[name].append(values)

    y = np.concatenate(labels)

    assert len(y) == \
        manifest["splits"]["validation"]["transactions"]
    assert int(y.sum()) == \
        manifest["splits"]["validation"]["fraud_transactions"]

    results = {
        name: evaluate(y, np.concatenate(parts))
        for name, parts in scores.items()
    }

    baseline = json.loads(
        (root / "baseline_a_v1/validation_metrics.json")
        .read_text()
    )

    results["A0"] = baseline["validation"]["pooled"]

    winner = max(
        GROUPS,
        key=lambda name: results[name]["average_precision"]
    )

    output.mkdir(parents=True, exist_ok=False)

    coefficients = {}
    for name, fitted in models.items():
        coefficients[name] = {
            "features": GROUPS[name],
            "scales": [SCALES[f] for f in GROUPS[name]],
            "weights": fitted.coef_[0].tolist(),
            "bias": float(fitted.intercept_[0]),
        }

    summary = {
        "status": "PASS",
        "manifest_sha256": manifest_sha,
        "training_rows": rows_seen,
        "training_fraud": fraud_seen,
        "training_seconds": training_seconds,
        "validation_seconds":
            time.perf_counter() - validation_start,
        "results": results,
        "best_enhanced_model_by_ap": winner,
        "comparison_model": "A0",
        "model_selection_partition": "2018",
        "test_set_accessed": False,
        "selection_provisional": True,
    }

    (output / "models.json").write_text(
        json.dumps(coefficients, indent=2, sort_keys=True)
        + "\n"
    )

    (output / "validation_metrics.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True)
        + "\n"
    )

    print("=== VALIDATION COMPARISON ===")

    for name in ["A0", "A1-V", "A1-N",
                 "A1-S", "A1-Full"]:
        m = results[name]
        b = m["budget_0.01"]

        print(
            f"MODEL={name} "
            f"AP={m['average_precision']:.8f} "
            f"TP_AT_1PCT={b['true_positives']} "
            f"RECALL_AT_1PCT={b['recall']:.6f}"
        )

    print("BEST_ENHANCED_MODEL=" + winner)
    print(f"TRAINING_SECONDS={training_seconds:.3f}")
    print("FRAUD_M1_5B_TRAIN_STATUS=PASS")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
