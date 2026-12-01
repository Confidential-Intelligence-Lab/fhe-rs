#!/usr/bin/env python3
"""Streaming exact-feature fraud baseline (configuration A)."""

import csv
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score

FEATURES = [
    "amount_asinh", "amount_delta",
    "merchant_seen", "mcc_rate", "online",
    "history_log_count", "gap_log_hours"
]

# Fixed public transformations, suitable for CKKS replication.
SCALES = np.array([6, 6, 1, 1, 1, 12, 12],
                  dtype=np.float64)
BATCH = 50000
SEED = 2027
POSITIVE_WEIGHT = 25.0


def transform(rows):
    raw = np.array(
        [[float(r[f]) for f in FEATURES] for r in rows],
        dtype=np.float64
    )
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite features")

    X = np.clip(raw / SCALES, -1.0, 1.0)
    y = np.array(
        [int(r["fraud"]) for r in rows],
        dtype=np.int8
    )
    inst = np.array(
        [int(r["institution"]) for r in rows],
        dtype=np.int8
    )
    assert np.isin(y, [0, 1]).all()
    assert ((inst >= 0) & (inst < 4)).all()
    return X, y, inst


def batches(path):
    with gzip.open(path, "rt", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = []
        for row in reader:
            rows.append(row)
            if len(rows) == BATCH:
                yield transform(rows)
                rows = []
        if rows:
            yield transform(rows)


def make_model():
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


def metrics(y, scores):
    assert len(y) == len(scores)
    assert np.isfinite(scores).all()

    result = {
        "transactions": int(len(y)),
        "fraud": int(y.sum()),
    }
    if not y.any():
        result["average_precision"] = None
        return result

    result["average_precision"] = float(
        average_precision_score(y, scores)
    )

    order = np.argsort(-scores, kind="stable")
    for fraction in [0.001, 0.005, 0.01]:
        k = max(1, int(len(y) * fraction))
        selected = y[order[:k]]
        tp = int(selected.sum())
        fp = k - tp

        key = f"budget_{fraction:g}"
        result[key] = {
            "alerts": k,
            "true_positives": tp,
            "false_positives": fp,
            "precision": tp / k,
            "recall": tp / int(y.sum()),
        }
    return result


def main(root, output):
    manifest_path = root / "experiment_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)

    assert manifest["protocol_version"] == "fraud-sketch-v1"
    assert hashlib.sha256(manifest_bytes).hexdigest() == (
        "e8b1832358e5d05e4b193c26d951bd4fb14de62bf0b9dcc"
        "96a6de4028a7d2b1c"
    )

    feature_root = root / "features_v1"
    report = json.loads(
        (feature_root / "feature_report.json").read_text()
    )
    assert report["status"] == "PASS"
    assert report["features"] == FEATURES

    models = {str(i): make_model() for i in range(4)}
    models["pooled"] = make_model()

    counts = {key: 0 for key in models}
    positives = {key: 0 for key in models}
    classes = np.array([0, 1], dtype=np.int8)

    print("=== TRAINING ===", flush=True)
    start = time.perf_counter()

    for batch_number, (X, y, inst) in enumerate(
        batches(feature_root / "train.csv.gz"), 1
    ):
        weights = np.where(
            y == 1, POSITIVE_WEIGHT, 1.0
        )
        # Shuffle only within each streaming batch.
        rng = np.random.default_rng(SEED + batch_number)
        order = rng.permutation(len(y))

        X, y, inst, weights = (
            X[order], y[order], inst[order], weights[order]
        )

        models["pooled"].partial_fit(
            X, y, classes=classes, sample_weight=weights
        )
        counts["pooled"] += len(y)
        positives["pooled"] += int(y.sum())

        for i in range(4):
            mask = inst == i
            if not mask.any():
                continue
            models[str(i)].partial_fit(
                X[mask], y[mask],
                classes=classes,
                sample_weight=weights[mask]
            )
            counts[str(i)] += int(mask.sum())
            positives[str(i)] += int(y[mask].sum())

        if batch_number % 100 == 0:
            print(
                f"TRAIN_ROWS={counts['pooled']}",
                flush=True
            )

    train_seconds = time.perf_counter() - start
    assert counts["pooled"] == \
        manifest["splits"]["train"]["transactions"]
    assert positives["pooled"] == \
        manifest["splits"]["train"]["fraud_transactions"]
    assert sum(counts[str(i)] for i in range(4)) == \
        counts["pooled"]

    print("=== VALIDATION 2018 ===", flush=True)
    y_parts, inst_parts = [], []
    pooled_parts, local_parts = [], []
    validation_start = time.perf_counter()

    for X, y, inst in batches(
        feature_root / "validation.csv.gz"
    ):
        pooled = models["pooled"].decision_function(X)
        local = np.empty(len(y), dtype=np.float64)

        for i in range(4):
            mask = inst == i
            if mask.any():
                local[mask] = models[str(i)].decision_function(
                    X[mask]
                )

        y_parts.append(y)
        inst_parts.append(inst)
        pooled_parts.append(pooled)
        local_parts.append(local)

    y = np.concatenate(y_parts)
    inst = np.concatenate(inst_parts)
    pooled_scores = np.concatenate(pooled_parts)
    local_scores = np.concatenate(local_parts)

    assert len(y) == \
        manifest["splits"]["validation"]["transactions"]
    assert int(y.sum()) == \
        manifest["splits"]["validation"]["fraud_transactions"]

    results = {
        "configuration": "A",
        "execution": "cleartext",
        "representation": "exact_features",
        "feature_names": FEATURES,
        "feature_scales": SCALES.tolist(),
        "feature_transform": "clip(raw/scale,-1,1)",
        "positive_class_weight": POSITIVE_WEIGHT,
        "training_seed": SEED,
        "training_seconds": train_seconds,
        "validation_seconds":
            time.perf_counter() - validation_start,
        "manifest_sha256":
            hashlib.sha256(manifest_bytes).hexdigest(),
        "sklearn_version": sklearn.__version__,
        "train_counts": counts,
        "train_positives": positives,
        "validation": {
            "pooled": metrics(y, pooled_scores),
            "local": metrics(y, local_scores),
            "by_institution": {},
        },
        "note": (
            "One-pass streaming SGD baseline. "
            "Model selection and calibration pending. "
            "Test set not accessed."
        ),
    }

    for i in range(4):
        mask = inst == i
        results["validation"]["by_institution"][str(i)] = {
            "pooled": metrics(y[mask], pooled_scores[mask]),
            "local": metrics(y[mask], local_scores[mask]),
        }

    output.mkdir(parents=True, exist_ok=False)

    coefficients = {}
    for name, model in models.items():
        assert np.isfinite(model.coef_).all()
        assert np.isfinite(model.intercept_).all()

        coefficients[name] = {
            "weights": model.coef_[0].tolist(),
            "bias": float(model.intercept_[0]),
            "training_rows": counts[name],
            "training_fraud": positives[name],
        }

    (output / "models.json").write_text(
        json.dumps(coefficients, indent=2, sort_keys=True)
        + "\n"
    )
    (output / "validation_metrics.json").write_text(
        json.dumps(results, indent=2, sort_keys=True)
        + "\n"
    )

    print("=== VALIDATION SUMMARY ===")
    print("POOLED_AP=" +
          str(results["validation"]["pooled"]["average_precision"]))
    print("LOCAL_AP=" +
          str(results["validation"]["local"]["average_precision"]))

    for i in range(4):
        entry = results["validation"]["by_institution"][str(i)]
        print(
            f"INSTITUTION_{i}_AP"
            f" POOLED={entry['pooled']['average_precision']:.6f}"
            f" LOCAL={entry['local']['average_precision']:.6f}"
        )

    print(f"TRAINING_SECONDS={train_seconds:.3f}")
    print("FRAUD_M1_3C_TRAIN_STATUS=PASS")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
