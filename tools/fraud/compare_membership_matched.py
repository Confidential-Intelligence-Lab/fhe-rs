#!/usr/bin/env python3
"""Matched membership comparison: exact, Bloom, and DotHash."""

import collections
import csv
import json
import math
import sys
import time
from pathlib import Path

from bloom_membership import Bloom

STRATA = (
    "fraud_new",
    "fraud_seen",
    "legitimate_new",
    "legitimate_seen",
)

DIMENSIONS = (512, 2048, 8192)
SEEDS = (11, 23, 47, 71, 101)


def load_sample(path):
    rows = {}

    with path.open(encoding="utf-8") as stream:
        for line in stream:
            fields = line.rstrip("\n").split("\t")
            assert len(fields) == 6

            sample_id = int(fields[0])
            stratum = fields[1]
            cardinality = int(fields[2])
            truth = int(fields[3])
            query = fields[4]
            history = (
                fields[5].split(",") if fields[5] else []
            )

            assert sample_id not in rows
            assert stratum in STRATA
            assert len(history) == cardinality
            assert len(set(history)) == cardinality
            assert truth == int(query in history)

            rows[sample_id] = {
                "sample_id": sample_id,
                "stratum": stratum,
                "cardinality": cardinality,
                "truth": truth,
                "query": query,
                "history": history,
            }

    assert set(rows) == set(range(128))

    counts = collections.Counter(
        row["stratum"] for row in rows.values()
    )
    assert all(counts[s] == 32 for s in STRATA)

    return rows


def classify(truth, predicted):
    if truth == 0 and predicted == 1:
        return "FP"
    if truth == 1 and predicted == 0:
        return "FN"
    return "correct"


def add_stat(stats, record):
    stats["queries"] += 1
    stats[record["outcome"]] += 1


def aggregate(records, method, dimension=None, seed=None):
    selected = [
        r for r in records
        if r["method"] == method
        and (dimension is None or r["dimension"] == dimension)
        and (seed is None or r["seed"] == seed)
    ]

    totals = collections.Counter()
    groups = {
        s: collections.Counter() for s in STRATA
    }

    for row in selected:
        add_stat(totals, row)
        add_stat(groups[row["stratum"]], row)

    result = {
        "queries": totals["queries"],
        "false_positives": totals["FP"],
        "false_negatives": totals["FN"],
        "error_rate": (
            (totals["FP"] + totals["FN"])
            / totals["queries"]
            if totals["queries"] else None
        ),
        "strata": {},
    }

    for s in STRATA:
        g = groups[s]
        result["strata"][s] = {
            "queries": g["queries"],
            "false_positives": g["FP"],
            "false_negatives": g["FN"],
            "error_rate": (
                (g["FP"] + g["FN"]) / g["queries"]
                if g["queries"] else None
            ),
        }

    return result


def main(sample_path, dot_path, out):
    sample = load_sample(sample_path)
    records = []
    timing = {}

    print("=== MATCHED BLOOM EVALUATION ===", flush=True)

    for bpi in (8, 12):
        construction_ns = 0
        query_ns = 0

        for sid, row in sorted(sample.items()):
            start = time.perf_counter_ns()

            filt = Bloom(row["cardinality"], bpi)
            for merchant in row["history"]:
                filt.add(merchant)

            construction_ns += (
                time.perf_counter_ns() - start
            )

            start = time.perf_counter_ns()
            predicted = int(filt.contains(row["query"]))
            query_ns += time.perf_counter_ns() - start

            assert not (row["truth"] == 1 and predicted == 0)

            records.append({
                "sample_id": sid,
                "stratum": row["stratum"],
                "cardinality": row["cardinality"],
                "truth": row["truth"],
                "method": f"Bloom-{bpi}",
                "dimension": filt.size,
                "seed": "",
                "estimate": "",
                "predicted": predicted,
                "outcome": classify(row["truth"], predicted),
                "representation_bytes": len(filt.bits),
            })

        timing[f"Bloom-{bpi}"] = {
            "construction_total_ms": construction_ns / 1e6,
            "query_mean_us": query_ns / 128 / 1e3,
        }

    print("=== IMPORT DOTHASH RESULTS ===", flush=True)

    combinations = set()

    with dot_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            sid = int(row["sample_id"])
            dimension = int(row["dimension"])
            seed = int(row["seed"])
            truth = int(row["truth"])
            predicted = int(row["predicted"])
            estimate = float(row["estimate"])

            assert sid in sample
            assert dimension in DIMENSIONS
            assert seed in SEEDS

            reference = sample[sid]
            assert row["stratum"] == reference["stratum"]
            assert truth == reference["truth"]
            assert int(row["cardinality"]) == \
                reference["cardinality"]

            assert math.isfinite(estimate)
            assert predicted == int(estimate >= 0.5)
            assert int(row["sketch_bytes"]) == dimension * 8

            key = (sid, dimension, seed)
            assert key not in combinations
            combinations.add(key)

            records.append({
                "sample_id": sid,
                "stratum": reference["stratum"],
                "cardinality": reference["cardinality"],
                "truth": truth,
                "method": "DotHash",
                "dimension": dimension,
                "seed": seed,
                "estimate": estimate,
                "predicted": predicted,
                "outcome": classify(truth, predicted),
                "representation_bytes": dimension * 8,
            })

    assert len(combinations) == 128 * 3 * 5
    assert len(records) == 128 * (2 + 15)

    print("=== BUILD SUMMARY ===", flush=True)

    summary = {
        "status": "PASS",
        "query_count": 128,
        "query_population": "balanced diagnostic sample",
        "sampled_transaction_labels_used_for_selection": True,
        "test_partition_accessed": False,
        "bloom": {},
        "dothash": {},
        "timing": timing,
        "limitations": [
            "Balanced diagnostic sample, not population prevalence",
            "DotHash seeds share the same transaction histories",
            "Bloom uses canonical hashed merchant IDs from TSV",
            "Bloom and DotHash timing implementations differ",
            "Plaintext representation bytes, not ciphertext sizes",
        ],
    }

    mean_cardinality = (
        sum(r["cardinality"] for r in sample.values()) / 128
    )
    summary["mean_history_cardinality"] = mean_cardinality
    summary["mean_exact_id_bytes"] = mean_cardinality * 8

    for bpi in (8, 12):
        name = f"Bloom-{bpi}"
        result = aggregate(records, name)
        assert result["queries"] == 128

        selected = [
            r for r in records if r["method"] == name
        ]
        result["mean_representation_bytes"] = (
            sum(r["representation_bytes"] for r in selected)
            / 128
        )
        summary["bloom"][name] = result

    for dimension in DIMENSIONS:
        seed_results = {}

        for seed in SEEDS:
            result = aggregate(
                records, "DotHash", dimension, seed
            )
            assert result["queries"] == 128
            assert all(
                result["strata"][s]["queries"] == 32
                for s in STRATA
            )
            seed_results[str(seed)] = result

        pooled = aggregate(
            records, "DotHash", dimension
        )
        assert pooled["queries"] == 640

        summary["dothash"][str(dimension)] = {
            "sketch_bytes": dimension * 8,
            "mean_seed_error_rate": sum(
                item["error_rate"]
                for item in seed_results.values()
            ) / len(SEEDS),
            "pooled_diagnostic": pooled,
            "per_seed": seed_results,
        }

    out.mkdir(parents=True, exist_ok=False)

    fieldnames = [
        "sample_id", "stratum", "cardinality", "truth",
        "method", "dimension", "seed", "estimate",
        "predicted", "outcome", "representation_bytes",
    ]

    with (out / "outcomes.csv").open(
        "w", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fieldnames
        )
        writer.writeheader()
        writer.writerows(records)

    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )

    print("=== MATCHED QUERY SUMMARY ===")
    print(f"MEAN_CARDINALITY={mean_cardinality:.2f}")
    print(
        f"MEAN_EXACT_BYTES="
        f"{summary['mean_exact_id_bytes']:.2f}"
    )

    for name, result in summary["bloom"].items():
        print(
            f"METHOD={name} "
            f"FP={result['false_positives']} "
            f"FN={result['false_negatives']} "
            f"ERROR={result['error_rate']:.6f} "
            f"MEAN_BYTES="
            f"{result['mean_representation_bytes']:.1f}"
        )

    for dimension, result in summary["dothash"].items():
        pooled = result["pooled_diagnostic"]
        print(
            f"METHOD=DotHash D={dimension} "
            f"FP={pooled['false_positives']} "
            f"FN={pooled['false_negatives']} "
            f"MEAN_SEED_ERROR="
            f"{result['mean_seed_error_rate']:.6f} "
            f"BYTES={result['sketch_bytes']}"
        )

        for seed, item in result["per_seed"].items():
            print(
                f"  D={dimension} SEED={seed} "
                f"FP={item['false_positives']} "
                f"FN={item['false_negatives']} "
                f"ERROR={item['error_rate']:.6f}"
            )

    print("FRAUD_M2_1C1_COMPARISON_STATUS=PASS")


if __name__ == "__main__":
    main(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        Path(sys.argv[3]),
    )
