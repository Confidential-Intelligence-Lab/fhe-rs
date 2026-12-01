#!/usr/bin/env python3
"""Evaluate Bloom-filter membership on IBM historical queries."""

import collections
import gzip
import hashlib
import json
import math
import sys
import time
from pathlib import Path

BITS_PER_ITEM = [8, 12]
HASH_COUNT = 7

STRATA = [
    "fraud_new",
    "fraud_seen",
    "legitimate_new",
    "legitimate_seen",
]


def positions(value, size, count):
    digest = hashlib.blake2b(
        value.encode("utf-8"),
        digest_size=16,
        person=b"fraud-bloom-v1",
    ).digest()

    h1 = int.from_bytes(digest[:8], "little")
    h2 = int.from_bytes(digest[8:], "little") | 1

    for i in range(count):
        yield (h1 + i * h2) % size


class Bloom:
    def __init__(self, cardinality, bits_per_item):
        self.size = max(64, cardinality * bits_per_item)
        self.bits = bytearray((self.size + 7) // 8)

    def add(self, value):
        for p in positions(value, self.size, HASH_COUNT):
            self.bits[p // 8] |= 1 << (p % 8)

    def contains(self, value):
        return all(
            self.bits[p // 8] & (1 << (p % 8))
            for p in positions(value, self.size, HASH_COUNT)
        )


def evaluate(path, report):
    results = {}

    for bpi in BITS_PER_ITEM:
        counts = collections.Counter()
        false_positives = collections.Counter()
        false_negatives = collections.Counter()

        storage = 0
        exact_payload = 0
        construction_seconds = 0.0
        query_seconds = 0.0

        with gzip.open(path, "rt") as source:
            for line in source:
                row = json.loads(line)

                name = row["stratum"]
                assert name in STRATA

                history = row["history_merchants"]
                merchant = row["merchant"]
                expected = bool(row["exact_membership"])

                assert expected == (merchant in history)

                start = time.perf_counter()

                bf = Bloom(len(history), bpi)

                for item in history:
                    bf.add(item)

                construction_seconds += (
                    time.perf_counter() - start
                )

                start = time.perf_counter()
                predicted = bf.contains(merchant)
                query_seconds += time.perf_counter() - start

                counts[name] += 1
                storage += len(bf.bits)
                exact_payload += len(history) * 8

                if predicted and not expected:
                    false_positives[name] += 1

                if expected and not predicted:
                    false_negatives[name] += 1

        assert dict(counts) == report["sample_counts"]
        assert sum(false_negatives.values()) == 0

        strata = {}

        for name in STRATA:
            n = counts[name]
            fp = false_positives[name]
            fn = false_negatives[name]

            strata[name] = {
                "queries": n,
                "false_positives": fp,
                "false_negatives": fn,
                "false_positive_fraction": fp / n,
                "false_negative_fraction": fn / n,
            }

        total = sum(counts.values())

        results[str(bpi)] = {
            "bits_per_item": bpi,
            "hash_count": HASH_COUNT,
            "queries": total,
            "strata": strata,
            "mean_bloom_bytes": storage / total,
            "mean_exact_id_bytes": exact_payload / total,
            "construction_seconds": construction_seconds,
            "query_seconds": query_seconds,
            "mean_query_microseconds":
                query_seconds * 1e6 / total,
            "note": (
                "Bloom filters rebuilt per sampled historical "
                "snapshot. Times exclude JSON decoding. "
                "Exact payload assumes 8-byte merchant IDs."
            ),
        }

        print(
            f"BITS_PER_ITEM={bpi} "
            f"QUERIES={total} "
            f"FP_NEW_FRAUD="
            f"{false_positives['fraud_new']} "
            f"FP_NEW_LEGITIMATE="
            f"{false_positives['legitimate_new']} "
            f"FN={sum(false_negatives.values())}",
            flush=True
        )

    return results


def main():
    source = Path(sys.argv[1])
    report_path = Path(sys.argv[2])
    output = Path(sys.argv[3])

    report = json.loads(report_path.read_text())
    assert report["status"] == "PASS"
    assert report["sample_total"] == 6802

    results = evaluate(source, report)

    result = {
        "status": "PASS",
        "configuration": "B-Bloom-Membership",
        "source": "IBM TabFormer training histories",
        "sample_total": report["sample_total"],
        "results": results,
        "limitations": [
            "Diagnostic stratified query sample",
            "Not a complete fraud classifier",
            "Plaintext membership only",
            "No FHE performance claims",
        ],
    }

    output.write_text(
        json.dumps(result, indent=2, sort_keys=True)
        + "\n"
    )

    print("=== BLOOM BENCHMARK SUMMARY ===")

    for key, value in results.items():
        print(
            f"BPI={key} "
            f"MEAN_BYTES={value['mean_bloom_bytes']:.2f} "
            f"EXACT_BYTES={value['mean_exact_id_bytes']:.2f} "
            f"QUERY_US={value['mean_query_microseconds']:.3f} "
            f"CONSTRUCTION_S={value['construction_seconds']:.3f}"
        )

    print("FRAUD_M2_1B2A_BLOOM_STATUS=PASS")


if __name__ == "__main__":
    main()
