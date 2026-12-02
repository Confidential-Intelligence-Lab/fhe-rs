#!/usr/bin/env python3
"""Select balanced real histories for deterministic DotHash tests."""

import gzip
import hashlib
import heapq
import json
import sys
from collections import Counter
from pathlib import Path

STRATA = (
    "fraud_new",
    "fraud_seen",
    "legitimate_new",
    "legitimate_seen",
)

PER_STRATUM = 32


def id64(value):
    return int.from_bytes(
        hashlib.blake2b(
            value.encode("utf-8"),
            digest_size=8,
            person=b"fraud-dot-v1",
        ).digest(),
        "little",
    )


def main(source, output):
    selected = {s: [] for s in STRATA}
    counts = Counter()

    with gzip.open(source, "rt") as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            stratum = row["stratum"]
            assert stratum in selected

            counts[stratum] += 1

            key = (
                f"{index}:{stratum}:{row['user']}:"
                f"{row['card']}:{row['merchant']}"
            )

            rank = int.from_bytes(
                hashlib.sha256(key.encode()).digest()[:8],
                "big",
            )

            heap = selected[stratum]
            item = (-rank, -index, row)

            if len(heap) < PER_STRATUM:
                heapq.heappush(heap, item)
            elif item[:2] > heap[0][:2]:
                heapq.heapreplace(heap, item)

    with output.open("x", encoding="utf-8") as destination:
        sample_id = 0

        for stratum in STRATA:
            assert counts[stratum] >= PER_STRATUM

            for _, _, row in sorted(
                selected[stratum],
                key=lambda item: (item[0], item[1]),
                reverse=True,
            ):
                history = row["history_merchants"]
                query = row["merchant"]
                truth = int(query in history)

                assert truth == row["exact_membership"]
                assert len(history) == row["history_cardinality"]
                assert len(history) == len(set(history))

                ids = [id64(value) for value in history]
                qid = id64(query)

                # Reject a hash collision before treating the
                # hashed IDs as an exact membership oracle.
                assert len(ids) == len(set(ids))
                assert (qid in ids) == bool(truth)

                destination.write(
                    "\t".join([
                        str(sample_id),
                        stratum,
                        str(len(history)),
                        str(truth),
                        str(qid),
                        ",".join(str(v) for v in ids),
                    ]) + "\n"
                )
                sample_id += 1

    assert sample_id == 128

    print("SELECTED_QUERIES=128")
    for stratum in STRATA:
        print(f"SAMPLE_{stratum.upper()}=32")

    print("FRAUD_M2_1B2B_PREPARATION_STATUS=PASS")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
