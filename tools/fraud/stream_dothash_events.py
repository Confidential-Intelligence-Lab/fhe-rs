#!/usr/bin/env python3
"""Stream historical merchant events to incremental Rust DotHash."""

import csv
import hashlib
import io
import itertools
import json
import sys
import tarfile
from pathlib import Path

from build_membership_overlay import card_key, time_key

EXPECTED_SHA = (
    "e8b1832358e5d05e4b193c26d951bd4fb14de62"
    "bf0b9dcc96a6de4028a7d2b1c"
)


def merchant_id(value):
    return int.from_bytes(
        hashlib.blake2b(
            value.encode("utf-8"),
            digest_size=8,
            person=b"fraud-dot-v1",
        ).digest(),
        "little",
    )


def stream(root):
    raw_manifest = (
        root / "experiment_manifest.json"
    ).read_bytes()

    assert hashlib.sha256(raw_manifest).hexdigest() == EXPECTED_SHA
    manifest = json.loads(raw_manifest)

    archive_path = (
        root / "TabFormer/data/credit_card/transactions.tgz"
    )

    output = sys.stdout
    training = 0
    validation = 0
    fraud = 0
    cards = 0
    insertions = 0
    last_validation_card = None

    with tarfile.open(archive_path, "r:gz") as archive:
        binary = archive.extractfile(
            manifest["dataset"]["archive_member"]
        )
        assert binary is not None

        with io.TextIOWrapper(
            binary, encoding="utf-8-sig", newline=""
        ) as text:

            reader = csv.DictReader(text)

            for card, card_rows in itertools.groupby(
                reader, card_key
            ):
                cards += 1
                seen = set()

                output.write(
                    f"C\t{card[0]}\t{card[1]}\n"
                )

                for stamp, group in itertools.groupby(
                    card_rows, time_key
                ):
                    year = stamp[0]
                    rows = list(group)

                    if year > 2018:
                        continue

                    if year < 2018:
                        training += len(rows)
                    else:
                        last_validation_card = card

                        for row in rows:
                            label = (
                                row["Is Fraud?"]
                                .strip().lower()
                            )
                            assert label in ("yes", "no")

                            fraud += int(label == "yes")
                            validation += 1

                            merchant = (
                                row["Merchant Name"].strip()
                            )
                            output.write(
                                f"Q\t{merchant_id(merchant)}\n"
                            )

                    # Crucial: only update after every
                    # same-timestamp query has been emitted.
                    new_merchants = []

                    for row in rows:
                        merchant = (
                            row["Merchant Name"].strip()
                        )

                        if merchant not in seen:
                            new_merchants.append(merchant)
                            seen.add(merchant)

                    for merchant in new_merchants:
                        output.write(
                            f"U\t{merchant_id(merchant)}\n"
                        )
                        insertions += 1

                    if validation and validation % 500000 < len(rows):
                        print(
                            f"STREAM_VALIDATION_ROWS={validation}",
                            file=sys.stderr,
                            flush=True,
                        )

    assert training == (
        manifest["splits"]["train"]["transactions"]
    )
    assert validation == (
        manifest["splits"]["validation"]["transactions"]
    )
    assert fraud == (
        manifest["splits"]["validation"]["fraud_transactions"]
    )

    output.flush()

    print(
        f"STREAM_CARDS={cards} "
        f"STREAM_UPDATES={insertions} "
        f"STREAM_VALIDATION={validation}",
        file=sys.stderr,
        flush=True,
    )
    print(
        "FRAUD_M2_2D2B_STREAM_STATUS=PASS",
        file=sys.stderr,
        flush=True,
    )


if __name__ == "__main__":
    stream(Path(sys.argv[1]))
