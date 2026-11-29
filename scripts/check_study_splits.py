"""Check the saved study partitions against the published counts and fingerprints."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def describe(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = sorted(csv.DictReader(source), key=lambda row: int(row["sample_idx"]))
    values = [[row[key] for key in columns] for row in rows]
    canonical = json.dumps(values, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return {
        "teeth": len(rows),
        "source_groups": len({row["parent_case_id"] for row in rows}),
        "sha256": hashlib.sha256(canonical).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("pulpy3d", "toothfairy3s"))
    parser.add_argument("splits", type=Path)
    args = parser.parse_args()
    reference = Path(__file__).resolve().parents[1] / "results/study_splits.json"
    expected = json.loads(reference.read_text(encoding="utf-8"))[args.dataset]
    for filename, signature in expected["partitions"].items():
        actual = describe(args.splits / filename, expected["columns"])
        if actual != signature:
            raise SystemExit(f"{filename} differs from the original {args.dataset} study partition.")
    print(f"All {len(expected['partitions'])} partition files match the {args.dataset} study.")


if __name__ == "__main__":
    main()
