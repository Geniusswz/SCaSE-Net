"""Render the archived Table 2 results without data, CUDA, or third-party packages."""

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MODELS = (
    ("B_RP", "Fourier coordinates"),
    ("RS_center", "Center intensity"),
    ("B_RS", "SCaSE-Net"),
)
FIELDS = (
    ("dice", "Dice"), ("iou", "IoU"), ("precision", "Precision"),
    ("recall", "Recall"), ("hd95", "HD95"), ("assd", "ASSD"),
    ("thin_recall", "Thin recall"), ("fp_per_tooth", "FP/tooth"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("markdown", "csv"), default="markdown")
    args = parser.parse_args()
    archive = json.loads((ROOT / "results/rq2_table2.json").read_text(encoding="utf-8"))
    header = ["Model", *(label for _, label in FIELDS)]
    rows = [
        [label, *(f"{archive['models'][arm][key]:.{2 if key == 'fp_per_tooth' else 4}f}"
                  for key, _ in FIELDS)]
        for arm, label in MODELS
    ]
    if args.format == "csv":
        csv.writer(sys.stdout).writerows([header, *rows])
        return
    for row in (header, ["---"] * len(header), *rows):
        print("| " + " | ".join(row) + " |")
    print("\nPaired differences (SCaSE-Net minus comparator, 95% source-group bootstrap interval):")
    for arm, label in MODELS[:2]:
        for key, metric in (("dice", "Dice"), ("thin_recall", "Thin recall"), ("assd", "ASSD")):
            row = archive["dual_minus"][arm][key]
            factor, digits, unit = (1, 5, "") if key == "assd" else (100, 2, " pp")
            diff = row["diff"] * factor
            low, high = (value * factor for value in row["ci95"])
            print(f"- {label}, {metric}: {diff:+.{digits}f}{unit} "
                  f"[{low:+.{digits}f}, {high:+.{digits}f}], n={row['n']}")


if __name__ == "__main__":
    main()
