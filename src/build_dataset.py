"""Build the pair dataset from a folder of MICA reconstructions.

Folder names follow the FaceScrub convention ``First_Last_<idx>``; the first two
tokens identify the person. Every same-person pair becomes a positive sample and
the same number of random different-person pairs become negatives.

    python src/build_dataset.py --mica-output output --csv data/face_comparison_dataset.csv
"""

import argparse
import csv
import random
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from features import FEATURES, pair_features


def make_pairs(output_dir: Path, seed: int) -> list[tuple[str, str, int]]:
    rng = random.Random(seed)
    groups = defaultdict(list)
    for d in sorted(p.name for p in output_dir.iterdir() if p.is_dir()):
        groups["_".join(d.split("_")[:2])].append(d)

    positives = [pair for g in groups.values() if len(g) >= 2 for pair in combinations(g, 2)]
    people = [g for g in groups.values()]
    negatives = []
    while len(negatives) < len(positives):
        a, b = rng.sample(people, 2)
        negatives.append((rng.choice(a), rng.choice(b)))

    return [(a, b, 1) for a, b in positives] + [(a, b, 0) for a, b in negatives]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mica-output", type=Path, required=True, help="folder of MICA output folders")
    parser.add_argument("--csv", type=Path, default=Path("data/face_comparison_dataset.csv"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    pairs = make_pairs(args.mica_output, args.seed)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with args.csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FEATURES + ["label"])
        for a, b, label in pairs:
            try:
                feats = pair_features(args.mica_output / a, args.mica_output / b)
            except Exception as e:  # a broken reconstruction should not stop the run
                print(f"skip {a} vs {b}: {e}")
                continue
            writer.writerow([feats[k] for k in FEATURES] + [label])
            written += 1
    print(f"wrote {written} pairs to {args.csv}")


if __name__ == "__main__":
    main()
