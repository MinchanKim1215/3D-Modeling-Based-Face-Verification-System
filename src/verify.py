"""Decide whether two MICA reconstructions show the same person.

    python src/verify.py <mica_output_a> <mica_output_b>
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from features import FEATURES, pair_features


def verify(dir_a: Path, dir_b: Path, model_path: Path) -> tuple[dict[str, float], float]:
    feats = pair_features(dir_a, dir_b)
    model = joblib.load(model_path)
    proba_same = float(model.predict_proba(pd.DataFrame([feats], columns=FEATURES))[0, 1])
    return feats, proba_same


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dir_a", type=Path)
    parser.add_argument("dir_b", type=Path)
    parser.add_argument("--model", type=Path, default=Path(__file__).resolve().parents[1] / "models/face_verifier.joblib")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    feats, proba = verify(args.dir_a, args.dir_b, args.model)
    print("[features]")
    for name in FEATURES:
        print(f"  {name:14s} {feats[name]:.4f}")
    verdict = "same person" if proba >= args.threshold else "different people"
    print(f"\nP(same) = {proba:.2%}  ->  {verdict}")


if __name__ == "__main__":
    main()
