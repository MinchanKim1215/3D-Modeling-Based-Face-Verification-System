"""End-to-end demo: webcam capture -> MICA 3D reconstruction -> same-person check.

Requires a local clone of MICA with its FLAME model and pretrained weights
(see README). Compares the captured face with a reference reconstruction.

    python pipeline.py --mica-dir ../MICA --reference references/alice
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from capture_face import capture_face  # noqa: E402
from verify import verify               # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mica-dir", type=Path, required=True, help="local clone of github.com/Zielon/MICA")
    parser.add_argument("--reference", type=Path, required=True, help="MICA output folder of the enrolled person")
    parser.add_argument("--work", type=Path, default=ROOT / "work")
    parser.add_argument("--model", type=Path, default=ROOT / "models/face_verifier.joblib")
    args = parser.parse_args()

    mica = args.mica_dir.resolve()
    inp, arc, out = args.work / "input", args.work / "arcface", args.work / "output"

    print("Step 1/3  face capture")
    if not capture_face(inp / "face_1.jpg"):
        sys.exit("no face captured")

    print("Step 2/3  MICA reconstruction")
    subprocess.run([sys.executable, "demo.py", "-i", str(inp.resolve()), "-o", str(out.resolve()),
                    "-a", str(arc.resolve()), "-m", "data/pretrained/mica.tar"], cwd=mica, check=True)

    print("Step 3/3  verification")
    feats, proba = verify(out / "face_1", args.reference, args.model)
    for k, v in feats.items():
        print(f"  {k:14s} {v:.4f}")
    print(f"P(same) = {proba:.2%}  ->  {'same person' if proba >= 0.5 else 'different people'}")


if __name__ == "__main__":
    main()
