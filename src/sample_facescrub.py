"""Copy two random images per person from a downloaded FaceScrub folder.

FaceScrub is distributed as a list of image URLs; download it with the official
script first (http://vintage.winklerbros.net/facescrub.html).

    python src/sample_facescrub.py --src facescrub/actors facescrub/actresses --dst facescrub/merged
"""

import argparse
import random
import shutil
from pathlib import Path


def sample(src_dirs: list[Path], dst: Path, per_person: int, seed: int) -> int:
    rng = random.Random(seed)
    copied = 0
    for root in src_dirs:
        for person in sorted(p for p in root.iterdir() if p.is_dir()):
            images = sorted(person.glob("*.jpg"))
            if len(images) < per_person:
                continue
            (dst / person.name).mkdir(parents=True, exist_ok=True)
            for img in rng.sample(images, per_person):
                shutil.copy(img, dst / person.name / img.name)
                copied += 1
    return copied


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, nargs="+", required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--per-person", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(f"copied {sample(args.src, args.dst, args.per_person, args.seed)} images to {args.dst}")


if __name__ == "__main__":
    main()
