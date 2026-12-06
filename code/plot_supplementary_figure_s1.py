"""Export the canonical workflow schematic used as Supplementary Figure S1."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path


EXPECTED = {
    "png": "4FD2436BB5E51B6659B164E0344FC414D75EBAB68E0C0B426D3045C7D9EA43E7",
    "pdf": "47D617D99A2922B80D4DA9F47C5F58E33461834BFB9EF262641B28A24430C671",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    root = args.repo_root.resolve()
    output = (args.output_dir or root / "figures").resolve()
    source = root / "data" / "derived"
    output.mkdir(parents=True, exist_ok=True)

    for suffix in ("png", "pdf"):
        src = source / f"Supplementary_Figure_S1_canonical.{suffix}"
        if not src.is_file():
            raise FileNotFoundError(src)
        actual = sha256(src)
        if actual != EXPECTED[suffix]:
            raise RuntimeError(
                f"Canonical Supplementary Figure S1 {suffix.upper()} checksum "
                f"mismatch: {actual}"
            )
        dst = output / f"Supplementary_Figure_S1.{suffix}"
        shutil.copyfile(src, dst)
        if sha256(dst) != actual:
            raise RuntimeError(f"Failed to verify exported file: {dst}")
        print(dst)


if __name__ == "__main__":
    main()
