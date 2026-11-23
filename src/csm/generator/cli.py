"""Command line: python -m csm.generator --seed 42 --out data/synthetic"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from csm.generator.export import generate


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate the synthetic cross-entity dataset.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("data/synthetic"))
    ap.add_argument("--scale", type=float, default=1.0, help="volume multiplier (tests use 0.05)")
    args = ap.parse_args(argv)
    manifest = generate(args.seed, args.out, args.scale)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
