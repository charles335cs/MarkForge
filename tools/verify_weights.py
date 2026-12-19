"""Compare the installed release checkpoint with the published digest, without loading it."""

import hashlib
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]


def main():
    digest, name = (root / "weights" / "SHA256SUMS").read_text(encoding="ascii").strip().split()
    path = Path(sys.argv[1]) if len(sys.argv) == 2 else root / "weights" / name
    if len(sys.argv) > 2:
        raise SystemExit("Usage: python tools/verify_weights.py [checkpoint]")
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Read weights/README.md.")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(buf)
    if h.hexdigest() != digest:
        raise SystemExit(f"SHA-256 mismatch for {path.name}. Got {h.hexdigest()}.")
    print(f"{path.name} OK  {path.stat().st_size:,} bytes  {digest}")


if __name__ == "__main__":
    main()
