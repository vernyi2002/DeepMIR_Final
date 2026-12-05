"""Fetch FMA audio for single tracks without downloading the whole archive.

Uses HTTP range requests into the official FMA zips:
  previews: 30 s clips from fma_large.zip  (fast, for listening/ranking)
  full:     full-length tracks from fma_full.zip (for cutting the chorus)

Usage:
    python scripts/fma_fetch.py previews work/fma_candidates.csv data/previews
    python scripts/fma_fetch.py full 68434 data/B
"""
import sys
from pathlib import Path

import pandas as pd
from remotezip import RemoteZip

URLS = {
    "previews": ("https://os.unil.cloud.switch.ch/fma/fma_large.zip", "fma_large"),
    "full": ("https://os.unil.cloud.switch.ch/fma/fma_full.zip", "fma_full"),
}


def member(prefix, tid):
    tid = f"{int(tid):06d}"
    return f"{prefix}/{tid[:3]}/{tid}.mp3"


def fetch(mode, ids, out_dir):
    url, prefix = URLS[mode]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with RemoteZip(url) as z:
        names = set(z.namelist())
        for tid in ids:
            dst = out_dir / f"{int(tid):06d}.mp3"
            if dst.exists():
                continue
            m = member(prefix, tid)
            if m not in names:
                print(f"{tid}: not in {prefix}")
                continue
            dst.write_bytes(z.read(m))
            print(f"{tid}: {dst} ({dst.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "previews":
        csv = sys.argv[2] if len(sys.argv) > 2 else "work/fma_candidates.csv"
        out = sys.argv[3] if len(sys.argv) > 3 else "data/previews"
        fetch(mode, pd.read_csv(csv)["track_id"], out)
    elif mode == "full":
        out = sys.argv[3] if len(sys.argv) > 3 else "data/B"
        fetch(mode, [sys.argv[2]], out)
    else:
        sys.exit("mode must be 'previews' or 'full'")
