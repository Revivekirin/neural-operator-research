"""Portable integrity audit. Only the Python standard library is needed."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib, os

root = Path(__file__).resolve().parents[1]
lines = (root / "manifests/s1b_v1/handoff.sha256").read_text().splitlines()


def verify(line):
    expected, name = line.split("  ", 1)
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(name)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(2**20), b""):
            h.update(buf)
    if expected != h.hexdigest():
        raise ValueError(name)
    return path.stat().st_size


with ThreadPoolExecutor(max_workers=4) as pool:
    print("Verified", len(lines), "files,", sum(pool.map(verify, lines)), "bytes")
