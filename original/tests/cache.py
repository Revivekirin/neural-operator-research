import os, sys, json, hashlib
from pathlib import Path

root = Path(os.environ["AO_ROOT"])
sys.path.insert(0, str(root))
from datasets.cache import ActionDecisions
import csv

manifest = json.loads((root / "manifests/research_manifest.json").read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


assert digest(root / manifest["index"]) == manifest["index_sha256"]
with (root / manifest["index"]).open() as f:
    for row in csv.DictReader(f):
        assert digest(root / row["cache"]) == row["sha256"]
for s, n in [("train", 149), ("val", 27), ("test", 1243)]:
    ds = ActionDecisions(s)
    assert len(ds) == n
    for i in (0, -1):
        assert ds[i]["hidden"].shape == (8, 7, 4096)
        assert ds[i]["normalized"].shape == (8, 7)
print("PASS cache digests, per-split indexing and tensor layout")
