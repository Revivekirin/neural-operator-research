"""Verify persisted files and label timing against TFRecords. Optional live mode."""

import sys, os, csv, time, torch
from pathlib import Path

R = Path(os.environ["AO_ROOT"])
sys.path[:0] = [str(R), str(R / "scripts")]
from expert_io import episodes, shards, windows, targets, np, hashlib
from datasets.expert import ExpertDecisions

rows = list(csv.DictReader((R / "tables/expert_episodes.csv").open()))


def file(r):
    return R / "feature_cache/expert" / r["split"] / (r["key"] + ".pt")


by_key = {r["key"]: r for r in rows}
pending = set(p.name for p in shards())
verified = []
assert len(rows) == len(by_key) == 1693 and len(pending) == 96
while pending:
    old = len(pending)
    for p in shards():
        if p.name not in pending:
            continue
        group = [r for r in rows if r["shard"] == p.name]
        if not all(file(r).exists() for r in group):
            continue
        assert group
        for e in episodes(p):
            row = by_key[e["key"]]
            f = file(row)
            z = torch.load(f, map_location="cpu", weights_only=True)
            assert (z["key"], z["split"], z["suite"], z["language"]) == (
                e["key"],
                row["split"],
                e["suite"],
                e["language"],
            )
            b, j, mask = windows(e["n"])
            n, d = targets(e)
            assert (
                z["hidden"].shape == (len(b), 8, 7, 4096)
                and z["hidden"].dtype == torch.bfloat16
            )
            assert z["hidden"].isfinite().all()
            for k, target in dict(
                boundary=b,
                valid=mask,
                proprio=e["state"][b],
                q=e["q"][b],
                normalized=n[j],
                raw=e["raw"][j],
                decoded=d[j],
            ).items():
                np.testing.assert_array_equal(z[k].numpy(), target)
            np.testing.assert_array_equal(z["raw"].numpy()[mask], e["raw"])
            with f.open("rb") as handle:
                h = hashlib.file_digest(handle, "sha256").hexdigest()
            verified.append(
                dict(
                    key=e["key"],
                    split=row["split"],
                    chunks=len(b),
                    steps=e["n"],
                    path=str(f.relative_to(R)),
                    bytes=f.stat().st_size,
                    sha256=h,
                )
            )
        pending.remove(p.name)
        print(len(verified), "verified", flush=True)
    if old == len(pending):
        if "--watch" not in sys.argv:
            raise RuntimeError(f"{len(pending)} incomplete shards")
        time.sleep(4)
assert len(verified) == len(set(x["key"] for x in verified)) == 1693
for s in ["train", "val", "test"]:
    ds = ExpertDecisions(s)
    assert len(ds) == sum(x["chunks"] for x in verified if x["split"] == s)
    assert ds[-1]["valid"][0] and ds[0]["boundary"] == 0
with (R / "tables/expert_features.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=verified[0].keys())
    w.writeheader()
    w.writerows(sorted(verified, key=lambda r: r["key"]))
print("PASS")
