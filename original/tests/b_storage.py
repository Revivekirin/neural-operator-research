"""Flush new artifacts, reread hashes and match dense rows to the verified episode."""

import os, sys
from pathlib import Path

sys.path.insert(0, str(Path(os.environ["AO_ROOT"]) / "scripts"))
from b_common import *
import time

torch.set_num_threads(1)


def verify(path, digest, flush=False):
    f = R / path
    if flush:
        with f.open("rb") as stream:
            os.fsync(stream.fileno())
    assert sha(f) == digest, f
    return f.stat().st_size


plan = read(M / "plan.json")["episodes"]
sources = {r["key"]: r for r in rows("expert_features")}
assert len(sources) == 1693
old = rows("features")
assert len(old) == 70 and sum(r["split"] == "test" for r in old) == 58
nbytes = 0
for r in old:
    nbytes += verify(r["cache"], r["sha256"])
print("unchanged", len(old))
done = set()
fail = []


def failure(tag, key, err):
    fail.append([tag, key, str(err)])
    print("FAILED", tag, key, str(err))


for split in ["train", "val", "test"]:
    for path in sorted(M.glob(split + "_????.json")):
        for entry in read(path)["episodes"]:
            k = entry["key"]
            try:
                assert k not in done and sources[k]["split"] == entry["split"] == split
                assert sources[k]["sha256"] == entry["sha256"]
                nbytes += verify(entry["path"], entry["sha256"])
                nbytes += verify(entry["oft"], entry["oft_sha"], True)
                z = load(R / entry["path"])
                o = load(R / entry["oft"])
                assert z["key"] == o["key"] == k and o["task"] == int(entry["task"])
                assert torch.equal(
                    o["seconds"], (z["boundary"][:, None] + torch.arange(8)) * 0.05
                )
                assert torch.equal(
                    o["decoded"], decode(o["normalized"], z["unnorm"])[0]
                )
                done.add(k)
            except Exception as e:
                failure(path.stem, k, e)
for k in sources.keys() - done:
    failure("base", k, "missing")
print("base checked", len(done))
dense = set()
shards = set(range(96))
while shards:
    prev = len(shards)
    for i in sorted(shards):
        path = M / f"dense_{i:03}.json"
        if not path.exists():
            continue
        data = read(path)
        assert data["plan"] == sha(M / "plan.json")
        for entry in data["episodes"]:
            k = entry["key"]
            try:
                assert (
                    k not in dense and sources[k]["split"] == entry["split"] == "train"
                )
                nbytes += verify(entry["path"], entry["sha256"], True)
                z = load(R / sources[k]["path"])
                q = load(R / entry["path"])
                assert (
                    q["key"] == k
                    and q["language"] == z["language"]
                    and q["unnorm"] == z["unnorm"]
                )
                b = q["boundary"]
                j = b[:, None] + torch.arange(8)
                assert b.tolist() == plan[k]["starts"] and (b % 8 != 0).all()
                assert torch.equal(q["seconds"], j * 0.05)
                assert (
                    q["valid"].all()
                    and q["hidden"].shape == (len(b), 8, 7, 4096)
                    and q["hidden"].dtype == torch.bfloat16
                )
                assert torch.equal(
                    q["oft_decoded"], decode(q["oft_normalized"], q["unnorm"])[0]
                )
                for name in ["normalized", "decoded", "raw"]:
                    assert torch.equal(z[name][z["valid"]][j], q[name]), name
                dense.add(k)
            except Exception as e:
                failure(path.stem, k, e)
        shards.remove(i)
        print("dense checked", len(dense))
    if prev == len(shards):
        if "--watch" not in sys.argv:
            break
        time.sleep(5)
for k in plan.keys() - dense:
    failure("dense", k, "missing")
with (R / "tables/feature_failures.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(["shard", "key", "reason"])
    w.writerows(fail)
report = dict(
    prior_cache=len(old),
    protected_test=58,
    expert_base=len(done),
    extra_episodes=len(dense),
    extra_chunks=sum(len(plan[k]["starts"]) for k in dense),
    bytes_reread=nbytes,
    failed_or_missing=len(fail),
)
print(report)
(L / "storage.json").write_text(json.dumps(report, indent=2))
assert not fail and len(done) == 1693 and len(dense) == 1357
