from b_common import *
import sys


def pack(name, entries, additional=None):
    refs = additional or {}
    count = sum(int(r["chunks"]) for r in entries) + sum(
        len(v["rows"]) for v in refs.values()
    )
    assert len(set(r["key"] for r in entries)) == len(entries)
    assert len({(x["suite"], x["task"]) for x in entries}) == 40
    assert all(e["split"] == entries[0]["split"] for e in entries)
    version = dict(
        version="s1b_v1",
        name=name,
        split=entries[0]["split"],
        episodes=entries,
        extra=refs,
        chunks=count,
        dt=0.05,
        source=sha(R / "manifests/expert_dataset_manifest.json"),
        revision=read(R / "manifests/research_manifest.json")["revision"],
    )
    freeze(M / (name + ".json"), version)
    print(name, len(entries), count)


def collect(tag):
    files = sorted(M.glob(tag + "_????.json"))
    rr = [r for f in files for r in read(f)["episodes"]]
    assert len(rr) == (1357 if tag == "train" else 168)
    return rr


train = collect("train")
assert train[:100] == read(M / "early.json")["episodes"]
val = collect("val")
test = collect("test")
assert len(set(r["key"] for r in train + test + val)) == 1693
pack("validation", val)
pack("expert_test", test)
k = min(
    range(100, len(train)),
    key=lambda i: abs(sum(int(r["chunks"]) for r in train[:i]) - 10000),
)
pack("train10k", train[:k])
pack("train_nonoverlap", train)
if "--base" in sys.argv:
    quit()
parts = sorted(M.glob("dense_???.json"))
assert len(parts) == 96
raw = {x["key"]: x for f in parts for x in read(f)["episodes"]}
assert set(raw) == {x["key"] for x in train}
extra = {}
for i, r in enumerate(train):
    t = raw[r["key"]]
    n = t["chunks"]
    c = 1 + int(i < 1988 - 1357)
    extra[r["key"]] = dict(
        path=t["path"],
        sha256=t["sha256"],
        rows=[(2 * j + 1) * n // (2 * c) for j in range(c)],
    )
pack("train30k", train, extra)
for k, v in extra.items():
    v["rows"] = list(range(raw[k]["chunks"]))
pack("train100k", train, extra)
assert read(M / "train100k.json")["chunks"] == 100000
