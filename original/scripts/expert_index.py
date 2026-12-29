from expert_io import *
import csv, collections, runpy
from collections import defaultdict

maps = runpy.run_path(".runtime/base/libero/libero/benchmark/libero_suite_task_map.py")[
    "libero_task_map"
]
groups = defaultdict(list)
sums = defaultdict(list)
seen = set()
m = json.load(open(R / "manifests/expert/source.json"))
files = {f["rfilename"]: f for f in m["siblings"] if ".tfrecord-" in f["rfilename"]}
assert len(files) == len(shards()) == 96
old = set()
with open(R / "tables/features.csv") as f:
    for row in csv.DictReader(f):
        if row["split"] == "test":
            z = np.load(row["source"])
            old.add(z["robot0_joint_pos"][10].astype("f").tobytes())
assert len(old) > 0
for path in shards():
    ref = files[str(path.relative_to(R / "datasets/rlds"))]
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == ref["lfs"]["sha256"]
    for e in episodes(path):
        k = e["key"]
        suite = e["suite"]
        n = e["n"]
        assert k not in seen
        seen.add(k)
        name = Path(e["source"]).name.removesuffix("_demo.hdf5")
        task = maps[suite].index(name)
        assert name.lower().endswith(e["language"].lower().replace(" ", "_")), (
            name,
            e["language"],
        )
        norm, dec = targets(e)
        b, j, mask = windows(n)
        np.testing.assert_array_equal(j[mask], np.arange(n))
        np.testing.assert_array_equal(e["raw"][j][mask], e["raw"])
        a = e["raw"].copy()
        a[:, 6] = 1 - np.clip(a[:, 6], 0, 1)
        sums[suite].append(np.c_[a, e["state"]])
        row = {
            x: e[x]
            for x in ["key", "suite", "source", "shard", "i", "language", "n", "reward"]
        }
        row.update(
            task=task,
            chunks=len(b),
            padded=int((~mask).sum()),
            clip_count=int((abs(dec[:, :6] - e["raw"][:, :6]) > 1e-6).sum()),
            test_q_match=e["q"][0].tobytes() in old,
        )
        groups[suite, task].append(row)
    print(path.name, len(seen), flush=True)
checks = {}
for s, x in sums.items():
    v = np.concatenate(x)
    ref = stats[s + "_no_noops"]
    assert len(v) == ref["num_transitions"] and len(x) == ref["num_trajectories"]
    checks[s] = {}
    for key, u in [("action", v[:, :7]), ("proprio", v[:, 7:])]:
        for q, y in [
            ("q01", np.quantile(u, 0.01, axis=0)),
            ("q99", np.quantile(u, 0.99, axis=0)),
            ("mean", u.mean(0)),
        ]:
            checks[s][key + "_" + q] = float(abs(y - ref[key][q]).max())
print(checks)
(R / "diagnostics/expert_stats.json").write_text(json.dumps(checks, indent=2))
out = []
for group, rows in sorted(groups.items()):
    rows.sort(key=lambda x: x["key"])
    n = round(0.1 * len(rows))
    for i, r in enumerate(rows):
        r["split"] = "test" if i < n else "val" if i < 2 * n else "train"
        if r["test_q_match"]:
            r["split"] = "test"
        out.append(r)
assert len(out) == 1693 and len(groups) == 40
with (R / "tables/expert_episodes.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=out[0].keys())
    w.writeheader()
    w.writerows(out)
