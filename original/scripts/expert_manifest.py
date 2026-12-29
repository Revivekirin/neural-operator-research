"""Summarise verified expert episodes and isolate prior evaluation registries."""

from pathlib import Path
import csv, json, hashlib, collections


def read(p):
    return json.loads(Path(p).read_text())


def rows(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def write(p, items):
    with open(p, "w") as f:
        w = csv.DictWriter(f, fieldnames=items[0].keys())
        w.writeheader()
        w.writerows(items)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, x):
    Path(path).write_text(json.dumps(x, indent=2))


src = read("manifests/expert/source.json")
base = read("manifests/research_manifest.json")
assert digest("tables/features.csv") == base["index_sha256"]
prev = rows("tables/features.csv")
protocols = {}
for protocol, items in [
    ("A_distillation", [r for r in prev if r["split"] != "test"]),
    (
        "C_nominal",
        [r for r in prev if r["split"] == "test" and r["category"] == "Original"],
    ),
    (
        "D_plus",
        [r for r in prev if r["split"] == "test" and r["category"] != "Original"],
    ),
]:
    path = "tables/" + protocol + ".csv"
    write(path, items)
    protocols[protocol] = dict(
        index=path, episodes=len(items), chunks=sum(int(r["queries"]) for r in items)
    )
assert [i["episodes"] for i in protocols.values()] == [12, 20, 38]
idx = rows("tables/expert_episodes.csv")
features = rows("tables/expert_features.csv")
assert len(idx) == len(features) == 1693 and {r["key"] for r in idx} == {
    r["key"] for r in features
}
sizes = {r["key"]: int(r["bytes"]) for r in features}
stats = read("diagnostics/expert_stats.json")
assert all(
    x == 0 for s in stats.values() for k, x in s.items() if k.endswith(("q01", "q99"))
)
summary = []
for suite in ["libero_spatial", "libero_object", "libero_goal", "libero_10", "all"]:
    for split in ["train", "val", "test", "all"]:
        r = [
            x
            for x in idx
            if suite in ("all", x["suite"]) and split in ("all", x["split"])
        ]
        summary.append(
            dict(
                suite=suite,
                split=split,
                tasks=len(set((x["suite"], x["task"]) for x in r)),
                episodes=len(r),
                steps=sum(int(x["n"]) for x in r),
                chunks=sum(int(x["chunks"]) for x in r),
                masked=sum(int(x["padded"]) for x in r),
                arm_values_clipped=sum(int(x["clip_count"]) for x in r),
                cache_bytes=sum(sizes[x["key"]] for x in r),
            )
        )
write("tables/expert_dataset_summary.csv", summary)
protocols["B_expert"] = dict(
    index="tables/expert_episodes.csv",
    features="tables/expert_features.csv",
    totals=summary[-4:],
)
timingfile = Path("diagnostics/expert_throughput.json")
if not timingfile.exists():
    fetch = json.loads(
        Path("experiments/expert_fetch.log").read_text().splitlines()[-1]
    )
    fetch["MB_s"] = 1e-6 * fetch["bytes"] / fetch["seconds"]
    jobs = []
    allkeys = []
    start = []
    end = []
    for g in ["pilot", "full0", "full1", "full2", "full3"]:
        log = Path(f"experiments/expert_{g}.log")
        lines = log.read_text().splitlines()
        sec = float(next(x for x in lines if x.startswith("elapsed ")).split()[1])
        load = float(next(x for x in lines if x.startswith("loaded ")).split()[1])
        entries = [json.loads(x) for x in lines if x.startswith("{")]
        allkeys.extend(x["key"] for x in entries)
        n = sum(x["chunks"] for x in entries)
        jobs.append(
            dict(
                run=g,
                wall_s=sec,
                load_s=load,
                episodes=len(entries),
                chunks=n,
                chunks_s=n / sec,
                peak_allocated=max(x["peak"] for x in entries),
            )
        )
        if g != "pilot":
            end.append(log.stat().st_mtime)
            start.append(end[-1] - sec)
    assert sorted(allkeys) == sorted(sizes)
    save(
        timingfile,
        dict(
            download=fetch,
            workers=jobs,
            aggregate_seconds_estimate=max(end) - min(start),
            aggregate_chunks_s_estimate=sum(x["chunks"] for x in jobs[1:])
            / (max(end) - min(start)),
        ),
    )
manifest = dict(
    stage="1-A",
    date_utc="2026-12-29",
    allocation=dict(
        gpus=[0, 1, 2, 3],
        permission="user confirmed concurrent use of all four",
        last_date="2026-12-30",
        cutoff_time=None,
    ),
    dataset=dict(
        id=src["id"],
        sha=src["sha"],
        license=src["cardData"]["license"],
        version="1.0.0",
        local_root="datasets/rlds",
        source_split="train",
        shard_index="manifests/expert/source.json",
        sha256_verified_shards=96,
    ),
    checkpoint=base["checkpoint"],
    checkpoint_sha=base["revision"],
    dependencies="manifests/research_manifest.json",
    protocols=protocols,
    split_rule="group by suite and task, sort by SHA256 of float32 state + q + raw action. First round(10%) test, next same count validation, rest training. Exact prior test initial joint matches forced to test (none).",
    timing="observation before action, 20 Hz, starts 0:8:T, right repeat padding with valid mask",
    features=dict(
        hidden=[8, 7, 4096],
        dtype="bfloat16",
        batch_max=12,
        images="RLDS oriented JPEG pair, Lanczos3 224, OFT center crop",
        targets="raw simulator, normalized OFT and decoded clipped expert actions",
        normalization="per-suite *_no_noops masked q01/q99 arm and open=1 gripper",
    ),
    verification=dict(
        pilot=read("diagnostics/expert_pilot.json"),
        statistics=stats,
        replay=read("diagnostics/expert_replay.json"),
        alignment="tables/expert_alignment.csv",
        prefix="tables/expert_prefix.csv",
        all_cache="PASS",
    ),
    throughput=read(timingfile),
    hashes={
        p: digest(p)
        for p in [
            "tables/features.csv",
            "tables/expert_episodes.csv",
            "tables/expert_features.csv",
            "tables/expert_dataset_summary.csv",
            "manifests/expert/source.json",
            "scripts/expert_io.py",
            "scripts/expert_extract.py",
            "scripts/expert_index.py",
            "datasets/expert.py",
        ]
    },
)
save("manifests/expert_dataset_manifest.json", manifest)
print(manifest["throughput"])
