import json, csv, statistics
from pathlib import Path

L = Path("experiments/s1b_v1")


def read(p):
    return json.loads(p.read_text())


def records(p):
    return [
        json.loads(x)
        for x in p.read_text().splitlines()
        if x.startswith("{") and x.endswith("}")
    ]


measure = records(L / "monitor.jsonl")
workers = [x for g in range(4) for x in records(L / f"gpu{g}.log")]
pilot = records(L / "probe.log")


def performance(entries):
    t = max(x["end"] for x in entries) - min(x["start"] for x in entries)
    n = sum(x["chunks"] for x in entries)
    return dict(
        chunks=n,
        seconds=t,
        chunks_per_second=n / t,
        peak_torch_bytes=max(x["peak"] for x in entries),
    )


assert len({x["tag"] for x in workers}) == len(workers) == 96
assert performance(workers)["chunks"] == 71988
perf = dict(pilot=performance(pilot), dense=performance(workers))
for g in range(4):
    perf[f"gpu{g}"] = performance([x for x in workers if int(x["gpu"]) == g])
monitor = [
    list(map(int, line.split(","))) for x in measure for line in x["gpu"].splitlines()
]
perf["shared_host"] = dict(
    samples=len(measure),
    gpu_max_MiB=max(x[1] for x in monitor),
    gpu_median_util=statistics.median(x[2] for x in monitor),
    min_free_bytes=min(x["free_bytes"] for x in measure),
    mean_cgroup_cores=1e-6
    * (measure[-1]["cgroup_us"] - measure[0]["cgroup_us"])
    / (measure[-1]["time"] - measure[0]["time"]),
)
parity = read(Path("diagnostics/s1b_pilot_parity.json"))
assert len(set(x["suite"] for x in parity)) == 4
perf["reference"] = dict(
    queries=len(parity),
    single_batch_max=max(x["single_vs_batched_max"] for x in parity),
    replay_max=max(x["cached_replay_max"] for x in parity),
)
perf["base_chunks_per_second"] = 34918 / sum(
    float(line.split()[-1])
    for line in (L / "base.log").read_text().splitlines()
    if line.startswith(("train_", "val_", "test_"))
)
out = []
M = Path("manifests/s1b_v1")
for name in [
    "early",
    "train10k",
    "train_nonoverlap",
    "train30k",
    "train100k",
    "early_val",
    "validation",
    "expert_test",
]:
    q = read(M / (name + ".json"))
    rr = q["episodes"]
    for suite in ["all", "libero_spatial", "libero_object", "libero_goal", "libero_10"]:
        rows = [r for r in rr if suite == "all" or r["suite"] == suite]
        steps = sum(int(r["steps"]) for r in rows)
        extra = sum(
            len(q.get("extra", {}).get(r["key"], {}).get("rows", [])) for r in rows
        )
        n = sum(int(r["chunks"]) for r in rows)
        out.append(
            dict(
                release=name,
                suite=suite,
                split=rows[0]["split"],
                episodes=len(rows),
                tasks=len({(r["suite"], r["task"]) for r in rows}),
                chunks=n + extra,
                extra=extra,
                unique_steps=steps,
                valid_occurrences=steps + 8 * extra,
                masked=8 * n - steps,
            )
        )
with open("tables/s1b_releases.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=out[0].keys())
    w.writeheader()
    w.writerows(out)
Path("diagnostics/s1b_rates.json").write_text(json.dumps(perf, indent=2))
print(perf)
