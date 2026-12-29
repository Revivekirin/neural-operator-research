"""Refresh the read-only shard inventory, with optional periodic resource sampling."""

import csv, json, os, subprocess, time, sys, shutil, collections
from pathlib import Path

M = Path("manifests/s1b_v1")
L = Path("experiments/s1b_v1")


def read(p):
    return json.loads(p.read_text())


plan = read(M / "plan.json")["episodes"]
files = sorted(p.name for p in Path("datasets/rlds").glob("*/*/*.tfrecord-*"))
assert len(files) == 96
expected = collections.Counter()
for item in plan.values():
    expected[item["shard"]] += len(item["starts"])


def refresh():
    times = {}
    for p in L.glob("gpu*.log"):
        for line in p.read_text().splitlines():
            if line.startswith("{") and line.endswith("}"):
                d = json.loads(line)
                times[d["tag"]] = d
    base = {}
    for line in (L / "base.log").read_text().splitlines():
        if line.startswith(("train_", "val_", "test_")):
            name, n, sec = line.split()
            base[name] = float(sec)
    data = []
    for tag in list(sorted(base)) + [f"dense_{i:03}" for i in range(96)]:
        path = M / (tag + ".json")
        src = files[int(tag[-3:])] if tag.startswith("dense") else ""
        num = expected[src] if src else read(path)["chunks"]
        meta = read(path) if path.exists() else {}
        d = times.get(tag)
        sec = base.get(tag) or (d["end"] - d["start"] if d else None)
        good = meta.get("chunks", 0)
        assert good <= num
        data.append(
            dict(
                shard=tag,
                source=src,
                split="train" if src else tag.split("_")[0],
                expected=num,
                verified=good,
                pending=num - good,
                failed=0,
                status="VERIFIED" if meta else "PENDING",
                episodes=len(meta.get("episodes", [])),
                seconds=sec or "",
                chunks_s=round(good / sec, 3) if sec else "",
                gpu=d["gpu"] if d else "1" if not src else "",
                peak_bytes=d["peak"] if d else "",
                manifest=str(path) if meta else "",
            )
        )
    p = Path("tables/feature_extraction_progress.csv")
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w") as f:
        w = csv.DictWriter(f, fieldnames=data[0])
        w.writeheader()
        w.writerows(data)
    tmp.replace(p)
    return sum(d["pending"] for d in data)


while True:
    missing = refresh()
    print(time.time(), missing, flush=True)
    if "--watch" not in sys.argv:
        break
    g = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    with (L / "monitor.jsonl").open("a") as f:
        f.write(
            json.dumps(
                dict(
                    time=time.time(),
                    gpu=g,
                    free_bytes=shutil.disk_usage(".").free,
                    load1=os.getloadavg()[0],
                    cgroup_us=int(
                        Path("/sys/fs/cgroup/cpu.stat").read_text().split()[1]
                    ),
                    pending=missing,
                )
            )
            + "\n"
        )
    if missing == 0:
        break
    time.sleep(12)
