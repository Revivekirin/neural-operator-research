"""Build an auditable split index without launching a VLA."""

from pathlib import Path
import torch, os, json, hashlib, csv, statistics, platform

R = Path(os.environ["AO_ROOT"])


def read(p):
    return json.loads(p.read_text())


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


cfg = read(R / "configs/stage0.json")
hub = read(Path("manifests/hub.json"))
sources = read(Path("manifests/episodes.json"))
cache = []
times = []
groups = {}
for f in sorted(
    f
    for split in ("train", "val", "test")
    for f in (R / "feature_cache" / split).glob("*.pt")
):
    z = torch.load(f, weights_only=True, map_location="cpu")
    m = z["meta"]
    n = len(z["boundary"])
    assert z["sha"] == sources[z["path"]]["sha256"] and z["config"] == cfg
    assert (
        m["stage"] == f.parent.name and m["key"] == f.stem and m["method"] == "frozen"
    )
    assert z["history"].shape == (n, 8, 30) and z["proprio"].shape == (n, 8)
    assert z["valid"].sum() == m["steps"] and z["normalized"].shape == (n, 8, 7)
    identity = (m["original"], m["state"])
    assert groups.setdefault(identity, m["stage"]) == m["stage"]
    times.extend(z["query_ms"].tolist())
    cache.append(
        dict(
            split=m["stage"],
            key=m["key"],
            suite=m["suite"],
            original=m["original"],
            category=m["category"],
            state=m["state"],
            task=m["task"],
            queries=n,
            steps=m["steps"],
            success=m["success"],
            cache=str(f.relative_to(R)),
            bytes=f.stat().st_size,
            sha256=digest(f),
            source=z["path"],
            source_sha256=z["sha"],
        )
    )
assert len(cache) == 70 and len(times) == 1419
with (R / "tables/features.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=cache[0].keys())
    w.writeheader()
    w.writerows(cache)
log = (R / "experiments/cache0.log").read_text().splitlines()
jobs = [json.loads(x) for x in log if x.startswith("{")]
assert {x["key"] for x in jobs} == {x["key"] for x in cache}
wall = sum(x["wall_s"] for x in jobs)
stats = dict(
    queries=len(times),
    median_ms=statistics.median(times),
    p95_ms=sorted(times)[int(0.95 * len(times))],
    seconds=wall,
    qps=len(times) / wall,
    peak_bytes=max(x["peak"] for x in jobs),
    cache_bytes=sum(x["bytes"] for x in cache),
    load_s=float(next(x for x in log if x.startswith("load_seconds")).split()[-1]),
)
print(stats)
runs = [read(p) for p in sorted((R / "experiments").glob("libero*.json"))]
assert len(runs) == 3 and all(x["commands_identical"] for x in runs)
import subprocess

repos = {
    p: subprocess.check_output(["git", "-C", p, "rev-parse", "HEAD"], text=True).strip()
    for p in [
        ".runtime/base",
        ".runtime/plus",
        "../track_b/.runtime/oft",
        "../track_b/.runtime/transformers",
        "../../../RLinf",
    ]
}
import importlib.metadata as im

env = {
    k: im.version(k)
    for k in [
        "torch",
        "numpy",
        "robosuite",
        "mujoco",
        "timm",
        "tensorflow-cpu",
        "tokenizers",
    ]
}
env.update(
    python=platform.python_version(),
    cuda=torch.version.cuda,
    transformers_source="4.40.1 OFT fork",
)
manifest = dict(
    stage=0,
    date_utc="2026-12-29",
    window="2026-12-29 through 2026-12-30, cutoff time unconfirmed",
    root=str(R),
    dependency_root=str(Path.cwd()),
    repos_relative_to_dependency_root=repos,
    environment=env,
    checkpoint=hub["id"],
    revision=hub["sha"],
    weights=read(R / "manifests/verified_weights.json"),
    config=cfg,
    config_sha256=digest(R / "configs/stage0.json"),
    index="tables/features.csv",
    index_sha256=digest(R / "tables/features.csv"),
    splits={
        s: dict(
            episodes=sum(x["split"] == s for x in cache),
            queries=sum(x["queries"] for x in cache if x["split"] == s),
        )
        for s in ["train", "val", "test"]
    },
    bench=stats,
    rollouts=runs,
    replay=read(R / "diagnostics/head_replay.json"),
    registry="tables/experiment_registry.csv",
    catalog="tables/catalog.csv",
    training="NOT RUN",
)
(R / "manifests/research_manifest.json").write_text(json.dumps(manifest, indent=2))
