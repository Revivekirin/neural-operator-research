"""Write a portable, read-only checksum list for the Stage 2 handoff."""

from pathlib import Path
import csv, json, hashlib, os

R = Path(__file__).resolve().parents[1]
os.chdir(R)
M = Path("manifests/s1b_v1")


def read(p):
    return json.loads(p.read_text())


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for buf in iter(lambda: f.read(4194304), b""):
            h.update(buf)
    return h.hexdigest()


def immutable(p, data):
    if p.exists():
        assert p.read_bytes() == data, p
    else:
        with p.open("xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        p.chmod(0o444)


info = read(Path("experiments/s1b_v1/storage.json"))
assert info["failed_or_missing"] == 0 and info["extra_chunks"] == 71988
progress = list(csv.DictReader(open("tables/feature_extraction_progress.csv")))
assert len(progress) == 132 and all(x["status"] == "VERIFIED" for x in progress)
files = {}
for name in ("train100k", "expert_test", "validation"):
    m = read(M / (name + ".json"))
    for r in m["episodes"]:
        files[r["path"]] = r["sha256"]
        files[r["oft"]] = r["oft_sha"]
    for row in m["extra"].values():
        files[row["path"]] = row["sha256"]
for r in csv.DictReader(open("tables/features.csv")):
    files[r["cache"]] = r["sha256"]
assert len(files) == 4813
release = []
for name in [
    "early",
    "early_val",
    "train10k",
    "train_nonoverlap",
    "train30k",
    "train100k",
    "validation",
    "expert_test",
]:
    path = M / (name + ".json")
    v = read(path)
    release.append(
        dict(
            name=name,
            episodes=len(v["episodes"]),
            chunks=v["chunks"],
            sha256=digest(path),
        )
    )
immutable(
    M / "release.json",
    (
        json.dumps(
            dict(
                version="s1b_v1",
                sets=release,
                feature_files=len(files),
                feature_bytes=sum(Path(p).stat().st_size for p in files),
                plan=digest(M / "plan.json"),
                checkpoint=read(Path("manifests/research_manifest.json"))["revision"],
            ),
            indent=2,
        )
        + "\n"
    ).encode(),
)
for pattern in [
    "README.md",
    "run",
    "configs/*.json",
    "scripts/*.py",
    "scripts/b_launch",
    "scripts/b_*.sh",
    "tests/*.py",
    "datasets/*.py",
    "tables/*.csv",
    "reports/*.md",
    "diagnostics/*.json",
    "checkpoints/s1b*.pt",
    "manifests/*.json",
    "manifests/expert/*",
    "manifests/s1b_v1/*.json",
    "experiments/s1b_v1/*.json",
    "experiments/s1b_v1/monitor.jsonl",
    "experiments/s1b_v1/*.log",
]:
    for p in Path(".").glob(pattern):
        if p.is_file():
            files[str(p)] = digest(p)
immutable(
    M / "handoff.sha256",
    "".join(f"{h}  {p}\n" for p, h in sorted(files.items())).encode(),
)
print(len(files), sum(Path(p).stat().st_size for p in files))
