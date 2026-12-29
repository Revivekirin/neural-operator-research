#!/usr/bin/env python3
"""Compare a checkout's frozen implementation and registries to Stage 7-B."""

import csv, json, re, subprocess
from pathlib import Path
from nor.common.data import Store, PROJECT, sha, require

root = Path(__file__).resolve().parents[1]


def rows(name):
    with (root / "research_index" / name).open() as f:
        return list(csv.DictReader(f))


def audit(s):
    source = rows("SOURCE_PATH_MAPPING.csv")
    for r in source:
        require(
            sha(root / r["candidate"])
            == r["sha256"]
            == s.record(PROJECT + r["original"])[3],
            r["candidate"],
        )
    models = rows("MODEL_REGISTRY.csv")
    ids = {r["id"] for r in models}
    for name in ["EXPERIMENT_REGISTRY.csv", "RESEARCH_COVERAGE.csv"]:
        require(ids <= {r["id"] for r in rows(name)}, name)
    for r in models:
        if not r["checkpoint"]:
            continue
        if r["id"] == "OFT":
            manifest = json.loads((s.backup / "redownload_manifest.json").read_text())
            require(
                any(
                    v["sha256"] == r["sha256"] and v["exclude"]
                    for m in manifest.values()
                    for v in m["files"].values()
                ),
                "Missing OFT recovery",
            )
        else:
            require(s.record(PROJECT + r["checkpoint"])[3] == r["sha256"], r["id"])
    git = subprocess.check_output(
        ["git", "-C", root, "ls-tree", "-r", "--name-only", "HEAD", "original/"],
        text=True,
    ).splitlines()
    paths = {k.removeprefix(PROJECT) for k in s.paths(PROJECT)}
    missing = sorted(
        k
        for k in paths
        if k.startswith(
            (
                "models/",
                "adapters/",
                "scripts/",
                "tests/",
                "configs/",
                "manifests/",
                "datasets/",
            )
        )
        and k.endswith((".py", ".sh", ".sha256", ".yaml", ".json"))
        and "original/" + k not in git
    )
    assumptions = {}
    patterns = dict(
        cuda=r"cuda|bfloat16|fused=True",
        server="/home/|/opt/|/tmp/",
        siblings="track_b|libero_operator_analysis|RLinf",
        linux=r"fcntl|osmesa|nvidia-smi|flock",
        serialization=r"torch\.load|allow_pickle=True",
    )
    for key, pattern in patterns.items():
        assumptions[key] = {}
        for name in git:
            if not name.endswith((".py", ".sh", "/run", "b_launch")):
                continue
            lines = [
                i
                for i, l in enumerate((root / name).read_text().splitlines(), 1)
                if re.search(pattern, l, re.I)
            ]
            if lines:
                assumptions[key][name] = lines
    return dict(
        tracked_reference=len(git),
        python=sum(x.endswith(".py") for x in git),
        verified_mapping=len(source),
        models=len(ids),
        missing=missing,
        assumption_lines=assumptions,
    )


if __name__ == "__main__":
    print(json.dumps(audit(Store()), indent=2))
