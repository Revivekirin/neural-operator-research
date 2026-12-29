#!/usr/bin/env python3
"""Create an independent, data-only regression fixture without unpacking the entire archive."""

import argparse
from pathlib import Path
from nor.common.data import Store, PROJECT, require
from nor.loaders import examples


def paths(store):
    files = set()
    for split in ("validation", "train_nonoverlap"):
        name = f"manifests/s1b_v1/{split}.json"
        files.add(name)
        for r in store.json(name)["episodes"]:
            files.add(r["path"])
            files.add(r["oft"])
    files.update(
        [
            "datasets/execution_operator/task0/approach.npz",
            "datasets/execution_operator_v2/s00/approach.npz",
            "manifests/stage46c_confirmation.json",
            "manifests/stage6_evaluation.json",
            "tables/stage6_task_results.csv",
            "research_index/episodes.csv",
            "tables/stage2b_oracle.csv",
            "tables/stage46c_means.csv",
            "diagnostics/stage46c/confirm/coeff.npz",
            "diagnostics/stage45/pred/arx-0-0-96.npz",
            "diagnostics/stage45/pred/linear-0-0-96.npz",
            "diagnostics/stage46b/pred/kernel_full_42.npy",
            "diagnostics/stage4_integrated/predictions/prior_step_qr_4_42_B.pt",
            "diagnostics/stage4_integrated/predictions/adaptive_4_42_full.pt",
        ]
    )
    files.update(
        r["trace"]
        for r in store.rows("research_index/episodes.csv")
        if r["stage"] == "s6" and r["panel"] in ("confirm", "pilot")
    )
    for k in ("45", "46b", "46c/confirm"):
        files.update(
            "diagnostics/stage" + k + "/" + f for f in ["rows.json", "data.npz"]
        )
    for p in [
        "checkpoints/stage2b/",
        "checkpoints/stage4_conditioned/step_qr_4_42_B/",
        "checkpoints/stage4_adaptive/step_conditioned_4_42_B/",
        "checkpoints/stage4_adaptive/step_warp_4_42_B/",
        "checkpoints/stage4_integrated/adaptive_4_42_full/",
        "checkpoints/stage45/",
        "checkpoints/stage46b/",
        "checkpoints/stage46c/",
        "diagnostics/stage46c/confirm/pred/",
        "diagnostics/training_snapshots/",
    ]:
        files.update(
            path.removeprefix(PROJECT)
            for path in store.paths(PROJECT + p)
            if path.endswith((".npz", ".pt", ".npy")) and "/epoch" not in path
        )
    return [PROJECT + f for f in sorted(files)] + list(examples(store))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    s = Store()
    require(not args.destination.exists(), "Use a new directory")
    files = paths(s)
    print(
        "Extracting",
        len(files),
        "files, bytes",
        sum(s.record(f)[2] for f in files),
        flush=True,
    )
    s.extract(files, args.destination)
