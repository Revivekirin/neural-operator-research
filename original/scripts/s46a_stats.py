"""Summarize measured coverage without training. All branches stay grouped by task."""

from pathlib import Path
import csv, json, hashlib, collections
import numpy as np

R = Path(__file__).resolve().parents[1]


def read(key):
    with open(R / "tables" / f"stage46a_{key}.csv") as f:
        return list(csv.DictReader(f))


def count(rs, k):
    return dict(collections.Counter(r[k] for r in rs))


def summarize():
    rows = read("physical_conditions")
    states = read("dataset_inventory")
    pairs = read("matched")
    print("sources", count(states[::6], "suite"), count(states[::6], "split"))
    print(
        "states",
        count(states, "initial_contact"),
        count(states, "grasp"),
        count(states, "command_axis"),
        count(states, "signed_amplitude"),
        count(states, "sine_cycles"),
    )
    print("targets", count(states[::6], "target"))
    print("any grasp", sum(int(r["source_grasp_ticks"]) > 0 for r in states[::6]))
    print("transport", count([r for r in states if r["phase"] == "transport"], "grasp"))
    for key in (
        "all",
        "train",
        "validation",
        "test",
        "interpolation",
        "extrapolation",
        "shift",
        "reserved",
    ):
        group = [r for r in rows if r["protocol"] == key or key == "all"]
        print(
            key,
            len(group),
            *[
                sum(int(r[k]) for r in group)
                for k in ["contact", "saturated", "torque_limited"]
            ],
        )
    for k in ["hz", "duration_s", "family", "shift"]:
        print(k, count(rows, k))
    for k in ["mass", "friction", "gain", "limit", "combined", "clip", "late", "zero"]:
        p = [r for r in pairs if r["shift"] == k or r["treatment"] == k]
        print(
            k,
            len(p),
            sum(float(r["max_mm"]) > 1e-6 for r in p),
            np.median([float(r["max_mm"]) for r in p]),
            max(float(r["max_mm"]) for r in p),
            sum(
                r["control_limited"] == "0" and r["treatment_limited"] == "1" for r in p
            ),
        )
    print(
        "intervals",
        sum(int(r["ticks"]) for r in rows),
        "commands",
        sum(int(r["steps"]) for r in rows),
    )
    for p in [
        "manifests/execution_operator.json",
        "manifests/execution_operator_v2.json",
    ]:
        m = json.loads((R / p).read_text())
        for f, h in {**m["files"], **m["tables"]}.items():
            assert hashlib.sha256((R / f).read_bytes()).hexdigest() == h, f
    for line in (R / "diagnostics/stage45/checkpoint.sha256").read_text().splitlines():
        h, p = line.split()
        assert hashlib.sha256((R / p).read_bytes()).hexdigest() == h, p
    print("v1/v2 data and index hashes plus Stage 4-5 weights verified")


if __name__ == "__main__":
    summarize()
