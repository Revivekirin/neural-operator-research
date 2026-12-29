import csv, numpy as np
from pathlib import Path

R = Path(__file__).resolve().parents[1]


def read(f):
    return list(csv.DictReader(open(R / f"tables/stage46b_{f}.csv")))


A = {(r["model"], r["budget"], r["group"]): r for r in read("means")}


def value(m, g, b="full", k="tcp_mm"):
    return float(A[m, b, g][k])


models = sorted({m for m, b, g in A if b == "full"})
physical = read("physical_consistency")


def summary(columns):
    print("model", *columns)
    for m in models:
        print(m, *[round(value(m, k), 3) for k in columns])


if __name__ == "__main__":
    summary(
        "validation test source_only sine_seen_amp amp_high interpolation extrapolation duration1.6 v1".split()
    )
    summary(
        "contact1 contact0 sat1 limit1 shift_mass shift_friction shift_limit shift_gain shift_combined".split()
    )
    for m in models:
        p = [r for r in physical if r["model"] == m and r["budget"] == "full"]
        print(
            m,
            *[
                round(np.mean([float(r[k]) for r in p]), 5)
                for k in ("leak_mm", "clip_gap_mm", "test_kin_mrad")
            ],
            round(value(m, "test", k="tcp_sd"), 3),
        )
