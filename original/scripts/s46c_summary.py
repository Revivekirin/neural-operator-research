import csv, numpy as np
from pathlib import Path

R = Path(__file__).resolve().parents[1]


def read(k):
    return list(csv.DictReader(open(R / f"tables/stage46c_{k}.csv")))


g = {(r["partition"], r["model"], r["group"]): r for r in read("means")}


def val(m, k="test", p="development", metric="tcp_mm"):
    return float(g[p, m, k][metric])


p = read("physical_consistency")
rec = read("recursion")


def ph(m, k):
    return np.mean(
        [float(r[k]) for r in p if r["model"] == m and r["partition"] == "development"]
    )


def rr(m, t):
    return np.mean(
        [
            float(r["tcp_mm"])
            for r in rec
            if r["partition"] == "development"
            and r["model"] == m
            and r["mode"] == t
            and r["hz"] in ("10", "20", "50")
        ]
    )


ms = sorted(set(k[1] for k in g))
for m in ms:
    print(
        m,
        *np.round(
            [
                val(m, k)
                for k in [
                    "validation",
                    "test",
                    "v1",
                    "family_sine",
                    "interpolation",
                    "extrapolation",
                    "duration1.6",
                ]
            ]
            + [val(m, k, "confirm") for k in ["test", "source_46", "source_47"]]
            + [ph(m, k) for k in ["leak_mean_mm", "kin_mrad", "ms_400"]],
            4,
        ),
    )
for m in [m for m in ms if "+" in m]:
    print(
        "rec",
        m,
        *np.round(
            [rr(m, k) for k in ["direct", "recursive"]]
            + [val(m, metric="sd"), val(m, "test", "confirm", "sd")],
            4,
        ),
    )
au = read("convergence")
ex = [r for r in au if r["extended"] == "1"]
print(
    len(ex),
    sum(float(r["new_step"]) > 400 for r in ex),
    sum(float(r["new_step"]) == 800 for r in ex),
    sum(float(r["new_step"]) > 400 and r["selected400"] == "1" for r in ex),
)
for m in [
    "A",
    "E",
    "mech+causal",
    "mech+velocity",
    "mech+accel",
    "mech+force",
    "osc+causal",
]:
    print(
        m,
        *np.round(
            [
                val(m, k)
                for k in [
                    "contact1",
                    "contact0",
                    "limit1",
                    "limit0",
                    "shift_mass",
                    "shift_friction",
                    "shift_gain",
                    "shift_limit",
                    "shift_combined",
                ]
            ]
            + [
                val(m, metric=k)
                for k in ["q_rad", "dq_rad_s", "angle_deg", "final_mm", "max_mm"]
            ],
            4,
        ),
    )
