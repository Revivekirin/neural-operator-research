"""Build tables after collection. Default mode verifies existing inventory before reading data."""

import csv, hashlib, json, sys
from pathlib import Path
from collections import Counter
import numpy as np

R = Path(__file__).resolve().parents[1]
D = R / "datasets/execution_operator"
M = R / "manifests/execution_operator.json"


def rel(p):
    return str(p.relative_to(R))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def table(name, rows):
    p = R / "tables" / ("execution_" + name + ".csv")
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return p


paths = sorted(p for p in D.glob("task*/*") if p.suffix in (".npz", ".json"))
hashes = {rel(p): sha(p) for p in paths}
assert len(paths) == 460
if M.exists():
    old = json.loads(M.read_text())
    assert hashes == old["files"], (
        "Data changed. Check against existing manifest before rebuilding."
    )
    for p, h in old["tables"].items():
        assert sha(R / p) == h
states = []
rows = []
pairs = []
norm = lambda v: np.linalg.norm(v, axis=-1)
for i in (0, 1, 2, 4):
    root = D / f"task{i}"
    a = json.loads((root / "audit.json").read_text())
    for p, h in a["sources"].items():
        if (R / p).exists():
            assert sha(R / p) == h
    for phase in "free approach pregrasp contact transport placement".split():
        path = root / (phase + ".npz")
        x = dict(np.load(path))
        sid = f"{i}_{phase}"
        ref = None
        for hz in (20, 10):
            m = a[str(hz)]
            assert m["period"] == 1 / hz and m["dt"] == 0.002
            n = hz * 2 // 5
            idx = np.arange(0, 201, 200 // n)
            data = {}
            for (
                name
            ) in "constant early late clip ramp piecewise sine oft integrated".split():
                p = root / f"{phase}_{hz}_{name}.npz"
                with np.load(p) as f:
                    z = dict(f)
                assert all(np.isfinite(v).all() for v in z.values())
                if ref is None:
                    ref = z
                for k in [
                    "time",
                    "qpos",
                    "qvel",
                    "objects",
                    "tcp",
                    "twist",
                    "orientation",
                    "gripper_state",
                ]:
                    np.testing.assert_array_equal(z[k][0], ref[k][0])
                np.testing.assert_allclose(
                    z["time"],
                    x["integration"][0] + 0.002 * np.arange(201),
                    atol=1e-12,
                    rtol=0,
                )
                u = z["command"]
                sat = z["saturation"]
                assert u.shape == (n, 7) and np.array_equal(sat, np.abs(u[:, :6]) > 1)
                np.testing.assert_array_equal(u.clip(-1, 1), z["clipped"])
                np.testing.assert_array_equal(z["boundary"], np.arange(n) == 0)
                stats = m["stats"]
                low, high = [np.array(stats[k][:6]) for k in ["q01", "q99"]]
                np.testing.assert_allclose(
                    low + (z["requested"][:, :6] + 1) * (high - low + 1e-8) / 2,
                    u[:, :6],
                    atol=2e-7,
                )
                np.testing.assert_array_equal(
                    -np.sign(2 * z["decoded"][:, 6] - 1), u[:, 6]
                )
                np.testing.assert_array_equal(
                    z["joint_force"][:, m["arm_dof"]], z["ctrl"][:, :7]
                )
                assert not z["qfrc_applied"].any() and not z["xfrc_applied"].any()
                tcp = z["tcp"]
                delta = np.diff(tcp[idx], axis=0)
                target = z["goal"] - tcp[idx[:-1]]
                np.testing.assert_allclose(
                    target, 0.05 * z["clipped"][:, :3], atol=1e-9
                )
                off = z["contact_offset"]
                geom = z["contact_geom"]
                assert (
                    off[0] == 0
                    and off[-1] == len(geom) == len(z["wrench"])
                    and (np.diff(off) >= 0).all()
                )
                grip = np.isin(geom, m["gripper_geoms"]).any(1)
                hit = grip & np.isin(geom, m["target_geoms"]).any(1)
                fn = np.bincount(
                    np.repeat(np.arange(200), np.diff(off)),
                    weights=z["wrench"][:, 0] * hit,
                    minlength=200,
                )
                if hz == 20 and name == "constant":
                    states.append(
                        dict(
                            state=sid,
                            task=a["task"],
                            phase=phase,
                            step=int(x["step"]),
                            time_s=z["time"][0],
                            grasp=int(x["grasp"][0]),
                            initial_contact=int(fn[0] > 0),
                            initial_normal_N=fn[0],
                            tcp_target_distance_mm=1000
                            * norm(tcp[0] - z["objects"][0, 0, :3]),
                            oft_step=x["donor_step"][0],
                            integrated_step=x["donor_step"][1],
                            file=rel(path),
                        )
                    )
                flags = [
                    k
                    for k, v in [
                        ("state", i == 4),
                        ("function", name == "sine"),
                        ("frequency", hz == 10),
                    ]
                    if v
                ]
                rows.append(
                    dict(
                        state=sid,
                        phase=phase,
                        hz=hz,
                        family=name,
                        split="+".join(flags) or "train",
                        file=rel(p),
                        steps=n,
                        saturated_steps=sat.any(1).sum(),
                        initial_contact=int(fn[0] > 0),
                        contact_ticks=(fn > 0).sum(),
                        peak_normal_N=fn.max(),
                        any_gripper_contact=int(grip.any()),
                        peak_arm_Nm=abs(z["ctrl"][:, :7]).max(),
                        arm_clip_ticks=(z["osc_torque"] != z["ctrl"][:, :7])
                        .any(1)
                        .sum(),
                        first_goal_x_mm=1000 * target[0, 0],
                        first_actual_x_mm=1000 * delta[0, 0],
                        sum_goal_x_mm=1000 * target[:, 0].sum(),
                        net_x_mm=1000 * (tcp[-1, 0] - tcp[0, 0]),
                        mean_tracking_mm=1000 * norm(z["goal"] - tcp[idx[1:]]).mean(),
                    )
                )
                data[name] = tcp
                if name in ("early", "late", "constant"):
                    assert not sat.any()
                    np.testing.assert_allclose(target.sum(0), [0.04, 0, 0], atol=1e-12)
                    if name == "constant":
                        other = u[:, 1:]
                    else:
                        np.testing.assert_array_equal(other, u[:, 1:])
            diff = 1000 * norm(data["early"] - data["late"])
            pairs.append(
                dict(
                    state=sid,
                    hz=hz,
                    initial_contact=states[-1]["initial_contact"],
                    max_mm=diff.max(),
                    mid_mm=diff[100],
                    end_mm=diff[-1],
                )
            )
assert (len(states), len(rows), len(pairs)) == (24, 432, 48)
counts = Counter(r["split"] for r in rows)
tables = [
    table("state_inventory", states),
    table("response", rows),
    table("equal_pairs", pairs),
]
manifest = dict(
    version=1,
    files=hashes,
    tables={rel(p): sha(p) for p in tables},
    states=len(states),
    responses=len(rows),
    splits=counts,
    holdouts=dict(state="task4", function="sine", frequency="10 Hz"),
    contact="positive gripper-target normal force",
    dt=0.002,
    horizon=0.4,
    source="Protocol C LIBERO Object state 0, tasks 0 1 2 4",
    state_spec="mjSTATE_INTEGRATION",
    units="SI, world frame except local contact wrench",
    schema="reports/stage4_execution_assets.md",
)
if M.exists():
    assert old == manifest
else:
    M.write_text(json.dumps(manifest, indent=2) + "\n")
print(counts)
for hz in [20, 10]:
    s = [p for p in pairs if p["hz"] == hz]
    for k in ["max_mm", "mid_mm", "end_mm"]:
        print(hz, k, np.percentile([p[k] for p in s], [0, 50, 100]))
    print(
        "clip first x",
        np.median(
            [
                r["first_actual_x_mm"]
                for r in rows
                if r["family"] == "clip" and r["hz"] == hz
            ]
        ),
    )
print(
    "contact states",
    sum(s["initial_contact"] for s in states),
    "saturation",
    sum(r["saturated_steps"] for r in rows),
)
