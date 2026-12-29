from pathlib import Path
import numpy as np, csv, json, hashlib
from scipy.spatial.transform import Rotation as Rot

R = Path(__file__).resolve().parents[1]
D = R / "diagnostics/stage45"
M = json.loads((R / "manifests/execution_operator.json").read_text())
for f, h in {**M["files"], **M["tables"]}.items():
    assert hashlib.sha256((R / f).read_bytes()).hexdigest() == h
rows = list(csv.DictReader(open(R / "tables/execution_response.csv")))
pairs = [j for j, r in enumerate(rows) if r["family"] == "late"]
xs = []
ys = []
us = []
vel = []
schema = {}


def check(f, name):
    sig = {k: [str(f[k].dtype), list(f[k].shape)] for k in sorted(f)}
    for k in ("contact_geom", "wrench", "contact_frame", "contact_pos"):
        if k in sig:
            sig[k][1][0] = "ncontact"
    if "phase" in sig:
        sig["phase"][0] = "unicode"
    assert schema.setdefault(name, sig) == sig, (
        name,
        j,
        [
            (k, v, schema[name].get(k))
            for k, v in sig.items()
            if v != schema[name].get(k)
        ],
    )


def logrot(A):
    return Rot.from_matrix(A).as_rotvec()


for j, r in enumerate(rows + [rows[i] for i in pairs]):
    p = R / r["file"]
    src, phase = r["state"].split("_")
    hz = int(r["hz"])
    if r["split"] == "train" and src == "2":
        r["split"] = "validation"
    a = json.loads((p.parent / "audit.json").read_text())
    with np.load(p.with_name(phase + ".npz")) as f:
        x = dict(f)
    if j >= 432:
        p = D / "zero" / f"{src}_{p.name}"
    with np.load(p) as f:
        z = dict(f)
    check(x, "snapshot")
    check(z, ("response" if j < 432 else "probe") + str(hz) + r["family"])
    assert z["time"][0] == x["integration"][0] and x["osc_control_freq"] == 20
    np.testing.assert_allclose(np.diff(z["time"]), 0.002, atol=1e-12)
    n = 500 // hz
    u = z["command"]
    clip = u.clip(-1, 1)
    if j < 432:
        np.testing.assert_array_equal(z["clipped"], clip)
        assert int(r["saturated_steps"]) == (abs(u[:, :6]) > 1).any(1).sum()
        assert (
            int(r["arm_clip_ticks"])
            == (z["ctrl"][:, :7] != z["osc_torque"]).any(1).sum()
        )
        np.testing.assert_allclose(
            z["goal"] - z["tcp"][:-1:n], 0.05 * clip[:, :3], atol=1e-9
        )
        g = z["contact_geom"]
        m = a[str(hz)]
        hits = np.isin(g, m["target_geoms"]).any(1) & np.isin(
            g, m["gripper_geoms"]
        ).any(1)
        contact = (
            np.bincount(
                np.repeat(np.arange(200), np.diff(z["contact_offset"])),
                weights=hits * z["wrench"][:, 0],
                minlength=200,
            )
            > 0
        )
        assert (
            int(r["contact_ticks"]) == sum(contact)
            and int(r["initial_contact"]) == contact[0]
        )
    q = z["qpos"][::25, :7]
    v = z["qvel"][::25, :7]
    p0 = z["tcp"][0]
    o = z["orientation"][0]
    w = z["twist"][::25]
    xs.append(
        np.r_[
            z["qpos"][0, :9],
            z["qvel"][0, :9],
            p0,
            o.flatten(),
            w[0],
            x["gripper"],
            x["osc_goal_pos"] - p0,
            logrot(x["osc_goal_ori"] @ o.T),
            x["osc_initial_joint"],
        ]
    )
    y = np.c_[q, v, z["tcp"][::25], logrot(z["orientation"][::25] @ o.T), w[:, 3:]]
    ys.append(y[1:] - y[0])
    vel.append(np.r_[v[0], np.zeros(7), w[0, 3:], w[0, :3], np.zeros(3)])
    # ZOH and impulse at each real update, period and elapsed time in units of 50 ms
    h = 20 // hz
    held = np.repeat(clip, h, 0)
    age = np.arange(8) % h
    us.append(np.c_[held, held * (age == 0)[:, None], age, np.full(8, h)])
X, Y, U, V = map(np.array, (xs, ys, us, vel))
for i, j in enumerate(pairs):
    np.testing.assert_array_equal(X[j], X[i + 432])
    np.testing.assert_array_equal(U[j, :4], U[i + 432, :4])
    np.testing.assert_array_equal(Y[j, :4], Y[i + 432, :4])
for split in set(r["split"] for r in rows):
    group = {r["state"] for r in rows if r["split"] == split}
    train = {r["state"] for r in rows if r["split"] == "train"}
    if "state" in split or split == "validation":
        assert not group & train
    else:
        assert group >= train
assert {r["state"][0] for r in rows if "state" in r["split"]} == {"4"}
assert all(
    ("frequency" in r["split"]) == (r["hz"] == "10")
    and ("function" in r["split"]) == (r["family"] == "sine")
    for r in rows
)
np.savez(D / "data.npz", X=X, Y=Y, U=U, V=V, pairs=pairs)
(D / "schema.json").write_text(json.dumps(schema, indent=2))
(D / "rows.json").write_text(json.dumps(rows, indent=2))
print(X.shape, Y.shape, U.shape)
