import numpy as np, json, csv, hashlib, concurrent.futures
from pathlib import Path
from scipy.spatial.transform import Rotation as Rot

R = Path(__file__).resolve().parents[1]
D = R / "diagnostics/stage46b"


def rows(f):
    return list(csv.DictReader(open(R / "tables" / f)))


levels = {
    r["state"]: abs(float(r["signed_amplitude"]))
    for r in rows("stage46a_dataset_inventory.csv")
}
manifest = {}
for s in ("", "_v2"):
    a = json.load(open(R / f"manifests/execution_operator{s}.json"))
    manifest.update(a["files"])
    for p, h in a["tables"].items():
        assert hashlib.sha256((R / p).read_bytes()).hexdigest() == h


def collect(r):
    p = R / r["file"]
    s = p.with_name(r["phase"] + ".npz")
    for f in (s, p):
        assert (
            hashlib.sha256(f.read_bytes()).hexdigest()
            == manifest[str(f.relative_to(R))]
        )
    with np.load(s) as x, np.load(p) as z:
        ori = z["orientation"][::5]
        tcp = z["tcp"][::5]
        w = z["twist"][::5]
        q = z["qpos"][::5]
        v = z["qvel"][::5]
        rot = lambda a: Rot.from_matrix(a).as_rotvec()
        init = np.r_[
            q[0, :9],
            v[0, :9],
            tcp[0],
            ori[0].flatten(),
            w[0],
            x["gripper"],
            x["osc_goal_pos"] - tcp[0],
            rot(x["osc_goal_ori"] @ ori[0].T),
            x["osc_initial_joint"],
        ]
        y = np.c_[q[:, :7], v[:, :7], tcp, rot(ori @ ori[0].T), w[:, 3:]]
        u = z["command"]
        h = 100 // int(r["hz"])
        L = len(u) * h
        assert len(y) == L + 1 and L in (40, 80, 160)
        np.testing.assert_allclose(np.diff(z["time"][::5]), 0.01, atol=1e-12)
        np.testing.assert_allclose(
            z["goal"] - tcp[:-1:h], np.clip(u[:, :3], -1, 1) * 0.05, atol=1e-9
        )
        torque = z["osc_torque"].reshape(L, 5, 7)
        a = np.argmax(abs(torque), 1)
        peak = np.take_along_axis(torque, a[:, None], 1)[:, 0]

        def pad(x):
            return np.pad(x, ((0, 160 - L), (0, 0)))

        return init, pad(y[1:] - y[0]), pad(np.repeat(u, h, 0)), L, h, pad(peak)


if __name__ == "__main__":
    items = []
    for r in rows("stage46a_physical_conditions.csv"):
        if int(r["source"]) in (46, 47) or r["protocol"] == "reserved":
            continue
        fam = r["family"]
        amp = levels[r["state"]] == 0.18 and fam not in (
            "policy",
            "pulse",
            "clip",
            "zero",
        )
        if r["split"] != "test" and (amp or fam == "sine"):
            continue
        r.update(amp_hold=int(amp), family_hold=int(fam == "sine"), dataset="v2")
        items.append(r)
    for r in rows("execution_response.csv"):
        r.update(
            source="v1_" + r["state"].split("_")[0],
            dataset="v1",
            protocol="external",
            split="external",
            shift="nominal",
            duration_s="0.4",
            contact=int(int(r["contact_ticks"]) > 0),
            saturated=int(int(r["saturated_steps"]) > 0),
            torque_limited=int(int(r["arm_clip_ticks"]) > 0),
            amp_hold=0,
            family_hold=0,
        )
        items.append(r)
    with concurrent.futures.ProcessPoolExecutor(8) as pool:
        arrays = [np.array(x) for x in zip(*pool.map(collect, items, chunksize=25))]
    np.savez(D / "data.npz", **dict(zip(["X", "Y", "U", "L", "H", "tau"], arrays)))
    (D / "rows.json").write_text(json.dumps(items, indent=1))
    from collections import Counter

    print(Counter(r["protocol"] for r in items))
