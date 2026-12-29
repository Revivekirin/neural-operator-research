"""Read-only validation of v2 recordings. Only new index files are written."""

from pathlib import Path
import hashlib, csv, json, sys, collections, concurrent.futures
import numpy as np

R = Path(__file__).resolve().parents[1]
D = R / "datasets/execution_operator_v2"
F = R / "manifests/execution_operator_v2.json"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rel(p):
    return str(p.relative_to(R))


def load(p):
    with np.load(p, allow_pickle=False) as z:
        return dict(z)


def eq(a, b):
    np.testing.assert_array_equal(a, b)


def inspect(sid):
    root = D / f"s{sid:02}"
    m = json.loads((root / "done.json").read_text())
    assert m["sid"] == sid and m["dt"] == 0.002 and m["settings"]["nominal"]["mass"] > 0
    source = load(root / "source.npz")
    hashes = {rel(p): sha(p) for p in sorted(root.iterdir())}
    assert len(hashes) == 152
    inventory = []
    responses = []
    pairs = []
    for j, phase in enumerate(
        ("free", "approach", "pregrasp", "close", "lift", "transport")
    ):
        p = root / f"{phase}.npz"
        x = load(p)
        t = int(x["step"])
        ident = dict(
            source=sid,
            split=m["split"],
            suite=m["suite"],
            task=m["task"],
            target=m["target"],
            state=f"s{sid:02}_{phase}",
            phase=phase,
        )
        assert source["time"][t] == x["integration"][0]
        eq(x["grasp"], source["grasp"][t])
        inv = dict(
            **ident,
            seed=m["seed"],
            step=t,
            time_s=source["time"][t],
            file=rel(p),
            source_file=rel(root / "source.npz"),
            model_file=rel(root / "done.json"),
            integration_sha=hashlib.sha256(x["integration"].tobytes()).hexdigest(),
            grasp=int(x["grasp"]),
            source_grasp_ticks=int(sum(source["grasp"])),
            object_z_change_m=source["target"][t, 2] - source["target"][0, 2],
            **{f"q{i}": v for i, v in enumerate(source["qpos"][t, :7])},
        )
        cache = {}
        init = None
        for f in sorted(root.glob(phase + "_*.npz")):
            _, hz, family, shift = f.stem.split("_")
            hz = int(hz)
            z = load(f)
            assert all(np.isfinite(v).all() for v in z.values())
            u = z["command"]
            n = len(u)
            ticks = n * (500 // hz)
            assert ticks in (200, 400, 800) and m["periods"][str(hz)] == [
                1 / hz,
                500 // hz,
            ]
            assert hz in (5, 10, 20, 25, 50) and (
                hz == 20 or family in ("constant", "composite")
            )
            eq(z["qpos"][0], source["qpos"][t])
            eq(z["qvel"][0], source["qvel"][t])
            eq(z["gripper_state"][0], x["gripper"])
            if init is None:
                init = {k: z[k][0] for k in ["tcp", "twist", "orientation", "objects"]}
            for k, v in init.items():
                eq(z[k][0], v)
            np.testing.assert_allclose(
                z["time"],
                x["integration"][0] + np.arange(ticks + 1) * 0.002,
                rtol=0,
                atol=1e-11,
            )
            eq(z["saturation"], abs(u[:, :6]) > 1)
            eq(z["clipped"], u.clip(-1, 1))
            eq(z["boundary"], np.arange(n) == 0)
            np.testing.assert_allclose(
                z["goal"] - z["tcp"][: -1 : 500 // hz],
                z["clipped"][:, :3] * 0.05,
                atol=1e-9,
            )
            cfg = m["settings"][shift]
            lim = np.array(cfg["limit"])
            eq(z["ctrl"][:, :7], np.clip(z["osc_torque"], lim[:, 0], lim[:, 1]))
            eq(z["joint_force"][:, :7], z["ctrl"][:, :7])
            if family == "policy":
                eq(u, source["command"][t : t + n])
                for k in ("qpos", "qvel"):
                    eq(z[k][::25], source[k][t : t + n + 1])
            if hz == 20:
                cache[family, shift] = {
                    k: z[k] for k in ["tcp", "qpos", "qvel", "command", "ctrl"]
                }
            off = z["contact_offset"]
            geom = z["contact_geom"]
            assert (
                off[0] == 0
                and off[-1] == len(geom) == len(z["wrench"])
                and (np.diff(off) >= 0).all()
            )
            g = np.isin(geom, m["gripper_geoms"]).any(1)
            obj = np.isin(geom, m["target_geoms"]).any(1)
            tick = np.repeat(np.arange(ticks), np.diff(off))
            force = np.bincount(
                tick, weights=z["wrench"][:, 0] * g * obj, minlength=ticks
            )
            sat = z["saturation"].any(1)
            limited = (z["osc_torque"] != z["ctrl"][:, :7]).any(1)
            role = {25: "interpolation", 5: "extrapolation"}.get(hz, "seen")
            use = m["split"]
            if shift != "nominal" or role != "seen":
                use = (
                    ("shift" if shift != "nominal" else role)
                    if m["split"] == "test"
                    else "reserved"
                )
            if family == "constant":
                if "command_axis" not in inv:
                    inv["command_axis"] = int(np.argmax(abs(u[0, :3])))
                    inv["signed_amplitude"] = u[0, inv["command_axis"]]
                eq(u[:, inv["command_axis"]], inv["signed_amplitude"])
            if family == "sine":
                matches = [
                    cycles
                    for cycles in (0.5, 1.0, 1.5)
                    if np.allclose(
                        u[:, inv["command_axis"]],
                        inv["signed_amplitude"]
                        * np.sin(2 * np.pi * (np.arange(n) + 0.5) / n * cycles),
                    )
                ]
                assert len(matches) == 1
                inv["sine_cycles"] = matches[0]
            if hz == 20 and family == "constant":
                inv.update(
                    initial_contact=int(force[0] > 0),
                    tcp_x=init["tcp"][0],
                    tcp_y=init["tcp"][1],
                    tcp_z=init["tcp"][2],
                )
            responses.append(
                dict(
                    **ident,
                    file=rel(f),
                    family=family,
                    hz=hz,
                    period_s=1 / hz,
                    frequency_role=role,
                    protocol=use,
                    shift=shift,
                    duration_s=ticks * 0.002,
                    steps=n,
                    ticks=ticks,
                    contact=int(force.max() > 0),
                    initial_contact=int(force[0] > 0),
                    contact_ticks=int(sum(force > 0)),
                    peak_normal_N=force.max(),
                    any_gripper_contact=int(g.any()),
                    saturated=int(sat.any()),
                    sat_steps=int(sat.sum()),
                    torque_limited=int(limited.any()),
                    limit_ticks=int(limited.sum()),
                    peak_torque_Nm=abs(z["ctrl"][:, :7]).max(),
                    mass_kg=cfg["mass"],
                    kp=cfg["kp"][0],
                    kd=cfg["kd"][0],
                    first_limit_Nm=lim[0, 1],
                    first_geom_sliding=cfg["friction"][0][0],
                    amplitude=abs(u[:, :6]).max(),
                    tcp_change_mm=1000 * np.linalg.norm(z["tcp"][-1] - z["tcp"][0]),
                )
            )
        assert len(cache) == 16

        def nominal(k):
            return cache[k, "nominal"]

        for k in ("tcp", "qpos", "qvel"):
            eq(nominal("late")[k][:101], nominal("zero")[k][:101])
            eq(nominal("pulse")[k], nominal("clip")[k])
        eq(nominal("early")["command"].sum(0), nominal("late")["command"].sum(0))
        for shift in m["settings"]:
            eq(nominal("pulse")["command"], cache["pulse", shift]["command"])

        def gap(a, b):
            return np.linalg.norm(a["tcp"] - b["tcp"], axis=1) * 1000

        def row(family, shift="nominal"):
            return next(
                r
                for r in responses
                if r["state"] == ident["state"]
                and r["family"] == family
                and r["shift"] == shift
            )

        for control, treatment, shift in [
            ("early", "late", "nominal"),
            ("late", "zero", "nominal"),
            ("pulse", "clip", "nominal"),
        ] + [("pulse", "pulse", s) for s in m["settings"] if s != "nominal"]:
            delta = gap(nominal(control), cache[treatment, shift])
            a = row(control)
            b = row(treatment, shift)
            pairs.append(
                dict(
                    **ident,
                    control=control,
                    treatment=treatment,
                    shift=shift,
                    control_contact=a["contact"],
                    treatment_contact=b["contact"],
                    control_limited=a["torque_limited"],
                    treatment_limited=b["torque_limited"],
                    prefix_max_mm=delta[:101].max(),
                    max_mm=delta.max(),
                    end_mm=delta[-1],
                )
            )
        inventory.append(inv)
    assert len(responses) == 144
    return inventory, responses, hashes, pairs


def write(name, data):
    p = R / "tables" / f"stage46a_{name}.csv"
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    return p


def counts(rows, key):
    return dict(collections.Counter(str(r[key]) for r in rows))


def main():
    states = []
    rows = []
    files = {}
    matched = []
    with concurrent.futures.ProcessPoolExecutor(6) as pool:
        for a, b, c, d in pool.map(inspect, range(62)):
            matched.extend(d)
            states.extend(a)
            rows.extend(b)
            files.update(c)
    assert len({s["integration_sha"] for s in states}) == len(states) == 372
    assert (
        len(set(s["task"] for s in states))
        == len(set((s["task"], s["split"]) for s in states))
        == 24
    )
    assert len(set(tuple(s[f"q{i}"] for i in range(7)) for s in states)) == 372
    tables = [
        write("dataset_inventory", states),
        write("physical_conditions", rows),
        write("matched", matched),
    ]
    info = dict(
        version=2,
        sources=counts(states[::6], "split"),
        tasks=24,
        states=len(states),
        responses=len(rows),
        integration_intervals=sum(r["ticks"] for r in rows),
        dt=0.002,
        frequency_hz=counts(rows, "hz"),
        duration_s=counts(rows, "duration_s"),
        shift=counts(rows, "shift"),
        protocol=counts(rows, "protocol"),
        train_hz=[10, 20, 50],
        interpolation_hz=25,
        extrapolation_hz=5,
        source="base LIBERO scripted feedback from independent resets",
        state_spec="mjSTATE_INTEGRATION plus OSC and gripper",
        report="reports/stage46a_dataset.md",
    )
    print(info)
    meta = json.loads(
        json.dumps(dict(**info, tables={rel(p): sha(p) for p in tables}, files=files))
    )
    if F.exists():
        assert json.loads(F.read_text()) == meta
    else:
        F.write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for sid in sys.argv[1:]:
            print(sid, len(inspect(int(sid))[1]))
    else:
        main()
