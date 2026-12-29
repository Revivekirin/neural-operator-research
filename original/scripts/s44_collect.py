"""Branch from nominal policy histories. No policy weights or RGB inference."""

from s43_semantics import env, benchmark, Rotation
from pathlib import Path
from collections import defaultdict
import numpy as np
import mujoco as mj
import json, os, sys, hashlib, random

R = Path(os.environ["AO_ROOT"])
D = R / "datasets/execution_operator"
SPEC = mj.mjtState.mjSTATE_INTEGRATION
assert os.environ["BENCH"] == "base"
stats = json.load(open(".runtime/hub/dataset_statistics.json"))[
    "libero_object_no_noops"
]["action"]
bias = np.array(stats["q01"][:6])
scale = (np.array(stats["q99"][:6]) - bias + 1e-8) / 2
bias += scale


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def store(p, **data):
    tmp = p.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **data)
    tmp.replace(p)


def setup(i, hz):
    random.seed(7)
    np.random.seed(7)
    suite = benchmark.get_benchmark("libero_object")()
    e, _ = env(suite.get_task(i), hz)
    e.reset()
    e.set_init_state(suite.get_task_init_states(i)[0].copy())
    b = e.env

    def skip(cache):
        return blank

    skip.__modality__ = "image"
    blank = np.zeros((256, 256, 3), np.uint8)
    for key, ob in b._observables.items():
        if key.endswith("_image"):
            ob._sensor = skip
    assert (
        b.model_timestep == b.sim.model.opt.timestep == 0.002
        and b.control_timestep == 1 / hz
    )
    assert b.sim.model.opt.integrator == mj.mjtIntegrator.mjINT_EULER
    return e


def state(b):
    m = b.sim.model._model
    x = np.empty(mj.mj_stateSize(m, SPEC))
    mj.mj_getState(m, b.sim.data._data, x, SPEC)
    return x


def snapshot(b):
    r = b.robots[0]
    return dict(
        integration=state(b),
        gripper=r.gripper.current_action.copy(),
        clock=np.array([b.timestep, b.cur_time, b.done]),
        **{
            "osc_" + k: np.copy(v)
            for k, v in vars(r.controller).items()
            if k != "sim" and v is not None
        },
    )


def restore(b, x):
    r = b.robots[0]
    c = r.controller
    mj.mj_setState(b.sim.model._model, b.sim.data._data, x["integration"], SPEC)
    r.gripper.current_action = x["gripper"].copy()
    b.timestep, b.cur_time, b.done = (
        int(x["clock"][0]),
        float(x["clock"][1]),
        bool(x["clock"][2]),
    )
    for k, v in x.items():
        if k.startswith("osc_") and k != "osc_control_freq":
            setattr(c, k[4:], v.copy() if v.ndim else v.item())
    for k, v in snapshot(b).items():
        if k != "osc_control_freq":
            assert np.array_equal(v, x[k]), k


def source(i):
    base = f"__libero_object_{i}_Original_0.npz"
    paths = [
        R / "experiments" / s
        for s in (
            "s3_repeat/episodes/original" + base,
            "s43/episodes/adaptive_4_20_8" + base,
        )
    ]
    a, h = map(np.load, paths)
    e = setup(i, 20)
    b = e.env
    for _ in range(10):
        o = e.step([0.0] * 6 + [-1.0])[0]
    np.testing.assert_array_equal(e.get_sim_state(), a["post"])
    meta = json.loads(str(a["meta"]))
    assert list(b.objects_dict) == meta["objects"] and meta["success"]
    grasp = a["grasp"][:, 0].nonzero()[0]
    g = grasp[0]
    close = np.where(a["sent"][:g, 6] > 0)[0][-1]
    while close and a["sent"][close - 1, 6] > 0:
        close -= 1
    points = {
        0: "free",
        int(close - 16): "approach",
        int(close - 2): "pregrasp",
        int(g + 1): "contact",
        int(grasp[len(grasp) // 2]): "transport",
        int(len(a["sent"]) - 8): "placement",
    }
    assert len(points) == 6
    out = {}
    for t, u in enumerate(a["sent"]):
        np.testing.assert_array_equal(o["robot0_eef_pos"], a["tcp"][t])
        if t in points:
            x = snapshot(b)
            j = min(t // 8, len(h["planned"]) - 1)
            x.update(
                step=np.array(t),
                phase=np.array(points[t]),
                grasp=a["grasp"][t],
                oft=a["planned"][t // 8],
                oft_norm=a["normalized"][t // 8],
                integrated=h["planned"][j],
                integrated_norm=h["normalized"][j],
                donor_step=np.array([8 * (t // 8), 8 * j]),
                next_command=u,
            )
            out[points[t]] = x
        o = e.step(u.tolist())[0]
        if t in points:
            x["next_integration"] = state(b)
    e.close()
    return out, dict(
        sources={str(p.relative_to(R)): digest(p) for p in paths},
        task=meta["task"],
        objects=meta["objects"],
    )


def commands(x, hz):
    n = hz * 2 // 5
    t = (np.arange(n) + 0.5) / n
    for name in (
        "constant",
        "ramp",
        "sine",
        "piecewise",
        "early",
        "late",
        "clip",
        "oft",
        "integrated",
    ):
        u = np.zeros((n, 7))
        u[:, 6] = x["next_command"][6]
        if name == "constant":
            u[:, 0] = 0.8 / n
        if name == "ramp":
            u[:, 1] = 0.8 / n * (1 - np.cos(np.pi * t))
        if name == "sine":
            u[:, [2, 3]] = np.sin(2 * np.pi * t)[:, None] * [0.8 / n, 0.08 / n]
        if name == "piecewise":
            u[:, [1, 5]] = np.sign(0.5 - t)[:, None] * [1 / n, 0.12 / n]
        if name == "early":
            u[: n // 2, 0] = 1.6 / n
        if name == "late":
            u[n // 2 :, 0] = 1.6 / n
        if name == "clip":
            u[0, 0] = 1.1
        if name in ("oft", "integrated"):
            a = x[name]
            np.testing.assert_allclose(
                x[name + "_norm"][:, :6] * scale + bias, a[:, :6], atol=2e-7
            )
            np.testing.assert_array_equal(
                -np.sign(2 * x[name + "_norm"][:, 6] - 1), a[:, 6]
            )
            if hz == 20:
                yield name, a, x[name + "_norm"]
                continue
            rot = Rotation.from_rotvec(0.5 * np.clip(a[:, 3:6], -1, 1))
            u = np.c_[
                a[::2, :3] + a[1::2, :3],
                2 * (rot[1::2] * rot[::2]).as_rotvec(),
                a[1::2, 6],
            ]
        yield name, u, np.c_[(u[:, :6] - bias) / scale, (1 - u[:, 6]) / 2]


def response(e, x, u, norm):
    b = e.env
    r = b.robots[0]
    c = r.controller
    m = b.sim.model._model
    d = b.sim.data._data
    site = r.eef_site_id
    ids = [b.obj_body_id[k] for k in b.objects_dict]
    restore(b, x)
    assert np.isfinite(u).all() and abs(u).max() <= 2.1
    rows = defaultdict(list)

    def log(**kw):
        for k, v in kw.items():
            rows[k].append(np.copy(v))

    def sample():
        vel = np.empty(6)
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_SITE, site, vel, 0)
        log(
            time=d.time,
            qpos=d.qpos,
            qvel=d.qvel,
            tcp=d.site_xpos[site],
            orientation=d.site_xmat[site].reshape(3, 3),
            twist=vel,
            objects=np.c_[d.xpos[ids], d.xquat[ids]],
            gripper_state=r.gripper.current_action,
        )

    original = b.sim.step
    offset = [0]
    pairs = []
    forces = []
    frames = []
    locations = []

    def tick():
        # Gripper accumulator has advanced once at this point.
        sample()
        log(
            ctrl=d.ctrl,
            osc_torque=c.torques,
            qfrc_applied=d.qfrc_applied,
            xfrc_applied=d.xfrc_applied,
        )
        original()
        log(
            joint_force=d.qfrc_actuator,
            actuator_force=d.actuator_force,
            constraint=d.qfrc_constraint,
        )
        for j, con in enumerate(d.contact):
            w = np.empty(6)
            mj.mj_contactForce(m, d, j, w)
            pairs.append(con.geom.copy())
            forces.append(w)
            frames.append(con.frame.copy())
            locations.append(con.pos.copy())
        offset.append(len(pairs))

    b.sim.step = tick
    try:
        for a in u:
            e.step(a.tolist())
            log(goal=c.goal_pos, goal_R=c.goal_ori)
    finally:
        b.sim.step = original
    end = state(b)
    mj.mj_forward(m, d)
    sample()
    z = {k: np.array(v) for k, v in rows.items()}
    # Align accumulator with pre-command state.
    z["gripper_state"] = np.vstack([x["gripper"], z["gripper_state"][:-1]])
    z.update(
        requested=norm,
        decoded=np.c_[u[:, :6], norm[:, 6]],
        command=u,
        clipped=u.clip(-1, 1),
        saturation=abs(u[:, :6]) > 1,
        boundary=np.arange(len(u)) == 0,
        contact_offset=np.array(offset),
        contact_geom=np.array(pairs).reshape(-1, 2),
        wrench=np.array(forces).reshape(-1, 6),
        contact_frame=np.array(frames).reshape(-1, 3, 3),
        contact_pos=np.array(locations).reshape(-1, 3),
        end_integration=end,
    )
    assert len(z["tcp"]) == 201
    ij = np.arange(0, 200, 200 // len(u))
    np.testing.assert_allclose(np.diff(z["time"]), 0.002, atol=1e-13)
    np.testing.assert_allclose(
        z["goal"] - z["tcp"][ij], 0.05 * z["clipped"][:, :3], atol=1e-9
    )
    prev = x["osc_goal_ori"]
    for j, t in enumerate(ij):
        v = z["clipped"][j, 3:6]
        if v.any():
            prev = Rotation.from_rotvec(0.5 * v).as_matrix() @ z["orientation"][t]
        np.testing.assert_allclose(z["goal_R"][j], prev, atol=2e-6)
    return z


def audit(e):
    b = e.env
    r = b.robots[0]
    m = b.sim.model._model
    c = r.controller
    assert c.use_delta and c.interpolator_pos is c.interpolator_ori is None
    return dict(
        mujoco=mj.__version__,
        hz=b.control_freq,
        period=b.control_timestep,
        dt=m.opt.timestep,
        controller=type(c).__name__,
        osc_hz=c.control_freq,
        kp=c.kp.tolist(),
        kd=c.kd.tolist(),
        scale=c.output_max.tolist(),
        limits={
            k: getattr(m, k).tolist()
            for k in [
                "actuator_ctrllimited",
                "actuator_ctrlrange",
                "actuator_forcelimited",
                "actuator_forcerange",
                "jnt_range",
                "actuator_gear",
            ]
        },
        joint_names=list(b.sim.model.joint_names),
        actuators=list(b.sim.model.actuator_names),
        geoms=[m.geom(i).name for i in range(m.ngeom)],
        bodies=[m.body(i).name for i in range(m.nbody)],
        geom_body=m.geom_bodyid.tolist(),
        arm_qpos=list(map(int, c.qpos_index)),
        arm_dof=list(map(int, c.qvel_index)),
        gripper_geoms=[m.geom(g).id for g in r.gripper.contact_geoms],
        target_geoms=[
            m.geom(g).id for g in next(iter(b.objects_dict.values())).contact_geoms
        ],
        stats=stats,
    )


def collect(i):
    root = D / f"task{i}"
    root.mkdir(exist_ok=True)
    out, info = source(i)
    for key, x in out.items():
        store(root / (key + ".npz"), **x)
    for hz in (20, 10):
        e = setup(i, hz)
        info[str(hz)] = audit(e)
        for key, x in out.items():
            if hz == 20:
                restore(e.env, x)
                e.step(x["next_command"].tolist())
                np.testing.assert_array_equal(state(e.env), x["next_integration"])
            for name, u, norm in commands(x, hz):
                p = root / f"{key}_{hz}_{name}.npz"
                if p.exists():
                    with np.load(p) as old:
                        assert (
                            np.array_equal(old["command"], u)
                            and np.isfinite(old["tcp"]).all()
                        )
                    continue
                z = response(e, x, u, norm)
                if name == "constant":
                    repeat = response(e, x, u, norm)
                    for k in z:
                        np.testing.assert_array_equal(z[k], repeat[k], err_msg=k)
                store(p, **z)
            print(i, hz, key, flush=True)
        e.close()
    (root / "audit.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    collect(int(sys.argv[1]))
