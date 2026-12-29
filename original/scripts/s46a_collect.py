"""Independent base resets and matched simulator responses. No evaluation logs."""

from s44_collect import (
    np,
    mj,
    benchmark,
    Rotation,
    snapshot,
    restore,
    state,
    store,
    audit,
    R,
    defaultdict,
    digest,
)
from libero.libero.envs.env_wrapper import ControlEnv
import sys, os, random, json

D = R / "datasets/execution_operator_v2"
tasks = [
    (suite, i)
    for suite, ids in [
        ("libero_object", range(10)),
        ("libero_spatial", [0, 1, 2, 3, 6, 8]),
        ("libero_goal", [1, 4, 6, 8]),
        ("libero_10", [0, 1, 6, 7]),
    ]
    for i in ids
]
rates = (20, 10, 25, 5, 50)
phases = {
    5: "free",
    31: "approach",
    56: "pregrasp",
    75: "close",
    100: "lift",
    126: "transport",
}


def task_index(sid):
    # One extra independent reset per training task. Keep validation and test task-disjoint.
    train = [i for i in range(24) if i not in (2, 8, 12, 18, 21, 4, 7, 13, 17, 23)]
    return sid // 2 if sid < 48 else train[sid - 48]


def setup(sid, hz):
    suite, i = tasks[task_index(sid)]
    seed = 46100 + sid
    random.seed(seed)
    np.random.seed(seed)
    s = benchmark.get_benchmark(suite)()
    e = ControlEnv(
        bddl_file_name=s.get_task_bddl_file_path(i),
        has_offscreen_renderer=False,
        use_camera_obs=False,
        hard_reset=False,
        control_freq=hz,
        initialization_noise={"type": "gaussian", "magnitude": 0.02},
    )
    e.seed(seed)
    o = e.reset()
    b = e.env
    r = b.robots[0]
    assert (
        b.sim.model.opt.timestep == b.model_timestep == 0.002
        and b.control_timestep == 1 / hz
    )
    assert (
        r.controller.control_freq == b.control_freq == hz
        and int(b.control_timestep / b.model_timestep) * hz == 500
    )
    assert b.sim.model.opt.integrator == mj.mjtIntegrator.mjINT_EULER
    return e, s.get_task(i).name


def source(sid, root):
    e, task = setup(sid, 20)
    b = e.env
    suite, i = tasks[task_index(sid)]
    target = next(n for n in b.obj_of_interest if n in b.objects_dict)
    obj = b.objects_dict[target]
    bid = b.obj_body_id[target]
    m = b.sim.model._model
    d = b.sim.data._data
    initial = state(b)
    for _ in range(10):
        o = e.step([0.0] * 6 + [-1.0])[0]
    ref = d.xpos[bid].copy()
    grip = ref.copy()
    if "bowl" in target:
        grip += np.array([-0.049, 0, 0.024])
    elif any(v in target for v in ["butter", "cream", "pudding"]):
        grip[2] += 0.015
    else:
        grip[2] += 0.012
    dest = next(
        (
            d.xpos[b.obj_body_id[n]].copy()
            for n in b.obj_of_interest
            if n != target and n in b.objects_dict
        ),
        ref + np.array([0.05, -0.15 * np.sign(ref[1] + 1e-6), 0]),
    )
    lift = grip + [0, 0, 0.18]
    high = np.r_[dest[:2], lift[2]]
    traj = defaultdict(list)
    points = {}
    for t in range(168):
        tcp = o["robot0_eef_pos"].copy()
        goal = next(
            g
            for stop, g in [
                (39, grip + [0, 0, 0.125]),
                (76, grip),
                (106, lift),
                (139, high),
                (169, high - [0, 0, 0.10]),
            ]
            if t < stop
        )
        u = np.r_[
            np.clip(28 * (goal - tcp), -0.82, 0.82),
            np.zeros(3),
            1 if 62 <= t < 154 else -1,
        ]
        grasp = b._check_grasp(b.robots[0].gripper, obj.contact_geoms)
        for key, val in dict(
            tcp=tcp,
            qpos=d.qpos,
            qvel=d.qvel,
            target=d.xpos[bid],
            grasp=grasp,
            command=u,
            time=d.time,
        ).items():
            traj[key].append(np.copy(val))
        if t in phases:
            points[phases[t]] = dict(
                **snapshot(b), step=np.array(t), grasp=np.array(grasp)
            )
        o, _, done, _ = e.step(u.tolist())
        if t in phases:
            points[phases[t]]["next_integration"] = state(b)
    print(
        sid,
        task,
        target,
        "grasp",
        sum(traj["grasp"]),
        "lift",
        np.ptp(np.array(traj["target"])[:, 2]),
        flush=True,
    )
    store(root / "source.npz", initial=initial, **traj)
    for name, x in points.items():
        store(root / f"{name}.npz", **x)
    meta = audit(e)
    meta.pop("stats")
    meta.update(
        sid=sid,
        seed=46100 + sid,
        suite=suite,
        task=task,
        task_id=i,
        target=target,
        objects=list(b.objects_dict),
        target_body=bid,
        target_geoms=[m.geom(g).id for g in obj.contact_geoms],
        split=(
            "validation"
            if task_index(sid) in (2, 8, 12, 18, 21)
            else "test"
            if task_index(sid) in (4, 7, 13, 17, 23)
            else "train"
        ),
    )
    e.close()
    return meta


def response(e, x, u, shift, base):
    b = e.env
    r = b.robots[0]
    c = r.controller
    m = b.sim.model._model
    d = b.sim.data._data
    site = r.eef_site_id
    ids = [b.obj_body_id[k] for k in b.objects_dict]
    restore(b, x)
    params(b, shift, base)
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
    ticks = len(u) * (500 // int(b.control_freq))
    assert len(z["tcp"]) == ticks + 1
    ij = np.arange(0, ticks, ticks // len(u))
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


def baseline(e, meta):
    m = e.env.sim.model._model
    i = meta["target_body"]
    g = meta["target_geoms"]
    return dict(
        body=i,
        geoms=g,
        mass=float(m.body_mass[i]),
        derived={
            k: getattr(m, k).copy()
            for k in (
                "body_invweight0",
                "dof_M0",
                "dof_invweight0",
                "cam_poscom0",
                "light_poscom0",
            )
        },
        inertia=m.body_inertia[i].copy(),
        friction=m.geom_friction[g].copy(),
        limit=m.actuator_ctrlrange[:7].copy(),
        kp=e.env.robots[0].controller.kp.copy(),
        kd=e.env.robots[0].controller.kd.copy(),
    )


def setting(base, shift):
    mass = 1.4 if shift in ("mass", "combined") else 1.0
    friction = 1.8 if shift in ("friction", "combined") else 1.0
    gain = 1.25 if shift in ("gain", "combined") else 1.0
    limit = 0.7 if shift in ("limit", "combined") else 1.0
    return dict(
        mass=base["mass"] * mass,
        inertia=base["inertia"] * mass,
        friction=base["friction"] * [friction, 1, 1],
        kp=base["kp"] * gain,
        kd=base["kd"] * np.sqrt(gain),
        limit=base["limit"] * limit,
    )


def params(b, shift, base):
    m = b.sim.model._model
    c = b.robots[0].controller
    p = setting(base, shift)
    i = base["body"]
    if m.body_mass[i] != p["mass"]:
        m.body_mass[i] = p["mass"]
        m.body_inertia[i] = p["inertia"]
        mj.mj_setConst(m, mj.MjData(m))
        # Recalculation rounds inverse inertias slightly. Restore original compiled values.
        if p["mass"] == base["mass"]:
            for k, value in base["derived"].items():
                getattr(m, k)[:] = value
    m.geom_friction[base["geoms"]] = p["friction"]
    m.actuator_ctrlrange[:7] = p["limit"]
    c.kp = p["kp"]
    c.kd = p["kd"]
    np.testing.assert_array_equal(np.array(b.robots[0].torque_limits).T, p["limit"])


shifts = ["nominal", "mass", "friction", "gain", "limit", "combined"]


def design(sid, j, hz, policy):
    rng = np.random.default_rng(460000 + 6 * sid + j)
    axis = int(rng.integers(3))
    sign = rng.choice([-1, 1])
    amp = rng.choice([0.06, 0.12, 0.18])
    cycles = rng.choice([0.5, 1.0, 1.5])
    direction = np.eye(3)[axis] * sign

    def blank(duration=0.4):
        u = np.zeros((round(duration * hz), 7))
        u[:, 6] = policy[0, 6]
        return u

    u = blank()
    u[:, :3] = amp * direction
    yield "constant", "nominal", u
    duration = [0.4, 0.8, 1.6][(sid + j) % 3]
    u = blank(duration)
    t = (np.arange(len(u)) + 0.5) / len(u)
    u[:, :3] = (
        amp
        * np.stack(
            [np.sin(2 * np.pi * t), np.cos(2 * np.pi * t), np.sin(4 * np.pi * t)], 1
        )
        * sign
    )
    u[:, 3:6] = 0.08 * u[:, [2, 0, 1]]
    yield "composite", "nominal", u
    if hz != 20:
        return
    yield "policy", "nominal", policy
    u = blank(0.8)
    t = (np.arange(len(u)) + 0.5) / len(u)
    for key, f in [
        ("ramp", t),
        ("sine", np.sin(2 * np.pi * t * cycles)),
        ("piecewise", np.where(t < 0.375, 1.0, -0.6)),
    ]:
        u = blank(0.8)
        u[:, :3] = amp * f[:, None] * direction
        yield key, "nominal", u
    for key, sl in [
        ("early", slice(0, 4)),
        ("late", slice(4, 8)),
        ("zero", slice(0, 0)),
    ]:
        u = blank()
        u[sl, :3] = amp * 2 * direction
        yield key, "nominal", u
    for key, level in [("pulse", 1.0), ("clip", 1.15)]:
        u = blank()
        u[0, :3] = level * direction
        for shift in shifts if key == "pulse" else ["nominal"]:
            yield key, shift, u


def collect(sid):
    root = D / f"s{sid:02}"
    root.mkdir(exist_ok=True)
    if (root / "done.json").exists():
        return
    meta = source(sid, root)
    src = dict(np.load(root / "source.npz"))
    meta["periods"] = {}
    for hz in rates:
        e, task = setup(sid, hz)
        b = e.env
        assert task == meta["task"] and list(b.objects_dict) == meta["objects"]
        np.testing.assert_array_equal(state(b), src["initial"])
        base = baseline(e, meta)
        settings = {
            s: {k: np.asarray(v).tolist() for k, v in setting(base, s).items()}
            for s in shifts
        }
        assert meta.setdefault("settings", settings) == settings
        meta["periods"][hz] = [b.control_timestep, 500 // hz]
        for j, (t, phase) in enumerate(phases.items()):
            x = dict(np.load(root / f"{phase}.npz"))
            if hz == 20:
                restore(b, x)
                params(b, "nominal", base)
                e.step(src["command"][t].tolist())
                np.testing.assert_array_equal(state(b), x["next_integration"])
            for family, shift, u in design(sid, j, hz, src["command"][t : t + 8]):
                name = f"{phase}_{hz}_{family}_{shift}"
                p = root / (name + ".npz")
                if p.exists():
                    with np.load(p) as z:
                        np.testing.assert_array_equal(z["command"], u)
                    continue
                z = response(e, x, u, shift, base)
                if family == "constant" and (hz == 20 or j == 0):
                    check = response(e, x, u, shift, base)
                    for k in z:
                        np.testing.assert_array_equal(check[k], z[k], err_msg=k)
                assert all(np.isfinite(v).all() for v in z.values())
                store(p, **z)
        e.close()
        print(sid, hz, "complete", flush=True)
    (root / "done.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        collect(int(arg))
