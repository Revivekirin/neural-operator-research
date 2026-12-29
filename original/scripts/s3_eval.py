import csv, os, sys, json, time, random, hashlib, fcntl
from pathlib import Path
from collections import defaultdict
from adapters.policy import Policy, ev, torch, np
import libero.libero as lib
from libero.libero import benchmark

R = Path(os.environ["AO_ROOT"])
sys.path[:0] = [str(R), str(R / "adapters")]
from models.s2 import restore
from s3_direct import Direct

E = R / "experiments" / os.getenv("S3_RUN", "s3")
assert os.environ["BENCH"] == "base" and str(Path(".runtime/base").resolve()) in str(
    Path(lib.__file__).resolve()
)
rows = list(csv.DictReader((R / "tables/C_nominal.csv").open()))
assert len(rows) == 20 and len({r["key"] for r in rows}) == 20
keys = ["original"] + [
    f"{n}_{mode}_42" for mode in "CBA" for n in ("gru", "coord", "deep4", "step")
]
checks = {
    r["key"]: r for r in csv.DictReader((R / "tables/stage2b_checkpoints.csv").open())
}


def load(k):
    path = R / checks[k]["path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == checks[k]["sha256"]
    return restore(path).requires_grad_(False)


def episode(r, k, path):
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    suite = r["suite"]
    s = benchmark.get_benchmark(suite)()
    p.suite(suite)
    task = s.get_task(int(r["task"]))
    assert (
        task.name == r["original"]
        and r["category"] == "Original"
        and int(r["state"]) == 0
    )
    e, text = ev.get_libero_env(task, "openvla", 256)
    initial = s.get_task_init_states(int(r["task"]))[0].copy()
    e.reset()
    o = e.set_init_state(initial.copy())
    b = e.env
    assert (
        b.control_freq == 20
        and p.cfg.num_steps_wait == 10
        and p.cfg.num_open_loop_steps == 8
    )
    d = defaultdict(list)

    def log(**kw):
        for name, v in kw.items():
            d[name].append(np.copy(v))

    cams = {
        name: ob._sensor
        for name, ob in b._observables.items()
        if name.endswith("_image")
    }
    assert set(cams) == {"agentview_image", "robot0_eye_in_hand_image"}

    def skip(cache):
        return blank

    blank = np.zeros((256, 256, 3), np.uint8)
    skip.__modality__ = "image"

    def advance(cmd, render):
        for name, sensor in cams.items():
            b._observables[name]._sensor = (
                sensor if render or os.getenv("FULL_RGB") else skip
            )
        out, _, done, _ = e.step(cmd.tolist())
        assert bool(done) == bool(e.check_success())
        return out, bool(done)

    for i in range(10):
        o, done = advance(np.array([0.0] * 6 + [-1.0]), i == 9)
        assert not done
    post = e.get_sim_state().copy()
    names = list(b.objects_dict)
    goals = b.parsed_problem["goal_state"]

    def capture():
        log(
            tcp=o["robot0_eef_pos"],
            quat=o["robot0_eef_quat"],
            fingers=o["robot0_gripper_qpos"],
            goal=[bool(b._eval_predicate(g)) for g in goals],
            grasp=[
                b._check_grasp(b.robots[0].gripper, b.objects_dict[n].contact_geoms)
                for n in names
            ],
        )

    capture()
    def reject_original(module, args):
        raise RuntimeError("Original L1 called during replacement rollout")

    guard = None
    if k != "original":
        guard = p.head.model.register_forward_pre_hook(reject_original)
    adapter = Direct(heads[k])
    horizon = ev.TASK_MAX_STEPS[suite]
    start = time.monotonic()
    for t in range(horizon):
        if t % 8 == 0:
            assert all(np.ptp(o[c]) > 0 for c in cams)
            raw, plan = adapter.query(p, ev, o, text)
            log(boundary=t, decoded=raw, planned=plan)
        cmd = plan[t % 8]
        o, done = advance(cmd, (t + 1) % 8 == 0)
        log(sent=cmd)
        capture()
        if done:
            break
    e.close()
    elapsed = time.monotonic() - start
    if guard is not None:
        guard.remove()
    extra = adapter.diagnostics(heads)
    np.testing.assert_array_equal(extra["normalized"], extra["matched"][keys.index(k)])
    np.testing.assert_allclose(
        p.v._unnormalize_actions(extra["normalized"], p.cfg.unnorm_key),
        d["decoded"],
        atol=1e-7,
        rtol=0,
    )
    meta = dict(
        model=k,
        key=r["key"],
        suite=suite,
        task=task.name,
        instruction=text,
        unnorm=p.cfg.unnorm_key,
        objects=names,
        goals=goals,
        success=done,
        steps=t + 1,
        seconds=elapsed,
        gpu=os.environ["GPU"],
        horizon=horizon,
    )
    with path.with_suffix(".part").open("wb") as f:
        np.savez(f, meta=json.dumps(meta), initial=initial, post=post, **d, **extra)
    path.with_suffix(".part").replace(path)
    print(k, r["key"], done, t + 1, round(elapsed, 2))


def run_panel(policy, panel, output, selected):
    global p, heads, keys
    p, heads, keys = policy, panel, list(panel)
    for k in selected:
        for r in sorted(rows, key=lambda x: -int(x["steps"])):
            path = output / "episodes" / (k + "__" + r["key"] + ".npz")
            with (output / "locks" / path.stem).open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if not path.exists():
                    episode(r, k, path)


if __name__ == "__main__":
    p = Policy()
    p.head.model._forward_hooks.clear()
    heads = {"original": p.head, **{k: load(k) for k in keys[1:]}}
    run_panel(p, heads, E, keys[: int(os.getenv("LIMIT", "5"))])
