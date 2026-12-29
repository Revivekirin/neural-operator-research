"""Time the official OFT eval loop with simulator predicate instrumentation."""

import os, random, time, json
from pathlib import Path

start = time.perf_counter()
from adapters.policy import Policy, ev, np, torch
from libero.libero import benchmark
import libero.libero as lib

mode = os.environ["BENCH"]
assert str(Path(".runtime", mode).resolve()) in str(Path(lib.__file__).resolve())
root = Path(os.environ["AO_ROOT"])
p = Policy()
p.suite("libero_spatial")
s = benchmark.get_benchmark("libero_spatial")()
torch.cuda.synchronize()
load = time.perf_counter() - start
for name in ["0_Camera", "1_Robot"] if mode == "plus" else ["0_Original"]:
    key = "libero_spatial_" + name + "_0"
    z = np.load("experiments/cpu/" + key + "_frozen.npz")
    m = json.loads(str(z["meta"]))
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    t = time.perf_counter()
    task = s.get_task(m["task"])
    assert task.name == m["name"]
    e, txt = ev.get_libero_env(task, "openvla", 256)
    assert txt == m["instruction"]
    state = s.get_task_init_states(m["task"])[0].copy()
    np.testing.assert_array_equal(state, z["initial"])
    step = e.step
    commands = []
    done_list = []
    post = []

    def trace(cmd):
        commands.append(cmd)
        o, r, done, info = step(cmd)
        done_list.append(bool(done))
        assert bool(done) == bool(e.check_success())
        if len(commands) == 10:
            post.append(e.get_sim_state().copy())
        return o, r, done, info

    e.step = trace
    before = time.perf_counter()
    ok, frames = ev.run_episode(
        p.cfg, e, txt, p.v, 224, p.proc, p.head, p.proj, initial_state=state
    )
    torch.cuda.synchronize()
    dur = time.perf_counter() - before
    e.close()
    n = len(frames)
    assert (
        n + 10 == len(commands)
        and not any(done_list[:-1])
        and bool(ok) == done_list[-1]
    )
    assert ok or n == ev.TASK_MAX_STEPS["libero_spatial"]
    np.testing.assert_allclose(post[0], z["state"][10], atol=1e-9, rtol=0)
    rec = dict(
        key=key,
        mode=mode,
        task=m["task"],
        name=task.name,
        load_s=load,
        wall_s=time.perf_counter() - t,
        loop_s=dur,
        steps=n,
        hz=n / dur,
        success=bool(ok),
        commands_identical=np.array_equal(commands, z["sent"]),
        initial_and_post_verified=True,
        peak_bytes=torch.cuda.max_memory_allocated(),
        gpu=os.environ["GPU"],
    )
    print(rec)
    (root / "experiments" / (key + ".json")).write_text(json.dumps(rec, indent=2))
