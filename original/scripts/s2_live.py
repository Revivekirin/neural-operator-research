import os, sys, time, json, random
from pathlib import Path
from adapters.policy import Policy, ev, np, torch
from libero.libero import benchmark

R = Path(os.environ["AO_ROOT"])
sys.path.insert(0, str(R))
from models.s2 import restore

E = R / "experiments/s2"
assert os.environ["BENCH"] == "base"
key = sys.argv[1]
p = Policy()
if key == "original":
    head = p.head
else:
    for _ in range(900):
        if (E / (key + ".json")).exists():
            break
        time.sleep(1)
    assert (E / (key + ".json")).exists()
    head = restore(R / "checkpoints/stage2b" / key / "best.pt")
orig = head.predict_action
plans = []


def predict(*args, **kwargs):
    y = orig(*args, **kwargs)
    assert y.shape == (1, 8, 7) and torch.isfinite(y).all()
    plans.append(y.detach().float().cpu().numpy()[0])
    return y


head.predict_action = predict
for suite in ["libero_spatial", "libero_object"]:
    p.suite(suite)
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    s = benchmark.get_benchmark(suite)()
    task = s.get_task(0)
    state = s.get_task_init_states(0)[7].copy()
    e, txt = ev.get_libero_env(task, "openvla", 256)
    step = e.step
    sent = []
    done = []
    plans.clear()
    post = []

    def trace(cmd):
        assert np.isfinite(cmd).all()
        o, r, d, info = step(cmd)
        sent.append(cmd)
        done.append(bool(d))
        assert bool(d) == bool(e.check_success())
        if len(sent) == 10:
            post.append(e.get_sim_state().copy())
        return o, r, d, info

    e.step = trace
    start = time.monotonic()
    ok, frames = ev.run_episode(
        p.cfg, e, txt, p.v, 224, p.proc, head, p.proj, initial_state=state.copy()
    )
    e.close()
    n = len(frames)
    assert (
        n + 10 == len(sent)
        and len(plans) == (n + 7) // 8
        and not any(done[:-1])
        and bool(ok) == done[-1]
    )
    assert ok or n == ev.TASK_MAX_STEPS[suite]
    row = dict(
        key=key,
        suite=suite,
        task=task.name,
        state=7,
        steps=n,
        queries=len(plans),
        success=bool(ok),
        seconds=time.monotonic() - start,
    )
    print(row)
    path = E / f"live_{key}_{suite}"
    np.savez(path, sent=sent, plans=plans, initial=state, post=post)
    path.with_suffix(".json").write_text(json.dumps(row))
