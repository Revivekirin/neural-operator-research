import os
import sys
import random
import fcntl

sys.path.insert(0, os.environ["AO_ROOT"])
from models.rlinf_operator.runtime import *
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

bench = os.environ["BENCH"]
if bench == "plus":
    from s6_glass import install

    install()
name = sys.argv[1]
folder = D / "evaluation" / bench / name
folder.mkdir(exist_ok=True, parents=True)
lock = (folder / "run.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
key = "grpo" if name == "grpo" else "sft"
net = load(key)
head = None if name in ["sft", "grpo"] else trained(name)
if head and head.path != "latent":
    net.language_model.lm_head.register_forward_pre_hook(deny)
panel = json.load(open(R / f"configs/rlinf_operator/{bench}.json"))


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


if head:
    z = np.load(D / "panel.npz")["rgb"][:1]
    text = [
        json.load(open(R / "manifests/rlinf_operator_dataset.json"))["records"][0][
            "text"
        ]
    ]
    expected = torch.load(
        D / "features/sftFalse.pt", weights_only=True, map_location="cpu"
    )["h"]
    assert torch.equal(hidden(net, z, text).cpu(), expected)
    if head.path != "act":
        for top in [1.0, 0.9]:
            a, ids, lp = query(net, head, z, text, True, top)
            assert np.isfinite(a).all()
print("deployment smoke", name, flush=True)


def episode(r):
    random.seed(73)
    np.random.seed(73)
    torch.manual_seed(73)
    s = benchmark.get_benchmark(r["suite"])()
    task = s.get_task(r["task"])
    path = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    assert task.name == r["name"] and task.language == r["instruction"]
    assert (
        hashlib.sha256(
            path.with_name(task.name.split("_view_")[0] + ".bddl").read_bytes()
        ).hexdigest()
        == r["bddl"]
    )
    init = s.get_task_init_states(r["task"])[r["state"]].copy()
    assert digest(init) == r["hash"]
    env = OffScreenRenderEnv(
        bddl_file_name=str(path), camera_heights=256, camera_widths=256
    )
    env.seed(0)
    try:
        env.reset()
        env.set_init_state(init)
        b = env.env
        cams = {k: v._sensor for k, v in b._observables.items() if k.endswith("_image")}
        blank = np.zeros((256, 256, 3), np.uint8)

        def skip(cache):
            return blank

        skip.__modality__ = "image"

        def advance(a, render):
            for k, v in cams.items():
                b._observables[k]._sensor = v if render else skip
            obs, _, done, _ = env.step(a.tolist())
            assert bool(done) == bool(env.check_success())
            return obs, done

        for t in range(10):
            obs, done = advance(np.array([0.0] * 6 + [-1.0]), t == 9)
            assert not done
        post = digest(env.get_sim_state())
        first = digest(obs["agentview_image"])
        sent = []
        plans = []
        tokens = []
        lps = []
        ms = []
        states = []
        images = []
        for t in range(r["horizon"]):
            if t % 8 == 0:
                im = obs["agentview_image"][::-1, ::-1].copy()
                assert im.ptp() > 0 if hasattr(im, "ptp") else np.ptp(im) > 0
                images.append(digest(im))
                torch.cuda.synchronize()
                start = time.perf_counter()
                actions, ids, lp = query(net, head, im[None], [task.language])
                torch.cuda.synchronize()
                ms.append((time.perf_counter() - start) * 1000)
                plans.append(actions[0])
                tokens.append(ids)
                lps.append(lp)
            a = plans[-1][t % 8]
            assert np.isfinite(a).all()
            sent.append(a.copy())
            obs, done = advance(a, t % 8 == 7)
            states.append(env.get_sim_state().copy())
            if done:
                break
        return dict(
            sent=sent,
            planned=plans,
            tokens=tokens,
            lp=lps,
            ms=ms,
            states=states,
            images=images,
            post=post,
            first=first,
            success=int(done),
            scene=json.dumps(r),
            name=name,
        )
    finally:
        env.close()


for i, r in enumerate(panel):
    p = folder / f"{i:02}.npz"
    if p.exists():
        old = np.load(p)
        assert str(old["scene"]) == json.dumps(r) and str(old["name"]) == name
        continue
    begin = time.monotonic()
    rec = episode(r)
    tmp = p.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **rec, seconds=time.monotonic() - begin)
    tmp.replace(p)
    print(
        "episode",
        i,
        rec["success"],
        len(rec["sent"]),
        round(time.monotonic() - begin, 2),
        flush=True,
    )
