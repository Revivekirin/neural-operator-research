"""Check reset correspondence before allowing an expert replay."""

from expert_io import *
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv
import torch

results = []
for path in shards(True):
    e = next(episodes(path))
    s = benchmark.get_benchmark(e["suite"])()
    task = Path(e["source"]).name.removesuffix("_demo.hdf5")
    idx = next(i for i in range(s.n_tasks) if s.get_task(i).name == task)
    env = OffScreenRenderEnv(
        bddl_file_name=s.get_task_bddl_file_path(idx),
        hard_reset=False,
        camera_heights=256,
        camera_widths=256,
    )
    env.seed(0)
    env.reset()
    base = Path(".runtime/base/libero/libero/init_files") / e["suite"]
    states = np.unique(
        np.concatenate(
            [torch.load(p, weights_only=False) for p in base.glob(task + ".*")]
        ),
        axis=0,
    )
    best = {
        "key": e["key"],
        "suite": e["suite"],
        "candidates": len(states),
        "initial_joint_error": float("inf"),
        "replayed": False,
    }

    def settle(v):
        env.reset()
        obs = env.set_init_state(v.copy())
        for _ in range(10):
            obs, *_ = env.step([0] * 6 + [-1])
        return obs

    # Disable image observables while checking candidate resets.
    obskeys = ["agentview_image", "robot0_eye_in_hand_image"]
    b = env.env
    for k in obskeys:
        b.modify_observable(k, "enabled", False)
    for i, v in enumerate(states):
        o = settle(v)
        dist = np.linalg.norm(o["robot0_joint_pos"] - e["q"][0])
        if dist < best["initial_joint_error"]:
            best.update(initial_joint_error=float(dist), candidate=i)
    for k in obskeys:
        b.modify_observable(k, "enabled", True)
    o = settle(states[best["candidate"]])
    for k, v in zip(obskeys, ["img", "wrist"]):
        im = rgb(e[v][0]).astype(float)
        best[v + "_mae"] = [
            float(np.abs(im - a).mean()) for a in [o[k], o[k][::-1, ::-1]]
        ]
    if (
        best["initial_joint_error"] < 1e-4
        and max(best[k + "_mae"][1] for k in ["img", "wrist"]) < 5
    ):
        err = []
        for a, s0 in zip(e["raw"], e["state"]):
            err.append(float(np.linalg.norm(o["robot0_eef_pos"] - s0[:3])))
            o, r, done, _ = env.step(a.tolist())
        best.update(replayed=True, success=bool(done), tcp_mean_m=np.mean(err))
    print(best, flush=True)
    results.append(best)
    env.close()
    (R / "diagnostics/expert_replay.json").write_text(json.dumps(results, indent=2))
