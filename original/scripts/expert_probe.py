from expert_io import *
import torch, runpy

maps = runpy.run_path(".runtime/base/libero/libero/benchmark/libero_suite_task_map.py")[
    "libero_task_map"
]
for f in shards(True):
    e = next(episodes(f))
    print(e["source"], e["language"], np.unique(e["raw"][:, 6]), e["reward"])
    targets(e)
    for name in maps[e["suite"]]:
        if name in e["source"]:
            path = Path(".runtime/base/libero/libero/init_files") / e["suite"]
            for init in path.glob(name + ".*"):
                a = torch.load(init, weights_only=False)
                err = np.linalg.norm(a[:, 1:8] - e["q"][0], axis=1)
                print(init.suffix, a.shape, err.min(), err.argmin())
    z = np.load(f"experiments/cpu/{e['suite']}_0_Original_0_frozen.npz")
    for v, k in [("agentview_image", "img"), ("robot0_eye_in_hand_image", "wrist")]:
        img = rgb(e[k][0]).astype(float)
        ref = z[v][10]
        print(k, abs(img - ref).mean(), abs(img - ref[::-1, ::-1]).mean())
