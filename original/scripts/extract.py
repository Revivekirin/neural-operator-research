"""Replay recorded decision frames only. No new environment transitions."""

import argparse, os, hashlib, time, json, csv
from pathlib import Path
import numpy as np
import torch

R = Path(os.environ["AO_ROOT"])
cfg = json.loads((R / "configs/stage0.json").read_text())
assert (cfg["history"], cfg["warmup"], cfg["horizon"], cfg["method"], cfg["dtype"]) == (
    8,
    10,
    8,
    "frozen",
    "bfloat16",
)
hub = json.loads(Path("manifests/hub.json").read_text())
assert cfg["checkpoint"] == hub["sha"]
source = json.loads(Path("manifests/episodes.json").read_text())
args = argparse.ArgumentParser()
args.add_argument("--split", choices=["train", "val", "test", "all"], default="all")
args.add_argument("--shard", type=int, default=0)
args.add_argument("--shards", type=int, default=1)
args.add_argument("--limit", type=int)
a = args.parse_args()
assert 0 <= a.shard < a.shards
with open("tables/episodes.csv") as f:
    rows = [
        r
        for r in csv.DictReader(f)
        if r["method"] == cfg["method"] and a.split in ("all", r["stage"])
    ]
jobs = sorted(
    rows, key=lambda r: ({"train": 0, "val": 1, "test": 2}[r["stage"]], r["key"])
)[a.shard :: a.shards][: a.limit]
todo = []
for r in jobs:
    dest = R / "feature_cache" / r["stage"] / (r["key"] + ".pt")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        old = torch.load(dest, map_location="cpu", weights_only=True)
        assert (
            old["config"] == cfg
            and old["sha"] == source[r["path"]]["sha256"]
            and old["hidden"].shape == (int(r["queries"]), 8, 7, 4096)
        )
    else:
        todo.append((r, dest))
print("pending", len(todo), "cached", len(jobs) - len(todo))
if not todo:
    quit()
start = time.perf_counter()
from adapters.policy import Policy, ev

p = Policy()
buf = []


def capture(module, inputs, output):
    buf.append(inputs[0].detach().reshape(8, 7, 4096).cpu())


p.head.model.register_forward_hook(capture)
torch.cuda.synchronize()
print("load_seconds", time.perf_counter() - start)
rgb = ["agentview_image", "robot0_eye_in_hand_image"]
keys = [
    "robot0_joint_pos",
    "robot0_joint_vel",
    "robot0_eef_pos",
    "robot0_gripper_qpos",
    "robot0_eef_quat",
]
for r, dest in todo:
    t = time.perf_counter()
    with open(r["path"], "rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    assert sha == source[r["path"]]["sha256"]
    with np.load(r["path"]) as z:
        m = json.loads(str(z["meta"]))
        assert (
            m["key"] == r["key"]
            and m["stage"] == r["stage"]
            and m["method"] == "frozen"
        )
        p.suite(m["suite"])
        assert p.cfg.unnorm_key == m["unnorm"]
        d = {
            k: z[k]
            for k in keys + rgb + ["sent", "normalized", "planned", "features", "chunk"]
        }
        boundaries = z["boundary"]
        assert np.array_equal(boundaries, np.arange(0, m["steps"], 8))
        hist = []
        states = []
        ms = []
        buf.clear()
        for j, b in enumerate(boundaries):
            i = int(b) + 10
            obs = {k: d[k][i] for k in rgb + keys}
            states.append(ev.prepare_observation(obs, 224)[0]["state"])
            hist.append(
                np.column_stack(
                    [d[k][i - 7 : i + 1] for k in keys[:4]]
                    + [d["sent"][i - 8 : i]]
                    + [d[keys[-1]][i - 7 : i + 1]]
                )
            )
            torch.cuda.synchronize()
            begin = time.perf_counter()
            x, u, n, h, _ = p.query(obs, m["instruction"])
            torch.cuda.synchronize()
            ms.append(1000 * (time.perf_counter() - begin))
            for name, v in [
                ("normalized", n),
                ("planned", u),
                ("chunk", x),
                ("features", h.astype(np.float16)),
            ]:
                np.testing.assert_array_equal(
                    v, d[name][j], err_msg=f"{dest.name} {j} {name}"
                )
        hidden = torch.stack(buf)
        assert (
            hidden.shape == (len(boundaries), 8, 7, 4096)
            and hidden.dtype == torch.bfloat16
            and torch.isfinite(hidden).all()
        )
        item = dict(
            config=cfg,
            sha=sha,
            path=r["path"],
            meta=m,
            hidden=hidden,
            history=torch.tensor(np.stack(hist)).float(),
            proprio=torch.tensor(np.stack(states)).float(),
            boundary=torch.tensor(boundaries),
            valid=torch.tensor(boundaries[:, None] + np.arange(8) < m["steps"]),
            query_ms=torch.tensor(ms),
            **{k: torch.tensor(d[k]) for k in ["normalized", "planned", "chunk"]},
        )
        tmp = dest.with_suffix(f".{os.getpid()}.tmp")
        torch.save(item, tmp)
        tmp.replace(dest)
        print(
            json.dumps(
                dict(
                    key=m["key"],
                    queries=len(ms),
                    wall_s=time.perf_counter() - t,
                    median_ms=float(np.median(ms)),
                    peak=torch.cuda.max_memory_allocated(),
                )
            )
        )
