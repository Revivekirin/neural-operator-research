from expert_io import R, shards, episodes, rgb, np, json, hashlib
import csv
import random

d = R / "experiments/rlinf_operator"
meta = list(csv.DictReader(open(R / "tables/expert_episodes.csv")))
rng = random.Random(341)
chosen = {}
for split, count in [("train", 50), ("val", 10)]:
    for suite in sorted(set(r["suite"] for r in meta)):
        for task in range(10):
            opts = [
                (r, i)
                for r in meta
                if r["split"] == split
                and r["suite"] == suite
                and int(r["task"]) == task
                for i in range(0, int(r["n"]) - 7, 8)
            ]
            for r, i in rng.sample(opts, count):
                chosen.setdefault(r["key"], []).append((r, i))
stats = json.load(open(d / "sft/dataset_statistics.json"))
assert stats == json.load(open(d / "grpo/dataset_statistics.json"))
st = stats["libero_130_no_noops_trajall"]["action"]
lo, hi = [np.array(st[k])[:6] for k in ("q01", "q99")]
records = []
imgs = []
actions = []
for path in shards():
    for e in episodes(path):
        for r, i in chosen.get(e["key"], []):
            assert (
                e["language"] == r["language"]
                and e["suite"] == r["suite"]
                and path.name == r["shard"]
            )
            imgs.append(rgb(e["img"][i]))
            actions.append(e["raw"][i : i + 8])
            records.append(
                dict(
                    id=e["key"],
                    suite=e["suite"],
                    task=int(r["task"]),
                    step=i,
                    split=r["split"],
                    shard=path.name,
                    record=e["i"],
                    text=e["language"],
                    image_sha256=hashlib.sha256(imgs[-1]).hexdigest(),
                )
            )
assert len(records) == 2400
a = np.stack(actions)
y = a.copy()
y[:, :, :6] = np.clip(2 * (a[:, :, :6] - lo) / (hi - lo + 1e-8) - 1, -1, 1)
y[:, :, 6] = 1 - np.clip(a[:, :, 6], 0, 1)
assert np.array_equal(-np.sign(2 * y[:, :, 6] - 1), a[:, :, 6])
tokens = 32000 - np.digitize(y, np.linspace(-1, 1, 256))
assert tokens.min() >= 31744 and tokens.max() < 32000
out = d / "panel.npz"
np.savez(out, rgb=np.stack(imgs), raw=a, y=y, tokens=tokens)
(R / "manifests/rlinf_operator_dataset.json").write_text(
    json.dumps(
        dict(
            dataset="openvla/modified_libero_rlds",
            revision="6ce6aaaaabdbe590b1eef5cd29c0d33f14a08551",
            seed=341,
            sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
            stats=stats,
            records=records,
        ),
        indent=1,
    )
)
print(len(records), len(chosen))
