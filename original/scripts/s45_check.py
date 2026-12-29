"""Independent reload of selected weights. Audit physical reference and prefixes."""

from s45_fit import *
from models.execution_dynamics import Dynamics
import torch, csv, hashlib, collections

torch.set_num_threads(1)
for line in (D / "checkpoint.sha256").read_text().splitlines():
    h, f = line.split()
    assert hashlib.sha256((R / f).read_bytes()).hexdigest() == h
timings = []
for i in (0, 1, 2, 4):
    with np.load(D / f"reference{i}.npz") as f:
        for r in rows:
            if not r["state"].startswith(str(i)):
                continue
            path = R / r["file"]
            timings.append(float(f[path.stem + "_seconds"]))
            with np.load(path) as orig:
                for k in ("tcp", "orientation", "twist", "qpos", "qvel"):
                    np.testing.assert_array_equal(orig[k][::25], f[path.stem + "_" + k])
assert len(timings) == 432
print("reference", len(timings), np.median(timings))
for path in sorted((D / "pred").glob("*.npz")):
    name, k, seed, n = path.stem.split("-")
    tr, va, scale, mu, sd, us = prep(int(n))
    with np.load(path) as z:
        out = z["pred"]
        if seed != "0":
            weights = torch.load(
                C / (path.stem + ".pt"), map_location="cpu", weights_only=True
            )
            model = Dynamics(name, int(k), X.shape[1], weights["P"])
            model.load_state_dict(weights)
            model.eval()
            with torch.no_grad():
                pred = (
                    model(
                        torch.FloatTensor((X - mu) / sd), torch.FloatTensor(U / us)
                    ).numpy()
                    * scale
                )
            np.testing.assert_array_equal(pred, out)
        if name in ("one", "ar", "causal", "masked", "gru") or seed == "0":
            np.testing.assert_allclose(
                out[a["pairs"], :4], out[432:, :4], rtol=0, atol=1e-9
            )
print("Verified model reloads and causal predictions")
groups = collections.defaultdict(list)
keys = "model rank ntrain mode split stratum count states".split()
for r in csv.DictReader(open(R / "tables/stage45_generalization.csv")):
    groups[tuple(r[k] for k in keys)].append(r)
with open(R / "tables/stage45_seed_summary.csv", "w", newline="") as f:
    metrics = [k for k in r if k not in keys + ["seed"]]
    w = csv.writer(f)
    w.writerow(keys + ["runs"] + [k + t for k in metrics for t in ("_mean", "_sd")])
    for key, rs in groups.items():
        assert len(rs) == (1 if rs[0]["seed"] == "0" else 3)
        vals = np.array([[float(x[k]) for k in metrics] for x in rs])
        w.writerow(
            [
                *key,
                len(rs),
                *np.stack(
                    [
                        vals.mean(0),
                        vals.std(0, ddof=1) if len(rs) > 1 else np.zeros(len(metrics)),
                    ],
                    1,
                ).flatten(),
            ]
        )
