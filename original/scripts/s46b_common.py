import json, sys, time
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
D = R / "diagnostics/stage46b"
C = R / "checkpoints/stage46b"
rows = json.loads((D / "rows.json").read_text())
X, Y, U, L, H, Tau = [v for v in np.load(D / "data.npz").values()]
idx = lambda split: np.where([r["protocol"] == split for r in rows])[0]
va = idx("validation")
valid = np.arange(160)[None] < L[:, None]
event = np.arange(160)[None] % H[:, None] == 0


def prep(budget):
    tr = idx("train")
    if budget == "small":
        # One of three resets per training task.
        tr = np.array(
            [
                i
                for i in tr
                if int(rows[i]["source"]) < 48 and int(rows[i]["source"]) % 2 == 0
            ]
        )
    assert len(set(rows[i]["source"] for i in tr)) == (14 if budget == "small" else 42)
    mu = X[tr].mean(0)
    sd = X[tr].std(0).clip(0.015)
    target = Y[tr][valid[tr]]
    scale = np.concatenate(
        [
            np.full(b - a, np.mean(target[:, a:b] ** 2) ** 0.5)
            for a, b in [(0, 7), (7, 14), (14, 17), (17, 20), (20, 23)]
        ]
    )
    return tr, mu, sd, scale


def commands(raw, period, clip=True):
    a = raw.clip(-1, 1) if clip else raw
    age = np.arange(raw.shape[1])[None] % period[:, None]
    return np.concatenate(
        [
            a,
            a * (age == 0)[:, :, None],
            age[:, :, None] * 0.1,
            np.broadcast_to(period[:, None, None] * 0.1, age.shape + (1,)),
        ],
        2,
    )


def latency(f):
    for i in range(3):
        f()
    t = []
    for i in range(15):
        s = time.perf_counter_ns()
        f()
        t.append((time.perf_counter_ns() - s) * 1e-6)
    return np.median(t)


def output(tag, p, ms, params, epoch=0):
    assert np.isfinite(p).all()
    np.save(D / "pred" / f"{tag}.npy", np.where(valid[:, :, None], p, 0).astype("f"))
    (D / "logs" / f"{tag}.json").write_text(
        json.dumps(dict(tag=tag, ms=float(ms), params=int(params), epoch=int(epoch)))
    )
