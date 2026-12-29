from s45_fit import *
from scipy.spatial.transform import Rotation
import csv, hashlib


def write(p, items):
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, list(items[0]))
        w.writeheader()
        w.writerows(items)


def table(k, v):
    write(R / "tables" / ("stage45_" + k + ".csv"), v)


def rmse(z):
    return np.sqrt(np.mean(z * z, axis=1))


def dist(z):
    return 1000 * np.linalg.norm(z[:, :, 14:17], axis=-1)


def errors(y, p):
    d = p - y
    tcp = dist(d)

    def rot(x):
        return Rotation.from_rotvec(x[:, :, 17:20].reshape(-1, 3))

    angle = np.rad2deg((rot(p) * rot(y).inv()).magnitude()).reshape(len(p), 8)
    flat = lambda i: rmse(d[:, :, blocks[i]].reshape(len(p), -1))
    return dict(
        tcp_mm=rmse(tcp),
        end_mm=tcp[:, -1],
        max_mm=tcp.max(1),
        late_mm=rmse(tcp[:, 4:]),
        deg=rmse(angle),
        q_rad=flat(0),
        dq_rad_s=flat(1),
        velocity_m_s=flat(4),
        **{f"mm_{50 * (j + 1)}": tcp[:, j] for j in range(8)},
    )


def subspace(y, p, B, scale):
    L, s, _ = np.linalg.svd(B, full_matrices=False)
    frac = s / s.sum(1, keepdims=True)
    proj = L @ L.transpose(0, 2, 1)
    oracle = proj @ y
    inside = proj @ (p - y)
    np.testing.assert_allclose(proj @ p, p, atol=2e-5)
    err = lambda z: np.sqrt(((z / scale) ** 2).mean((1, 2)))
    return dict(
        oracle_mm=rmse(dist(oracle - y)),
        inside_mm=rmse(dist(inside)),
        oracle_scaled=err(oracle - y),
        inside_scaled=err(inside),
        condition=s[:, 0] / s[:, -1],
        effective_rank=np.exp(-(frac * np.log(frac)).sum(1)),
        variation=np.linalg.norm(proj - proj[:432][tr].mean(0), axis=(1, 2)),
    )


def labels(r):
    return [r["split"], "combined"] if "+" in r["split"] else [r["split"]]


groups = {}
for j, r in enumerate(rows):
    for split in labels(r):
        for stratum in [
            "all",
            "contact" if int(r["contact_ticks"]) else "noncontact",
            "saturated" if int(r["saturated_steps"]) else "unsaturated",
            "limited" if int(r["arm_clip_ticks"]) else "unlimited",
        ]:
            groups.setdefault((split, stratum), []).append(j)
training = []
general = []
causal = []
physical = []
operator = []
history = []
pairs = a["pairs"]
for path in sorted((D / "pred").glob("*.npz")):
    name, k, seed, n = path.stem.split("-")
    meta = dict(model=name, rank=k, seed=seed, ntrain=n)
    tr = prep(int(n))[0]
    with np.load(path) as f:
        z = dict(f)
    p = z["pred"]
    scale = z["scale"]
    assert p.shape == Y.shape and np.isfinite(p).all()
    training.append(
        dict(
            **meta,
            params=int(z["params"]),
            median_ms=float(z["ms"]),
            best_epoch=int(z["epoch"]),
            checkpoint=str(
                (C / (path.stem + (".pt" if seed != "0" else ".npz"))).relative_to(R)
            ),
        )
    )
    for ep, l, v in z.get("history", []):
        history.append(dict(**meta, epoch=int(ep), loss=l, val=v))
    for j, i in enumerate(pairs):
        truth = Y[[i, 432 + j]]
        pred = p[[i, 432 + j]]
        d = dist(pred - truth)
        leakage = dist(pred[:1] - pred[1:])[0, :4]
        causal.append(
            dict(
                **meta,
                state=rows[i]["state"],
                hz=rows[i]["hz"],
                split=rows[i]["split"],
                actual_prefix_max_mm=dist(truth[:1] - truth[1:])[0, :4].max(),
                prefix_max_mm=leakage.max(),
                prefix_scaled_max=abs((pred[0, :4] - pred[1, :4]) / scale).max(),
                prefix_rmse_mm=np.mean(rmse(d[:, :4])),
                suffix_rmse_mm=np.mean(rmse(d[:, 4:])),
                actual_end_gap_mm=dist(truth[:1] - truth[1:])[0, -1],
                pred_end_gap_mm=dist(pred[:1] - pred[1:])[0, -1],
            )
        )
    if "basis" in z and name != "causal":
        stats = subspace(Y, p, z["basis"].astype(float), scale)
        for (split, st), idx in groups.items():
            operator.append(
                dict(
                    **meta,
                    split=split,
                    stratum=st,
                    count=len(idx),
                    **{k: v[idx].mean() for k, v in stats.items()},
                )
            )
    for key in ["pred", "teacher"]:
        if key not in z:
            continue
        e = errors(Y[:432], z[key][:432])
        for i, r in enumerate(rows):
            physical.append(
                dict(
                    **meta,
                    mode=key,
                    row=i,
                    state=r["state"],
                    family=r["family"],
                    split=r["split"],
                    **{k: v[i] for k, v in e.items()},
                )
            )
        for (split, st), idx in groups.items():
            if split == "train":
                idx = sorted(set(idx) & set(tr))
            if not idx:
                continue
            general.append(
                dict(
                    **meta,
                    mode=key,
                    split=split,
                    stratum=st,
                    count=len(idx),
                    states=len(set(rows[i]["state"] for i in idx)),
                    **{k: v[idx].mean() for k, v in e.items()},
                    median_tcp_mm=np.median(e["tcp_mm"][idx]),
                )
            )
assert len(training) == 96
for k, v in [
    ("training", training),
    ("generalization", general),
    ("causality", causal),
    ("physical_errors", physical),
    ("subspace", operator),
]:
    table(k, v)
write(D / "history.csv", history)
with (D / "checkpoint.sha256").open("w") as f:
    for p in sorted(C.glob("*")):
        print(
            hashlib.sha256(p.read_bytes()).hexdigest(),
            p.relative_to(R),
            sep="  ",
            file=f,
        )
