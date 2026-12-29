from pathlib import Path
import csv, hashlib, statistics
from s2_train import (
    R,
    C,
    D,
    E,
    data,
    metrics,
    torch,
    restore,
    pod,
    json,
    evaluate,
    names,
)
import numpy as np


def table(name, rows):
    with (R / "tables" / f"stage2b_{name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def oracle(T, y, m):
    T = T.double()
    s = torch.linalg.svdvals(T)
    prob = s / s.sum()
    res = torch.zeros_like(y, dtype=torch.double)
    for length in range(1, 9):
        ids = m.sum(1) == length
        A = T[:length]
        target = y[ids, :length].double()
        res[ids, :length] = target - A @ (torch.linalg.pinv(A) @ target)
    return dict(
        singular=s.tolist(),
        condition=float(s[0] / s[-1]),
        numeric_rank=int(torch.linalg.matrix_rank(T)),
        effective_rank=float((-torch.special.xlogy(prob, prob)).sum().exp()),
        **errors(res[m]),
    )


def errors(e):
    return dict(
        rmse=float(e.square().mean().sqrt()),
        axis_rmse=e.square().mean(0).sqrt().tolist(),
        mae=float(e.abs().mean()),
        axis_mae=e.abs().mean(0).tolist(),
    )


def read(path):
    return json.loads(path.read_text())


@torch.inference_mode()
def main():
    train, a, b, mask, _ = data("train_nonoverlap")
    bases = [pod(y, mask).cpu() for y in (a, b)]
    del train
    v, o, x, m, _ = data("validation")
    ref = read(E / "reference.json")
    runs = [
        read(p)
        for p in sorted(E.glob("*_[ABC]_*.json"))
        if not p.name.startswith("live")
    ]
    assert len(runs) == 63
    val = read(R / "manifests/s1b_v1/validation.json")
    suites = np.array(
        [r["suite"] for r in val["episodes"] for i in range(int(r["chunks"]))]
    )
    strat = []

    def by_suite(key, p):
        for suite in np.unique(suites):
            idx = torch.tensor(suites == suite, device="cuda")
            strat.append(
                dict(
                    key=key,
                    suite=suite,
                    valid_steps=int(m[idx].sum()),
                    **metrics(p[idx], x[idx], m[idx]),
                )
            )

    by_suite("original", o)
    history = []
    results = []
    diagnostics = []
    index = []
    for run in runs:
        k = run["key"]
        mode = run["mode"]
        j = int(mode != "A")
        y = [o, x][j]
        dest = C / k
        path = dest / "best.pt"
        model = restore(path)
        p = evaluate(model, v)
        by_suite(k, p)
        assert p.shape == y.shape and torch.isfinite(p).all()
        for z, target in enumerate([o, x]):
            assert abs(metrics(p, target, m)["mae"] - run["best"][z]["mae"]) < 1e-6
        assert (
            run["best_epoch"]
            == min(run["logs"], key=lambda r: r["val"]["mae"])["epoch"]
        )
        for l in run["logs"]:
            snap = torch.load(D / f"{k}_{l['epoch']:02}.pt", weights_only=True)
            assert torch.equal(snap["valid"], m.cpu()[snap["indices"]])
            assert torch.equal(snap["expert"], x.cpu()[snap["indices"]])
            assert torch.equal(snap["oft"], o.cpu()[snap["indices"]])
            if "basis" in snap:
                torch.testing.assert_close(
                    snap["basis"] @ snap["coeff"], snap["pred"], atol=1e-5, rtol=1e-5
                )
            history.append(
                dict(
                    key=k,
                    **{
                        f: run[f]
                        for f in [
                            "name",
                            "mode",
                            "seed",
                            "encoder",
                            "decoder",
                            "total",
                            "seconds",
                            "gpu",
                            "best_epoch",
                        ]
                    },
                    input="8x7x4096",
                    **{
                        f: l[f]
                        for f in (
                            "epoch",
                            "updates",
                            "chunks",
                            "valid_steps",
                            "train",
                            "grad",
                            "delta",
                            "lr",
                        )
                    },
                    sv=l.get("sv", []),
                    **l["val"],
                )
            )
        for i in [0, 1, l["epoch"] // 2, l["epoch"]]:
            assert (
                torch.load(
                    dest / f"epoch{i}.pt", map_location="cpu", weights_only=True
                )["epoch"]
                == i
            )
        assert (
            l["chunks"] == l["epoch"] * 28012
            and l["valid_steps"] == l["epoch"] * 219331
        )
        snap = torch.load(D / f"{k}_{run['best_epoch']:02}.pt", weights_only=True)
        torch.testing.assert_close(
            model.predict_action(v[snap["indices"]].reshape(-1, 56, 4096)).cpu(),
            snap["pred"],
            atol=1e-5,
            rtol=1e-5,
        )
        index.append(
            dict(
                key=k,
                path=str(path.relative_to(R)),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                epoch=run["best_epoch"],
                parent=k.replace("_C_", "_A_") if mode == "C" else "",
                parameters=run["total"],
            )
        )
        if hasattr(model, "trunk"):
            actual = errors((p - y)[m].double().cpu())
            for label, T in [
                ("learned", model.T.cpu()),
                ("pod", bases[j][:, : model.rank]),
            ]:
                d = oracle(T, y.cpu(), m.cpu())
                if label == "learned":
                    assert d["rmse"] <= actual["rmse"] + 1e-6
                diagnostics.append(
                    dict(
                        key=k,
                        basis=label,
                        rank=model.rank,
                        **d,
                        **{"actual_" + f: t for f, t in actual.items()},
                    )
                )
    for run in [dict(key="original", best=ref["best"]), *runs]:
        for target, met in zip(["oft", "expert"], run["best"]):
            results.append(dict(key=run["key"], target=target, **met))
    table("suite_expert", strat)
    table("prediction", results)
    table("training", history)
    table("oracle", diagnostics)
    table("checkpoints", index)
    summary = []
    for name in names:
        for mode in "ABC":
            rows = [r for r in runs if r["name"] == name and r["mode"] == mode]
            for j in range(2):
                vals = [r["best"][j]["mae"] for r in rows]
                summary.append(
                    dict(
                        name=name,
                        mode=mode,
                        target=["oft", "expert"][j],
                        seeds=len(vals),
                        mean=statistics.mean(vals),
                        sd=statistics.stdev(vals) if len(vals) > 1 else "",
                    )
                )
    table("summary", summary)
    print(len(history), len(index), len(diagnostics))


def verify_live():
    live = [read(p) for p in sorted(E.glob("live_*.json"))]
    for r in live:

        def states(k):
            return np.load(E / f"live_{k}_{r['suite']}.npz")

        src = states("original")
        z = states(r["key"])
        stats = read(Path(".runtime/hub/dataset_statistics.json"))[
            r["suite"] + "_no_noops"
        ]["action"]
        lo, hi = np.array(stats["q01"]), np.array(stats["q99"])
        pred = z["plans"].reshape(-1, 7)[: r["steps"]]
        decoded = np.where(
            stats["mask"], 0.5 * (pred + 1) * (hi - lo + 1e-8) + lo, pred
        )
        decoded[:, 6] = -np.sign(2 * decoded[:, 6] - 1)
        np.testing.assert_allclose(decoded, z["sent"][10:], atol=1e-7, rtol=0)
        r["max_command_error"] = float(np.abs(decoded - z["sent"][10:]).max())
        for f in ["initial", "post"]:
            np.testing.assert_allclose(z[f], src[f], rtol=0, atol=1e-9)
    assert len(live) == 32
    table("rollouts", live)


if __name__ == "__main__":
    import sys

    if "live" not in sys.argv:
        main()
    if "offline" not in sys.argv:
        verify_live()
