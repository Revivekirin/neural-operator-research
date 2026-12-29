"""Specify comparisons and hash validation-selected weights before loading withheld responses."""

from s46b_common import *
from s46b_eval import write
import csv, hashlib, collections

D2 = R / "diagnostics/stage46c"
C2 = R / "checkpoints/stage46c"
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def fix(p, text):
    if p.exists():
        assert p.read_text() == text
    else:
        with p.open("x") as f:
            f.write(text)


def verify():
    f = R / "manifests/stage46c_confirmation.json"
    spec = json.loads(f.read_text())
    for p, h in spec["lock"].items():
        assert sha(R / p) == h, p
    return spec


if __name__ == "__main__":
    assert len(list(C2.glob("*.npz"))) == 45
    history = []
    audit = []
    keys = []
    for p in sorted(C2.glob("*.npz")):
        name, seed = p.stem.split("_")
        cfg = np.load(p)
        h = cfg["history"]
        keys.append(p.stem)
        assert len(h) == 20 and cfg["epoch"] == h[h[:, 2].argmin(), 0]
        for step, loss, score in h:
            history.append(
                dict(
                    name=name, seed=seed, step=step, train_batch=loss, validation=score
                )
            )
    for r in csv.DictReader(open(R / "tables/stage46b_training.csv")):
        if r["seed"] == "0":
            continue
        tag = r["tag"]
        name = r["model"]
        new = name if "+" in name else "pure+" + name
        p = C2 / f"{new}_{r['seed']}.npz"
        h = np.load(C / f"{tag}_fit.npz")["history"]
        extra = {}
        if p.exists() and r["budget"] == "full" and name != "pod":
            h2 = np.load(p)["history"]
            np.testing.assert_array_equal(h, h2[:10])
            extra = dict(
                new_best=h2[:, 2].min(),
                new_step=int(h2[h2[:, 2].argmin(), 0]),
                new_last=h2[-1, 2],
                delta_best=h2[:, 2].min() - h[:, 2].min(),
            )
        audit.append(
            dict(
                tag=tag,
                selected400=int(r["epoch"] == "400"),
                old_step=r["epoch"],
                old_best=h[:, 2].min(),
                old_last=h[-1, 2],
                old_change_320_400=h[-1, 2] - h[-3, 2],
                extended=int(bool(extra)),
                **{
                    k: extra.get(k, "")
                    for k in ["new_best", "new_step", "new_last", "delta_best"]
                },
            )
        )
    assert sum(r["selected400"] for r in audit) == 46
    write(R / "tables/stage46c_convergence.csv", audit)
    write(D2 / "history.csv", history)
    keep = [
        *C2.glob("*.pt"),
        *C2.glob("*.npz"),
        C / "osc_full_0.npz",
        R / "manifests/execution_operator_v2.json",
        R / "tables/stage46a_physical_conditions.csv",
    ]
    spec = dict(
        version=1,
        sources=[46, 47],
        dataset="execution_operator_v2",
        nominal=180,
        selection="All 45 fits fixed by minimum v2 validation normalized state MSE at steps 40:40:800. No selection by transfer or confirmation.",
        primary="Mean trajectory Euclidean TCP RMSE in mm on nominal seen periods. Average seeds first, then equal reset weight. Compare mech+causal with A, mech+mlp, mech+gru, osc+causal and pure+causal. Require lower error on each reset for a directional replication per comparison.",
        secondary="All other models and ablations descriptive, 25 and 5 Hz, shifts, contact, limits, horizons and recursion reported separately. Single task, no significance claim.",
        models=keys,
        lock={str(p.relative_to(R)): sha(p) for p in sorted(keep)},
    )
    fix(R / "manifests/stage46c_confirmation.json", json.dumps(spec, indent=2) + "\n")
    print(
        "extensions",
        sum(r["extended"] for r in audit),
        "last",
        sum(r["extended"] * r["selected400"] for r in audit),
    )
