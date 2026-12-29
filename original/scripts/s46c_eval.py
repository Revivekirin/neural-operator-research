from s46b_common import *
import s46b_eval as ev
from s46c_freeze import verify
import csv, collections

spec = verify()
B = D
D = R / "diagnostics/stage46c"
C = R / "checkpoints/stage46c"


def write(k, rs):
    ev.write(R / f"tables/stage46c_{k}.csv", rs)


results = []
physics = []
cons = []
placement = []
recur = []
for path in [D, D / "confirm"]:
    confirmed = path != D
    if confirmed:
        data = np.load(path / "data.npz")
        X, Y, U, L, H = [data[k] for k in ("X", "Y", "U", "L", "H")]
        rows = json.loads((path / "rows.json").read_text())
        valid = np.arange(160) < L[:, None]
    ev.L = L
    ev.X = X
    ev.valid = valid
    partition = "confirm" if confirmed else "development"
    groups = collections.defaultdict(list)
    for i, r in enumerate(rows):
        for g in ev.groups(r):
            groups[g].append(i)
        if r["protocol"] == "test":
            groups["phase_" + r["phase"]].append(i)
    ids = np.where([r["protocol"] != "train" for r in rows])[0]
    test = np.array(groups["test"])
    loc = np.zeros(len(X), int)
    loc[ids] = np.arange(len(ids))
    ix = np.array([i for i in ids if rows[i]["split"] == "test"])
    a, b = [[i for i in test if rows[i]["family"] == f] for f in ("late", "zero")]
    assert len(a) == len(test) // 15
    np.testing.assert_array_equal(Y[a, :20], Y[b, :20])
    for tag in ["A", "B", "C", "D", "E", "osc"] + spec["models"]:
        name, seed = tag.split("_") if "_" in tag else (tag, "0")
        file = (
            path / "pred" / f"{tag}.npy"
            if tag != "osc" or confirmed
            else B / "pred/osc_full_0.npy"
        )
        p = np.load(file, mmap_mode="r")
        assert np.isfinite(p).all()
        values = ev.metrics(p[ids].astype(float), Y[ids], ids)
        np.savez_compressed(path / "metrics" / f"{tag}.npz", ids=ids, **values)
        timing = 0
        params = 0
        flag = None
        flag_source = "none"
        if name in ("A", "B", "C", "D", "E"):
            m = np.load(path / f"{tag}_flags.npz")
            timing = float(m["ms"])
            flag = m["flags"]
            assert m["peak"].max() <= 1
            flag_source = "simulation"
        elif name == "osc":
            timing = json.loads((B / "logs/osc_full_0.json").read_text())["ms"]
        else:
            fit = np.load(C / f"{tag}.npz")
            params = int(fit["params"])
            timing = float(fit["ms"])
            if name.startswith("osc+"):
                timing += json.loads((B / "logs/osc_full_0.json").read_text())["ms"]
            if name == "mech+force":
                flag = np.load(path / f"{tag}_flags.npy")
                flag_source = "in_loop"
            elif name.startswith("mech+"):
                m = np.load(path / "A_flags.npz")
                flag = m["flags"]
                flag_source = "base_only"
                timing += float(m["ms"])
        for g, idxs in groups.items():
            meta = dict(
                partition=partition,
                model=name,
                seed=seed,
                group=g,
                count=len(idxs),
                sources=len(set(rows[i]["source"] for i in idxs)),
            )
            record = dict(**meta, **{k: v[loc[idxs]].mean() for k, v in values.items()})
            results.append(record)
            if name in ("A", "B", "C", "D", "E"):
                physics.append(dict(**record, ms_400=timing))
            if name in ["mech+causal", "mech+velocity", "mech+accel", "mech+force"]:
                placement.append(record)
        err = np.linalg.norm(p[a, :20, 14:17] - p[b, :20, 14:17], axis=2) * 1000
        if not tag.startswith(("pure+pod", "osc+pod", "mech+pod")):
            assert np.max(abs(p[a, :20] - p[b, :20])) < 1e-5
        flagmetrics = {
            "accuracy": "",
            "recall": "",
            "specificity": "",
            "tick_accuracy": "",
        }
        if flag is not None:
            truth = np.array([bool(int(rows[i]["torque_limited"])) for i in test])
            pred = flag[test].any(1)
            limits = np.array([80.0] * 5 + [12.0] * 2)
            true_ticks = (
                abs(data["tau"][test] if confirmed else Tau[test]) > limits
            ).any(2)
            np.testing.assert_array_equal(true_ticks.any(1), truth)
            flagmetrics = dict(
                accuracy=(pred == truth).mean(),
                recall=pred[truth].mean(),
                specificity=1 - pred[~truth].mean(),
                tick_accuracy=(true_ticks == flag[test])[valid[test]].mean(),
            )
        cons.append(
            dict(
                partition=partition,
                model=name,
                seed=seed,
                initial_boundary_error=0,
                kin_mrad=values["kin_mrad"][loc[test]].mean(),
                measured_mrad=values["measured_kin_mrad"][loc[test]].mean(),
                leak_mean_mm=err.max(1).mean(),
                leak_max_mm=err.max(),
                torque_source=flag_source,
                **flagmetrics,
                ms_400=timing,
                neural_params=params,
            )
        )
        if seed != "0":
            rec = np.load(path / f"rec_{tag}.npz")
            ri = rec["ids"]
            rp = rec["pred"]
            assert np.isfinite(rp).all()
            for hz in (5, 10, 20, 25, 50):
                keep = 100 // H[ri] == hz
                for letter, pr in [("recursive", rp[keep]), ("direct", p[ri[keep]])]:
                    d = (
                        np.linalg.norm(pr[:, :, 14:17] - Y[ri[keep], :, 14:17], axis=-1)
                        * 1000
                    )
                    recur.append(
                        dict(
                            partition=partition,
                            model=name,
                            seed=seed,
                            hz=hz,
                            mode=letter,
                            count=len(d),
                            tcp_mm=np.sqrt((d * d).mean(1)).mean(),
                            worst_mm=d.max(),
                            **{
                                f"end{t}_mm": d[:, t - 1].mean()
                                for t in [40, 80, 120, 160]
                            },
                        )
                    )
    rt = []
    for sid in set(rows[i]["source"] for i in ix):
        with np.load(
            path / f"reference_{sid}.npz" if confirmed else B / f"reference_{sid}.npz"
        ) as reference:
            for i in ix:
                if rows[i]["source"] != sid:
                    continue
                key = Path(rows[i]["file"]).stem
                np.testing.assert_allclose(
                    reference[key + "_tcp"][1:] - X[i, 18:21],
                    Y[i, : L[i], 14:17],
                    atol=1e-12,
                )
                if L[i] == 40:
                    rt.append(float(reference[key + "_ms"]))
    physics.append(
        dict(**{k: "" for k in physics[0]}, **{})
        | dict(
            partition=partition,
            model="F",
            seed=0,
            group="test_all_rates_shifts",
            count=len(ix),
            sources=len(set(rows[i]["source"] for i in ix)),
            tcp_mm=0,
            ms_400=np.median(rt),
        )
    )
for key, rs in [
    ("generalization", results),
    ("physical_consistency", cons),
    ("physics_ablation", physics),
    ("residual_placement", placement),
    ("recursion", recur),
]:
    write(key, rs)
means = collections.defaultdict(list)
for r in results:
    means[r["partition"], r["model"], r["group"]].append(r)
write(
    "means",
    [
        dict(
            partition=k[0],
            model=k[1],
            group=k[2],
            count=v[0]["count"],
            seeds=len(v),
            **{col: np.mean([z[col] for z in v]) for col in list(v[0])[6:]},
            sd=np.std([r["tcp_mm"] for r in v], ddof=1) if len(v) > 1 else 0,
        )
        for k, v in means.items()
    ],
)
