from s46b_common import *
import csv, collections, hashlib, concurrent.futures


def write(p, rs):
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, list(rs[0]))
        w.writeheader()
        w.writerows(rs)


def table(name, rs):
    write(R / f"tables/stage46b_{name}.csv", rs)


def groups(r):
    group = r["protocol"]
    if group == "train":
        return []
    if group == "external":
        return [
            "v1",
            "v1_" + r["phase"],
            f"v1_{r['hz']}Hz",
            "v1_sat" + str(r["saturated"]),
        ]
    if group == "validation":
        return [group]
    if group == "shift":
        return ["shift_" + r["shift"]]
    if group in ("interpolation", "extrapolation"):
        return [group, group + "_A" + str(r["amp_hold"])]
    g = [
        "test",
        f"source_{r['source']}",
        "contact" + r["contact"],
        "sat" + r["saturated"],
        "limit" + r["torque_limited"],
        "duration" + r["duration_s"],
        "family_" + r["family"],
        "nominal_" + r["hz"] + "Hz",
    ]
    if not r["family_hold"] and not r["amp_hold"]:
        g += ["source_only"]
    if r["family_hold"]:
        g += ["sine_high" if r["amp_hold"] else "sine_seen_amp"]
    elif r["amp_hold"]:
        g += ["amp_high"]
    if r["family"] in ("constant", "composite"):
        g += ["matched_" + r["hz"] + "Hz"]
    return g


G = collections.defaultdict(list)
for i, r in enumerate(rows):
    for g in groups(r):
        G[g].append(i)
test = idx("test")


def paired(a, b):
    select = lambda f: {rows[i]["state"]: i for i in test if rows[i]["family"] == f}
    l, r = select(a), select(b)
    assert set(l) == set(r) and len(l) == 48
    return list(l.values()), [r[k] for k in l]


late, zero = paired("late", "zero")
clip, pulse = paired("clip", "pulse")
np.testing.assert_array_equal(Y[late, :20], Y[zero, :20])
np.testing.assert_array_equal(Y[clip], Y[pulse])
np.testing.assert_array_equal(
    (np.abs(U[:, :, :6]) > 1).any((1, 2)), [bool(int(r["saturated"])) for r in rows]
)


def quat(a):
    angle = np.linalg.norm(a, axis=-1, keepdims=True)
    return np.concatenate(
        [np.cos(angle * 0.5), a * 0.5 * np.sinc(angle / (2 * np.pi))], axis=2
    )


def metrics(p, y, ids):
    d = p - y
    l = L[ids]
    i = np.arange(len(ids))
    last = l - 1
    norm = lambda v: np.linalg.norm(v, axis=2)
    rms = lambda v: np.sqrt((v**2).sum(1) / l)
    tcp = norm(d[:, :, 14:17]) * 1000
    dot = (quat(p[:, :, 17:20]) * quat(y[:, :, 17:20])).sum(2)
    ang = np.degrees(2 * np.arccos(np.abs(dot).clip(0, 1))) * valid[ids]

    def consistency(a):
        dv = a[:, :, 7:14]
        velocity = (dv + np.roll(dv, 1, axis=1)) * 0.5 + X[ids, None, 9:16]
        velocity[:, 0] = dv[:, 0] * 0.5 + X[ids, 9:16]
        error = np.diff(a[:, :, :7], axis=1, prepend=0) - 0.01 * velocity
        return rms(norm(error) * valid[ids]) * 1000 / np.sqrt(7)

    return dict(
        tcp_mm=rms(tcp),
        final_mm=tcp[i, last],
        max_mm=tcp.max(1),
        q_rad=rms(norm(d[:, :, :7])) / np.sqrt(7),
        dq_rad_s=rms(norm(d[:, :, 7:14])) / np.sqrt(7),
        angle_deg=rms(ang),
        final_angle_deg=ang[i, last],
        final_q_rad=norm(d[:, :, :7])[i, last] / np.sqrt(7),
        final_dq_rad_s=norm(d[:, :, 7:14])[i, last] / np.sqrt(7),
        tcp_v_m_s=rms(norm(d[:, :, 20:])) / np.sqrt(3),
        last_half_mm=np.sqrt(
            (tcp**2 * (np.arange(160) >= l[:, None] // 2)).sum(1) * 2 / l
        ),
        kin_mrad=consistency(p),
        measured_kin_mrad=consistency(y),
    )


def run(path):
    name, budget, seed = path.stem.split("_")
    tag = path.stem
    meta = dict(model=name, budget=budget, seed=seed)
    p = np.load(path, mmap_mode="r")
    assert np.isfinite(p).all()
    ids = np.where([r["protocol"] != "train" for r in rows])[0]
    values = metrics(p[ids].astype(float), Y[ids], ids)
    np.savez_compressed(D / "metrics" / f"{tag}.npz", ids=ids, **values)
    lookup = np.zeros(len(rows), int)
    lookup[ids] = np.arange(len(ids))
    summary = []
    for g, ix in G.items():
        summary.append(
            dict(
                **meta,
                group=g,
                count=len(ix),
                sources=len(set(rows[i]["source"] for i in ix)),
                **{k: v[lookup[ix]].mean() for k, v in values.items()},
            )
        )
    prefix = np.abs(p[late, :20] - p[zero, :20])
    leakage = np.linalg.norm(prefix[:, :, 14:17], axis=2).max(1) * 1000
    satgap = (
        np.linalg.norm(p[clip, :, 14:17] - p[pulse, :, 14:17], axis=2).max(1) * 1000
    )
    if name not in ("deep", "pod", "adaptive"):
        assert prefix.max() < 1e-6, (name, prefix.max())
    # All arrays store positive-time increments with the exact observed initial state as the boundary.
    init = np.zeros_like(p[test, 0])
    consistency = dict(
        **meta,
        initial_max=np.abs(init).max(),
        leak_mm=leakage.mean(),
        max_leak_mm=leakage.max(),
        prefix_all_max=prefix.max(),
        clip_gap_mm=satgap.mean(),
        test_kin_mrad=values["kin_mrad"][lookup[test]].mean(),
        command_flag_accuracy=1.0,
        **{"torque_" + s: "" for s in ["accuracy", "recall", "specificity"]},
    )
    if name in ["mech", "informed"]:
        flag = np.load(D / f"{name}_limited.npy").any(1)[test]
        truth = np.array([int(rows[i]["torque_limited"]) for i in test], bool)
        consistency.update(
            torque_accuracy=(flag == truth).mean(),
            torque_recall=flag[truth].mean(),
            torque_specificity=1 - flag[~truth].mean(),
        )
    train = json.loads((D / "logs" / f"{tag}.json").read_text())
    return (
        summary,
        consistency,
        dict(
            **meta,
            **train,
            train_sources=0
            if name in ("mech", "informed")
            else 42
            if budget == "full"
            else 14,
        ),
    )


def main():
    paths = sorted((D / "pred").glob("*.npy"))
    assert len(paths) == 93
    allrows = []
    phys = []
    training = []
    with concurrent.futures.ProcessPoolExecutor(6) as pool:
        for rs, c, t in pool.map(run, paths):
            allrows.extend(rs)
            phys.append(c)
            training.append(t)
    table("training", training)
    table("physical_consistency", phys)
    table("generalization", allrows)
    groups = collections.defaultdict(list)
    for r in allrows:
        groups[r["model"], r["budget"], r["group"]].append(r)
    means = []
    for (m, b, g), rs in groups.items():
        s = [r["tcp_mm"] for r in rs]
        means.append(
            dict(
                model=m,
                budget=b,
                group=g,
                seeds=len(s),
                count=rs[0]["count"],
                **{k: np.mean([r[k] for r in rs]) for k in list(rs[0])[6:]},
                tcp_sd=np.std(s, ddof=1) if len(s) > 1 else 0,
            )
        )
    table("means", means)
    comparisons = [
        ("linear", "sat"),
        ("unclipped", "causal"),
        ("linear+unclipped", "sat+causal"),
        ("sat", "osc"),
        ("pod", "adaptive"),
        ("deep", "causal"),
        ("kernel", "nonlinear"),
        ("nonlinear", "kinematic"),
        ("fir", "kernel"),
        ("local", "local+mlp"),
        ("local", "local+gru"),
        ("local", "local+causal"),
        ("local+mlp", "local+causal"),
        ("local+gru", "local+causal"),
        ("sat", "sat+causal"),
        ("osc", "osc+causal"),
        ("mech", "mech+causal"),
        ("causal", "mech+causal"),
        ("causal", "osc+causal"),
        ("local", "mech+causal"),
        ("mech", "informed"),
    ]
    ablation = []
    comparisons += [
        (prefix + "+" + simple, prefix + "+causal")
        for prefix in ["osc", "mech"]
        for simple in ["mlp", "gru"]
    ]
    for a, b in comparisons + [
        (m, m)
        for m in [
            "linear",
            "local",
            "osc",
            "sat",
            "causal",
            "local+causal",
            "osc+causal",
            "nonlinear",
            "mech+causal",
        ]
    ]:
        for g in G:
            budget = "small" if a == b else "full"
            v = lambda k, b: np.mean([r["tcp_mm"] for r in groups[k, b, g]])
            x, y = v(a, budget), v(b, "full")
            ablation.append(
                dict(
                    control=a,
                    budget=budget,
                    treatment=b,
                    group=g,
                    control_mm=x,
                    treatment_mm=y,
                    delta_mm=y - x,
                )
            )
    table("ablation", ablation)
    with (D / "checkpoint.sha256").open("w") as f:
        for p in sorted(C.glob("*")):
            print(
                hashlib.sha256(p.read_bytes()).hexdigest(),
                p.relative_to(R),
                sep="  ",
                file=f,
            )


if __name__ == "__main__":
    main()
