from s3_verify import *



def save(name, rows):
    with (R / "tables" / f"stage3_{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def target_grasps(z):
    m = z["meta"]
    targets = {g[1] for g in m["goals"] if g[0].lower() in ("in", "on")}
    return z["grasp"][:, np.isin(m["objects"], list(targets))].any(axis=1)


def intervals(mask):
    # State 0 is the settled initial observation. Endpoints are inclusive.
    edges = np.flatnonzero(np.diff(mask.astype(int), prepend=0, append=0))
    return ", ".join(str(a) if b == a + 1 else f"{a}-{b-1}"
                     for a, b in edges.reshape(-1, 2))


def phase(z):
    m = z["meta"]
    if m["success"]:
        return "success"
    if z["goal"][-1].any():
        return "partial goal"
    touched = set(np.array(m["objects"])[z["grasp"].any(0)])
    targets = {g[1] for g in m["goals"] if g[0].lower() in ("in", "on")}
    if not targets:
        return "articulation unresolved"
    if not touched:
        return "no detected grasp"
    if targets.isdisjoint(touched):
        return "non-target grasp"
    return (
        "target grasp detected at timeout" if target_grasps(z)[-1] else "released before completion"
    )


def compare(z, k):
    a = z["matched"][list(z["heads"]).index(k)]
    b = z["matched"][0]
    p, q = [decode(v, z["meta"]["suite"])[1] for v in [a, b]]

    def cosine(x, y):
        mag = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
        return (
            float(np.mean((x * y).sum(-1)[mag > 1e-8] / mag[mag > 1e-8]))
            if (mag > 1e-8).any()
            else ""
        )

    return dict(
        mae=float(abs(a - b).mean()),
        xyz_cos=cosine(p[..., :3], q[..., :3]),
        rot_cos=cosine(p[..., 3:6], q[..., 3:6]),
        grip_disagree=float(np.mean(p[..., 6] != q[..., 6])),
    )


def pct(x, n):
    return float(np.percentile(x, n))


def main():
    original = {}
    for r in cases:
        z, eq = reference(r)
        assert eq and z["meta"]["success"] == (r["success"] == "True")
        original[r["key"]] = z
    keys = list(z["heads"])
    assert len(keys) == 13 and keys[0] == "original"
    assert set(keys[1:]) == {
        f"{name}_{mode}_42" for mode in "ABC" for name in ("gru", "coord", "deep4", "step")
    }
    rows = []
    agg = []
    events = []
    hashes = []
    for k in keys:
        group = []
        h = []
        w = []
        mode = "frozen" if k == "original" else k.split("_")[1]
        for r in cases:
            ref = original[r["key"]]
            z = read(k, r)
            err = verify(z, r, k)
            np.testing.assert_array_equal(z["heads"], keys)
            np.testing.assert_array_equal(z["initial"], ref["initial"])
            np.testing.assert_allclose(z["post"], ref["post"], atol=1e-9, rtol=0)
            np.testing.assert_allclose(
                z["matched"][:, 0], ref["matched"][:, 0], atol=1e-6, rtol=0
            )
            m = z["meta"]
            assert m["instruction"] == ref["meta"]["instruction"]
            h.extend(z["head_ms"])
            w.extend(z["query_ms"])
            first = np.flatnonzero(np.diff(z["sent"][:, 6], prepend=-1))
            for t in first:
                events.append(
                    dict(
                        model=k,
                        key=r["key"],
                        t=t,
                        seconds=t / 20,
                        command=z["sent"][t, 6],
                        event={-1: "open", 1: "close", 0: "neutral"}[z["sent"][t, 6]],
                        finger_qpos=z["fingers"][t].tolist(),
                    )
                )
            n = min(len(z["tcp"]), len(ref["tcp"]))
            dist = np.linalg.norm(z["tcp"][:n] - ref["tcp"][:n], axis=1)
            path = E / "episodes" / (k + "__" + r["key"] + ".npz")
            hashes.append(
                hashlib.sha256(path.read_bytes()).hexdigest()
                + "  "
                + str(path.relative_to(R))
            )
            rec = dict(
                protocol="C",
                training=mode,
                model=k,
                key=r["key"],
                suite=r["suite"],
                task=r["task"],
                state=0,
                success=m["success"],
                original_success=ref["meta"]["success"],
                phase=phase(z),
                target_grasp_states=intervals(target_grasps(z)),
                grasped="|".join(np.array(m["objects"])[z["grasp"].any(0)]),
                steps=m["steps"],
                queries=len(z["boundary"]),
                events=len(first),
                tcp_mean_delta_m=dist.mean(),
                tcp_max_delta_m=dist.max(),
                max_decode_error=err,
                head_p50_ms=pct(z["head_ms"], 50),
                query_p50_ms=pct(z["query_ms"], 50),
                head_p95_ms=pct(z["head_ms"], 95),
                query_p95_ms=pct(z["query_ms"], 95),
                **{"own_" + a: b for a, b in compare(z, k).items()},
                **{"ref_" + a: b for a, b in compare(ref, k).items()},
                trace=str(path.relative_to(R)),
            )
            rows.append(rec)
            group.append(rec)

        def count(s):
            return sum(q["success"] for q in group if q["suite"] == s)

        agg.append(
            dict(
                protocol="C",
                training=mode,
                model=k,
                success=sum(q["success"] for q in group),
                episodes=len(group),
                retained=sum(q["success"] and q["original_success"] for q in group),
                gained=sum(q["success"] and not q["original_success"] for q in group),
                lost=sum(not q["success"] and q["original_success"] for q in group),
                spatial=count("libero_spatial"),
                object=count("libero_object"),
                goal=count("libero_goal"),
                long=count("libero_10"),
                queries=len(h),
                head_p50_ms=pct(h, 50),
                head_p95_ms=pct(h, 95),
                query_p50_ms=pct(w, 50),
                query_p95_ms=pct(w, 95),
                **{
                    name: np.mean([q[name] for q in group])
                    for name in [
                        "ref_mae",
                        "own_mae",
                        "own_xyz_cos",
                        "own_rot_cos",
                        "own_grip_disagree",
                    ]
                },
            )
        )
    save("episodes", rows)
    save("nominal", agg)
    save("gripper_events", events)
    save("failures", [q for q in rows if not q["success"]])
    (E / "traces.sha256").write_text("\n".join(hashes) + "\n")
    print(len(rows), len(events), sum(q["queries"] for q in agg))


if __name__ == "__main__":
    main()
