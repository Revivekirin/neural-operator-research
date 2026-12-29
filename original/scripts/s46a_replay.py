"""Cross-process replay of the complete parameter panel, from on-disk snapshots."""

from s46a_collect import (
    D,
    R,
    setup,
    baseline,
    design,
    response,
    np,
    store,
    json,
    phases,
    sys,
    os,
)


def replay(sid):
    root = D / f"s{sid:02}"
    meta = json.loads((root / "done.json").read_text())
    src = np.load(root / "source.npz")
    e, _ = setup(sid, 20)
    base = baseline(e, meta)
    checked = 0
    for j, (t, phase) in enumerate(phases.items()):
        x = dict(np.load(root / f"{phase}.npz"))
        for family, shift, u in design(sid, j, 20, src["command"][t : t + 8]):
            p = root / f"{phase}_20_{family}_{shift}.npz"
            z = response(e, x, u, shift, base)
            if family == "policy":
                for k in ("qpos", "qvel"):
                    np.testing.assert_array_equal(z[k][::25], src[k][t : t + 9])
            with np.load(p) as old:
                diff = [k for k in z if not np.array_equal(z[k], old[k])]
            if diff:
                assert (
                    os.getenv("REBUILD46") == "1"
                    and not (R / "manifests/execution_operator_v2.json").exists()
                ), (p, diff)
                repeat = response(e, x, u, shift, base)
                for k in z:
                    np.testing.assert_array_equal(z[k], repeat[k])
                print("refreshed", p.name, diff, flush=True)
                store(p, **z)
            checked += 1
    e.close()
    assert checked == 96
    print(sid, "verified", checked, flush=True)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        replay(int(arg))
