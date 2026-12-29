"""Privileged replay with known scene, simulator and physical parameters."""

from s46a_collect import R, D, setup, baseline, response, np, json, sys
import time

outdir = R / "diagnostics/stage46c/confirm"
for sid in map(int, sys.argv[1:]):
    root = D / f"s{sid:02}"
    meta = json.loads((root / "done.json").read_text())
    assert meta["split"] == "test" and sid in (46, 47)
    results = {}
    for hz in [5, 10, 20, 25, 50]:
        e, _ = setup(sid, hz)
        base = baseline(e, meta)
        for f in sorted(root.glob(f"*_{hz}_*.npz")):
            phase, _, family, shift = f.stem.split("_")
            x = dict(np.load(root / f"{phase}.npz"))
            with np.load(f) as z:
                u = z["command"]
                start = time.perf_counter()
                sim = response(e, x, u, shift, base)
                results[f.stem + "_ms"] = 1000 * (time.perf_counter() - start)
                for k in [
                    "qpos",
                    "qvel",
                    "tcp",
                    "orientation",
                    "twist",
                    "ctrl",
                    "osc_torque",
                ]:
                    np.testing.assert_array_equal(z[k], sim[k], err_msg=str(f))
                    results[f.stem + "_" + k] = sim[k][::5]
        e.close()
    assert len(results) == 144 * 8
    np.savez_compressed(outdir / f"reference_{sid}.npz", **results)
