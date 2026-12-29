from s44_collect import R, D, np, setup, response, store
import time, sys

i = int(sys.argv[1])
root = D / f"task{i}"
out = {}
for hz in (20, 10):
    e = setup(i, hz)
    for path in sorted(root.glob(f"*_{hz}_*.npz")):
        x = dict(np.load(path.with_name(path.name.split("_")[0] + ".npz")))
        with np.load(path) as z:
            u, norm = z["command"], z["requested"]
            t = time.perf_counter()
            y = response(e, x, u, norm)
            out[path.stem + "_seconds"] = time.perf_counter() - t
            for k in ("tcp", "orientation", "twist", "qpos", "qvel"):
                np.testing.assert_array_equal(y[k], z[k])
                out[path.stem + "_" + k] = y[k][::25]
    e.close()
assert len(out) == 108 * 6
store(R / f"diagnostics/stage45/reference{i}.npz", **out)
