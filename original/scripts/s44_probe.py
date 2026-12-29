"""Independently load saved snapshots and replay one response per state/rate."""

from s44_collect import D, setup, response, np
import sys

for i in map(int, sys.argv[1:] or [0, 1, 2, 4]):
    root = D / f"task{i}"
    for hz in (20, 10):
        e = setup(i, hz)
        paths = sorted(root.glob(f"*_{hz}_integrated.npz"))
        assert len(paths) == 6
        for path in paths:
            x = dict(np.load(root / (path.name.split("_")[0] + ".npz")))
            with np.load(path) as ref:
                replay = response(e, x, ref["command"], ref["requested"])
                for k, v in replay.items():
                    np.testing.assert_array_equal(v, ref[k], err_msg=str(path) + k)
            print("exact", i, path.name)
        e.close()
