"""Evaluation-only counterfactual. Same gripper and prefix as late, zero translation throughout."""

from s44_collect import D, R, np, setup, response, store, scale, bias

for i in (0, 1, 2, 4):
    for hz in (20, 10):
        e = setup(i, hz)
        for p in sorted((D / f"task{i}").glob(f"*_{hz}_late.npz")):
            x = dict(np.load(p.with_name(p.name.split("_")[0] + ".npz")))
            with np.load(p) as z:
                u = z["command"].copy()
                u[:, 0] = 0
                y = response(
                    e, x, u, np.c_[(u[:, :6] - bias) / scale, (1 - u[:, 6]) / 2]
                )
                for k in [
                    "tcp",
                    "qpos",
                    "qvel",
                    "twist",
                    "orientation",
                    "objects",
                    "time",
                ]:
                    np.testing.assert_array_equal(y[k][:101], z[k][:101])
                assert not np.array_equal(y["tcp"][-1], z["tcp"][-1])
                store(
                    R / "diagnostics/stage45/zero" / f"{i}_{p.name}",
                    **{
                        k: y[k]
                        for k in [
                            "tcp",
                            "qpos",
                            "qvel",
                            "twist",
                            "orientation",
                            "command",
                            "time",
                        ]
                    },
                )
                print(i, p.name)
        e.close()
