from s46a_collect import *

for sid in map(int, sys.argv[1:]):
    root = R / "diagnostics/stage46a" / f"pilot{sid}"
    root.mkdir(exist_ok=True)
    meta = source(sid, root)
    for hz in rates:
        e, _ = setup(sid, hz)
        base = baseline(e, meta)
        x = dict(np.load(root / "close.npz"))
        if hz == 20:
            restore(e.env, x)
            e.step(np.load(root / "source.npz")["command"][75].tolist())
            np.testing.assert_array_equal(state(e.env), x["next_integration"])
        for shift in (
            ["nominal", "mass", "friction", "gain", "limit", "combined", "nominal"]
            if hz == 20
            else ["nominal"]
        ):
            u = np.zeros((hz * 2 // 5, 7))
            u[:, 6] = 1.0
            u[0, 0] = 1.1
            z = response(e, x, u, shift, base)
            print(hz, shift, z["tcp"][-1])
            if shift == "nominal" and hz == 20:
                if "old" in locals():
                    for k in old:
                        np.testing.assert_array_equal(old[k], z[k], err_msg=k)
                old = z
        e.close()
    if "old" in locals():
        del old
