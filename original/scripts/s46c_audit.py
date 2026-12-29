from s46b_common import *
from s46b_data import collect
from s46b_eval import write
from scipy.spatial.transform import Rotation
import concurrent.futures, collections

B = D
D = R / "diagnostics/stage46c"


def check(i):
    r = rows[i]
    for a, b in zip(collect(r), (X[i], Y[i], U[i], L[i], H[i], Tau[i])):
        np.testing.assert_array_equal(a, b)
    p = R / r["file"]
    with np.load(p.with_name(r["phase"] + ".npz")) as x, np.load(p) as z:
        np.testing.assert_allclose(x["osc_input_max"], 1)
        np.testing.assert_allclose(x["osc_output_max"], [0.05] * 3 + [0.5] * 3)
        assert x["osc_control_freq"] == 20 and x["osc_use_delta"]
        np.testing.assert_allclose(x["osc_kp"], 150)
        np.testing.assert_array_equal(z["clipped"], z["command"].clip(-1, 1))
        prev = x["osc_goal_ori"]
        for j, a in enumerate(z["clipped"]):
            if a[3:6].any():
                prev = (
                    Rotation.from_rotvec(a[3:6] * 0.5).as_matrix()
                    @ z["orientation"][j * 5 * H[i]]
                )
            np.testing.assert_allclose(prev, z["goal_R"][j], atol=2e-6)
        return (abs(U[i, :, 3:6]).max(), float(x["osc_kd"][0]))


if __name__ == "__main__":
    with concurrent.futures.ProcessPoolExecutor(8) as pool:
        result = np.array(list(pool.map(check, range(len(rows)), chunksize=30)))
    tr, mu, sd, scale = prep("full")
    f = np.load(C / "osc_full_0.npz")
    for k, v in zip(["mu", "sd", "scale"], [mu, sd, scale]):
        np.testing.assert_array_equal(v, f[k])
    for line in (B / "checkpoint.sha256").read_text().splitlines():
        h, p = line.split()
        import hashlib

        assert hashlib.sha256((R / p).read_bytes()).hexdigest() == h
    records = []
    for s in [
        "train",
        "validation",
        "test",
        "external",
        "interpolation",
        "extrapolation",
        "shift",
    ]:
        ids = idx(s)
        unique = np.unique(X[ids], axis=0)
        for name, a, b in [
            ("arm", 0, 7),
            ("vel", 9, 16),
            ("pos", 18, 21),
            ("R", 21, 30),
            ("twist", 30, 36),
            ("grip", 36, 38),
            ("goal_xyz", 38, 41),
            ("goal_rot", 41, 44),
            ("reset", 44, 51),
        ]:
            vals = unique[:, a:b]
            zs = (vals - mu[a:b]) / sd[a:b]
            records.append(
                dict(
                    split=s,
                    rows=len(ids),
                    unique=len(unique),
                    hz=str(sorted(set(100 // H[ids]))),
                    horizon=str(sorted(set(L[ids] / 100))),
                    feature=name,
                    mean_norm=np.linalg.norm(vals, axis=1).mean(),
                    rms_z=np.mean(zs**2) ** 0.5,
                    max_abs_z=abs(zs).max(),
                    rotation_command_fraction=(result[ids, 0] > 0).mean(),
                    kd_min=result[ids, 1].min(),
                    kd_max=result[ids, 1].max(),
                    raw_exact=len(ids),
                )
            )
    write(R / "tables/stage46c_transfer_audit.csv", records)
    print("raw audit complete")
