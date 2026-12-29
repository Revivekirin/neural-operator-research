"""Post-fit linear sensitivity diagnostic only. Do not use for model selection."""

from s46b_common import *
from s46b_eval import write

f = np.load(C / "osc_full_0.npz")
w, mu, sd, scale = [f[k] for k in ("W", "mu", "sd", "scale")]


def predict(x, u):
    z = np.zeros((len(x), 23))
    out = []
    goal = np.zeros((len(x), 3))
    for a in u.transpose(1, 0, 2):
        pos = z[:, 14:17] * scale[14:17] / 0.05
        goal = np.where(a[:, 14:15] == 0, pos + a[:, :3], goal)
        z = z + np.c_[z, x, a, goal - pos, np.ones(len(x))] @ w
        out.append(z)
    return np.stack(out, 1) * scale


result = []
for s in ["test", "external"]:
    ids = idx(s)
    x = (X[ids] - mu) / sd
    u = commands(U[ids, :40], H[ids])
    full = predict(x, u)
    np.testing.assert_allclose(
        full, np.load(D / "pred/osc_full_0.npy", mmap_mode="r")[ids, :40], atol=1e-6
    )
    for name, a, b in [
        ("original", 0, 0),
        ("arm_q", 0, 7),
        ("finger_q", 7, 9),
        ("joint_v", 9, 18),
        ("position", 18, 21),
        ("orientation", 21, 30),
        ("twist", 30, 36),
        ("grip", 36, 38),
        ("goal", 38, 44),
        ("reset_q", 44, 51),
        ("pose_configuration", 0, 9),
        ("arm_orientation_joint", 0, 51),
    ]:
        x1 = x.copy()
        x1[:, a:b] = 0
        if name == "arm_orientation_joint":
            x1 = x.copy()
            x1[:, :7] = 0
            x1[:, 21:30] = 0
        p = predict(x1, u)
        rms = lambda d: float(
            1000 * np.sqrt((d[:, :, 14:17] ** 2).sum(2).mean(1)).mean()
        )
        result.append(
            dict(
                dataset=s,
                centered=name,
                change_mm=rms(p - full),
                error_mm=rms(p - Y[ids, :40]),
            )
        )
write(D / "transfer.csv", result)
