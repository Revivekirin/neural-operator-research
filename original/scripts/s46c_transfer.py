"""Diagnostic refits, excluding confirmation. Each fit uses only original training rows."""

from s46b_common import *
from s46b_eval import write

tr, mu, sd, scale = prep("full")
x = (X - mu) / sd
u = commands(U, H)
i, j = np.where(valid[tr])
i = tr[i]
y = Y / scale
old = np.concatenate([np.zeros_like(y[:, :1]), y[:, :-1]], 1)
goal = (old[i, j - j % H[i], 14:17] - old[i, j, 14:17]) * scale[14:17] / 0.05 + u[
    i, j, :3
]
a = np.c_[old[i, j], x[i], u[i, j], goal, np.ones(len(i))]
b = y[i, j] - old[i, j]
results = []


def predict(x, u, W):
    z = np.zeros((len(x), 23))
    out = []
    goal = np.zeros((len(x), 3))
    for cmd in u.transpose(1, 0, 2):
        pos = z[:, 14:17] * scale[14:17] / 0.05
        goal = np.where(cmd[:, 14:15] == 0, pos + cmd[:, :3], goal)
        z = z + np.c_[z, x, cmd, goal - pos, np.ones(len(x))] @ W
        out.append(z)
    return np.stack(out, 1) * scale


for name, omit in [
    ("original", []),
    ("no_orientation", np.arange(21, 30)),
    ("no_initial_joints", np.arange(44, 51)),
    ("no_previous_goal", np.arange(38, 44)),
    ("no_osc_memory", np.arange(36, 51)),
    ("no_R_or_reset", np.r_[21:30, 44:51]),
]:
    A = a.copy()
    A[:, 23 + np.array(omit, int)] = 0
    W = np.linalg.solve(A.T @ A + 3 * np.eye(A.shape[1]), A.T @ b)
    if name == "original":
        np.testing.assert_allclose(W, np.load(C / "osc_full_0.npz")["W"], atol=1e-10)
    for split in ("validation", "test", "external"):
        ids = idx(split)
        p = predict(x[ids], u[ids, :40], W)
        w = W.copy()
        w[23:74] /= sd[:, None]
        w[-1] -= mu @ w[23:74]
        raw = predict(X[ids], u[ids, :40], w)
        np.testing.assert_allclose(raw, p, atol=1e-10)
        results.append(
            dict(
                features=name,
                split=split,
                count=len(ids),
                first400_mm=1000
                * np.sqrt(
                    np.sum((p[:, :, 14:17] - Y[ids, :40, 14:17]) ** 2, 2).mean(1)
                ).mean(),
                equivalence_max=abs(p - raw).max(),
            )
        )
write(R / "diagnostics/stage46c/osc_refits.csv", results)
