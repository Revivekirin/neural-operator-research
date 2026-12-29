from s46b_common import *
from scipy.linalg import expm
from scipy.spatial.distance import cdist


def fit(name, budget):
    tr, mu, sd, scale = prep(budget)
    x = (X - mu) / sd
    y = Y / scale
    u = commands(U, H, name == "sat" or name == "osc")
    old = np.concatenate([np.zeros_like(y[:, :1]), y[:, :-1]], 1)
    prev = np.concatenate([np.zeros_like(y[:, :1]), old[:, :-1]], 1)

    def features(xi, ui, prev, goal):
        if name == "arx":
            return np.concatenate([xi, ui, prev, np.ones_like(ui[..., :1])], -1)
        if name == "osc":
            return np.concatenate([xi, ui, goal, np.ones_like(ui[..., :1])], -1)
        return np.concatenate([xi, ui, np.ones_like(ui[..., :1])], -1)

    def ridge(a, b):
        return np.linalg.solve(a.T @ a + 3 * np.eye(a.shape[1]), a.T @ b)

    def stepfit(ids, sign=None):
        i, j = np.where(valid[ids])
        i = ids[i]
        if sign is not None:
            keep = (U[i, j, 6] > 0) == sign
            i = i[keep]
            j = j[keep]
        oldij = old[i, j]
        goal = None
        if name == "osc":
            k = j - j % H[i]
            goal = (old[i, k, 14:17] - oldij[:, 14:17]) * scale[14:17] / 0.05 + u[
                i, j, :3
            ]
        extra = features(x[i], u[i, j], prev[i, j], goal)
        state = 0.5 * (y[i, j] + oldij) if name == "ct" else oldij
        a = np.c_[state, extra]
        return ridge(a, y[i, j] - oldij)

    bank = {}
    if name == "local":
        centers = np.unique(x[tr], axis=0)
        # One fit per distinct neighborhood, including all commands of each state.
        neighbors = cdist(centers, centers).argsort(1)[:, :24]
        membership = cdist(x[tr], centers).argmin(1)
        W = np.stack([stepfit(tr[np.isin(membership, g)]) for g in neighbors])
        bank["centers"] = centers
    elif name == "switch":
        W = np.stack([stepfit(tr, s) for s in (False, True)])
    elif name == "fir":

        def fir(xs, us):
            T = us.shape[1]
            t = (np.arange(T) + 1) * 0.01
            return np.concatenate(
                [
                    np.broadcast_to(xs[:, None], (len(xs), T, 51)),
                    np.broadcast_to(t[None, :, None], (len(xs), T, 1)),
                ]
                + [
                    np.pad(us[:, :, :7], ((0, 0), (j, 0), (0, 0)))[:, :T]
                    for j in (0, 1, 2, 4, 8, 16, 32, 64)
                ]
                + [us[:, :, :7].cumsum(1) * 0.01],
                2,
            )

        W = ridge(fir(x[tr], u[tr])[valid[tr]], y[tr][valid[tr]])
    else:
        W = stepfit(tr)
    if name == "ct":
        G = np.zeros((len(W), len(W)))
        G[:23] = W.T / 0.01
        E = expm(0.01 * G)
        F = expm(0.005 * G)
        np.testing.assert_allclose(E, F @ F, atol=1e-11)
        W = (E - np.eye(len(W)))[:23].T
        bank["generator"] = G

    def predict(xs, us):
        if name == "fir":
            return fir(xs, us) @ W * scale
        if name == "local":
            w = W[cdist(xs, centers).argmin(1)]
        z = last = np.zeros((len(xs), 23))
        out = []
        goal = np.zeros((len(xs), 3))
        for a in us.transpose(1, 0, 2):
            if name == "osc":
                pos = z[:, 14:17] * scale[14:17] / 0.05
                goal = np.where(a[:, 14:15] == 0, pos + a[:, :3], goal)
                err = goal - pos
            else:
                err = None
            f = np.concatenate([z, features(xs, a, last, err)], 1)
            if name == "switch":
                w = W[(a[:, 6] > 0).astype(int)]
            dz = np.einsum("bi,bij->bj", f, w) if name in ("local", "switch") else f @ W
            last, z = z, z + dz
            out.append(z)
        return np.stack(out, 1) * scale

    tag = f"{name}_{budget}_0"
    np.savez(C / f"{tag}.npz", W=W, mu=mu, sd=sd, scale=scale, **bank)
    ms = latency(lambda: predict(x[:1], u[:1, :40]))
    p = np.concatenate(
        [predict(x[i : i + 256], u[i : i + 256]) for i in range(0, len(x), 256)]
    )
    output(tag, p, ms, W.size)
    print(tag, len(tr), ms, np.max(abs(p[valid])), flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        fit(name, "full")
        if name in ("local", "osc", "sat", "linear"):
            fit(name, "small")
