from s45_fit import *
from scipy.linalg import expm
from scipy.integrate import solve_ivp
from scipy.spatial.distance import cdist


def fit(name, n):
    tr, va, scale, mu, sd, us = prep(n)
    x = (X - mu) / sd
    u = U / us
    y = Y / scale
    dt = 0.05
    t = dt * np.arange(1, 9)[None, :, None]
    old = np.concatenate([np.zeros_like(y[:, :1]), y[:, :-1]], 1)
    lag = np.concatenate([np.zeros_like(y[:, :1]), old[:, :-1]], 1)
    two = name == "arx"
    if name == "event":
        # A translation/rotation target resets only on an actual policy tick.
        u = u[:, :, [7, 8, 9, 10, 11, 12, 6]]
    z = np.concatenate([np.repeat(x[:, None], 8, 1), u, np.ones((len(x), 8, 1))], 2)
    if two:
        z = np.concatenate([z, lag], 2)
    cont = name == "continuous"
    A = np.concatenate([0.5 * (old + y) if cont else old, z], 2)

    def ridge(idx):
        a = A[idx].reshape(-1, A.shape[-1])
        b = (y - old)[idx].reshape(-1, 23)
        return np.linalg.solve(a.T @ a + 2 * np.eye(a.shape[1]), a.T @ b)

    extra = {}
    banks = {}
    if name == "local":
        centers = np.unique(x[tr], axis=0)
        near = cdist(centers, x[tr]).argsort(1)[:, :48]
        W = np.stack([ridge(tr[sub]) for sub in near])
        banks["centers"] = centers
    elif name in ("constant", "velocity"):
        W = np.empty(0)
    else:
        W = ridge(tr)
    if cont:
        F = np.zeros((len(W), len(W)))
        F[:23] = W.T / dt
        W = (expm(dt * F) - np.eye(len(W)))[:23].T
        np.testing.assert_allclose(
            expm(0.025 * F) @ expm(0.025 * F), expm(dt * F), atol=1e-11
        )
        q = A[tr[0], 1]
        np.testing.assert_allclose(
            q[:23] + q @ W,
            solve_ivp(lambda _, x: F @ x, [0, dt], q, rtol=1e-11, atol=1e-12).y[
                :23, -1
            ],
            atol=1e-9,
        )
        banks["generator"] = F

    def predict(idx, tf=False):
        if name == "constant":
            return np.zeros((len(x[idx]), 8, 23))
        if name == "velocity":
            return V[idx, None] * t
        local = name == "local"
        if local:
            w = W[cdist(x[idx], centers).argmin(1)]
        out = []
        prev = last = np.zeros((len(x[idx]), 23))
        for j in range(8):
            if tf:
                prev, last = old[idx, j], lag[idx, j]
            features = np.concatenate(
                [prev, z[idx, j, :-23] if two else z[idx, j]] + ([last] if two else []),
                1,
            )
            last, prev = (
                prev,
                prev
                + (np.einsum("bi,bij->bj", features, w) if local else features @ W),
            )
            out.append(prev)
        return np.stack(out, 1) * scale

    tag = key(name, 0, 0, n)
    np.savez(C / f"{tag}.npz", W=W, mu=mu, sd=sd, scale=scale, us=us, **banks)
    if W.size:
        extra["teacher"] = predict(slice(None), True)
    np.savez_compressed(
        D / "pred" / f"{tag}.npz",
        pred=predict(slice(None)),
        ms=latency(lambda: predict(slice(1))),
        params=W.size,
        epoch=0,
        scale=scale,
        **extra,
    )


for name in "constant velocity linear arx continuous local event".split():
    fit(name, 96)
    if name in ("linear", "event"):
        fit(name, 48)
