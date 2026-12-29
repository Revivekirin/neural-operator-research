from s46c_fit import *
from s46c_freeze import verify
from models.mechanical_causal_operator.physics import simulate
from scipy.spatial.transform import Rotation as Rot

spec = verify()
F = D / "confirm"
d = np.load(F / "data.npz")
xx, uu, ll, hh = [d[k] for k in ("X", "U", "L", "H")]


def osc(x, a):
    W = np.load(oldC / "osc_full_0.npz")["W"]
    out = []
    goal = np.zeros((len(x), 3))
    z = np.zeros((len(x), 23))
    for u in a.transpose(1, 0, 2):
        pos = z[:, 14:17] * scale[14:17] / 0.05
        goal = np.where(u[:, 14:15] == 0, pos + u[:, :3], goal)
        z = z + np.c_[z, x, u, goal - pos, np.ones(len(x))] @ W
        out.append(z)
    return np.stack(out, 1) * scale


def params(path):
    return tuple(np.load(path / "coeff.npz")[k] for k in ["M", "J", "b", "damp"])


def subset(c, ids):
    return tuple(k[ids] for k in c[:-1]) + (c[-1],)


def model(tag):
    name, seed = tag.split("_")
    phys, k = name.split("+")
    z = torch.load(C / f"{tag}.pt", weights_only=True)
    op = Operator(
        "mech+causal"
        if k in ("velocity", "accel", "force")
        else k
        if phys == "pure"
        else name,
        z["pod"],
        z["scale"],
    )
    op.load_state_dict(z)
    op.eval()
    return op, phys, k


def predict(net, x, u, h, coef, base=None):
    op, phys, k = net
    a = commands(u, h)
    xt = (x - mu) / sd
    if base is None:
        if phys == "osc":
            base = osc(xt, a)
        elif phys == "mech" and k != "force":
            base = simulate(x, u, h, coef)[0]
        else:
            base = np.zeros((len(u), u.shape[1], 23))
    z = op(tensor(xt), tensor(a), tensor(x[:, 9:16]))
    args = ()
    if k in ("velocity", "accel", "force"):
        from models.mechanical_causal_operator.physics import factors

        M, J, b, damp = coef
        A, G, P = factors(M, J)
        args = tuple(map(tensor, (A, G, P, J, b, damp)))
    result, flags = place(
        k, z, tensor(base / scale), tensor(x), tensor(a), args, tensor(scale)
    )
    return result.numpy() * scale, flags


def matrix(v):
    return Rot.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(v.shape[:-1] + (3, 3))


def vec(v):
    return Rot.from_matrix(v.reshape(-1, 3, 3)).as_rotvec().reshape(v.shape[:-2] + (3,))


def recurse(net, x, u, h, coef):
    # Restart every .4 seconds. Reset the neural history, preserve original frozen arm constants.
    initial = x.copy()
    x = x.copy()
    pieces = []
    for t in range(0, 160, 40):
        cmd = u[:, t : t + 40]
        z, _ = predict(net, x, cmd, h, coef)
        v = z[:, -1]
        r = x[:, 21:30].reshape(-1, 3, 3)
        absolute = matrix(z[:, :, 17:20]) @ r[:, None]
        part = z.copy()
        part[:, :, :7] += (x[:, :7] - initial[:, :7])[:, None]
        part[:, :, 7:14] += (x[:, 9:16] - initial[:, 9:16])[:, None]
        part[:, :, 14:17] += (x[:, 18:21] - initial[:, 18:21])[:, None]
        part[:, :, 17:20] = vec(
            absolute @ initial[:, 21:30].reshape(-1, 1, 3, 3).swapaxes(-1, -2)
        )
        part[:, :, 20:] += (x[:, 33:36] - initial[:, 33:36])[:, None]
        pieces.append(part)
        # Rebuild OSC goal error from predicted boundary poses only.
        goal = matrix(x[:, 41:44]) @ r
        for j in range(40):
            tick = j % h == 0
            rot = tick & (cmd[:, j, 3:6] != 0).any(1)
            pos = 0 if j == 0 else z[:, j - 1, 14:17]
            prior = r if j == 0 else absolute[:, j - 1]
            x[tick, 38:41] = (pos + 0.05 * cmd[:, j, :3].clip(-1, 1) - v[:, 14:17])[
                tick
            ]
            goal[rot] = (matrix(0.5 * cmd[:, j, 3:6].clip(-1, 1)) @ prior)[rot]
        x[:, 41:44] = vec(goal @ absolute[:, -1].swapaxes(1, 2))
        x[:, :7] += v[:, :7]
        x[:, 9:16] += v[:, 7:14]
        x[:, 18:21] += v[:, 14:17]
        x[:, 21:30] = absolute[:, -1].reshape(-1, 9)
        x[:, 33:36] += v[:, 20:23]
        x[:, 30:33] = vec(absolute[:, -1] @ absolute[:, -2].swapaxes(1, 2)) / 0.01
    return np.concatenate(pieces, 1)


@torch.no_grad()
def run():
    cf = params(F)
    cd = params(D)
    base = np.load(F / "pred/A.npy")
    osc0 = osc((xx - mu) / sd, commands(uu, hh))
    osc0[np.arange(160) >= ll[:, None]] = 0
    np.save(F / "pred/osc.npy", osc0.astype("f"))
    for tag in spec["models"]:
        net = model(tag)
        p = np.zeros_like(base)
        flags = np.zeros(p.shape[:2], bool)
        for n in [40, 80, 160]:
            ids = np.where(ll == n)[0]
            ref = {"mech": base, "osc": osc0, "pure": np.zeros_like(base)}[net[1]]
            p[ids, :n], f = predict(
                net, xx[ids], uu[ids, :n], hh[ids], subset(cf, ids), ref[ids, :n]
            )
            if f is not None:
                flags[ids, :n] = f.numpy()
            probes = np.array([i for i in idx("test") if L[i] == n])[:5]
            z, _ = predict(net, X[probes], U[probes, :n], H[probes], subset(cd, probes))
            np.testing.assert_allclose(
                z,
                np.load(D / "pred" / f"{tag}.npy", mmap_mode="r")[probes, :n],
                rtol=1e-4,
                atol=1e-5,
            )
        np.save(F / "pred" / f"{tag}.npy", p)
        if net[2] == "force":
            np.save(F / f"{tag}_flags.npy", flags)
        for path, x0, u0, h0, ids, c in [
            (F, xx, uu, hh, np.where(ll == 160)[0], cf),
            (
                D,
                X,
                U,
                H,
                np.where(np.array([r["split"] == "test" for r in rows]) & (L == 160))[
                    0
                ],
                cd,
            ),
        ]:
            rec = recurse(net, x0[ids], u0[ids], h0[ids], subset(c, ids))
            np.savez(path / f"rec_{tag}.npz", pred=rec, ids=ids)
        print(tag, flush=True)


if __name__ == "__main__":
    run()
