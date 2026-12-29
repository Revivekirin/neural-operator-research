from s46b_common import *

robot = np.load(D / "robot.npz")
M, J, bias, ii, damp = [robot[k] for k in ["M", "J", "bias", "index", "damping"]]
inv = np.linalg.inv(M)
jt = J.transpose(0, 2, 1)
# Damped task-space inertia and null-space torque projector.
lift = jt @ np.linalg.inv(J @ inv @ jt + 0.001 * np.eye(6))
null = np.eye(7) - lift @ J @ inv


def mv(A, x):
    return np.einsum("bij,bj->bi", A, x)


def simulate(ids, n, known):
    ids = np.asarray(ids)
    i = ii[ids]
    N = len(i)
    A, B, G, P = inv[i], J[i], lift[i], null[i] @ M[i]
    x = X[ids]
    u = U[ids, :n].clip(-1, 1)
    start = x[:, 9:16]
    v = start.copy()
    q = np.zeros_like(v)
    goal = np.c_[x[:, 38:41], x[:, 41:44]]
    kp = np.array([float(rows[j].get("kp", 150)) if known else 150 for j in ids])[
        :, None
    ]
    lim = np.array(
        [float(rows[j].get("first_limit_Nm", 80)) if known else 80 for j in ids]
    )[:, None] * np.array([1] * 5 + [0.15] * 2)
    kd = 2 * np.sqrt(kp)
    pred = []
    limits = []
    for t in range(n):
        step = event[ids, t]
        cmd = u[:, t, :6]
        pose = mv(B, q)
        goal[step, :3] = pose[step, :3] + cmd[step, :3] * 0.05
        rot = step & (cmd[:, 3:] != 0).any(1)
        goal[rot, 3:] = pose[rot, 3:] + cmd[rot, 3:] * 0.5
        limited = np.zeros(N, bool)
        for _ in range(5):
            demand = kp * (goal - mv(B, q)) - kd * mv(B, v)
            tau = (
                bias[i]
                + mv(G, demand)
                + mv(P, 10 * (x[:, 44:51] - x[:, :7] - q) - 2 * np.sqrt(10) * v)
            )
            limited |= (abs(tau) > lim).any(1)
            v += 0.002 * mv(A, np.clip(tau, -lim, lim) - bias[i] - damp * v)
            q += 0.002 * v
        pred.append(np.c_[q, v - start, mv(B, q), mv(B, v - start)[:, :3]])
        limits.append(limited)
    return np.stack(pred, 1), np.stack(limits, 1)


for name in ["mech", "informed"]:
    known = name == "informed"
    ms = latency(lambda: simulate([0], 40, known))
    p = np.zeros_like(Y)
    b = np.zeros_like(valid)
    for n in [40, 80, 160]:
        ids = np.where(L == n)[0]
        p[ids, :n], b[ids, :n] = simulate(ids, n, known)
    print(name, ms, abs(p).max(), flush=True)
    output(name + "_full_0", p, ms, 0)
    np.save(D / f"{name}_limited.npy", b)
    if not known:
        output(name + "_small_0", p, ms, 0)
