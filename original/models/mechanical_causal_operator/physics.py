"""Fixed or periodically relinearized arm. Coordinates are relative to segment start."""

import numpy as np


def mv(m, v):
    return np.einsum("bij,bj->bi", m, v)


def factors(M, J):
    A = np.linalg.inv(M)
    jt = J.transpose(0, 2, 1)
    G = jt @ np.linalg.inv(J @ A @ jt + 0.001 * np.eye(6))
    return A, G, (np.eye(7) - G @ J @ A) @ M


def simulate(x, u, h, coef, mode="A", refresh=None):
    M, J, b, damp = coef
    v = x[:, 9:16].copy()
    start = v.copy()
    q = np.zeros_like(v)
    pose = np.zeros((len(x), 6))
    goal = x[:, 38:44].copy()
    lim = np.array([80.0] * 5 + [12.0] * 2)
    out = []
    flags = []
    peak = []
    updates = 0
    A, G, P = factors(M, J)
    for t, cmd in enumerate(u.clip(-1, 1).transpose(1, 0, 2)):
        if mode != "A" and t and t % 5 == 0:
            updates += 1
            M1, J1, b1 = refresh(x, q, v)
            if mode in "BDE":
                J = J1
            if mode in "CDE":
                M = M1
            if mode == "E":
                b = b1
            A, G, P = factors(M, J)
        tick = t % h == 0
        goal[tick, :3] = pose[tick, :3] + 0.05 * cmd[tick, :3]
        rot = tick & (cmd[:, 3:6] != 0).any(1)
        goal[rot, 3:] = pose[rot, 3:] + 0.5 * cmd[rot, 3:6]
        bound = np.zeros(len(x), bool)
        maximum = np.zeros(len(x))
        for _ in range(5):
            tau = (
                b
                + mv(G, 150 * (goal - pose) - 2 * np.sqrt(150) * mv(J, v))
                + mv(P, 10 * (x[:, 44:51] - x[:, :7] - q) - 2 * np.sqrt(10) * v)
            )
            bound |= (abs(tau) > lim).any(1)
            applied = np.clip(tau, -lim, lim)
            maximum = np.maximum(maximum, (abs(applied) / lim).max(1))
            v += 0.002 * mv(A, applied - b - damp * v)
            q += 0.002 * v
            pose = pose + 0.002 * mv(J, v) if mode in "BDE" else mv(J, q)
        out.append(np.c_[q, v - start, pose, mv(J, v)[:, :3] - x[:, 33:36]])
        flags.append(bound)
        peak.append(maximum)
    return np.stack(out, 1), np.stack(flags, 1), goal - pose, np.stack(peak, 1)
