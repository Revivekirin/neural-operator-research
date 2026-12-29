from s44_collect import mj, np, R
from s46a_collect import setup
import sys, time, json

sys.path.insert(0, str(R))
from models.mechanical_causal_operator.physics import simulate

D = R / "diagnostics/stage46c"
B = R / "diagnostics/stage46b"
e, _ = setup(0, 20)
m = e.env.sim.model._model
site = e.env.robots[0].eef_site_id
d = mj.MjData(m)
jac = np.empty((6, m.nv))
mass = np.empty((m.nv, m.nv))


def refresh(x, q, v):
    M = np.empty((len(q), 7, 7))
    J = np.empty((len(q), 6, 7))
    b = np.empty((len(q), 7))
    for i in range(len(q)):
        d.qpos[:7] = x[i, :7] + q[i]
        d.qpos[7:9] = x[i, 7:9]
        d.qvel[:7] = v[i]
        d.qvel[7:9] = x[i, 16:18]
        mj.mj_fwdPosition(m, d)
        mj.mj_fwdVelocity(m, d)
        mj.mj_fullM(m, mass, d.qM)
        mj.mj_jacSite(m, d, jac[:3], jac[3:], site)
        M[i] = mass[:7, :7]
        J[i] = jac[:, :7]
        b[i] = d.qfrc_bias[:7]
    return M, J, b


mode = sys.argv[1]
confirm = len(sys.argv) > 2
target = D / "confirm" if confirm else D
data = np.load(target / "data.npz" if confirm else B / "data.npz")
X, U, H, L = [data[k] for k in ("X", "U", "H", "L")]
M, J, b = refresh(X, np.zeros_like(X[:, :7]), X[:, 9:16])
if not confirm:
    robot = np.load(B / "robot.npz")
    for k, v in zip(["M", "J", "bias"], [M, J, b]):
        np.testing.assert_allclose(v, robot[k][robot["index"]], atol=1e-10)
if mode == "A":
    np.savez(target / "coeff.npz", M=M, J=J, b=b, damp=m.dof_damping[:7])


def run(ids, n):
    return simulate(
        X[ids],
        U[ids, :n],
        H[ids],
        (M[ids], J[ids], b[ids], m.dof_damping[:7]),
        mode,
        refresh,
    )


p = np.zeros((len(X), 160, 23), dtype="f")
f = np.zeros((len(X), 160), bool)
peak = np.zeros(f.shape)
for n in (40, 80, 160):
    ids = np.where(L == n)[0]
    for k in range(0, len(ids), 300):
        a = ids[k : k + 300]
        p[a, :n], f[a, :n], _, peak[a, :n] = run(a, n)
if mode == "A" and not confirm:
    np.testing.assert_allclose(p, np.load(B / "pred/mech_full_0.npy"), atol=1e-6)
assert np.isfinite(p).all() and peak.max() <= 1
lat = []
for _ in range(16):
    t = time.perf_counter()
    run([0], 40)
    lat.append(1000 * (time.perf_counter() - t))
np.save(target / "pred" / f"{mode}.npy", p)
np.savez(target / f"{mode}_flags.npz", flags=f, peak=peak, ms=np.median(lat[1:]))
print(mode, np.median(lat[1:]))
e.close()
