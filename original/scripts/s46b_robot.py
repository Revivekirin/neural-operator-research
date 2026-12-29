"""Compute initial robot coefficients from joint telemetry and fixed Panda model only."""

from s46a_collect import setup, mj, np, R

D = R / "diagnostics/stage46b"
X = np.load(D / "data.npz")["X"]
e, _ = setup(0, 20)
m = e.env.sim.model._model
r = e.env.robots[0]
d = mj.MjData(m)
states, index = np.unique(X, axis=0, return_inverse=True)
coeff = []
for x in states:
    d.qpos[:9] = x[:9]
    d.qvel[:9] = x[9:18]
    mj.mj_forward(m, d)
    J = np.empty((6, m.nv))
    mj.mj_jacSite(m, d, J[:3], J[3:], r.eef_site_id)
    M = np.empty((m.nv, m.nv))
    mj.mj_fullM(m, M, d.qM)
    np.testing.assert_allclose(d.site_xmat[r.eef_site_id], x[21:30], atol=1e-8)
    np.testing.assert_allclose(J[:, :7] @ x[9:16], x[np.r_[33:36, 30:33]], atol=1e-8)
    coeff.append((M[:7, :7], J[:, :7], d.qfrc_bias[:7].copy()))
np.savez(
    D / "robot.npz",
    M=np.stack([z[0] for z in coeff]),
    J=np.stack([z[1] for z in coeff]),
    bias=np.stack([z[2] for z in coeff]),
    index=index.reshape(-1),
    damping=m.dof_damping[:7],
)
e.close()
