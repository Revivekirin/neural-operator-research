from s46b_common import *
from s46b_eval import write
import collections

tr, mu, sd, scale = prep("full")
D2 = R / "diagnostics/stage46c"
results = []
deps = []
spect = {}


def energy(a):
    return np.square(a).sum()


for name in ("full", "linear", "local", "osc", "mech"):
    err = Y.copy()
    if name != "full":
        err -= np.load(D / "pred" / f"{name}_full_0.npy")
    for n in (40, 80, 160):
        for kind in ("tcp_mm", "scaled"):
            x = err[:, :n, 14:17] * 1000 if kind == "tcp_mm" else err[:, :n] / scale
            a = x.transpose(0, 2, 1)
            covariance = lambda ids: (lambda z: z.T @ z)(a[ids].reshape(-1, n))

            def eigen(c):
                v, U0 = np.linalg.eigh(c)
                return np.sqrt(v[::-1].clip(0)), U0[:, ::-1]

            basis = eigen(covariance(tr[L[tr] == n]))[1]
            for split in ("train", "validation", "test", "external"):
                ids = idx(split)
                ids = ids[L[ids] == n]
                if not len(ids):
                    continue
                C0 = covariance(ids)
                s, _ = eigen(C0)
                prob = s / s.sum()
                eff = np.exp(-np.sum(prob * np.log(prob.clip(1e-16))))
                mag = np.sqrt(
                    energy(a[ids]) / (len(ids) * n * (1 if kind == "tcp_mm" else 23))
                )
                denom = energy(a[ids])
                projected = np.diag(basis.T @ C0 @ basis).cumsum()
                key = f"{name}_{n}_{kind}_{split}"
                spect[key] = s
                fq = np.fft.rfftfreq(n, 0.01)
                power = (abs(np.fft.rfft(a[ids], axis=2)) ** 2).sum((0, 1))
                power[1:-1] *= 2
                spect[key + "_power"] = power
                for k in (1, 2, 4, 8, 16, 32):
                    oracle = np.sqrt((s[k:] ** 2).sum() / denom)
                    rel = np.sqrt(max(0, 1 - projected[k - 1] / denom))
                    results.append(
                        dict(
                            target=name,
                            space=kind,
                            split=split,
                            duration=n / 100,
                            count=len(ids),
                            rank=k,
                            magnitude=mag,
                            effective_rank=eff,
                            pod_relative=rel,
                            pod_absolute=mag * rel,
                            oracle_relative=oracle,
                            oracle_absolute=mag * oracle,
                            dc=power[0] / power.sum(),
                            above5Hz=power[fq > 5].sum() / power.sum(),
                            centroid_hz=fq @ power / power.sum(),
                        )
                    )
                if kind != "tcp_mm":
                    continue
                for col in ("state", "family", "contact", "initial_contact", "source"):
                    by = collections.defaultdict(list)
                    for i in ids:
                        by[rows[i][col]].append(i)
                    grand = a[ids].mean(0)
                    total = energy(a[ids] - grand)
                    ratio = (
                        sum(len(g) * energy(a[g].mean(0) - grand) for g in by.values())
                        / total
                    )
                    for label, g in by.items():
                        deps.append(
                            dict(
                                target=name,
                                duration=n / 100,
                                split=split,
                                factor=col,
                                level=label,
                                count=len(g),
                                rms_mm=np.sqrt(energy(a[g]) / (len(g) * n)),
                                between_fraction=ratio,
                            )
                        )
write(R / "tables/stage46c_residual_subspace.csv", results)
write(D2 / "dependence.csv", deps)
np.savez(D2 / "spectra.npz", **spect)
