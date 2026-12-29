from pathlib import Path
import sys, json, numpy as np, time

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
D = R / "diagnostics/stage45"
C = R / "checkpoints/stage45"
rows = json.loads((D / "rows.json").read_text())
a = np.load(D / "data.npz")
X, U, Y, V = [a[k] for k in ("X", "U", "Y", "V")]
blocks = [slice(0, 7), slice(7, 14), slice(14, 17), slice(17, 20), slice(20, 23)]


def prep(n):
    tr = np.array([i for i, r in enumerate(rows) if r["split"] == "train"])[:n]
    va = np.array([i for i, r in enumerate(rows) if r["split"] == "validation"])
    assert (
        len(tr) == n
        and len(va) == 48
        and len(set(rows[i]["state"] for i in tr)) * 8 == n
    )
    scale = np.concatenate(
        [np.full(s.stop - s.start, np.mean(Y[tr, :, s] ** 2) ** 0.5) for s in blocks]
    )
    mu = X[tr].mean(0)
    sd = X[tr].std(0).clip(0.02)
    us = U[tr].std((0, 1)).clip(0.1)
    us[-2:] = 1
    return tr, va, scale, mu, sd, us


def latency(f):
    for _ in range(4):
        f()
    times = []
    for _ in range(40):
        t = time.perf_counter_ns()
        f()
        times.append((time.perf_counter_ns() - t) / 1e6)
    return float(np.median(times))


def key(name, k, seed, n):
    return f"{name}-{k}-{seed}-{n}"


def train(name, k, seed, n):
    import torch
    from models.execution_dynamics import Dynamics

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    tag = key(name, k, seed, n)
    tr, va, scale, mu, sd, us = prep(n)
    x, u, y = [
        torch.tensor(v, dtype=torch.float32) for v in ((X - mu) / sd, U / us, Y / scale)
    ]
    pod = torch.linalg.svd(
        y[tr].transpose(1, 2).reshape(-1, 8).double(), full_matrices=False
    ).Vh.T.float()
    net = Dynamics(name, k, x.shape[1], pod)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    best = np.inf
    history = []
    for ep in range(1, 121):
        net.train()
        opt.zero_grad()
        loss = (
            (net(x[tr], u[tr], y[tr] if name == "one" else None) - y[tr])
            .square()
            .mean()
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        if ep == 1 or ep % 5 == 0:
            with torch.no_grad():
                net.eval()
                v = float((net(x[va], u[va]) - y[va]).square().mean())
                history.append([ep, float(loss.detach()), v])
                if ep in (30, 60, 120):
                    torch.save(net.state_dict(), C / f"{tag}_{ep}.pt")
                if v < best:
                    best = v
                    epoch = ep
                    torch.save(net.state_dict(), C / f"{tag}.pt")
    net.load_state_dict(torch.load(C / f"{tag}.pt", weights_only=True))
    with torch.no_grad():
        ms = latency(lambda: net(x[:1], u[:1]))
        out = net(x, u).numpy() * scale
        extra = {}
        if k:
            extra["basis"] = net.basis.numpy()
        if name in ("one", "ar"):
            extra["teacher"] = net(x, u, y).numpy() * scale
    assert np.isfinite(out).all()
    np.savez_compressed(
        D / "pred" / f"{tag}.npz",
        pred=out,
        ms=ms,
        params=sum(p.numel() for p in net.parameters()),
        epoch=epoch,
        history=history,
        scale=scale,
        mu=mu,
        sd=sd,
        us=us,
        **extra,
    )
    print(tag, epoch, best, flush=True)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        name, *args = job.split("-")
        train(name, *map(int, args))
