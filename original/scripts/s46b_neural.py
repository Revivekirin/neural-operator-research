from s46b_common import *
import torch
from models.physics_causal_operator import Operator

torch.set_num_threads(1)


def train(name, budget, seed):
    tr, mu, sd, scale = prep(budget)
    tag = f"{name}_{budget}_{seed}"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float32)
    x = tensor((X - mu) / sd)
    v = tensor(X[:, 9:16])
    y = tensor(Y / scale)
    a = tensor(commands(U, H, name not in ("unclipped", "linear+unclipped")))
    a[~valid] = 0
    # Equal information for all horizons. Train POD on complete 1.6 s paths only.
    data = y[tr[L[tr] == 160]].transpose(1, 2).reshape(-1, 160).double()
    pod = torch.linalg.eigh(data.T @ data).eigenvectors.flip(1)[:, :4].float()
    base = 0
    ms0 = 0
    par0 = 0
    if "+" in name:
        basekey = f"{name.split('+')[0]}_{budget}_0"
        base = tensor(np.load(D / "pred" / f"{basekey}.npy") / scale)
        info = json.loads((D / "logs" / f"{basekey}.json").read_text())
        ms0, par0 = info["ms"], info["params"]
        y = y - base
    net = Operator(name, pod, tensor(scale))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    groups = {l: tr[L[tr] == l] for l in (40, 80, 160)}

    def forward(ids, n):
        return net(x[ids], a[ids, :n], v[ids])

    def predict(ids):
        out = torch.zeros(len(ids), 160, 23)
        for n in groups:
            indices = np.where(L[ids] == n)[0]
            for j in range(0, len(indices), 96):
                sel = indices[j : j + 96]
                out[sel, :n] = forward(ids[sel], n)
        return out

    loss = lambda p, y: ((p - y) ** 2).mean()
    best = np.inf
    hist = []
    for step in range(1, 401):
        n = int(L[rng.choice(tr)])
        ids = rng.choice(groups[n], 48)
        opt.zero_grad()
        z = loss(forward(ids, n), y[ids, :n])
        z.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        if step % 40 == 0:
            with torch.no_grad():
                err = (predict(va) - y[va]).square().mean(2).sum(1) / tensor(L[va])
                score = float(err.mean())
                hist.append([step, float(z.detach()), score])
                if score < best:
                    best = score
                    epoch = step
                    torch.save(net.state_dict(), C / f"{tag}.pt")
                if step in (200, 400):
                    torch.save(net.state_dict(), C / f"{tag}_{step}.pt")
    net.load_state_dict(torch.load(C / f"{tag}.pt", weights_only=True))
    with torch.no_grad():
        ms = latency(lambda: net(x[:1], a[:1, :40], v[:1]))
        p = (predict(np.arange(len(rows))) + base).numpy() * scale
        if name == "kernel":
            zero = torch.zeros_like(a[:4, :40])
            f = lambda u: net(x[:4], u, v[:4])
            u = a[:4, :40]
            torch.testing.assert_close(f(u) + f(-u), 2 * f(zero), atol=1e-5, rtol=1e-5)
    output(tag, p, ms + ms0, par0 + sum(t.numel() for t in net.parameters()), epoch)
    np.savez(
        C / f"{tag}_fit.npz", mu=mu, sd=sd, scale=scale, history=hist, train_ids=tr
    )
    print(tag, best, epoch, flush=True)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        model, budget, seed = job.split("_")
        train(model, budget, int(seed))
