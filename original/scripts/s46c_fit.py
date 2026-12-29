from s46b_common import *
from models.mechanical_causal_operator import Operator, place, coeffs
import torch

torch.set_num_threads(1)
B = D
oldC = C
D = R / "diagnostics/stage46c"
C = R / "checkpoints/stage46c"
tr, mu, sd, scale = prep("full")
tensor = lambda a: torch.as_tensor(a, dtype=torch.float32)


def train(name, seed):
    tag = f"{name}_{seed}"
    mode = name.split("+")[-1]
    physics = name.split("+")[0]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = tensor((X - mu) / sd)
    raw = tensor(X)
    a = tensor(commands(U, H))
    a[~valid] = 0
    y = tensor(Y / scale)
    sc = tensor(scale)
    base = (
        tensor(np.load(B / "pred" / f"{physics}_full_0.npy") / scale)
        if physics != "pure"
        else torch.zeros_like(y)
    )
    r = y - base
    data = (
        (r if mode == "pod" else y)[tr[L[tr] == 160]]
        .transpose(1, 2)
        .reshape(-1, 160)
        .double()
    )
    pod = torch.linalg.eigh(data.T @ data).eigenvectors.flip(1)[:, :4].float()
    net = Operator(
        physics + "+causal"
        if mode in ("force", "velocity", "accel")
        else mode
        if physics == "pure"
        else name,
        pod,
        sc,
    )
    coef = coeffs(D / "coeff.npz")
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    groups = {l: tr[L[tr] == l] for l in [40, 80, 160]}
    special = mode in ("velocity", "accel", "force")

    def forward(ids, n):
        z = net(x[ids], a[ids, :n], raw[ids, 9:16])
        if not special:
            return z, None
        return place(
            mode,
            z,
            base[ids, :n],
            raw[ids],
            a[ids, :n],
            tuple(m[ids] for m in coef[:-1]) + (coef[-1],),
            sc,
        )

    def predict(ids):
        out = torch.zeros(len(ids), 160, 23)
        flag = torch.zeros(len(ids), 160, dtype=torch.bool)
        for n in groups:
            indices = np.where(L[ids] == n)[0]
            for j in range(0, len(indices), 128 if special else 96):
                sel = indices[j : j + (128 if special else 96)]
                out[sel, :n], f = forward(ids[sel], n)
                if f is not None:
                    flag[sel, :n] = f
        return out, flag

    target = y if special else r
    best = np.inf
    hist = []
    for step in range(1, 801):
        n = int(L[rng.choice(tr)])
        ids = rng.choice(groups[n], 48)
        opt.zero_grad()
        loss = (forward(ids, n)[0] - target[ids, :n]).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        if step % 40 == 0:
            with torch.no_grad():
                p, _ = predict(va)
                score = float(
                    ((p - target[va]).square().mean(2).sum(1) / tensor(L[va])).mean()
                )
                hist.append([step, float(loss.detach()), score])
                if score < best:
                    epoch = step
                    best = score
                    torch.save(net.state_dict(), C / f"{tag}.pt")
                if step in (400, 600, 800):
                    torch.save(net.state_dict(), C / f"{tag}_{step}.pt")
                if step % 200 == 0:
                    print(tag, step, score, flush=True)
    net.load_state_dict(torch.load(C / f"{tag}.pt", weights_only=True))
    with torch.no_grad():
        ms = latency(lambda: forward(np.array([0]), 40))
        p, f = predict(np.arange(len(rows)))
        if not special:
            p += base
    if mode == "force":
        np.save(D / f"{tag}_flags.npy", f.numpy())
    np.save(D / "pred" / f"{tag}.npy", (p.numpy() * scale).astype("f"))
    np.savez(
        C / f"{tag}.npz",
        mu=mu,
        sd=sd,
        scale=scale,
        epoch=epoch,
        ms=ms,
        history=hist,
        params=sum(p.numel() for p in net.parameters()),
    )
    print(tag, epoch, best, flush=True)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        name, s = job.split("_")
        train(name, int(s))
