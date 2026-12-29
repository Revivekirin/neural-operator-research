import os, sys, time, json, math
from pathlib import Path

R = Path(os.environ["AO_ROOT"])
sys.path.insert(0, str(R))
import torch
from models.s2 import Head, names, pod, restore
from datasets.stage1b import ExpertRelease

C = R / "checkpoints/stage2b"
D = R / "diagnostics/training_snapshots"
E = R / "experiments/s2"


def data(name):
    ds = ExpertRelease(name)
    h = torch.empty(len(ds), 8, 7, 4096, device="cuda", dtype=torch.bfloat16)
    parts = []
    for j in range(0, len(ds), 256):
        rows = [ds[i] for i in range(j, min(j + 256, len(ds)))]
        x, a, b, m = [
            torch.stack([r[k] for r in rows])
            for k in ("hidden", "oft_normalized", "normalized", "valid")
        ]
        assert x.dtype == h.dtype
        h[j : j + len(x)].copy_(x)
        parts.append((a, b, m))
    a, b, m = [torch.cat(t).cuda() for t in zip(*parts)]
    assert (
        m.shape == (len(ds), 8)
        and m[:, 0].all()
        and (m[:, 1:].int() <= m[:, :-1].int()).all()
    )
    print(name, len(ds), m.sum().item())
    return h, a.float(), b.float(), m.bool(), {r["key"] for r, i, _ in ds.samples}


def metrics(p, y, m):
    d = (p - y).abs()
    a = d[m]
    return dict(
        mae=a.mean().item(),
        translation=a[:, :3].mean().item(),
        rotation=a[:, 3:6].mean().item(),
        gripper=a[:, 6].mean().item(),
        flip=((p[:, :, 6][m] > 0.5) != (y[:, :, 6][m] > 0.5)).float().mean().item(),
        time=((d.mean(-1) * m).sum(0) / m.sum(0)).tolist(),
        axis=a.mean(0).tolist(),
    )


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


@torch.no_grad()
def evaluate(net, x):
    net.eval()
    return torch.cat([net(q) for q in x.split(256)])


def fit(name, mode, seed, tr, va):
    key = f"{name}_{mode}_{seed}"
    dest = C / key
    done = E / (key + ".json")
    if done.exists():
        return
    dest.mkdir(exist_ok=True)
    x, a, b, m, _ = tr
    v, va1, vb, w, _ = va
    y, t = (a, va1) if mode == "A" else (b, vb)
    torch.manual_seed(seed)
    net = Head(name).cuda()
    if mode == "C":
        net = restore(C / f"{name}_A_{seed}/best.pt")
    elif name == "pod":
        net.basis.copy_(pod(y, m)[:, :4])
    enc = sum(q.numel() for q in net.enc.parameters())
    total = sum(q.numel() for q in net.parameters())
    lr = 0.00045 if mode == "C" else 0.0015
    opt = torch.optim.AdamW(net.parameters(), lr=lr, fused=True)
    epochs = 10 if mode == "C" else 20
    g = torch.Generator(device="cuda").manual_seed(seed)
    ids = torch.linspace(0, len(v) - 1, 96, device="cuda").long()
    logs = []
    u = seen = steps = 0
    best = float("inf")
    torch.cuda.synchronize()
    start = time.monotonic()
    for ep in range(epochs + 1):
        loss_sum = torch.zeros((), device="cuda")
        count = torch.zeros_like(loss_sum)
        grad = delta = 0
        if ep:
            net.train()
            opt.param_groups[0]["lr"] = lr * (
                0.55 + 0.45 * math.cos(math.pi * (ep - 1) / (epochs - 1))
            )
            for idx in torch.randperm(len(x), generator=g, device="cuda").split(256):
                opt.zero_grad(set_to_none=True)
                mask = m[idx, :, None]
                loss = ((net(x.index_select(0, idx)) - y[idx]).abs() * mask).sum()
                n = mask.sum()
                (loss / (7 * n)).backward()
                gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                if seen + len(idx) == ep * len(x):
                    old = [q.detach().clone() for q in net.parameters()]
                opt.step()
                u += 1
                seen += len(idx)
                loss_sum += loss.detach()
                count += n
            grad = gn.item()
            delta = (
                sum(
                    (q.detach() - r).square().sum()
                    for q, r in zip(net.parameters(), old)
                )
                .sqrt()
                .item()
            )
            steps += int(count)
        p = evaluate(net, v)
        met = metrics(p, t, w)
        assert math.isfinite(met["mae"] + grad + delta)
        row = dict(
            epoch=ep,
            updates=u,
            chunks=seen,
            valid_steps=steps,
            train=(loss_sum / (7 * count)).item() if ep else None,
            val=met,
            grad=grad,
            delta=delta,
            lr=opt.param_groups[0]["lr"],
        )
        with torch.no_grad():
            net(v[ids])
            snap = dict(
                indices=ids.cpu(),
                pred=p[ids].cpu(),
                valid=w[ids].cpu(),
                expert=vb[ids].cpu(),
                oft=va1[ids].cpu(),
            )
            if hasattr(net, "T"):
                snap.update(coeff=net.coeff.cpu(), basis=net.T.cpu())
                row["sv"] = torch.linalg.svdvals(net.T.double()).tolist()
            save(D / f"{key}_{ep:02}.pt", snap)
        state = dict(name=name, state=net.state_dict(), key=key, epoch=ep)
        if ep in (0, 1, epochs // 2, epochs):
            save(dest / f"epoch{ep}.pt", state)
        if met["mae"] < best:
            best = met["mae"]
            bestep = ep
            compare = [metrics(p, q, w) for q in (va1, vb)]
            save(dest / "best.pt", state)
        logs.append(row)
        print(key, ep, round(met["mae"], 5), round(time.monotonic() - start, 2))
    rec = dict(
        key=key,
        name=name,
        mode=mode,
        seed=seed,
        encoder=enc,
        decoder=total - enc,
        total=total,
        seconds=time.monotonic() - start,
        gpu=os.environ["GPU"],
        best_epoch=bestep,
        best=compare,
        logs=logs,
    )
    tmp = done.with_suffix(".part")
    tmp.write_text(json.dumps(rec))
    tmp.replace(done)


if __name__ == "__main__":
    worker = int(sys.argv[1])
    tr, va = map(data, ["train_nonoverlap", "validation"])
    assert not tr[-1] & va[-1] and (len(tr[0]), len(va[0])) == (28012, 3480)
    jobs = [
        (n, s)
        for s in (42, 43, 44)
        for n in names
        if s == 42 or n in ("gru", "coord", "pod", "deep2", "deep4", "deep8")
    ]
    for n, s in jobs[worker::4]:
        for mode in "ABC":
            fit(n, mode, s, tr, va)
