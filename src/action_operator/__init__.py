"""Checkpoint dispatch for the distinct action-head serialization formats."""

import torch
from nor.common.data import require
from nor.loaders import selected, targets, weights, chunks
from nor.operators import (
    s2,
    conditioned_operator,
    adaptive_operator,
    integrated_operator,
)

FAMILIES = {
    "s2": ("stage2b", s2.restore),
    "qr": ("stage4_conditioned", conditioned_operator.load_head),
    "adaptive": ("stage4_adaptive", adaptive_operator.load_head),
    "integrated": ("stage4_integrated", integrated_operator.load_head),
}


def load(store, family, key, device):
    stage, loader = FAMILIES[family]
    if str(device) == "mps" and family == "qr":
        raise ValueError("Reference QR requires float64. Use CPU.")
    return loader(store.read(f"checkpoints/{stage}/{key}/best.pt"), device)


def compare(y, ref):
    delta = (y.cpu() - ref).abs()
    require(
        delta.mean() < 0.005 and delta.max() < 0.05,
        "FP32 versus BF16 prediction tolerance exceeded",
    )
    return dict(
        shape=list(y.shape), mean_abs=delta.mean().item(), max_abs=delta.max().item()
    )


@torch.no_grad()
def replay(store, device, key="pod_B_42"):
    net = load(store, "s2", key, device)
    epoch = weights(store, f"checkpoints/stage2b/{key}/best.pt")["epoch"]
    z = weights(store, f"diagnostics/training_snapshots/{key}_{epoch:02}.pt")
    x = selected(store, z["indices"])
    y = net(x.float().to(device))
    if "basis" in z:
        torch.testing.assert_close(
            z["basis"] @ z["coeff"], z["pred"], atol=1e-5, rtol=1e-5
        )
    return y.cpu(), compare(y, z["pred"])


def oracle(T, y, m):
    """Least-squares projection on the observed prefix, in CPU float64."""
    T = T.cpu().double()
    res = torch.zeros_like(y, dtype=torch.double)
    for n in range(1, 9):
        ids = m.sum(1) == n
        basis = T[:n]
        a = y[ids, :n].double()
        res[ids, :n] = a - basis @ (torch.linalg.pinv(basis) @ a)
    return res[m].square().mean().sqrt().item()


@torch.no_grad()
def pod_analysis(store):
    y, m = targets(store, "train_nonoverlap")
    basis = s2.pod(y, m)[:, :4]
    saved = load(store, "s2", "pod_B_42", "cpu").basis
    torch.testing.assert_close(basis @ basis.T, saved @ saved.T, rtol=1e-5, atol=1e-5)
    y, m = targets(store, "validation")
    error = oracle(basis, y, m)
    r = next(
        r
        for r in store.rows("tables/stage2b_oracle.csv")
        if r["key"] == "deep4_B_42" and r["basis"] == "pod"
    )
    require(abs(error - float(r["rmse"])) < 1e-7, "Oracle RMSE mismatch")
    return dict(
        oracle_rmse=error,
        projector_error=(basis @ basis.T - saved @ saved.T).abs().max().item(),
        singular=torch.linalg.svdvals(basis).tolist(),
    )


@torch.no_grad()
def frames(store, device, kind):
    family, key = {
        "qr": ("qr", "step_qr_4_42_B"),
        "adaptive": ("adaptive", "step_conditioned_4_42_B"),
        "warp": ("adaptive", "step_warp_4_42_B"),
        "integrated": ("integrated", "adaptive_4_42_full"),
    }[kind]
    net = load(store, family, key, device)
    x = next(chunks(store, "validation"))[0]
    p = net(x.float().to(device))
    T = net.T.cpu().double()
    sv = torch.linalg.svdvals(T)
    result = dict(
        condition=(sv[..., 0] / sv[..., -1]).mean().item(), min_singular=sv.min().item()
    )
    if kind in ("qr", "adaptive"):
        err = (T.transpose(-1, -2) @ T - torch.eye(4)).abs().max().item()
        require(err < 1e-5, "Orthonormality regression")
        result["gram_error"] = err
    if kind in ("qr", "integrated"):
        tag = ("prior_" if kind == "qr" else "") + key
        ref = weights(
            store, "diagnostics/stage4_integrated/predictions/" + tag + ".pt"
        )["p"][: len(x)]
    else:
        base = f"checkpoints/stage4_adaptive/{key}/"
        epoch = weights(store, base + "best.pt")["epoch"]
        snap = weights(store, base + f"dyn{epoch}.pt")
        z = snap["z"][: len(x)]
        if kind == "warp":
            grid = adaptive_operator.warp(torch.arange(8) / 7.0, z)
            require((grid.diff(dim=1) > 0).all(), "Non-monotone warp")
            frame = adaptive_operator.cubic(snap["base"], grid)
        else:
            frame = adaptive_operator.deform(snap["base"], z, True)[0]
        ref = frame @ snap["coeff"][: len(x)]
    result.update(compare(p, ref))
    return result


def train(store, device, run, name, steps):
    """Bounded expert-B training from scratch on a deterministic prefix."""
    require(
        steps > 0 and name in s2.names,
        "Choose a supported Stage 2b model and positive steps",
    )
    net = s2.Head(name)
    if name == "pod":
        net.basis.copy_(s2.pod(*targets(store, "train_nonoverlap"))[:, :4])
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015)
    loss_log = []
    while len(loss_log) < steps:
        for x, y, m in chunks(store, "train_nonoverlap"):
            opt.zero_grad(set_to_none=True)
            pred = net(x.float().to(device))
            loss = (pred - y.to(device)).abs()[m.to(device)].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            loss_log.append(loss.item())
            if len(loss_log) == steps:
                break
    torch.save(
        dict(name=name, state=net.state_dict(), steps=steps, seed=store.seed),
        run / "action.pt",
    )
    return dict(name=name, masked_l1=loss_log)
