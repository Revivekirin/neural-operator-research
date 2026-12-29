"""Leave-scene-out nearest-neighbor diagnostic on the 409 original queries. No training."""

from s3_verify import *
import torch, sys

sys.path.insert(0, str(R))
from models.s2 import restore


def distances(a):
    a = a.flatten(1).float()
    norms = a.square().sum(1)
    return (norms[:, None] + norms[None, :] - 2 * a @ a.T).clamp_min(0)


@torch.inference_mode()
def run():
    h = []
    ys = []
    scene = []
    for i, r in enumerate(cases):
        z = read("original", r)
        f = R / r["cache"]
        assert hashlib.sha256(f.read_bytes()).hexdigest() == r["sha256"]
        x = torch.load(f, weights_only=True, map_location="cpu")["hidden"]
        h.append(x)
        ys.append(z["normalized"])
        scene.extend([i] * len(x))
    x = torch.cat(h).cuda()
    assert x.shape == (409, 8, 7, 4096)
    target = torch.tensor(np.concatenate(ys), device="cuda")
    ids = torch.tensor(scene, device="cuda")

    def error(feat):
        dist = distances(feat)
        dist[ids[:, None] == ids[None, :]] = torch.inf
        other = target[dist.argmin(1)]
        return float((other - target).abs().mean())

    full = error(x)
    output = []
    for i, key in enumerate(z["heads"][1:], 1):
        model = restore(R / "checkpoints/stage2b" / key / "best.pt")
        actual = torch.cat([model(q[None]) for q in x]).cpu().numpy()
        saved = np.concatenate([read("original", r)["matched"][i] for r in cases])
        np.testing.assert_allclose(actual, saved, atol=1e-5, rtol=0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            token = model.enc.project[:3](x)
            step = model.enc.project(x).float()
        ctx = model.enc.context(step)[1][0] if key.split("_")[0] != "step" else step
        output.append(
            dict(
                model=key,
                raw_nn_mae=full,
                token32_nn_mae=error(token),
                step128_nn_mae=error(step),
                context_nn_mae=error(ctx),
                cached_max_abs=float(np.max(abs(actual - saved))),
            )
        )
    with (R / "tables/stage3_compression.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=output[0])
        w.writeheader()
        w.writerows(output)


run()
