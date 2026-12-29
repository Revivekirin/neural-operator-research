from b_common import *
from torch import nn
import time

torch.manual_seed(42)


def data(tag, split):
    rr = read(M / (tag + ".json"))["episodes"]
    assert all(x["split"] == split for x in rr)
    h = []
    y = []
    o = []
    for r in rr:
        z = load(R / r["path"])
        mask = z["valid"]
        h.append(z["hidden"][mask].flatten(1))
        y.append(z["normalized"][mask])
        o.append(load(R / r["oft"])["normalized"][mask])
    return torch.cat(h).cuda(), torch.cat(y).cuda(), torch.cat(o).cuda()


x, y, _ = data("early", "train")
a, b, ref = data("early_val", "val")
model = nn.Sequential(
    nn.LayerNorm(28672), nn.Linear(28672, 128), nn.SiLU(), nn.Linear(128, 7)
).cuda()
opt = torch.optim.AdamW(model.parameters(), lr=0.0003)


def score():
    with torch.no_grad():
        return float(
            (torch.cat([model(t.float()) for t in a.split(256)]) - b).abs().mean()
        )


result = dict(
    seed=42,
    epochs=5,
    batch=256,
    lr=0.0003,
    train_steps=len(x),
    val_steps=len(a),
    train=sha(M / "early.json"),
    val=sha(M / "early_val.json"),
    oft_mae=float((ref - b).abs().mean()),
    val_mae=[score()],
)
for ep in range(5):
    model.train()
    for i in torch.randperm(len(x), device="cuda").split(256):
        loss = (model(x[i].float()) - y[i]).abs().mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    result["val_mae"].append(score())
    print(ep, result["val_mae"][-1])
dest = R / "checkpoints/s1b_early_mlp_v1.pt"
if not dest.exists():
    save(dest, dict(state=model.state_dict(), config=result))
model.load_state_dict(load(dest)["state"])
result["reloaded_mae"] = score()
assert result["reloaded_mae"] == result["val_mae"][-1]
result["checkpoint_sha"] = sha(dest)
(L / "early_training.json").write_text(json.dumps(result, indent=2))
