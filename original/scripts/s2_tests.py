from s2_train import torch, C, metrics, names, Head
from s2_check import oracle


def state(key, epoch):
    return torch.load(C / key / epoch, map_location="cpu", weights_only=True)["state"]


torch.manual_seed(10)
h = torch.randn(3, 8, 7, 4096)
m = torch.arange(8)[None, :] < torch.tensor([[8], [1], [5]])
y = torch.randn(3, 8, 7)
p = y.clone()
p[~m] += 100
assert metrics(p, y, m)["mae"] == 0
assert oracle(torch.eye(8), y, m)["rmse"] < 1e-12
assert oracle(torch.eye(8)[:, :2], p, m) == oracle(torch.eye(8)[:, :2], y, m)
for name in names:
    model = Head(name)
    a = state(name + "_A_42", "epoch0.pt")
    b = state(name + "_B_42", "epoch0.pt")
    shared = state("gru_A_42", "epoch0.pt")
    for k in a:
        if k != "basis":
            assert torch.equal(a[k], b[k])
        if k.startswith("enc.project") or (
            k.startswith("enc.context") and name != "chunk"
        ):
            assert torch.equal(a[k], shared[k])
    model.load_state_dict(state(name + "_B_42", "best.pt"))
    q = h.clone().requires_grad_()
    out = model.predict_action(q.reshape(3, 56, -1))
    assert out.shape == (3, 8, 7)
    out.square().sum().backward()
    assert (q.grad.abs().sum((0, 1, 3)) > 0).all()
    assert not torch.equal(out, model(h.flip(2)))
    print(name, "passed")
for path in C.glob("*_C_*/epoch0.pt"):
    init = state(path.parent.name, path.name)
    parent = state(path.parent.name.replace("_C_", "_A_"), "best.pt")
    assert all(torch.equal(init[k], parent[k]) for k in init)
