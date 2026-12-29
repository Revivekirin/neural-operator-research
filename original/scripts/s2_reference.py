from s2_train import data, metrics, E, torch, json
from b_common import head

with torch.inference_mode():
    net = head().requires_grad_(False)
    v, a, b, m, _ = data("validation")
    pred = torch.cat([net.predict_action(x.reshape(1, 56, 4096)) for x in v]).float()
    err = (pred - a).abs().max().item()
    print("max replay", err)
    assert err == 0
    row = dict(
        params=sum(q.numel() for q in net.parameters()),
        replay=err,
        best=[metrics(pred, y, m) for y in (a, b)],
    )
    (E / "reference.json").write_text(json.dumps(row))
