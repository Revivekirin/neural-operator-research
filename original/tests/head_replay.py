"""Verify extracted tensors by evaluating just the original continuous head."""

from pathlib import Path
import torch, os, json, time
from prismatic.models.action_heads import L1RegressionActionHead

root = Path(os.environ["AO_ROOT"])
state = torch.load(
    ".runtime/hub/action_head--300000_checkpoint.pt",
    weights_only=True,
    map_location="cpu",
)
net = L1RegressionActionHead(4096, 4096, 7)
net.load_state_dict(
    {k.removeprefix("module."): v for k, v in state.items()}, strict=True
)
net = net.eval().to(device="cuda", dtype=torch.bfloat16)
files = sorted(
    f
    for split in ("train", "val", "test")
    for f in (root / "feature_cache" / split).glob("*.pt")
)
assert len(files) == 70
n = 0
start = time.perf_counter()
with torch.inference_mode():
    for f in files:
        z = torch.load(f, weights_only=True, map_location="cpu")
        h = z["hidden"].cuda()
        assert h.shape[1:] == (8, 7, 4096) and h.dtype == torch.bfloat16
        pred = torch.cat([net.predict_action(x.reshape(1, 56, 4096)) for x in h])
        torch.testing.assert_close(
            pred.float().cpu(), z["normalized"].float(), rtol=0, atol=0
        )
        n += len(h)
report = dict(
    episodes=len(files),
    queries=n,
    max_abs=0,
    wall_s=time.perf_counter() - start,
    peak_bytes=torch.cuda.max_memory_allocated(),
)
print(report)
(root / "diagnostics/head_replay.json").write_text(json.dumps(report, indent=2))
