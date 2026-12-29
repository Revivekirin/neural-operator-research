from pathlib import Path
import os, sys, torch

R = Path(os.environ["AO_ROOT"])
sys.path.insert(0, str(R))
from datasets.stage1b import ExpertRelease, TRAIN

prior = []
part = {}
for name in TRAIN + ("early_val", "validation", "expert_test"):
    if "--early" in sys.argv and name in TRAIN[-2:]:
        continue
    ds = ExpertRelease(name)
    ids = [(x["key"], i, bool(extra)) for x, i, extra in ds.samples]
    assert len(set(ids)) == len(ds)
    if name in TRAIN:
        assert ids[: len(prior)] == prior
        prior = ids
    for k, i, ex in ids:
        assert part.setdefault(k, ds.split) == ds.split
    assert len({(x["suite"], x["task"]) for x, i, ex in ds.samples}) == 40
    for i in [0, len(ds) // 2, -1] + ([28012] if len(ds) > 28012 else []):
        z = ds[i]
        assert z["hidden"].shape == (8, 7, 4096) and z["hidden"].dtype == torch.bfloat16
        assert z["normalized"].shape == z["oft_normalized"].shape == (8, 7)
        assert torch.equal(z["seconds"], (z["boundary"] + torch.arange(8)) * 0.05)
    print(name, len(ds), len({x[0] for x in ids}))
assert len(part) == 1693
print("PASS")
