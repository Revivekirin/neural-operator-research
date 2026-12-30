import numpy as np
import json
import hashlib
from pathlib import Path

d = Path("experiments/rlinf_operator")
panel = json.load(open("configs/rlinf_operator/base.json"))
seen = set()
data = {}
for k in "act_direct act_adaptive kd_direct kd_adaptive ce_direct ce_adaptive sft grpo".split():
    path = d / "evaluation/base" / k / "00.npz"
    x = np.load(path)
    assert json.loads(str(x["scene"])) == panel[0]
    seen.add((str(x["post"]), str(x["first"])))
    assert np.array_equal(x["sent"], x["planned"].reshape(-1, 7)[: len(x["sent"])])
    assert len(x["sent"]) == 520 or x["success"]
    assert np.isfinite(x["sent"]).all()
    assert k.startswith("act") == (x["tokens"].size == 0)
    data[k] = hashlib.sha256(path.read_bytes()).hexdigest()
assert len(seen) == 1
(d / "deployment_pass.json").write_text(json.dumps(data, indent=2))
