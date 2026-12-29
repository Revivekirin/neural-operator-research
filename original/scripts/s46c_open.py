from s46c_freeze import verify, D2
import numpy as np, concurrent.futures, json

spec = verify()
from s46b_data import rows, levels, collect

target = D2 / "confirm"
(target / "pred").mkdir(exist_ok=True, parents=True)
items = []
for r in rows("stage46a_physical_conditions.csv"):
    if int(r["source"]) in spec["sources"]:
        assert r["split"] == "test"
        r.update(
            dataset="confirm",
            amp_hold=int(
                levels[r["state"]] == 0.18
                and r["family"] not in ("zero", "pulse", "clip", "policy")
            ),
            family_hold=int(r["family"] == "sine"),
        )
        items.append(r)
assert (
    len(items) == 288 and sum(r["protocol"] == "test" for r in items) == spec["nominal"]
)
with concurrent.futures.ProcessPoolExecutor(4) as pool:
    arr = list(map(np.array, zip(*pool.map(collect, items, chunksize=16))))
np.savez(target / "data.npz", **dict(zip(("X", "Y", "U", "L", "H", "tau"), arr)))
(target / "rows.json").write_text(json.dumps(items, indent=1))
