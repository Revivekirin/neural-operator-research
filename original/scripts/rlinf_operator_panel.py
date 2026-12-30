"""Prespecify hash-disjoint resets independently of policy outcomes."""

import hashlib
import json
import os
import random
from pathlib import Path
from libero.libero import benchmark
from s6c_registry import R, plan, sha, digest
from s6_registry import plan as old

cfg = json.loads((R / "configs/oft_grpo_pilot.json").read_text())
assert digest == cfg["frozen_evaluation_sha256"]
bench = os.environ["BENCH"]
base = bench == "base"
out = R / "experiments/bridge2"
root = Path(".runtime", bench, "libero/libero")
rng = random.Random(cfg["panel_seed"])
prior = (
    plan["nominal"]
    + plan["ood"]
    + sum((old[g] for g in ["pilot", "confirm", "reserve"]), [])
)
used = {r["initial_sha256"] for r in prior}


for file in ["base", "plus"]:
    used.update(r["hash"] for r in json.loads((out / (file + ".json")).read_text()))
out = R / "experiments/bridge2c"
used.update(
    x["hash"] for x in json.loads((out / "protocol.json").read_text())["resets"]
)
out = R / "configs/rlinf_operator"
rng = random.Random(41330)
rows = []


def pick(i, split, cat="Original"):
    t = s.get_task(i)
    a = s.get_task_init_states(i)
    inds = list(range(10 if base else 0, len(a)))
    rng.shuffle(inds)
    for j in inds:
        h = hashlib.sha256(a[j].tobytes()).hexdigest()
        if h in used:
            continue
        used.add(h)
        bddl = root / "bddl_files" / suite / (t.name.split("_view_")[0] + ".bddl")
        rows.append(
            dict(
                split=split,
                suite=suite,
                task=i,
                state=j,
                hash=h,
                name=t.name,
                instruction=t.language,
                category=cat,
                bddl=sha(bddl),
            )
        )
        return True
    return False


if base:
    for suite in sorted(plan["protocol"]["limits"]):
        s = benchmark.get_benchmark(suite)()
        for i in rng.sample(range(10), 5):
            assert pick(i, "nominal")
else:
    suite = "libero_spatial"
    s = benchmark.get_benchmark(suite)()
    excluded = {(r["suite"], r["task"]) for r in prior if r["panel"] != "nominal"}
    excluded.update(
        (r["suite"], r["task"])
        for r in json.loads((R / "experiments/bridge2/plus.json").read_text())
    )
    meta = json.loads((root / "benchmark/task_classification.json").read_text())[suite]
    for cat in plan["categories"]:
        opts = [
            i
            for i, x in enumerate(meta)
            if x["category"] == cat and (suite, i) not in excluded
        ]
        rng.shuffle(opts)
        assert any(pick(i, "ood", cat) for i in opts)
for r in rows:
    r["horizon"] = plan["protocol"]["limits"][r["suite"]]
path = out / (bench + ".json")
data = json.dumps(rows, indent=2)
if path.exists():
    assert path.read_text() == data
else:
    path.write_text(data)
print(len(rows), sha(path))
