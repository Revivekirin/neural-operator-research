import json
from collections import defaultdict
import numpy as np
from nor.common.data import require, PROJECT


def stage6(store):
    plan = store.json("manifests/stage6_evaluation.json")
    cases = {r["key"]: r for p in ["pilot", "confirm"] for r in plan[p]}
    groups = defaultdict(list)
    for r in store.rows("research_index/episodes.csv"):
        if r["stage"] == "s6" and r["panel"] in ("pilot", "confirm"):
            require(
                store.record(PROJECT + r["trace"])[3] == r["sha256"],
                "Trace index mismatch",
            )
            case = cases[r["scene"]]
            with np.load(store.read(r["trace"]), allow_pickle=False) as trace:
                meta = json.loads(str(trace["meta"]))
            require(
                meta["model"] == r["model"]
                and meta["key"] == r["scene"]
                and int(meta["success"]) == int(r["success"])
                and int(meta["interval"]) == int(r["stride"]),
                "Trace content mismatch",
            )
            groups[
                r["panel"], r["stride"], r["model"], r["suite"] + "/" + case["original"]
            ].append(int(r["success"]))
    rows = store.rows("tables/stage6_task_results.csv")
    totals = defaultdict(int)
    for r in rows:
        v = groups.pop((r["panel"], r["interval"], r["model"], r["task"]))
        require(
            (sum(v), len(v)) == (int(r["success"]), int(r["n"]))
            and abs(sum(v) / len(v) - float(r["rate"])) < 1e-8,
            "Task aggregation disagreement",
        )
        totals[r["panel"]] += len(v)
    require(not groups and len(rows) == 1120, "Incomplete Stage 6 evidence")
    return {"task_rows": len(rows), "episodes": dict(totals)}


def consistency(z, p, ids):
    """s46b_eval.metrics trapezoidal joint defect, RMS mrad."""
    dv = p[:, :, 7:14]
    v = (dv + np.roll(dv, 1, axis=1)) * 0.5 + z["X"][ids, None, 9:16]
    v[:, 0] = dv[:, 0] * 0.5 + z["X"][ids, 9:16]
    defect = np.diff(p[:, :, :7], axis=1, prepend=0) - 0.01 * v
    return (
        np.sqrt(((defect**2).sum(2) * z["valid"][ids]).sum(1) / (7 * z["L"][ids]))
        * 1000
    )
