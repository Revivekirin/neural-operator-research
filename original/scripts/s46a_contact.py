"""Observational contact contrasts under exactly matched nominal commands."""

from s46a_stats import read, R, collections, np, hashlib, csv
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

states = {r["state"]: r for r in read("dataset_inventory")}
buckets = collections.defaultdict(lambda: [[], []])
for r in read("physical_conditions"):
    if r["shift"] != "nominal" or r["protocol"] == "reserved":
        continue
    with np.load(R / r["file"]) as z:
        h = hashlib.sha256(z["command"].tobytes()).hexdigest()
    key = tuple(
        r[k] for k in ("split", "phase", "hz", "family", "torque_limited", "duration_s")
    ) + (h,)
    buckets[key][int(r["contact"])].append(r)


def q(rows):
    return np.array(
        [[float(states[r["state"]][f"q{i}"]) for i in range(7)] for r in rows]
    )


pairs = []
for key, (left, right) in buckets.items():
    if not left or not right:
        continue
    dq = cdist(q(left), q(right))
    different = np.array([[x["task"] != y["task"] for y in right] for x in left])
    for i, j in zip(*linear_sum_assignment(dq + 100 * different)):
        a, b = left[i], right[j]
        pairs.append(
            dict(
                split=a["split"],
                phase=a["phase"],
                hz=a["hz"],
                family=a["family"],
                torque_limited=a["torque_limited"],
                same_task=int(not different[i, j]),
                joint_distance_rad=dq[i, j],
                command_sha256=key[-1],
                no_contact=a["file"],
                contact=b["file"],
            )
        )
p = R / "tables/stage46a_contact_pairs.csv"
with p.open("w", newline="") as f:
    w = csv.DictWriter(f, list(pairs[0]))
    w.writeheader()
    w.writerows(pairs)
print(
    len(pairs),
    sum(v["same_task"] for v in pairs),
    collections.Counter(v["split"] for v in pairs),
)
