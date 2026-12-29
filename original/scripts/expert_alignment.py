from expert_io import *
import csv

rows = []
for f in shards(True):
    for i, e in enumerate(episodes(f)):
        if i == 8:
            break
        a = e["raw"]
        s = e["state"]
        dp = np.diff(s[:, :3], axis=0)
        width = np.diff(s[:, 6] - s[:, 7])
        for lag in [-2, -1, 0, 1, 2]:
            ix = np.arange(2, len(dp) - 2)
            u = a[ix + lag, :3]
            v = dp[ix]
            c = (v * u).sum() / np.linalg.norm(v) / np.linalg.norm(u)
            g = a[ix + lag, 6]
            rows.append(
                [e["suite"], e["key"], lag, float(c), float(np.mean(-g * width[ix]))]
            )
with (R / "tables/expert_alignment.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(["suite", "key", "action_offset", "tcp_cosine", "gripper_signed_motion"])
    w.writerows(rows)
