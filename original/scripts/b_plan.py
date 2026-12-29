from b_common import *
from itertools import accumulate
import numpy as np

rr = sorted(
    [r for r in rows("expert_episodes") if r["split"] == "train"],
    key=lambda r: r["key"],
)
assert len(rr) == 1357
# Only full additional windows. Space boundaries by at least two steps.
candidates = [[i for i in range(2, int(r["n"]) - 7, 2) if i % 8] for r in rr]
total = sum(map(len, candidates))
need = 100000 - sum(int(r["chunks"]) for r in rr)
assert total >= need
d = {}
offset = 0
for r, c in zip(rr, candidates):
    k = round((offset + len(c)) * need / total) - round(offset * need / total)
    offset += len(c)
    ix = np.floor((np.arange(k) + 0.5) * len(c) / k).astype(int)
    add = [c[j] for j in ix]
    assert len(set(add)) == k
    d[r["key"]] = dict(starts=add, shard=r["shard"], task=r["task"], suite=r["suite"])
assert sum(len(x["starts"]) for x in d.values()) == need
freeze(
    M / "plan.json",
    dict(
        episodes=d,
        version="s1b_v1",
        checkpoint=read(R / "manifests/research_manifest.json")["revision"],
        index=sha(R / "tables/expert_episodes.csv"),
    ),
)
