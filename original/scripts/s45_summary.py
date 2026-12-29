from s45_fit import *
import csv, collections


def read(k):
    return list(csv.DictReader(open(R / f"tables/stage45_{k}.csv")))


def group(k):
    items = collections.defaultdict(list)
    for r in read(k):
        m = r["model"] + (r["rank"] if r["rank"] != "0" else "")
        items[
            m,
            int(r["ntrain"]),
            r.get("mode", "pred"),
            r.get("split", ""),
            r.get("stratum", "all"),
        ].append(r)
    return items


g = group("generalization")
b = group("subspace")
c = group("causality")
train = group("training")
splits = "validation state function frequency combined".split()


def val(m, s, metric="tcp_mm", st="all", n=96, mode="pred", d=g):
    return np.mean([float(r[metric]) for r in d[m, n, mode, s, st]])


for m, n, mode, s, st in train:
    if n != 96:
        continue
    print(
        m,
        *[round(val(m, s), 2) for s in splits],
        "state contact/none",
        *[round(val(m, "state", st=k), 2) for k in ["contact", "noncontact"]],
        "leak",
        round(val(m, "state", "prefix_max_mm", d=c), 5),
        "ms",
        round(val(m, "", "median_ms", d=train), 3),
    )
print(
    "teacher state",
    [
        (m, round(val(m, "state", mode="teacher"), 2))
        for m, n, mode, s, st in g
        if mode == "teacher" and n == 96 and s == "state" and st == "all"
    ],
)
for m in ["linear", "event", "gru", "full", "deep4", "qr4", "causal4"]:
    print(m, "48", *[round(val(m, s, n=48), 2) for s in splits])
for m in ["pod4", "raw4", "conditioned4", "deep4", "qr4"]:
    print(
        m,
        *[
            round(val(m, "state", k, d=b), 4)
            for k in [
                "condition",
                "effective_rank",
                "variation",
                "oracle_mm",
                "inside_mm",
            ]
        ],
    )
