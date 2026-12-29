from b_common import *
import collections, time, sys

group = collections.defaultdict(list)
meta = {r["key"]: r for r in rows("expert_episodes")}
for r in rows("expert_features"):
    m = meta[r["key"]]
    assert m["split"] == r["split"]
    group[r["split"], m["suite"], m["task"]].append(r)


def order(split):
    a = [v for k, v in sorted(group.items()) if k[0] == split]
    assert len(a) == 40
    return [v[j] for j in range(max(map(len, a))) for v in a if j < len(v)]


net = head()


def build(tag, rr):
    path = M / (tag + ".json")
    if path.exists():
        for item in read(path)["episodes"]:
            assert (
                sha(R / item["path"]) == item["sha256"]
                and sha(R / item["oft"]) == item["oft_sha"]
            )
        return
    start = time.monotonic()
    out = []
    for r in rr:
        k = r["key"]
        src = R / r["path"]
        dest = F / (k + ".pt")
        assert sha(src) == r["sha256"]
        z = load(src)
        m = meta[k]
        assert (
            z["key"] == k
            and z["split"] == r["split"]
            and z["language"] == m["language"]
        )
        aligned(z, int(r["steps"]))
        if not dest.exists():
            y = predict(net, z["hidden"])
            d, u = decode(y, z["unnorm"])
            save(
                dest,
                dict(
                    key=k,
                    task=int(m["task"]),
                    seconds=(z["boundary"][:, None] + torch.arange(8)) * 0.05,
                    normalized=y,
                    decoded=d,
                    planned=u,
                ),
            )
        v = load(dest)
        assert torch.equal(v["normalized"], predict(net, z["hidden"])) and v["key"] == k
        assert torch.equal(decode(v["normalized"], z["unnorm"])[1], v["planned"])
        out.append(
            dict(
                **r,
                task=m["task"],
                suite=m["suite"],
                oft=str(dest.relative_to(R)),
                oft_sha=sha(dest),
            )
        )
    n = sum(int(x["chunks"]) for x in out)
    freeze(
        path,
        dict(
            version="s1b_v1",
            episodes=out,
            chunks=n,
            source=sha(R / "manifests/expert_dataset_manifest.json"),
        ),
    )
    print(tag, n, time.monotonic() - start, flush=True)


train = order("train")
if sys.argv[1] == "pilot":
    build("pilot", train[:4])
    build("early", train[:100])
    build("early_val", order("val")[:40])
else:
    for split in ["train", "val", "test"]:
        a = order(split)
        for i in range(0, len(a), 50):
            build(f"{split}_{i:04}", a[i : i + 50])
