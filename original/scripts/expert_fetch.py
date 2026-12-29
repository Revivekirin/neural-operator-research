import concurrent.futures as cf, requests, json, time, hashlib, os
from pathlib import Path

m = json.load(open("manifests/expert/source.json"))
assert (
    m["sha"] == "6ce6aaaaabdbe590b1eef5cd29c0d33f14a08551"
    and m["cardData"]["license"] == "mit"
)
files = sorted(
    [x for x in m["siblings"] if ".tfrecord-" in x["rfilename"]],
    key=lambda x: x["rfilename"].split("tfrecord-")[1],
)


def get(f):
    n = f["rfilename"]
    p = Path("datasets/rlds") / n
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        assert (
            p.stat().st_size == f["size"]
            and hashlib.sha256(p.read_bytes()).hexdigest() == f["lfs"]["sha256"]
        )
        return 0
    tmp = p.with_suffix(".part" + p.name.split("tfrecord")[-1])
    start = time.monotonic()
    for attempt in range(5):
        try:
            h = hashlib.sha256()
            with tmp.open("wb") as out:
                for i in range(0, f["size"], 32 * 1024**2):
                    j = min(i + 32 * 1024**2, f["size"]) - 1
                    with requests.get(
                        "https://huggingface.co/datasets/"
                        + m["id"]
                        + "/resolve/"
                        + m["sha"]
                        + "/"
                        + n,
                        headers={"Range": f"bytes={i}-{j}"},
                        timeout=90,
                    ) as r:
                        r.raise_for_status()
                        assert len(r.content) == j - i + 1
                        h.update(r.content)
                        out.write(r.content)
            assert h.hexdigest() == f["lfs"]["sha256"]
            tmp.replace(p)
            print(
                json.dumps(
                    dict(file=n, bytes=f["size"], seconds=time.monotonic() - start)
                ),
                flush=True,
            )
            return f["size"]
        except Exception as e:
            print(
                "retry",
                n,
                type(e),
                getattr(getattr(e, "response", None), "status_code", None),
                flush=True,
            )
            time.sleep(2**attempt)
    raise RuntimeError(n)


start = time.monotonic()
with cf.ThreadPoolExecutor(6) as pool:
    total = sum(pool.map(get, files))
print(json.dumps(dict(bytes=total, seconds=time.monotonic() - start)))
