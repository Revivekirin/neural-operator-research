from pathlib import Path
import requests
import hashlib
import json
import concurrent.futures
import time


def fetch(item):
    k, c, x = item
    f = x["rfilename"]
    p = Path("experiments/rlinf_operator") / k / f
    p.parent.mkdir(exist_ok=True, parents=True)
    t = p.with_suffix(".part")
    for i in range(4):
        try:
            if not p.exists():
                with requests.get(
                    f"https://huggingface.co/{c['id']}/resolve/{c['sha']}/{f}?download=true",
                    stream=True,
                    timeout=100,
                ) as a:
                    if not a.ok:
                        raise ValueError(a.status_code, a.text[:80])
                    with t.open("wb") as w:
                        for b in a.iter_content(1 << 20):
                            w.write(b)
                assert t.stat().st_size == x["size"], t.stat().st_size
                t.replace(p)
            h = (
                hashlib.sha256()
                if "lfs" in x
                else hashlib.sha1(f"blob {x['size']}\0".encode())
            )
            with p.open("rb") as v:
                for b in iter(lambda: v.read(1 << 22), b""):
                    h.update(b)
            assert h.hexdigest() == (x["lfs"]["sha256"] if "lfs" in x else x["blobId"])
            print("ok", k, f, flush=True)
            return
        except Exception as e:
            print(k, f, str(e)[:120], flush=True)
            time.sleep(i + 1)
    raise ValueError(f)


items = []
for k in ["sft", "grpo"]:
    c = json.load(open(f"configs/rlinf_operator/{k}.json"))
    items.extend(
        (k, c, x)
        for x in c["siblings"]
        if x["rfilename"].endswith((".md", ".json", ".model", ".safetensors", ".py"))
    )
with concurrent.futures.ThreadPoolExecutor(16) as pool:
    list(pool.map(fetch, sorted(items, key=lambda t: -t[-1]["size"])))
