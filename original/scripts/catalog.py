"""Read only public repository metadata for referenced LIBERO OFT releases."""

import re, requests, csv, concurrent.futures as cf
from pathlib import Path

files = [
    "../libero_operator_analysis/manifests/GRPO-LIBERO-spatial.md",
    "../track_b/.runtime/oft/LIBERO.md",
    "../libero_operator_analysis/.runtime/plus/README.md",
]
ids = set()
for f in files:
    for x in re.findall(
        r"https://huggingface.co/([\w.-]+/[\w.-]+)", Path(f).read_text()
    ):
        if "libero" in x.lower() and "oft" in x.lower():
            ids.add(x)


def verify(x):
    r = dict(
        id=x,
        status="unverified",
        sha="",
        base="",
        head="",
        projector="",
        stats="",
        architecture="",
    )
    try:
        res = requests.get("https://huggingface.co/api/models/" + x, timeout=12)
        r["status"] = res.status_code
        if res.ok:
            j = res.json()
            names = [f["rfilename"] for f in j["siblings"]]
            r.update(
                sha=j.get("sha"),
                base=j.get("cardData", {}).get("base_model", ""),
                architecture=j.get("config", {}).get("architectures", ""),
            )
            for k, s in [
                ("head", "action_head"),
                ("projector", "proprio_projector"),
                ("stats", "dataset_statistics"),
            ]:
                r[k] = " ".join(n for n in names if s in n)
    except Exception as e:
        r["status"] = type(e).__name__
    return r


with cf.ThreadPoolExecutor(5) as pool:
    rows = list(pool.map(verify, sorted(ids)))
with open("tables/catalog.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
