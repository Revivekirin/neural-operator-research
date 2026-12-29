"""Plan by default. Download only the selected manifest group, publishing verified files."""

import argparse, json, tempfile, urllib.request, shutil
from pathlib import Path
from nor.common.data import Store, require, sha, under

p = argparse.ArgumentParser()
p.add_argument("--group", choices=["oft", "rlinf", "zip"], default="oft")
mode = p.add_mutually_exclusive_group()
mode.add_argument("--check-only", action="store_true")
mode.add_argument("--download", action="store_true")
a = p.parse_args()
s = Store()
root = under(s.work, "external")
manifest = under(s.backup, "redownload_manifest.json")
require(
    sha(manifest) == "7df4c54dc3c2c9651571db50dec3945f2a30e58c8f4208954847d5029f5fdd5c",
    "Unexpected download manifest",
)


def check(path, f):
    require(
        path.stat().st_size == f["bytes"] and sha(path) == f["sha256"],
        f"Bad weight: {path}",
    )


for repo, d in json.loads(manifest.read_text()).items():
    group = (
        "zip"
        if repo.startswith("Sylvest")
        else "rlinf" if repo.startswith("RLinf") else "oft"
    )
    if group != a.group:
        continue
    for name, f in d["files"].items():
        if not f["exclude"]:
            continue
        dest = under(root, Path(d["root"]) / name)
        require(
            f["url"].startswith("https://") and d["revision"] in f["url"],
            "Unpinned URL",
        )
        print(repo, d["revision"], name, f["bytes"], flush=True)
        if dest.exists() or a.check_only:
            check(dest, f)
        elif a.download:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                part = Path(tmp) / "weight"
                with (
                    urllib.request.urlopen(f["url"], timeout=120) as response,
                    part.open("xb") as out,
                ):
                    shutil.copyfileobj(response, out, 4194304)
                check(part, f)
                dest.hardlink_to(part)
