"""Restore the benchmark working trees and overlays or inspect pinned Git revisions."""

import argparse, json, subprocess
from pathlib import Path
from nor.common.data import Store, VLA, require, sha, under

L = VLA + "libero_operator_analysis/"
T = VLA + "track_b/.runtime/"
R = L + ".runtime/"


def materialize(s, bench, mode):
    manifest = under(s.backup, "dependency_manifest.json")
    require(
        sha(manifest)
        == "a641079837d237bd4cf1e71a5b0168225c679d0ff950b356ca161495bbba938f",
        "Wrong dependency manifest",
    )
    repos = json.loads(manifest.read_text())["repos"]
    selected = [R + bench, T + "oft", T + "transformers"]
    if mode != "snapshot":
        for key in (["ManiSkill", "RLinf"] if mode == "history" else selected):
            meta = repos[key]
            rev = meta["commit"]
            dst = under(s.work, mode + "/" + Path(key).name)
            dst.mkdir(parents=True)

            def git(*args):
                subprocess.run(["git", *args], cwd=dst, check=True)

            git("init")
            if mode == "history":
                git("fetch", str(under(s.backup, "git/" + rev + ".bundle")), "HEAD")
            else:
                git("fetch", "--depth=1", meta["url"], rev)
            git("checkout", "--detach", rev)
            if key == "ManiSkill":
                patch = under(s.backup, "git/" + rev + ".patch")
                require(
                    sha(patch)
                    == "e8ccd71d04976e77378b3b1254e7368dbd64da2369a46ad67ce386d1e0270e9e",
                    "Patch mismatch",
                )
                git("apply", "--check", str(patch))
                git("apply", str(patch))
        return
    root = under(s.work, "external")
    config = R + "config_" + bench + "/"
    prefixes = [
        R + bench + "/",
        config + "libero/",
        R + "hub/",
        R + "overlay/",
        R + "deps/",
        L + "adapters/",
        T + "oft/",
        T + "transformers/src/",
        T + "inference/",
        T + "venv/lib/python3.11/site-packages/",
    ]
    for k in selected:
        print(k, repos[k]["commit"], flush=True)
    s.extract(
        (p for prefix in prefixes for p in s.paths(prefix) if not p.endswith(".pth")),
        root,
    )
    values = json.load(s.read(config + "config.yaml", ""))
    for k, v in values.items():
        _, marker, rel = v.partition("/.runtime/" + bench + "/")
        require(marker, "Unrecognized LIBERO config")
        values[k] = str(under(root, R + bench + "/" + rel))
    under(root, config + "config.yaml").write_text(json.dumps(values, indent=2))
    for prefix in [R + "overlay/", config + "libero/", T + "inference/"]:
        for path in s.paths(prefix):
            require(under(root, path).exists(), "Broken overlay " + path)
    print(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--bench", choices=["base", "plus"], default="base")
    p.add_argument(
        "--mode", choices=["snapshot", "clone", "history"], default="snapshot"
    )
    a = p.parse_args()
    materialize(Store(), a.bench, a.mode)
