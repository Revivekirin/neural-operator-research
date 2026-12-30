"""Separate immutable increments for features and the completed research release."""

from pathlib import Path
import sys
import hashlib
import tarfile
import json

D = Path("experiments/rlinf_operator")
part = sys.argv[1]
assert part in ["features", "release"]


def digest(fp):
    h = hashlib.sha256()
    for b in iter(lambda: fp.read(8 << 20), b""):
        h.update(b)
    return h.hexdigest()


def sha(p):
    with p.open("rb") as f:
        return digest(f)


if part == "features":
    files = [D / "panel.npz", *sorted((D / "features").rglob("*.*"))]
    assert len(files) == 407 and len([p for p in files if p.suffix == ".pt"]) == 404
    assert (
        sha(files[0])
        == json.load(open("manifests/rlinf_operator_dataset.json"))["sha256"]
    )
else:
    files = []
    for glob in [
        "models/rlinf_operator/*.py",
        "scripts/rlinf_operator*",
        "configs/rlinf_operator/*",
        "reports/rlinf_operator*.md",
        "tables/rlinf_operator*",
        "manifests/rlinf_operator_dataset.json",
        "tables/expert_episodes.csv",
        "run",
        "scripts/expert_io.py",
        "scripts/s6_glass.py",
        "scripts/s6_registry.py",
        "scripts/s6c_registry.py",
        "models/s2.py",
        "models/token_preserving_operator.py",
        "models/conditioned_operator.py",
        "models/adaptive_operator.py",
    ]:
        files.extend(Path(".").glob(glob))
    for glob in [
        "trained/*.pt",
        "evaluation/*/*/*.npz",
        "logs/*",
        "*.json",
        "features.*sha256",
        "*.bundle",
        ".gitignore",
    ]:
        files.extend(D.glob(glob))
    assert (
        len(list(D.glob("evaluation/*/*/*.npz"))) == 243
        and len(list(D.glob("trained/*.pt"))) == 17
    )
    assert (D / "features.tar.sha256").exists() and (D / "research.bundle").exists()
files = sorted(set(files))
out = D / (part + ".tar")
assert not out.exists()
hashes = {str(p): sha(p) for p in files}
m = D / (part + ".files.sha256")
m.write_text("".join(f"{v}  {k}\n" for k, v in hashes.items()))
hashes[str(m)] = sha(m)
tmp = out.with_suffix(".tmp")
with tarfile.open(tmp, "w") as f:
    for p in hashes:
        f.add(p, recursive=False)
with tarfile.open(tmp) as f:
    for item in f:
        assert digest(f.extractfile(item)) == hashes.pop(item.name)
assert not hashes
tmp.replace(out)
sig = out.with_suffix(".tar.sha256")
sig.write_text(f"{sha(out)}  {out}\n")
print(sig.read_text())
