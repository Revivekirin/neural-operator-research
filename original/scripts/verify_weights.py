from pathlib import Path
import hashlib, json

root = Path("../libero_operator_analysis")
checks = json.loads((root / "manifests/files.json").read_text())
verified = {}
for f, expected in checks.items():
    if f.startswith(".runtime/hub/"):
        with (root / f).open("rb") as stream:
            h = hashlib.sha256()
            for block in iter(lambda: stream.read(4194304), b""):
                h.update(block)
        assert h.hexdigest() == expected, f
        verified[f] = expected
assert len([k for k in verified if k.endswith(".safetensors")]) == 4
Path("manifests/verified_weights.json").write_text(json.dumps(verified, indent=2))
