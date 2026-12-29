#!/usr/bin/env python3
"""Write path configuration outside the snapshot and build a read-only lookup index."""

import argparse, tempfile
from pathlib import Path
import yaml
from nor.common.data import Store, config_path, require

p = argparse.ArgumentParser()
p.add_argument("backup", type=Path)
p.add_argument("--workspace", required=True, type=Path)
p.add_argument("--restored", type=Path)
p.add_argument("--config", type=Path, default=config_path())
p.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
a = p.parse_args()
config = a.config.expanduser().resolve()
settings = {
    k: str(v.expanduser().resolve())
    for k, v in vars(a).items()
    if k in ("backup", "workspace", "restored") and v
}
require(
    not config.is_relative_to(settings["backup"]), "Keep configuration outside backup"
)
if settings.get("restored"):
    require(
        not config.is_relative_to(settings["restored"]),
        "Keep configuration outside restored data",
    )
settings.update(device=a.device, seed=42)
with tempfile.TemporaryDirectory() as d:
    f = Path(d) / "settings.yaml"
    f.write_text(yaml.safe_dump(settings))
    store = Store(f)
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(f.read_text())
print(config, store.db.execute("select count(*) from assets").fetchone()[0], "entries")
