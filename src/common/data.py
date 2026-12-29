"""Read Stage 7-B ranges without executing code inside the backup."""

import csv, hashlib, io, json, os, sqlite3, tempfile
from pathlib import Path
import yaml

VLA = "ManiSkill/vla_adaptive_control/"
PROJECT = VLA + "action_operator_research/"
INVENTORY = "954668f58e6cff23f581a26389ebad58c8fe66c650b9b12f399fba1e1b5be21c"


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def under(root, name):
    p = (root / name).resolve()
    require(p.is_relative_to(root), f"Path escapes {root}: {name}")
    return p


def config_path():
    return Path(
        os.environ.get("NOR_CONFIG", "~/.config/neural-operator-research/local.yaml")
    ).expanduser()


class Store:
    def __init__(self, config=None):
        path = Path(config or config_path()).expanduser().resolve()
        c = yaml.safe_load(path.read_text())

        def location(k):
            return (path.parent / Path(c[k]).expanduser()).resolve()

        self.root = location("backup")
        self.work = location("workspace")
        self.restored = location("restored") if c.get("restored") else None
        self.device = c.get("device", "cpu")
        self.seed = int(c.get("seed", 42))
        for other in (self.root, self.restored):
            if other:
                require(
                    not self.work.is_relative_to(other)
                    and not other.is_relative_to(self.work),
                    "Use a separate workspace",
                )
        self.backup = under(self.root, "backup")
        inventory = under(self.backup, "retained_files.csv")
        if not inventory.is_file():
            raise FileNotFoundError(f"Missing Stage 7-B inventory: {inventory}")
        self.work.mkdir(parents=True, exist_ok=True)
        index = under(self.work, INVENTORY + ".sqlite")
        if not index.is_file():
            require(sha(inventory) == INVENTORY, "Stage 7-B inventory hash mismatch")
            with tempfile.TemporaryDirectory(dir=self.work) as tmp:
                t = Path(tmp) / "index"
                db = sqlite3.connect(t)
                db.execute(
                    "CREATE TABLE assets(path TEXT PRIMARY KEY, bundle TEXT, offset INTEGER, size INTEGER, hash TEXT, target TEXT) WITHOUT ROWID"
                )
                with inventory.open(newline="") as f:
                    db.executemany(
                        "INSERT INTO assets VALUES (?,?,?,?,?,?)",
                        (
                            (
                                r["path"],
                                r["bundle"],
                                r["offset"],
                                r["bytes"],
                                r["sha256"],
                                r["target"],
                            )
                            for r in csv.DictReader(f)
                        ),
                    )
                db.commit()
                db.close()
                t.replace(index)
        self.db = sqlite3.connect(index.as_uri() + "?mode=ro", uri=True)

    def paths(self, prefix):
        return (
            r[0]
            for r in self.db.execute(
                "select path from assets where path>=? and path<?",
                (prefix, prefix + "\U0010ffff"),
            )
        )

    def record(self, path):
        row = self.db.execute(
            "select bundle,offset,size,hash,target from assets where path=?", (path,)
        ).fetchone()
        if row is None:
            raise FileNotFoundError(f"Not retained in Stage 7-B: {path}")
        return row

    def stream(self, path, out):
        bundle, offset, n, digest, link = self.record(path)
        require(not link, "Request a regular file instead of a symlink")
        p = under(self.restored, path) if self.restored else None
        if p is not None:
            require(p.stat().st_size == n, f"Wrong size: {path}")
            offset = 0
        else:
            p = under(self.backup, bundle)
        h = hashlib.sha256()
        with p.open("rb") as f:
            f.seek(offset)
            while n:
                block = f.read(min(n, 4194304))
                if not block:
                    raise EOFError(path)
                h.update(block)
                out.write(block)
                n -= len(block)
        require(h.hexdigest() == digest, "SHA-256 mismatch: " + path)

    def read(self, name, root=PROJECT):
        data = io.BytesIO()
        self.stream(root + name, data)
        data.seek(0)
        return data

    def json(self, name):
        return json.load(self.read(name))

    def rows(self, name):
        return list(csv.DictReader(io.TextIOWrapper(self.read(name), encoding="utf-8")))

    def extract(self, paths, root):
        """Materialize only selected inputs in a separate directory. Never overwrite."""
        root = Path(root).resolve()
        require(
            not root.is_relative_to(self.root) and not self.root.is_relative_to(root),
            "Unsafe extraction root",
        )
        links = []
        for name in paths:
            p = under(root, name)
            *_, digest, target = self.record(name)
            if target:
                links.append((name, target))
                continue
            if p.exists():
                require(sha(p) == digest, "Existing file differs: " + name)
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=p.parent) as tmp:
                new = Path(tmp) / "asset"
                with new.open("xb") as f:
                    self.stream(name, f)
                new.replace(p)
        for name, target in links:
            p = under(root, Path(name).parent) / Path(name).name
            t = target.removeprefix("/home/jhkim/guest/")
            resolved = under(root, t if t != target else Path(name).parent / t)
            p.parent.mkdir(parents=True, exist_ok=True)
            if p.is_symlink():
                require(p.resolve() == resolved, "Unexpected symlink")
            else:
                p.symlink_to(os.path.relpath(resolved, p.parent))
