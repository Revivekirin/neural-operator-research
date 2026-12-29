"""Checked array and episode access. Torch is optional for NumPy-only inspection."""

import numpy as np
from nor.common.data import PROJECT, VLA, require


def arrays(store, name):
    with np.load(store.read(name), allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def weights(store, name):
    import torch

    return torch.load(store.read(name), map_location="cpu", weights_only=True)


def execution(store, version):
    stage, n, t, d = {
        "v1": ("45", 480, 8, 16),
        "v2": ("46b", 4992, 160, 7),
        "confirmation": ("46c/confirm", 288, 160, 7),
    }[version]
    base = "diagnostics/stage" + stage + "/"
    z = arrays(store, base + "data.npz")
    rows = store.json(base + "rows.json")
    if version == "v1":
        np.testing.assert_array_equal(
            z["pairs"], [i for i, r in enumerate(rows) if r["family"] == "late"]
        )
        require(len(rows) == 432 and len(z["pairs"]) == 48, "v1 rows and probes")
    else:
        require(len(rows) == n, version + " rows")
    for key, shape in [("X", (n, 51)), ("U", (n, t, d)), ("Y", (n, t, 23))]:
        require(
            z[key].shape == shape and np.isfinite(z[key]).all(), version + " " + key
        )
    if version != "v1":
        require(
            z["L"].shape == z["H"].shape == (n,)
            and np.isin(z["L"], [40, 80, 160]).all()
            and (z["H"] > 0).all(),
            "length or period",
        )
        z["valid"] = np.arange(t) < z["L"][:, None]
    return z, rows


def chunks(store, split, teacher=False):
    """Base, nonoverlapping expert episodes, in manifest order."""
    import torch

    require(
        split in ("train_nonoverlap", "validation", "expert_test"), "Unsupported split"
    )
    manifest = store.json("manifests/s1b_v1/" + split + ".json")
    require(manifest["version"] == "s1b_v1", "Unexpected feature version")
    count = 0
    for row in manifest["episodes"]:
        ep = weights(store, row["path"])
        n = int(row["chunks"])
        m = ep["valid"].bool()
        require(
            ep["key"] == row["key"] and ep["split"] == row["split"], "Episode mismatch"
        )
        require(
            m.shape == (n, 8) and m[:, 0].all() and (m[:, 1:] <= m[:, :-1]).all(),
            "Non-prefix mask",
        )
        require(
            ep["hidden"].shape == (n, 8, 7, 4096)
            and ep["hidden"].dtype == torch.bfloat16,
            "Expected ordered BF16 hidden states",
        )
        target = ep
        if teacher:
            target = weights(store, row["oft"])
            require(target["key"] == ep["key"], "Teacher mismatch")
        y = target["normalized"].float()
        require(
            y.shape == (n, 8, 7) and torch.isfinite(y).all(),
            "Invalid normalized targets",
        )
        yield ep["hidden"], y, m
        count += n
    require(count == int(manifest["chunks"]), "Wrong release length")


def selected(store, indices):
    import torch

    idx = torch.as_tensor(indices, dtype=torch.long)
    require(idx.ndim == 1 and len(idx) > 0 and idx.min() >= 0, "Invalid sample IDs")
    out = torch.empty(len(idx), 8, 7, 4096, dtype=torch.bfloat16)
    base = 0
    for x, _, _ in chunks(store, "validation"):
        mask = (idx >= base) & (idx < base + len(x))
        out[mask] = x[idx[mask] - base]
        base += len(x)
        if base > idx.max():
            return out
    raise IndexError("Sample ID outside validation release")


def targets(store, split, teacher=False):
    import torch

    pairs = [(y.clone(), m.clone()) for _, y, m in chunks(store, split, teacher)]
    return tuple(torch.cat(items) for items in zip(*pairs))


def inspect(store):
    out = {}
    for v in ("v1", "v2", "confirmation"):
        z, _ = execution(store, v)
        out[v] = {k: list(z[k].shape) for k in ("X", "U", "Y")}
    for p in [
        "datasets/execution_operator/task0/approach.npz",
        "datasets/execution_operator_v2/s00/approach.npz",
    ]:
        sample = arrays(store, p)
        require(
            {"integration", "clock", "gripper"} <= sample.keys(),
            "Missing simulator fields",
        )
    for p in (
        "datasets/rlds/",
        "feature_cache/",
        "experiments/s6/episodes/",
        "experiments/s6c/episodes/",
        "diagnostics/stage46c/confirm/pred/",
        "checkpoints/",
    ):
        out[p] = sum(1 for _ in store.paths(PROJECT + p))
    require(out["datasets/rlds/"] == 96, "Missing RLDS shards")
    out["geometry"] = sum(
        1
        for _ in store.paths(
            VLA + "libero_operator_analysis/.runtime/plus/libero/libero/assets/"
        )
    )
    out["provisional_samples"] = evidence(store)
    out["stage6_panels"] = sorted(
        {
            r["panel"]
            for r in store.rows("research_index/episodes.csv")
            if r["stage"] == "s6"
        }
    )
    return out


STATS = VLA + "libero_operator_analysis/.runtime/hub/dataset_statistics.json"
GEOMETRY = VLA + "libero_operator_analysis/.runtime/plus/libero/libero/assets/"


def examples(store):
    yield STATS
    yield next(store.paths(GEOMETRY))
    for panel in ["nominal", "ood"]:
        yield next(
            p
            for p in store.paths(PROJECT + "experiments/s6c/episodes/")
            if "__" + panel + "_" in p and p.endswith(".npz")
        )


def evidence(store):
    """Check representative geometry and provisional closed-loop records."""
    import json, xml.etree.ElementTree as ET

    _, xml, *records = examples(store)
    require(ET.parse(store.read(xml, "")).getroot().tag == "mujoco", "Geometry schema")
    panels = []
    for p in records:
        with np.load(store.read(p, ""), allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            require(
                data["joint"].shape == (meta["steps"] + 1, 7) and meta["interval"] == 8,
                "Stage 6-C record shape",
            )
            panels.append(meta["panel"])
    require(panels == ["nominal", "ood"], "Unexpected panels")
    return panels


def normalization(store):
    import json
    from nor.loaders.rlds import targets as normalize

    stats = json.load(store.read(STATS, ""))
    row = store.json("manifests/s1b_v1/validation.json")["episodes"][0]
    z = weights(store, row["path"])
    mask = z["valid"].bool()
    ref, decoded = normalize(dict(raw=z["raw"][mask].numpy(), suite=z["suite"]), stats)
    np.testing.assert_allclose(ref, z["normalized"][mask].numpy(), rtol=0, atol=2e-7)
    np.testing.assert_allclose(decoded, z["decoded"][mask].numpy(), rtol=0, atol=2e-7)
    _, teacher, valid = next(chunks(store, "validation", teacher=True))
    require(valid.equal(mask), "Teacher alignment")
    return dict(valid=int(mask.sum()), teacher_shape=list(teacher.shape))
