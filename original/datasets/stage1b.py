"""Explicit expert-only releases. The frozen head is a reference, not a label."""

import json
from functools import lru_cache
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ("early", "train10k", "train_nonoverlap", "train30k", "train100k")
SPLITS = {
    **dict.fromkeys(TRAIN, "train"),
    "early_val": "val",
    "validation": "val",
    "expert_test": "test",
}


@lru_cache(maxsize=16)
def _episode(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


class ExpertRelease(torch.utils.data.Dataset):
    def __init__(self, name, *, root=ROOT):
        self.root = Path(root)
        self.split = SPLITS[name]
        self.name = name
        manifest = json.loads(
            (self.root / "manifests/s1b_v1" / (name + ".json")).read_text()
        )
        assert manifest["version"] == "s1b_v1"
        self.samples = []
        for r in manifest["episodes"]:
            assert r["split"] == self.split
            self.samples.extend((r, i, None) for i in range(int(r["chunks"])))
        # Preserve exact prefix order, including the 30k extension in the 100k set.
        if name in ("train30k", "train100k"):
            first = json.loads(
                (self.root / "manifests/s1b_v1/train30k.json").read_text()
            )["extra"]
            for phase in (0, 1):
                for r in manifest["episodes"]:
                    k = r["key"]
                    extra = manifest["extra"][k]
                    group = (
                        first[k]["rows"]
                        if phase == 0
                        else [j for j in extra["rows"] if j not in first[k]["rows"]]
                    )
                    self.samples.extend((r, j, extra["path"]) for j in group)
        assert len(self.samples) == manifest["chunks"]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        row, j, extra = self.samples[i]
        z = _episode(self.root / (extra or row["path"]))
        ref = z if extra else _episode(self.root / row["oft"])
        assert z["key"] == ref["key"] == row["key"] and z["split"] == self.split
        sample = {
            field: z[field][j]
            for field in [
                "hidden",
                "normalized",
                "decoded",
                "raw",
                "valid",
                "boundary",
                "q",
                "proprio",
            ]
        }
        for k in ("normalized", "decoded", "planned"):
            sample["oft_" + k] = ref[("oft_" if extra else "") + k][j]
        sample.update(
            episode_id=z["key"],
            suite=z["suite"],
            task_id=int(row["task"]),
            language=z["language"],
            unnorm=z["unnorm"],
            seconds=ref["seconds"][j],
        )
        return sample
