"""Protocol B only. All eight targets are future expert actions from one episode."""

import csv
from pathlib import Path
from functools import lru_cache
import torch

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=2)
def load_episode(split, key):
    z = torch.load(
        ROOT / "feature_cache/expert" / split / (key + ".pt"),
        weights_only=True,
        map_location="cpu",
    )
    assert z["split"] == split and z["key"] == key
    return z


class ExpertDecisions(torch.utils.data.Dataset):
    def __init__(self, split, suite=None):
        if split not in ("train", "val", "test"):
            raise ValueError(split)
        self.split = split
        with (ROOT / "tables/expert_episodes.csv").open() as f:
            self.items = [
                (r["key"], i)
                for r in csv.DictReader(f)
                if r["split"] == split and suite in (None, r["suite"])
                for i in range(int(r["chunks"]))
            ]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        k, i = self.items[idx]
        z = load_episode(self.split, k)
        return dict(
            key=k,
            suite=z["suite"],
            language=z["language"],
            **{
                field: z[field][i]
                for field in (
                    "hidden",
                    "valid",
                    "normalized",
                    "raw",
                    "decoded",
                    "q",
                    "proprio",
                    "boundary",
                )
            },
        )
