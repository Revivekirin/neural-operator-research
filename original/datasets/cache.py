"""Single-split, decision-level dataset. Targets are frozen policy outputs."""

from pathlib import Path
from functools import lru_cache
import csv, torch

root = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=2)
def episode(path):
    return torch.load(root / path, weights_only=True, map_location="cpu")


class ActionDecisions(torch.utils.data.Dataset):
    def __init__(self, split):
        if split not in {"train", "val", "test"}:
            raise ValueError(split)
        with (root / "tables/features.csv").open() as f:
            self.samples = [
                (r["cache"], i)
                for r in csv.DictReader(f)
                if r["split"] == split
                for i in range(int(r["queries"]))
            ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, i = self.samples[index]
        z = episode(path)
        return {
            k: z[k][i]
            for k in [
                "hidden",
                "normalized",
                "proprio",
                "history",
                "boundary",
                "valid",
                "chunk",
                "planned",
            ]
        }
