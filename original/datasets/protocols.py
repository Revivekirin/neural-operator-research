"""Named protocol views. Expert labels are only available from B."""

import csv
from .cache import ActionDecisions, root
from .expert import ExpertDecisions


class RecordedDecisions(ActionDecisions):
    def __init__(self, protocol, split):
        if (protocol, split) not in {
            ("A", "train"),
            ("A", "val"),
            ("C", "test"),
            ("D", "test"),
        }:
            raise ValueError((protocol, split))
        index = {"A": "A_distillation", "C": "C_nominal", "D": "D_plus"}[protocol]
        with (root / "tables" / (index + ".csv")).open() as f:
            self.samples = [
                (r["cache"], i)
                for r in csv.DictReader(f)
                if r["split"] == split
                for i in range(int(r["queries"]))
            ]


def decisions(protocol, split):
    if protocol == "B":
        return ExpertDecisions(split)
    return RecordedDecisions(protocol, split)
