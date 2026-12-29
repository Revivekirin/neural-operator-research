"""Compare a fresh nominal run against a checksummed prior run, excluding timings."""
import csv
import hashlib
import json

import numpy as np
from s3_verify import E, R


def main():
    prior = R / "experiments/s3"
    assert E != prior
    rows = []
    for line in (prior / "traces.sha256").read_text().splitlines():
        digest, name = line.split()
        path = R / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        with np.load(path) as old, np.load(E / "episodes" / path.name) as new:
            a, b = [json.loads(str(z["meta"])) for z in (old, new)]
            assert (a["model"], a["key"]) == (b["model"], b["key"])
            assert set(old.files) == set(new.files)
            fields = sorted(set(old.files) - {"meta", "query_ms", "head_ms"})
            changes = [key for key in fields if not np.array_equal(old[key], new[key])]
            rows.append(dict(
                model=b["model"], key=b["key"], prior_success=a["success"],
                success=b["success"], same_outcome=a["success"] == b["success"],
                same_commands="sent" not in changes, same_matched="matched" not in changes,
                same_tcp=not {"tcp", "quat"}.intersection(changes),
                changed_arrays="|".join(changes),
            ))
    assert len(rows) == len({(r["model"], r["key"]) for r in rows}) == 260
    with (E / "comparison.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Episodes with changed arrays", sum(bool(r["changed_arrays"]) for r in rows))


if __name__ == "__main__":
    main()
