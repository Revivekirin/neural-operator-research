"""Independent audit of actions, exact scene parity, and same-observation comparisons."""

import csv, hashlib, json, os
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1]
L = R.parent / "libero_operator_analysis"
E = R / "experiments" / os.getenv("S3_RUN", "s3")
S = json.loads((L / ".runtime/hub/dataset_statistics.json").read_text())
cases = list(csv.DictReader((R / "tables/C_nominal.csv").open()))


def read(k, r):
    with np.load(E / "episodes" / (k + "__" + r["key"] + ".npz")) as f:
        z = dict(f)
    z["meta"] = json.loads(str(z["meta"]))
    return z


def decode(y, suite):
    st = S[suite + "_no_noops"]["action"]
    lo, hi = np.array(st["q01"]), np.array(st["q99"])
    x = np.where(st["mask"], 0.5 * (y + 1) * (hi - lo + 1e-8) + lo, y)
    u = x.copy()
    u[..., 6] = -np.sign(2 * x[..., 6] - 1)
    return x, u


def verify(z, r, k):
    m = z["meta"]
    n = m["steps"]
    assert m["key"] == r["key"] and m["model"] == k and m["task"] == r["original"]
    assert m["unnorm"] == r["suite"] + "_no_noops" and (
        m["success"] or n == m["horizon"]
    )
    assert z["goal"].shape == (n + 1, len(m["goals"]))
    assert z["grasp"].shape == (n + 1, len(m["objects"]))
    assert z["fingers"].shape == (n + 1, 2)
    achieved = z["goal"].all(axis=1)
    assert not achieved[:-1].any() and achieved[-1] == m["success"]
    for field in ("tcp", "quat", "fingers", "head_ms", "query_ms"):
        assert np.isfinite(z[field]).all(), field
    assert (z["head_ms"] > 0).all() and (z["query_ms"] > 0).all()
    assert z["tcp"].shape == (n + 1, 3) and z["quat"].shape == (n + 1, 4)
    assert (
        z["matched"].shape == (13, (n + 7) // 8, 8, 7)
        and np.isfinite(z["matched"]).all()
    )
    assert z["head_ms"].shape == z["query_ms"].shape == ((n + 7) // 8,)
    np.testing.assert_array_equal(z["boundary"], np.arange(0, n, 8))
    np.testing.assert_array_equal(
        z["matched"][list(z["heads"]).index(k)], z["normalized"]
    )
    x, u = decode(z["normalized"], r["suite"])
    for a, b in (
        (x, z["decoded"]),
        (u, z["planned"]),
        (u.reshape(-1, 7)[:n], z["sent"]),
    ):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-7)
    return float(np.max(abs(u.reshape(-1, 7)[:n] - z["sent"])))


def reference(r):
    z = read("original", r)
    verify(z, r, "original")
    path = L / r["source"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == r["source_sha256"]
    with np.load(path) as old:
        meta = json.loads(str(old["meta"]))
        assert z["meta"]["instruction"] == meta["instruction"]
        np.testing.assert_array_equal(old["initial"], z["initial"])
        np.testing.assert_allclose(old["state"][10], z["post"], atol=1e-9, rtol=0)
        return z, np.array_equal(z["sent"], old["sent"][10:])


if __name__ == "__main__":
    for r in cases:
        z, eq = reference(r)
        assert eq, r["key"]
        print(r["key"], eq, len(z["sent"]), r["steps"])
