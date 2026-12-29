"""Verify physical reference and decoded t=0 boundaries against held-out telemetry."""

from s46b_common import *
from s46b_eval import write
import concurrent.futures


def test_source(sid):
    result = []
    with np.load(D / f"reference_{sid}.npz") as sim:
        for i, r in enumerate(rows):
            if r["source"] != str(sid):
                continue
            p = R / r["file"]
            with np.load(p) as z:
                init = np.r_[
                    z["qpos"][0, :9],
                    z["qvel"][0, :9],
                    z["tcp"][0],
                    z["orientation"][0].ravel(),
                    z["twist"][0],
                ]
                np.testing.assert_array_equal(X[i, :36], init)
                for k in (
                    "qpos",
                    "qvel",
                    "orientation",
                    "tcp",
                    "twist",
                    "ctrl",
                    "osc_torque",
                ):
                    np.testing.assert_array_equal(z[k][::5], sim[p.stem + "_" + k])
                result.append(
                    dict(
                        row=i,
                        source=sid,
                        protocol=r["protocol"],
                        hz=r["hz"],
                        seconds=r["duration_s"],
                        max_error=0,
                        ms=float(sim[p.stem + "_ms"]),
                    )
                )
    assert len(result) == 144
    return result


if __name__ == "__main__":
    with concurrent.futures.ProcessPoolExecutor(5) as pool:
        results = sum(pool.map(test_source, [8, 9, 14, 15, 26, 27, 34, 35]), [])
    write(R / "tables/stage46b_reference.csv", results)
