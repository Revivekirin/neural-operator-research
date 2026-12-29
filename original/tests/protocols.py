import sys, os

sys.path.insert(0, os.environ["AO_ROOT"])
from datasets.protocols import decisions

for p, s, n in [
    ("A", "train", 149),
    ("A", "val", 27),
    ("B", "train", 28012),
    ("B", "val", 3480),
    ("B", "test", 3426),
    ("C", "test", None),
    ("D", "test", None),
]:
    d = decisions(p, s)
    assert n is None or len(d) == n
    assert d[0]["hidden"].shape == (8, 7, 4096)
    print(p, s, len(d))
assert len(decisions("C", "test")) + len(decisions("D", "test")) == 1243
for pair in [("C", "train"), ("D", "val"), ("A", "test"), ("B", "all")]:
    try:
        decisions(*pair)
    except ValueError:
        continue
    raise AssertionError(pair)
