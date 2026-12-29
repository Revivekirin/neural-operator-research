"""Optional TFRecord decoder ported from expert_io. Requires TensorFlow."""

from pathlib import Path
import hashlib
import numpy as np
from nor.common.data import PROJECT, VLA, under
import json


def first_episode(store):
    shard = next(store.paths(PROJECT + "datasets/rlds/"))
    dest = under(store.work, "rlds")
    store.extract([shard], dest)
    episode = next(episodes(dest / shard))
    stats = json.load(
        store.read("libero_operator_analysis/.runtime/hub/dataset_statistics.json", VLA)
    )
    normalized, _ = targets(episode, stats)
    return dict(
        suite=episode["suite"],
        key=episode["key"],
        length=episode["n"],
        shape=list(normalized.shape),
    )


def episodes(path):
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    suite = path.parts[-3].removesuffix("_no_noops")
    for i, record in enumerate(tf.compat.v1.io.tf_record_iterator(str(path))):
        f = tf.train.Example.FromString(record).features.feature

        def get(k):
            x = f["steps/" + k]
            return getattr(x, x.WhichOneof("kind")).value

        def arr(k, d):
            return np.array(get(k), dtype=np.float32).reshape(-1, d)

        action = arr("action", 7)
        state = arr("observation/state", 8)
        q = arr("observation/joint_state", 7)
        lang = get("language_instruction")
        n = len(action)
        im = get("observation/image")
        w = get("observation/wrist_image")
        assert (
            len(im) == len(w) == len(state) == len(q) == len(lang) == n
            and n
            and len(set(lang)) == 1
        )
        assert list(get("is_first")) == [1] + [0] * (n - 1) and list(
            get("is_last")
        ) == [0] * (n - 1) + [1]
        assert list(get("is_terminal")) == [0] * (n - 1) + [1]
        assert np.isfinite(np.c_[action, state, q]).all()
        file = f["episode_metadata/file_path"].bytes_list.value[0].decode()
        uid = hashlib.sha256(
            state.tobytes() + q.tobytes() + action.tobytes()
        ).hexdigest()
        yield dict(
            n=n,
            i=i,
            key=uid,
            suite=suite,
            shard=path.name,
            source=file,
            language=lang[0].decode(),
            reward=float(get("reward")[-1]),
            state=state,
            q=q,
            raw=action,
            img=im,
            wrist=w,
        )


def targets(e, stats):
    a = e["raw"].astype(float)
    s = stats[e["suite"] + "_no_noops"]["action"]
    assert s["mask"] == [True] * 6 + [False]
    lo, hi = map(lambda k: np.array(s[k])[:6], ["q01", "q99"])
    u = a.copy()
    u[:, 6] = 1 - np.clip(a[:, 6], 0, 1)
    u[:, :6] = np.clip(2 * (a[:, :6] - lo) / (hi - lo + 1e-8) - 1, -1, 1)
    decoded = u.copy()
    decoded[:, :6] = 0.5 * (u[:, :6] + 1) * (hi - lo + 1e-8) + lo
    decoded[:, 6] = -np.sign(2 * u[:, 6] - 1)
    np.testing.assert_allclose(decoded[:, :6], np.clip(a[:, :6], lo, hi), atol=2e-7)
    np.testing.assert_array_equal(decoded[:, 6], a[:, 6])
    return u.astype("f"), decoded.astype("f")


def windows(n):
    b = np.arange(0, n, 8)
    j = b[:, None] + np.arange(8)
    return b, np.minimum(j, n - 1), j < n
