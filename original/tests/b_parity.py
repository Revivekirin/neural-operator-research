"""Cross-check six off-grid decisions through the official OFT forward path."""

from pathlib import Path
import os, sys, json

R = Path(os.environ["AO_ROOT"])
sys.path.insert(0, str(R / "scripts"))
from expert_io import shards, episodes, tf, np
from b_common import M, load, read, torch, decode
from adapters.policy import Policy, ev

p = Policy()
results = []
for sh in (0, 24, 32, 48, 72, 80):
    info = read(M / f"dense_{sh:03}.json")["episodes"][0]
    e = next(x for x in episodes(shards()[sh]) if x["key"] == info["key"])
    z = load(R / info["path"])
    i = int(z["boundary"][0])
    assert i % 8 != 0

    def image(k):
        img = tf.io.decode_jpeg(e[k][i], channels=3)
        pixels = tf.image.resize(img, [224, 224], method="lanczos3", antialias=True)
        return tf.cast(tf.clip_by_value(tf.round(pixels), 0, 255), tf.uint8).numpy()

    obs = dict(
        full_image=image("img"), wrist_image=image("wrist"), state=e["state"][i].copy()
    )
    p.suite(e["suite"])
    with torch.inference_mode():
        h = []
        handle = p.head.model.register_forward_hook(
            lambda mod, inps, out: h.append(inps[0].detach().clone())
        )
        direct = ev.get_action(
            p.cfg,
            p.v,
            obs,
            e["language"],
            processor=p.proc,
            action_head=p.head,
            proprio_projector=p.proj,
        )
        handle.remove()
        y = torch.tensor(p.norm.copy())
        np.testing.assert_allclose(
            np.array(direct), decode(y, z["unnorm"])[0].numpy(), atol=1e-6
        )
        cached = z["hidden"][0].cuda()
        replay = p.head.predict_action(cached.reshape(1, 56, 4096))[0].float().cpu()
        assert torch.equal(replay, z["oft_normalized"][0])
        cos = torch.nn.functional.cosine_similarity(
            h[0].flatten().float(), cached.flatten().float(), dim=0
        ).item()
        err = float((replay - y).abs().max())
        assert cos > 0.99 and err < 0.05
        results.append(
            dict(
                key=e["key"],
                suite=e["suite"],
                time_index=i,
                hidden_cosine=cos,
                single_vs_batched_max=err,
                cached_replay_max=0,
            )
        )
print(results)
(R / "diagnostics/s1b_pilot_parity.json").write_text(json.dumps(results, indent=2))
