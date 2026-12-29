"""Extract protocol B full action states. No predicted actions used as labels."""

from expert_io import *
import csv, torch, time, sys, fcntl
from concurrent.futures import ThreadPoolExecutor
from adapters.policy import Policy, ev
from experiments.robot.openvla_utils import normalize_proprio, prepare_images_for_vla
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--rotate", type=int, default=0)
parser.add_argument("--pilot", action="store_true")
parser.add_argument("--batch", default=12, type=int)
parser.add_argument("--split", choices=["all", "train", "val", "test"], default="all")
a = parser.parse_args()
meta = {r["key"]: r for r in csv.DictReader((R / "tables/expert_episodes.csv").open())}
root = R / "feature_cache/expert"


def dest(row):
    return root / row["split"] / (row["key"] + ".pt")


if not a.pilot:
    checks = json.load(open(R / "diagnostics/expert_pilot.json"))
    assert len(checks) == 4 and all(x["head_error"] == 0 for x in checks)
    assert a.batch == checks[0]["batch"]
start = time.monotonic()
p = Policy()
p.head.model._forward_hooks.clear()
v = p.v
print("loaded", time.monotonic() - start)


def images(e, t):
    x = tf.stack([tf.io.decode_jpeg(e[k][t], channels=3) for k in ("img", "wrist")])
    assert x.shape == (2, 256, 256, 3)
    x = tf.image.resize(x, (224, 224), method="lanczos3", antialias=True)
    return tf.cast(tf.clip_by_value(tf.round(x), 0, 255), tf.uint8).numpy()


def prep(e, b):
    prompt = (
        "In: What action should the robot take to " + e["language"].lower() + "?\nOut:"
    )
    frames = [images(e, t) for t in b]
    inp = [
        p.proc(prompt, im)
        for pair in frames
        for im in prepare_images_for_vla(list(pair), p.cfg)
    ]
    pixels = torch.cat([x.pixel_values for x in inp]).reshape(len(b), 12, 224, 224)
    ids = inp[0].input_ids.expand(len(b), -1)
    state = normalize_proprio(e["state"][b], stats[p.cfg.unnorm_key]["proprio"])
    return ids, pixels, state, frames


@torch.inference_mode()
def batch(inputs):
    ids, pixels, state, _ = inputs
    ids = ids.cuda()
    if not torch.all(ids[:, -1] == 29871):
        ids = torch.cat([ids, ids.new_full((len(ids), 1), 29871)], 1)
    prompt = ids.shape[1] - 1
    labels = torch.full_like(ids, -100)
    ids, mask = v._prepare_input_for_action_prediction(ids, torch.ones_like(ids))
    labels = v._prepare_labels_for_action_prediction(labels, ids)
    x = v.get_input_embeddings()(ids)
    x = x * ~v._process_action_masks(labels).unsqueeze(-1)
    patches = v._process_vision_features(pixels.to("cuda", torch.bfloat16))
    patches = v._process_proprio_features(
        patches, torch.Tensor(state).to(patches), p.proj
    )
    x, mask = v._build_multimodal_attention(x, patches, mask)
    index = patches.shape[1] + prompt
    out = v.language_model.model(
        inputs_embeds=x, attention_mask=mask, use_cache=False, return_dict=True
    ).last_hidden_state
    return out[:, index : index + 56].contiguous()


@torch.inference_mode()
def verify(e, inputs, h):
    frame = inputs[3][0]
    obs = dict(full_image=frame[0], wrist_image=frame[1], state=e["state"][0].copy())
    data = []
    handle = p.head.model.register_forward_hook(
        lambda module, args, out: data.append((args[0].clone(), out.clone()))
    )
    ev.get_action(
        p.cfg,
        v,
        obs,
        e["language"],
        processor=p.proc,
        action_head=p.head,
        proprio_projector=p.proj,
    )
    handle.remove()
    hidden, y = data[0]
    pred = p.head.predict_action(hidden.reshape(1, 56, 4096))
    assert torch.equal(pred, y)
    single = batch((inputs[0][:1], inputs[1][:1], inputs[2][:1], None))
    gap = (single - hidden.reshape(1, 56, 4096)).float().abs().max().item()
    bgap = (p.head.predict_action(h)[0] - y[0]).float().abs().max().item()
    cos = torch.nn.functional.cosine_similarity(
        h[0].float().flatten(), hidden.float().flatten(), dim=0
    ).item()
    print("check", e["suite"], gap, bgap, cos)
    assert gap == 0 and cos > 0.99 and bgap < 0.05
    return dict(
        key=e["key"],
        suite=e["suite"],
        head_error=0,
        single_hidden_error=gap,
        batch_action_max=bgap,
        batch_hidden_cos=cos,
        batch=a.batch,
    )


@torch.inference_mode()
def process(e, prepared=None):
    row = meta[e["key"]]
    file = dest(row)
    if file.exists() and not a.pilot:
        return
    p.suite(e["suite"])
    assert p.cfg.unnorm_key == e["suite"] + "_no_noops"
    b, j, mask = windows(e["n"])
    norm, decoded = targets(e)
    rec = None
    hs = []
    ts = time.monotonic()
    for i in range(0, len(b), a.batch):
        inp = prepared[i // a.batch] if prepared else prep(e, b[i : i + a.batch])
        h = batch(inp)
        if a.pilot and i == 0:
            rec = verify(e, inp, h)
        hs.append(h.reshape(-1, 8, 7, 4096).cpu())
    hidden = torch.cat(hs)
    assert torch.isfinite(hidden).all() and len(hidden) == len(b)
    check = v._unnormalize_actions(norm, p.cfg.unnorm_key)
    check[:, 6] = -np.sign(2 * check[:, 6] - 1)
    np.testing.assert_allclose(check, decoded, atol=2e-7)
    item = dict(
        key=e["key"],
        split=row["split"],
        suite=e["suite"],
        language=e["language"],
        unnorm=p.cfg.unnorm_key,
        hidden=hidden,
        boundary=torch.tensor(b),
        proprio=torch.tensor(e["state"][b]),
        q=torch.tensor(e["q"][b]),
        valid=torch.tensor(mask),
        normalized=torch.tensor(norm[j]),
        raw=torch.tensor(e["raw"][j]),
        decoded=torch.tensor(decoded[j]),
    )
    file.parent.mkdir(exist_ok=True, parents=True)
    tmp = file.with_suffix(".tmp")
    torch.save(item, tmp)
    tmp.replace(file)
    print(
        json.dumps(
            dict(
                key=e["key"],
                chunks=len(b),
                seconds=time.monotonic() - ts,
                peak=torch.cuda.max_memory_allocated(),
            )
        ),
        flush=True,
    )
    return rec


results = []
start = time.monotonic()


def precompute(e):
    b = windows(e["n"])[0]
    return [prep(e, b[i : i + a.batch]) for i in range(0, len(b), a.batch)]


paths = shards(a.pilot)
paths = paths[a.rotate :] + paths[: a.rotate]
locks = R / "experiments/locks"
locks.mkdir(exist_ok=True)
pool = ThreadPoolExecutor(1)
for path in paths:
    lock = open(locks / path.name, "a")
    if not a.pilot:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            continue
    needed = {
        k
        for k, row in meta.items()
        if row["shard"] == path.name
        and a.split in ("all", row["split"])
        and not dest(row).exists()
    }
    if not needed and not a.pilot:
        continue
    pending = None
    for e in episodes(path):
        if a.pilot:
            results.append(process(e))
            break
        if e["key"] in needed:
            p.suite(e["suite"])
            fut = pool.submit(precompute, e)
            if pending:
                process(pending[0], pending[1].result())
            pending = (e, fut)
    if pending:
        process(pending[0], pending[1].result())
pool.shutdown()
if a.pilot:
    assert len(results) == 4
    (R / "diagnostics/expert_pilot.json").write_text(json.dumps(results, indent=2))
print("elapsed", time.monotonic() - start)
