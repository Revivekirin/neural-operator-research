from b_common import *
from expert_io import episodes, shards, targets, np, tf
from adapters.policy import Policy, ev
from experiments.robot.openvla_utils import normalize_proprio, prepare_images_for_vla
from concurrent.futures import ThreadPoolExecutor
import argparse, time, fcntl, sys

parser = argparse.ArgumentParser()
parser.add_argument("--pilot", action="store_true")
parser.add_argument("--rotate", type=int, default=0)
parser.add_argument("--shard", type=int)
a = parser.parse_args()
a.batch = 12
plan = read(M / "plan.json")
assert plan["index"] == sha(R / "tables/expert_episodes.csv")
groups = plan["episodes"]
p = Policy()
p.head.model._forward_hooks.clear()
v = p.v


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


def prepare(e):
    b = np.array(groups[e["key"]]["starts"])
    return b, [prep(e, b[i : i + 12]) for i in range(0, len(b), 12)]


@torch.inference_mode()
def process(e, prepared):
    k = e["key"]
    m = groups[k]
    b, inputs = prepared
    dest = F / "dense" / (k + ".pt")
    dest.parent.mkdir(exist_ok=True)
    j = b[:, None] + np.arange(8)
    assert b.min() > 0 and j.max() < e["n"] and np.all(b % 8 != 0)
    norm, d = targets(e)
    if not dest.exists():
        h = torch.cat([batch(x).reshape(-1, 8, 7, 4096).cpu() for x in inputs])
        y = predict(p.head, h)
        decoded, cmd = decode(y, p.cfg.unnorm_key)
        z = dict(
            hidden=h,
            key=k,
            task=int(m["task"]),
            suite=e["suite"],
            language=e["language"],
            split="train",
            unnorm=p.cfg.unnorm_key,
            boundary=torch.tensor(b),
            seconds=torch.tensor(j) * 0.05,
            proprio=torch.tensor(e["state"][b]),
            q=torch.tensor(e["q"][b]),
            valid=torch.ones(j.shape, dtype=torch.bool),
            raw=torch.tensor(e["raw"][j]),
            normalized=torch.tensor(norm[j]),
            decoded=torch.tensor(d[j]),
            oft_normalized=y,
            oft_decoded=decoded,
            oft_planned=cmd,
        )
        save(dest, z)
    z = load(dest)
    assert (
        z["hidden"].dtype == torch.bfloat16
        and z["hidden"].shape == (len(b), 8, 7, 4096)
        and z["hidden"].isfinite().all()
    )
    assert z["key"] == k and z["split"] == "train" and z["valid"].all()
    for field, value in dict(
        raw=e["raw"][j],
        normalized=norm[j],
        decoded=d[j],
        boundary=b,
        proprio=e["state"][b],
        q=e["q"][b],
    ).items():
        np.testing.assert_array_equal(z[field].numpy(), value)
    assert torch.equal(predict(p.head, z["hidden"]), z["oft_normalized"])
    assert torch.equal(decode(z["oft_normalized"], z["unnorm"])[1], z["oft_planned"])
    return dict(
        key=k,
        path=str(dest.relative_to(R)),
        chunks=len(b),
        sha256=sha(dest),
        suite=e["suite"],
        task=m["task"],
        split="train",
    )


paths = shards()
assert len(paths) == 96
start = time.time()
source = {
    Path(r["rfilename"]).name: r["lfs"]["sha256"]
    for r in read(R / "manifests/expert/source.json")["siblings"]
    if "lfs" in r
}
pool = ThreadPoolExecutor(1)
for idx in (
    list(range(0, 96, 24))
    if a.pilot
    else [a.shard]
    if a.shard is not None
    else [(a.rotate + i) % 96 for i in range(96)]
):
    path = paths[idx]
    tag = ("probe" if a.pilot else "dense") + f"_{idx:03}"
    output = M / (tag + ".json")
    with (L / f"{idx}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            continue
        if output.exists():
            continue
        t = time.time()
        out = []
        expected = {k for k, m in groups.items() if m["shard"] == path.name}
        assert sha(path) == source[path.name]
        pending = None
        for e in episodes(path):
            if e["key"] not in expected:
                continue
            p.suite(e["suite"])
            fut = pool.submit(prepare, e)
            if pending:
                out.append(process(pending[0], pending[1].result()))
            pending = (e, fut)
            if a.pilot:
                break
        if pending:
            out.append(process(pending[0], pending[1].result()))
        assert len(out) == 1 if a.pilot else {x["key"] for x in out} == expected
        n = sum(x["chunks"] for x in out)
        freeze(
            output,
            dict(
                version="s1b_v1",
                shard=idx,
                plan=sha(M / "plan.json"),
                source=source[path.name],
                episodes=out,
                chunks=n,
            ),
        )
        print(
            json.dumps(
                dict(
                    tag=tag,
                    start=t,
                    end=time.time(),
                    chunks=n,
                    peak=torch.cuda.max_memory_allocated(),
                    gpu=os.environ["GPU"],
                )
            ),
            flush=True,
        )
pool.shutdown()
print("elapsed", time.time() - start)
