import sys
import os

sys.path.insert(0, os.environ["AO_ROOT"])
from models.rlinf_operator.runtime import *

torch.manual_seed(42)
k = sys.argv[1]
net = load(k)
data = json.loads((R / "manifests/rlinf_operator_dataset.json").read_text())
assert hashlib.sha256((D / "panel.npz").read_bytes()).hexdigest() == data["sha256"]
images = np.load(D / "panel.npz")["rgb"]
out = D / "features" / k
out.mkdir(parents=True, exist_ok=True)
cache = {}


def capture(mod, args, output):
    cache["h"] = args[0][:, -57:-1].clone()
    cache["raw"] = output[:, -57:-1].clone()


net.language_model.lm_head.register_forward_hook(capture)


@torch.inference_mode()
def forward(i, n, sample):
    raw, results = native(
        net, images[i : i + n], [r["text"] for r in data["records"][i : i + n]], sample
    )
    a = results["forward_inputs"]
    h = cache["h"]
    z = cache["raw"]
    v = z[:, :, 31744:32000].float()
    ids = a["action_tokens"].reshape(n, 56)
    assert h.shape == (n, 56, 4096) and z.shape == (n, 56, 32064)
    if not sample:
        assert torch.equal(ids, v.argmax(-1) + 31744)
    y = decode(net, ids.cpu().numpy()).reshape(n, 8, 7)
    pred = raw.numpy().copy()
    pred[..., 6] = -np.sign(2 * pred[..., 6] - 1)
    np.testing.assert_allclose(pred, commands(net, y), atol=1e-8)
    lp = (
        (v / (1.6 if sample else 1.0))
        .log_softmax(-1)
        .gather(-1, (ids - 31744).unsqueeze(-1))
        .squeeze(-1)
    )
    assert torch.allclose(lp, results["prev_logprobs"].reshape(n, 56), atol=2e-5)
    return dict(
        h=h.cpu(),
        raw=z.cpu(),
        valid=v.cpu(),
        centered=(v - v.mean(-1, keepdim=True)).cpu(),
        prob=v.softmax(-1).cpu(),
        ids=ids.cpu(),
        commands=torch.tensor(pred),
        prompt=a["input_ids"].cpu(),
        mask=a["attention_mask"].cpu(),
        lp=lp.cpu(),
    )


for sample in [False, True]:
    test = forward(0, 1, sample)
    print("native", sample, test["ids"][0, :7], test["commands"][0, 0], flush=True)
    torch.save(test, out.parent / (k + str(sample) + ".pt"))
begin = time.monotonic()
for i in range(0, len(images), 12):
    p = out / f"{i:04}.pt"
    if p.exists():
        continue
    x = forward(i, 12, False)
    torch.save(x, p.with_suffix(".tmp"))
    p.with_suffix(".tmp").replace(p)
    if i % 120 == 0:
        print("extracted", i + 12, round(time.monotonic() - begin, 2), flush=True)
(out.parent / (k + ".json")).write_text(
    json.dumps(
        dict(
            seconds=time.monotonic() - begin,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            params=sum(x.numel() for x in net.parameters()),
            batches=200,
        )
    )
)
