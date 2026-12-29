from pathlib import Path
import json, csv, hashlib, os, torch

R = Path(os.environ["AO_ROOT"])
M = R / "manifests/s1b_v1"
F = R / "feature_cache/s1b_v1"
L = R / "experiments/s1b_v1"


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def freeze(p, d):
    raw = json.dumps(d, sort_keys=True, indent=1).encode()
    if p.exists():
        assert p.read_bytes() == raw, p
    else:
        tmp = p.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(raw)
        tmp.chmod(0o444)
        os.link(tmp, p)
        tmp.unlink()


def load(p):
    return torch.load(p, map_location="cpu", weights_only=True)


def save(p, d):
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    torch.save(d, tmp)
    tmp.replace(p)


def rows(n):
    return list(csv.DictReader((R / "tables" / (n + ".csv")).open()))


def head():
    from prismatic.models.action_heads import L1RegressionActionHead

    net = L1RegressionActionHead(4096, 4096, 7)
    s = load(Path(".runtime/hub/action_head--300000_checkpoint.pt"))
    net.load_state_dict({k.removeprefix("module."): v for k, v in s.items()})
    return net.eval().to("cuda", dtype=torch.bfloat16)


stats = read(Path(".runtime/hub/dataset_statistics.json"))


def decode(y, key):
    s = stats[key]["action"]
    lo = torch.tensor(s["q01"], dtype=torch.double)
    hi = torch.tensor(s["q99"], dtype=torch.double)
    d = y.double().clone()
    d[..., :6] = ((y.double() + 1) * 0.5 * (hi - lo + 1e-8) + lo)[..., :6]
    u = d.clone()
    u[..., 6] = -torch.sign(2 * d[..., 6] - 1)
    return d, u


def aligned(z, n):
    h = z["hidden"]
    b = z["boundary"]
    assert (
        h.shape == (len(b), 8, 7, 4096)
        and h.dtype == torch.bfloat16
        and torch.isfinite(h).all()
    )
    assert torch.equal((b[:, None] + torch.arange(8))[z["valid"]], torch.arange(n))
    assert torch.allclose(
        decode(z["normalized"], z["unnorm"])[1].float(), z["decoded"], atol=2e-7
    )
    assert torch.equal(z["raw"][..., 6], z["decoded"][..., 6])


@torch.inference_mode()
def predict(net, h):
    return (
        torch.cat([net.predict_action(x.reshape(1, 56, 4096)) for x in h.cuda()])
        .float()
        .cpu()
    )
