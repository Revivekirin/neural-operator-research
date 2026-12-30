"""Isolated single-observation deployment timings and tensor audits."""

import os
import sys
import subprocess
import random
import csv

sys.path.insert(0, os.environ["AO_ROOT"])
from models.rlinf_operator.runtime import *
from prismatic.vla.action_tokenizer import ActionTokenizer

torch.manual_seed(42)
random.seed(42)
im = np.load(D / "panel.npz")["rgb"][:1]
text = [
    json.load(open(R / "manifests/rlinf_operator_dataset.json"))["records"][0]["text"]
]


def status():
    return subprocess.check_output(
        [
            "nvidia-smi",
            "--id=0",
            "--query-compute-apps=pid,process_name,used_gpu_memory",
            "--format=csv",
        ],
        text=True,
    )


def check_mask(module, args, kwargs):
    m = kwargs["attention_mask"]
    assert m.shape[-2:] == (440, 440)
    assert (m[0, 0, -57:, -57:].triu(1) < -1000).sum() == 57 * 56 // 2
    assert (m[0, 0, -1, -57:] == 0).all()
    assert (m[0, 0, -1, :257] == 0).all()


def time_one_call(net, head, counts):
    total = counts[0]
    torch.cuda.synchronize()
    start = time.perf_counter()
    query(net, head, im, text)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - start) * 1000
    assert counts[0] == total + 1
    return ms


@torch.no_grad()
def measure(key):
    net = load(key)
    total = sum(p.numel() for p in net.parameters())
    proj = net.language_model.lm_head
    native_size = sum(p.numel() for p in proj.parameters())
    check = net.language_model.model.layers[0].self_attn.register_forward_pre_hook(
        check_mask, with_kwargs=True
    )
    x = hidden(net, im, text)
    check.remove()
    recorded = torch.load(
        D / "features" / (key + "False.pt"), map_location="cpu", weights_only=True
    )
    assert torch.equal(x.cpu(), recorded["h"])
    reconstructed = proj(x)
    assert torch.equal(reconstructed.cpu(), recorded["raw"])
    tok = ActionTokenizer(net.input_processor.tokenizer)
    all_ids = np.arange(31744, 32000)
    np.testing.assert_array_equal(
        tok.decode_token_ids_to_actions(all_ids), decode(net, all_ids)
    )
    series = {key: None}
    if key == "sft":
        for p in sorted((D / "trained").glob("*.pt")):
            series[p.stem] = trained(p.stem)
    counts = [0]

    def count(*args):
        counts[0] += 1

    net.language_model.model.register_forward_pre_hook(count)
    times = {k: [] for k in series}
    for i in range(13):
        names = list(series)
        random.shuffle(names)
        for name in names:
            head = series[name]
            ms = time_one_call(net, head, counts)
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            if head is None:
                proj(x)
            elif head.path == "latent":
                proj(head(x, hidden=True).bfloat16())
            else:
                head(x)
            end.record()
            torch.cuda.synchronize()
            if i >= 3:
                times[name].append([ms, start.elapsed_time(end)])
    rows = []
    for name, head in series.items():
        par = sum(p.numel() for p in head.parameters()) if head is not None else 0
        values = np.array(times[name])
        stats = json.load(open(D / f"features/{key}.json"))
        rec = (
            torch.load(
                D / "trained" / (name + ".pt"), weights_only=True, map_location="cpu"
            )["row"]
            if head is not None
            else {}
        )
        rows.append(
            dict(
                model=name,
                source=key,
                head_trainable=par,
                loaded_parameters=total + par,
                active_parameters=total
                + par
                - (native_size if head is not None and head.path != "latent" else 0),
                backbone_calls_per_query=1,
                head_median_ms=np.median(values[:, 1]),
                policy_median_ms=np.median(values[:, 0]),
                policy_p95_ms=np.quantile(values[:, 0], 0.95),
                train_peak_mib=rec.get("peak_mib"),
                train_chunks_s=rec.get("chunks_s"),
                extract_s=stats["seconds"],
                extract_mib=stats["peak_mib"],
            )
        )
    return rows, times


result = {}
rows = []
for key in ["sft", "grpo"]:
    initial = status()
    tmp, samples = measure(key)
    rows.extend(tmp)
    result[key] = dict(initial=initial, final=status(), samples=samples)
    torch.cuda.empty_cache()
(D / "timing.json").write_text(json.dumps(result, indent=2))
p = R / "tables/rlinf_operator_efficiency.csv"
with p.with_suffix(".tmp").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
p.with_suffix(".tmp").replace(p)
print("verified", len(rows))
