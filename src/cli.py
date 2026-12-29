from pathlib import Path
import argparse, json, tempfile
from nor.common.data import Store, under
from nor.experiments import execute


def main(argv=None):
    p = argparse.ArgumentParser(description="Portable Stage 7-B numerical experiments")
    p.add_argument(
        "command",
        choices="inspect rlds action action-train pod qr adaptive warp integrated forward-train linear arx kernel physics consistency stage6 parity".split(),
    )
    p.add_argument("--config")
    p.add_argument("--device", choices=["cpu", "cuda", "mps"])
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--model", help="Stage 2b name, v1 architecture or physics method")
    p.add_argument("--head", default="pod_B_42", help="Stage 2b run key")
    args = p.parse_args(argv)
    store = Store(args.config)
    base = under(store.work, "runs")
    base.mkdir(exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=args.command + "-", dir=base))
    print("Output", run, flush=True)
    result = execute(store, args, run)
    report = dict(
        arguments=vars(args),
        seed=store.seed,
        device=args.device or store.device,
        result=result,
    )
    text = json.dumps(report, indent=2, allow_nan=False)
    (run / "result.json").write_text(text + "\n")
    print(text)
