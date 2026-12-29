"""Dispatch installed numerical experiments. Every run receives its own output directory."""

from nor.evaluation import stage6
from nor.forward_dynamics import classical
from nor.loaders import inspect, normalization
import numpy as np


def execute(store, args, run):
    cmd = args.command
    if cmd == "inspect":
        return inspect(store)
    if cmd == "stage6":
        return stage6(store)
    if cmd in ("linear", "arx"):
        return classical(store, cmd)
    if cmd == "rlds":
        from nor.loaders.rlds import first_episode

        return first_episode(store)
    from nor.common.device import setup
    from nor import (
        action_operator as action,
        forward_dynamics as dyn,
        physics_operator as phys,
    )

    d = setup(store, args.device)
    if cmd == "action":
        pred, metrics = action.replay(store, d, args.head)
        np.save(run / "actions.npy", pred.numpy())
        return metrics
    if cmd == "action-train":
        return action.train(store, d, run, args.model or "step", args.steps)
    if cmd == "pod":
        return action.pod_analysis(store)
    if cmd in ("adaptive", "qr", "warp", "integrated"):
        return action.frames(store, d, cmd)
    if cmd == "forward-train":
        return dyn.train(store, d, run, args.model or "causal", args.steps)
    if cmd == "kernel":
        return phys.kernel(store, d)
    if cmd == "physics":
        return phys.replay(store, d, [args.model or "mech+causal"], run)
    if cmd == "consistency":
        return phys.replay(store, d, ["mech+mlp", "mech+causal"])
    if cmd == "parity":
        results = dict(
            normalization=normalization(store),
            data=inspect(store),
            action=action.replay(store, d)[1],
            pod=action.pod_analysis(store),
            stage6=stage6(store),
            arx=classical(store),
            linear=classical(store, "linear"),
            kernel=phys.kernel(store, d),
        )
        for kind in ("qr", "adaptive", "warp", "integrated"):
            results[kind] = action.frames(store, d, kind)
        results["physics"] = phys.replay(
            store,
            d,
            [
                "mech+mlp",
                "mech+causal",
                "osc+causal",
                "mech+velocity",
                "mech+accel",
                "mech+force",
            ],
        )
        return results
    raise ValueError(cmd)
