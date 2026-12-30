"""Isolated historical RLinf token actor using pinned native source."""

import ast
import sys
import os
import types
import importlib.util
import json
import hashlib
import time
from pathlib import Path
from typing import Any, Literal
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

R = Path(os.environ["AO_ROOT"])
D = R / "experiments/rlinf_operator"
L = R.parents[2] / "RLinf/rlinf"


def package(name, path):
    m = types.ModuleType(name)
    m.__path__ = [str(path)]
    sys.modules[name] = m
    return m


def selected(name, path, functions):
    obj = package(name, path.parent)
    obj.__dict__.update(dict(torch=torch, F=F, Any=Any, Literal=Literal))
    tree = ast.parse(path.read_text())
    tree.body = [
        a for a in tree.body if isinstance(a, ast.FunctionDef) and a.name in functions
    ]
    exec(compile(tree, str(path), "exec"), obj.__dict__)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


for name in [
    "prismatic",
    "prismatic.training",
    "prismatic.vla",
    "prismatic.extern",
    "prismatic.extern.hf",
]:
    package(name, D / "oft" / name.replace(".", "/"))
for name in [
    "rlinf",
    "rlinf.models",
    "rlinf.models.embodiment",
    "rlinf.models.embodiment.modules",
    "rlinf.models.embodiment.openvla_oft",
    "rlinf.utils",
]:
    package(name, L.parent / name.replace(".", "/"))
emb = L / "models/embodiment"
selected(
    "rlinf.utils.utils",
    L / "utils/utils.py",
    ["compute_logprobs_from_logits", "compute_entropy_from_logits"],
)
selected(
    "rlinf.models.embodiment.openvla_oft.openvla_utils",
    emb / "openvla_oft/openvla_utils.py",
    ["resolve_unnorm_key"],
)
proc = module("native_processor", emb / "prismatic/processing_prismatic.py")
actor = module("native_actor", emb / "openvla_oft/rlinf/openvla_oft_action_model.py")
KEY = "libero_130_no_noops_trajall"


def load(k):
    path = D / k
    c = actor.OpenVLAOFTConfig.from_pretrained(str(path))
    c.norm_stats = json.loads((path / "dataset_statistics.json").read_text())
    c.unnorm_key = KEY
    c._attn_implementation = "sdpa"
    c.text_config.use_cache = False
    net, info = actor.OpenVLAOFTForRLActionPrediction.from_pretrained(
        str(path),
        config=c,
        torch_dtype=torch.bfloat16,
        action_dim=7,
        num_action_chunks=8,
        add_value_head=False,
        max_prompt_length=128,
        low_cpu_mem_usage=True,
        output_loading_info=True,
    )
    print(
        "loading",
        k,
        {a: len(b) for a, b in info.items()},
        info["unexpected_keys"][:9],
        flush=True,
    )
    assert all(not v for a, v in info.items() if a != "unexpected_keys")
    assert all("value_head" in x for x in info["unexpected_keys"])
    net.vision_backbone.set_num_images_in_input(1)
    im = proc.PrismaticImageProcessor.from_pretrained(str(path))
    tok = AutoTokenizer.from_pretrained(str(path), padding_side="left")
    net.setup_config_and_processor(c, proc.MultiInputPrismaticProcessor(im, tok))
    assert net.vocab_size == tok.vocab_size == 32000 and c.n_action_bins == 256
    print(
        "ready",
        k,
        net.language_model.config._attn_implementation,
        im.tvf_resize_params,
        im.tvf_crop_params,
        flush=True,
    )
    return net.eval().requires_grad_(False).cuda()


def native(net, images, text, sample=False):
    return net.predict_action_batch(
        env_obs=dict(
            main_images=torch.as_tensor(images), task_descriptions=text, states=None
        ),
        do_sample=sample,
        temperature=1.6 if sample else 1.0,
        top_k=-1,
        top_p=1.0,
        calculate_values=False,
    )


def commands(net, y):
    a = net._unnormalize_actions(y.reshape(-1, 7), KEY).reshape(y.shape)
    a[..., 6] = -np.sign(2 * a[..., 6] - 1)
    return a


def decode(net, ids):
    return net.bin_centers[np.clip(31999 - ids, 0, 254)]


from models.rlinf_operator.heads import Compact, sample_logits


@torch.no_grad()
def hidden(net, images, text):
    inputs = net.input_processor(
        text=[
            f"In: What action should the robot take to {t.lower()}?\nOut: "
            for t in text
        ],
        images={
            "images": torch.as_tensor(images, device="cuda")
            .unsqueeze(1)
            .permute(0, 1, 4, 2, 3)
        },
        proprio_states=None,
        padding="max_length",
        max_length=128,
    )
    ids = inputs["input_ids"].cuda()
    mask = inputs["attention_mask"].bool().cuda()
    assert torch.all(ids[:, 0] == 1) and torch.all(ids[:, -1] == 29871)
    ids, mask = net._prepare_input_for_action_prediction(ids, mask)
    mm, mask = net._build_embedding(
        ids, mask, inputs["pixel_values"].cuda().bfloat16().flatten(1, 2)
    )
    assert mm.shape[1] == 440 and not mm[:, -56:].count_nonzero()
    h = net.language_model.model(
        inputs_embeds=mm,
        attention_mask=mask,
        position_ids=mask.cumsum(1) - 1,
        use_cache=False,
        return_dict=True,
    ).last_hidden_state
    return h[:, -57:-1]


def trained(name):
    head = Compact(name)
    ck = torch.load(
        D / "trained" / (name + ".pt"), weights_only=True, map_location="cpu"
    )
    assert ck["parent"] == "a4ea91b3897648f3c1395e5221edb40b8f53d1a4"
    head.load_state_dict(ck["state"])
    return head.cuda().eval().requires_grad_(False)


def deny(*args):
    raise RuntimeError("Unexpected native decoder on replacement path")


@torch.no_grad()
def query(net, head, images, text, sample=False, top_p=1.0):
    if head is None:
        assert top_p == 1.0
        act, r = native(net, images, text, sample)
        a = act.numpy().copy()
        a[..., 6] = -np.sign(2 * a[..., 6] - 1)
        return (
            a,
            r["forward_inputs"]["action_tokens"].cpu().numpy(),
            r["prev_logprobs"].cpu().numpy(),
        )
    h = hidden(net, images, text)
    if head.path == "act":
        assert not sample
        y = head(h).cpu().numpy()
        return commands(net, y), np.empty(0), np.empty(0)
    if head.path == "latent":
        logits = net.language_model.lm_head(head(h, hidden=True).bfloat16())[
            ..., 31744:32000
        ].float()
    else:
        logits = head(h)
    ids, lp = sample_logits(logits, 1.6 if sample else 1.0, sample, top_p)
    assert ids.min() >= 31744 and ids.max() < 32000 and lp.isfinite().all()
    ids = ids.reshape(-1, 8, 7).cpu().numpy()
    return commands(net, decode(net, ids)), ids, lp.cpu().numpy()
