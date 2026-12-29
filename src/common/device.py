import random
import numpy as np
from .data import require


def setup(store, requested=None):
    import torch

    device = requested or store.device
    require(device in ("cpu", "cuda", "mps"), "Choose cpu, cuda or mps")
    if device == "cuda":
        require(
            torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
            "CUDA BF16 device required",
        )
    if device == "mps":
        require(torch.backends.mps.is_available(), "MPS unavailable")
    random.seed(store.seed)
    np.random.seed(store.seed)
    torch.manual_seed(store.seed)
    torch.set_num_threads(1)
    return torch.device(device)
