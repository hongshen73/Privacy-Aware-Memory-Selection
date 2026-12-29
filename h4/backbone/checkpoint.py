"""Load a validated safetensors checkpoint and construct the trained neural model."""

import json
from safetensors.torch import load_file
from tokenizers import Tokenizer
from .proposals import Proposals, sha
from .unified import from_state


def read(p):
    return json.loads(p.read_bytes())


def model(path, dev):
    pack = read(path / "manifest.json")
    assert (
        sha(path / "u6.safetensors") == pack["sha"]
        and sha(path / "tokenizer.json") == pack["tokenizer"]
    )
    state = load_file(str(path / "u6.safetensors"))
    cal = state.pop("calibration").numpy()
    assert all(k.startswith("net.") for k in state)
    net = from_state({k[4:]: v for k, v in state.items()}, "joint")
    assert pack["parameters"] == sum(t.numel() for t in net.parameters())
    return net.to(dev), cal


class Selector(Proposals):
    def __init__(self, path, device="cuda"):
        self.network, self.cal = model(path, device)
        self.dev = device
        self.tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.w = self.network.order.coefficients().cpu().numpy()
