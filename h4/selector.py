"""Inference for the released H4 selector. Input labels are never consumed."""

from pathlib import Path
import math
from .base import CONFIG, TOKENIZER, WEIGHT, data, digest, fingerprint
from .source import visible, action, identity
from .encoder import FrozenEncoder
from .tree_runtime import Boost
from .pool import calibrations
from .branches import evaluate
from .backbone.proposals import permitted


class Selector:
    def __init__(
        self, directory="models", encoder=None, device="cpu", *, frozen=True, cached=False
    ):
        """Load the official weights by default. Use frozen=False for a local retraining run."""
        if not __debug__:
            raise RuntimeError("Inference requires Python invariant checks. Disable -O.")
        root = Path(directory)
        bundle = Path(encoder) if encoder is not None else root
        if frozen:
            fingerprint(root / "model.json", CONFIG)
            fingerprint(bundle / "tokenizer.json", TOKENIZER)
        info = data(root / "model.json")
        if (
            set(info["files"]) != {"terms.json", "trees.gz", "vocab.json"}
            or info["architecture"] != "learned"
        ):
            raise ValueError("Expected an H4 two-branch model")
        for name, h in info["files"].items():
            fingerprint(root / name, h)
        checkpoint = bundle / "u6.safetensors"
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Missing {checkpoint}. Run python -m h4.download or supply a local checkpoint."
            )
        if frozen and info["backbone"] != WEIGHT:
            raise ValueError("Unexpected backbone")
        if info["backbone"] != data(bundle / "manifest.json")["sha"]:
            raise ValueError("Tree and neural checkpoints do not match")
        self.params = calibrations(bundle, info["backbone"])
        self.vocab = data(root / "vocab.json")
        self.terms = data(root / "terms.json")
        self.tree = {k: Boost(t) for k, t in data(root / "trees.gz").items()}
        if set(self.tree) != {"merit", "rank", "pieces", "unit"}:
            raise ValueError("Incomplete tree bundle")
        self.encoder = None if cached else FrozenEncoder(bundle, device)

    def decide_cached(self, public, z):
        """Apply H4 to a trusted in-memory encoder result with matching visible input."""
        c = visible(public)
        if digest(c) != z["sig"]:
            raise ValueError("Different input for cached activations")
        if len(z["menu"]) == 1:
            chosen = action(c, *z["menu"][0])
            assert not chosen["ids"]
            pair = [chosen, chosen]
            reason = "forced"
            margin = 0.0
        else:
            pair, margin = evaluate(self, c, z)
            if not math.isfinite(margin):
                raise ValueError("Nonfinite merit margin")
            use = int(margin > 0 and permitted(c, pair[1]))
            chosen = pair[use]
            reason = ("rank", "unit")[use]
        if not permitted(c, chosen):
            raise ValueError("Action violates constraints")
        return chosen, dict(
            reason=reason,
            margin=margin,
            branches=[digest(identity(a)) for a in pair],
            span_legal=bool(permitted(c, pair[1])),
        )

    def inspect(self, public):
        """Return the selected action plus routing information without exposing rejected texts."""
        if self.encoder is None:
            raise RuntimeError("Cached mode requires decide_cached")
        c = visible(public)
        return self.decide_cached(c, self.encoder(c))

    def select(self, public):
        """Return the selected source indices, character ranges, and copied text."""
        return self.inspect(public)[0]
