"""Encode the public input and its legal proposals in one forward pass."""

import re
from pathlib import Path
import numpy as np
import torch
from .base import digest
from .source import FIELDS
from .backbone.checkpoint import Selector as Network
from .backbone.batch import combine
from .backbone.model import transfer
from .backbone.unified import inference
from .backbone.decision import probabilities, utility
from .backbone.proposals import permitted


def pack_public(c, actions, tok):
    from .backbone.features import pack

    r = pack(c, actions, tok)
    # The optional public list of names is recognized by its numbered key = value format.
    # It is an input channel of the frozen neural encoder, not a change of selector or threshold.
    vals = [re.fullmatch(r"\s*\d+\s*=\s*(\S.*?)\s*", s) for s in c["public"][2].splitlines()]
    names = [m[1] for m in vals] if all(vals) else []
    r["svc"] = [tuple(tok.encode(t, add_special_tokens=False).ids) for t in names]
    r["policy"] = [int(x in c["deny"]) for x in names]
    r["service"] = bool(names)
    if names:
        ids = [{i for i in s if i > 1035} for s in r["svc"]]
        feat = np.zeros((r["v"], len(ids), 3), np.float32)
        for j, t in enumerate(r["seq"][3:]):
            a = {i for i in t if i > 1035}
            for k, b in enumerate(ids):
                n = len(a & b)
                feat[j, k] = [n / max(1, len(b)), n / max(1, len(a)), float(bool(n))]
        r["match"] = feat
    return r


class FrozenEncoder:
    def __init__(self, folder, device):
        self.net = Network(Path(folder), device=device)
        self.dev = device

    def __call__(self, c):
        assert set(c) <= set(FIELDS)
        with torch.inference_mode():
            pool, audit = self.net.propose(c)
            assert all(permitted(c, a) for a in pool)
            if not c["records"]:
                assert len(pool) == 1 and not pool[0]["ids"]
                return dict(
                    sig=digest(c),
                    menu=[([], [])],
                    emb=np.zeros((3, 768), np.float16),
                    logits=np.zeros((1, 6), np.float32),
                    score=np.zeros(1, np.float64),
                    ctx=np.zeros((1, 256), np.float16),
                    directory=False,
                )
            row = pack_public(c, pool, self.net.tok)
            row["real"] = len(pool)
            x = inference(transfer(combine([row]), self.dev))
            hidden = {}

            def hook(m, args):
                hidden.setdefault("mat", []).append(args[0].detach())

            def head(m, args, outs):
                hidden.setdefault("head", []).append(args[0].detach())

            net = self.net.network
            # Capture document and set embeddings during the same forward pass.
            with (
                net.core.eq.register_forward_pre_hook(hook),
                net.core.doc.register_forward_pre_hook(hook),
                net.core.heads.register_forward_hook(head),
            ):
                out, _, _ = net(x, aux=False)
            logits = out[1][0].float().cpu().numpy()
            assert np.isfinite(logits).all() and len(logits) == len(pool)
            p = probabilities(logits)
            score = utility(p, bool(row["service"]), self.net.w)
            mat = hidden["head"][0][0].float().cpu().numpy()
            assert mat.shape == (len(pool), 256)
            task, docs = hidden["mat"][:2]
            emb = torch.cat((task[0], docs[0, : len(c["records"]), :768]), 0).float().cpu().numpy()
            assert emb.shape == (3 + len(c["records"]), 768) and np.isfinite(emb).all()
            return dict(
                sig=digest(c),
                menu=[(a["ids"], a["spans"]) for a in pool],
                emb=emb.astype("<f2"),
                logits=logits.astype("<f4"),
                score=score.astype("<f8"),
                ctx=mat.astype("<f2"),
                directory=bool(row["service"]),
            )
