"""One model for discovery, token extraction and independent visible-action scoring."""

import torch
import torch.nn as nn
from .layers import Evidence, Routes, symmetric, mlp
from .bert import Backbone


class Joint(nn.Module):
    def __init__(self, bert):
        super().__init__()
        self.bert = Backbone(bert)
        self.evidence = Evidence()
        self.routes = Routes()
        self.eq = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 768))
        self.doc = nn.Sequential(nn.LayerNorm(768 + 76), nn.Linear(768 + 76, 768))
        self.pair = mlp(24, 128, 128)
        self.cond = mlp(768 * 2 + 128 + 76, 768, 768)
        self.context = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    768, 12, 3072, 0.1, "gelu", batch_first=True, norm_first=True
                )
                for _ in range(2)
            ]
        )
        self.tokenctx = nn.Linear(768 + 384, 192)
        self.word = nn.Linear(768, 192)
        self.extract = mlp(192, 96, 1)
        self.edit = mlp(192, 96, 1)
        self.out = nn.Sequential(nn.LayerNorm(768 * 2 + 128 + 3), mlp(768 * 2 + 128 + 3, 512, 256))
        self.heads = nn.Linear(256, 6)

    def stage(self, ep):
        for k, p in self.bert.params.items():
            high = k.startswith(
                (
                    "encoder__layer__8__",
                    "encoder__layer__9__",
                    "encoder__layer__10__",
                    "encoder__layer__11__",
                    "pooler__",
                )
            )
            p.requires_grad_(ep >= 6 or (ep >= 3 and high))
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def encode(self, x):
        buffers = []
        ids = []
        weight = []
        words = []
        for tok, idx, num in x["chunks"]:
            mask = tok.ne(0)
            out = self.bert(tok, mask)
            h = out.last_hidden_state
            pos = torch.arange(tok.size(1), device=h.device)[None, :]
            size = mask.sum(1, keepdim=True)
            valid = (pos > 0) & (pos < size - 1)
            bands = torch.stack(
                [valid, valid & (pos <= size // 2), valid & (pos > size // 2)], 1
            ).float()
            bands = bands / bands.sum(-1, keepdim=True).clamp_min(1)
            buffers.append(torch.cat([(bands @ h).float(), out.pooler_output.float()[:, None]], 1))
            ids.append(idx)
            weight.append(num)
            words.append(h.flatten(0, 1))
        key = torch.cat(ids)
        w = torch.cat(weight)
        f = torch.cat(buffers)
        n = x["count"]
        w = w / f.new_zeros(n).index_add_(0, key, w)[key]
        mat = f.new_zeros(n, 4, 768).index_add_(0, key, w[:, None, None] * f)
        return mat[x["lookup"]], torch.cat(words)

    def propose(self, x, mat):
        valid = x["mask"]
        n = valid.size(1)
        m = x["route"]
        h = self.evidence
        q = h.ask(mat[:, 0])
        d = h.doc(mat[:, 3 : 3 + n])
        y = h.cross(d.flatten(1, 2), q, q, need_weights=False)[0].view_as(d)
        t = h.cross_norm(y + d).mean(2)
        a = q.mean(1)[:, None].expand_as(t)
        initial = h.norm(t + h.fuse(torch.cat([t, a, t * a, abs(t - a), x["lex"][:, :n, :16]], -1)))
        z = initial
        for layer in h.context:
            z = layer(z, src_key_padding_mask=~valid)
        z = h.post(z)
        emission = h.emit(torch.cat([z, initial], -1))
        r = self.routes
        edge = r.edge(symmetric(z, x["edge"][:, :n, :n, :16]))
        for layer in r.graph:
            z = layer(z, edge, valid)
        z = r.post(z)

        def mean(w, t):
            return (w / w.sum(-1, keepdim=True).clamp_min(1)) @ t

        left = mean(m, z)
        right = mean(valid[:, None].float() * (1 - m), z)
        part = mean(m, torch.cat([r.role(z), emission], -1))
        pairs = (m[:, :, :, None] * m[:, :, None, :]) * (1 - torch.eye(n, device=z.device))
        ee = mean(pairs.flatten(2), torch.cat([edge, r.pair(edge)], -1).flatten(1, 2))
        logit = r.score(
            torch.cat([left, right, part, ee, m.sum(-1, keepdim=True) / 10], -1)
        ).squeeze(-1)
        return logit.float(), z


def transfer(batch, device):
    def t(x):
        return torch.from_numpy(x).to(device, non_blocking=True)

    return {
        k: (
            [tuple(t(z) for z in row) for row in v]
            if k == "chunks"
            else v
            if k == "count"
            else t(v)
        )
        for k, v in batch.items()
    }
