"""Trainable BERT backbone with window attention and pooling."""

from types import SimpleNamespace
import torch
from torch import nn
import torch.nn.functional as F


def linear(prefix, a, w):
    return F.linear(a, w[prefix + ".weight"], w[prefix + ".bias"])


def ln(prefix, a, w):
    return F.layer_norm(a, (768,), w[prefix + ".weight"], w[prefix + ".bias"], 1e-12)


class Backbone(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.params = nn.ParameterDict(
            {k.replace(".", "__"): nn.Parameter(v) for k, v in w.items()}
        )
        assert len(w) == 199 and sum(v.numel() for v in w.values()) == 109482240

    def forward(self, tokens, attention_mask):
        w = {k.replace("__", "."): v for k, v in self.params.items()}
        b, t = tokens.shape
        assert t <= 512 and tokens.dtype == torch.long
        x = F.embedding(tokens, w["embeddings.word_embeddings.weight"])
        x = x + w["embeddings.token_type_embeddings.weight"][0][None, None]
        x = x + w["embeddings.position_embeddings.weight"][None, :t]
        x = ln("embeddings.LayerNorm", x, w)
        mask = attention_mask.bool()[:, None, None, :]
        for i in range(12):
            root = f"encoder.layer.{i}."
            q, k, v = [
                linear(root + "attention.self." + s, x, w).view(b, t, 12, 64).transpose(1, 2)
                for s in ["query", "key", "value"]
            ]
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
            y = y.transpose(1, 2).reshape(b, t, 768)
            x = ln(
                root + "attention.output.LayerNorm",
                x + linear(root + "attention.output.dense", y, w),
                w,
            )
            z = F.gelu(linear(root + "intermediate.dense", x, w))
            x = ln(root + "output.LayerNorm", x + linear(root + "output.dense", z, w), w)
        return SimpleNamespace(
            last_hidden_state=x, pooler_output=torch.tanh(linear("pooler.dense", x[:, 0], w))
        )
