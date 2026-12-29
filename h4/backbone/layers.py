"""Neural layers for evidence and subset proposals."""

import math, torch
from torch import nn

D = 384


def mlp(a, b, c, drop=0.12):
    return nn.Sequential(nn.Linear(a, b), nn.GELU(), nn.Dropout(drop), nn.Linear(b, c))


def block():
    return nn.TransformerEncoderLayer(
        D, 6, 4 * D, dropout=0.12, activation="gelu", batch_first=True, norm_first=True
    )


def symmetric(x, lex):
    l = x[:, :, None]
    r = x[:, None, :]
    return torch.cat([l + r, torch.abs(l - r), l * r, lex.to(x.dtype)], -1)


class Evidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.doc = nn.Sequential(nn.Linear(768, D), nn.LayerNorm(D))
        self.ask = nn.Sequential(nn.Linear(768, D), nn.LayerNorm(D))
        self.cross = nn.MultiheadAttention(D, 6, dropout=0.10, batch_first=True)
        self.cross_norm = nn.LayerNorm(D)
        self.fuse = mlp(4 * D + 16, 1024, D)
        self.norm = nn.LayerNorm(D)
        self.context = nn.ModuleList([block(), block()])
        self.post = nn.LayerNorm(D)
        self.emit = mlp(2 * D, 384, 1)


class EdgeLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(D)
        self.norm2 = nn.LayerNorm(D)
        self.qkv = nn.Linear(D, D * 3)
        self.lin = nn.Linear(D, D)
        self.ff = mlp(D, 4 * D, D)
        self.drop = nn.Dropout(0.1)
        self.bias = nn.Linear(64, 6)

    def forward(self, x, edge, valid):
        b, n, _ = x.shape
        q, k, v = (
            self.qkv(self.norm1(x)).reshape(b, n, 3, 6, D // 6).permute(2, 0, 3, 1, 4).unbind(0)
        )
        score = (q @ k.transpose(-2, -1)) / math.sqrt(D // 6) + self.bias(edge).permute(0, 3, 1, 2)
        a = score.masked_fill(~valid[:, None, None], -1e4).softmax(-1)
        y = (a @ v).transpose(1, 2).reshape(b, n, D)
        x = x + self.drop(self.lin(y))
        return x + self.drop(self.ff(self.norm2(x)))


class Routes(nn.Module):
    """Permutation equivariant relational encoder and order-free subset decoder."""

    def __init__(self):
        super().__init__()
        self.edge = mlp(D * 3 + 16, 480, 64)
        self.graph = nn.ModuleList([EdgeLayer(), EdgeLayer()])
        self.post = nn.LayerNorm(D)
        self.pair = mlp(64, 128, 2)
        self.role = mlp(D, 256, 2)
        self.score = mlp(2 * D + 64 + 2 + 2 + 1 + 1, 640, 1, 0.12)
