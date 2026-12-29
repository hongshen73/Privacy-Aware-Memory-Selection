"""Recipient-visible action encoder. The neutral view has no policy or contract channel."""

import torch, torch.nn.functional as F


class ActionView:
    def context_view(self, x, mat, clean=False):
        if clean:
            lex = x["lex"]
            x = dict(
                x,
                lex=torch.cat(
                    [lex[:, :, :24], torch.zeros_like(lex[:, :, 24:72]), lex[:, :, 72:]], -1
                ),
            )
            mat = torch.cat([mat[:, 0:1], torch.zeros_like(mat[:, 1:2]), mat[:, 2:]], 1)
        # Only task and the actual visible strings are gathered. No route, full-record or cross-action states.
        ix = x["take"]
        ok = x["keep"]
        b, a, k = ix.shape
        index = torch.arange(b, device=ix.device)[:, None, None]
        task = self.eq(mat[:, :3].mean(2))
        local = self.doc(torch.cat([mat[:, 3:].mean(2), x["lex"]], -1))
        docs = local[index, ix]
        lex = x["lex"][index, ix]
        edge = self.pair(x["edge"])[index[:, :, :, None], ix[:, :, :, None], ix[:, :, None, :]]
        offdiag = ~torch.eye(k, device=ix.device, dtype=torch.bool)
        pairs = (ok[:, :, :, None] & ok[:, :, None, :] & offdiag).unsqueeze(-1)
        linked = (edge * pairs).sum(3) / pairs.sum(3).clamp_min(1)
        cond = self.cond(
            torch.cat([docs * task[:, None, 0:1], docs * task[:, None, 1:2], linked, lex], -1)
        )
        z = torch.cat([task[:, None].expand(-1, a, -1, -1), docs + cond], 2).flatten(0, 1)
        pad = F.pad(~ok.flatten(0, 1), (3, 0), value=False)
        for layer in self.context:
            z = layer(z, src_key_padding_mask=pad)
        z = z.view(b, a, 3 + k, -1)
        size = ok.sum(-1, keepdim=True).clamp_min(1)
        pooled = (z[:, :, 3:] * ok[..., None]).sum(2) / size
        links = (linked * ok[..., None]).sum(2) / size
        f = self.out(torch.cat([z[:, :, 0], pooled, links, x["meta"]], -1))
        return f, z[:, :, 3:], docs

    def auxiliary(self, x, mat, words):
        route, z = self.propose(x, mat)

        ctx = self.tokenctx(
            torch.cat([mat[:, 1].mean(1)[:, None].expand(-1, z.size(1), -1), z], -1)
        )
        i, j, p, _, _ = x["tokens"].T
        logits = self.extract(F.gelu(self.word(words[p]) + ctx[i, j])).flatten()
        edit = self.edit(ctx).squeeze(-1)
        return route, logits.float(), edit.float()
