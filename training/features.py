"""Construct training arrays with the same public features as a local Selector."""

import numpy as np
from h4.advantages import contrasts
from h4.backbone.proposals import permitted
from h4.branches import options
from h4.coverage95 import augment
from h4.lexical import clips, editable, text_features, whole_unit
from h4.pool import menu_features
from h4.source import action, identity, visible
from h4.tabular import pieces
from h4.units import goal, tab
from .trees import fragment_weights


def proposals(net, public_input):
    """Return training features before labels. Single-choice menus have no pair."""
    c = visible(public_input)
    z = net.encoder(c)
    if len(z["menu"]) < 2:
        return None
    p = menu_features(c, z, net.params)
    contrast = contrasts(c, z, p, net.params)[0].astype("e")
    rank_x = np.column_stack(
        (p["x"], np.broadcast_to(p["y"], (len(p["x"]), len(p["y"]))), contrast)
    ).astype("f")
    ranks = net.tree["rank"].decision_function(augment(c, z, rank_x))
    f = text_features(c, net.vocab)
    u = net.tree["unit"].predict_proba(tab(c, f, net.vocab, net.terms))
    loc, x = pieces(f, f["lengths"] >= 2)
    clip = np.zeros(len(f["u"]))
    if len(loc):
        clip[loc] = net.tree["pieces"].decision_function(x)
    pair, q = options(c, p, z, ranks, u, clip)
    scores = net.tree["merit"].decision_function(q)
    valid = bool(permitted(c, pair[1]))
    return dict(
        menu=[action(c, *a) for a in z["menu"]],
        rank_x=rank_x,
        pair=pair,
        pair_x=q,
        valid=valid,
        distinct=identity(pair[0]) != identity(pair[1]),
        base=int(valid and scores[1] > scores[0]),
    )


def fragments(net, public_input, reference, *, chain=None, use_teacher=False):
    """Build local (features, labels, weights) arrays from a reference extraction."""
    c = visible(public_input)
    spans = [[[int(l), int(r)] for l, r in ss] for ss in reference["spans"]]
    target = (reference["ids"], spans)
    base = dict(zip(*target, strict=True))
    cls = []
    bits = []
    for i in range(len(c["records"])):
        ss = base.get(i, [])
        cls.append(0 if not ss else 1 if ss == whole_unit(c, i) else 2)
        bits.extend(int(any(u <= l and r <= v for u, v in ss)) for l, r in clips(c, i))
    f = text_features(c, net.vocab)
    x = tab(c, f, net.vocab, net.terms)
    unit = goal(c, target)
    idx, p = pieces(f, np.asarray(cls) == 2)
    y = np.asarray(bits, np.int32)[idx]
    incorrect = None
    if use_teacher:
        incorrect = (
            net.tree["unit"].predict(x) != unit,
            net.tree["pieces"].predict(p) != y if len(idx) else np.zeros(0, bool),
        )
    a, b = fragment_weights(
        unit, y, f["owner"][idx], editable=editable(c), incorrect=incorrect, chain=chain
    )
    return dict(unit=(x, unit, a), pieces=(p, y, b) if len(idx) else None)
