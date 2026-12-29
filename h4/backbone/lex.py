import re, math
from functools import lru_cache

STOP = set(
    "a an from in this is are for and of the on with my by their at was or to only without one it that as his your has have you i me our do were who when would been be then each into they so from about if".split()
)


@lru_cache(maxsize=40000)
def signature(t):
    words = re.findall(r"[a-z0-9]+", t.lower())
    raw = set(words)
    core = raw - STOP
    grams = set(zip(words, words[1:]))
    names = set(re.findall(r"\b[A-Z][A-Za-z0-9-]+", t)) - set(w.title() for w in STOP)
    nums = set(re.findall(r"\b\d+\b", t))
    return raw, core, grams, names, nums, len(words)


def lexical(s, t):
    a, b = signature(s), signature(t)
    v = []
    for u, w in zip(a[:5], b[:5]):
        n = len(u & w)
        v.extend(
            [
                n / max(1, math.sqrt(len(u) * len(w))),
                n / max(1, min(len(u), len(w))),
                min(1.0, n / 6),
            ]
        )
    v.append(min(a[5], b[5]) / max(1, max(a[5], b[5])))
    return v
