import json, hashlib


def wire(x):
    return json.dumps(
        x, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(x):
    return hashlib.sha256(wire(x)).hexdigest()
