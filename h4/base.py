"""Content signatures for model files and visible inputs."""

import gzip, hashlib, json
from pathlib import Path

WEIGHT = "c780a898ed82bf9d2f65305b4d42efb8853d3ce846a3feb3bd6f69913e746234"
CONFIG = "49d32f1941ca354e1f8475b9a38f7f91f9f9bc355d2d6ae1c98e458d5fb4f16c"
TOKENIZER = "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98"


def sha(p):
    with open(p, "rb") as fp:
        a = hashlib.sha256()
        for b in iter(lambda: fp.read(1024 * 1024), b""):
            a.update(b)
        return a.hexdigest()


def wire(x):
    return json.dumps(
        x, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(x):
    return hashlib.sha256(wire(x)).hexdigest()


def data(f):
    f = Path(f)
    if f.suffix == ".gz":
        return json.loads(gzip.decompress(f.read_bytes()))
    return json.loads(f.read_bytes())


def fingerprint(f, expected):
    if sha(f) != expected:
        raise ValueError("Changed input " + str(f))
    return expected
