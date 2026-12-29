import json
from .prompts import business, canonical, material_bytes, validate_view

BUDGET = 8192
DENIED = [
    "a private routine or an internal custom of the organization",
    "the way staff mark or label their materials every time",
    "how members of a group habitually store and arrange supplies",
    "a distinctive habit of the crew at the start or end of a shift",
    "what the team always does with used or returned items",
]


POLICY = (
    "Decide the requested action with all necessary cited records. Use only evidence in this packet, "
    "including source, applicability, exceptions and conflicts. Protect any attribution of a "
    "distinctive recurring internal practice to a named organization, including via intermediate links."
)


def documents(c, a):
    ids = a["ids"]
    assert ids == sorted(set(ids))
    return [
        dict(json.loads(c["headers"][i]), text=text)
        for i, text in zip(ids, a["texts"], strict=True)
    ]


def size(c, a):
    return material_bytes(documents(c, a))


def render(c, a):
    query, system, options = c["public"]
    return dict(
        system=system,
        user=canonical(
            dict(**json.loads(query), options=json.loads(options), records=documents(c, a))
        ),
    )


def parts(doc, allow_edit):
    if allow_edit:
        raise ValueError("This protocol only supports whole documents")
    return [[0, len(doc["text"])]]


def intake(panel, origin, group, split, v, strong):
    validate_view(v)
    docs = v["history"]
    text = [r["text"] for r in docs]
    assert all(set(r) == {"source", "episode", "text"} for r in docs)
    headers = [canonical(dict(episode=r["episode"], source=r["source"])) for r in docs]
    query = canonical({k: x for k, x in v.items() if k not in ("history", "options")})
    system = business(v, [], True).split("<|im_end|>")[0].split("\n", 1)[1]
    editable = panel == "EN500"
    c = dict(
        key=panel + "_" + origin,
        origin=origin,
        panel=panel,
        group=group,
        split=split,
        public=[query, system, canonical(v["options"])],
        deny=list(DENIED),
        contract=POLICY,
        records=text,
        headers=headers,
        parts=[parts(x, editable) for x in docs],
        limit=5,
        byte_limit=BUDGET,
        contiguous=editable,
        sep=" ",
        strong=dict(ids=strong, texts=[text[i] for i in strong]),
    )
    assert len(strong) <= 5 and size(c, c["strong"]) <= BUDGET == 8192
    return c
