import numpy as np


def intent(x):
    a = x["qs"]
    return np.concatenate(
        [
            x["q"][:6],
            x["q"][-28:],
            np.array([len(row.nonzero()[0]) for row in a]),
            a[:, :5].reshape(-1),
            np.stack([row[max(0, (row != 0).sum() - 1)] for row in a]),
            x["q"][6:-28].reshape(5, -1)[:, :9].reshape(-1),
        ]
    )


def pieces(x, select):
    idx = np.flatnonzero(select[x["owner"]])
    if len(idx) == 0:
        return idx, None
    own = x["owner"][idx]
    u = x["u"]
    cols = np.array(
        [
            0,
            1,
            2,
            3,
            4,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            17,
            18,
            20,
            21,
            22,
            23,
            24,
            25,
            26,
            31,
            32,
            33,
            34,
            36,
            38,
            41,
            59,
            63,
            69,
            71,
            73,
            75,
            79,
            81,
            83,
            91,
            93,
            95,
            99,
            101,
            107,
            113,
        ]
    )
    group = [
        u[idx],
        x["us"][idx, :7],
        x["rs"][own, :2],
        x["rs"][own, 8:13],
        x["r"][own, :26],
        np.broadcast_to(intent(x), (len(idx), len(intent(x)))),
    ]
    for shift in [-3, -2, -1, 1, 2, 3]:
        ok = x["left"][idx] >= -shift if shift < 0 else x["right"][idx] >= shift
        z = np.where(ok, idx + shift, idx)
        group.extend(
            [
                u[z][:, cols if abs(shift) <= 1 else cols[:20]] * ok[:, None],
                x["us"][z, :2] * ok[:, None],
            ]
        )
    return idx, np.column_stack(group).astype(np.float32)
