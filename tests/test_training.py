"""Offline checks for G training. No checkpoint or fitting required."""

from pathlib import Path
import tempfile
import unittest
import numpy as np

from training import trees
from training.__main__ import load


class TrainingTests(unittest.TestCase):
    def test_title_partitions(self):
        sigs = set()
        for lo, hi, count, expected in [
            (
                0,
                1800,
                54545,
                "3ed341da7ec988117b27fd7845bc1720bf714a502f1b52566b33c708551a8417",
            ),
            (
                1800,
                2100,
                9164,
                "d722882d504dae7cbb0460475b6bd83d0a404ef33614c0f4b6579726ebc9f0e1",
            ),
        ]:
            rows = [trees.pool(i) for i in range(lo, hi)]
            self.assertEqual(sum(len(z[0]) for z in rows), count)
            signatures = [z[-1] for z in rows]
            self.assertEqual(trees.digest(signatures), expected)
            sigs.update(signatures)
        self.assertEqual(len(sigs), 2100)

    def test_masks_and_weights(self):
        r = dict(
            src="new",
            base=0,
            y=np.array(
                [[0.9, 1, 0, -1, -1, -1, 1, 1, 10], [0.9, 1, 1, -1, -1, -1, 0, 1, 10]]
            ),
        )
        t, w = trees.target(r)
        self.assertGreater(t[0], t[1])
        self.assertGreater(w, 0)
        a, b = trees.fragment_weights([2, 1], [0, 1, 0], [0, 0, 1])
        np.testing.assert_allclose(a, [1.65 * 1.14 / np.sqrt(2), 1.14 / np.sqrt(2)])
        np.testing.assert_allclose(b, np.array([1.45, 1.45, 1]) / np.sqrt(3))

    def test_reject_non_training_data(self):
        with tempfile.TemporaryDirectory() as d:
            np.savez(Path(d) / "unit.npz", split="test", y=[0])
            with self.assertRaises(ValueError):
                load(Path(d), "unit")

    def test_auxiliary_gradients(self):
        import torch
        from training.encoder import prepare, encode
        from training.loss import training_loss, Compare
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(
            str(Path(__file__).resolve().parents[1] / "models/tokenizer.json")
        )
        batch = [
            dict(
                group="g",
                split="fit",
                actions=[
                    dict(ids=[0], texts=["Item number six"]),
                    dict(ids=[1], texts=["Review pending"]),
                ],
                labels=[[1, 1, 0, 1, 0, 1, 0], [0, 1, 0, 0, 0, 0, 0]],
                public_input=dict(
                    public=["Which item?", "", ""],
                    deny=[],
                    contract="",
                    records=["Item number six", "Review pending"],
                    headers=["A", "B"],
                ),
            )
        ]
        x, ix = encode(prepare(batch, tok), "cpu")
        self.assertEqual(ix.tolist(), [[0, 0, 1]])

        class SyntheticFeatures:
            def __init__(self):
                self.pair = Compare()

            def __call__(self, x, aux):
                out = (
                    torch.zeros(1, 2),
                    torch.zeros(1, 2, 6),
                    torch.zeros(1, 2),
                    torch.zeros(0),
                    torch.zeros(1, 2),
                )
                context = (
                    torch.zeros(1, 2, 256),
                    torch.zeros(1, 2, 1, 768),
                    torch.zeros(1, 5, 3, 768),
                    torch.zeros(1024, 768),
                )
                return out, None, context

        model = SyntheticFeatures()
        value = training_loss(model, x, ix)
        self.assertTrue(torch.isfinite(value).all())
        value.mean().backward()
        for head in [model.pair.cover, model.pair.need, model.pair.delta]:
            self.assertTrue(torch.isfinite(head.weight.grad).all())


if __name__ == "__main__":
    unittest.main()
