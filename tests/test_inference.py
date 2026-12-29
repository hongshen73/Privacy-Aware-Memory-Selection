"""Offline tests. Install the model to also run the full neural smoke test."""

import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from h4 import download, visible
from h4.base import CONFIG, TOKENIZER, WEIGHT, data, fingerprint
from h4.source import action

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
BUNDLE = Path(os.environ.get("H4_TEST_ENCODER", MODELS))
CASES = [
    json.loads(line)
    for line in (ROOT / "examples/cases.jsonl").read_text(encoding="utf8").splitlines()
]


class Asset(BytesIO):
    url = "https://example.invalid/asset"


class CheckpointTests(unittest.TestCase):
    def test_tree_and_tokenizer_integrity(self):
        fingerprint(MODELS / "model.json", CONFIG)
        fingerprint(MODELS / "tokenizer.json", TOKENIZER)
        info = data(MODELS / "model.json")
        self.assertEqual(info["backbone"], WEIGHT)
        for name, expected in info["files"].items():
            fingerprint(MODELS / name, expected)
        trees = data(MODELS / "trees.gz")
        self.assertEqual(
            {k: v["n_features"] for k, v in trees.items()},
            {"merit": 331, "pieces": 457, "rank": 698, "unit": 814},
        )

    def test_split_download_and_retry(self):
        raw = bytes(range(33))
        urls = []

        def request(url, timeout):
            urls.append(url)
            index = int(url[-2:]) - 1
            if index == 8 and urls.count(url) == 1:
                return Asset(b"x")
            return Asset(raw[2 * index : 2 * index + 2])

        with (
            TemporaryDirectory() as folder,
            patch.object(download, "urlopen", request),
            patch.object(download.time, "sleep"),
            patch.multiple(
                download, SIZE=len(raw), PART_SIZE=2, WEIGHT=hashlib.sha256(raw).hexdigest()
            ),
        ):
            self.assertEqual(download.install(folder).read_bytes(), raw)
            self.assertEqual(download.install(folder, check=True).read_bytes(), raw)
        self.assertEqual(len(urls), 18)
        self.assertEqual(urls[-1], download.URL + ".part17")

    def test_fail_closed(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(download, "urlopen", return_value=Asset(b"x")),
            patch.object(download, "SIZE", 1),
        ):
            with self.assertRaises(ValueError):
                download.install(folder)
            self.assertEqual(list(Path(folder).iterdir()), [])


class InferenceTests(unittest.TestCase):
    def test_visible_and_copy(self):
        case = dict(CASES[0], gold=["ignored"], panel="ignored", origin="ignored")
        c = visible(case)
        self.assertFalse({"key", "gold", "panel", "origin"} & c.keys())
        self.assertEqual(action(c, [0], [[[0, 3], [37, 43]]])["texts"], ["The […] Room C"])
        with self.assertRaises(ValueError):
            visible(dict(case, history=["not supported"]))

    @unittest.skipUnless((BUNDLE / "u6.safetensors").is_file(), "Install the encoder first")
    def test_frozen_cpu(self):
        import torch
        from h4 import Selector

        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        model = Selector(directory=MODELS, encoder=BUNDLE)
        a, trace = model.inspect(CASES[0])
        self.assertEqual(a, action(CASES[0], [0], [[[0, 44]]]))
        self.assertEqual(trace["reason"], "rank")
        a, trace = model.inspect(CASES[1])
        self.assertEqual(a["ids"], [])
        self.assertEqual(trace["reason"], "forced")


if __name__ == "__main__":
    unittest.main()
