"""Regression tests of the frozen G outcome tables."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree.ElementTree import fromstring

from analysis import plot, tables


class PublishedTables(unittest.TestCase):
    def test_frozen_tables(self):
        with TemporaryDirectory() as folder:
            tables.build(Path(folder))
            for name in ("main.csv", "main_raw.csv", "ablations.csv", "gate.csv"):
                expected = tables.ROOT / "results" / name
                self.assertEqual((Path(folder) / name).read_bytes(), expected.read_bytes())
        svg = plot.draw()
        fromstring(svg)
        self.assertEqual(svg, (tables.ROOT / "results/comparison.svg").read_text("utf-8"))

    def test_branches(self):
        rows = list(tables.gate())
        self.assertEqual([sum(r[k] for r in rows) for k in
                          ("n", "choice", "blocked", "override", "unique", "equal")],
                         [1820, 1441, 282, 78, 32, 65])
        for row in rows:
            self.assertEqual(row["gap"], row["rank_only"] + row["span_only"] - row["hit"])
            self.assertLessEqual(row["decisive"], row["choice"])
            self.assertEqual(row["n"], sum(row[k] for k in ("choice", "blocked", "unique", "equal")))

    def test_independent_cases(self):
        data = tables.read("holdout_qwen")
        self.assertEqual(len({a["G"]["group"] for cases in data.values() for a in cases.values()}), 238)
        for method, expected in [("G", [4, 9, 3, 29, 29, 57, 49, 40]),
                                 ("qwen", [0, 11, 2, 26, 29, 22, 24, 32])]:
            self.assertEqual([sum(a[method]["strict"] for a in cases.values())
                              for cases in data.values()], expected)

    def test_format_sensitivity(self):
        for raw, expected in [(True, [0, 0]), (False, [146, 146])]:
            data = tables.read("extension_gemma", raw=raw)
            self.assertEqual([sum(a["G"]["strict"] for a in data[p].values())
                              for p in ("MT04_E1", "MT04_E2")], expected)
