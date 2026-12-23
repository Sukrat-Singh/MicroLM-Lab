"""Offline checks. Synthetic rows stay in memory and never enter the reports."""
import math
import runpy
import tempfile
import unittest
from pathlib import Path

analysis = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/analyze.py"))


def fixture():
    rows = []
    for step in range(513):
        common = {"step": step, "train_tokens": step * 2048, "loss": 1.0}
        if step:
            lr = (0.0003 * step / 26 if step <= 26 else
                  0.000165 + 0.000135 * math.cos(math.pi * (step - 26) / 486))
            rows.append(dict(common, kind="train", lr=lr, preclip_grad_norm=1.1,
                             tokens_per_second=512 if step == 1 else 1024))
        if step % 64 == 0:
            rows.append(dict(common, kind="eval", tokens=32768, perplexity=math.e))
    return rows


class AnalysisTests(unittest.TestCase):
    def test_timing_and_clipping(self):
        stats = analysis["summarize"](fixture())
        self.assertEqual(stats["above_clip"], 512)
        self.assertAlmostEqual(stats["targets_s"], 1048576 / (4 + 511 * 2))
        self.assertEqual(stats["after_first_targets_s"], 1024)

    def test_incomplete_or_reordered(self):
        rows = fixture()
        for invalid in (rows[:-1], rows[:50] + rows[51:], rows[::-1]):
            with self.assertRaises(ValueError):
                analysis["summarize"](invalid)

    def test_invalid_metrics(self):
        for i, changes in [(0, {"tokens": 1}), (1, {"loss": math.nan}), (1, {"lr": 0}),
                           (1, {"tokens_per_second": 0}), (2, {"train_tokens": 2048}),
                           (-1, {"perplexity": 1}), (5, {"preclip_grad_norm": math.inf})]:
            rows = fixture()
            rows[i].update(changes)
            with self.assertRaises(ValueError):
                analysis["summarize"](rows)

    def test_missing_or_wrong_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "archive.zip"
            with self.assertRaises(FileNotFoundError):
                analysis["read_run"]("A01", path)
            path.write_bytes(b"unverified archive")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                analysis["read_run"]("A01", path)

    def test_comparison_controls(self):
        self.assertEqual(set(analysis["ARCHIVES"]), {"A01", "B01", "S01", "S02"})
        self.assertEqual(analysis["SCALE"], ("S01", "B01", "S02"))
        baseline = analysis["expected_config"]("B01")
        baseline["model"]["norm"] = "layer"
        self.assertEqual(analysis["expected_config"]("A01"), baseline)


if __name__ == "__main__":
    unittest.main()
