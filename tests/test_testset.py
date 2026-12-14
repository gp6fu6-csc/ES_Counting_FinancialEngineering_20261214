import tempfile
import unittest
from pathlib import Path

import pandas as pd

from escount.research.testset import evaluate_test, read_test_set, summarize_test


class ReadTestSetTests(unittest.TestCase):
    def make(self, txt, pngs):
        folder = Path(self._tmp.name)
        for child in folder.iterdir():
            child.unlink()
        if txt is not None:
            (folder / "test.txt").write_text(txt, encoding="utf-8")
        for name in pngs:
            (folder / name).write_bytes(b"x")
        return folder

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def test_matching_files_are_used(self):
        folder = self.make("1. 195\n2.201\n\n3 . 207\n", ["test1.png", "test2.png", "test3.png", "12.png"])
        images, reason = read_test_set(folder)
        self.assertIsNone(reason)
        self.assertEqual([(p.name, gt["count"]) for p, gt in images], [("test1.png", 195), ("test2.png", 201), ("test3.png", 207)])

    def test_no_test_txt_is_silent(self):
        self.assertEqual(read_test_set(self.make(None, ["test1.png"])), ([], None))

    def test_count_mismatch_is_ignored_with_reason(self):
        images, reason = read_test_set(self.make("1.195\n2.201\n", ["test1.png"]))
        self.assertEqual(images, [])
        self.assertIn("match", reason)
        images, reason = read_test_set(self.make("1.195\n", ["test1.png", "test2.png"]))
        self.assertEqual(images, [])

    def test_bad_line_is_ignored_with_reason(self):
        images, reason = read_test_set(self.make("1.195\nabc\n", ["test1.png"]))
        self.assertEqual(images, [])
        self.assertIn("line 2", reason)


class Fitted:
    def predict(self, rows):
        return pd.Series({"c/test1.png": 10.2, "c/test2.png": 13.0}).reindex(rows["image_id"].unique())


class EvaluateTestTests(unittest.TestCase):
    def test_scores_hits_and_mae(self):
        table = pd.DataFrame({"image_id": ["c/test1.png"] * 2 + ["c/test2.png"] * 2, "case": "c",
                              "image": ["test1.png"] * 2 + ["test2.png"] * 2, "gt": [10, 10, 12, 12], "gt_group": 1})
        result = evaluate_test(Fitted(), table)
        self.assertEqual((result["hits"], result["total"]), (1, 2))
        self.assertAlmostEqual(result["mae"], 0.6)
        self.assertEqual(set(result["per_image"]["scheme"]), {"TEST"})
        self.assertEqual(summarize_test(result)["images"][0]["image"], "test1.png")
        self.assertIsNone(evaluate_test(Fitted(), None))


if __name__ == "__main__":
    unittest.main()
