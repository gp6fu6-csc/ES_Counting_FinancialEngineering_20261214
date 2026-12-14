import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from escount.analysis_curves import boosting_curve, plot_trials, trial_curve
from escount.research.testset import append_test_history, read_test_history


class CurveTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_test_history_is_appended_per_kept_trial(self):
        append_test_history(self.root, 0, {"hits": 1, "total": 4, "hit_rate": 0.25, "mae": 2.0})
        append_test_history(self.root, 3, {"hits": 3, "total": 4, "hit_rate": 0.75, "mae": 0.5})
        append_test_history(self.root, 5, None)                       # no test set: nothing written
        history = read_test_history(self.root)
        self.assertEqual(history["trial"].tolist(), [0, 3])
        self.assertEqual(history["hits"].tolist(), [1, 3])

    def test_trial_curve_falls_back_to_the_final_test_score(self):
        (self.root / "results.tsv").write_text(
            "trial\tcase\tconfig_hash\thit_rate\thits/total\troi_count\tlatency_ms\tstatus\ttimestamp\n"
            "0\tA\th0\t0.1000\t1/10\t3\t1.0\tkeep\tt\n1\tA\th1\t0.5000\t5/10\t3\t1.0\tkeep\tt\n", encoding="utf-8")
        best = self.root / "best_params.json"
        best.write_text(json.dumps({"trial": 1, "test": {"hits": 3, "total": 4, "hit_rate": 0.75, "mae": 0.5}}),
                        encoding="utf-8")
        trials, test = trial_curve(self.root, best)
        self.assertEqual(len(trials), 2)
        self.assertEqual(test["trial"].tolist(), [1])
        png = plot_trials(self.root / "t.png", "A", "default", trials, test)
        self.assertTrue(Path(png).is_file())

    def test_models_without_rounds_get_an_explanation(self):
        model = self.root / "P" / "model"
        model.mkdir(parents=True)
        (model / "manifest.json").write_text(json.dumps({"model_type": "svr"}), encoding="utf-8")
        frame, note = boosting_curve("P", self.root, self.root, self.root / "cache")
        self.assertIsNone(frame)
        self.assertIn("svr", note)


if __name__ == "__main__":
    unittest.main()

class LabelTests(unittest.TestCase):
    def test_full_project_names_are_wrapped_at_underscores(self):
        from escount.research.report import case_label

        self.assertEqual(case_label("Container_02"), "Container_02")
        self.assertEqual(case_label("press-Red-20@n4_r16_w30_container_20", 14),
                         "press-Red-20\n@n4_r16_w30\ncontainer_20")
        self.assertEqual(case_label("20261020_TH01mm_03x_non-press", 16), "20261020_TH01mm\n03x_non-press")
        self.assertNotIn("…", case_label("a" * 8 + "_" + "b" * 8 + "_" + "c" * 8 + "@" + "d" * 40, 13))
