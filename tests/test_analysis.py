import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from asgi_client import Client

from escount.analysis import build_analysis, trained_cases
from escount.server.app import ServerConfig, create_app


def make_project(root, case, predictions, test_txt="1. 100\n2. 101\n", tests=("test1.png", "test2.png")):
    data, profiles = root / "Data", root / "Output"
    (data / case).mkdir(parents=True, exist_ok=True)
    for name in tests:
        (data / case / name).write_bytes(b"x")
    if test_txt is not None:
        (data / case / "test.txt").write_text(test_txt, encoding="utf-8")
    model = profiles / case / "model"
    model.mkdir(parents=True)
    (model / "manifest.json").write_text(json.dumps(
        {"selection": {"deployed": {"hits": 5, "total": 6, "hit_rate": 5 / 6, "roi_count": 3}}}), encoding="utf-8")
    folder = profiles / case / "inference" / "20260101_000000"
    folder.mkdir(parents=True)
    pd.DataFrame(predictions, columns=["image", "GT", "N_pred", "hit"]).to_csv(folder / "predictions.csv", index=False)


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        make_project(self.root, "A", [["190.png", 190, 190, True], ["191.png", 191, 192, False],
                                      ["test1.png", None, 100, None], ["test2.png", None, 103, None]])
        make_project(self.root, "B", [["200.png", 200, 200, True]], test_txt=None, tests=())
        (self.root / "Output" / "untrained").mkdir()
        (self.root / "Output" / "A@v").mkdir()

    def test_only_trained_projects_are_listed(self):
        found = {c["case"]: c for c in trained_cases(self.root / "Output", self.root / "Data")}
        self.assertEqual(sorted(found), ["A", "B"])
        self.assertEqual((found["A"]["has_test"], found["A"]["test_images"]), (True, 2))
        self.assertFalse(found["B"]["has_test"])

    def test_report_scores_training_and_testing_separately(self):
        out = build_analysis(["A", "B"], self.root / "Output", self.root / "Data", self.root / "out", infer=False,
                             log=lambda *_: None)
        table = pd.read_csv(out / "result.csv")
        self.assertEqual(list(table.columns), ["專案", "資料", "影像", "GT", "Pred", "誤差", "命中"])
        a = table[table["專案"] == "A"]
        self.assertEqual(sorted(a[a["資料"] == "Testing"]["GT"]), [100, 101])          # GT from test.txt
        self.assertEqual(int((a[a["資料"] == "Testing"]["命中"] == "✔").sum()), 1)
        self.assertEqual(int((a[a["資料"] == "Training"]["命中"] == "✔").sum()), 1)
        self.assertEqual(set(table[table["專案"] == "B"]["資料"]), {"Training"})        # no test set: not scored
        html = (out / "report.html").read_text(encoding="utf-8")
        self.assertIn("5/6", html)
        self.assertIn("data:image/png;base64,", html)
        self.assertTrue((out / "accuracy_overview.png").is_file())
        self.assertTrue((out / "accuracy_overview_simple.png").is_file())        # plain set: no values, no interval
        self.assertIn("簡化版", html)
        self.assertTrue((out / "gt_vs_pred" / "all_training.png").is_file())      # GT vs Pred of every chosen project
        self.assertTrue((out / "gt_vs_pred" / "all_testing.png").is_file())
        self.assertTrue((out / "gt_vs_pred" / "A.png").is_file())
        self.assertIn("GT vs Predict", html)

    def test_missing_inference_without_permission_is_an_error(self):
        import shutil

        shutil.rmtree(self.root / "Output" / "B" / "inference")
        with self.assertRaises(FileNotFoundError):
            build_analysis(["B"], self.root / "Output", self.root / "Data", self.root / "out", infer=False,
                           log=lambda *_: None)

    def test_web_routes(self):
        app = create_app(ServerConfig(profiles_root=str(self.root / "Output"), allowed_roots=(str(self.root / "Data"),),
                                      output_root=str(self.root / "Output"),
                                      features_root=str(self.root / "Output" / "_cache" / "features")))
        client = Client(app)
        cases = client.get("/analysis/cases").json()["cases"]
        self.assertEqual(sorted(c["case"] for c in cases), ["A", "B"])
        self.assertEqual(client.post("/analysis/report", json={"cases": ["untrained"]}).status_code, 404)
        response = client.post("/analysis/report", json={"cases": ["A"], "infer": False})
        self.assertEqual(response.status_code, 200, response.text)
        page = client.get(response.json()["url"])
        self.assertEqual(page.status_code, 200)
        self.assertIn("預測結果分析", page.text)
        self.assertEqual(client.get("/analysis/report/..%2f/report.html").status_code, 404)
        self.assertEqual(client.get("/ui/analysis.html").status_code, 200)


if __name__ == "__main__":
    unittest.main()