import argparse
import tempfile
import unittest
from pathlib import Path

from escount.runs import _apply_template


class TemplateTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.data, self.profiles = self.root / "Data", self.root / "Output"
        for name in ("T", "A", "B"):
            (self.data / name).mkdir(parents=True)
        for name in ("T", "B"):                      # B is already calibrated
            (self.profiles / name).mkdir(parents=True)
            (self.profiles / name / "project.json").write_text("{}", encoding="utf-8")
        self.calls = []

    def args(self):
        return argparse.Namespace(template="T", data_root=str(self.data), profiles_root=str(self.profiles))

    def runner(self, argv, ok=True):
        self.calls.append(argv)
        if ok:
            target = self.profiles / argv[argv.index("--to") + 1]
            target.mkdir(exist_ok=True)
            (target / "project.json").write_text("{}", encoding="utf-8")
        return 0 if ok else 2

    def test_only_uncalibrated_projects_get_the_template(self):
        _apply_template(["T", "A", "B"], self.args(), self.runner)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.calls[0][:5], ["copy-params", "--from", "T", "--to", "A"])
        self.assertTrue((self.profiles / "A" / "project.json").is_file())

    def test_failed_copy_aborts_and_names_the_project(self):
        with self.assertRaises(SystemExit) as error:
            _apply_template(["A"], self.args(), lambda argv: self.runner(argv, ok=False))
        self.assertIn("['A']", str(error.exception))

    def test_template_must_be_calibrated(self):
        (self.profiles / "T" / "project.json").unlink()
        with self.assertRaises(SystemExit):
            _apply_template(["A"], self.args(), self.runner)
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
