import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from escount import paths
from escount.cli import _apply_output_root, build_parser


class OutputRootTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self.addCleanup(os.chdir, self.cwd)
        env = {k: v for k, v in os.environ.items() if k != paths.ENV_VAR}
        patcher = mock.patch.dict(os.environ, env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_default_layout(self):
        self.assertEqual(paths.profiles_root(), "Output")
        self.assertEqual(paths.features_root(), "Output/_cache/features")
        self.assertEqual(paths.research_root(), "Output/reports/autoresearch/research")
        self.assertEqual(paths.candidates_root(), "Output/reports/autoresearch/candidates")
        self.assertEqual(paths.storage("study"), "sqlite:///Output/reports/autoresearch/study.db")
        self.assertEqual(paths.report_out(), "Output/reports/research_report")

    def test_precedence_cli_env_config(self):
        Path("configs").mkdir()
        Path("configs/general.json").write_text(json.dumps({"output_root": "FromConfig"}), encoding="utf-8")
        self.assertEqual(paths.profiles_root(), "FromConfig")
        os.environ[paths.ENV_VAR] = "FromEnv"
        self.assertEqual(paths.profiles_root(), "FromEnv")
        self.assertEqual(paths.output_root("FromCli"), Path("FromCli"))

    def test_cli_option_moves_every_default(self):
        _apply_output_root(["--output-root", "Elsewhere", "train", "--project", "A"])
        args = build_parser().parse_args(["train", "--project", "A"])
        self.assertEqual((args.profiles_root, args.cache_root), ("Elsewhere", "Elsewhere/_cache/features"))
        args = build_parser().parse_args(["research", "--trials", "1"])
        self.assertEqual((args.research_root, args.storage),
                         ("Elsewhere/reports/autoresearch/research", "sqlite:///Elsewhere/reports/autoresearch/study.db"))
        args = build_parser().parse_args(["train", "--project", "A", "--profiles-root", "Own"])
        self.assertEqual(args.profiles_root, "Own")                   # a single folder option still wins

    def test_option_after_the_subcommand_is_not_taken(self):
        _apply_output_root(["legacy-count", "--output-root", "Legacy"])
        self.assertNotIn(paths.ENV_VAR, os.environ)

    def test_inference_dirs_are_timestamped_and_found_again(self):
        first = paths.new_inference_dir("A", "Out", now=__import__("datetime").datetime(2026, 1, 2, 3, 4, 5))
        self.assertEqual(first.as_posix(), "Out/A/inference/20260102_030405")
        run = paths.new_inference_dir("A@v", "Out", run="r1", now=__import__("datetime").datetime(2026, 1, 2, 3, 4, 5))
        self.assertEqual(run.as_posix(), "Out/A@v/inference/r1~20260102_030405")
        self.assertEqual(paths.new_inference_dir("A", "Out", "Flat", "r1").as_posix(), "Flat/A~r1")
        for stamp in ("20260101_000000", "20260102_000000"):
            folder = Path("Out/A/inference") / stamp
            folder.mkdir(parents=True)
            (folder / "predictions.csv").write_text("x", encoding="utf-8")
        (Path("Out/A/inference/r1~20260103_000000")).mkdir()
        (Path("Out/A/inference/r1~20260103_000000/predictions.csv")).write_text("x", encoding="utf-8")
        self.assertEqual(paths.latest_inference_dir("A", "Out").name, "r1~20260103_000000")      # newest of all
        self.assertEqual(paths.latest_inference_dir("A", "Out", run="r1").name, "r1~20260103_000000")

    def test_reserved_names_are_refused(self):
        for name in ("reports", "_cache", "_legacy"):
            with self.assertRaises(ValueError):
                paths.check_case_name(name)
        self.assertEqual(paths.check_case_name("press-Red-20"), "press-Red-20")


if __name__ == "__main__":
    unittest.main()
