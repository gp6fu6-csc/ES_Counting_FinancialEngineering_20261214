"""Default locations of everything `escount` writes. One output root, every folder overridable.

Output root resolution (first hit wins): `--output-root` (sets ESCOUNT_OUTPUT_ROOT) > env ESCOUNT_OUTPUT_ROOT >
`output_root` in configs/general.json > "Output". Each individual folder option (--profiles-root, --cache-root,
--results-root, --research-root, --candidates-root, --storage, --out, --output ...) still overrides its own default.

    Output/
      <case>/                          project (profiles_root = Output): project.json, model/, runs/ ...
        inference/<[run~]yyyymmdd_HHMMSS>/   `escount infer` results (predictions.csv, <image>/ ...)
        reports/<yyyymmdd_HHMMSS>/           report of this single project
      reports/                         studies over several projects
        research_report/<yyyymmdd_HHMMSS>/   `escount report` (several cases)
        autoresearch/{research,candidates,study*.db}   resumable AutoResearch state (stable folder, not timestamped)
        case_study/                          `escount batch`
      _cache/features/<case>/          feature cache (re-creatable)
      _legacy/es_counting/             output of the legacy V3 commands (legacy-count)
"""
import json
import os
from datetime import datetime
from pathlib import Path

ENV_VAR = "ESCOUNT_OUTPUT_ROOT"
DEFAULT_ROOT = "Output"
CONFIG_PATH = "configs/general.json"
RESERVED = ("reports", "_cache", "_legacy")          # first-level folders of the output root that are not projects
STAMP_FORMAT = "%Y%m%d_%H%M%S"


def output_root(override=None):
    """Output root folder (see module doc for the precedence)."""
    if override:
        return Path(override)
    if os.environ.get(ENV_VAR):
        return Path(os.environ[ENV_VAR])
    try:
        value = json.loads(Path(CONFIG_PATH).read_text(encoding="utf-8")).get("output_root")
    except (OSError, ValueError, AttributeError):
        value = None
    return Path(value or DEFAULT_ROOT)


def _text(path):
    return path.as_posix()


def profiles_root():
    return _text(output_root())


def features_root():
    return _text(output_root() / "_cache" / "features")


def reports_root():
    return output_root() / "reports"


def report_out():
    return _text(reports_root() / "research_report")


def autoresearch_root():
    return reports_root() / "autoresearch"


def research_root():
    return _text(autoresearch_root() / "research")


def candidates_root():
    return _text(autoresearch_root() / "candidates")


def storage(name="study"):
    return f"sqlite:///{_text(autoresearch_root() / (name + '.db'))}"


def case_study_root():
    return _text(reports_root() / "case_study")


def legacy_root():
    return _text(output_root() / "_legacy" / "es_counting")


def stamp(now=None):
    return (now or datetime.now()).strftime(STAMP_FORMAT)


def check_case_name(name):
    """Project folders share the output root with `reports` / `_cache`."""
    if str(name).lower() in RESERVED:
        raise ValueError(f"{name!r} is reserved (output folder); choose another project name")
    return name


def inference_parent(case, profiles=None, results=None):
    """Folder holding the inference results of `case`: <results>/<case> if a results root is given, else
    <profiles>/<case>/inference (default)."""
    if results:
        return Path(results) / case
    return Path(profiles or profiles_root()) / case / "inference"


def new_inference_dir(case, profiles=None, results=None, run=None, now=None):
    """Default output folder of a new inference run. With an explicit results root the folder is the flat legacy
    <results>/<case>[~<run>] (no timestamp); otherwise <profiles>/<case>/inference/[<run>~]<timestamp>."""
    if results:
        return Path(results) / (f"{case}~{run}" if run else case)
    return inference_parent(case, profiles) / ((f"{run}~" if run else "") + stamp(now))


def latest_inference_dir(case, profiles=None, results=None, run=None):
    """Newest inference folder that holds predictions.csv (explicit results root: <results>/<case>[~<run>]).
    `run` selects the folders of that saved training run (<run>~<timestamp>); without it the newest of all."""
    if results:
        return Path(results) / (f"{case}~{run}" if run else case)
    parent = inference_parent(case, profiles)
    done = [p for p in parent.iterdir() if (p / "predictions.csv").is_file()
            and (p.name.startswith(f"{run}~") if run else True)] if parent.is_dir() else []
    return max(done, key=lambda p: p.name.rsplit("~", 1)[-1]) if done else parent / ((f"{run}~" if run else "") + stamp())


def case_report_dir(case, profiles=None):
    """Output folder of the report of one project (timestamped by the report builder)."""
    return _text(Path(profiles or profiles_root()) / case / "reports")
