"""Held-out test set of a data folder: Data/<case>/test.txt + Data/<case>/test<N>.png.

test.txt holds one `<N>.<sheet count>` per line (e.g. `1.181` = test1.png has 181 sheets). The set is used only
when the file lists exactly the test<N>.png images that exist in the folder; otherwise it is ignored (with a reason).
Test images are never used for training, ROI selection or ranking trials: after a candidate has been kept
(ranked by the training-image LOIO score), the model fitted on ALL training images predicts them once.
The score is the same as the research track's: exact hit rate (hits/total) and MAE are both reported.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from escount.research.evaluate import LABEL_COLUMNS, exact_hit, wilson_interval

TEST_FILE = "test.txt"
LINE_RE = re.compile(r"^\s*(\d+)\s*[.:,=]\s*(\d+)\s*$")
CASE_SUFFIX = "__test"            # feature-cache folder of the test images: <cache_root>/<case>__test


def read_test_set(case_dir):
    """-> ([(path, {"count", "group"})], None) for a usable test set, else ([], reason). reason None = no test.txt."""
    case_dir = Path(case_dir)
    txt = case_dir / TEST_FILE
    if not txt.is_file():
        return [], None
    labels = {}
    for number, line in enumerate(txt.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        match = LINE_RE.match(line)
        if not match:
            return [], f"{txt.name} line {number} is not '<N>.<count>': {line!r}"
        if match.group(1) in labels:
            return [], f"{txt.name} lists test{match.group(1)} twice"
        labels[match.group(1)] = int(match.group(2))
    images = {m.group(1): p for p in case_dir.glob("test*.png") if (m := re.fullmatch(r"test(\d+)\.png", p.name))}
    if not labels or set(labels) != set(images):
        return [], (f"{txt.name} lists test{sorted(labels, key=int)} but the folder has test{sorted(images, key=int)}"
                    " (they must match one to one)")
    return [(images[key], {"count": labels[key], "group": 1}) for key in sorted(labels, key=int)], None


def build_test_table(case, grid, data_root, profiles_root, cache_root, workers=None, log=print):
    """Feature rows of the test images for the trial geometry `grid` (cached like the training rows), or None."""
    from escount.features.cache import prepare
    from escount.variants import base_case

    images, reason = read_test_set(Path(data_root) / base_case(case))
    if not images:
        if reason:
            log(f"[{case}] test set ignored: {reason}")
        return None
    path, _ = prepare(case, data_root, profiles_root, cache_root, workers, grid, images=images, suffix=CASE_SUFFIX)
    return pd.read_parquet(path)


def evaluate_test(procedure, table):
    """Predict the test images with a procedure already fitted on all training rows.
    -> dict {hits, total, hit_rate, wilson95, mae, within_1_rate, per_image DataFrame} or None (no test rows)."""
    if table is None or table.empty:
        return None
    rows = table.drop(columns=[c for c in LABEL_COLUMNS if c in table.columns])
    predicted = procedure.predict(rows)
    per_image = table.groupby("image_id", sort=True).agg(case=("case", "first"), image=("image", "first"),
                                                         gt=("gt", "first")).reset_index()
    per_image["prediction"] = per_image["image_id"].map(lambda key: float(predicted.get(key, np.nan)))
    per_image["rounded"] = np.rint(per_image["prediction"])
    per_image["hit"] = exact_hit(per_image["prediction"], per_image["gt"])
    per_image["scheme"] = "TEST"
    per_image["fold"] = "test"
    errors = (per_image["prediction"] - per_image["gt"]).abs()
    hits, total = int(per_image["hit"].sum()), len(per_image)
    return {"hits": hits, "total": total, "hit_rate": hits / total, "wilson95": list(wilson_interval(hits, total)),
            "mae": float(np.nanmean(errors)) if errors.notna().any() else float("nan"),
            "within_1_rate": float(np.nanmean(errors <= 1.0)) if errors.notna().any() else float("nan"),
            "per_image": per_image}


def summarize_test(result):
    """JSON-serialisable part of evaluate_test() (best_params.json 'test')."""
    if result is None:
        return None
    return {key: value for key, value in result.items() if key != "per_image"} | {
        "images": [{"image": r.image, "case": r.case, "GT": int(r.gt), "prediction": r.prediction, "hit": bool(r.hit)}
                   for r in result["per_image"].itertuples()]}


def candidate_final(case, make_procedure, table, grid, data_root, profiles_root, research_root, workers=None,
                    log=print):
    """For the research tracks: fit `make_procedure()` on all training rows of `table`.
    -> {"test": evaluate_test() result or None (no usable test set), "selected_rois": [...] or None}. Never raises."""
    from escount.features.extract import config_hash

    out = {"test": None, "selected_rois": None}
    try:
        final = make_procedure().fit(table)
    except Exception as error:
        log(f"[{case}] final fit failed: {error}")
        return out
    try:
        from escount.research.daemon import ResearchProcedure

        out["selected_rois"] = ResearchProcedure.selected_rois(final, table)      # same unit bookkeeping in every track
    except Exception:
        pass
    try:
        rows = build_test_table(case, grid, data_root, profiles_root, Path(research_root) / "features" /
                                config_hash(grid.to_dict())[:16], workers, log)
        out["test"] = evaluate_test(final, rows) if rows is not None else None
        if out["test"] is not None:
            result = out["test"]
            log(f"[{case}] TEST {result['hits']}/{result['total']} exact hits, MAE {result['mae']:.2f} "
                f"(held-out test images, not used for ranking)")
    except Exception as error:
        log(f"[{case}] test set not evaluated: {error}")
    return out

HISTORY_NAME = "test_history.tsv"        # one row per kept candidate: how the test images scored at that trial
HISTORY_COLUMNS = ["trial", "hits", "total", "hit_rate", "mae", "timestamp"]


def append_test_history(folder, trial, result):
    """Append the test score of the candidate kept at `trial` to <folder>/test_history.tsv (no-op without a test set)."""
    if result is None:
        return
    from datetime import datetime

    path = Path(folder) / HISTORY_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.is_file()
    with path.open("a", encoding="utf-8", newline="") as handle:
        if new:
            handle.write("\t".join(HISTORY_COLUMNS) + "\n")
        handle.write("\t".join(str(v) for v in (trial, result["hits"], result["total"], f"{result['hit_rate']:.4f}",
                                                  f"{result['mae']:.4f}", datetime.now().isoformat(timespec="seconds"))) + "\n")


def read_test_history(folder):
    path = Path(folder) / HISTORY_NAME
    return pd.read_csv(path, sep="\t") if path.is_file() else pd.DataFrame(columns=HISTORY_COLUMNS)
