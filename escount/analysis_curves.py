"""Two "accuracy vs progress" curves of a trained project (part of the `escount analysis` report).

1. Boosting rounds (XGBoost / LightGBM only): the production model is refitted with the same settings and its
   Training / Testing score is read after 1 .. n_estimators trees (staged prediction). Training = the model's own
   training images (self-prediction, optimistic), Testing = the held-out test<N>.png images (test.txt).
   Ridge / SVR / baseline have no rounds: the figure explains that instead.
2. AutoResearch trials: Training = LOIO hit rate of every trial (results.tsv), best-so-far line, keep marks; Testing =
   the test score recorded at each kept trial (test_history.tsv; runs from before it existed only have the final one).
Both only read existing results and the feature cache; nothing in Data/ or the models is modified.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from escount.research import figures, testset
from escount.research.daemon import TSV_NAME, read_tsv
from escount.variants import base_case

TRAIN_COLOUR, TEST_COLOUR = "#1f77b4", "#ff7f0e"
TRACK_DIRS = (("default", ""), ("mae", "mae"), ("exact_hit", "exact_hit"), ("ensemble", "ensemble"))


def _scores(series, gt):
    """(hits, total, MAE) of per-image predictions against GT; images without a prediction are misses."""
    pred = series.reindex(gt.index)
    hits = int((np.rint(pred.to_numpy(dtype=float)) == gt.to_numpy(dtype=float)).sum())
    error = (pred - gt).abs()
    return hits, len(gt), float(error.mean()) if error.notna().any() else float("nan")


def boosting_curve(case, profiles_root, data_root, cache_root, steps=16, device="cpu", log=print):
    """-> (DataFrame rounds / train_* / test_*, note). DataFrame is None when there is nothing to draw (note says why)."""
    from escount.features.cache import load_features
    from escount.features.extract import AugmentGrid
    from escount.models.train import ModelProcedure, aggregate, feature_frame

    manifest_path = Path(profiles_root) / case / "model" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    kind = manifest.get("model_type")
    if kind not in ("xgb", "lgbm"):
        return None, f"此專案的最佳模型是 {kind}，沒有逐輪（樹數）的訓練過程，所以沒有輪數曲線。"
    try:
        table = load_features(case, cache_root)
    except FileNotFoundError:
        return None, "找不到特徵快取（需要先執行 prepare），無法重算輪數曲線。"
    scale = bool(manifest.get("scale_normalised"))
    how = manifest.get("aggregation", "median")
    procedure = ModelProcedure(kind, scale, manifest.get("max_rows_per_image", 1000), how, device,
                               manifest.get("params")).fit(table)
    model = procedure.model
    total_rounds = int(model.get_params()["n_estimators"])
    rounds = sorted({int(k) for k in np.linspace(1, total_rounds, steps).round()})
    keys = [roi["key"] for roi in manifest.get("selected_rois") or [] if "key" in roi]
    test_rows = testset.build_test_table(case, AugmentGrid(), data_root, profiles_root, cache_root, None, log)

    def staged(rows):
        if rows is None or rows.empty:
            return None
        gt = rows.groupby("image_id")["gt"].first()
        used = rows[rows["slot_key"].isin(keys)] if keys else rows
        features, period = feature_frame(used, scale), used["period_count"].to_numpy(dtype=float)
        out = []
        for k in rounds:
            delta = model.predict(features, iteration_range=(0, k)) if kind == "xgb" else \
                model.predict(features, num_iteration=k)
            per_row = pd.Series(period + delta, index=used.index)
            series = per_row.groupby(used["image_id"]).agg(lambda v: aggregate(v.to_numpy(), how))
            out.append(_scores(series, gt))
        return out

    train, test = staged(table), staged(test_rows)
    frame = pd.DataFrame({"rounds": rounds,
                          "train_hits": [t[0] for t in train], "train_total": [t[1] for t in train],
                          "train_mae": [t[2] for t in train]})
    if test:
        frame["test_hits"], frame["test_total"], frame["test_mae"] = [t[0] for t in test], [t[1] for t in test], \
            [t[2] for t in test]
    note = ("Training = 模型自己的訓練影像（自我預測，偏樂觀）" + ("；Testing = test 影像" if test else "；沒有 test 影像")
            + f"。正式模型使用 {total_rounds} 棵樹" + ("" if manifest.get("method") == "ml"
                                                   else "（注意：正式推論目前採用 baseline，曲線為同資料的 " + kind + " 模型）") + "。")
    return frame, note


def plot_boosting(path, case, frame, note):
    if frame is None:
        return figures.placeholder(path, f"{case}：Training / Testing vs 訓練輪數", note)
    fig, (top, bottom) = figures.new_figure(2, 1, sharex=True)
    for ax, kind, label in ((top, "hits", "完全命中率 (%)"), (bottom, "mae", "MAE（片）")):
        for prefix, colour, name in (("train", TRAIN_COLOUR, "Training"), ("test", TEST_COLOUR, "Testing")):
            if f"{prefix}_{kind}" not in frame:
                continue
            y = (100 * frame[f"{prefix}_hits"] / frame[f"{prefix}_total"]) if kind == "hits" else frame[f"{prefix}_mae"]
            ax.plot(frame["rounds"], y, marker="o", markersize=9, linewidth=3, color=colour, label=name)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    top.set_ylim(-5, 108)
    bottom.set_xlabel("訓練輪數（樹的數量 n_estimators）")
    top.legend(loc="lower right")
    top.set_title(f"{case}：準確度隨訓練輪數的變化")
    fig.text(0.5, 0.005, note, ha="center", va="bottom", fontsize=15, color="#555555", wrap=True)
    return figures.save(fig, path)


def research_dirs(case, research_root):
    """[(track, folder holding <case>/results.tsv)] for every track that has results for the case's base project."""
    base = base_case(case)
    return [(track, Path(research_root) / sub / base) for track, sub in TRACK_DIRS
            if (Path(research_root) / sub / base / TSV_NAME).is_file()]


def trial_curve(folder, best_path=None):
    """-> (trials DataFrame trial / hit_rate / status, test DataFrame trial / hit_rate / mae / hits / total)."""
    trials = read_tsv(Path(folder) / TSV_NAME)
    trials["hit_rate"] = pd.to_numeric(trials["hit_rate"], errors="coerce")
    test = testset.read_test_history(folder)
    if test.empty and best_path and Path(best_path).is_file():       # runs from before test_history.tsv: final point only
        best = json.loads(Path(best_path).read_text(encoding="utf-8"))
        if best.get("test"):
            t = best["test"]
            test = pd.DataFrame([{"trial": best["trial"], "hits": t["hits"], "total": t["total"],
                                  "hit_rate": t["hit_rate"], "mae": t["mae"]}])
    return trials.dropna(subset=["hit_rate"]), test


def plot_trials(path, case, track, trials, test):
    if trials.empty:
        return figures.placeholder(path, f"{case}：AutoResearch 進度", "尚無完成的 trial")
    fig, ax = figures.new_figure()
    kept = trials["status"] == "keep"
    ax.scatter(trials["trial"], 100 * trials["hit_rate"], s=120, color="#9e9e9e", label="Training（LOIO）每個 trial", zorder=2)
    ax.step(trials["trial"], 100 * trials["hit_rate"].cummax(), where="post", color=TRAIN_COLOUR, linewidth=3,
            label="Training 目前最佳", zorder=3)
    ax.scatter(trials.loc[kept, "trial"], 100 * trials.loc[kept, "hit_rate"], s=320, marker="*", color=TRAIN_COLOUR,
               label="保留為最佳 (keep)", zorder=4)
    if not test.empty:
        ax.plot(test["trial"], 100 * test["hit_rate"], marker="D", markersize=13, linewidth=2.5, linestyle="--",
                color=TEST_COLOUR, label="Testing（保留時的 test 分數）", zorder=5)
    from matplotlib.ticker import MaxNLocator

    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("trial")
    ax.set_ylabel("完全命中率 (%)")
    ax.set_ylim(-5, 108)
    ax.set_title(f"{case}：AutoResearch（{track}）準確度隨 trial 的變化")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    return figures.save(fig, path)


def build_curves(case, out_dir, profiles_root, data_root, cache_root, research_root, candidates_root, log=print):
    """Write the curve figures of `case` into out_dir; -> [(title, [png paths], note)]."""
    out_dir = Path(out_dir)
    sections = []
    try:
        frame, note = boosting_curve(case, profiles_root, data_root, cache_root, log=log)
    except Exception as error:                         # a curve must never break the report
        frame, note = None, f"輪數曲線無法計算：{error}"
        log(f"[{case}] boosting curve failed: {error}")
    path = plot_boosting(out_dir / f"{case}_rounds.png", case, frame, note)
    if frame is not None:
        frame.to_csv(out_dir / f"{case}_rounds.csv", index=False, encoding="utf-8-sig")
    sections.append(("Training / Testing vs 訓練輪數", [path], note))
    found = research_dirs(case, research_root)
    if not found:
        sections.append(("Training / Testing vs AutoResearch trial", [figures.placeholder(
            out_dir / f"{case}_trials.png", f"{case}：AutoResearch 進度",
            "找不到研究紀錄（先執行 escount research）")], "尚未執行 AutoResearch。"))
    for track, folder in found:
        best_path = Path(candidates_root) / dict(TRACK_DIRS)[track] / base_case(case) / "best_params.json"
        trials, test = trial_curve(folder, best_path)
        png = plot_trials(out_dir / f"{case}_trials_{track}.png", case, track, trials, test)
        sections.append((f"Training / Testing vs AutoResearch trial（{track}）", [png],
                         "Training = 每個 trial 的 LOIO；Testing 只在保留為最佳的 trial 計算（不參與挑選）。"))
    return sections
