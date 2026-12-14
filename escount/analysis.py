"""Prediction analysis of the trained data sets (`escount analysis`, web tab "分析").

For the chosen, already trained projects: Training = the production model's `escount infer` result of the training
images (the model has seen them: optimistic), Testing = the held-out test<N>.png images (GT from Data/<case>/test.txt,
see escount.research.testset). Output: <out>/<yyyymmdd_HHMMSS>/{report.html, result.csv, accuracy_*.png}:
accuracy bars Training vs Testing (more than 5 projects: one full figure + split figures), then one row per image
with project, data (Training / Testing), GT, Pred, error and hit. Nothing in Data/ or the models is modified.
"""
import html
import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

from escount import paths
from escount.inference.engine import PREDICTIONS_NAME
from escount.research import figures, testset
import matplotlib
import numpy as np

from escount.research.report import (
    TEST_COLOUR, TRAIN_COLOUR, _img, _table, accuracy_drawer, draw_split, gt_pred_drawer, score_stats, stat_text,
)
from escount.variants import VARIANT_SEP, base_case

TEST_RE = re.compile(r"test(\d+)\.png")
RESULT_COLUMNS = ["專案", "資料", "影像", "GT", "Pred", "誤差", "命中"]


def pct(value):
    return f"{100 * value:.1f}%"


def plot_case_gt_pred(path, case, rows):
    """GT vs Pred of one project: Training (blue) and Testing (orange) in one figure; dashed y = x is an exact hit,
    the band is +-0.5; a cross marks a miss."""
    data = rows.dropna(subset=["Pred"])
    if data.empty:
        return figures.placeholder(path, f"{case}：GT vs Predict", "沒有預測資料")
    low, high = min(data["GT"].min(), data["Pred"].min()) - 2, max(data["GT"].max(), data["Pred"].max()) + 2
    fig, ax = figures.new_figure()
    line = np.array([low, high])
    ax.fill_between(line, line - 0.5, line + 0.5, color="#2ca02c", alpha=0.12, label="±0.5（四捨五入後命中）")
    ax.plot(line, line, "--", color="#444444", linewidth=2, label="完全命中 y = x")
    for split, colour, marker in (("Training", TRAIN_COLOUR, "o"), ("Testing", TEST_COLOUR, "D")):
        every = rows[rows["split"] == split]
        if every.empty:
            continue
        part = every.dropna(subset=["Pred"])
        ok = part["Pred"].round() == part["GT"]
        ax.scatter(part["GT"][ok], part["Pred"][ok], s=150, color=colour, marker=marker, alpha=0.85,
                   label=f"{split}  {int(ok.sum())}/{len(every)}")
        ax.scatter(part["GT"][~ok], part["Pred"][~ok], s=220, color=colour, marker="x", linewidths=3.5)
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("GT（實際片數）")
    ax.set_ylabel("Predict（預測片數）")
    ax.set_title(f"{case}：GT vs Predict　● ◆ 命中　× 未命中", fontsize=22)
    ax.grid(alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    return figures.save(fig, path)


def trained_cases(profiles_root, data_root, variants=False):
    """[{case, has_inference, inference, has_test, test_images}] of every project with a trained model."""
    root = Path(profiles_root)
    found = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []:
        if folder.name in paths.RESERVED or folder.name.startswith("_") or not (folder / "model" / "manifest.json").is_file():
            continue
        if VARIANT_SEP in folder.name and not variants:
            continue
        latest = latest_inference(folder.name, root)
        images, _ = testset.read_test_set(Path(data_root) / base_case(folder.name))
        found.append({"case": folder.name, "has_inference": latest is not None,
                      "inference": latest.name if latest else None, "has_test": bool(images),
                      "test_images": len(images)})
    return found


def latest_inference(case, profiles_root):
    """Newest inference folder of a project (plain or <run>~<timestamp>) that holds predictions.csv, or None."""
    parent = paths.inference_parent(case, profiles_root)
    done = [p for p in parent.iterdir() if (p / PREDICTIONS_NAME).is_file()] if parent.is_dir() else []
    return max(done, key=lambda p: p.name.rsplit("~", 1)[-1]) if done else None


def run_inference(case, profiles_root, data_root):
    """`escount infer` of the whole data folder with the project's current model (new timestamped folder)."""
    from escount.cli import main

    status = main(["infer", "--project", case, "--input", str(Path(data_root) / base_case(case)),
                   "--profiles-root", str(profiles_root)])
    if status:
        raise RuntimeError(f"{case}: escount infer exited with {status}")


def case_results(case, profiles_root, data_root, infer=True, log=print):
    """-> (DataFrame project / split / image / GT / Pred, honest estimate dict or None, inference folder).
    Runs `escount infer` first when there is no result yet (or the test images are missing from it)."""
    test_images, reason = testset.read_test_set(Path(data_root) / base_case(case))
    if reason:
        log(f"[{case}] test set ignored: {reason}")
    labels = {path.name: gt["count"] for path, gt in test_images}
    folder = latest_inference(case, profiles_root)
    needs = folder is None or bool(labels and not set(labels) <= set(pd.read_csv(folder / PREDICTIONS_NAME)["image"].map(
        lambda name: Path(str(name)).name)))
    if needs:
        if not infer:
            raise FileNotFoundError(f"{case}: no inference result (run escount infer or allow automatic inference)")
        log(f"[{case}] running inference ...")
        run_inference(case, profiles_root, data_root)
        folder = latest_inference(case, profiles_root)
    frame = pd.read_csv(folder / PREDICTIONS_NAME)
    frame["name"] = frame["image"].map(lambda value: Path(str(value)).name)
    rows = []
    for item in frame.itertuples():
        match = TEST_RE.fullmatch(item.name)
        if match:
            if item.name not in labels:
                continue                                    # test image without a label: not scored
            split, gt = "Testing", labels[item.name]
        elif pd.notna(item.GT):
            split, gt = "Training", int(item.GT)
        else:
            continue
        rows.append({"project": case, "split": split, "image": item.name, "GT": gt,
                     "Pred": float(item.N_pred) if pd.notna(item.N_pred) else float("nan")})
    result = pd.DataFrame(rows, columns=["project", "split", "image", "GT", "Pred"])
    manifest = json.loads((Path(profiles_root) / case / "model" / "manifest.json").read_text(encoding="utf-8"))
    return result, (manifest.get("selection") or {}).get("deployed"), folder


def _stats(frame, split):
    rows = frame[frame["split"] == split]
    if rows.empty:
        return None
    rows = rows.assign(prediction=rows["Pred"], hit=rows["Pred"].round() == rows["GT"])
    return score_stats(rows)


def build_analysis(cases, profiles_root=None, data_root="Data", out_root=None, infer=True, log=print, labels=None,
                   curves=True, cache_root=None, research_root=None, candidates_root=None):
    """Write the analysis report of `cases`; returns the timestamped output folder.
    `labels` = {"train": text, "test": text} legend texts (default: report.DEFAULT_LABELS).
    `curves`: also draw Training / Testing vs boosting rounds and vs AutoResearch trial for every project."""
    profiles_root = profiles_root or paths.profiles_root()
    out_root = Path(out_root) if out_root else paths.reports_root() / "analysis"
    figures.setup_style()
    created = datetime.now()
    out_dir = out_root / created.strftime(paths.STAMP_FORMAT)
    suffix = 2
    while out_dir.exists():
        out_dir = out_root / f"{created.strftime(paths.STAMP_FORMAT)}_{suffix}"
        suffix += 1
    out_dir.mkdir(parents=True)
    frames, score_rows, summary = [], [], []
    for case in cases:
        frame, deployed, folder = case_results(case, profiles_root, data_root, infer, log)
        frames.append(frame)
        train, test = _stats(frame, "Training"), _stats(frame, "Testing")
        score_rows.append({"case": case, "train": train, "test": test})
        honest = (f"{deployed['hits']}/{deployed['total']} = {pct(deployed['hit_rate'])}" if deployed else "—")
        summary.append({"專案": case, "Training（自我預測）": stat_text(train), "Testing": stat_text(test) if test else "無 test 影像",
                        "誠實估計（select-rois LOIO）": honest, "推論結果": folder.name})
        log(f"[analysis] {case}: training {train and train['hits']}/{train and train['total']}, "
            f"testing {test and test['hits']}/{test and test['total']}")
    detail = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["project", "split", "image", "GT", "Pred"])
    table = pd.DataFrame({"專案": detail["project"], "資料": detail["split"], "影像": detail["image"], "GT": detail["GT"],
                          "Pred": detail["Pred"].round().astype("Int64"),
                          "誤差": (detail["Pred"] - detail["GT"]).round(2),
                          "命中": (detail["Pred"].round() == detail["GT"]).map({True: "✔", False: "✘"})})[RESULT_COLUMNS]
    table.to_csv(out_dir / "result.csv", index=False, encoding="utf-8-sig")
    pngs, simple = [], []
    for name, series, title in (("accuracy_overview.png", ("train", "test"), "各專案命中率：Training vs Testing"),
                                ("accuracy_train.png", ("train",), "各專案 Training 命中率"),
                                ("accuracy_test.png", ("test",), "各專案 Testing 命中率")):
        pngs += draw_split(accuracy_drawer(score_rows, "hit", series, title, labels), out_dir / name,
                           [row["case"] for row in score_rows])
        simple += draw_split(accuracy_drawer(score_rows, "hit", series, title, labels, simple=True),
                             out_dir / name.replace(".png", "_simple.png"), [row["case"] for row in score_rows])
    scatter = []                       # (title, [png]) GT vs Pred of the chosen projects
    folder = out_dir / "gt_vs_pred"
    for split, colour in (("Training", TRAIN_COLOUR), ("Testing", TEST_COLOUR)):
        rows = detail[detail["split"] == split].rename(columns={"Pred": "prediction"})
        rows = rows[["project", "GT", "prediction"]].dropna()
        title = f"全部專案 {split} GT vs Predict"
        target = folder / f"all_{split.lower()}.png"
        if rows.empty:
            scatter.append((title, [figures.placeholder(target, title, "沒有 test 影像" if split == "Testing" else "沒有資料")]))
            continue
        scatter.append((title, draw_split(gt_pred_drawer(rows, title, colour), target,
                                          list(dict.fromkeys(rows["project"])))))
    for case in cases:
        scatter.append((f"{case}：Training + Testing GT vs Predict",
                        [plot_case_gt_pred(folder / f"{case}.png", case, detail[detail["project"] == case])]))
    sections = {}
    if curves:
        from escount.analysis_curves import build_curves

        for case in cases:
            log(f"[analysis] {case}: curves ...")
            sections[case] = build_curves(case, out_dir / "curves", profiles_root, data_root,
                                          cache_root or paths.features_root(), research_root or paths.research_root(),
                                          candidates_root or paths.candidates_root(), log)
    _write_html(out_dir / "report.html", created.isoformat(timespec="seconds"), pd.DataFrame(summary), pngs, table,
                sections, simple, scatter)
    log(f"[analysis] wrote {out_dir.resolve()}")
    return out_dir


def _write_html(path, created, summary, pngs, table, sections=None, simple=(), scatter=()):
    style = ("body{font-family:'Microsoft JhengHei',sans-serif;margin:24px;background:#fafafa;color:#222;font-size:18px}"
             "table{border-collapse:collapse;margin:8px 0 16px;font-size:16px}"
             "th,td{border:1px solid #ccc;padding:4px 10px;text-align:left}th{background:#e8eef6;position:sticky;top:0}"
             "tr.miss td{background:#fdecea}img{max-width:100%;border:1px solid #ddd;background:#fff}figure{margin:12px 0}")
    rows = []
    for record in table.itertuples(index=False):
        cells = "".join(f"<td>{html.escape('' if pd.isna(v) else str(v))}</td>" for v in record)
        rows.append(f'<tr class="{"miss" if record[-1] == "✘" else ""}">{cells}</tr>')
    detail = ("<table><thead><tr>" + "".join(f"<th>{c}</th>" for c in table.columns) + "</tr></thead><tbody>"
              + "".join(rows) + "</tbody></table>") if rows else "<p>(無資料)</p>"
    parts = ["<!DOCTYPE html>", '<html lang="zh-Hant"><head><meta charset="utf-8">', "<title>預測結果分析</title>",
             f"<style>{style}</style></head><body>", "<h1>預測結果分析</h1>", f"<p>產生時間：{html.escape(created)}</p>",
             "<p>Training = 正式推論模型對訓練影像的預測（模型看過這些影像，偏樂觀）；Testing = test.txt 與 testX.png "
             "一對一相符的未參與訓練影像；「誠實估計」= select-rois 的留一影像驗證。命中 = 四捨五入後等於 GT。</p>",
             "<h2>各專案摘要</h2>", _table(summary), "<h2>命中率對比（完整標示：命中數、百分比、95% 信賴區間）</h2>",
             *[_img(p, p.name) for p in pngs], "<h2>命中率對比（簡化版：只標示 Training / Testing）</h2>",
             *[_img(p, p.name) for p in simple], "<h2>GT vs Predict</h2>"]
    for title, images in scatter:
        parts += [f"<h3>{html.escape(title)}</h3>", *[_img(p, p.name) for p in images]]
    for case, items in (sections or {}).items():
        parts.append(f"<h2>{html.escape(case)}：準確度隨訓練進度的變化</h2>")
        for title, images, note in items:
            parts += [f"<h3>{html.escape(title)}</h3>", f"<p>{html.escape(note)}</p>", *[_img(p, p.name) for p in images]]
    parts += ["<h2>逐張結果（紅底 = 未命中）</h2>", detail, "</body></html>"]
    Path(path).write_text("\n".join(parts), encoding="utf-8")
