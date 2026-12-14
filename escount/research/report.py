"""Research report (`escount report`): short, large-type, readable from a distance.

Writes <out>/<YYYYmmdd_HHMMSS>/ and replaces <out>/latest/ with a copy of it:
  <case>/       for each case (projects + general): parameters.csv (what can be tuned, range, best value, weight),
                best_params.json, results.tsv, per_image.csv, roi_overlay.png, gt_vs_pred_train.png,
                gt_vs_pred_test.png, param_importance.png
  comparison/   accuracy_overview.png (train + test of every case), accuracy_train.png, accuracy_test.png,
                param_correlation.png (parameter vs accuracy across projects), param_category_<param>.png,
                accuracy.csv, param_correlation.csv
  summary.md, report.html (self-contained: figures as data:image/png;base64, tables inline)
Training score = LOIO of the best candidate; Testing score = held-out Data/<case>/test.txt images (when present).
A figure with more than MAX_PER_FIGURE items is drawn once in full and again split into several figures.
Every listed file is always written (placeholder figure / header-only table when there is no data).
"""
from escount import paths
import base64
import html
import json
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib

import numpy as np
import pandas as pd

from escount.models.train import GENERAL_CASES, active_projects, general_cases, load_general_config
from escount.research import figures
from escount.research.daemon import (
    BEST_NAME, DEFAULT_STORAGE, PER_IMAGE_COLUMNS, PER_IMAGE_NAME, TSV_COLUMNS, TSV_NAME, load_study, read_tsv,
)
from escount.research.evaluate import wilson_interval

PROJECT_CASES = ("20260904-thinkness02_postition1", "20260904-thinkness02_postition2", "Ring-type", "T-type")
CASE_FILES = ("parameters.csv", "best_params.json", "results.tsv", "per_image.csv", "roi_overlay.png",
              "gt_vs_pred_train.png", "gt_vs_pred_test.png", "param_importance.png")
COMPARISON_FILES = ("accuracy_overview.png", "accuracy_train.png", "accuracy_test.png", "accuracy_overview_simple.png",
                    "accuracy_train_simple.png", "accuracy_test_simple.png", "param_correlation.png",
                    "accuracy.csv", "param_correlation.csv")
MAX_PER_FIGURE = 5
DEFAULT_LABELS = {"train": "Training（訓練資料）", "test": "Testing（測試資料）"}   # legend texts; overridable
TRAIN_COLOUR, TEST_COLOUR = "#1f77b4", "#ff7f0e"
# study suffix -> (track, scoring text, metric): "hit" = exact hit rate (higher is better), "mae" = lower is better
TRACKS = {"": ("default", "完全命中率 (exact hit rate)", "hit"),
          "_mae": ("mae", "平均絕對誤差 MAE（越小越好）", "mae"),
          "_exact_hit": ("exact", "完全命中數（Soft-loss + 分類器）", "hit"),
          "_ensemble": ("ensemble", "完全命中數（低資源 ML 混合）", "hit")}
PARAM_LABELS = {
    "w": ("ROI", "ROI 寬度 w (px)"), "D": ("ROI", "ROI 間距 D (px)"), "x_offset_frac": ("ROI", "ROI 水平位移比例"),
    "projection": ("ROI", "投影方式"), "sigma_ratio": ("ROI", "高斯 σ 比例"), "roi_cap": ("ROI", "ROI 數量上限"),
    "use_kd": ("指標", "使用 KD"), "use_macd": ("指標", "使用 MACD"), "use_peaks": ("指標", "使用 峰值 peaks"),
    "use_bollinger": ("指標", "使用 布林帶"), "directions": ("指標", "訊號方向"),
    "model": ("模型", "模型種類"), "aggregation": ("模型", "ROI 聚合方式"), "exact_model_kind": ("模型", "模型種類(exact)"),
    "ensemble_strategy": ("模型", "混合策略"), "use_xgb": ("模型", "混合含 XGB"), "use_lgbm": ("模型", "混合含 LGBM"),
    "use_ridge": ("模型", "混合含 Ridge"),
}
PARAM_ORDER = ("w", "D", "x_offset_frac", "sigma_ratio", "roi_cap", "use_kd", "use_macd", "use_peaks", "use_bollinger")
INDICATOR_NOTE = ("指標內部參數（KD 的 n/k/d、MACD 的快慢線、peaks、布林帶的週期與倍數）為固定組合，"
                  "研究只決定是否使用各指標族與訊號方向；模型超參數與 ROI 幾何則由 Optuna 搜尋。")


def default_cases(config):
    """Active projects (PROJECT_CASES minus excluded_projects) + the General cases in use."""
    projects = active_projects(PROJECT_CASES, config)
    return projects + general_cases(config, projects)


def short(case):
    """Axis label: long dated project folder names -> their last '_' part (e.g. postition1)."""
    return case.rsplit("_", 1)[-1] if len(case) > 18 and case not in GENERAL_CASES else case


def param_label(name):
    if name in PARAM_LABELS:
        return PARAM_LABELS[name][1]
    for prefix, label in (("ridge_", "Ridge "), ("svr_", "SVR "), ("xgb_", "XGB "), ("lgbm_", "LGBM "),
                          ("soft_", "Soft-loss "), ("discrete_", "Discrete ")):
        if name.startswith(prefix):
            return label + name[len(prefix):]
    return name


def param_group(name):
    if name in PARAM_LABELS:
        return PARAM_LABELS[name][0]
    return "模型" if name.startswith(("ridge_", "svr_", "xgb_", "lgbm_", "soft_", "discrete_")) else "其他"


# ---------------------------------------------------------------- data access
def case_data(case, research_root, candidates_root, storage, profiles_root, study_suffix=""):
    best_path = Path(candidates_root) / case / BEST_NAME
    best = json.loads(best_path.read_text(encoding="utf-8")) if best_path.is_file() else None
    per_image_path = Path(candidates_root) / case / PER_IMAGE_NAME
    per_image = pd.read_csv(per_image_path) if per_image_path.is_file() else pd.DataFrame(columns=PER_IMAGE_COLUMNS)
    tsv = read_tsv(Path(research_root) / case / TSV_NAME)
    for column in ("hit_rate", "roi_count", "latency_ms"):
        tsv[column] = pd.to_numeric(tsv[column], errors="coerce")
    return {"case": case, "best": best, "per_image": per_image, "tsv": tsv,
            "study": load_study(case + study_suffix, storage)}


def completed_trials(study):
    if study is None:
        return []
    import optuna

    return [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None]


def importances(study):
    """(fANOVA importances dict, None) or (None, reason) when they cannot be estimated."""
    trials = completed_trials(study)
    if study is None:
        return None, "尚無 Optuna study (先執行 escount research)"
    if len(trials) < 2:
        return None, f"完成的 trial 只有 {len(trials)} 個；fANOVA 至少需要 2 個"
    if np.ptp([t.value for t in trials]) == 0:
        return None, f"{len(trials)} 個 trial 的分數完全相同 ({trials[0].value:.3f})，無法估計重要度"
    from optuna.importance import FanovaImportanceEvaluator, get_param_importances

    try:
        result = get_param_importances(study, evaluator=FanovaImportanceEvaluator(seed=0))
    except Exception as error:   # optuna raises for degenerate search spaces
        return None, f"fANOVA 無法計算：{error}"
    result = {k: float(v) for k, v in result.items() if np.isfinite(v)}
    if not result:
        return None, "所有 trial 沒有共同的參數，無法估計重要度"
    return result, None


def score_stats(rows):
    """hits / MAE of per_image rows (GT, prediction, hit); None when there are no rows."""
    if rows is None or len(rows) == 0:
        return None
    error = (rows["prediction"].astype(float) - rows["GT"].astype(float)).abs()
    hits, total = int(rows["hit"].astype(bool).sum()), len(rows)
    low, high = wilson_interval(hits, total)
    return {"hits": hits, "total": total, "hit_rate": hits / total, "low": low, "high": high,
            "mae": float(error.mean()) if error.notna().any() else float("nan")}


def case_scores(item):
    """{"train": stats of the LOIO rows, "test": stats of the held-out test rows (None without a test set)}."""
    frame = item["per_image"]
    scheme = frame["scheme"] if "scheme" in frame else pd.Series(dtype=str)
    return {"train": score_stats(frame[scheme == "LOIO"]), "test": score_stats(frame[scheme == "TEST"])}


def stat_text(stats, metric="hit"):
    if stats is None:
        return "—"
    if metric == "mae":
        return f"MAE {stats['mae']:.2f}（命中 {stats['hits']}/{stats['total']}）"
    return f"{stats['hits']}/{stats['total']} = {100 * stats['hit_rate']:.1f}%（MAE {stats['mae']:.2f}）"


# ---------------------------------------------------------------- figure helpers
def part_path(path, index):
    path = Path(path)
    return path.with_name(f"{path.stem}_part{index}{path.suffix}")


def draw_split(draw, path, items, size=MAX_PER_FIGURE):
    """draw(path, items, note) once with every item; when there are more than `size`, again as several
    figures of at most `size` items. Returns every written path (full figure first)."""
    written = [draw(Path(path), items, "")]
    if len(items) > size:
        groups = [list(g) for g in np.array_split(np.array(items, dtype=object), -(-len(items) // size))]
        for index, group in enumerate(groups, 1):
            written.append(draw(part_path(path, index), group, f"（第 {index}/{len(groups)} 張）"))
    return written


def _pieces(token, width):
    """A `_` segment as wrap pieces: whole if it fits, else split at `-` (kept), else cut every `width` characters."""
    if len(token) <= width:
        return [token]
    parts = token.split("-")
    if len(parts) > 1:
        return [p + ("-" if i < len(parts) - 1 else "") for i, p in enumerate(parts) if p]
    return [token[i:i + width] for i in range(0, len(token), width)]


def _pack(tokens, width):
    """Greedy line packing of `_`-separated tokens; a `-` piece continues its token without a separator."""
    lines, current = [], ""
    for token in tokens:
        first = True
        for piece in _pieces(token, width):
            glue = "_" if first else ""
            if not current:
                current = piece
            elif len(current) + len(glue) + len(piece) <= width:
                current += glue + piece
            else:
                lines.append(current)
                current = piece
            first = False
    return lines + ([current] if current else [])


def _abbreviate(token, keep=8):
    return token if len(token) <= keep + 2 else token[:keep] + "."


def case_label(case, per_line=14, max_lines=4):
    """Full project name on as few lines as fit `per_line` characters: `<folder>` / `@<variant>`, wrapped at `_`
    (then `-`). Only when more than `max_lines` lines are needed is each long segment abbreviated (first 8
    characters + ".")."""
    base, at, variant = case.partition("@")
    parts = [p for p in (base, at + variant if at else "") if p]

    def lines_of(shorten):
        out = []
        for part in parts:
            tokens = part.split("_")
            out += _pack([_abbreviate(t) for t in tokens] if shorten else tokens, per_line)
        return out

    lines = lines_of(False)
    if len(lines) > max_lines:
        lines = lines_of(True)
    if len(lines) > max_lines:
        lines = lines[:max_lines - 1] + [lines[max_lines - 1] + "…"]
    return "\n".join(lines)

def case_ticks(ax, cases, fontsize=19):
    """x tick labels = full project names, wrapped so that neighbours do not collide."""
    per_line = max(13, int(ax.get_figure().get_figwidth() * 72 * 0.88 / max(len(cases), 1) / (0.62 * fontsize)))
    ax.set_xticks(range(len(cases)), [case_label(c, per_line) for c in cases], fontsize=fontsize, linespacing=1.15)


def rotated_labels(ax, labels, positions=None):
    positions = range(len(labels)) if positions is None else positions
    ax.set_xticks(list(positions), labels, rotation=20 if len(labels) > 3 else 0, ha="right" if len(labels) > 3 else "center",
                  rotation_mode="anchor")


def accuracy_drawer(rows, metric, series, title, names=None, simple=False):
    """Grouped bars (one group per case): series is a subset of ("train", "test"); `names` = legend texts.
    simple=True: only the bars and a plain Training / Testing legend (no values, no confidence interval)."""
    names = {**DEFAULT_LABELS, **(names or {})}
    if simple:
        names = {key: text.split("（")[0].strip() for key, text in names.items()}
    vertical = len(series) > 1                  # two bars per case: labels stand upright so neighbours never overlap
    colours = {"train": TRAIN_COLOUR, "test": TEST_COLOUR}

    def draw(path, items, note):
        by_case = {r["case"]: r for r in rows}
        fig, ax = figures.new_figure()
        width = 0.8 / len(series)
        top = 1.0
        for slot, key in enumerate(series):
            for position, case in enumerate(items):
                stats = by_case[case][key]
                x = position + (slot - (len(series) - 1) / 2) * width
                if stats is None:
                    ax.text(x, 0.01, "無 test" if key == "test" else "—", ha="center", va="bottom", fontsize=18,
                            color="#777777", rotation=90)
                    continue
                if metric == "mae":
                    value, low, high, label = stats["mae"], 0.0, 0.0, f"{stats['mae']:.2f}"
                else:
                    value = 100 * stats["hit_rate"]
                    label = (f"{stats['hits']}/{stats['total']}  {100 * stats['hit_rate']:.0f}%" if vertical
                             else f"{stats['hits']}/{stats['total']}\n{100 * stats['hit_rate']:.0f}%")
                    low, high = value - 100 * stats["low"], 100 * stats["high"] - value
                if simple:
                    low = high = 0.0
                ax.bar(x, value, width * 0.92, color=colours[key], label=names[key] if position == 0 else None,
                       yerr=None if metric == "mae" or simple else [[low], [high]], capsize=5)
                if not simple:
                    ax.text(x, value + high + (0.025 * max(top, 1)), label, ha="center", va="bottom", fontsize=17,
                            rotation=90 if vertical else 0)
                top = max(top, value + high)
        if simple:
            ax.set_ylim(0, (top * 1.3) if metric == "mae" else 125)       # head room for the legend
        else:
            ax.set_ylim(0, (top * (1.6 if vertical else 1.3)) if metric == "mae" else (170 if vertical else 135))
        if metric != "mae":
            ax.set_yticks(range(0, 101, 20))         # the head room above 100 % only carries the labels
        case_ticks(ax, items, 19 if len(items) <= 5 else 14)
        ax.set_ylabel("MAE（片）" if metric == "mae" else "完全命中率 (%)")
        ax.set_title(title + note)
        ax.grid(axis="y", alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper right")
        return figures.save(fig, path)
    return draw


def importance_drawer(values, case):
    items = sorted(values.items(), key=lambda kv: -kv[1])

    def draw(path, names, note):
        fig, ax = figures.new_figure()
        chosen = [(k, v) for k, v in items if k in names][::-1]
        ax.barh([param_label(k) for k, _ in chosen], [v for _, v in chosen], color=TRAIN_COLOUR)
        for index, (_, value) in enumerate(chosen):
            ax.text(value, index, f" {value:.2f}", va="center", fontsize=19)
        ax.set_xlim(0, max(max(v for _, v in items) * 1.2, 0.05))
        ax.set_xlabel("參數權重（fANOVA 重要度，總和 = 1）")
        ax.set_title(f"{case}：哪些參數影響分數最多{note}")
        ax.grid(axis="x", alpha=0.3)
        return figures.save(fig, path)
    return draw, [k for k, _ in items]


def gt_pred_drawer(frame, title, colour):
    gt, pred = frame["GT"].astype(float), frame["prediction"].astype(float)
    low, high = min(gt.min(), pred.min()) - 2, max(gt.max(), pred.max()) + 2
    palette = matplotlib.colormaps["tab10"]

    def draw(path, projects, note):
        fig, ax = figures.new_figure()
        line = np.array([low, high])
        ax.fill_between(line, line - 0.5, line + 0.5, color="#2ca02c", alpha=0.12, label="±0.5（四捨五入後命中）")
        ax.plot(line, line, "--", color="#444444", linewidth=2, label="完全命中 y = x")
        for index, project in enumerate(projects):
            rows = frame[frame["project"] == project]
            ok = np.rint(rows["prediction"].astype(float)) == rows["GT"].astype(float)
            colour_i = colour if len(projects) == 1 else palette(index % 10)
            label = f"{short(project)}  {int(ok.sum())}/{len(rows)}"
            ax.scatter(rows["GT"][ok], rows["prediction"][ok], s=140, color=colour_i, alpha=0.85, label=label)
            ax.scatter(rows["GT"][~ok], rows["prediction"][~ok], s=190, color=colour_i, marker="x", linewidths=3)
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("GT（實際片數）")
        ax.set_ylabel("Predict（預測片數）")
        shown = frame[frame["project"].isin(projects)]
        hit = int((np.rint(shown["prediction"].astype(float)) == shown["GT"].astype(float)).sum())
        ax.set_title(f"{title}{note}\n完全命中 {hit}/{len(shown)}　● 命中　× 未命中", fontsize=22)
        ax.grid(alpha=0.3)
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
        return figures.save(fig, path)
    return draw


def plot_gt_pred(path, case, per_image, scheme, title):
    """GT vs Predict of the LOIO ('train') or TEST rows of a case; one colour per project when General."""
    scheme_col = per_image["scheme"] if "scheme" in per_image else pd.Series(dtype=str)
    frame = per_image[scheme_col == scheme][["project", "GT", "prediction"]].dropna()
    if frame.empty:
        message = ("沒有 test 影像：資料夾需有 test.txt，且與 testX.png 一對一相符" if scheme == "TEST"
                   else "尚無 LOIO 預測（先執行 escount research）")
        return [figures.placeholder(path, f"{case}：{title}", message)]
    projects = list(dict.fromkeys(frame["project"]))
    return draw_split(gt_pred_drawer(frame, f"{case}：{title}", TRAIN_COLOUR if scheme == "LOIO" else TEST_COLOUR),
                      path, projects)


# ---------------------------------------------------------------- ROI overlay
def reference_background(case, profiles_root, data_root):
    """(image, caption) the ROIs are drawn on: the rotated reference image if Data is reachable, else the mask."""
    from escount.calibration.calibrate import PROFILE_NAME, ROTATED_MASK_NAME, ProjectProfile
    from escount.calibration.rotation_correction import rotate_image
    from escount.es_counting import read_gray
    from escount.variants import base_case

    profile_dir = Path(profiles_root) / case
    try:
        profile = ProjectProfile.load(profile_dir / PROFILE_NAME)
        image = Path(data_root) / base_case(case) / profile.reference_image
        if image.is_file():
            return rotate_image(read_gray(image), profile.angle_deg), f"參考影像 {profile.reference_image}（旋轉校正後）"
    except Exception:
        pass
    mask = profile_dir / ROTATED_MASK_NAME
    if mask.is_file():
        return read_gray(mask), "有效區域遮罩（旋轉校正後）"
    return None, ""


def plot_roi_overlay(path, case, best, profiles_root, data_root):
    rois = [r for r in ((best or {}).get("selected_rois") or []) if "x" in r]
    if not best:
        return figures.placeholder(path, f"{case}：ROI 位置", "尚無 keep 的 trial")
    if not rois:
        why = ("General 以相對位置（x_norm_bin）定義 ROI，沒有單一影像可疊圖"
               if case in GENERAL_CASES else "此候選未記錄 ROI 位置（請重新執行研究）")
        return figures.placeholder(path, f"{case}：ROI 位置", why)
    image, caption = reference_background(case, profiles_root, data_root)
    if image is None:
        return figures.placeholder(path, f"{case}：ROI 位置", "找不到參考影像或遮罩（需要 Output/<case>/ 的校正結果）")
    fig, ax = figures.new_figure()
    ax.imshow(image, cmap="gray", aspect="auto")
    palette = matplotlib.colormaps["tab10"]
    handles = []
    for index, roi in enumerate(rois):
        colour = palette(index % 10)
        patch = ax.axvspan(roi["x"], roi["x"] + roi["w"], color=colour, alpha=0.4)
        ax.text(roi["x"] + roi["w"] / 2, image.shape[0] * 0.04, str(index + 1), ha="center", va="top", fontsize=22,
                weight="bold", color="white", bbox={"boxstyle": "round", "fc": colour, "ec": "none"})
        handles.append((patch, f"ROI {index + 1}：x={roi['x']}, w={roi['w']}"))
    if len(handles) <= 8:
        ax.legend([h for h, _ in handles], [t for _, t in handles], loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")
    ax.set_title(f"{case}：最佳設定的 {len(rois)} 個 ROI（垂直條帶）\n{caption}", fontsize=22)
    return figures.save(fig, path)


# ---------------------------------------------------------------- parameters
def best_trial_params(item):
    """({param: best value}, {param: optuna distribution}) from the study, or ({}, {}) without one."""
    trials = completed_trials(item["study"])
    distributions = {}
    for trial in trials:
        distributions.update(trial.distributions)
    number = (item["best"] or {}).get("trial")
    chosen = next((t.params for t in trials if t.number == number), {})
    return chosen, distributions


def range_text(distribution):
    from optuna import distributions as dist

    if distribution is None:
        return "—"
    if isinstance(distribution, dist.CategoricalDistribution):
        return " / ".join(str(c) for c in distribution.choices)
    text = f"{distribution.low:g} – {distribution.high:g}"
    if getattr(distribution, "step", None):
        text += f"（間隔 {distribution.step:g}）"
    return text + ("（對數刻度）" if getattr(distribution, "log", False) else "")


def value_text(value):
    if isinstance(value, (bool, np.bool_)):
        return "是" if value else "否"
    if isinstance(value, (float, np.floating)):
        return f"{value:.4g}"
    return "—" if value is None else str(value)


def parameter_rows(item, weights):
    """What can be trained / tuned for this case: group, parameter, search range, best value, weight."""
    params, distributions = best_trial_params(item)
    names = sorted(set(params) | set(distributions) | set(weights or {}),
                   key=lambda n: (["ROI", "指標", "模型", "其他"].index(param_group(n)),
                                  PARAM_ORDER.index(n) if n in PARAM_ORDER else len(PARAM_ORDER), n))
    rows = [{"類別": param_group(n), "參數": param_label(n), "搜尋範圍": range_text(distributions.get(n)),
             "最佳值": value_text(params.get(n)), "重要度權重": f"{weights[n]:.3f}" if weights and n in weights else "—"}
            for n in names]
    return pd.DataFrame(rows, columns=["類別", "參數", "搜尋範圍", "最佳值", "重要度權重"])


def final_output(item, metric):
    """One-row description of the final (best) candidate."""
    best = item["best"]
    scores = case_scores(item)
    if not best:
        return pd.DataFrame([{"項目": "狀態", "內容": "尚無 keep 的 trial（先執行 escount research）"}])
    model = best.get("model") or {}
    rois = [r for r in (best.get("selected_rois") or []) if "x" in r]
    rows = [("最佳 trial", f"{best['trial']}（config {best['config_hash']}）"),
            ("模型 / 聚合", f"{model.get('kind', '—')} / {model.get('aggregation', '—')}"),
            ("ROI 數量", f"{best['result']['roi_count']:g}"
                       + (f"（x = {', '.join(str(r['x']) for r in rois)}；w = {rois[0]['w']}）" if rois else "")),
            ("Training 分數（LOIO）", stat_text(scores["train"], metric)),
            ("Testing 分數", stat_text(scores["test"], metric) if scores["test"] else "— 無 test 影像"),
            ("單張延遲（特徵→預測）", f"{best['result']['latency_ms']:.2f} ms")]
    return pd.DataFrame(rows, columns=["項目", "內容"])


# ---------------------------------------------------------------- cross-project correlation
def trial_frame(item, metric):
    """One row per completed trial: its parameters and `_score` (higher = more accurate)."""
    trials = completed_trials(item["study"])
    rows = [{**t.params, "_score": -t.value if metric == "mae" else t.value} for t in trials]
    return pd.DataFrame(rows)


def _numeric(series):
    """Numeric view of a parameter column (yes/no -> 1/0); None for categorical (text) parameters."""
    if series.dtype == bool or (series.dtype == object and series.notna().any()
                                and series.dropna().map(lambda v: isinstance(v, (bool, np.bool_))).all()):
        return series.astype(float)
    return series.astype(float) if pd.api.types.is_numeric_dtype(series) else None


def correlations(frame):
    """{param: Spearman rho with `_score`} for numeric / yes-no parameters (NaN when it cannot be estimated)."""
    out = {}
    for column in frame.columns:
        if column == "_score":
            continue
        series = _numeric(frame[column])
        if series is None:
            continue
        valid = series.notna()
        if valid.sum() < 4 or series[valid].nunique() < 2 or frame.loc[valid, "_score"].nunique() < 2:
            out[column] = np.nan
        else:
            out[column] = float(series[valid].corr(frame.loc[valid, "_score"], method="spearman"))
    return out


def pooled_frame(frames):
    """Trials of all cases; the score becomes the within-case percentile rank so scales are comparable."""
    parts = []
    for frame in frames:
        if len(frame):
            part = frame.copy()
            part["_score"] = part["_score"].rank(pct=True)
            parts.append(part)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def correlation_table(frames):
    """DataFrame params x (cases + 全部專案) of Spearman rho."""
    columns = {case: correlations(frame) for case, frame in frames.items() if len(frame)}
    pooled = pooled_frame(frames.values())
    columns["全部專案"] = correlations(pooled) if len(pooled) else {}
    names = sorted({n for values in columns.values() for n in values},
                   key=lambda n: (PARAM_ORDER.index(n) if n in PARAM_ORDER else len(PARAM_ORDER), n))
    table = pd.DataFrame({case: pd.Series(values) for case, values in columns.items()}).reindex(names)
    return table.dropna(how="all")


def correlation_drawer(table):
    cases = [c for c in table.columns if c != "全部專案"]

    def draw(path, items, note):
        columns = list(items) + ["全部專案"]
        matrix = table.reindex(columns=columns).to_numpy(dtype=float)
        fig, ax = figures.new_figure()
        image = ax.imshow(np.ma.masked_invalid(matrix), aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = matrix[row, column]
                ax.text(column, row, "—" if np.isnan(value) else f"{value:+.2f}", ha="center", va="center", fontsize=20,
                        color="black" if np.isnan(value) or abs(value) < 0.6 else "white")
        case_ticks(ax, columns, 17)
        ax.set_yticks(range(matrix.shape[0]), [param_label(n) for n in table.index])
        fig.colorbar(image, ax=ax, label="Spearman ρ　紅 = 數值越大分數越高　藍 = 數值越小分數越高")
        ax.set_title("參數 vs 準確度的相關性（所有 trial；— = 無法估計）" + note)
        return figures.save(fig, path)
    return draw, cases


def plot_correlation(path, frames):
    table = correlation_table(frames)
    if table.empty:
        return [figures.placeholder(path, "參數 vs 準確度的相關性", "trial 太少（每個專案至少需要 4 個變化的 trial）")], table
    draw, cases = correlation_drawer(table)
    return draw_split(draw, path, cases), table


def category_summary(frames, name):
    """Mean within-case percentile score per category of a categorical parameter, pooled over the cases."""
    pooled = pooled_frame(frames.values())
    if pooled.empty or name not in pooled:
        return pd.DataFrame(columns=["category", "mean", "n"])
    grouped = pooled.dropna(subset=[name]).groupby(pooled[name].astype(str))["_score"].agg(["mean", "size"])
    return grouped.rename(columns={"size": "n"}).rename_axis("category").reset_index().sort_values("mean")


def categorical_params(frames):
    names = []
    for frame in frames.values():
        for column in frame.columns:
            if column != "_score" and _numeric(frame[column]) is None and column not in names:
                names.append(column)
    return names


def category_drawer(summary, name):
    def draw(path, items, note):
        fig, ax = figures.new_figure()
        rows = summary[summary["category"].isin(items)]
        ax.barh(rows["category"], 100 * rows["mean"], color=TRAIN_COLOUR)
        for index, row in enumerate(rows.itertuples()):
            ax.text(100 * row.mean, index, f" {100 * row.mean:.0f}　(n={row.n})", va="center", fontsize=19)
        ax.set_xlim(0, 130)
        ax.set_xlabel("平均分數百分位（各專案內排名，100 = 最好）")
        ax.set_title(f"{param_label(name)} 與準確度{note}")
        ax.grid(axis="x", alpha=0.3)
        return figures.save(fig, path)
    return draw


# ---------------------------------------------------------------- tables / text
def markdown_table(frame):
    if frame.empty:
        return "(無資料)\n"
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *body]) + "\n"


def overview_table(cases, data, metric):
    rows = []
    for case in cases:
        item, scores, best = data[case], case_scores(data[case]), data[case]["best"]
        rows.append({"資料夾": case, "Training 影像": scores["train"]["total"] if scores["train"] else "—",
                     "Test 影像": scores["test"]["total"] if scores["test"] else "無",
                     "trials": int(item["tsv"]["hit_rate"].notna().sum()), "最佳 trial": best["trial"] if best else "—",
                     "Training 分數": stat_text(scores["train"], metric), "Testing 分數": stat_text(scores["test"], metric)})
    return pd.DataFrame(rows)


def overview_text(cases, data, created, track, label, metric, track_note):
    n_test = sum(1 for c in cases if case_scores(data[c])["test"])
    lines = [f"本次研究（{track} 軌道）：以 Optuna 搜尋 ROI 幾何、指標組合與模型參數，目標為「{label}」。",
             f"研究資料夾 {len(cases)} 個（含 test 影像的 {n_test} 個）；產生時間 {created}。",
             "Training 分數 = 留一影像驗證 (LOIO)：每張訓練影像輪流留出、其餘訓練；General 另以留一專案 (LOPO) 檢查。",
             "Testing 分數 = 資料夾內 test.txt 與 testX.png 一對一相符時，以最佳設定、用全部訓練影像擬合後預測 test 影像；"
             "test 不參與訓練、ROI 選擇與 trial 排名。計分方式與 Training 相同。"]
    return ([track_note] if track_note else []) + lines


# ---------------------------------------------------------------- html / markdown
def _img(path, alt):
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f'<figure><img src="data:image/png;base64,{data}" alt="{html.escape(alt)}"><figcaption>{html.escape(alt)}</figcaption></figure>'


def _table(frame):
    if frame.empty:
        return "<p>(無資料)</p>"
    return frame.to_html(index=False, escape=True, border=0, na_rep="")


def related_pngs(folder, name):
    """name.png followed by its name_part<N>.png files, relative to `folder`."""
    stem = Path(name).stem
    return [p for p in sorted(Path(folder).glob(f"{stem}*.png"))
            if p.name == name or p.name.startswith(f"{stem}_part")]


def write_summary(path, created, overview, summary, tables, files, track_note=""):
    lines = ["# ESCounting 研究報告 (autoresearch)", "", f"產生時間：{created}", "",
             *[f"- {line}" for line in overview], "", "## 各資料夾結果", "", markdown_table(summary)]
    for case, (parameters, output) in tables.items():
        lines += [f"## {case}", "", "### 可訓練與調整的參數", "", markdown_table(parameters),
                  "### 最終輸出", "", markdown_table(output)]
    lines += ["", f"> {INDICATOR_NOTE}", "", "## 檔案", "", *[f"- {line}" for line in files], ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def write_html(path, out_dir, created, cases, overview, summary, tables, comparison_pngs, correlation):
    style = ("body{font-family:'Microsoft JhengHei',sans-serif;margin:24px;background:#fafafa;color:#222;font-size:18px}"
             "table{border-collapse:collapse;margin:8px 0 16px;font-size:16px}"
             "th,td{border:1px solid #ccc;padding:5px 10px;text-align:left}th{background:#e8eef6}"
             "img{max-width:100%;border:1px solid #ddd;background:#fff}section{margin-bottom:48px}"
             "figure{margin:12px 0}")
    parts = ["<!DOCTYPE html>", '<html lang="zh-Hant"><head><meta charset="utf-8">',
             "<title>ESCounting 研究報告</title>", f"<style>{style}</style></head><body>",
             "<h1>ESCounting 研究報告 (autoresearch)</h1>", "<section><h2>研究概述</h2>",
             *[f"<p>{html.escape(line)}</p>" for line in overview], _table(summary), "</section>",
             "<section><h2>跨專案比較</h2>"]
    for name in comparison_pngs:
        parts.append(_img(out_dir / "comparison" / name, f"comparison/{name}"))
    parts += ["<h3>參數與準確度的相關係數</h3>", _table(correlation.reset_index().rename(columns={"index": "參數"}).round(3))
              if len(correlation) else "<p>(無資料)</p>", "</section>"]
    for case in cases:
        parameters, output = tables[case]
        parts += [f"<section><h2>{html.escape(case)}</h2>", "<h3>可訓練與調整的參數（搜尋範圍 / 最佳值 / 權重）</h3>",
                  _table(parameters), f"<p>{html.escape(INDICATOR_NOTE)}</p>", "<h3>最終輸出</h3>", _table(output)]
        for name in CASE_FILES:
            if name.endswith(".png"):
                for png in related_pngs(out_dir / case, name):
                    parts.append(_img(png, f"{case}/{png.name}"))
        parts.append("</section>")
    parts.append("</body></html>")
    Path(path).write_text("\n".join(parts), encoding="utf-8")


# ---------------------------------------------------------------- driver
def _out_dir(out_root, timestamp):
    out_dir = Path(out_root) / timestamp
    suffix = 2
    while out_dir.exists():
        out_dir = Path(out_root) / f"{timestamp}_{suffix}"
        suffix += 1
    return out_dir


def build_report(out_root=paths.report_out(), cases=None, research_root=paths.research_root(),
                 candidates_root=paths.candidates_root(), storage=DEFAULT_STORAGE, profiles_root=paths.profiles_root(),
                 config_path="configs/general.json", log=print, results_root=None, study_suffix="",
                 track_note="", data_root="Data", labels=None):
    """Write the timestamped report directory and refresh <out_root>/latest/. Returns the timestamp dir.
    cases=None -> default_cases(config): excluded_projects are left out. `results_root` is accepted for
    compatibility (the report no longer reads escount infer outputs)."""
    config = load_general_config(config_path)
    cases = list(cases) if cases else default_cases(config)
    track, label, metric = TRACKS.get(study_suffix, (study_suffix.lstrip("_") or "default", "完全命中率", "hit"))
    figures.setup_style()
    created = datetime.now()
    out_dir = _out_dir(out_root, created.strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True)
    # study_suffix: the mae / exact_hit / ensemble tracks name their Optuna studies "<case>_<track>"
    data = {case: case_data(case, research_root, candidates_root, storage, profiles_root, study_suffix)
            for case in cases}
    tables, frames, score_rows = {}, {}, []
    for case, item in data.items():
        case_dir = out_dir / case
        case_dir.mkdir()
        best = item["best"] or {"case": case, "status": "尚無 keep 的 trial（先執行 escount research）"}
        (case_dir / "best_params.json").write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8")
        tsv_source = Path(research_root) / case / TSV_NAME
        if tsv_source.is_file():
            shutil.copy2(tsv_source, case_dir / "results.tsv")
        else:
            (case_dir / "results.tsv").write_text("\t".join(TSV_COLUMNS) + "\n", encoding="utf-8")
        item["per_image"].to_csv(case_dir / "per_image.csv", index=False, encoding="utf-8")
        weights, reason = importances(item["study"])
        parameters = parameter_rows(item, weights)
        parameters.to_csv(case_dir / "parameters.csv", index=False, encoding="utf-8-sig")
        tables[case] = (parameters, final_output(item, metric))
        if weights is None:
            figures.placeholder(case_dir / "param_importance.png", f"{case}：參數權重", reason)
        else:
            draw, names = importance_drawer(weights, case)
            draw_split(draw, case_dir / "param_importance.png", names)
        plot_roi_overlay(case_dir / "roi_overlay.png", case, item["best"], profiles_root, data_root)
        plot_gt_pred(case_dir / "gt_vs_pred_train.png", case, item["per_image"], "LOIO", "Training GT vs Predict（LOIO）")
        plot_gt_pred(case_dir / "gt_vs_pred_test.png", case, item["per_image"], "TEST", "Testing GT vs Predict（未參與訓練）")
        frames[case] = trial_frame(item, metric)
        score_rows.append({"case": case, **case_scores(item)})
        log(f"[report] {case}: {len(item['tsv'])} trials, best "
            f"{(item['best'] or {}).get('result', {}).get('hits', '-')}/{(item['best'] or {}).get('result', {}).get('total', '-')}")
    comparison_dir = out_dir / "comparison"
    comparison_dir.mkdir()
    shown = [r["case"] for r in score_rows]
    for name, series, title in (("accuracy_overview.png", ("train", "test"), "各專案準確度：Training vs Testing"),
                                ("accuracy_train.png", ("train",), "各專案 Training 準確度（LOIO）"),
                                ("accuracy_test.png", ("test",), "各專案 Testing 準確度（未參與訓練）")):
        draw_split(accuracy_drawer(score_rows, metric, series, title, labels), comparison_dir / name, shown)
        draw_split(accuracy_drawer(score_rows, metric, series, title, labels, simple=True),
                   comparison_dir / name.replace(".png", "_simple.png"), shown)
    accuracy = pd.DataFrame([{"case": r["case"], **{f"{k}_{m}": (r[k] or {}).get(m) for k in ("train", "test")
                                                    for m in ("hits", "total", "hit_rate", "mae")}} for r in score_rows])
    accuracy.to_csv(comparison_dir / "accuracy.csv", index=False, encoding="utf-8-sig")
    _, correlation = plot_correlation(comparison_dir / "param_correlation.png", {c: f for c, f in frames.items()})
    correlation.rename_axis("param").to_csv(comparison_dir / "param_correlation.csv", encoding="utf-8-sig")
    for name in categorical_params(frames):
        summary_c = category_summary(frames, name)
        if len(summary_c):
            draw_split(category_drawer(summary_c, name), comparison_dir / f"param_category_{name}.png",
                       list(summary_c["category"]))
    summary = overview_table(cases, data, metric)
    stamp = created.isoformat(timespec="seconds")
    overview = overview_text(cases, data, stamp, track, label, metric, track_note)
    comparison_pngs = [p.name for p in sorted(comparison_dir.glob("*.png"))]
    files = ["comparison/：" + "、".join(comparison_pngs + ["accuracy.csv", "param_correlation.csv"]),
             "每個資料夾：" + "、".join(CASE_FILES), "report.html：所有圖表與表格內嵌的單一檔案（可離線開啟）"]
    write_summary(out_dir / "summary.md", stamp, overview, summary, tables, files, track_note)
    write_html(out_dir / "report.html", out_dir, stamp, cases, overview, summary, tables, comparison_pngs, correlation)
    latest = Path(out_root) / "latest"
    if latest.exists():
        shutil.rmtree(latest)
    shutil.copytree(out_dir, latest)
    log(f"[report] wrote {out_dir.resolve()} and {latest.resolve()}")
    return out_dir
