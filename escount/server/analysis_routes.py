"""Routes of the "分析" tab: list the trained projects, build the Training / Testing analysis report, serve it."""
import re
from pathlib import Path

from fastapi import HTTPException
from fastapi import Response
from pydantic import BaseModel, Field

STAMP_RE = re.compile(r"^\d{8}_\d{6}(_\d+)?$")


class AnalysisRequest(BaseModel):
    cases: list[str] = Field(min_length=1, max_length=100)
    variants: bool = False            # the <case>@<variant> projects were listed (and may be chosen)
    infer: bool = True                # run `escount infer` for projects without a result yet
    curves: bool = True               # accuracy vs boosting rounds / vs AutoResearch trial (slower)
    train_label: str = Field("", max_length=60)   # legend texts of the bars ("" = default)
    test_label: str = Field("", max_length=60)


def add_analysis_routes(app, state, config, job):
    """Register /analysis/* on `app`. `job` is the training job dict (analysis is refused while it runs)."""
    from escount.analysis import build_analysis, trained_cases

    out_root = Path(config.output_root) / "reports" / "analysis"

    @app.get("/analysis/cases")
    def analysis_cases(variants: bool = False):
        return {"cases": trained_cases(state.profiles_root, state.data_root, variants)}

    @app.post("/analysis/report")
    def analysis_report(body: AnalysisRequest):
        known = {item["case"] for item in trained_cases(state.profiles_root, state.data_root, body.variants)}
        unknown = [case for case in body.cases if case not in known]
        if unknown:
            raise HTTPException(404, f"尚未完成訓練或不存在：{unknown}")
        if job["status"] == "running":
            raise HTTPException(409, f"已有工作執行中：{job['case']} / {job['step']}")
        log = []
        try:
            out_dir = build_analysis(body.cases, state.profiles_root, state.data_root, out_root, body.infer, log.append,
                                  {k: v.strip() for k, v in (("train", body.train_label), ("test", body.test_label)) if v.strip()},
                                  body.curves, config.features_root, config.research_root, config.candidates_root)
        except (FileNotFoundError, RuntimeError, ValueError) as error:
            raise HTTPException(409, str(error)) from error
        return {"stamp": out_dir.name, "url": f"/analysis/report/{out_dir.name}/report.html", "log": log}

    @app.get("/analysis/report/{stamp}/report.html")
    def analysis_file(stamp: str):
        if not STAMP_RE.match(stamp) or not (out_root / stamp / "report.html").is_file():
            raise HTTPException(404, "report not found")
        return Response((out_root / stamp / "report.html").read_bytes(), media_type="text/html; charset=utf-8")
