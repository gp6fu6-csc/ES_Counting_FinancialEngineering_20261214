# 輸出位置（Output 資料夾）

所有預設輸出都集中在 `Output/`（已列入 `.gitignore`）。每個資料夾都可以改路徑，`Output/` 只是預設值。

```
Output/
  <專案>/                              專案 = profiles_root 直接指向 Output
    project.json、background_BW_*.png    校正條件
    model/                               模型權重與 manifest.json（分析條件）
    runs/<run>/                          run-variants 的每次訓練紀錄
    inference/<yyyymmdd_HHMMSS>/         推論結果（predictions.csv、<影像>/...）；方案 run 為 <run>~<時間>
    reports/<yyyymmdd_HHMMSS>/ + latest/ 單一專案的研究報告（escount report --cases <單一專案>）
  reports/                             一次討論多組專案的研究
    research_report/<時間>/ + latest/    escount report（多個專案）
    autoresearch/
      research/  candidates/  study*.db  AutoResearch 狀態（固定資料夾，才能續跑）
    case_study/                          escount batch
  _cache/features/<專案>/              特徵快取（可重建）
  _legacy/es_counting/                 legacy-count 舊版指令輸出
```

`reports`、`_cache`、`_legacy` 為保留名稱，不能當專案名稱。

## 如何改路徑（優先順序由高到低）

1. 單項選項：`--profiles-root`、`--cache-root`、`--results-root`、`--research-root`、`--candidates-root`、`--storage`、`--out`、`--report-out`、`--output`。
2. `--output-root <資料夾>`（寫在子指令之前，例如 `uv run escount --output-root D:\ES_Out train --project X`）。
3. 環境變數 `ESCOUNT_OUTPUT_ROOT`。
4. `configs/general.json` 的 `"output_root": "路徑"`。
5. 預設 `Output`。

## 行為差異

* `escount infer` 未指定 `--output` 時，每次執行寫入新的 `inference/<時間>/`，不覆蓋舊結果；指定 `--output` 則直接使用該資料夾。
* 指定 `--results-root` 時，維持舊的平面格式 `<results-root>/<專案>[~<run>]/`，不加時間。
* 網頁結果頁與報告讀取每個專案「最新一次」推論結果。
* `escount purge` 刪除專案時，`inference/`、`reports/` 隨專案一併處理；未指定 `--research` 時 AutoResearch 資料保留。

## 舊路徑對照

| 舊 | 新 |
|---|---|
| `outputs/projects/<專案>/` | `Output/<專案>/` |
| `outputs/features/` | `Output/_cache/features/` |
| `outputs/infer/<專案>/` | `Output/<專案>/inference/<時間>/` |
| `outputs/research_report/` | `Output/reports/research_report/`（單一專案：`Output/<專案>/reports/`） |
| `outputs/case_study/` | `Output/reports/case_study/` |
| `research/`、`candidates/`、`research/study.db` | `Output/reports/autoresearch/research`、`.../candidates`、`.../study.db` |
| `outputs/es_counting/` | `Output/_legacy/es_counting/` |

README / COMMANDS.md 內仍出現舊路徑的範例，請依上表對照；以此文件為準。
