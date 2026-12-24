# 實驗數據與統計方法

[專案首頁](../README.zh-TW.md) · [English](README.en.md)

模型代號 M1 為標準 GraphSLAM，M2 為 KIT Huber，M5-CAL 為距離感知模型。每組場地、情境、種子等權，精度取逐圖 RMSE 的算術平均。時間取中位數。

| 檔案 | 分母與用途 |
|---|---|
| [模型比較](benchmarks/model_comparison.csv) | GN 三模型共同收斂 970 組，地圖與車輛位置誤差單位為 cm |
| [情境比較](benchmarks/scenario_comparison.csv) | 八情境各自取共同收斂集。降幅為兩平均值之差除以 Huber 平均值，負值代表誤差增加 |
| [收斂統計](benchmarks/convergence.csv) | 每種求解器各 1,000 組，含所有未收斂案例。GN 共同收斂 970 組，LM 為 386 組 |
| [求解器比較](benchmarks/solver_comparison.csv) | M5-CAL 的 54 個短路段以幀數再配對，三法共同有效 13 段。SQP 由 SLSQP 執行。效率為每秒成本下降占初始成本的比例 |
| [490 m 首圈](benchmarks/full_circuit.csv) | 共同收斂 34 組與全部 40 組分列。計時為共同收斂的末幀整圖求解時間，並非每幀延遲 |

## 來源與重算

- [main.csv](inputs/main.csv) 保留九模型與兩種求解器共 18,000 列，主表只取上述三模型。25 種場地 × 8 情境 × 5 種子含選參案例。各批執行條件不同，不跨批比較時間。
- [solver.csv](inputs/solver.csv) 暖身一次後取三次單核計時中位數，限同批次比較。每段的 valid 標記用於篩選穩定、成功的結果。
- [circuit.csv](inputs/circuit.csv) 採用 map_cm 保留六組第 240 步的末次估計和失敗標記。final_map_cm 為延長求解的診斷值，不納入此比較。
- [holdout.csv](inputs/holdout.csv) 另用新種子測試五種模型，共 120 組。101 組共同收斂案例中，固定懲罰 M4 的平均地圖 RMSE 為 10.51 cm，M5-CAL 為 11.33 cm。M5-CAL 在其中 23 組誤差較低。執行 `python -m pytest -q tests/test_distribution.py` 可核對此比較。

在根目錄執行 `python3 tools/build_benchmark.py` 可從三份輸入重建五張表。加上 `--check` 只比對，不寫檔。工具按場地、情境、種子配對，同一組缺模型或重複即停止。主實驗與首圈封存的成功原因均為 step。

[來源清單](manifests/source.json) 記錄相對路徑、程式碼基準版本與 SHA-256。主表保留失敗列的空值。清單中的 `files` 記錄匯入時的原始檔案，`distribution_overrides` 記錄發布版調整後的雜湊。
