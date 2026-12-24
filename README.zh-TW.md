# FSAE 自駕賽車的距離感知 GraphSLAM

使用量測距離和殘差估計每筆角錐觀測的可靠度，減少遠距誤配造成的地圖與軌跡偏移。以模擬資料比較三種建圖模型，並測試三種非線性最佳化方法。

**Python · NumPy · SciPy · 狀態估計 · 非線性最佳化**

[互動重播](https://ihave2brush.github.io/fsae-graphslam-trust/?lang=zh) · [490 m 首圈](https://ihave2brush.github.io/fsae-graphslam-trust/?case=circuit&lang=zh) · [實驗數據](results/README.md) · [English](README.md)

| **40.5%** | **105 / 123（85.4%）** | **1,000 組** |
|:---:|:---:|:---:|
| 連續誤配下的平均地圖 RMSE 降幅 | 同情境中優於 KIT Huber 的組數 | 25 種場地 × 8 種情境 × 5 個種子 |

前兩項以遠距連續誤配、三模型共同收斂的 123 組模擬為準，基準為 KIT Huber。合計八種情境，970 組共同收斂案例的平均降幅為 **4.0%**。

[![遠方角錐連續三幀配錯編號，三種模型的地圖誤差隨時間變化](media/burst-comparison-zh-TW.gif)](https://ihave2brush.github.io/fsae-graphslam-trust/?lang=zh)

*T1-S0 的單次五秒模擬，種子 18097。紅色虛線標示誤配，右側長條顯示當前地圖誤差。*

[檢視第 70 幀](https://ihave2brush.github.io/fsae-graphslam-trust/?case=burst&lang=zh) · 預設畫面中，20 號角錐被配給 22 號。點選觀測線即可比較殘差與權重。[切換案例 02～04](https://ihave2brush.github.io/fsae-graphslam-trust/?case=isolated&lang=zh) 可在同一位置比較三種情境。五個示範都選用終點誤差較低的成功案例，整體比較見下方各組平均。

## 如何決定一筆觀測的權重

以 20 m/s 行駛時，距離彎道 20 m 只剩一秒規劃。保留遠距觀測能提早看見彎道，卻也可能因為配錯角錐而拉偏地圖。

![由里程計與角錐量測，到可靠度解析消元與估計評估](media/architecture-zh-TW.svg)

[量測生成器](src/fsae_graphslam/trust_data.py)先注入配對錯誤。求解器只能讀取里程計與已配對的角錐量測，能降低誤配的影響，無法重新指定角錐編號。真值只用於模擬和[評估](src/fsae_graphslam/trust_eval.py)。

令 $e$ 為標準化殘差大小， $\Phi(r)$ 為隨距離變化的降權成本係數。每筆觀測的最佳可靠度為 $s^{\ast}=\Phi(r)/(\Phi(r)+e^2)$，實際資訊權重為 $(s^{\ast})^2$。解析消去可靠度後，只需求解車輛姿態與角錐位置。即使距離很遠，殘差為零的觀測仍保有完整權重。整幀角錐一起偏移時，個別殘差也可能很小，這是模型難以辨認共同偏移的原因之一。

[目標函數與求解器](src/fsae_graphslam/trust.py) · [校準參數](configs/trust_final.json) · [觀測檢視器](media/inspector-zh-TW.png)

## 主要結果

主實驗涵蓋 **25 種場地 × 8 種感測情境 × 5 個隨機種子，共 1,000 組**。三種模型共用量測與初值，均使用 Gauss–Newton（GN）求解。部分案例曾用於選參，因此這批資料包含開發時看過的案例。

| 平均誤差或收斂率 | 標準 GraphSLAM | KIT Huber | 距離感知模型 |
|---|---:|---:|---:|
| 遠距連續誤配，123 組 | 178.94 cm | 15.11 cm | **8.99 cm** |
| 單幀誤配，125 組 | 94.27 cm | 7.31 cm | **5.64 cm** |
| 正常觀測，125 組 | **4.47 cm** | 4.54 cm | 4.68 cm |
| 整幀漂移，116 組 | **41.17 cm** | 41.31 cm | 44.53 cm |
| 整體地圖 RMSE，970 組 | 66.64 cm | 15.76 cm | **15.12 cm** |
| 車輛位置 RMSE，970 組 | 68.98 cm | 15.59 cm | **14.61 cm** |
| GN 收斂率，1,000 組 | **100.0%** | 99.7% | 97.3% |

前四列為各情境的平均地圖 RMSE。誤差比較只計入三種模型都收斂的案例。[八種感測情境](results/benchmarks/scenario_comparison.csv) · [模型比較](results/benchmarks/model_comparison.csv) · [收斂統計](results/benchmarks/convergence.csv)

**[490 m 首圈](https://ihave2brush.github.io/fsae-graphslam-trust/?case=circuit&lang=zh)** · 精選案例的地圖 RMSE 從 KIT Huber 的 28.39 cm 降至 5.74 cm，降低 79.8%。連續誤配的五圈中有四圈改善，平均降幅 25.0%。

同一條賽道共測試八種情境。只看 34 組共同收斂案例，距離感知模型的平均地圖 RMSE 為 21.46 cm，略低於 KIT Huber 的 21.51 cm。補回六組達到 240 次迭代上限的末次估計後，排名反轉。全部 40 組以 KIT Huber 的 23.41 cm 較低，距離感知模型為 25.39 cm，且 KIT Huber 全數收斂。[首圈建圖比較](results/benchmarks/full_circuit.csv)

### 消融實驗

**改善來自距離加權嗎？** 在更換種子且五種模型都收斂的 101 組案例中，固定降權成本的穩健模型平均誤差為 10.51 cm，調整後的 Sigmoid 為 11.33 cm。只與 Huber 比較，無法單獨判斷距離加權的效果。[新種子驗證數據](results/inputs/holdout.csv)

## 求解器比較

54 段短路段中，GN 與循序二次規劃（SQP）均全數收斂，Levenberg–Marquardt（LM）收斂 13 段。只比較**三法共同收斂的 13 段**，GN、LM、SQP 的耗時中位數依序為 **10.09、20.47、185.52 ms**。計時包含初始化與模型設定，使用桌上型電腦，車載即時性尚待驗證。[計時資料](results/benchmarks/solver_comparison.csv)

## 程式碼導覽

- [`trust.py`](src/fsae_graphslam/trust.py) — 觀測權重、解析消元與 GN、LM、SQP 求解器
- [`core.py`](src/fsae_graphslam/core.py) — 圖最佳化的線性化與殘差
- [`trust_data.py`](src/fsae_graphslam/trust_data.py) — 模擬量測與誤配注入
- [`trust_eval.py`](src/fsae_graphslam/trust_eval.py) — 評估與收斂紀錄
- [`trackdrive.py`](src/fsae_graphslam/trackdrive.py) — 完整首圈模擬
- [`build_benchmark.py`](tools/build_benchmark.py) — 配對統計與實驗表重建

## 快速驗證

在專案根目錄使用 Python 3.11–3.12，即可檢查五張比較表及重播資料。

```bash
python3 tools/build_benchmark.py --check
python3 tools/verify_replay.py
```

若要從模擬量測重新求解範例，並核對五組重播，在 Linux 使用鎖定版本的環境執行以下命令。

```bash
uv sync --locked
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q tests/test_portfolio.py tests/test_replay.py tests/test_distribution.py
```

倉庫附上原始統計 CSV、五組重播與測試樣本。[實驗數據](results/README.md) · [來源清單](results/manifests/source.json)
