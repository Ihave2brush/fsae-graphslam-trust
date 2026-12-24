# Distance-Aware GraphSLAM for Autonomous Racing

How much should a Formula Student race car trust a distant cone? This GraphSLAM estimator uses range and residuals to limit the effect of incorrect cone IDs on the map and vehicle trajectory.

**Python · NumPy · SciPy · State estimation · Nonlinear optimization**

[Interactive replay](https://ihave2brush.github.io/fsae-graphslam-trust/) · [490 m lap](https://ihave2brush.github.io/fsae-graphslam-trust/?case=circuit) · [Benchmark data](results/README.en.md) · [繁體中文](README.zh-TW.md)

| **40.5%** | **105 / 123 (85.4%)** | **1,000 simulations** |
|:---:|:---:|:---:|
| Lower mean map RMSE under repeated swaps | Runs with lower error than KIT Huber | 25 layouts × 8 scenarios × 5 seeds |

The first two figures compare against KIT Huber on 123 jointly converged runs with repeated distant cone swaps. Across all eight scenarios, mean map RMSE fell **4.0%** on 970 jointly converged runs.

[![A three-frame cone ID swap and the resulting map errors for three estimators](media/burst-comparison-en.gif)](https://ihave2brush.github.io/fsae-graphslam-trust/)

*One 5-second simulation on T1-S0, seed 18097. Red dashed lines mark incorrect IDs. Bars show current map error.*

[Inspect frame 70](https://ihave2brush.github.io/fsae-graphslam-trust/?case=burst) · The replay opens on a swap from cone 20 to 22. Click a ray to compare the models’ residuals and weights. [Switch between cases 02–04](https://ihave2brush.github.io/fsae-graphslam-trust/?case=isolated) to compare the same point on an Autocross route. All five examples were selected for favorable final errors; see the group means below.

## How the estimator works

A bend 20 m ahead leaves only one second to plan at 20 m/s. Keeping distant observations extends the view, but a wrong ID can distort the map.

![From odometry and cone measurements to reliability elimination and evaluation](media/architecture-en.svg)

The [measurement generator](src/fsae_graphslam/trust_data.py) injects wrong IDs before estimation. The solver sees odometry and assigned cone observations. It can reduce the influence of a mismatch but cannot change its ID. Ground truth is reserved for simulation and [evaluation](src/fsae_graphslam/trust_eval.py).

For standardized residual magnitude $e$ and range-dependent penalty $\Phi(r)$, the optimal reliability is $s^{\ast}=\Phi(r)/(\Phi(r)+e^2)$. The information weight is $(s^{\ast})^2$. Eliminating reliability analytically leaves only vehicle poses and cone positions in the reduced problem. A zero residual retains full weight at any range. This also explains why several cones drifting together can be hard to detect.

[Loss and solvers](src/fsae_graphslam/trust.py) · [Calibrated parameters](configs/trust_final.json) · [Observation inspector](media/inspector-en.png)

## Benchmark highlights

The main simulation covers **25 layouts × 8 sensing scenarios × 5 seeds = 1,000 cases**. All three models use Gauss–Newton (GN) with the same measurements and initialization. Some cases also informed parameter tuning.

| Mean error or convergence | Standard GraphSLAM | KIT Huber | Distance-aware |
|---|---:|---:|---:|
| Repeated distant swaps · 123 cases | 178.94 cm | 15.11 cm | **8.99 cm** |
| Single-frame swaps · 125 cases | 94.27 cm | 7.31 cm | **5.64 cm** |
| Clean · 125 cases | **4.47 cm** | 4.54 cm | 4.68 cm |
| Frame drift · 116 cases | **41.17 cm** | 41.31 cm | 44.53 cm |
| Map RMSE · 970 cases | 66.64 cm | 15.76 cm | **15.12 cm** |
| Vehicle position RMSE · 970 cases | 68.98 cm | 15.59 cm | **14.61 cm** |
| GN convergence · 1,000 cases | **100.0%** | 99.7% | 97.3% |

Scenario rows report mean map RMSE. Error comparisons use only cases where all three models converged. [All eight scenarios](results/benchmarks/scenario_comparison.csv) · [Model means](results/benchmarks/model_comparison.csv) · [Convergence counts](results/benchmarks/convergence.csv)

**[490 m replay](https://ihave2brush.github.io/fsae-graphslam-trust/?case=circuit)** · The featured run improved 79.8% against KIT Huber (28.39 to 5.74 cm). Four of five repeated-swap runs improved, with a 25.0% reduction in mean error.

Across all eight scenarios on this circuit, the distance-aware model narrowly led KIT Huber on 34 jointly converged laps (21.46 vs. 21.51 cm). Including the last estimates from six runs that hit the 240-iteration limit reversed the ranking. KIT Huber had lower mean error across all 40 laps (23.41 vs. 25.39 cm) and converged on every lap. [First-lap results](results/benchmarks/full_circuit.csv)

### Ablation study

**Does the range penalty explain the gain?** On 101 new-seed cases where five models converged, the fixed-penalty robust model averaged 10.51 cm versus 11.33 cm for the tuned sigmoid. The comparison with Huber alone cannot isolate the effect of range weighting. [New-seed holdout data](results/inputs/holdout.csv)

## Solver comparison

GN and sequential quadratic programming (SQP) both converged on 54/54 short segments. Levenberg–Marquardt (LM) converged on 13/54. On those **13 shared segments**, median solve times were **10.09 ms for GN**, 20.47 ms for LM and 185.52 ms for SQP. These desktop timings include initialization and setup. On-vehicle latency remains untested. [Timing data](results/benchmarks/solver_comparison.csv)

## Where to start in the code

- [`trust.py`](src/fsae_graphslam/trust.py) — Observation weights, analytical elimination and GN, LM and SQP solvers
- [`core.py`](src/fsae_graphslam/core.py) — Graph linearization and residuals
- [`trust_data.py`](src/fsae_graphslam/trust_data.py) — Simulated measurements and ID swaps
- [`trust_eval.py`](src/fsae_graphslam/trust_eval.py) — Evaluation and convergence tracking
- [`trackdrive.py`](src/fsae_graphslam/trackdrive.py) — First-lap simulation
- [`build_benchmark.py`](tools/build_benchmark.py) — Paired comparisons and table regeneration

## Quick start

Check all five tables and the replay checkpoints with Python 3.11–3.12 from the repository root.

```bash
python3 tools/build_benchmark.py --check
python3 tools/verify_replay.py
```

To solve the example from simulated measurements and verify the exported replays on Linux, use the locked environment.

```bash
uv sync --locked
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q tests/test_portfolio.py tests/test_replay.py tests/test_distribution.py
```

The repository includes the source CSVs, five replays and selected regression fixtures. [Benchmark data](results/README.en.md) · [Source manifest](results/manifests/source.json)
