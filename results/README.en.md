# Benchmark evidence

[Project](../README.md) · [繁體中文](README.md)

M1 is standard GraphSLAM, M2 is KIT Huber and M5-CAL is the tuned distance-aware model. Each layout, scenario and seed combination has equal weight. Accuracy uses the arithmetic mean of per-graph RMSE. Timing uses the median.

| Table | Population and interpretation |
|---|---|
| [Model comparison](benchmarks/model_comparison.csv) | 970 jointly converged GN cases. Map and position errors are in cm. |
| [Scenarios](benchmarks/scenario_comparison.csv) | Each scenario uses its own common subset. A negative reduction means higher error than Huber. |
| [Convergence](benchmarks/convergence.csv) | 1,000 cases per solver including failures. GN and LM have 970 and 386 shared successes respectively. |
| [Solvers](benchmarks/solver_comparison.csv) | 13 shared valid segments among 54, paired by frame count as well. SQP uses SLSQP. Efficiency measures fractional cost reduction per second. |
| [First lap](benchmarks/full_circuit.csv) | 34 shared successes and all 40 laps. Timing measures the final full-graph solve on shared successes. |

## Rebuild and inspect

Run `python3 tools/build_benchmark.py --check` from the root. Omit the flag to write the tables. The builder rejects missing models and duplicate entries.

- [Main](inputs/main.csv) contains 18,000 rows covering nine models and two solvers. The 25 layouts, eight scenarios and five seeds include tuning cases. Avoid timing comparisons across batches.
- [Solver](inputs/solver.csv) uses the median of three single-core runs after one warm-up. The valid flag identifies successful, stable runs.
- [Circuit](inputs/circuit.csv) uses map_cm, including the last estimates of six runs capped at 240 iterations. The diagnostic final_map_cm uses an extended budget and is excluded.
- [Holdout](inputs/holdout.csv) is checked separately by `python -m pytest -q tests/test_distribution.py`. Of 120 new-seed graphs, 101 converged for all five methods. Fixed penalty averaged 10.51 cm and the tuned model 11.33 cm. The latter won 23 pairs.

The [source manifest](manifests/source.json) records paths, code baseline revision and SHA-256 digests. The `files` section records imported files and `distribution_overrides` records edits to imported files.
