import json
from time import perf_counter

from fsae_graphslam.core import initialize, optimize
from fsae_graphslam.simulation import errors, modes, rms, simulate, variants

for variant in variants:
    for mode in modes:
        for seed in [11, 23, 47]:
            d, truth = simulate(variant, mode, seed)
            start = perf_counter()
            initial = initialize(d)
            init_s = perf_counter() - start
            for method in ["Odometry", "GN", "LM"]:
                info = dict(reason="integrated", seconds=0)
                x = initial
                if method != "Odometry":
                    x, info = optimize(d, initial, method)
                err = errors(d, x, truth)
                if method == "Odometry":
                    err = err[:2]
                print(
                    json.dumps(
                        dict(
                            dataset=d.dataset_id,
                            K=len(d.obs),
                            L=d.count,
                            method=method,
                            init_s=init_s,
                            rmse=list(map(rms, err)),
                            errors=[v.tolist() for v in err],
                            **info,
                        )
                    ),
                    flush=True,
                )
