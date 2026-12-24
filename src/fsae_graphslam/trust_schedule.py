"""Fixed jobs, one-factor contrasts and development-only selection."""

from statistics import median

from .trust_plan import PLAN, candidates, graphs

FIXED = PLAN["fixed"]


def settings_for(model, chosen):
    if model == "M4":
        return chosen["M4"]
    if model == "M5":
        return chosen["M5"]
    keys = {
        "M4b": ["phi0", "epsilon"],
        "M2b": ["epsilon", "gamma", "r0"],
        "M3": ["epsilon", "gamma", "r0"],
    }.get(model, [])
    return FIXED | {k: chosen["M5"][k] for k in keys}


def jobs(stage, chosen=None):
    if stage == "D2":
        for model, label, p in candidates():
            if label != "fixed":
                yield model, "LM", label, p
        return
    for model in PLAN["models"]:
        for method in PLAN["methods"]:
            if stage != "D3":
                yield model, method, "fixed", FIXED
            if stage != "D1":
                yield model, method, "selected", settings_for(model, chosen)


def select(rows):
    """Rows are keyed by development graph and (model, setting), LM only."""
    development = set(graphs("D"))
    if set(rows) != development:
        raise ValueError("expected complete development partition")
    groups = {case: sorted(g for g in development if g[1] == case) for case in PLAN["scenarios"]}

    def paired(keys, index):
        return [(rows[g][index], rows[g]["M2", "fixed"]) for g in keys]

    def aggregate(pairs, fn):
        # sorted keys are ordered by geometry, then seed
        return median(sum(fn(a, b) for a, b in pairs[i::3]) / 3 for i in range(3))

    decisions = {}
    scores = []
    for model, label, p in candidates():
        idx = model, label
        reasons = []
        for case, keys in groups.items():
            pair = paired(keys, idx)
            if sum("position" not in a for a, b in pair) > sum(
                "position" not in b for a, b in pair
            ):
                reasons.append(case + ":full")
            if sum(a["failed"] for a, b in pair) > sum(b["failed"] for a, b in pair):
                reasons.append(case + ":prefix")
        clean = paired(groups["clean"], idx)
        burst = paired(groups["burst"], idx)
        complete = all("position" in r for pair in clean + burst for r in pair)
        if not complete or any(
            r[k] is None for pair in clean for r in pair for k in ("confirmed_m", "success")
        ):
            reasons.append("incomplete")
        else:
            for key, bound, sign in (
                ("position", 0.005, 1),
                ("map", 0.005, 1),
                ("confirmed_m", 0.3, -1),
                ("success", 0.02, -1),
            ):
                if aggregate(clean, lambda a, b, k=key: a[k] - b[k]) * sign > bound:
                    reasons.append("clean:" + key)
        score = (
            aggregate(burst, lambda a, b: 100 * (a["position"] + a["map"])) if complete else None
        )
        scores.append(dict(model=model, label=label, params=p, score_cm=score, excluded=reasons))
    for model in PLAN["sensitivity"]:
        valid = [s for s in scores if s["model"] == model and not s["excluded"]]
        decisions[model] = min(valid, key=lambda s: s["score_cm"]) if valid else None
    chosen = {m: d["params"] if d else FIXED for m, d in decisions.items()}
    return dict(chosen=chosen, decisions=decisions, candidates=scores)
