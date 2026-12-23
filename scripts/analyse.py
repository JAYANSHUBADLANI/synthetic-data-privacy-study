"""Turn the cached grid into result tables and judge the three claims.

Usage: python scripts/analyse.py [--grid NAME] [--out FOLDER] [--workers N]
"""
import argparse
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm, spearmanr

from synthpriv.analysis import bootstrap_advantage, interval, resample, weighted_ap
from synthpriv.attacks import advantage, calibrated_scores, tpr_at_fpr
from synthpriv.grid import Bench, Cell, cells, load_config, load_table
from synthpriv.paths import CACHE, RESULTS, ROOT


def load(folder, cell, cfg):
    with np.load(folder / f"{cell.name}__{cell.key(cfg)}.npz") as z:
        return {k: z[k] for k in z.files}


def rare_records(schema, pool, records, share):
    """Records holding any category that fewer than ``share`` of the pool hold."""
    out = np.zeros(len(records), dtype=bool)
    for j in schema.cat_idx:
        count = np.bincount(pool[:, j].astype(int), minlength=schema.columns[j].n_fine)
        out |= count[records[:, j].astype(int)] < share * len(pool)
    return out


def attack_scores(folder, cell, shadow_cell, cfg, members):
    """Calibrated score of every record in every fit of ``cell``."""
    shadows = load(folder, shadow_cell, cfg)["features"]
    own = cell == shadow_cell
    target = shadows if own else load(folder, cell, cfg)["features"]
    masks = members[: len(shadows)]
    score = np.stack([calibrated_scores(target[f], shadows, masks, f if own else None) for f in range(len(target))])
    return score, target[:, :, 0].astype(float)


_SHARED = {}


def shared(configuration, cfg):
    """What the cells of one configuration have in common, kept for the next cell in this process."""
    if configuration not in _SHARED:
        _SHARED.clear()
        table, schema = load_table(cfg["configurations"][configuration]["dataset"])
        bench = Bench(configuration, cfg, table, schema)
        n = len(bench.records)
        test = bench.splits.test
        band = cfg["datasets"][cfg["configurations"][configuration]["dataset"]]
        g = schema.index(schema.subgroup)
        codes = np.asarray(schema.columns[g].values)[test[:, g].astype(int)]
        _SHARED[configuration] = {
            "n": n,
            "members": np.stack([bench.members(f)[:n] for f in range(cfg["fits"])]),
            "rare": {k: rare_records(schema, bench.splits.pool, bench.records, cfg[k])
                     for k in ("rare_share", "rare_share_check")},
            "y": test[:, schema.index(schema.target)].astype(int),
            "bands": {b: np.isin(codes, band[f"{b}_band"]) for b in ("small", "large")},
        }
    return _SHARED[configuration]


def cell_job(c, cfg, folder):
    """Attack results and bootstrap draws for one cell. Equal seeds pair the draws across cells."""
    s = shared(c.configuration, cfg)
    reps, seed = cfg["bootstrap"], cfg["seed"]
    m = s["members"][: c.fits]
    base = {"configuration": c.configuration, "setting": c.setting, "fits": c.fits}
    if c.role == "control":
        feats = load(folder, c, cfg)["features"]
        adv = [advantage(calibrated_scores(feats[f], feats, m, f), m[f]) for f in range(c.fits)]
        return None, base | {"check": "positive control", "advantage": np.mean(adv), "smallest_fit": np.min(adv)}, {}
    fits = cfg["fits_large"] if c.configuration == "acs_large" else cfg["fits"]
    score, plain = attack_scores(folder, c, replace(c, role="main", fits=fits), cfg, s["members"])
    est, d = bootstrap_advantage(score, m, reps, seed)
    lo, hi = interval(d)
    if c.role == "null":
        return None, base | {"check": "null fit", "advantage": est, "low": lo, "high": hi, "z": est / d.std()}, {}
    draws = {"advantage": (est, d)}
    data = load(folder, c, cfg)
    plain_est, plain_d = bootstrap_advantage(plain, m, reps, seed)
    p_lo, p_hi = interval(plain_d)
    per_fit = [tpr_at_fpr(score[f], m[f]) for f in range(c.fits)]
    row = base | {
        "generator": c.generator, "epsilon": c.epsilon, "records": s["n"],
        "advantage": est, "advantage_low": lo, "advantage_high": hi,
        "tpr_at_1pct_fpr": np.mean(per_fit), "tpr_fit_se": np.std(per_fit, ddof=1) / np.sqrt(c.fits),
        "distance_only_advantage": plain_est, "distance_only_low": p_lo, "distance_only_high": p_hi,
    } | dict(zip(data["names"], np.nanmean(data["rows"], axis=0)))
    if c.configuration in cfg["main"]:
        for name, flag in s["rare"].items():
            a = bootstrap_advantage(score, m, reps, seed, flag)
            b = bootstrap_advantage(score, m, reps, seed, ~flag)
            draws[name] = (a[0] - b[0], a[1] - b[1])
            row |= {f"{name}_records": int(flag.sum()), f"{name}_advantage": a[0],
                    f"{name}_low": interval(a[1])[0], f"{name}_high": interval(a[1])[1],
                    f"{name}_rest_advantage": b[0]}
    return row, None, draws


def utility_job(c, cfg, folder):
    """Utility intervals for one cell, resampling test rows and fits."""
    s = shared(c.configuration, cfg)
    reps, seed, fits, y = cfg["bootstrap"], cfg["seed"], cfg["utility_fits"], s["y"]
    p = load(folder, c, cfg)["boosting"].astype(float)
    est, d = resample(lambda f, w: weighted_ap(p[f], y, w), fits, len(y), reps, seed)
    draws, rows = {"pr_auc": (est, d)}, []
    if c.role == "main" and c.configuration in cfg["main"]:
        real = load(folder, reference(c.configuration, cfg), cfg)["boosting"].astype(float)
        per_band = {}
        for b, flag in s["bands"].items():
            def loss(f, w, flag=flag):
                gap = (p[f][flag] - y[flag]) ** 2 - (real[f][flag] - y[flag]) ** 2
                return (w[:, flag] @ gap) / np.maximum(w[:, flag].sum(1), 1)
            per_band[b] = resample(loss, fits, len(y), reps, seed)
            rows.append({"configuration": c.configuration, "setting": c.setting, "band": b,
                         "test_rows": int(flag.sum()), "target_share": y[flag].mean(), "brier_loss": per_band[b][0],
                         "low": interval(per_band[b][1])[0], "high": interval(per_band[b][1])[1]})
        draws["band_gap"] = tuple(per_band["small"][i] - per_band["large"][i] for i in (0, 1))
    return rows, draws


def reference(configuration, cfg):
    return Cell(configuration, "real", None, cfg["utility_fits"], "reference")


def reference_row(configuration, cfg, folder):
    ref = load(folder, reference(configuration, cfg), cfg)
    n = min(cfg["attack_records"], cfg["configurations"][configuration]["pool"])
    return {"configuration": configuration, "setting": "real", "fits": cfg["utility_fits"], "records": n} | dict(
        zip(ref["names"], np.nanmean(ref["rows"], axis=0)))


def with_interval(pair):
    lo, hi = interval(pair[1])
    return {"estimate": pair[0], "low": lo, "high": hi}


def verdict(flags):
    return "holds" if all(flags) else "mixed" if any(flags) else "fails"


def judge(settings, checks, draws, cfg):
    null = checks[checks["check"] == "null fit"]
    limit = float(norm.ppf(1 - 0.05 / 2 / len(null)))
    control = checks[checks["check"] == "positive control"]
    out = {"validity": {
        "null_cells": len(null), "largest_abs_z": float(null["z"].abs().max()), "z_limit": limit,
        "null_ok": bool(null["z"].abs().max() < limit),
        "smallest_control_advantage": float(control["advantage"].min()),
        "control_ok": bool(control["advantage"].min() > 0.9),
    }}
    judged = settings[~settings["setting"].str.contains("no_noise") & (settings["setting"] != "real")]
    for metric in ("dcr", "nndr"):
        res = {}
        for c in cfg["main"]:
            t = judged[judged["configuration"] == c]
            res[c] = {"settings": len(t), "spearman": float(spearmanr(-t[metric], t["advantage"])[0])}
        high = [r["spearman"] > 0.8 for r in res.values()]
        res["outcome"] = "fails" if all(high) else "mixed" if any(high) else "holds"
        out[f"claim_1_{metric}"] = res
    pairs = []
    plain = ("marginals", "copula", "tree", "cart")
    for c in cfg["main"]:
        for a in plain:
            for b in plain:
                if a != b:
                    u, v = (with_interval(tuple(draws[c][a, k][i] - draws[c][b, k][i] for i in (0, 1)))
                            for k in ("pr_auc", "advantage"))
                    if u["estimate"] > 0:
                        pairs.append({"configuration": c, "better": a, "worse": b, "utility_gain": u,
                                      "advantage_change": v, "dominates": bool(u["low"] > 0 and v["high"] < 0)})
    out["claim_2"] = {"outcome": "holds" if any(p["dominates"] for p in pairs) else "fails", "pairs": pairs}
    names = [f"private_tree_eps{e}" for e in (1, 2, 4, 8)]
    for part, key in (("3a", "band_gap"), ("3b", "rare_share"), ("3b_check", "rare_share_check")):
        res = {}
        for c in cfg["main"]:
            res[c] = with_interval(tuple(np.mean([draws[c][s, key][i] for s in names], axis=0) for i in (0, 1)))
        res["outcome"] = verdict([res[c]["low"] > 0 for c in cfg["main"]])
        out[f"claim_{part}"] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="grid")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 3))
    args = ap.parse_args()
    out = Path(args.out) if args.out else RESULTS
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    frozen = (RESULTS / "preregistration.sha256").read_text().strip()
    if hashlib.sha256((ROOT / "docs" / "preregistration.md").read_bytes()).hexdigest() != frozen:
        raise SystemExit("docs/preregistration.md differs from the frozen version")
    folder, names = CACHE / args.grid, list(cfg["configurations"])
    grid = cells(cfg)
    scored = [c for c in grid if c.role == "main"] + [reference(c, cfg) for c in names]
    todo = [(cell_job, c) for c in grid] + [(utility_job, c) for c in scored]
    todo.sort(key=lambda j: names.index(j[1].configuration))
    done = dict(zip(todo, Parallel(n_jobs=args.workers, inner_max_num_threads=1)(
        delayed(job)(c, cfg, folder) for job, c in todo)))
    rows, checks, bands, draws = [], [], [], {c: {} for c in names}
    for name in names:
        for c in [c for c in grid if c.configuration == name] + [reference(name, cfg)]:
            row, check, drawn = (reference_row(name, cfg, folder), None, {}) if c.role == "reference" else done[cell_job, c]
            if check:
                checks.append(check)
            if row is None:
                continue
            band, more = done[utility_job, c]
            bands += band
            draws[name] |= {(c.setting, k): v for k, v in (drawn | more).items()}
            lo, hi = interval(more["pr_auc"][1])
            rows.append(row | {"pr_auc_low": lo, "pr_auc_high": hi})
    settings, checks, bands = pd.DataFrame(rows), pd.DataFrame(checks), pd.DataFrame(bands)
    claims = judge(settings, checks, draws, cfg)
    for name, t in (("settings", settings), ("validity_checks", checks), ("subgroups", bands)):
        t.to_csv(out / f"{name}.csv", index=False, float_format="%.6f")
    (out / "claims.json").write_text(json.dumps(claims, indent=2) + "\n")
    print(json.dumps(claims, indent=1))


if __name__ == "__main__":
    main()
