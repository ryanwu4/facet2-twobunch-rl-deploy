"""The sim gate: paired trials on held-out plants (seeds 2026+, never used in training or validation).

  python gate.py --policy export/rl_movers_v1 --n 1000 --out gate_movers_v1

Methods, each on the same episode (same plant, same detune, same noise at the same scan index, same actuator errors at
the same write index):
  model     deploy correct() with the model's response ("model start + updates")
  measured  deploy calibrate() (16 runs) then correct() with its response ("measured response")
  oracle    deploy correct() with the true response (what correct()'s rules can reach at best)
  rl        the exported numpy proposer in correct()'s loop (trials.loop, floor stops on: the same stop rules)
  rl_init   the Kalman model step alone, no network (--kalman, default export/kalman_movers_v2), in the same loop: what
            training added (row rl-rl_init)

Strata: nominal (x/÷1.6, 30 deg, 12.5 % flips, 5 % x5 tails), design (x/÷2, 45 deg, 25 % flips), S1 unrelated to
the model (S1 columns random within their plane), exact model; ledger starts (the return test: detune 2 axes
0.2-0.4 mm from the reference) and, for nominal, hidden starts (the reference elsewhere: the leak check).

Scoring (fixed before the first held-out run): a trial's score is its scans if correct()'s stop says within
tolerance (mean of two scans), else 11 (censored: worse than any success). Failure = not within. Pass, per arm, against
model start: on the pooled ledger strata (nominal, design, S1 unrelated) and in each of them, the paired mean score
difference (rl - model) has its 95 % bootstrap upper bound below +0.3 scans, and the failure rate is no higher (point
estimate) with the difference's 95 % upper bound below +2 points. The noise-floor stops, the true distance at the end
and measured / oracle are reported beside it.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

import common as C

STRATA = {"nominal": ("NOMINAL", "ledger"), "nominal_hidden": ("NOMINAL", "hidden"), "design": ("DESIGN", "ledger"),
          "s1_unrelated": ("S1_UNRELATED", "ledger"), "exact": ("EXACT", "ledger"),
          # extra rows for Ryan's S1 decision (coordinator 12-14), not in the pass rule:
          "s1_sign": ("S1_SIGN", "ledger"),
          "s1_trusted": ("S1_TRUSTED", "ledger"),        # signs 50/50, S1 size x/÷1.3 and 15 deg, S2 as measured
          "s2_measured": ("S2_MEASURED", "ledger"),      # S1 as s1_sign, S2 at the 12-04 measured error
          "s2_nominal": ("S2_NOMINAL", "ledger"),        # S1 exact, S2 nominal (diagnosis ladder rung ii)            # S1 columns' signs 50/50, sizes x/÷2
          "s2_only": ("NOMINAL", "ledger")}            # S2 axes detuned and corrected, S1 left out
S2_AXES = ["S2EL_y", "S2ER_y", "S2_opp_x"]
S1_AXES = ["S1EL_x", "S1EL_y", "S1ER_x", "S1ER_y"]
GATE_STRATA = ("nominal", "design", "s1_unrelated")


def _work(args):
    stratum, idx, policy, n, seed, methods, models, kalman, policy2 = args
    C.threads(1)
    import plant as PL
    import trials as TR
    sys.path.insert(0, str(C.HERE / "export"))
    import sx_rl_policy as SXP
    from export_policy import Adapter
    rand, kind = STRATA[stratum]
    s2 = stratum == "s2_only"
    pool_ = [C.AXIS_NAMES.index(a) for a in S2_AXES] if s2 else None
    mlist = C.load_models(models)
    cols = np.array([m["R"] @ C.A_AXES for m in mlist])               # (states, 12, 7): the grid's axis columns
    R_med = np.median(cols, axis=0)                                    # a fixed prior: no state pick
    grid_cov = np.array([np.cov(cols[:, :, j].T) for j in range(cols.shape[2])])   # (7, 12, 12) spread over the grid
    P = PL.sample(mlist, n, seed=seed, rand=getattr(PL, rand), kind=kind, detune_pool=pool_)
    out = []
    for i in idx:
        row = {"stratum": stratum, "i": int(i), "model_name": mlist[int(P["model"][i])]["name"]}
        for m in methods:
            if m in ("model", "measured", "oracle"):
                r = TR.run_correct(P, i, m, axes=S2_AXES if s2 else None)
                r.pop("R_cal", None)
            elif m == "rl":
                r = TR.run_policy(P, i, Adapter(SXP.Proposer(policy, P["Rm"][i] @ C.A_AXES, P["noise_est"][i])),
                                  floor_stop=True, frozen=S1_AXES if s2 else None)
            elif m == "rl2_nors":             # the second policy without correct()'s "R dx below the noise" stop
                R2 = np.load(Path(policy2) / "grid_prior.npz")["R"]
                ad = Adapter(SXP.Proposer(policy2, R2, P["noise_est"][i]))

                class NoR:                    # no R attribute: loop() then skips that stop (floor verdict, limit stay)
                    start, again, propose, observe = ad.start, ad.again, ad.propose, ad.observe
                r = TR.run_policy(P, i, NoR(), floor_stop=True, frozen=S1_AXES if s2 else None)
            elif m == "rl2":                  # a second policy; a from-scratch one gets the grid median as its R
                man = json.loads((Path(policy2) / "policy.json").read_text())
                R2 = (np.load(Path(policy2) / "grid_prior.npz")["R"] if man.get("base") == "none"
                      else P["Rm"][i] @ C.A_AXES)
                r = TR.run_policy(P, i, Adapter(SXP.Proposer(policy2, R2, P["noise_est"][i])),
                                  floor_stop=True, frozen=S1_AXES if s2 else None)
            elif m in ("kalman_grid", "rl_grid"):
                folder = C.HERE / "export" / (kalman if m == "kalman_grid" else policy)
                r = TR.run_policy(P, i, Adapter(SXP.Proposer(folder, R_med, P["noise_est"][i], extra_cov=grid_cov)),
                                  floor_stop=True, frozen=S1_AXES if s2 else None)
            elif m == "rl_init":
                r = TR.run_policy(P, i, Adapter(SXP.Proposer(C.HERE / "export" / kalman,
                                                             P["Rm"][i] @ C.A_AXES, P["noise_est"][i])),
                                  floor_stop=True, frozen=S1_AXES if s2 else None)
            row[m] = r
        out.append(row)
    return out


def replica_check(n: int = 40) -> int:
    """trials.loop() with correct()'s own solve + Broyden must reproduce the live deploy correct() trial for trial (same
    scans, verdict, stop and end point): otherwise the RL arm isn't being run under correct()'s rules."""
    import plant as PL
    import trials as TR
    bad = 0
    for rn, kind in (("NOMINAL", "ledger"), ("DESIGN", "hidden")):
        P = PL.sample(C.load_models("standin"), n, seed=77, rand=getattr(PL, rn), kind=kind)
        for i in range(n):
            a = TR.run_correct(P, i, "model")
            b = TR.run_policy(P, i, TR.LSQProposer(P["Rm"][i] @ C.A_AXES))
            if not (a["scans"] == b["scans"] and a["within"] == b["within"] and a["stop"][:12] == b["stop"][:12]
                    and abs(a["true_miss"] - b["true_miss"]) <= 1e-6 * max(1.0, a["true_miss"])):
                bad += 1
    return bad


def score(r):
    return r["scans"] if r["within"] else 11


def boot(x, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    means = rng.choice(x, (n, len(x))).mean(1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarise(rows, methods):
    res = {}
    for m in methods:
        s = np.array([score(r[m]) for r in rows])
        w = np.array([r[m]["within"] for r in rows])
        fl = np.array([r[m]["stop"].startswith("the noise floor") for r in rows])
        res[m] = {"n": len(rows), "within": float(w.mean()), "floor_stop": float(fl.mean()),
                  "other_fail": float((~w & ~fl).mean()),
                  "true_within": float(np.mean([r[m]["true_within"] for r in rows])),
                  "true_miss_median": float(np.median([r[m]["true_miss"] for r in rows])),
                  "score_median": float(np.median(s)), "score_p90": float(np.percentile(s, 90)),
                  "score_mean": float(s.mean()),
                  "scans_if_within_median": float(np.median([r[m]["scans"] for r in rows if r[m]["within"]]))
                  if w.any() else None,
                  "minutes_median": float(np.median([r[m]["minutes"] for r in rows]))}
    for base in ("model", "measured", "rl_init", "rl"):
        for m in ("rl", "rl2", "rl2_nors", "rl_init", "oracle", "measured", "kalman_grid", "rl_grid"):
            if m == base or m not in methods or base not in methods:
                continue
            if (base == "rl_init" and m not in ("rl", "rl2", "rl2_nors", "kalman_grid")) or \
                    (base == "rl" and m not in ("rl_grid", "rl2", "rl2_nors")):
                continue
            both = [r for r in rows if r[m]["within"] and r[base]["within"]]
            sw = boot([r[m]["scans"] - r[base]["scans"] for r in both], seed=3) if len(both) > 5 else None
            d = np.array([score(r[m]) - score(r[base]) for r in rows])
            fd = np.array([float(not r[m]["within"]) - float(not r[base]["within"]) for r in rows])
            tw = np.array([float(r[m]["true_within"]) - float(r[base]["true_within"]) for r in rows])
            res[f"{m}-{base}"] = {"score_diff": boot(d), "fail_diff": boot(fd, seed=1), "true_within_diff": boot(tw, seed=2),
                                  "better": float((d < 0).mean()), "worse": float((d > 0).mean()),
                                  "scans_diff_both_within": sw, "n_both_within": len(both)}
    return res


def verdict(summ):
    out = {}
    for arm in ("rl", "rl_init"):
        ok, why = True, []
        for st in ("pooled",) + GATE_STRATA:
            if st not in summ:
                ok, why = False, why + [f"{st}: not run"]
                continue
            k = summ[st].get(f"{arm}-model")
            if k is None:
                continue
            m, lo, hi = k["score_diff"]
            fm, flo, fhi = k["fail_diff"]
            good = hi < 0.3 and fm <= 0 and fhi < 0.02
            ok &= good
            why.append(f"{st}: score diff {m:+.2f} [{lo:+.2f}, {hi:+.2f}], fail diff {fm:+.3f} [{flo:+.3f}, {fhi:+.3f}]"
                       f" -> {'ok' if good else 'NOT'}")
        out[arm] = {"pass": bool(ok), "detail": why}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--strata", default=",".join(STRATA))
    ap.add_argument("--methods", default="model,measured,oracle,rl,rl_init")
    ap.add_argument("--seed0", type=int, default=2026)
    ap.add_argument("--models", default="standin", help="standin | library:grid | library:random")
    ap.add_argument("--kalman", default="kalman_movers_v2", help="the export run as rl_init (the Kalman step alone)")
    ap.add_argument("--policy2", default=None, help="a second policy, run as method rl2")
    a = ap.parse_args()
    methods = a.methods.split(",")
    t0 = time.time()
    import fake_deploy as FD
    bad = replica_check()
    print(f"replica check against the live correct(): {bad} mismatches in 80 trials; sextupoles.py function hashes "
          f"{FD.LIVE_HASHES.get('correct')} / {FD.LIVE_HASHES.get('verdict')} / {FD.LIVE_HASHES.get('tolerance')}")
    if bad:
        raise SystemExit("the loop no longer mirrors the deploy correct(): fix trials.loop() first")
    jobs = []
    for j, st in enumerate(a.strata.split(",")):
        idx = np.arange(a.n)
        for chunk in np.array_split(idx, a.procs):
            jobs.append((st, chunk, str(C.HERE / a.policy), a.n, a.seed0 + 100 * j, methods, a.models, a.kalman,
                         str(C.HERE / a.policy2) if a.policy2 else None))
    with mp.get_context("fork").Pool(a.procs) as pool:
        rows = [r for part in pool.map(_work, jobs) for r in part]
    by = {}
    for r in rows:
        by.setdefault(r["stratum"], []).append(r)
    summ = {st: summarise(v, methods) for st, v in by.items()}
    for st in GATE_STRATA:                     # the models never seen in training (library grid: final1204)
        sub = [r for r in by.get(st, []) if "final1204" in r["model_name"]]
        if sub and len(sub) < len(by[st]):
            summ[f"{st}@final1204"] = summarise(sub, methods)
    pooled = [r for st in GATE_STRATA if st in by for r in by[st]]
    if pooled:
        summ["pooled"] = summarise(pooled, methods)
    v = verdict(summ)
    out = C.HERE / "runs" / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "rows.json").write_text(json.dumps(rows))
    (out / "summary.json").write_text(json.dumps({"args": vars(a), "summary": summ, "verdict": v,
                                                  "deploy_hashes": FD.LIVE_HASHES,
                                                  "minutes": (time.time() - t0) / 60}, indent=1))
    for st, s in summ.items():
        print(f"== {st}")
        for m in methods:
            x = s[m]
            print(f"  {m:9s} within {x['within']:.3f} floor {x['floor_stop']:.3f} fail {x['other_fail']:.3f} "
                  f"true_within {x['true_within']:.3f}  score med {x['score_median']:.0f} p90 {x['score_p90']:.0f} "
                  f"mean {x['score_mean']:.2f}  scans|within {x['scans_if_within_median']}")
        for k in [k for k in s if "-" in k]:
            d = s[k]
            print(f"  {k:16s} score {d['score_diff'][0]:+.2f} [{d['score_diff'][1]:+.2f},{d['score_diff'][2]:+.2f}] "
                  f"fail {d['fail_diff'][0]:+.3f} [{d['fail_diff'][1]:+.3f},{d['fail_diff'][2]:+.3f}] "
                  f"better {d['better']:.2f} worse {d['worse']:.2f}" + (
                      f"  scans|both within {d['scans_diff_both_within'][0]:+.2f} [{d['scans_diff_both_within'][1]:+.2f},"
                      f"{d['scans_diff_both_within'][2]:+.2f}] n {d['n_both_within']}" if d.get("scans_diff_both_within") else ""))
    print(json.dumps(v, indent=1))
    print(f"{(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
