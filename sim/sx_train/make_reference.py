"""Reference inputs and outputs of an exported proposer, for the deploy side's integration test: a few simulated
corrections (correct()'s loop, trials.loop / joint.loop_joint) with every hook call recorded, its arguments and the
proposer's answer. A runner that reproduces export/<name>/reference.json call by call (to 1e-9) is the exported one.

  python make_reference.py --name rl_movers_v1 [--joint] [--models standin]
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

import common as C
import plant as PL
import trials as TR

sys.path.insert(0, str(C.HERE / "export"))


class Recorder:
    def __init__(self, p):
        self.p, self.calls = p, []

    def _log(self, name, args, out=None):
        self.calls.append({"call": name, "args": {k: np.asarray(v, float).tolist() for k, v in args.items()},
                           **({"out": np.asarray(out, float).tolist()} if out is not None else {})})

    def start(self, f, target, *rest):
        x, lo, hi = rest[-3:]
        self._log("start", dict(f=f, target=target, x=x, lo=lo, hi=hi))
        self.p.start(f, target, x, lo, hi)

    def again(self, f2):
        self._log("again", dict(f2=f2))
        self.p.again(f2)

    def propose(self, f, x, lo, hi):
        out = self.p.propose(f, x, lo, hi)
        self._log("propose", dict(f=f, x=x, lo=lo, hi=hi), out)
        return out

    def observe(self, dx, df, f_new, worse):
        self._log("observe", dict(dx=dx, df=df, worse=float(worse)))
        self.p.observe(dx, df, worse)

    @property
    def R(self):
        return self.p.R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--joint", action="store_true")
    ap.add_argument("--models", default="standin")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--gridprior", action="store_true", help="the fixed grid-median prior (R_model None on the deploy "
                    "side): writes grid_prior.npz and reference_gridprior.json")
    a = ap.parse_args()
    folder = C.HERE / "export" / a.name
    P = PL.sample(C.load_models(a.models), a.n, seed=4242, rand=PL.NOMINAL, kind="ledger", joint=a.joint,
                  strength_detune=a.joint)
    episodes = []
    if a.gridprior:
        if (folder / "grid_prior.npz").exists():           # as exported (a from-scratch policy: its training median)
            g = np.load(folder / "grid_prior.npz")
            R_med, gcov = g["R"], g["cov"]
        else:
            cols = np.array([m["R"] @ C.A_AXES for m in C.load_models(a.models)])
            R_med, gcov = np.median(cols, axis=0), np.array([np.cov(cols[:, :, j].T) for j in range(cols.shape[2])])
            np.savez(folder / "grid_prior.npz", R=R_med, cov=gcov)
    for i in range(a.n):
        if a.joint:
            import joint as JT
            import sx_rl_joint as SXJ
            R = JT.model_joint(P, i)
            rec = Recorder(SXJ.JointProposer(folder, R, P["noise_est"][i]))
            res = JT.run_joint(P, i, rec)
        else:
            import sx_rl_policy as SXP
            if a.gridprior:
                R = None
                rec = Recorder(SXP.Proposer(folder, R_med, P["noise_est"][i], extra_cov=gcov))
            else:
                # a policy reading the S1 signs from its R gets a calibration's stand-in: the true response
                sb = json.loads((folder / "policy.json").read_text()).get("sign_bits")
                R = TR._setup(P, i).R_axes_true() if sb else P["Rm"][i] @ C.A_AXES
                rec = Recorder(SXP.Proposer(folder, R, P["noise_est"][i]))
            res = TR.run_policy(P, i, rec)
        episodes.append({"R_model": None if R is None else R.tolist(), "noise": P["noise_est"][i].tolist(), "calls": rec.calls,
                         "result": {k: v for k, v in res.items() if not isinstance(v, np.ndarray)}})
    doc = {"policy": a.name, "features": C.FEATURES,
           "actuators": C.JOINT_AXES if a.joint else C.AXIS_NAMES,
           "how": "Per episode: p = Proposer(folder, R_model, noise); replay 'calls' in order; each 'propose' must "
                  "return 'out' (to 1e-9). 'start' args x, lo, hi are correct()'s where() / _bounds() values.",
           "episodes": episodes}
    (folder / ("reference_gridprior.json" if a.gridprior else "reference.json")).write_text(json.dumps(doc))
    # replay check
    worst = 0.0
    for ep in episodes:
        if a.joint:
            p = SXJ.JointProposer(folder, np.array(ep["R_model"]), np.array(ep["noise"]))
        elif a.gridprior:
            p = SXP.Proposer(folder, R_med, np.array(ep["noise"]), extra_cov=gcov)
        else:
            p = SXP.Proposer(folder, np.array(ep["R_model"]), np.array(ep["noise"]))
        for c in ep["calls"]:
            g = {k: np.array(v) for k, v in c["args"].items()}
            if c["call"] == "start":
                p.start(g["f"], g["target"], g["x"], g["lo"], g["hi"])
            elif c["call"] == "again":
                p.again(g["f2"])
            elif c["call"] == "propose":
                worst = max(worst, float(np.abs(p.propose(g["f"], g["x"], g["lo"], g["hi"]) - np.array(c["out"])).max()))
            else:
                p.observe(g["dx"], g["df"], bool(g["worse"]))
    print(f"{folder}{' (grid prior)' if a.gridprior else ''}: {len(episodes)} episodes, "
          f"{sum(len(e['calls']) for e in episodes)} calls; replay max diff {worst:.1e}")


if __name__ == "__main__":
    main()
