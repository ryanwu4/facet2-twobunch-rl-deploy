"""Export a trained checkpoint to export/<name>/ (policy.json + weights.npz) for export/sx_rl_policy.py, and check the
numpy proposer against the torch pieces on states from numpy rollouts (inputs and proposals equal to float precision).

  python export_policy.py --run m1 --ckpt best.pt --name rl_movers_v1
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import torch

import common as C
import plant as PL
import policy as POL
import trials as TR

sys.path.insert(0, str(C.HERE / "export"))
import sx_rl_policy as SXP  # noqa: E402


def export(state: dict, hidden: int, folder, meta: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    arrays, layers = {"in_scale": state["in_scale"].cpu().numpy()}, []
    lin = sorted({k.rsplit(".", 1)[0] for k in state if k.startswith("body.") and k.endswith(".weight")},
                 key=lambda s: int(s.split(".")[1]))
    for i, name in enumerate(lin):
        arrays[f"w{i}"], arrays[f"b{i}"] = state[name + ".weight"].cpu().numpy(), state[name + ".bias"].cpu().numpy()
        layers += [{"type": "linear", "weight": f"w{i}", "bias": f"b{i}"}, {"type": "elu"}]
    arrays["w_out"], arrays["b_out"] = state["head.weight"].cpu().numpy(), state["head.bias"].cpu().numpy()
    layers.append({"type": "linear", "weight": "w_out", "bias": "b_out"})
    np.savez(folder / "weights.npz", **{k: v.astype(np.float64) for k, v in arrays.items()})
    manifest = {"axes": C.AXIS_NAMES, "features": C.FEATURES, "step": POL.STEP, "lambda": POL.LAMBDA,
                "span": [C.STEPS[a] for a in C.AXIS_NAMES], "weights": C.W.tolist(), "sdelta": C.SDELTA,
                "tolerance_floor": C.TOLERANCE.tolist(), "history": POL.NH, "max_scans": C.MAX_SCANS,
                "kalman": POL.KALMAN, "clip": POL.CLIP, "marquardt": POL.MARQUARDT,
                "n_inputs": int(arrays["in_scale"].shape[0]), "network": layers, **meta}
    (folder / "policy.json").write_text(json.dumps(manifest, indent=1))


class Adapter:
    """export.Proposer in trials.loop()'s interface, recording each proposal's raw state for the parity check."""

    def __init__(self, p: SXP.Proposer):
        self.p, self.records, self.obs = p, [], []

    def start(self, f, target, tol, x, lo, hi):
        self.p.start(f, target, x, lo, hi)

    def again(self, f2):
        self.p.again(f2)

    def propose(self, f, x, lo, hi):
        v, dxm, lo_d, hi_d = self.p.inputs(f, x, lo, hi)
        dx = self.p.propose(f, x, lo, hi)
        self.records.append(dict(f=np.array(f), x=np.array(x), lo=np.array(lo), hi=np.array(hi), R=self.p.R.copy(),
                                 lam=self.p.lam, hist=self.p.hist.copy(), tgt=self.p.target.copy(), v=v, dx=dx,
                                 scans=self.p.scans, rev=self.p.reverted, two=self.p.two, tol=self.p.tol.copy()))
        return dx

    def observe(self, dx, df, f_new, worse):
        self.obs.append((np.array(dx, float), np.array(df, float)))
        self.p.observe(dx, df, worse)

    @property
    def R(self):
        return self.p.R

    @property
    def base(self):
        return self.p.base


def parity(net, folder, n=40, seed=77) -> float:
    """Max |dx_numpy - dx_torch| over the proposals of n numpy rollouts (nominal plants), the torch side rebuilt from
    each proposal's raw state through policy.py's own functions."""
    P = PL.sample(C.load_models(), n, seed=seed, rand=PL.NOMINAL, kind="ledger")
    worst = 0.0
    W = torch.tensor(C.W, dtype=torch.float64)
    netd = net.double().cpu()
    for i in range(n):
        ad = Adapter(SXP.Proposer(folder, P["Rm"][i] @ C.A_AXES, P["noise_est"][i]))
        TR.run_policy(P, i, ad)
        for r in ad.records:
            t = lambda a: torch.tensor(np.asarray(a, float), dtype=torch.float64)[None]   # noqa: E731
            tol = t(r["tol"])[0]
            x, lo, hi = t(r["x"]), t(r["lo"]), t(r["hi"])
            lo_d = torch.maximum(lo - x, torch.full_like(x, -POL.STEP))
            hi_d = torch.minimum(hi - x, torch.full_like(x, POL.STEP))
            e = t(r["f"]) - t(r["tgt"])
            dxm = POL.model_step_t(t(r["R"]), e, W, torch.tensor([r["lam"]], dtype=torch.float64), POL.SPAN.double(),
                                   lo_d, hi_d, marquardt=POL.MARQUARDT)
            pred = (t(r["R"]) @ dxm[..., None])[..., 0] / tol
            flags = torch.tensor([[r["scans"] / C.MAX_SCANS, r["rev"], r["two"]]], dtype=torch.float64)
            obs = POL.build_obs(e / tol, dxm, pred, t(r["hist"]), torch.clamp(hi - x, 0, POL.STEP) / POL.STEP,
                                torch.clamp(x - lo, 0, POL.STEP) / POL.STEP, flags)
            with torch.no_grad():
                dx = POL.act(netd, obs, dxm, lo_d, hi_d)[0].numpy()
            worst = max(worst, float(np.abs(obs[0].numpy() - r["v"]).max()), float(np.abs(dx - r["dx"]).max()))
        # the Kalman update: torch replay of the same observations against the numpy posterior
        sig = torch.tensor(P["noise_est"][i], dtype=torch.float64)[None]
        pa, pb = POL.prior_ab(ad.p.kal, C.AXIS_NAMES)
        th, S = POL.kalman_init(torch.tensor(P["Rm"][i] @ C.A_AXES, dtype=torch.float64)[None], sig, pa, pb,
                                POL.KALMAN["tau"])
        for dxo, dfo in ad.obs:
            th, S = POL.kalman_update(th, S, torch.tensor(dxo)[None], torch.tensor(dfo)[None], sig,
                                      POL.KALMAN["s_obs"], torch.ones(1, dtype=torch.bool))
        R_t = (th[0].T * sig[0][:, None]).numpy()
        worst = max(worst, float(np.abs(R_t - ad.p.R).max() / (np.abs(ad.p.R).max() + 1e-9)))
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--name", required=True)
    ap.add_argument("--hidden", type=int, default=256)
    a = ap.parse_args()
    state = torch.load(C.HERE / "runs" / a.run / a.ckpt, map_location="cpu")
    folder = C.HERE / "export" / a.name
    export(state, a.hidden, folder, {"run": a.run, "checkpoint": a.ckpt})
    net = POL.Net(POL.n_inputs(), hidden=a.hidden)
    net.load_state_dict(state)
    print(f"{folder}: parity max |numpy - torch| = {parity(net, folder):.2e}")


if __name__ == "__main__":
    main()
