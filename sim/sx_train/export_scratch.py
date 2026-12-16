"""Export a from-scratch movers checkpoint (policy_scratch.py) to export/<name>/ for export/sx_rl_policy.py (base
"none"), with grid_prior.npz (the fixed R for correct()'s "R dx" stop when no model response is given), and check the
numpy runner against torch on numpy rollouts (inputs and proposals).

  python export_scratch.py --run s1 --ckpt best.pt --name sx_movers_scratch_v1
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import torch

import common as C
import plant as PL
import policy_scratch as PS
import trials as TR
from export_policy import Adapter

sys.path.insert(0, str(C.HERE / "export"))
import sx_rl_policy as SXP  # noqa: E402


def export(state, hidden, layers, folder, R_stop, meta):
    folder.mkdir(parents=True, exist_ok=True)
    arrays, net_layers = {"in_scale": state["in_scale"].cpu().numpy()}, []
    lin = sorted({k.rsplit(".", 1)[0] for k in state if k.startswith("body.") and k.endswith(".weight")},
                 key=lambda s: int(s.split(".")[1]))
    for i, name in enumerate(lin):
        arrays[f"w{i}"], arrays[f"b{i}"] = state[name + ".weight"].cpu().numpy(), state[name + ".bias"].cpu().numpy()
        net_layers += [{"type": "linear", "weight": f"w{i}", "bias": f"b{i}"}, {"type": "elu"}]
    arrays["w_out"], arrays["b_out"] = state["head.weight"].cpu().numpy(), state["head.bias"].cpu().numpy()
    net_layers.append({"type": "linear", "weight": "w_out", "bias": "b_out"})
    np.savez(folder / "weights.npz", **{k: v.astype(np.float64) for k, v in arrays.items()})
    np.savez(folder / "grid_prior.npz", R=R_stop, cov=np.zeros((R_stop.shape[1], R_stop.shape[0], R_stop.shape[0])))
    manifest = {"base": "none", "axes": C.AXIS_NAMES, "features": C.FEATURES, "step": PS.STEP, "weights": C.W.tolist(),
                "sdelta": C.SDELTA, "tolerance_floor": C.TOLERANCE.tolist(), "history": PS.NH,
                "max_scans": C.MAX_SCANS, "n_inputs": int(arrays["in_scale"].shape[0]), "network": net_layers, **meta}
    (folder / "policy.json").write_text(json.dumps(manifest, indent=1))


def parity(net, folder, R_stop, n=30, seed=79, sign_bits=False) -> float:
    P = PL.sample(C.load_models("library:grid"), n, seed=seed, rand=PL.S1_SIGN, kind="ledger")
    netd = net.double().cpu()
    worst = 0.0
    for i in range(n):
        R = TR._setup(P, i).R_axes_true() if sign_bits else R_stop     # sign bits read off a (stand-in) calibration
        ad = Adapter(SXP.Proposer(folder, R, P["noise_est"][i]))
        rec = []
        orig = ad.p.propose

        def propose(f, x, lo, hi, w=None, _o=orig, _p=ad.p):
            v, lo_d, hi_d = _p.scratch_inputs(f, x, lo, hi)
            dx = _o(f, x, lo, hi, w)
            rec.append((v, lo_d, hi_d, dx))
            return dx
        ad.p.propose = propose
        ad.propose = lambda f, x, lo, hi: ad.p.propose(f, x, lo, hi)
        TR.run_policy(P, i, ad)
        for v, lo_d, hi_d, dx in rec:
            t = lambda a: torch.tensor(np.asarray(a, float), dtype=torch.float64)[None]   # noqa: E731
            with torch.no_grad():
                dx_t = PS.act(netd, t(v), t(lo_d), t(hi_d))[0].numpy()
            worst = max(worst, float(np.abs(dx_t - dx).max()))
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--name", required=True)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--sign_bits", action="store_true", help="the net takes the four S1 sign bits (train.py --priv sign)")
    a = ap.parse_args()
    state = torch.load(C.HERE / "runs" / a.run / a.ckpt, map_location="cpu")
    R_stop = np.load(C.HERE / "runs" / a.run / "R_stop.npy").astype(float)
    folder = C.HERE / "export" / a.name
    export(state, a.hidden, a.layers, folder, R_stop, {"run": a.run, "checkpoint": a.ckpt,
                                                      **({"sign_bits": True} if a.sign_bits else {})})
    net = PS.make_net(a.hidden, a.layers, extra=PS.n_priv("sign") if a.sign_bits else 0)
    net.load_state_dict(state)
    print(f"{folder}: parity max |numpy - torch| = {parity(net, folder, R_stop, sign_bits=a.sign_bits):.2e}")


if __name__ == "__main__":
    main()
