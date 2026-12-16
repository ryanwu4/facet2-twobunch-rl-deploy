"""Train the movers-only RL proposer by BPTT through the batched plant (policy.Env), on GPU 1.

  python train.py --name m1 --iters 3000

Episodes: a pool drawn once (plant.sample, seeds 100000+), a mixture of the randomisation levels (nominal 50 %, design
30 %, S1 unrelated to the model 20 %), detunes of 1-3 axes of 0.1-0.5 mm, ledger and hidden starts with the start's
net position decorrelated from the answer. Validation: a fixed gate-like set (2 axes 0.2-0.4 mm, ledger starts,
nominal + design), seeds 90000+, never the gate seeds (2026 + 100 j) nor the tuning seeds (500-1999).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import common as C
import plant as PL
import policy as POL
import policy_joint as PJ
import policy_scratch as PS

C.threads(1)
torch.set_num_threads(1)              # the machine's CPU share (12-14): 1 process at nice >= 10 until 22:00


def _part(args):
    models, n, seed, rand, kw = args
    C.threads(1)
    return PL.sample(models, n, seed=seed, rand=rand, **kw)


PROCS = 1


def pool(models, n, seed, mix, procs=None, **kw):
    procs = procs or PROCS
    """n episodes, mixture `mix` of randomisation levels, sampled in `procs` processes (seed + 1000 j + k)."""
    import multiprocessing as mp
    jobs = [(models, int(n * frac) // procs, seed + 1000 * j + k, rand, kw) for j, (rand, frac) in enumerate(mix)
            for k in range(procs)]
    if procs == 1:
        parts = [_part(j) for j in jobs]
    else:
        with mp.get_context("fork").Pool(procs) as p:
            parts = p.map(_part, jobs)
    out = {k: np.concatenate([q[k] for q in parts]) for k in parts[0] if isinstance(parts[0][k], np.ndarray)}
    out["env"], out["joint"] = parts[0]["env"], parts[0]["joint"]
    return out


def tensors(P, dev):
    T = PL.to_torch(P, dev)
    hid = torch.as_tensor(np.array([k == "hidden" for k in P["kind"]]), device=dev)
    return T, hid


def take(T, hid, idx):
    return {k: v[idx] for k, v in T.items()}, hid[idx]


def evaluate(net, T, hid, env, dev, seed=0, Env=POL.Env):
    g = torch.Generator(device=dev).manual_seed(seed)
    E = Env(T, hid, env, dev, g)
    with torch.no_grad():
        cost, st = E.rollout(net, gate_rules=True)
    da = st["done_at"]
    sc = torch.where(st["done"], da, torch.full_like(da, 11.0))
    out = {"cost": float(cost.mean()), "within": float(st["done"].float().mean()),
           "true_within": float(st["true_within"].float().mean()), "score": float(sc.mean()),
           "med_scans": float(torch.nanmedian(da)) if st["done"].any() else float("nan")}
    for k in ("revert_frac", "mean_max_dx"):
        if k in st:
            out[k] = st[k]
    if "stopped" in st:
        out["stopped"] = float(st["stopped"].float().mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--pool", type=int, default=120000)
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--beta", type=float, default=0.01)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source", default="standin", help="standin | library:random | library:grid")
    ap.add_argument("--val_source", default=None, help="validation models (default: as --source)")
    ap.add_argument("--detach_obs", action="store_true")
    ap.add_argument("--every", type=int, default=100)
    ap.add_argument("--arm", default="movers", choices=["movers", "joint", "scratch"])
    ap.add_argument("--stops_after", type=int, default=1000, help="scratch: correct()'s move stops from this step on")
    ap.add_argument("--stop_charge", default="state", choices=["state", "full"])
    ap.add_argument("--no_rdx_stop", action="store_true", help="scratch: no \"R dx below the noise\" stop (deployed loop)")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--diff_kalman", action="store_true")
    ap.add_argument("--focus", default=None, help="npz with F (rows x 4 per kG, rows in harm units): joint arm cost")
    ap.add_argument("--focus_gamma", type=float, default=1.0)
    ap.add_argument("--priv", default="none", choices=["none", "R", "sign"], help="scratch: privileged inputs")
    ap.add_argument("--mix", default="default", choices=["default", "s1sign", "exact", "s2nom", "s2meas", "s1trust"],
                    help="default: nominal 50 / design 30 / S1 unrelated 20 percent; s1sign: S1 signs 50/50 and sizes x/÷2, "
                         "S2 nominal (Ryan 12-14), training and validation")
    ap.add_argument("--init", default=None, help="start from this checkpoint (runs/<run>/<file>)")
    ap.add_argument("--procs", type=int, default=1, help="sampling processes (1 until 22:00)")
    a = ap.parse_args()
    global PROCS
    PROCS = a.procs
    dev = torch.device("cuda")
    out = C.HERE / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    models = C.load_models(a.source)
    t0 = time.time()
    mix = {"default": [(PL.NOMINAL, 0.5), (PL.DESIGN, 0.3), (PL.S1_UNRELATED, 0.2)], "s1sign": [(PL.S1_SIGN, 1.0)],
           "exact": [(PL.EXACT, 1.0)], "s2nom": [(PL.S2_NOMINAL, 1.0)], "s2meas": [(PL.S2_MEASURED, 1.0)],
           "s1trust": [(PL.S1_TRUSTED, 1.0)]}[a.mix]
    vmix = {"default": [(PL.NOMINAL, 0.5), (PL.DESIGN, 0.5)], "s1sign": [(PL.S1_SIGN, 1.0)],
            "exact": [(PL.EXACT, 1.0)], "s2nom": [(PL.S2_NOMINAL, 1.0)], "s2meas": [(PL.S2_MEASURED, 1.0)],
            "s1trust": [(PL.S1_TRUSTED, 1.0)]}[a.mix]
    joint = a.arm == "joint"
    if a.focus:
        PJ.FOCUS, PJ.FOCUS_GAMMA = np.load(a.focus)["F"], a.focus_gamma
    Env = PJ.JointEnv if joint else POL.Env
    if a.arm == "scratch":                     # the fixed prior for correct()'s "R dx" stop: the grid's median columns
        R_stop = torch.tensor(np.median(np.array([m["R"] @ C.A_AXES for m in models]), axis=0), dtype=torch.float32)
        np.save(out / "R_stop.npy", R_stop.numpy())
        PS.ScratchEnv.rdx_stop = not a.no_rdx_stop
        PS.ScratchEnv.priv_mode = a.priv
        Env = lambda T_, h_, e_, d_, g_: PS.ScratchEnv(T_, h_, e_, d_, g_, R_stop)      # noqa: E731
    vmodels = C.load_models(a.val_source) if a.val_source else models
    if joint:      # half the episodes with one strength +-150 kG in the detune (the mixed trials), half movers only
        P1 = pool(models, a.pool // 2, 100000 + 10 * a.seed, mix, kind="mixed", detune_axes=(1, 3),
                  detune_mm=(0.1, 0.5), joint=True)
        P2 = pool(models, a.pool // 2, 200000 + 10 * a.seed, mix, kind="mixed", detune_axes=(1, 3),
                  detune_mm=(0.1, 0.5), joint=True, strength_detune=True)
        P = {k: (np.concatenate([P1[k], P2[k]]) if isinstance(P1[k], np.ndarray) else P1[k]) for k in P1}
        V1 = pool(vmodels, 2048, 90000, vmix, kind="ledger", joint=True)
        V2 = pool(vmodels, 2048, 95000, vmix, kind="ledger", joint=True, strength_detune=True)
        V = {k: (np.concatenate([V1[k], V2[k]]) if isinstance(V1[k], np.ndarray) else V1[k]) for k in V1}
    else:
        P = pool(models, a.pool, 100000 + 10 * a.seed, mix, kind="mixed", detune_axes=(1, 3), detune_mm=(0.1, 0.5))
        V = pool(vmodels, 4096, 90000, vmix, kind="ledger")
    print(f"pools {len(P['seed'])} / {len(V['seed'])} in {time.time() - t0:.0f} s; models {[m['name'] for m in models][:3]}"
          f" ({len(models)})", flush=True)
    T, hid = tensors(P, dev)
    TV, hidV = tensors(V, dev)
    if a.arm == "scratch":
        net = PS.make_net(a.hidden, a.layers, extra=PS.n_priv(a.priv)).to(dev)
    else:
        net = (POL.Net(PJ.n_inputs(), n_out=PJ.NA, hidden=a.hidden) if joint else
               POL.Net(POL.n_inputs(), hidden=a.hidden)).to(dev)
    if a.init:
        net.load_state_dict(torch.load(C.HERE / "runs" / a.init, map_location=dev))
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters, eta_min=a.lr / 10)
    g = torch.Generator(device=dev).manual_seed(a.seed)
    log = []
    v0 = evaluate(net, TV, hidV, P["env"], dev, Env=Env)
    print("init (clipped model step):", v0, flush=True)
    log.append({"it": 0, **v0})
    best = (v0["score"], 0)
    torch.save(net.state_dict(), out / "init.pt")
    for it in range(1, a.iters + 1):
        idx = torch.randint(0, T["R"].shape[0], (a.batch,), device=dev, generator=g)
        Tb, hb = take(T, hid, idx)
        E = Env(Tb, hb, P["env"], dev, g)
        kw = {"diff_kalman": True} if a.diff_kalman else {}
        if a.arm == "scratch":
            kw = {"all_stops": it >= a.stops_after, "stop_charge": a.stop_charge}
        cost, st = E.rollout(net, alpha=a.alpha, beta=a.beta, detach_obs=a.detach_obs, **kw)
        loss = cost.mean()
        opt.zero_grad()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % a.every == 0 or it == a.iters:
            v = evaluate(net, TV, hidV, P["env"], dev, Env=Env)
            log.append({"it": it, "train_cost": float(loss.detach()), "grad": float(gn), **v,
                    "min": (time.time() - t0) / 60})
            print(json.dumps(log[-1]), flush=True)
            torch.save(net.state_dict(), out / f"it{it}.pt")
            if v["score"] < best[0]:
                best = (v["score"], it)
                torch.save(net.state_dict(), out / "best.pt")
    (out / "log.json").write_text(json.dumps({"args": vars(a), "log": log, "best": best}, indent=1))
    print("best", best, f"total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
