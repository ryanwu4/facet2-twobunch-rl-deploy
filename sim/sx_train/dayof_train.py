"""Train a from-scratch movers policy on the day from that day's calibration, export it, check it, gate it (sim).

  python dayof_train.py --cal calibration_20261217_203000.json --name sx_movers_cal_20261217_203000 --minutes 10

(--cal: the calibration file the console saved that night, slice/calibration_YYYYMMDD_HHMMSS.json. Needs torch and a
GPU: README.md.)

Stages (each timed): read the calibration (the deploy calibrate()'s saved dict; refused unless on all 7 axes and the
12 features); draw training / validation plants around it (true axis columns R_cal + kappa se N(0,1), then a relative
change x/÷ rel_scale, rel_angle deg: dayof_lib.sample_around); train (BPTT through the plant and correct()'s loop,
policy_scratch.ScratchEnv, no "R dx" stop, stop charged as a failure; the l1_exact recipe at a constant lr) until
--minutes after the script started, keeping the best validation score; export to export/<name> (export_scratch
.export + parity) and the reference replay (make_reference --gridprior --n 6); a short gate on fresh plants drawn
around the same calibration: the network against correct() handed R_cal (least squares on the same R), paired.

Noise: by default (--noise cal) the policy is trained, and gated here, being handed the file's cal["noise"] (as
correct() and the policy are on the night), the plant's true scan noise 1.0-1.4x below it; it must then be run with
that noise. --noise sim: the sim's per-episode estimate (the earlier gates' convention). A policy trained for one and run
with the other loses (README, dry run 12-15).

PASS = the training's loop matches this checkout's correct() trial for trial (gate.replica_check), parity and replay
below 1e-9, and the paired score difference (network - least squares) has its 95 % bootstrap
upper bound below +0.3 scans (the existing gate's margin).

Experiment use: --save_at 5,10,20 keeps the best-so-far checkpoint at those minutes (runs/dayof_<name>/best_<m>min.pt);
--no_export stops after training; --init <checkpoint> starts from a trained network.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import re
import sys
import time

T0 = time.time()

import numpy as np  # noqa: E402
import torch  # noqa: E402

import common as C  # noqa: E402
import dayof_lib as D  # noqa: E402
import policy_scratch as PS  # noqa: E402
import train as TRN  # noqa: E402  (sets 1 torch thread)

KAPPA, REL_SCALE, REL_ANGLE = 1.5, 1.05, 3.0       # the training randomisation (README, dry run 12-15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal", required=True, help="the deploy's calibration json")
    ap.add_argument("--name", required=True, help="policy name: export/<name>, runs/dayof_<name>")
    ap.add_argument("--minutes", type=float, default=10.0, help="from the script's start to the end of training")
    ap.add_argument("--init", default=None, help="start from this checkpoint (a path, or runs/<path>)")
    ap.add_argument("--kappa", type=float, default=KAPPA)
    ap.add_argument("--rel_scale", type=float, default=REL_SCALE)
    ap.add_argument("--rel_angle", type=float, default=REL_ANGLE)
    ap.add_argument("--pool", type=int, default=30000)
    ap.add_argument("--nval", type=int, default=4096)
    ap.add_argument("--every", type=int, default=100)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--stops_after", type=int, default=None, help="default 1000 from scratch, 0 with --init")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_at", default="", help="minutes at which to keep the best-so-far checkpoint, e.g. 5,10,20")
    ap.add_argument("--no_export", action="store_true")
    ap.add_argument("--gate_n", type=int, default=1000)
    ap.add_argument("--force", action="store_true", help="overwrite export/<name> if it exists")
    ap.add_argument("--noise", default="cal", choices=["cal", "sim"],
                    help="the noise the policy is trained to be handed: cal = the calibration's cal['noise'] (as correct() "
                         "and the policy get it on the night; the plant's true noise 1.0-1.4x below it); sim = the "
                         "sim's per-episode estimate (the earlier gates' convention; the six-machine runs of 12-15)")
    ap.add_argument("--noise_cal", action="store_true", help="the same as --noise cal (the dry run's job files)")
    ap.add_argument("--noise_ratio", default="1.0,1.4", help="--noise cal: cal noise / true noise drawn uniform in this")
    a = ap.parse_args()
    times = {}
    run = C.HERE / "runs" / f"dayof_{a.name}"
    folder = C.HERE / "export" / a.name
    if not a.no_export and folder.exists() and not a.force:
        raise SystemExit(f"refused: {folder} exists (another policy?); a new --name, or --force")
    run.mkdir(parents=True, exist_ok=True)

    # ---- 1. the calibration
    t = time.time()
    cal = D.read_cal(a.cal)
    nr = cal["noise"] / C.NOISE["linear"]
    ratio = tuple(float(x) for x in a.noise_ratio.split(","))
    level = (f"training assumes a true noise level of {np.median(nr) / ratio[1]:.2f}-{np.median(nr) / ratio[0]:.2f}"
             if a.noise == "cal" or a.noise_cal else "the sim trains at 0.8-1.5")
    print(f"calibration {a.cal}: 7 axes, 12 features; noise / sim's 12-04 noise median {np.median(nr):.2f} "
          f"(range {nr.min():.2f}-{nr.max():.2f}; {level}); sdelta / 12-04 "
          f"{cal['sdelta']['wit'] / C.SDELTA['wit']:.2f} wit, {cal['sdelta']['dri'] / C.SDELTA['dri']:.2f} dri "
          f"(the sim's weights use 12-04's)")
    np.save(run / "R_stop.npy", cal["R"])
    times["read"] = time.time() - t

    # ---- 2. plants around it
    t = time.time()
    rand = dict(kappa=a.kappa, rel=(a.rel_scale, a.rel_angle), noise_cal=a.noise == "cal" or a.noise_cal,
                noise_ratio=ratio)
    print(f"trained for the policy handed {'cal[noise] (the file)' if rand['noise_cal'] else 'the sim estimate'}: hand it "
          f"the same noise when it runs", flush=True)
    P = D.sample_around(cal, a.pool, seed=41000 + 1000 * a.seed, kind="mixed", detune_axes=(1, 3),
                        detune_mm=(0.1, 0.5), **rand)
    V = D.sample_around(cal, a.nval, seed=46000 + 1000 * a.seed, kind="ledger", **rand)
    dev = torch.device("cuda")
    T, hid = TRN.tensors(P, dev)
    TV, hidV = TRN.tensors(V, dev)
    times["sample"] = time.time() - t

    # ---- 3. train
    t = time.time()
    torch.manual_seed(a.seed)
    R_stop = torch.tensor(cal["R"], dtype=torch.float32)
    PS.ScratchEnv.rdx_stop, PS.ScratchEnv.priv_mode = False, "none"
    Env = lambda T_, h_, e_, d_, g_: PS.ScratchEnv(T_, h_, e_, d_, g_, R_stop)      # noqa: E731
    net = PS.make_net(256, 2).to(dev)
    if a.init:
        p = a.init if (C.HERE / a.init).exists() or a.init.startswith("/") else str(C.HERE / "runs" / a.init)
        net.load_state_dict(torch.load(p, map_location=dev))
    stops_after = a.stops_after if a.stops_after is not None else (0 if a.init else 1000)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    g = torch.Generator(device=dev).manual_seed(a.seed)
    v = TRN.evaluate(net, TV, hidV, P["env"], dev, Env=Env)
    log = [{"it": 0, "min": (time.time() - T0) / 60, **v}]
    best = (v["score"], 0, copy.deepcopy(net.state_dict()))
    marks = sorted(float(m) for m in a.save_at.split(",") if m)
    saved, it = {}, 0
    budget = 60 * a.minutes
    while time.time() - T0 < budget:
        it += 1
        idx = torch.randint(0, T["R"].shape[0], (a.batch,), device=dev, generator=g)
        Tb, hb = TRN.take(T, hid, idx)
        cost, _ = Env(Tb, hb, P["env"], dev, g).rollout(net, alpha=0.2, beta=0.01, all_stops=it >= stops_after,
                                                        stop_charge="full")
        loss = cost.mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        el = time.time() - T0
        crossing = [m for m in marks if m not in saved and el >= 60 * m]
        if it % a.every == 0 or crossing:
            v = TRN.evaluate(net, TV, hidV, P["env"], dev, Env=Env)
            log.append({"it": it, "min": (time.time() - T0) / 60, "train_cost": float(loss.detach()), **v})
            print(json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in log[-1].items()}), flush=True)
            if v["score"] < best[0]:
                best = (v["score"], it, copy.deepcopy(net.state_dict()))
        for m in crossing:
            torch.save(best[2], run / f"best_{m:g}min.pt")
            torch.save(net.state_dict(), run / f"last_{m:g}min.pt")
            saved[m] = {"it": it, "best_it": best[1], "best_score": best[0], "min": (time.time() - T0) / 60}
            print(f"checkpoint at {m:g} min: step {it}, best step {best[1]} (validation score {best[0]:.3f})",
                  flush=True)
    torch.save(best[2], run / "best.pt")
    torch.save(net.state_dict(), run / "last.pt")
    times["train"] = time.time() - t
    s_per_step = times["train"] / max(it, 1)
    bl = [x for x in log if x["it"] == best[1]][0]
    print(f"trained {it} steps in {times['train']:.0f} s ({s_per_step:.2f} s a step); best step {best[1]}: validation "
          f"within {bl['within']:.3f}, score {bl['score']:.2f}", flush=True)
    summary = {"args": vars(a), "cal": a.cal, "stops_after": stops_after, "steps": it, "s_per_step": s_per_step,
               "best_it": best[1], "best_val": bl, "checkpoints": saved, "log": log, "times": times}
    (run / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    if a.no_export:
        print(f"total {(time.time() - T0) / 60:.1f} min (no export)")
        return

    # ---- 4. export, parity, reference replay
    import export_scratch as EX
    import make_reference as MR
    t = time.time()
    state = {k: v.cpu() for k, v in best[2].items()}
    EX.export(state, 256, 2, folder, cal["R"], {"run": f"dayof_{a.name}", "checkpoint": "best.pt", "calibration": a.cal,
                                                "dayof": {**rand, "rel": list(rand["rel"]), "steps": best[1]}})
    net_c = PS.make_net(256, 2)
    net_c.load_state_dict(state)
    par = EX.parity(net_c, folder, cal["R"])
    times["export_parity"] = time.time() - t
    t = time.time()
    argv, buf = sys.argv, io.StringIO()
    sys.argv = ["make_reference.py", "--name", a.name, "--gridprior", "--n", "6"]
    try:
        with contextlib.redirect_stdout(buf):
            MR.main()
    finally:
        sys.argv = argv
    rep = float(re.search(r"replay max diff ([0-9.e+-]+)", buf.getvalue()).group(1))
    times["reference"] = time.time() - t

    # ---- 5. a short gate on plants around the calibration: network vs least squares on the same R
    import gate
    t = time.time()
    differ = gate.replica_check()
    G = D.sample_around(cal, a.gate_n, seed=48000 + 1000 * a.seed, kind="ledger", **rand)
    rows = []
    with D.FD.quiet():
        for i in range(a.gate_n):
            rows.append({"net": D.run_net(G, i, folder, cal["R"]), "lsq": D.run_lsq(G, i, cal["R"])})
    w_net = float(np.mean([r["net"]["within"] for r in rows]))
    w_lsq = float(np.mean([r["lsq"]["within"] for r in rows]))
    dsc = D.boot([D.score(r["net"]) - D.score(r["lsq"]) for r in rows])
    times["gate"] = time.time() - t
    ok = differ == 0 and par < 1e-9 and rep < 1e-9 and dsc[2] < 0.3
    times["total"] = time.time() - T0
    summary.update(loop_differs=differ, parity=par, replay=rep, gate={"n": a.gate_n, "within_net": w_net, "within_lsq": w_lsq,
                                                 "score_diff": dsc}, passed=ok, times=times)
    (run / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"the training's loop against this checkout's correct(): {differ} of 80 trials differ")
    print(f"export {folder}: numpy-torch parity {par:.1e}, reference replay {rep:.1e}")
    print(f"gate ({a.gate_n} trials on plants around the calibration): within network {w_net:.3f}, least squares on "
          f"the same R {w_lsq:.3f}; score network - least squares {dsc[0]:+.2f} [{dsc[1]:+.2f}, {dsc[2]:+.2f}] scans")
    print("wall time: " + ", ".join(f"{k} {v:.0f} s" for k, v in times.items()))
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
