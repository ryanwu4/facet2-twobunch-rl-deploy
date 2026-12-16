"""Trials on the simulated beam, scored the same way for every method.

A trial: two reference scans at the reference point (their mean is the target, as return_test()); then to the start
(ledger episodes: through the deploy module's go_to(), i.e. ledger writes; hidden ones: the beam was there before the
session armed); then the method corrects. Methods:

- 'model'    : the deploy correct(), unchanged (fake_deploy), with the model's response at the arm point
- 'measured' : calibrate() (unchanged, 16 runs, base scans, drift fit) at the reference point first, on its own noise
               stream, then correct() with its R
- 'oracle'   : correct() with the true response (the floor any method on correct()'s rules can reach)
- 'policy'   : loop() below with a proposer (the RL arms)

Score per trial: within (correct()'s own stop: mean of two scans inside), scans used (len(history)), the stop reason,
and the drift-free true distance from the reference point at the end (true_miss: J-weighted, true_within: every
feature's true distance inside its tolerance).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import lsq_linear

import common as C
import fake_deploy as FD
import plant as PL

SX, ACT = FD.SX, FD.ACT


def _setup(P: dict, i: int):
    pl = PL.Plant(P, i)
    ACT.attach(pl, pl.set_m.copy())
    return pl


def _reference(pl) -> dict:
    scans = [pl.scan(), pl.scan()]
    return {f: float(np.mean([s["features"][f] for s in scans])) for f in C.FEATURES}, scans


def _to_start(pl, kind: str) -> None:
    if kind == "hidden":
        pl.teleport()
        ACT.attach(pl, pl.set_m.copy())
    else:
        with FD.quiet():
            SX.go_to({a: float(v) for a, v in zip(C.AXIS_NAMES, pl.p["x_start"])})


def score(pl, out_within: bool, scans: int, stop: str, noise, target_scans) -> dict:
    """true_within: the drift-free true distance inside the tolerance the stop rule uses for a mean of two scans."""
    d = pl.distance()
    tol = SX.tolerance(noise, 2, target_scans)
    return {"within": bool(out_within), "scans": int(scans), "stop": stop,
            "true_miss": float(np.sum((C.W * d) ** 2)), "true_within": bool(np.all(np.abs(d) <= tol)),
            "minutes": float(pl.t)}


def run_correct(P: dict, i: int, method: str, R_given: np.ndarray | None = None, axes: list | None = None) -> dict:
    """One trial of the deploy correct() with the response of `method` ('model', 'oracle', 'measured', or 'given')."""
    pl = _setup(P, i)
    kind = str(P["kind"][i])
    if method == "measured":
        pl.stream = 3                                        # the calibration's scans: their own noise stream
        SX.time = FD.FakeClock(pl)
        with FD.quiet():
            cal = SX.calibrate(lambda: pl.scan(), runs=16)
        R = np.array(cal["R"])
        pl.stream, pl.n_scans, pl.t = 2, 0, 0.0
        pl.walk[:] = 0.0
        pl.err[:] = 0.0                                      # back at the reference point after calibrate()
        pl.n_writes = 0
    elif method == "model":
        R = P["Rm"][i] @ C.A_AXES
    elif method == "oracle":
        R = pl.R_axes_true()
    else:
        R = R_given
    target, _ = _reference(pl)
    _to_start(pl, kind)
    with FD.quiet():
        if axes is not None:
            R = R[:, [C.AXIS_NAMES.index(a) for a in axes]]
        out = SX.correct(lambda: pl.scan(), R, P["noise_est"][i], target=target, approve=False,
                         target_scans=TARGET_SCANS, axes=axes)
    res = score(pl, out["within"], len(out["history"]), out["stop"], P["noise_est"][i], TARGET_SCANS)
    if method == "measured":
        res["R_cal"] = R
    return res


# ------------------------------------------------------------------------------------- the policy loop (numpy)
def bounds(net_m: np.ndarray, x_ax: np.ndarray, limits: dict = C.MOVER_LIMITS) -> tuple[np.ndarray, np.ndarray]:
    """sextupoles._bounds(): per axis, its coordinate range keeping every mover it moves within the budget and the
    absolute limit, the others staying."""
    absolute = np.array([C.ARM_ABS[m] for m in C.MOVERS]) - 0.0     # arm-point setpoints
    lo, hi = [], []
    for j, a in enumerate(C.AXIS_NAMES):
        low, high = -np.inf, np.inf
        for m, k in C.AXES[a].items():
            mi = C.MOVERS.index(m)
            for b_lo, b_hi in ((-limits["budget"] - net_m[mi], limits["budget"] - net_m[mi]),
                               (-limits["absolute"] - (absolute[mi] + net_m[mi]),
                                limits["absolute"] - (absolute[mi] + net_m[mi]))):
                d1, d2 = sorted((b_lo / k, b_hi / k))
                low, high = max(low, d1), min(high, d2)
        lo.append(x_ax[j] + low + 1e-6)
        hi.append(x_ax[j] + high - 1e-6)
    return np.array(lo), np.array(hi)


def where(net_m: np.ndarray) -> np.ndarray:
    """sextupoles.where(): axis coordinates of the net mover move."""
    x = np.array([net_m[C.MOVERS.index(a)] if a != "S2_opp_x" else
                  (net_m[C.MOVERS.index("S2EL_x")] - net_m[C.MOVERS.index("S2ER_x")]) / 2 for a in C.AXIS_NAMES])
    return x


def go_to(pl, net_m: np.ndarray, x_target: np.ndarray, step: float = C.MOVER_LIMITS["step"]) -> np.ndarray:
    """sextupoles.go_to(): equal writes of at most one step on every mover. Returns the new net."""
    target = C.A_AXES @ np.asarray(x_target, float)
    delta = target - net_m
    delta[np.abs(delta) <= 1e-9] = 0.0
    if not np.any(delta):
        return net_m
    n = int(np.ceil(np.max(np.abs(delta)) / step - 1e-9))
    for _ in range(n):
        pl.write_movers(delta / n)
    return net_m + delta


TARGET_SCANS = 2          # return_test(): the reference is the mean of two scans


def loop(pl, proposer, target: np.ndarray, noise: np.ndarray = C.NOISE["linear"], max_scans: int = C.MAX_SCANS,
         target_scans: int | None = TARGET_SCANS, floor_stop: bool = True, revert: bool = True,
         frozen: list | None = None) -> dict:
    """correct()'s loop (the deploy's, 12-14 evening: verdict() on the scans at the present point) with `proposer` in
    place of its solve + Broyden: proposer.start(f, target, tol, x, lo, hi) once; proposer.again(f2) after a second
    scan at the same point; proposer.propose(f, x, lo, hi) -> dx from the mean of the scans at the present point;
    proposer.observe(dx, df, f_new, worse) after the move's scan. The deploy's own verdict() and tolerance() decide;
    the same accept / revert rule, the same "R dx below the noise" and "moves nothing" stops (if `floor_stop`; the
    proposer's R is its own), the same scan limit, and the same end: at its best point unless two scans judged the
    point it ended at (12-15)."""
    net = pl.set_m.copy()
    history = []

    def scan(note):
        m = pl.scan()
        f = pl.last_f
        w = C.weights(m["sdelta"])
        history.append(note)
        return f, w, float(np.sum((w * (f - target)) ** 2))

    f, w, miss = scan("start")
    here = [f]
    x = where(net)
    best, done, judged, stop = (miss, x.copy(), f), False, False, "the scan limit"
    fz = [C.AXIS_NAMES.index(a) for a in (frozen or [])]

    def bounds_f(net_, x_):
        lo_, hi_ = bounds(net_, x_)
        lo_[fz], hi_[fz] = x_[fz], x_[fz]                     # axes left out of the correction stay where they are
        return lo_, hi_

    lo, hi = bounds_f(net, x)
    proposer.start(f, target, SX.tolerance(noise, 2, target_scans), x, lo, hi)
    while len(history) < max_scans:
        v = SX.verdict(here, target, noise, w, target_scans)
        if v != "move" and len(here) < 2:
            f2, w, _ = scan("again")
            here.append(f2)
            proposer.again(f2)
            continue
        if v == "within":
            done, judged, stop = True, True, f"within tolerance (mean of {len(here)} scans)"
            break
        if v == "floor" and floor_stop:
            judged, stop = True, f"the noise floor (mean of {len(here)} scans)"
            break
        f = np.mean(here, axis=0)
        x = where(net)
        lo, hi = bounds_f(net, x)
        dx = np.clip(proposer.propose(f, x, lo, hi), lo - x, hi - x)
        dx = np.clip(dx, -C.MOVER_LIMITS["step"], C.MOVER_LIMITS["step"])
        if floor_stop and hasattr(proposer, "R") and getattr(proposer, "base", None) != "none" and \
                np.all(np.abs(proposer.R @ dx) < noise):            # a network alone: its R is a fixed prior (a729378)
            stop = "the noise floor: the next move would change no feature by more than its noise"
            break
        if floor_stop and np.max(np.abs(dx)) < 1e-3:
            stop = "the proposer moves nothing"
            break
        net = go_to(pl, net, x + dx)
        f_new, w, miss_new = scan("move")
        noise_miss = float(np.sqrt(4 * np.sum((w * (f - target) * w * noise) ** 2) + 2 * np.sum((w * noise) ** 4)))
        worse = revert and miss_new > best[0] + 2 * noise_miss
        proposer.observe(dx, f_new - f, f_new, worse)
        if worse:
            net = go_to(pl, net, best[1])
            here = [best[2]]
        else:
            here = [f_new]
            if miss_new < best[0]:
                best = (miss_new, where(net), f_new)
    if not judged and np.any(np.abs(where(net) - best[1]) > 1e-6):
        net = go_to(pl, net, best[1])
    return score(pl, done, len(history), stop, noise, target_scans)


class LSQProposer:
    """correct()'s own solve + Broyden + damping, as a proposer: loop() with it must reproduce correct() (a check of
    the loop's replication)."""

    def __init__(self, R):
        self.R0 = np.array(R, float)

    def start(self, f, target, tol, x, lo, hi):
        self.R, self.f, self.tgt, self.lam = self.R0.copy(), f, target, SX.LAMBDA
        self.span = np.array([C.STEPS[a] for a in C.AXIS_NAMES])

    def again(self, f2):
        pass

    def propose(self, f, x, lo, hi):
        import inspect
        if "span" in inspect.signature(SX.solve).parameters:      # sx_tune up to 3854882
            return SX.solve(self.R, f, self.tgt, C.W, x, lo, hi, C.MOVER_LIMITS["step"], self.span, self.lam)
        return SX.solve(self.R, f, self.tgt, C.W, x, lo, hi, C.MOVER_LIMITS["step"], self.lam)   # 4a28f0f+

    def observe(self, dx, df, f_new, worse):
        self.R = SX.broyden(self.R, dx, df)
        self.lam = 4 * self.lam if worse else max(self.lam / 3, 1e-4)


def run_policy(P: dict, i: int, proposer, **kw) -> dict:
    """One trial of loop() with `proposer`, set up exactly as run_correct()'s."""
    pl = PL.Plant(P, i)
    target, _ = _reference(pl)
    target = np.array([target[f] for f in C.FEATURES])
    if str(P["kind"][i]) == "hidden":
        pl.teleport()
    else:
        go_to(pl, pl.set_m.copy(), pl.p["x_start"])
    return loop(pl, proposer, target, noise=P["noise_est"][i], **kw)
