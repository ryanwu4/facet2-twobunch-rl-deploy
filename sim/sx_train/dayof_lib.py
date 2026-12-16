"""Training on the day from the calibration matrix (dry run 12-15): shared helpers.

Hidden "machines" are S1_SIGN draws over the library grid. A machine is its true response R (movers-only episodes
depend on nothing else of the plant: dk = 0, so X0, k0, S drop out and f_ref cancels in f - target). The day-of model
is built from a calibration dict (the deploy's calibrate() output) alone; training plants are drawn around it.

Seeds (new, unused elsewhere): hidden machines PL.sample(grid, 6, 31000, S1_SIGN, ledger), development machine
PL.sample(grid, 1, 31100, ...); gate trials of machine k: 32000 + 100 k (development: 32900); 2x-error plants 33000+;
harness check 34000+; training pools 41000 + 1000 seed, validation 46000 + 1000 seed, night gate 48000 + 1000 seed;
fresh machines PL.sample(grid, 6, 31200, ...), their gate trials 36000 + 100 j.
"""
from __future__ import annotations

import json
import sys

import numpy as np

import common as C
import fake_deploy as FD
import plant as PL
import trials as TR

sys.path.insert(0, str(C.HERE / "export"))
import sx_rl_policy as SXP  # noqa: E402
from export_policy import Adapter  # noqa: E402

SX = FD.SX
SIG = C.NOISE["linear"]
STEPS = np.array([C.STEPS[a] for a in C.AXIS_NAMES])
HIDDEN_SEED, N_HIDDEN, DEV_SEED, FRESH_SEED = 31000, 6, 31100, 31200
GATE_SEED0, DEV_GATE_SEED, FRESH_GATE_SEED0 = 32000, 32900, 36000
MACHINE_KEYS = ("model", "R", "Rm", "S", "Sm", "Cc", "Cm", "X0", "X0m", "k0", "t_true", "c_true")
EL, ER = C.MOVERS.index("S2EL_x"), C.MOVERS.index("S2ER_x")
OPP = C.AXIS_NAMES.index("S2_opp_x")


def machines(dev: bool = False, fresh: bool = False) -> dict:
    """The hidden machines (6), the development machine (1), or 6 fresh machines (the held-out set for the final
    settings, touched once), as PL.sample dicts."""
    grid = C.load_models("library:grid")
    if fresh:
        return PL.sample(grid, N_HIDDEN, seed=FRESH_SEED, rand=PL.S1_SIGN, kind="ledger")
    if dev:
        return PL.sample(grid, 1, seed=DEV_SEED, rand=PL.S1_SIGN, kind="ledger")
    return PL.sample(grid, N_HIDDEN, seed=HIDDEN_SEED, rand=PL.S1_SIGN, kind="ledger")


def on_machine(P: dict, H: dict, j: int) -> dict:
    """P's episodes all on machine j of H: its true response (and the model / f_ref / X0 / strength and curvature
    columns that go with it) in every episode; detune, start, noise level and estimate, drift and seeds stay P's."""
    P = dict(P)
    n = len(P["seed"])
    for k in MACHINE_KEYS:
        P[k] = np.repeat(np.asarray(H[k])[j:j + 1], n, axis=0)
    return P


def calibrate(P: dict, i: int) -> dict:
    """diag_ladder.calibrate() returning the whole dict: the deploy calibrate() (16 runs) at episode i's reference
    point, on its own noise stream (3)."""
    pl = TR._setup(P, i)
    pl.stream = 3
    SX.time = FD.FakeClock(pl)
    with FD.quiet():
        cal = SX.calibrate(lambda: pl.scan(), runs=16)
    return cal


def true_axes(P: dict, i: int) -> np.ndarray:
    return TR._setup(P, i).R_axes_true()


def col_errors(R_est: np.ndarray, R_true: np.ndarray) -> dict:
    """Per axis column, noise-whitened (C.NOISE linear): size ratio |est| / |true| and angle (deg)."""
    a, b = R_est / SIG[:, None], R_true / SIG[:, None]
    na, nb = np.linalg.norm(a, axis=0), np.linalg.norm(b, axis=0)
    cos = np.clip((a * b).sum(0) / (na * nb), -1, 1)
    return {"ratio": na / nb, "angle": np.degrees(np.arccos(cos))}


# ------------------------------------------------------------------------------------------ calibration files
def read_cal(path) -> dict:
    """A deploy calibration (sextupoles.calibrate()'s dict, saved as calibration_<time>.json): R (features x axes, per
    mm), noise (features), se (features x axes, optional). Reordered to this folder's axis / feature order by name;
    refused unless it is on all seven axes and the twelve features."""
    cal = json.loads(open(path).read())
    axes, feats = list(cal["axes"]), list(cal.get("features", C.FEATURES))
    if sorted(axes) != sorted(C.AXIS_NAMES):
        missing = sorted(set(C.AXIS_NAMES) - set(axes))
        raise SystemExit(f"refused: the calibration is on {len(axes)} axes {axes}, not all seven (missing {missing}); "
                         "a policy can't be trained for an axis whose column wasn't measured")
    if sorted(feats) != sorted(C.FEATURES):
        raise SystemExit(f"refused: the calibration's features {feats} are not the twelve {C.FEATURES}")
    ia, fi = [axes.index(a) for a in C.AXIS_NAMES], [feats.index(f) for f in C.FEATURES]
    R = np.asarray(cal["R"], float)[np.ix_(fi, ia)]
    noise = np.asarray(cal["noise"], float)[fi]
    se = np.asarray(cal["se"], float)[np.ix_(fi, ia)] if "se" in cal else None
    if not (np.all(np.isfinite(R)) and np.all(np.isfinite(noise)) and np.all(noise > 0)):
        raise SystemExit("refused: R or noise not finite / not positive")
    if se is None:                     # no fit errors in the file: 16 runs at +-step, the noise estimate
        runs = int(cal.get("runs", 16))
        steps = np.array([float(cal.get("steps", C.STEPS).get(a, C.STEPS[a])) for a in C.AXIS_NAMES])
        se = noise[:, None] / (steps[None, :] * np.sqrt(runs))
    c0 = np.asarray(cal["c0"], float)[fi] if "c0" in cal else C.NOISE["reference"].copy()
    sd = cal.get("sdelta", C.SDELTA)
    return {"R": R, "noise": noise, "se": se, "c0": c0, "sdelta": {b: float(sd[b]) for b in ("wit", "dri")},
            "path": str(path)}


def to_movers(R_ax: np.ndarray) -> np.ndarray:
    """7 axis columns -> 8 mover columns: the one-mover axes as they are; S2_opp_x (S2EL_x - S2ER_x) split +-1/2 over
    the two S2 x movers, so their common direction (never moved, never measured) has a zero column."""
    R = np.zeros((R_ax.shape[0], len(C.MOVERS)))
    for j, a in enumerate(C.AXIS_NAMES):
        if j != OPP:
            R[:, C.MOVERS.index(a)] = R_ax[:, j]
    R[:, EL], R[:, ER] = R_ax[:, OPP] / 2, -R_ax[:, OPP] / 2
    return R


def model_from_cal(cal: dict) -> dict:
    """The nominal model for training: R from the calibration alone; what a movers-only episode never uses (X0, k0,
    strength and curvature columns) from the stand-in; f_ref = the calibration's intercept (cancels in f - target)."""
    st = C.standin_model()
    R = to_movers(cal["R"])
    assert np.allclose(R @ C.A_AXES, cal["R"], rtol=0, atol=1e-12)
    S = np.stack([sum(R[:, k] * st["X0"][k] for k in range(len(C.MOVERS)) if PL.MAG_OF_MOVER[k] == j) / st["k0"][j]
                  for j in range(len(C.MAGNETS))], 1)            # = the bilinear part: no residual to randomise
    return {"name": "dayof:calibration", "R": R, "S": S, "C": np.zeros((len(C.CURVATURE), len(C.MAGNETS))),
            "X0": st["X0"], "k0": st["k0"], "f_ref": cal["c0"], "c_ref": np.zeros(len(C.CURVATURE)),
            "sdelta": dict(C.SDELTA), "source": "dayof"}


def sample_around(cal: dict, n: int, seed: int, kappa: float, rel: tuple = (1.0, 0.0), noise_cal: bool = False,
                  noise_ratio: tuple = (1.0, 1.4), **kw) -> dict:
    """n episodes on plants drawn around the calibration: per episode the true axis columns are
    R_cal + kappa se N(0, 1) (entrywise), then (if rel) a relative change per column: size x/÷ rel[0] (log-normal sd),
    a rotation of rms rel[1] deg in noise-whitened space (plant._perturb, no flips, no tails). Everything else (noise,
    drift, actuators, detunes, starts) as plant.sample with the EXACT level. kw: plant.sample's (kind, detune...)."""
    M = model_from_cal(cal)
    P = PL.sample([M], n, seed=seed, rand=PL.EXACT, **kw)
    rng = np.random.default_rng([seed, 7])
    R0, se = cal["R"], cal["se"]
    for i in range(n):
        Rax = R0 + kappa * se * rng.normal(size=se.shape)
        if rel[0] > 1 or rel[1] > 0:
            Rax = PL._perturb(Rax, SIG, rng, scale=rel[0], angle_deg=rel[1], p_flip=0.0, p_tail=0.0, tail=1.0)
        P["R"][i] = to_movers(Rax)
    P["Rm"] = np.repeat(M["R"][None], n, axis=0)
    if noise_cal:      # the night's convention: every method handed cal["noise"]; the true scan noise below it (the
        #                calibration's estimate runs 1.0-1.5x the true noise in this sim, dayof_calerr)
        P["noise_est"] = np.repeat(cal["noise"][None], n, axis=0)
        P["u_noise"] = np.median(cal["noise"] / SIG) / np.random.default_rng([seed, 9]).uniform(*noise_ratio, n)
    return P


# ------------------------------------------------------------------------------------------------ trials
def run_net(P, i, folder, R_stop):
    return TR.run_policy(P, i, Adapter(SXP.Proposer(folder, R_stop, P["noise_est"][i])), floor_stop=True)


def run_lsq(P, i, R_cal):
    r = TR.run_correct(P, i, "given", R_given=R_cal)
    r.pop("R_cal", None)
    return r


def run_oracle(P, i):
    r = TR.run_correct(P, i, "oracle")
    r.pop("R_cal", None)
    return r


def score(r) -> float:
    return r["scans"] if r["within"] else 11


def boot(x, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    m = rng.choice(x, (n, len(x))).mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def boot2(groups, n=4000, seed=0):
    """Two-level bootstrap (machines, then trials within each machine): groups = list of arrays."""
    rng = np.random.default_rng(seed)
    groups = [np.asarray(g, float) for g in groups]
    est = float(np.mean([g.mean() for g in groups]))
    out = np.empty(n)
    for b in range(n):
        pick = rng.integers(len(groups), size=len(groups))
        out[b] = np.mean([groups[k][rng.integers(len(groups[k]), size=len(groups[k]))].mean() for k in pick])
    return est, float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))
