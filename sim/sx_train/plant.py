"""The simulated beam for training and gating: episode sampling (numpy, seeded), a single-episode numpy plant for the
deploy code's correct() / calibrate() (through fake_deploy.py) and the exported runner, and a batched torch plant for
training. Both evaluate the same formula from the same sampled parameters.

Linear features (12) at mover positions x (8 movers, mm from the arm point, actual = setpoint + actuator error) and
strength changes dk (4 magnets, kG from the arm point), time t (min):

    f = t_true + g(x, dk) - g(x*, dk*) + drift(t) + noise
    g(x, dk) = sum_m (R_m / k0_s(m)) (k0_s(m) + dk_s(m)) (X0_m + x_m)  +  S_resid dk

i.e. a thin sextupole: a mover's column scales with its magnet's strength, and a strength step's column is the
beam-magnet offset times the movers' columns / k0 (plus whatever the library's Bmad columns show beyond that, S_resid).
x*, dk* is where the beam's features equal the reference (the arm point in a ledger-detune return trial).
Curvature (8): c = c_true + C (dk - dk*) + noise_c; the movers don't move it (first order).

Randomisation of the true response about the model's (per mover column for R, per magnet for S_resid and C), in noise
units (each feature divided by its scan noise): a rotation by theta (half-normal, rms `angle_deg`) towards a random
direction, a scale exp(N(0, ln scale)), a sign flip with p_flip, and with p_tail an extra factor log-uniform in
[1/tail, tail]. The beam-magnet offsets X0 are perturbed N(0, x0_sd) (fit priors ~0.2-0.45 mm).
"""
from __future__ import annotations

import numpy as np

import common as C

NF, NM, NA, NS, NC = len(C.FEATURES), len(C.MOVERS), len(C.AXES), len(C.MAGNETS), len(C.CURVATURE)
MAG_OF_MOVER = np.array([C.MAGNETS.index(next(s for s, ms in C.MAGNET_MOVERS.items() if m in ms)) for m in C.MOVERS])

NOMINAL = dict(scale=1.6, angle_deg=30.0, p_flip=0.125, p_tail=0.05, tail=5.0, x0_sd=0.3, s1_unrelated=False,
               slope_cal=0.2)
DESIGN = dict(scale=2.0, angle_deg=45.0, p_flip=0.25, p_tail=0.05, tail=5.0, x0_sd=0.45, s1_unrelated=False,
              slope_cal=0.2)
EXACT = dict(scale=1.0, angle_deg=0.0, p_flip=0.0, p_tail=0.0, tail=1.0, x0_sd=0.0, s1_unrelated=False)
S1_UNRELATED = dict(NOMINAL, s1_unrelated=True)
# coordinator 12-14 (the S1 columns failed the Sergei 11-19 check; the GUI -> model S1 sign is untested): S1 columns'
# signs 50/50 per mover and sizes x/÷2, S2 at the nominal level. An extra gate row only, not the default plant.
S1_SIGN = dict(NOMINAL, s1_sign=True)
S2_NOMINAL = dict(NOMINAL, s1_exact=True)     # 12-14 diagnosis ladder: S1 columns the model's, S2 at the nominal level
# coordinator 12-14 late: S1 as Ryan's stratum (S1_SIGN on NOMINAL), S2 columns at the error the 12-04 data showed for
# the S2 pairs (scale 0.85-1.36, angle 9-31 deg, no flips): lognormal sd log 1.2, half-normal angle sd 20 deg, no tails
# (tail 1: the tail draw stays, a no-op).
# The same number of random draws as S1_SIGN, so with the same seed its S1 columns and detunes are Ryan's stratum's.
S2_MEASURED = dict(NOMINAL, scale=1.2, angle_deg=20.0, p_flip=0.0, tail=1.0, s1_sign=True, s1_base=NOMINAL)
# Ryan 12-15 ("one with narrower domain randomization"): S2 at the measured error, and the S1 columns trusted once
# their sign is known (the policy is given the signs): size x/÷1.3, rms 15 deg instead of x/÷2, 30 deg. The 1.3 is a
# choice, not a measurement (the surrogate's S1EL column is 1.5x Bmad's at the grid centre).
S1_TRUSTED = dict(S2_MEASURED, s1_scale=1.3, s1_angle=15.0)

ENV = dict(noise_lo=0.8, noise_hi=1.5,       # true scan noise / the 12-04 pair_sd, log-uniform per episode
           noise_dof=6,                       # the noise handed to correct(): the calibration's base-scan estimate
           p_outlier=0.03, outlier=3.0,       # a scan with 3x noise
           drift_off=1.0, drift_slope=0.05,   # per min: um (urad) on the offsets, mm/1 on the slopes, N(0, .) rates
           walk_off=0.5,                      # per min random walk on the offsets (um)
           scan_min=1.0, write_min=0.1, p_retry=0.05,   # minutes per scan, per write, and a scan's retry chance
           act_sd=0.01, p_slip=0.03, slip=(0.05, 0.1))  # mm: actuator error per write, slips


def _perturb(cols: np.ndarray, sig: np.ndarray, rng, scale, angle_deg, p_flip, p_tail, tail, **_) -> np.ndarray:
    """cols (n_feat, n_col) per unit; sig (n_feat,) noise. Returns the randomised columns."""
    out = np.empty_like(cols)
    for j in range(cols.shape[1]):
        c = cols[:, j] / sig
        n = np.linalg.norm(c)
        if n == 0:
            out[:, j] = 0.0
            continue
        u = c / n
        v = rng.normal(size=c.shape)
        v -= (v @ u) * u
        v /= np.linalg.norm(v)
        th = min(abs(rng.normal(0, np.deg2rad(angle_deg))), np.pi / 2) if angle_deg > 0 else 0.0
        s = np.exp(rng.normal(0, np.log(scale))) if scale > 1 else 1.0
        if rng.random() < p_tail:
            s *= np.exp(rng.uniform(-np.log(tail), np.log(tail)))
        if rng.random() < p_flip:
            s = -s
        out[:, j] = sig * s * n * (np.cos(th) * u + np.sin(th) * v)
    return out


def _unrelated(cols: np.ndarray, sig: np.ndarray, rng, scale) -> np.ndarray:
    """Columns with the model's norm (x/÷ scale) in a direction unrelated to the model's, within the column's plane
    (x movers: x / x' features, y movers: y / y'), 10 % out of plane."""
    out = np.empty_like(cols)
    xplane = np.array([f.split("_")[-1] in ("x", "xp") for f in C.FEATURES])
    for j in range(cols.shape[1]):
        c = cols[:, j] / sig
        inx = np.abs(c[xplane]).sum() > np.abs(c[~xplane]).sum()
        d = rng.normal(size=c.shape) * np.where(xplane == inx, 1.0, 0.1)
        d /= np.linalg.norm(d)
        out[:, j] = sig * np.linalg.norm(c) * np.exp(rng.normal(0, np.log(scale))) * d
    return out


def sample(models: list[dict], n: int, seed: int, rand: dict = NOMINAL, env: dict = ENV, kind: str = "mixed",
           joint: bool = False, detune_axes=(2, 2), detune_mm=C.DETUNE_MM, strength_detune: bool = False,
           detune_pool=None) -> dict:
    """n episodes' parameters. kind: 'ledger' (start at the detune, the reference at the arm point), 'hidden' (start at
    the arm point, the reference at minus the detune: the beam was detuned before the session armed), or 'mixed'
    (half each, and the start point of a ledger episode also offset at random, so the net position says nothing of
    where the reference is). joint: strengths are actuators and in the plant; strength_detune: one strength +-150 kG
    in the detune (the joint arm's mixed trials)."""
    rng = np.random.default_rng(seed)
    sig, sigc = C.NOISE["linear"], C.NOISE["curvature"]
    out = {k: [] for k in ("model", "R", "Rm", "S", "Sm", "Cc", "Cm", "X0", "X0m", "k0", "t_true", "c_true", "x_star",
                           "x_star_ax", "dk_star", "x_start", "dk_start", "drift", "u_noise", "noise_est", "seed",
                           "kind")}
    for i in range(n):
        mi = int(rng.integers(len(models)))
        M = models[mi]
        Rm = M["R"]
        if rand.get("s1_unrelated"):
            R = _perturb(Rm, sig, rng, **rand)
            s1 = [C.MOVERS.index(m) for m in C.MOVERS if m.startswith("S1")]
            R[:, s1] = _unrelated(Rm[:, s1], sig, rng, rand["scale"])
        else:
            R = _perturb(Rm, sig, rng, **rand)
        if rand.get("s1_sign"):
            s1 = [C.MOVERS.index(m) for m in C.MOVERS if m.startswith("S1")]
            base_ = {k: v for k, v in rand.get("s1_base", rand).items() if k != "s1_base"}
            R[:, s1] = _perturb(Rm[:, s1], sig, rng, **dict(base_, scale=rand.get("s1_scale", 2.0), p_flip=0.5,
                                                            angle_deg=rand.get("s1_angle", base_["angle_deg"])))
        if rand.get("s1_exact"):
            s1 = [C.MOVERS.index(m) for m in C.MOVERS if m.startswith("S1")]
            R[:, s1] = Rm[:, s1]
        if M.get("source") == "library" and rand.get("slope_cal", 0) > 0:
            # the model's a1 is per unit true delta, the machine's per unit delta on the BPM 2445 scale (~20 % off at
            # 12-04 and moving with the x movers): one factor on every slope row, the deploy may or may not convert
            R = R.copy()
            R[:8] *= np.exp(rng.normal(0, rand["slope_cal"]))
        X0 = M["X0"] + rng.normal(0, rand["x0_sd"], NM) if rand["x0_sd"] > 0 else M["X0"].copy()
        # the strength columns' part the bilinear model doesn't carry (library: Bmad S - R X0 / k0), randomised
        bil_m = np.stack([sum(Rm[:, k] * M["X0"][k] for k in range(NM) if MAG_OF_MOVER[k] == j) / M["k0"][j]
                          for j in range(NS)], 1)
        S_res = _perturb(M["S"] - bil_m, sig, rng, **rand) if np.any(M["S"] - bil_m) else np.zeros((NF, NS))
        Cc = _perturb(M["C"], sigc, rng, **rand)
        k = kind if kind != "mixed" else ("ledger" if rng.random() < 0.5 else "hidden")
        na = int(rng.integers(detune_axes[0], detune_axes[1] + 1))
        axes = rng.choice(NA, na, replace=False) if detune_pool is None else rng.choice(detune_pool, na, replace=False)
        d = np.zeros(NA)
        d[axes] = rng.choice([-1, 1], na) * rng.uniform(*detune_mm, na)
        dks = np.zeros(NS)
        if strength_detune:
            dks[rng.integers(NS)] = rng.choice([-1, 1]) * C.STRENGTH_LIMITS["step"]
        if k == "ledger":
            x_start = d.copy()
            dk_start = dks.copy()
            x_star_ax, dk_star = np.zeros(NA), np.zeros(NS)
            if kind == "mixed":                     # decorrelate the net position from the answer
                shift = rng.uniform(-0.3, 0.3, NA) * (rng.random() < 0.5)
                x_start += shift
                x_star_ax += shift
        else:
            x_start = np.zeros(NA)
            dk_start = np.zeros(NS)
            x_star_ax, dk_star = -d, -dks
        x_star = C.A_AXES @ x_star_ax
        u_noise = float(np.exp(rng.uniform(np.log(env["noise_lo"]), np.log(env["noise_hi"]))))
        drift = np.zeros(NF)
        drift[8:] = rng.normal(0, env["drift_off"], 4)
        drift[:8] = rng.normal(0, env["drift_slope"], 8)
        for key, val in (("model", mi), ("R", R), ("Rm", Rm), ("S", S_res), ("Sm", M["S"]), ("Cc", Cc), ("Cm", M["C"]),
                         ("X0", X0), ("X0m", M["X0"]), ("k0", M["k0"]), ("t_true", M["f_ref"]), ("c_true", M["c_ref"]),
                         ("x_star", x_star), ("x_star_ax", x_star_ax), ("dk_star", dk_star), ("x_start", x_start), ("dk_start", dk_start),
                         ("drift", drift), ("u_noise", u_noise),
                         ("noise_est", sig * u_noise * np.sqrt(rng.chisquare(env["noise_dof"], NF) / env["noise_dof"])),
                         ("seed", int(rng.integers(2 ** 62))), ("kind", k)):
            out[key].append(val)
    res = {k: np.array(v) for k, v in out.items()}
    res["joint"], res["env"], res["rand"] = joint, dict(env), dict(rand)
    return res


def strength_columns(R, X0, k0, S_res):
    """The true strength columns at the arm point (x = 0, dk = 0): S_s = sum_{m in s} R_m X0_m / k0_s + S_res."""
    S = np.zeros((R.shape[0], NS))
    for j in range(NS):
        for k in range(NM):
            if MAG_OF_MOVER[k] == j:
                S[:, j] += R[:, k] * X0[k] / k0[j]
    return S + S_res


def g_lin(R, X0, k0, S_res, x, dk):
    """g(x, dk) of one episode (numpy): x (8,), dk (4,)."""
    fac = (k0[MAG_OF_MOVER] + dk[MAG_OF_MOVER]) / k0[MAG_OF_MOVER]
    return R @ (fac * (X0 + x)) + S_res @ dk


class Plant:
    """One episode, numpy. Positions: setpoints (net from the arm point, per mover) plus actuator errors. Every scan
    and every write draws from its own stream (episode seed, index), so methods run on the same episode see the same
    noise at the same scan index (common random numbers)."""

    def __init__(self, P: dict, i: int, linear_only: bool = True):
        self.p = {k: (v[i] if isinstance(v, np.ndarray) else v) for k, v in P.items()}
        self.env, self.joint = P["env"], P["joint"]
        self.set_m = self.p["x_star"].copy()       # mover setpoints, net from the arm point: at the reference first
        self.err = np.zeros(NM)
        self.dk = self.p["dk_star"].copy()
        self.t, self.n_scans, self.n_writes, self.stream = 0.0, 0, 0, 2
        self.walk = np.zeros(NF)
        self.seed = int(self.p["seed"])
        self.g_star = g_lin(self.p["R"], self.p["X0"], self.p["k0"], self.p["S"], self.p["x_star"], self.p["dk_star"])

    # --- actuators
    def write_movers(self, delta_m: np.ndarray) -> None:
        rng = np.random.default_rng([self.seed, 1, self.n_writes])
        self.n_writes += 1
        moved = np.abs(delta_m) > 1e-12
        self.set_m = self.set_m + delta_m
        e = rng.normal(0, self.env["act_sd"], NM)
        slip = rng.random(NM) < self.env["p_slip"]
        e = np.where(slip, rng.choice([-1, 1], NM) * rng.uniform(*self.env["slip"], NM), e)
        self.err = np.where(moved, e, self.err)
        self.t += self.env["write_min"]

    def write_strengths(self, delta_k: np.ndarray) -> None:
        self.dk = self.dk + delta_k
        self.n_writes += 1
        self.t += 20.0 / 60 + self.env["write_min"]          # trim + 20 s settle

    def teleport(self) -> None:
        """Hidden-detune episodes: the beam was detuned before the session armed; put it at the start, no writes."""
        self.set_m = C.A_AXES @ self.p["x_start"]
        self.dk = self.p["dk_start"].copy()
        self.err = np.zeros(NM)

    # --- truth
    def x_actual(self) -> np.ndarray:
        return self.set_m + self.err

    def f_true(self, t: float | None = None) -> np.ndarray:
        t = self.t if t is None else t
        g = g_lin(self.p["R"], self.p["X0"], self.p["k0"], self.p["S"], self.x_actual(), self.dk)
        return self.p["t_true"] + g - self.g_star + self.p["drift"] * t + self.walk

    def distance(self) -> np.ndarray:
        """The true linear features' distance from the reference point's, drift-free: g(x, dk) - g(x*, dk*)."""
        return g_lin(self.p["R"], self.p["X0"], self.p["k0"], self.p["S"], self.x_actual(), self.dk) - self.g_star

    def R_axes_true(self) -> np.ndarray:
        """The true response to the seven axes here (per mm)."""
        fac = (self.p["k0"][MAG_OF_MOVER] + self.dk[MAG_OF_MOVER]) / self.p["k0"][MAG_OF_MOVER]
        return (self.p["R"] * fac[None, :]) @ C.A_AXES

    def c_true(self) -> np.ndarray:
        return self.p["c_true"] + self.p["Cc"] @ (self.dk - self.p["dk_star"])

    # --- a scan
    def scan(self) -> dict:
        rng = np.random.default_rng([self.seed, self.stream, self.n_scans])
        self.n_scans += 1
        if rng.random() < self.env["p_retry"]:
            self.t += self.env["scan_min"]                     # a failed scan, retried (time only)
        self.t += self.env["scan_min"]
        self.walk = self.walk + np.concatenate([np.zeros(8), rng.normal(0, self.env["walk_off"], 4)])
        k = self.p["u_noise"] * (self.env["outlier"] if rng.random() < self.env["p_outlier"] else 1.0)
        f = self.f_true() + rng.normal(0, 1, NF) * C.NOISE["linear"] * k
        c = self.c_true() + rng.normal(0, 1, NC) * C.NOISE["curvature"] * k
        half = C.NOISE["linear"] * k / 2.5
        hA, hB = rng.normal(0, 1, NF) * half, rng.normal(0, 1, NF) * half
        feats = {}
        for j, name in enumerate(C.FEATURES):
            feats[name], feats[name + "_A"], feats[name + "_B"] = float(f[j]), float(f[j] + hA[j]), float(f[j] + hB[j])
        for j, name in enumerate(C.CURVATURE):
            feats[name] = float(c[j])
        J = float(np.sum((C.W * f) ** 2))
        self.last_f, self.last_c = f, c
        return {"features": feats, "sdelta": dict(C.SDELTA), "J": J, "path": None}


# ----------------------------------------------------------------------------------------------- torch, batched
def to_torch(P: dict, device, dtype=None):
    import torch
    dtype = dtype or torch.float32
    keys = ("R", "S", "Cc", "X0", "k0", "t_true", "c_true", "x_star", "dk_star", "x_start", "dk_start", "drift",
            "u_noise", "noise_est", "Rm", "Sm", "Cm")
    return {k: torch.as_tensor(np.asarray(P[k], float), dtype=dtype, device=device) for k in keys}


def g_lin_torch(T: dict, x, dk):
    """Batched g(x, dk): x (B, 8), dk (B, 4)."""
    import torch
    idx = torch.as_tensor(MAG_OF_MOVER, device=x.device)
    k0m = T["k0"][:, idx]
    fac = (k0m + dk[:, idx]) / k0m
    return torch.einsum("bfm,bm->bf", T["R"], fac * (T["X0"] + x)) + torch.einsum("bfs,bs->bf", T["S"], dk)
