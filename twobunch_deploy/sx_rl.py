"""The sextupole arm's proposer (12-17): the move to make next in correct()'s loop, in place of solve() + broyden().

It tracks the response with a Kalman filter on all its entries (rows whitened by the scan noise), starting from the
model's response with its errors as the prior, and proposes correct()'s step on that estimate: damped least squares
(Marquardt) within the bounds and one write per axis. A policy may add a trained network's correction to the step
("residual" in its manifest); without one it is the Kalman step alone. A policy with "base": "none" is a network
alone, trained from scratch (Ryan 12-14): it proposes the move itself, and its R is the fixed prior it was given; one
with "sign_bits" also reads the four S1 columns' signs off the R it is given (a calibration's), which it needs. Built,
trained and gated in
slicebpm-runtime/analysis/2026-12-14_sextupole_rl (README there); policies in policies/<name>/: policy.json (the
manifest), weights.npz (only with a network), reference.json (simulated corrections, every call and its answer;
tests/test_sx_rl.py replays them). numpy only, no PV access.

In correct()'s loop, everything else stays: the verdicts, the revert to the best point, the scan limit, the bounds.

    p = Proposer(name, R_model, noise)    # R_model: features x axes per mm (sextupoles.FEATURES x AXES), or None for
                                          # the grid's median response with the grid's spread added to the prior (no
                                          # state pick; as good in the sim, 12-14); noise (12,): cal["noise"]
    p.start(f, target)                    # after the start scan
    p.again()                             # after a second scan at the same point
    dx = p.propose(f, x, lo, hi, w)       # f: the mean of the scans at the present point; x, lo, hi: where() and
                                          # _bounds() of the axes; w: scale(sdelta) of the last scan
    p.observe(dx, f_new - f, worse)       # after the move's scan; worse: the revert rule fired
    p.R                                   # the estimated response, for the "R dx below the noise" stop

next_move() does the same from the correction so far, for callers that keep no proposer between scans; it returns the
move {axis: mm} to add to where(), not a target.

trained_on(name, cal) checks a policy trained on the night's calibration before it is used: see there.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

POLICIES = Path(__file__).resolve().parents[1] / "policies"


class Proposer:
    def __init__(self, name: str, R_model, noise):
        folder = POLICIES / name
        m = json.loads((folder / "policy.json").read_text())
        self.arrays = {}
        if m.get("residual", True):                                # a trained network's correction on top
            with np.load(folder / "weights.npz") as w:
                self.arrays = {k: w[k].astype(float) for k in w.files}
        self.manifest, self.axes, self.base = m, m["axes"], m.get("base", "kalman")    # "none": the network alone
        self.step, self.W = m["step"], np.array(m["weights"], float)
        self.span = np.array(m.get("span", [1.0] * len(self.axes)), float)
        self.kal, self.clip, self.residual = m.get("kalman"), m.get("clip", 1.0), m.get("residual", True)
        self.marquardt = m.get("marquardt")
        self.lam0 = self.marquardt or m.get("lambda", 0.0)
        self.sig = np.asarray(noise, float)
        self.tol = np.maximum(np.array(m["tolerance_floor"], float), 3 * self.sig)     # tolerance(noise, 2, 2)
        self.extra = None
        self.bits = None
        if m.get("sign_bits"):         # the S1 columns' signs against the grid median (noise-whitened), as in training
            if R_model is None:
                raise ValueError(f"{name} needs the calibration's response (cal['R']), not None: its inputs are the "
                                 "four S1 columns' signs read from it")
            with np.load(folder / "grid_prior.npz") as g:
                Rg = g["R"]
            if np.shape(R_model) != Rg.shape:
                raise ValueError(f"{name} needs the response on all of {self.axes}: this one is "
                                 f"{np.shape(R_model)} (an axis left out of the calibration)")
            s1 = [k for k, a in enumerate(self.axes) if a.startswith("S1")]
            Rw = np.asarray(R_model, float) / self.sig[:, None]
            self.bits = np.sign((Rw * (Rg / self.sig[:, None])).sum(0))[s1]
        if R_model is None:                                        # no state pick: the response library grid's median
            with np.load(folder / "grid_prior.npz") as g:          # columns, their spread over the grid added
                R_model, self.extra = g["R"], g["cov"]
        self.Rm = np.array(R_model, float)
        self.nf, self.na = self.Rm.shape

    def start(self, f, target):
        self.target = np.asarray(target, float)
        self.lam = self.lam0
        self.hist = np.zeros((self.manifest["history"], self.na + self.nf))
        self.scans, self.reverted, self.two = 1, 0.0, 0.0
        if self.base == "none":
            return
        s1 = [a.startswith("S1") for a in self.axes]
        a = [self.kal.get("a_s1", self.kal["a"]) if k else self.kal["a"] for k in s1]
        b = [self.kal.get("b_s1", self.kal["b"]) if k else self.kal["b"] for k in s1]
        self.theta = (self.Rm / self.sig[:, None]).T.copy()       # (axes, features): whitened columns
        self.S = np.zeros((self.na, self.nf, self.na, self.nf))
        for j, c in enumerate(self.theta):
            self.S[j, :, j, :] = a[j] ** 2 * np.outer(c, c) + (b[j] ** 2 * (c @ c) + self.kal["tau"] ** 2) * np.eye(self.nf)
            if self.extra is not None:
                self.S[j, :, j, :] += self.extra[j] / np.outer(self.sig, self.sig)

    @property
    def R(self):
        """The estimated response (a network-only policy: the fixed prior it was given), for correct()'s stop."""
        return self.Rm if self.base == "none" else self.theta.T * self.sig[:, None]

    def again(self, f2=None):
        self.scans += 1
        self.two = 1.0

    def propose(self, f, x, lo, hi, w=None):
        x, lo, hi = (np.asarray(v, float) for v in (x, lo, hi))
        lo_d, hi_d = np.maximum(lo - x, -self.step), np.minimum(hi - x, self.step)
        e = np.asarray(f, float) - self.target
        flags = [self.scans / self.manifest["max_scans"], self.reverted, self.two]
        room = [np.clip(hi - x, 0, self.step) / self.step, np.clip(x - lo, 0, self.step) / self.step]
        if self.base == "none":                                    # the network's move alone
            v = np.concatenate([np.arcsinh(e / self.tol), self.hist.ravel(), *room, flags,
                                *([self.bits] if self.bits is not None else [])])
            return np.minimum(np.maximum(self.step * np.tanh(self._net(v)), lo_d), hi_d)
        R, W = self.R, (self.W if w is None else np.asarray(w, float))
        dxm = self._step(R, e, W, lo_d, hi_d)
        if not self.residual:
            return dxm
        v = np.concatenate([np.arcsinh(e / self.tol), dxm / self.step, np.arcsinh(R @ dxm / self.tol), self.hist.ravel(),
                            *room, flags])
        m = np.clip(dxm / self.step, -self.clip, self.clip)
        dx = self.step * np.tanh(np.arctanh(m) + self._net(v))
        return np.minimum(np.maximum(dx, lo_d), hi_d)

    def observe(self, dx, df, worse):
        dx, df = np.asarray(dx, float), np.asarray(df, float)
        self.scans += 1
        if self.base != "none" and dx @ dx >= 1e-8:                # Kalman update with y = df / noise = R~ dx + e
            SH = np.einsum("jfkl,k->jfl", self.S, dx)
            K = np.linalg.solve(np.einsum("j,jfl->fl", dx, SH) + self.kal["s_obs"] ** 2 * np.eye(self.nf),
                                SH.reshape(-1, self.nf).T).T
            self.theta = self.theta + (K @ (df / self.sig - dx @ self.theta)).reshape(self.na, self.nf)
            S = self.S - (K @ SH.reshape(-1, self.nf).T).reshape(self.S.shape)
            self.S = 0.5 * (S + S.transpose(2, 3, 0, 1))
        self.lam = 4 * self.lam if worse else max(self.lam / 3, 1e-4)
        self.hist = np.vstack([np.concatenate([dx / self.step, np.arcsinh(df / self.tol)])[None], self.hist[:-1]])
        self.reverted, self.two = float(bool(worse)), 0.0

    def _step(self, R, e, W, lo, hi):
        """argmin |W (e + R dx)|^2 + lam sum_j H_jj dx_j^2 (H = (WR)'(WR); correct()'s solve) within [lo, hi]."""
        RW = R * W[:, None]
        H = RW.T @ RW
        M = H + (self.lam * np.diag(np.diag(H)) if self.marquardt else self.lam * np.diag(1 / self.span ** 2))
        g = RW.T @ (W * e)
        fixed, dx = np.zeros(len(g), bool), np.zeros(len(g))
        for _ in range(8):                                         # active set
            free = (~fixed).astype(float)
            z = np.linalg.solve(M * free[:, None] * free[None, :] + np.diag(1 - free), (-g - M @ (dx * (1 - free))) * free)
            z = np.where(fixed, dx, z)
            out = (z < lo - 1e-12) | (z > hi + 1e-12)
            dx = np.minimum(np.maximum(z, lo), hi)
            grad = M @ dx + g
            fixed = (fixed | out) & ~(fixed & (((dx <= lo + 1e-12) & (grad < 0)) | ((dx >= hi - 1e-12) & (grad > 0))))
        return dx

    def _net(self, v):
        h = v * self.arrays["in_scale"]
        for layer in self.manifest["network"]:
            if layer["type"] == "linear":
                h = self.arrays[layer["weight"]] @ h + self.arrays[layer["bias"]]
            else:                                                  # elu
                h = np.where(h > 0, h, np.expm1(np.minimum(h, 0)))
        return h


def next_move(name: str, R_model, noise, target, steps: list, f, x, lo, hi, w=None) -> dict:
    """The next move {axis: mm} from the correction so far. steps, in order: ("start", f0) for the start scan,
    ("again",) for a second scan at the same point, ("move", dx, df, worse) for each move (dx in axis order, df its
    scan minus the features it was solved from, worse: the revert rule fired). f, x, lo, hi, w as Proposer.propose."""
    p = Proposer(name, R_model, noise)
    for s in steps:
        if s[0] == "start":
            p.start(s[1], target)
        elif s[0] == "again":
            p.again()
        else:
            p.observe(s[1], s[2], s[3])
    return dict(zip(p.axes, p.propose(f, x, lo, hi, w).tolist()))


def trained_on(name: str, cal: dict) -> str:
    """`name`, if that policy was trained on the calibration `cal` (on the night, 12-17: dayof_train.py in the sim's
    folder, which stores the calibration's R as the policy's grid_prior.npz) and the corrections it was exported with
    replay here to 1e-9 mm (this machine's numpy against the training host's). ValueError otherwise."""
    folder = POLICIES / name
    m = json.loads((folder / "policy.json").read_text())
    with np.load(folder / "grid_prior.npz") as g:
        R = g["R"]
    if np.shape(cal["R"]) != R.shape or not np.allclose(cal["R"], R, rtol=0, atol=1e-9):
        raise ValueError(f"{name} was not trained on this calibration (its own: {m.get('calibration')})")
    worst = 0.0
    for ep in json.loads((folder / "reference_gridprior.json").read_text())["episodes"]:
        p = Proposer(name, ep["R_model"], ep["noise"])
        for c in ep["calls"]:
            a = {k: np.array(v) for k, v in c["args"].items()}
            if c["call"] == "start":
                p.start(a["f"], a["target"])
            elif c["call"] == "again":
                p.again()
            elif c["call"] == "propose":
                worst = max(worst, float(np.abs(p.propose(a["f"], a["x"], a["lo"], a["hi"]) - c["out"]).max()))
            else:
                p.observe(a["dx"], a["df"], bool(a["worse"]))
    if not worst < 1e-9:
        raise ValueError(f"{name}'s reference corrections replay here {worst:.1e} mm off: not the policy that was "
                         "exported (the copy, or this machine's numpy)")
    print(f"{name}: trained on this calibration; its reference corrections replay here ({worst:.0e} mm off at most)")
    return name
