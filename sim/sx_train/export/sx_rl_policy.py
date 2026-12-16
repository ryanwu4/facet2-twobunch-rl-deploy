"""An exported sextupole RL proposer (12-17), numpy only: the Kalman model step, the network's forward pass, its inputs
built exactly as in training (2026-12-14_sextupole_rl/policy.py), and the proposer's bookkeeping between scans.

It replaces correct()'s solve + Broyden step and nothing else. The loop around it is correct()'s (the 12-14 evening
version with verdict()): the same start scan, the same verdicts (a second scan at the same point before stopping on
"within" or "floor"), the same accept / revert rule, the same "R dx below the noise" / "moves nothing" stops (R = this
proposer's posterior mean, p.R), the same 10-scan limit and bounds. Calls, per correction:

    p = Proposer(policy_dir, R_model, noise)   # R_model: features x axes per mm (the model start); noise: the (12,)
                                               # (a manifest with "residual": false is the Kalman step alone)
                                               # scan noise handed to correct()
    p.start(f, target, x, lo, hi)              # after the start scan; x, lo, hi as correct() has them (where(), _bounds())
    p.again(f2)                                # after a second scan at the same point (verdict within / floor, 1 scan)
    dx = p.propose(f, x, lo, hi)               # f: the mean of the scans at the present point, as correct() solves from
    p.observe(dx, f_new - f, worse)            # after the move's scan; worse: the revert rule fired (then correct() goes
                                               # back to the best point with no scan, and the next f is the best scan)

Axis order, feature order and units: the manifest's (sextupoles.AXES, sextupoles.FEATURES).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class Network:
    def __init__(self, folder: str | Path):
        folder = Path(folder)
        self.manifest = json.loads((folder / "policy.json").read_text())
        with np.load(folder / "weights.npz") as w:
            self.arrays = {k: w[k].astype(float) for k in w.files}

    def __call__(self, inputs: np.ndarray) -> np.ndarray:
        h = inputs * self.arrays["in_scale"]
        for layer in self.manifest["network"]:
            if layer["type"] == "linear":
                h = self.arrays[layer["weight"]] @ h + self.arrays[layer["bias"]]
            elif layer["type"] == "elu":
                h = np.where(h > 0, h, np.expm1(np.minimum(h, 0)))
            else:
                raise ValueError(f"unknown layer {layer['type']}")
        return h


class Proposer:
    def __init__(self, folder: str | Path, R_model, noise, extra_cov=None):
        """extra_cov: optional (axes, features, features) prior covariance added to each column's (physical units),
        e.g. the spread of the columns over the grid when R_model is a fixed grid median (no state pick)."""
        self.extra_cov = None if extra_cov is None else np.asarray(extra_cov, float)
        self.net = Network(folder)
        m = self.net.manifest
        self.base = m.get("base", "kalman")             # "none": the network's move alone (from scratch, 12-14)
        self.step, self.n_hist, self.max_scans = m["step"], m["history"], m["max_scans"]
        self.lam0, self.clip = m.get("lambda", 0.0), m.get("clip", 1.0)
        self.residual = m.get("residual", True)         # False: the Kalman model step alone (no network)
        self.marquardt = m.get("marquardt")              # damping lam diag(R'W'WR), lam starting here; None: lam/span^2
        if self.marquardt:
            self.lam0 = self.marquardt
        self.span = np.array(m.get("span", [1.0] * len(m["axes"])), float)
        self.W = np.array(m["weights"], float)
        self.kal = m.get("kalman")
        self.sig = np.asarray(noise, float)
        self.tol = np.maximum(np.array(m["tolerance_floor"], float), 3 * self.sig)    # tolerance(noise, 2, 2)
        self.bits = None
        if m.get("sign_bits"):                          # 12-14: the S1 columns' signs read from the R it is given
            if R_model is None:
                raise ValueError("this policy needs a measured response (the calibration's R): its inputs are the four "
                                 "S1 columns' signs read from it")
            with np.load(Path(folder) / "grid_prior.npz") as g:
                Rg = g["R"]
            s1 = [k for k, ax in enumerate(m["axes"]) if ax.startswith("S1")]
            Rw = np.asarray(R_model, float) / self.sig[:, None]
            self.bits = np.sign((Rw * (Rg / self.sig[:, None])).sum(0))[s1]
        self.Rm = np.array(R_model, float)
        self.nf, self.na = self.Rm.shape

    # ---- the correct() hooks
    def start(self, f, target, x, lo, hi):
        self.target = np.asarray(target, float)
        self.hist = np.zeros((self.n_hist, self.na + self.nf))
        self.scans, self.reverted, self.two = 1, 0.0, 0.0
        self.lam = self.lam0
        if self.base == "none":
            return
        tau = self.kal["tau"]
        axes = self.net.manifest["axes"]
        a = [self.kal.get("a_s1", self.kal["a"]) if ax.startswith("S1") and ax.endswith(("_x", "_y")) else
             self.kal["a"] for ax in axes]
        b = [self.kal.get("b_s1", self.kal["b"]) if ax.startswith("S1") and ax.endswith(("_x", "_y")) else
             self.kal["b"] for ax in axes]
        Rt = self.Rm / self.sig[:, None]
        self.theta = Rt.T.copy()                                        # (na, nf) whitened columns
        self.S = np.zeros((self.na, self.nf, self.na, self.nf))
        for j in range(self.na):
            c = self.theta[j]
            self.S[j, :, j, :] = a[j] ** 2 * np.outer(c, c) + (b[j] ** 2 * (c @ c) + tau ** 2) * np.eye(self.nf)
            if self.extra_cov is not None:
                self.S[j, :, j, :] += self.extra_cov[j] / np.outer(self.sig, self.sig)
        self.lam = self.lam0
        self.hist = np.zeros((self.n_hist, self.na + self.nf))
        self.scans, self.reverted, self.two = 1, 0.0, 0.0

    def again(self, f2=None):
        self.scans += 1
        self.two = 1.0

    @property
    def R(self):
        """The posterior mean response, features x axes per mm (base "none": the fixed prior it was given)."""
        if self.base == "none":
            return self.Rm
        return self.theta.T * self.sig[:, None]

    def inputs(self, f, x, lo, hi):
        x, lo, hi = (np.asarray(v, float) for v in (x, lo, hi))
        lo_d, hi_d = np.maximum(lo - x, -self.step), np.minimum(hi - x, self.step)
        e = np.asarray(f, float) - self.target
        R = self.R
        dxm = self.model_step(R, e, lo_d, hi_d)
        pred = R @ dxm / self.tol
        room_p = np.clip(hi - x, 0, self.step) / self.step
        room_m = np.clip(x - lo, 0, self.step) / self.step
        flags = np.array([self.scans / self.max_scans, self.reverted, self.two])
        v = np.concatenate([np.arcsinh(e / self.tol), dxm / self.step, np.arcsinh(pred), self.hist.ravel(), room_p,
                            room_m, flags])
        return v, dxm, lo_d, hi_d

    def scratch_inputs(self, f, x, lo, hi):
        x, lo, hi = (np.asarray(v, float) for v in (x, lo, hi))
        lo_d, hi_d = np.maximum(lo - x, -self.step), np.minimum(hi - x, self.step)
        e = np.asarray(f, float) - self.target
        flags = np.array([self.scans / self.max_scans, self.reverted, self.two])
        v = np.concatenate([np.arcsinh(e / self.tol), self.hist.ravel(), np.clip(hi - x, 0, self.step) / self.step,
                            np.clip(x - lo, 0, self.step) / self.step, flags])
        if self.bits is not None:
            v = np.concatenate([v, self.bits])
        return v, lo_d, hi_d

    def propose(self, f, x, lo, hi, w=None):
        """w: optional per-feature weights of this scan (sextupoles.scale(m["sdelta"])), for the model step; default
        the manifest's (the 12-04 sdelta)."""
        if self.base == "none":
            v, lo_d, hi_d = self.scratch_inputs(f, x, lo, hi)
            return np.minimum(np.maximum(self.step * np.tanh(self.net(v)), lo_d), hi_d)
        if w is not None:
            W0, self.W = self.W, np.asarray(w, float)
        try:
            v, dxm, lo_d, hi_d = self.inputs(f, x, lo, hi)
        finally:
            if w is not None:
                self.W = W0
        if not self.residual:
            return np.minimum(np.maximum(dxm, lo_d), hi_d)
        m = np.clip(dxm / self.step, -self.clip, self.clip)
        dx = self.step * np.tanh(np.arctanh(m) + self.net(v))
        return np.minimum(np.maximum(dx, lo_d), hi_d)

    def observe(self, dx, df, worse):
        dx, df = np.asarray(dx, float), np.asarray(df, float)
        self.scans += 1
        if self.base != "none" and dx @ dx >= 1e-8:
            y = df / self.sig
            SH = np.einsum("jfkl,k->jfl", self.S, dx)                    # (na, nf, nf)
            HSH = np.einsum("j,jfl->fl", dx, SH)
            K = np.linalg.solve(HSH + self.kal["s_obs"] ** 2 * np.eye(self.nf), SH.reshape(-1, self.nf).T).T
            self.theta = self.theta + (K @ (y - dx @ self.theta)).reshape(self.na, self.nf)
            S = self.S - (K @ SH.reshape(-1, self.nf).T).reshape(self.na, self.nf, self.na, self.nf)
            self.S = 0.5 * (S + S.transpose(2, 3, 0, 1))
        self.lam = 4 * self.lam if worse else max(self.lam / 3, 1e-4)
        frame = np.concatenate([dx / self.step, np.arcsinh(df / self.tol)])
        self.hist = np.vstack([frame[None], self.hist[:-1]])
        self.reverted, self.two = float(bool(worse)), 0.0

    # ---- helpers
    def model_step(self, R, e, lo, hi, iters=8):
        """sextupoles.solve()'s objective on R within [lo, hi]: argmin 0.5 dx' M dx + g' dx by active-set passes."""
        RW = R * self.W[:, None]
        H = RW.T @ RW
        M = H + (self.lam * np.diag(np.diag(H)) if self.marquardt else self.lam * np.diag(1 / self.span ** 2))
        g = RW.T @ (self.W * e)
        n = len(g)
        fixed, dx = np.zeros(n, bool), np.zeros(n)
        for _ in range(iters):
            Fm = (~fixed).astype(float)
            rhs = (-g - M @ (dx * (1 - Fm))) * Fm
            Mm = M * Fm[:, None] * Fm[None, :] + np.diag(1 - Fm)
            z = np.linalg.solve(Mm, rhs)
            dx_f = np.where(fixed, dx, z)
            viol = (dx_f < lo - 1e-12) | (dx_f > hi + 1e-12)
            dx = np.minimum(np.maximum(dx_f, lo), hi)
            grad = M @ dx + g
            release = fixed & (((dx <= lo + 1e-12) & (grad < 0)) | ((dx >= hi - 1e-12) & (grad > 0)))
            fixed = (fixed | viol) & ~release
        return dx
