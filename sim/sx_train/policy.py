"""The RL proposer: a residual MLP on a Bayesian model step, its inputs, and the batched torch environment it is trained
in (BPTT through the plant). numpy twin of the proposer: export/sx_rl_policy.py (checked equal by export_policy.py).

Model step: the response R is tracked by a Kalman filter on all its entries (rows whitened by the scan noise handed to
correct()), prior mean = the model's columns, prior covariance per column a^2 c c' + (b^2 |c|^2 + tau^2) I (scale and
sign uncertain together; direction ~30 deg); each move's (dx, df) is an observation with noise s_obs (whitened). The
step is sextupoles.solve()'s damped weighted least squares on the posterior mean, within the bounds and one write
(active set, bayes.bounded_lsq).

Inputs (200 for the movers-only arm):
  error      asinh((f - target) / tol), f the mean of the scans at the present point, tol = max(TOLERANCE, 3 noise)
  model step the step above / step (7)
  predicted  asinh(R^ dx_model / tol) (12)
  history    the last 8 moves, newest first: dx / step (7) and asinh(df / tol) (12), zeros before the first
  room       per axis, the room to the bounds in + and in -, clipped at one write, / step (14): uninformative about the
             detune unless within one write of a limit (no leak through the ledger in a return trial)
  flags      scans used / 10, the last move was reverted, f is the mean of two scans (3)
Output: dx = step * tanh(atanh(clip(dx_model / step, +-0.98)) + net(inputs)), clipped to the bounds; the last layer
starts at zero, so the untrained policy proposes the clipped model step.
"""
from __future__ import annotations

import contextlib
import math

import numpy as np
import torch
import torch.nn as nn

import common as C
import plant as PL

NH = 8
STEP = C.MOVER_LIMITS["step"]
SPAN = torch.tensor([C.STEPS[a] for a in C.AXIS_NAMES])
LAMBDA = 1e-2
MARQUARDT = 0.05          # the base step's damping: lam diag(R'W'WR) (Marquardt), lam starting here, x4 on a revert and
#                           /3 on an accepted move (correct()'s schedule); correct()'s own lam diag(1/span^2) is ~1e-5 of
#                           R'W'WR, i.e. no damping (tuning seeds 12-14: -0.64 vs -0.45 scans against model start)
CLIP = 0.98               # the model step's place in tanh space is atanh(clip(dx_model / step, +-CLIP))
KALMAN = dict(a=0.8, b=0.3, tau=0.05, s_obs=1.4,      # tuned on validation seeds 950+ (bayes.py, 12-14)
              a_s1=1.2, b_s1=0.5)                     # S1 columns wider: their sign is unknown (Ryan 12-14; seeds 1350)


def prior_ab(kal: dict, axes: list) -> tuple[list, list]:
    """Per column a and b: the S1 mover axes take a_s1 / b_s1 (if set), the rest a / b."""
    s1 = [ax.startswith("S1") and ax.endswith(("_x", "_y")) for ax in axes]          # the S1 mover axes only
    a = [kal.get("a_s1", kal["a"]) if k else kal["a"] for k in s1]
    b = [kal.get("b_s1", kal["b"]) if k else kal["b"] for k in s1]
    return a, b


def n_inputs(nf: int = 12, na: int = 7) -> int:
    return nf + na + nf + NH * (na + nf) + 2 * na + 3


class Net(nn.Module):
    def __init__(self, n_in: int, n_out: int = 7, hidden: int = 256, layers: int = 2):
        super().__init__()
        mods, d = [], n_in
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.ELU()]
            d = hidden
        self.body = nn.Sequential(*mods)
        self.head = nn.Linear(d, n_out)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer("in_scale", torch.ones(n_in))

    def forward(self, x):
        return self.head(self.body(x * self.in_scale))


def ridge_step(R, e, W, lam, span):
    """(B, nf, na) R, (B, nf) e = f - target: the damped least-squares step, unbounded."""
    RW = R * W[None, :, None]
    A = RW.transpose(1, 2) @ RW + lam[:, None, None] * torch.diag_embed((1 / span ** 2).expand(R.shape[0], -1))
    b = -(RW.transpose(1, 2) @ (W[None, :] * e)[..., None])[..., 0]
    return torch.linalg.solve(A, b)


def bounded_lsq_t(M, g, lo, hi, iters: int = 8):
    """Batched argmin 0.5 dx' M dx + g' dx, lo <= dx <= hi: the active-set passes of bayes.bounded_lsq."""
    n = g.shape[1]
    fixed = torch.zeros_like(g, dtype=torch.bool)
    dx = torch.zeros_like(g)
    eye = torch.eye(n, dtype=g.dtype, device=g.device)
    for _ in range(iters):
        Fm = (~fixed).to(g.dtype)
        rhs = (-g - (M @ (dx * (1 - Fm))[..., None])[..., 0]) * Fm
        Mm = M * Fm[:, :, None] * Fm[:, None, :] + torch.diag_embed(1 - Fm) * eye
        z = torch.linalg.solve(Mm, rhs)
        dx_f = torch.where(fixed, dx, z)
        viol = (dx_f < lo - 1e-12) | (dx_f > hi + 1e-12)
        dx = torch.minimum(torch.maximum(dx_f, lo), hi)
        grad = (M @ dx[..., None])[..., 0] + g
        release = fixed & (((dx <= lo + 1e-12) & (grad < 0)) | ((dx >= hi - 1e-12) & (grad > 0)))
        fixed = (fixed | viol) & ~release
    return dx


def model_step_t(R, e, W, lam, span, lo_d, hi_d, marquardt=None):
    """sextupoles.solve()'s objective on R (posterior mean) within the move's box, damped by lam diag(R'W'WR)
    (Marquardt) if `marquardt` (default MARQUARDT), else by correct()'s lam diag(1/span^2)."""
    marquardt = MARQUARDT if marquardt is None else marquardt
    RW = R * W[None, :, None]
    H = RW.transpose(1, 2) @ RW
    if marquardt:
        M = H + lam[:, None, None] * torch.diag_embed(torch.diagonal(H, dim1=1, dim2=2))
    else:
        M = H + lam[:, None, None] * torch.diag_embed((1 / span ** 2).expand(R.shape[0], -1))
    g = (RW.transpose(1, 2) @ (W[None, :] * e)[..., None])[..., 0]
    return bounded_lsq_t(M, g, lo_d, hi_d)


def kalman_init(Rm_ax, sig, a, b, tau):
    """Rm_ax (B, nf, na) per mm, sig (B, nf): theta (B, na, nf) whitened columns, S (B, na, nf, na, nf)."""
    Bn, nf, na = Rm_ax.shape
    Rt = Rm_ax / sig[:, :, None]
    theta = Rt.transpose(1, 2).clone()                                 # (B, na, nf)
    S = torch.zeros(Bn, na, nf, na, nf, dtype=Rm_ax.dtype, device=Rm_ax.device)
    eye = torch.eye(nf, dtype=Rm_ax.dtype, device=Rm_ax.device)
    for j in range(na):
        c = theta[:, j]
        tj = tau if isinstance(tau, float) else float(tau[j])        # per column (per native unit of the actuator)
        aj = a if isinstance(a, float) else float(a[j])
        bj = b if isinstance(b, float) else float(b[j])
        S[:, j, :, j, :] = aj ** 2 * c[:, :, None] * c[:, None, :] + ((bj ** 2) * (c * c).sum(1) + tj ** 2)[:, None, None] * eye
    return theta, S


def kalman_update(theta, S, dx, df, sig, s_obs, mask):
    """One observation df = R dx + e for the envs in `mask` (B,). Returns the new theta, S."""
    Bn, na, nf = theta.shape
    y = df / sig
    pred = torch.einsum("bjf,bj->bf", theta, dx)
    SH = torch.einsum("bjfkl,bk->bjfl", S, dx)                         # (B, na, nf, nf): S H'
    HSH = torch.einsum("bj,bjfl->bfl", dx, SH)                         # (B, nf, nf)
    eye = torch.eye(nf, dtype=theta.dtype, device=theta.device)
    Kt = torch.linalg.solve(HSH + s_obs ** 2 * eye, SH.reshape(Bn, na * nf, nf).transpose(1, 2))   # (B, nf, na*nf)
    K = Kt.transpose(1, 2)                                             # (B, na*nf, nf)
    th_new = theta + (K @ (y - pred)[..., None])[..., 0].reshape(Bn, na, nf)
    S_new = S - (K @ SH.reshape(Bn, na * nf, nf).transpose(1, 2)).reshape(Bn, na, nf, na, nf)
    S_new = 0.5 * (S_new + S_new.permute(0, 3, 4, 1, 2))
    ok = mask & ((dx * dx).sum(1) >= 1e-8)
    return torch.where(ok[:, None, None], th_new, theta), torch.where(ok[:, None, None, None, None], S_new, S)


def bounds_t(net_m, x_ax, abs0):
    """Batched sextupoles._bounds(): (B, 8) net mover move, (B, 7) axis coordinates, (8,) arm-point setpoints."""
    lim = C.MOVER_LIMITS
    los, his = [], []
    for j, a in enumerate(C.AXIS_NAMES):
        low = torch.full_like(x_ax[:, 0], -math.inf)
        high = torch.full_like(x_ax[:, 0], math.inf)
        for m, k in C.AXES[a].items():
            mi = C.MOVERS.index(m)
            for b_lo, b_hi in ((-lim["budget"] - net_m[:, mi], lim["budget"] - net_m[:, mi]),
                               (-lim["absolute"] - (abs0[mi] + net_m[:, mi]), lim["absolute"] - (abs0[mi] + net_m[:, mi]))):
                d1, d2 = torch.minimum(b_lo / k, b_hi / k), torch.maximum(b_lo / k, b_hi / k)
                low, high = torch.maximum(low, d1), torch.minimum(high, d2)
        los.append(x_ax[:, j] + low + 1e-6)
        his.append(x_ax[:, j] + high - 1e-6)
    return torch.stack(los, 1), torch.stack(his, 1)


def build_obs(e, dxm, pred, hist, room_p, room_m, flags):
    return torch.cat([torch.asinh(e), dxm / STEP, torch.asinh(pred), hist.flatten(1), room_p, room_m, flags], 1)


def act(net, obs, dxm, lo_d, hi_d):
    """dx from the residual on the clipped model step; lo_d, hi_d: the move's bounds (B, 7)."""
    m = torch.clamp(dxm / STEP, -CLIP, CLIP)
    dx = STEP * torch.tanh(torch.atanh(m) + net(obs))
    return torch.minimum(torch.maximum(dx, lo_d), hi_d)


def tolerance_t(noise, n, target_scans=2):
    """sextupoles.tolerance(noise, n, target_scans), batched."""
    tol0 = torch.as_tensor(C.TOLERANCE, dtype=noise.dtype, device=noise.device)
    return torch.maximum(tol0, 3 * noise * math.sqrt(1 / n + 1 / target_scans)) if isinstance(n, (int, float)) else \
        torch.maximum(tol0, 3 * noise * torch.sqrt(1 / n + 1 / target_scans)[:, None])


# ------------------------------------------------------------------------------------------- torch environment
class Env:
    """Batched episodes of trials.loop() for training: the same reference (two scans), start, verdict-driven second
    scans at the same point, accept / revert, and the Kalman model step. Training runs on through a "floor" verdict
    (the gate's loop stops there, as correct()). Costs per scan."""

    def __init__(self, T: dict, kind_hidden, env: dict, device, gen: torch.Generator, kalman: dict = KALMAN):
        self.dev, self.gen = device, gen
        self.T = T
        self.B = self.T["R"].shape[0]
        self.kind_hidden = kind_hidden
        self.env, self.kal = env, kalman
        self.sig = torch.as_tensor(C.NOISE["linear"], dtype=torch.float32, device=device)
        self.sig_est = T["noise_est"]
        self.tol_in = tolerance_t(self.sig_est, 2)
        self.W = torch.as_tensor(C.W, dtype=torch.float32, device=device)
        self.A = torch.as_tensor(C.A_AXES, dtype=torch.float32, device=device)
        self.abs0 = torch.as_tensor([C.ARM_ABS[m] for m in C.MOVERS], dtype=torch.float32, device=device)
        self.span = SPAN.to(device)
        self.g_star = PL.g_lin_torch(self.T, self.T["x_star"], self.T["dk_star"])
        self.floor = (self.W ** 2 * self.sig_est ** 2).sum(1)

    def randn(self, *shape):
        return torch.randn(*shape, generator=self.gen, device=self.dev)

    def rand(self, *shape):
        return torch.rand(*shape, generator=self.gen, device=self.dev)

    def f_true(self, x_m, err, t, walk):
        g = PL.g_lin_torch(self.T, x_m + err, torch.zeros_like(self.T["dk_star"]))
        return self.T["t_true"] + g - self.g_star + self.T["drift"] * t[:, None] + walk

    def scan(self, x_m, err, t, walk):
        e = self.env
        t = t + e["scan_min"] * (1 + (self.rand(self.B) < e["p_retry"]).float())
        walk = walk + torch.cat([torch.zeros(self.B, 8, device=self.dev),
                                 self.randn(self.B, 4) * e["walk_off"]], 1)
        k = self.T["u_noise"] * torch.where(self.rand(self.B) < e["p_outlier"], e["outlier"], 1.0)
        f = self.f_true(x_m, err, t, walk) + self.randn(self.B, 12) * self.sig * k[:, None]
        return f, t, walk

    def write(self, err, moved, t, n=1):
        e = self.env
        new = self.randn(self.B, 8) * e["act_sd"]
        slip = self.rand(self.B, 8) < e["p_slip"]
        sl = torch.sign(self.randn(self.B, 8)) * (e["slip"][0] + (e["slip"][1] - e["slip"][0]) * self.rand(self.B, 8))
        new = torch.where(slip, sl, new)
        return torch.where(moved, new, err), t + e["write_min"] * n

    def p_within(self, d):
        """P(the mean of two scans at true distance d from the target is within tolerance(noise, 2, 2)), per env."""
        s = self.sig * self.T["u_noise"][:, None] / math.sqrt(2)
        z1, z2 = (self.tol_in - d) / s, (-self.tol_in - d) / s
        p = 0.5 * (torch.erf(z1 / math.sqrt(2)) - torch.erf(z2 / math.sqrt(2)))
        return torch.clamp(p, 1e-6, 1.0).log().sum(1).exp()

    def verdict(self, mean, tgt, n):
        sc = self.sig_est * torch.sqrt(1 / n + 0.5)[:, None]
        tol = torch.maximum(torch.as_tensor(C.TOLERANCE, device=self.dev, dtype=mean.dtype), 3 * sc)
        within = ((mean - tgt).abs() <= tol).all(1)
        floor = ((self.W * (mean - tgt)) ** 2).sum(1) <= 2 * ((self.W * sc) ** 2).sum(1)
        return within, floor

    def rollout(self, net, max_scans=C.MAX_SCANS, alpha=0.2, beta=0.01, detach_obs=False, gate_rules=False,
                diff_kalman=False):
        """diff_kalman: gradients also through the Kalman update and the model step, so a move is credited with
        what it teaches the estimator (lets BPTT learn probing); else they are fixed inputs."""
        ng = contextlib.nullcontext if diff_kalman else torch.no_grad
        B, dev, A = self.B, self.dev, self.A
        kal = self.kal
        t = torch.zeros(B, device=dev)
        walk = torch.zeros(B, 12, device=dev)
        err = torch.zeros(B, 8, device=dev)
        f1, t, walk = self.scan(self.T["x_star"], err, t, walk)
        f2, t, walk = self.scan(self.T["x_star"], err, t, walk)
        tgt = (f1 + f2) / 2
        dm = (A @ self.T["x_start"].T).T - self.T["x_star"]
        nw = torch.ceil(dm.abs().max(1).values / STEP - 1e-9).clamp(min=1)
        err_l, t_l = self.write(err, dm.abs() > 1e-9, t, nw)
        err = torch.where(self.kind_hidden[:, None], torch.zeros_like(err), err_l)
        t = torch.where(self.kind_hidden, t, t_l)
        x = self.T["x_start"].clone()
        net_m = (A @ x.T).T
        f, t, walk = self.scan(net_m, err, t, walk)
        here_sum, here_n = f.clone(), torch.ones(B, device=dev)
        best_miss = ((self.W * (f - tgt)) ** 2).sum(1)
        best_x, best_f = x.clone(), f.clone()
        with torch.no_grad():
            pa, pb = prior_ab(kal, C.AXIS_NAMES)
            theta, S = kalman_init(self.T["Rm"] @ A, self.sig_est, pa, pb, kal["tau"])
        lam = torch.full((B,), MARQUARDT or LAMBDA, device=dev)
        hist = torch.zeros(B, NH, 19, device=dev)
        flags_rev = torch.zeros(B, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        stopped = torch.zeros(B, dtype=torch.bool, device=dev)
        scans = torch.ones(B, device=dev)
        cost = torch.zeros(B, device=dev)
        done_at = torch.full((B,), float("nan"), device=dev)
        within, floor = self.verdict(here_sum / here_n[:, None], tgt, here_n)
        for k in range(1, max_scans):
            alive = ~done & ~stopped
            again = alive & (within | floor) & (here_n < 2)
            mv = alive & ~again
            f = here_sum / here_n[:, None]
            # ---- proposal (computed for all, used where mv)
            lo, hi = bounds_t(net_m, x, self.abs0)
            lo_d = torch.maximum(lo - x, torch.full_like(x, -STEP))
            hi_d = torch.minimum(hi - x, torch.full_like(x, STEP))
            e = f - tgt
            with ng():
                Rh = theta.transpose(1, 2) * self.sig_est[:, :, None]          # (B, nf, na) posterior mean, per mm
                dxm = model_step_t(Rh, e, self.W, lam, self.span, lo_d, hi_d)
                pred = (Rh @ dxm[..., None])[..., 0] / self.tol_in
            flags = torch.stack([scans / max_scans, flags_rev, (here_n >= 2).float()], 1)
            obs = build_obs(e / self.tol_in, dxm, pred, hist, torch.clamp(hi - x, 0, STEP) / STEP,
                            torch.clamp(x - lo, 0, STEP) / STEP, flags)
            if detach_obs:
                obs = obs.detach()
            dx = act(net, obs, dxm, lo_d, hi_d)
            dx = torch.where(mv[:, None], dx, torch.zeros_like(dx))
            # ---- move, scan
            x_new = x + dx
            net_new = (A @ x_new.T).T
            moved = (A.abs() @ (dx.abs() > 1e-12).float().T).T > 0
            err_m, t_m = self.write(err, moved, t)
            err = torch.where(mv[:, None], err_m, err)
            t = torch.where(mv, t_m, t)
            fs, t, walk_s = self.scan(net_new, err, t, walk)
            walk = torch.where(alive[:, None], walk_s, walk)
            scans = scans + alive.float()
            # ---- move branch: Kalman, revert
            df = fs - f
            with ng():
                if diff_kalman:
                    theta, S = kalman_update(theta, S, dx, df, self.sig_est, kal["s_obs"], mv)
                else:
                    theta, S = kalman_update(theta, S, dx.detach(), df.detach(), self.sig_est, kal["s_obs"], mv)
            miss_new = ((self.W * (fs - tgt)) ** 2).sum(1)
            noise_miss = torch.sqrt(4 * ((self.W * e * self.W * self.sig_est) ** 2).sum(1)
                                    + 2 * ((self.W * self.sig_est) ** 4).sum(1))
            worse = mv & (miss_new > best_miss + 2 * noise_miss)
            acc = mv & ~worse
            dback = (A @ (best_x - x_new).T).T
            nwb = torch.ceil(dback.abs().max(1).values / STEP - 1e-9).clamp(min=1)
            err_r, t_r = self.write(err, dback.abs() > 1e-9, t, nwb)
            err = torch.where(worse[:, None], err_r, err)
            t = torch.where(worse, t_r, t)
            frame = torch.cat([dx / STEP, torch.asinh(df / self.tol_in)], 1)
            hist = torch.where(mv[:, None, None], torch.cat([frame[:, None], hist[:, :-1]], 1), hist)
            x = torch.where(worse[:, None], best_x, torch.where(acc[:, None], x_new, x))
            net_m = (A @ x.T).T
            # ---- the scans at the present point
            here_sum = torch.where(again[:, None], here_sum + fs,
                                   torch.where(worse[:, None], best_f, torch.where(acc[:, None], fs, here_sum)))
            here_n = torch.where(again, here_n + 1, torch.where(mv, torch.ones_like(here_n), here_n))
            better = acc & (miss_new < best_miss)
            best_miss = torch.where(better, miss_new, best_miss)
            best_x = torch.where(better[:, None], x_new, best_x)
            best_f = torch.where(better[:, None], fs, best_f)
            lam = torch.where(worse, 4 * lam, torch.where(acc, torch.clamp(lam / 3, min=1e-4), lam))
            flags_rev = torch.where(mv, worse.float(), flags_rev)
            # ---- verdict for the next step
            within, floor = self.verdict(here_sum / here_n[:, None], tgt, here_n)
            ok = alive & within & (here_n >= 2)
            done_at = torch.where(ok, scans, done_at)
            done = done | ok
            if gate_rules:
                stopped = stopped | (alive & ~ok & floor & (here_n >= 2))
            # ---- cost of this scan, on the true state it leaves
            d_true = self.f_true(net_m, err, t, walk) - tgt
            m_true = ((self.W * d_true) ** 2).sum(1)
            c = (1 - self.p_within(d_true)) + alpha * torch.log1p(m_true / self.floor) + beta * ((dx / STEP) ** 2).sum(1)
            cost = cost + torch.where(alive & ~ok, c, torch.zeros_like(c))
        d_end = PL.g_lin_torch(self.T, net_m + err, torch.zeros_like(self.T["dk_star"])) - self.g_star
        st = {"done": done, "done_at": done_at, "true_within": (d_end.abs() <= self.tol_in).all(1),
              "true_miss": ((self.W * d_end) ** 2).sum(1)}
        return cost, st
