"""The joint arm's proposer (movers + strengths) and its batched torch environment (BPTT through the plant).

As policy.py, over 11 actuators (7 mover axes, 4 strengths) and the objective e' Q e (Q = diag(W^2), J's linear part):
Kalman on the 12 x 11 local response (prior: the model's mover axes and its strength columns, same a, b), the base step
is correct()'s solve with Q (damped, in the box, one write per actuator), the network's residual on top in tanh space.
Inputs (252): error asinh(e / tol) (12) and asinh(T error / tol_T) (4); model step / write (11); predicted change
asinh(R^ u / tol) (12) and of T (4); history of the last 8 moves (u / write (11), asinh(df / tol) (12)); room to the
bounds in + / -, clipped at one write (22); flags (3).
"""
from __future__ import annotations

import math

import numpy as np
import torch

import common as C
import plant as PL
import policy as POL

NA = 11
STEPV = torch.tensor([C.MOVER_LIMITS["step"]] * 7 + [C.STRENGTH_LIMITS["step"]] * 4)
SPANJ = torch.tensor(C.SPAN_JOINT, dtype=torch.float32)
NFR = NA + 12


def n_inputs() -> int:
    return 12 + 4 + NA + 12 + 4 + POL.NH * NFR + 2 * NA + 3


RHO = 3000.0              # the base step's restraint on strengths, rho (dk / write)^2 in J units: without it the
#                           model step spends strengths on noise and loses to movers-only correct() (validation 12-14)


def model_step_q(R, e, Q, lam, span, lo, hi, rho=None):
    rho = RHO if rho is None else rho
    H = R.transpose(1, 2) @ Q @ R
    if POL.MARQUARDT:
        M = H + lam[:, None, None] * torch.diag_embed(torch.diagonal(H, dim1=1, dim2=2))
    else:
        M = H + lam[:, None, None] * torch.diag_embed((1 / span ** 2).expand(R.shape[0], -1))
    pen = torch.tensor([0.0] * 7 + [1.0 / C.STRENGTH_LIMITS["step"] ** 2] * 4, dtype=R.dtype, device=R.device)
    M = M + rho * torch.diag(pen)[None]
    g = (R.transpose(1, 2) @ (Q @ e[..., None]))[..., 0]
    return POL.bounded_lsq_t(M, g, lo, hi)


def build_obs(e_t, eT_t, um, pred, predT, hist, room_p, room_m, flags, stepv):
    return torch.cat([torch.asinh(e_t), torch.asinh(eT_t), um / stepv, torch.asinh(pred), torch.asinh(predT),
                      hist.flatten(1), room_p, room_m, flags], 1)


def act(net, obs, um, lo_d, hi_d, stepv):
    m = torch.clamp(um / stepv, -POL.CLIP, POL.CLIP)
    u = stepv * torch.tanh(torch.atanh(m) + net(obs))
    return torch.minimum(torch.maximum(u, lo_d), hi_d)


FOCUS = None              # (rows, 4) per kG, each row divided by its harm unit (the library's focusing matrix): the
#                           training cost adds gamma |F (dk - dk*)|^2 per scan, dk - dk* the strengths' change from
#                           the reference's (Ryan 12-14: the strengths' chromatic-focusing role, invisible to J).
FOCUS_GAMMA = 1.0


class JointEnv(POL.Env):
    def __init__(self, T, kind_hidden, env, device, gen, kalman=POL.KALMAN):
        super().__init__(T, kind_hidden, env, device, gen, kalman)
        f32 = dict(dtype=torch.float32, device=device)
        self.Q = torch.as_tensor(C.Q_JOINT, **f32)
        self.D = torch.as_tensor(C.D_T, **f32)
        self.stepv = STEPV.to(device)
        self.spanj = SPANJ.to(device)
        self.tolT_in = 3 * torch.sqrt(self.sig_est[:, 4:8] ** 2 + self.sig_est[:, :4] ** 2) / (2 * C.GAP)
        self.floorQ = (torch.diagonal(self.Q) * self.sig_est ** 2).sum(1)

    def f_true_j(self, x_m, err, dk, t, walk):
        g = PL.g_lin_torch(self.T, x_m + err, dk)
        return self.T["t_true"] + g - self.g_star + self.T["drift"] * t[:, None] + walk

    def scan_j(self, x_m, err, dk, t, walk):
        e = self.env
        t = t + e["scan_min"] * (1 + (self.rand(self.B) < e["p_retry"]).float())
        walk = walk + torch.cat([torch.zeros(self.B, 8, device=self.dev), self.randn(self.B, 4) * e["walk_off"]], 1)
        k = self.T["u_noise"] * torch.where(self.rand(self.B) < e["p_outlier"], e["outlier"], 1.0)
        f = self.f_true_j(x_m, err, dk, t, walk) + self.randn(self.B, 12) * self.sig * k[:, None]
        return f, t, walk

    def verdict_j(self, mean, tgt, n):
        k = torch.sqrt(1 / n + 0.5)[:, None]
        tol = torch.maximum(torch.as_tensor(C.TOLERANCE, device=self.dev, dtype=mean.dtype), 3 * self.sig_est * k)
        tolT = self.tolT_in * k / math.sqrt(1.0)
        e = mean - tgt
        within = (e.abs() <= tol).all(1)                          # T is not judged (diagnostic only)
        floor = (e * (e @ self.Q)).sum(1) <= 2 * (torch.diagonal(self.Q) * (self.sig_est * k) ** 2).sum(1)
        return within, floor

    def p_within_j(self, d):
        s = self.sig * self.T["u_noise"][:, None] / math.sqrt(2)
        p = 0.5 * (torch.erf((self.tol_in - d) / s / math.sqrt(2)) - torch.erf((-self.tol_in - d) / s / math.sqrt(2)))
        return p.clamp(1e-6, 1.0).log().sum(1).exp()

    def rollout(self, net, max_scans=C.MAX_SCANS, alpha=0.2, beta=0.01, detach_obs=False, gate_rules=False):
        B, dev, A, kal = self.B, self.dev, self.A, self.kal
        stepv = self.stepv
        Qn = self.Q
        S2 = self.sig_est ** 2
        t = torch.zeros(B, device=dev)
        walk = torch.zeros(B, 12, device=dev)
        err = torch.zeros(B, 8, device=dev)
        dk = self.T["dk_star"].clone()
        f1, t, walk = self.scan_j(self.T["x_star"], err, dk, t, walk)
        f2, t, walk = self.scan_j(self.T["x_star"], err, dk, t, walk)
        tgt = (f1 + f2) / 2
        dm = (A @ self.T["x_start"].T).T - self.T["x_star"]
        nw = torch.ceil(dm.abs().max(1).values / POL.STEP - 1e-9).clamp(min=1)
        err_l, t_l = self.write(err, dm.abs() > 1e-9, t, nw)
        sk = (self.T["dk_start"] - dk).abs().max(1).values > 1e-9
        t_l = t_l + sk.float() * (20.0 / 60 + self.env["write_min"])
        err = torch.where(self.kind_hidden[:, None], torch.zeros_like(err), err_l)
        t = torch.where(self.kind_hidden, t, t_l)
        dk = self.T["dk_start"].clone()
        x = self.T["x_start"].clone()
        net_m = (A @ x.T).T
        f, t, walk = self.scan_j(net_m, err, dk, t, walk)
        here_sum, here_n = f.clone(), torch.ones(B, device=dev)
        e0 = f - tgt
        best_miss = (e0 * (e0 @ Qn)).sum(1)
        best_u, best_f = torch.cat([x, dk], 1), f.clone()
        with torch.no_grad():
            Rj = torch.cat([self.T["Rm"] @ A, self.T["Sm"]], 2)
            tau = [kal["tau"] * POL.STEP / float(s) for s in self.stepv]   # the floor per write, as the movers'
            pa, pb = POL.prior_ab(kal, C.JOINT_AXES)
            theta, S = POL.kalman_init(Rj, self.sig_est, pa, pb, tau)
        lam = torch.full((B,), POL.MARQUARDT or POL.LAMBDA, device=dev)
        hist = torch.zeros(B, POL.NH, NFR, device=dev)
        flags_rev = torch.zeros(B, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        stopped = torch.zeros(B, dtype=torch.bool, device=dev)
        scans = torch.ones(B, device=dev)
        cost = torch.zeros(B, device=dev)
        done_at = torch.full((B,), float("nan"), device=dev)
        within, floor = self.verdict_j(here_sum / here_n[:, None], tgt, here_n)
        bK = C.STRENGTH_LIMITS["budget"]
        for k in range(1, max_scans):
            alive = ~done & ~stopped
            again = alive & (within | floor) & (here_n < 2)
            mv = alive & ~again
            f = here_sum / here_n[:, None]
            xu = torch.cat([x, dk], 1)
            lo_m, hi_m = POL.bounds_t(net_m, x, self.abs0)
            lo = torch.cat([lo_m, torch.full_like(dk, -bK + 1e-6)], 1)
            hi = torch.cat([hi_m, torch.full_like(dk, bK - 1e-6)], 1)
            lo_d = torch.maximum(lo - xu, -stepv.expand(B, -1))
            hi_d = torch.minimum(hi - xu, stepv.expand(B, -1))
            e = f - tgt
            with torch.no_grad():
                Rh = theta.transpose(1, 2) * self.sig_est[:, :, None]
                um = model_step_q(Rh, e, Qn, lam, self.spanj, lo_d, hi_d)
                pr = (Rh @ um[..., None])[..., 0]
            flags = torch.stack([scans / max_scans, flags_rev, (here_n >= 2).float()], 1)
            obs = build_obs(e / self.tol_in, (e @ self.D.T) / self.tolT_in, um, pr / self.tol_in,
                            (pr @ self.D.T) / self.tolT_in, hist, torch.clamp((hi - xu) / stepv, 0, 1),
                            torch.clamp((xu - lo) / stepv, 0, 1), flags, stepv)
            if detach_obs:
                obs = obs.detach()
            u = act(net, obs, um, lo_d, hi_d, stepv)
            u = torch.where(mv[:, None], u, torch.zeros_like(u))
            dx, ddk = u[:, :7], u[:, 7:]
            x_new = x + dx
            dk_new = dk + ddk
            net_new = (A @ x_new.T).T
            moved = (A.abs() @ (dx.abs() > 1e-12).float().T).T > 0
            err_m, t_m = self.write(err, moved, t)
            t_m = t_m + ((ddk.abs() > 1e-9).any(1)).float() * (20.0 / 60 + self.env["write_min"])
            err = torch.where(mv[:, None], err_m, err)
            t = torch.where(mv, t_m, t)
            fs, t, walk_s = self.scan_j(net_new, err, torch.where(mv[:, None], dk_new, dk), t, walk)
            walk = torch.where(alive[:, None], walk_s, walk)
            scans = scans + alive.float()
            df = fs - f
            with torch.no_grad():
                theta, S = POL.kalman_update(theta, S, u.detach(), df.detach(), self.sig_est, kal["s_obs"], mv)
            em = fs - tgt
            miss_new = (em * (em @ Qn)).sum(1)
            QSQ = Qn[None] * S2[:, None, :] @ Qn                        # Q diag(s^2) Q
            nm_a = 4 * (e * (QSQ @ e[..., None])[..., 0]).sum(1)
            QS = Qn[None] * S2[:, None, :]
            nm_b = 2 * torch.diagonal(QS @ QS, dim1=1, dim2=2).sum(1)
            worse = mv & (miss_new > best_miss + 2 * torch.sqrt(nm_a + nm_b))
            acc = mv & ~worse
            # revert: movers back to best, strengths back to best
            xb, dkb = best_u[:, :7], best_u[:, 7:]
            dback = (A @ (xb - x_new).T).T
            nwb = torch.ceil(dback.abs().max(1).values / POL.STEP - 1e-9).clamp(min=1)
            err_r, t_r = self.write(err, dback.abs() > 1e-9, t, nwb)
            t_r = t_r + ((dkb - dk_new).abs() > 1e-9).any(1).float() * (20.0 / 60 + self.env["write_min"])
            err = torch.where(worse[:, None], err_r, err)
            t = torch.where(worse, t_r, t)
            frame = torch.cat([u / stepv, torch.asinh(df / self.tol_in)], 1)
            hist = torch.where(mv[:, None, None], torch.cat([frame[:, None], hist[:, :-1]], 1), hist)
            x = torch.where(worse[:, None], xb, torch.where(acc[:, None], x_new, x))
            dk = torch.where(worse[:, None], dkb, torch.where(acc[:, None], dk_new, dk))
            net_m = (A @ x.T).T
            here_sum = torch.where(again[:, None], here_sum + fs,
                                   torch.where(worse[:, None], best_f, torch.where(acc[:, None], fs, here_sum)))
            here_n = torch.where(again, here_n + 1, torch.where(mv, torch.ones_like(here_n), here_n))
            better = acc & (miss_new < best_miss)
            best_miss = torch.where(better, miss_new, best_miss)
            best_u = torch.where(better[:, None], torch.cat([x_new, dk_new], 1), best_u)
            best_f = torch.where(better[:, None], fs, best_f)
            lam = torch.where(worse, 4 * lam, torch.where(acc, torch.clamp(lam / 3, min=1e-4), lam))
            flags_rev = torch.where(mv, worse.float(), flags_rev)
            within, floor = self.verdict_j(here_sum / here_n[:, None], tgt, here_n)
            ok = alive & within & (here_n >= 2)
            done_at = torch.where(ok, scans, done_at)
            done = done | ok
            if gate_rules:
                stopped = stopped | (alive & ~ok & floor & (here_n >= 2))
            d_true = self.f_true_j(net_m, err, dk, t, walk) - tgt
            m_true = (d_true * (d_true @ Qn)).sum(1)
            c = (1 - self.p_within_j(d_true)) + alpha * torch.log1p(m_true / self.floorQ) \
                + beta * ((u / stepv) ** 2).sum(1)
            if FOCUS is not None:
                F = torch.as_tensor(FOCUS, dtype=dk.dtype, device=dev)
                c = c + FOCUS_GAMMA * (((dk - self.T["dk_star"]) @ F.T) ** 2).sum(1)    # from the reference's strengths
            cost = cost + torch.where(alive & ~ok, c, torch.zeros_like(c))
        d_end = PL.g_lin_torch(self.T, net_m + err, dk) - self.g_star
        tl = self.tol_in
        tw = (d_end.abs() <= tl).all(1)
        st = {"done": done, "done_at": done_at, "true_within": tw, "true_miss": (d_end * (d_end @ Qn)).sum(1)}
        return cost, st
