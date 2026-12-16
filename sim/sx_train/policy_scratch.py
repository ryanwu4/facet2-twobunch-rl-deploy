"""The from-scratch movers policy (Ryan 12-14, evening): the network outputs the move itself, no Kalman or least-squares
step underneath, trained by BPTT through the randomised plant (as the LPS controller).

Inputs (181): asinh(error / tol) of the 12 features (f the mean of the scans at the present point, tol =
max(TOLERANCE, 3 noise)); the last 8 moves, newest first, dx / step (7) and asinh(df / tol) (12); the room to the
bounds in + and in -, clipped at one write, / step (14); flags: scans used / 10, the last move was reverted, two scans
at this point (3). No model response as an input (a fixed grid prior would be a constant: no information).
Output: dx = step tanh(net(inputs)), clipped to the bounds.
Its R (for correct()'s "R dx below the noise" stop): the fixed prior it is given (the model's, or the grid median).

Training (ScratchEnv): correct()'s loop as policy.Env, each scan's cost on the state it scanned; correct()'s stops
(floor verdict on two scans, "R dx below the noise", "moves nothing") end an episode with the rest of its scans charged
at the state it stopped in (so stopping is no cheaper than staying), the last two only after `stops_after` steps (a
fresh net proposes ~0 and would stop at once, with no gradient).
"""
from __future__ import annotations

import math

import torch

import common as C
import plant as PL
import policy as POL

NH = POL.NH
STEP = POL.STEP


def n_inputs() -> int:
    return 12 + NH * 19 + 14 + 3


def build_obs(e_t, hist, room_p, room_m, flags):
    return torch.cat([torch.asinh(e_t), hist.flatten(1), room_p, room_m, flags], 1)


def act(net, obs, lo_d, hi_d):
    dx = STEP * torch.tanh(net(obs))
    return torch.minimum(torch.maximum(dx, lo_d), hi_d)


def n_priv(mode) -> int:
    """12-14 diagnosis ablations: "R" the true axis columns (12 x 7, asinh(R step / noise)); "sign" the four S1
    columns' signs against the grid median (noise-whitened cosine, +-1)."""
    return {"none": 0, "R": 84, "sign": 4}[mode]


def priv_features(mode, T, A, R_stop):
    if mode == "none":
        return None
    Rax = torch.einsum("bfm,ma->bfa", T["R"], A)                       # (B, 12, 7) true, per mm
    n = T["noise_est"][:, :, None]
    if mode == "R":
        return torch.asinh(Rax * STEP / n).flatten(1)
    c = ((Rax / n) * (R_stop[None] / n)).sum(1)[:, :4]
    return torch.sign(c)


def make_net(hidden=256, layers=2, extra=0):
    net = POL.Net(n_inputs() + extra, 7, hidden, layers)
    torch.nn.init.normal_(net.head.weight, std=0.01)
    return net


class ScratchEnv(POL.Env):
    rdx_stop = True                                           # False: the deployed loop for base "none" (12-14 evening)
    priv_mode = "none"                                        # 12-14 diagnosis: privileged inputs (n_priv)

    def __init__(self, T, kind_hidden, env, device, gen, R_stop, kalman=POL.KALMAN):
        super().__init__(T, kind_hidden, env, device, gen, kalman)
        self.R_stop = R_stop.to(device)                       # (12, 7) the fixed prior for the "R dx" stop
        self.priv = priv_features(self.priv_mode, self.T, self.A, self.R_stop)

    def rollout(self, net, max_scans=C.MAX_SCANS, alpha=0.2, beta=0.01, gate_rules=False, all_stops=True,
                stop_charge="state", **_):
        """stop_charge: what a stop (not within) costs per remaining scan: "state" = the stop state's cost, "full" = a
        failure's (1 + the miss term), as the gate scores it."""
        B, dev, A = self.B, self.dev, self.A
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
        hist = torch.zeros(B, NH, 19, device=dev)
        flags_rev = torch.zeros(B, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        stopped = torch.zeros(B, dtype=torch.bool, device=dev)
        scans = torch.ones(B, device=dev)
        cost = torch.zeros(B, device=dev)
        done_at = torch.full((B,), float("nan"), device=dev)
        n_rev, n_mv, sum_dx = torch.zeros((), device=dev), torch.zeros((), device=dev), torch.zeros((), device=dev)

        def state_cost(d):
            m = ((self.W * d) ** 2).sum(1)
            return (1 - self.p_within(d)) + alpha * torch.log1p(m / self.floor)

        within, floor = self.verdict(here_sum / here_n[:, None], tgt, here_n)
        for k in range(1, max_scans):
            alive = ~done & ~stopped
            # floor verdict on two scans: correct() stops (not within)
            fl_stop = alive & floor & ~within & (here_n >= 2)
            again = alive & ~fl_stop & (within | floor) & (here_n < 2)
            mv = alive & ~fl_stop & ~again
            f = here_sum / here_n[:, None]
            e = f - tgt
            lo, hi = POL.bounds_t(net_m, x, self.abs0)
            lo_d = torch.maximum(lo - x, torch.full_like(x, -STEP))
            hi_d = torch.minimum(hi - x, torch.full_like(x, STEP))
            flags = torch.stack([scans / max_scans, flags_rev, (here_n >= 2).float()], 1)
            obs = build_obs(e / self.tol_in, hist, torch.clamp(hi - x, 0, STEP) / STEP,
                            torch.clamp(x - lo, 0, STEP) / STEP, flags)
            if self.priv is not None:
                obs = torch.cat([obs, self.priv], 1)
            dx = act(net, obs, lo_d, hi_d)
            if all_stops:                                      # correct()'s two stops before a move
                small = dx.abs().max(1).values < 1e-3
                if self.rdx_stop:
                    small = small | ((dx @ self.R_stop.T).abs() < self.sig_est).all(1)
                mv_stop = mv & small
            else:
                mv_stop = torch.zeros_like(mv)
            stop_now = fl_stop | mv_stop
            if stop_now.any():                                 # the rest of the scans charged where it stopped
                d_now = self.f_true(net_m, err, t, walk) - tgt
                per = state_cost(d_now)
                if stop_charge == "full":
                    per = 1 + alpha * torch.log1p(((self.W * d_now) ** 2).sum(1) / self.floor)
                cost = cost + torch.where(stop_now, (max_scans - scans) * per, torch.zeros_like(cost))
            stopped = stopped | stop_now
            mv = mv & ~mv_stop
            alive = alive & ~stop_now
            dx = torch.where(mv[:, None], dx, torch.zeros_like(dx))
            x_new = x + dx
            net_new = (A @ x_new.T).T
            moved = (A.abs() @ (dx.abs() > 1e-12).float().T).T > 0
            err_m, t_m = self.write(err, moved, t)
            err = torch.where(mv[:, None], err_m, err)
            t = torch.where(mv, t_m, t)
            fs, t, walk_s = self.scan(net_new, err, t, walk)
            walk = torch.where(alive[:, None], walk_s, walk)
            scans = scans + alive.float()
            # cost of this scan, on the state it scanned (before any revert)
            d_scan = self.f_true(net_new, err, t, walk) - tgt
            c = state_cost(d_scan) + beta * ((dx / STEP) ** 2).sum(1)
            df = fs - f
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
            here_sum = torch.where(again[:, None], here_sum + fs,
                                   torch.where(worse[:, None], best_f, torch.where(acc[:, None], fs, here_sum)))
            here_n = torch.where(again, here_n + 1, torch.where(mv, torch.ones_like(here_n), here_n))
            better = acc & (miss_new < best_miss)
            best_miss = torch.where(better, miss_new, best_miss)
            best_x = torch.where(better[:, None], x_new, best_x)
            best_f = torch.where(better[:, None], fs, best_f)
            flags_rev = torch.where(mv, worse.float(), flags_rev)
            n_rev, n_mv = n_rev + worse.float().sum(), n_mv + mv.float().sum()
            sum_dx = sum_dx + torch.where(mv, dx.abs().max(1).values, torch.zeros_like(scans)).sum()
            within, floor = self.verdict(here_sum / here_n[:, None], tgt, here_n)
            ok = alive & within & (here_n >= 2)
            done_at = torch.where(ok, scans, done_at)
            done = done | ok
            cost = cost + torch.where(alive & ~ok, c, torch.zeros_like(c))
        d_end = PL.g_lin_torch(self.T, net_m + err, torch.zeros_like(self.T["dk_star"])) - self.g_star
        st = {"done": done, "done_at": done_at, "true_within": (d_end.abs() <= self.tol_in).all(1),
              "true_miss": ((self.W * d_end) ** 2).sum(1), "stopped": stopped,
              "revert_frac": float(n_rev / n_mv.clamp(min=1)), "mean_max_dx": float(sum_dx / n_mv.clamp(min=1))}
        return cost, st
