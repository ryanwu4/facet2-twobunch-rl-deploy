"""The slice-BPM analysis of one jaw sweep, numpy only, no machine access: each shot's energy, charge and position and
angle at z_target from BPMs 2445, 3156 and 3218; the shots kept; the objective J; the per-bunch features; the checks
of a sweep.

Ported, with his OK, from Yiheng Ye's control-room code (slicebpm2027_1204, 12-04):
- slice_bpm.py: analyze_continuous, the shot filter run_scan_multi uses (charge 0.05-0.30 nC), the Q0D transport,
  Z_LOCATIONS and resolve_z;
- objective.py: evaluate_objective at ObjectiveConfig's defaults (two bunches, split at the charge dip);
- response.py: sweep_features;
- slice_opt.py: the shot count and rejected-fraction checks of scan_is_valid.
The formulas and their order are his, so the results equal his to float precision (tests/test_slicebpm.py runs his
code on the 12-04 scans). Pandas tables are replaced by dicts of arrays.

- analyze(): every shot of a sweep, and which the filter keeps
- objective(): J, its parts, the drive - witness offsets and the witness / drive split
- features(): per-bunch slopes a1 and curvatures a2, drive - witness offsets, each also on the even and odd halves
- checks(): what a sweep must pass to be used
"""
from __future__ import annotations

import numpy as np

Z_3156, Z_3218 = 1991.31, 1997.77       # BPM z, m (linac coordinates)
Z_Q0D, Q0D_LENGTH = 1996.98244, 1.0     # Q0D centre and effective length, m (his calcIPTransport)
E0, E_SLOPE = 10.0, 0.0834              # energy: E [GeV] = E0 + E_SLOPE x BPM 2445 x [mm]
NUM_PAR_TO_NC = 1.602e-10               # TMIT (electrons) to nC
CHARGE_NC = (0.05, 0.30)                # a shot is kept if its slice charge is inside (run_scan_multi's filter)
# the BPM columns, named as his HDF5 files name them (raw/bpm): reading _ BPM number
COLUMNS = ["X_3156", "Y_3156", "TMIT_3156", "X_3218", "Y_3218", "TMIT_3218", "X_2445", "Y_2445", "TMIT_2445"]

# Beamline z (m). Any number may be used as z_target too.
Z_LOCATIONS = {
    "PIC_CENT": 1992.8200, "FILG": 1993.2217, "FILG-6": 1993.2217 - 0.06, "FILG-8": 1993.2217 - 0.08,
    "FILS": 1993.2737, "IPOTR1P": 1993.7400, "IPOTR1": 1993.8300, "PENT": 1993.8700, "PENT+20": 1993.8700 + 0.2,
    "PENT+25": 1993.8700 + 0.25, "PENT+75": 1993.8700 + 0.75, "IPWS1": 1993.9100, "PEXT": 1995.0400,
    "IPOTR2": 1995.0900, "BEWIN2": 1996.1000, "EDC_SCREEN": 2010.4999, "DTOTR": 2015.2598, "LFOV": 2015.6298,
    "CHER": 2016.2200, "PRDMP": 2017.5299,
}

# The objective at his ObjectiveConfig defaults
PLANES = ("x", "xp", "y", "yp")
GRID = np.linspace(0.0, 1.0, 201)
BETA = 0.7                  # m, Twiss beta of both planes at z_target (alpha 0), until the design Twiss is set
WITNESS_WEIGHT, DRIVE_WEIGHT, OFFSET_WEIGHT, HOOK_WEIGHT = 1.0, 0.5, 1.0, 0.25
HOOK_BETA = 0.7             # m: the end bend enters as HOOK_WEIGHT x HOOK_BETA / 2 x H_A H_B
HOOK_PLANES = ("xp", "yp")
KNEES = (0.5,)              # the end bend's knee, fraction of the witness from its low-energy end
WIDTH = 0.05                # kernel width, fraction of the pulses in energy order
CLIP = 2.5                  # hard filter: pulses beyond CLIP x the local rms from the local-linear curve are dropped
DIP_WINDOW = (0.05, 0.40)   # the witness / drive dip is searched here (fraction of the pulses in energy order)
DIP_MIN_DEPTH = 0.05
WITNESS_FRAC = 0.30         # the split when there is neither a dip nor a witness edge
FLOOR = 1.0                 # um urad, floor of log10 J
MIN_PULSES = 8              # features: fewest pulses per bunch

# The checks of a sweep (scan(); Ryan 12-14)
MIN_SHOTS = 75              # kept shots (his val_min_shots)
MAX_REJECTED = 0.25         # fraction of the shots the filter drops (his val_max_rejected_fraction)
MAX_HOLE_GEV = 0.030        # largest energy gap between kept shots
JAW_TOL_MM = 0.3            # each jaw within this of the programme at the sweep's start and end (his jaw_tolerance; on
                            # 12-04 the right jaw stopped up to 0.24 mm short of its setpoint)


def resolve_z(z) -> float:
    """z_target in m: a number, or a name in Z_LOCATIONS."""
    if isinstance(z, str):
        if z not in Z_LOCATIONS:
            raise ValueError(f"unknown z location {z!r}; known: {list(Z_LOCATIONS)}")
        return Z_LOCATIONS[z]
    return float(z)


def transport(q0d_kG: float) -> np.ndarray:
    """The 4x4 (x, x', y, y') transport from BPM 3156 to BPM 3218: drift, Q0D (thick, at 10 GeV), drift."""
    d1 = Z_Q0D - Z_3156 - Q0D_LENGTH / 2
    d2 = Z_3218 - Z_Q0D - Q0D_LENGTH / 2
    return _drift(d2) @ _quad(q0d_kG, Q0D_LENGTH) @ _drift(d1)


def _drift(d):
    M = np.eye(4)
    M[0, 1] = d
    M[2, 3] = d
    return M


def _quad(B, L_eff, E=10.0):
    if B == 0:
        return _drift(L_eff)
    k = 0.299792458 * abs(B * 0.1) / E
    phi = L_eff * np.sqrt(k)
    sk = np.sqrt(k)
    m_F = np.array([[np.cos(phi), np.sin(phi) / sk], [-sk * np.sin(phi), np.cos(phi)]])
    m_D = np.array([[np.cosh(phi), np.sinh(phi) / sk], [sk * np.sinh(phi), np.cosh(phi)]])
    M = np.eye(4)
    if B > 0:
        M[0:2, 0:2] = m_F
        M[2:4, 2:4] = m_D
    else:
        M[0:2, 0:2] = m_D
        M[2:4, 2:4] = m_F
    return M


def analyze(columns: dict, jaw_log: list, q0d_kG: float, z_target) -> dict:
    """Every shot of a sweep (his analyze_continuous): {name: array}, one entry per shot, and "kept", the shots inside
    CHARGE_NC with every BPM reading finite.

    columns: the BPM history buffers, {COLUMNS name: array}; all are cut to the shortest. jaw_log: (seconds since the
    start, left, right readback) polled during the sweep; each shot's jaw positions are interpolated from it, with
    the shots evenly spread between its first and last entry. Positions in um and angles in urad at z_target, charge
    in nC, energy in GeV, the BPM readings in mm.
    """
    z = resolve_z(z_target)
    M = transport(q0d_kG)
    M11, M12, M33, M34 = M[0, 0], M[0, 1], M[2, 2], M[2, 3]
    n = min(len(columns[c]) for c in COLUMNS)
    x1, y1 = (np.asarray(columns[c][:n], float) for c in ("X_3156", "Y_3156"))
    x2, y2 = (np.asarray(columns[c][:n], float) for c in ("X_3218", "Y_3218"))
    x_2445, tmit = (np.asarray(columns[c][:n], float) for c in ("X_2445", "TMIT_2445"))
    if jaw_log:
        log = np.asarray(jaw_log, float)
        times = np.linspace(log[0, 0], log[-1, 0], n)
        jaw_left, jaw_right = np.interp(times, log[:, 0], log[:, 1]), np.interp(times, log[:, 0], log[:, 2])
    else:
        jaw_left = jaw_right = np.full(n, np.nan)
    xp = (x2 - M11 * x1) / M12
    yp = (y2 - M33 * y1) / M34
    x_at_z = x1 + xp * (z - Z_3156)
    y_at_z = y1 + yp * (z - Z_3156)
    charge = tmit * NUM_PAR_TO_NC
    finite = np.all([np.isfinite(v) for v in (x1, y1, x2, y2, x_2445, tmit)], axis=0)
    kept = (charge > CHARGE_NC[0]) & (charge < CHARGE_NC[1]) & finite
    return {"n_total": n, "z_target": z, "q0d_kG": q0d_kG, "jaw_left": jaw_left, "jaw_right": jaw_right,
            "energy": E0 + E_SLOPE * x_2445, "x": x_at_z * 1000, "y": y_at_z * 1000, "xp": xp * 1000, "yp": yp * 1000,
            "charge": charge, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "x_2445": x_2445, "tmit": tmit, "kept": kept}


def _pulses(shots: dict):
    """The kept shots with finite energy, charge and slice coordinates (his dropna): E, q, V (n, 4) and their index
    among all shots."""
    V = np.column_stack([shots[u] for u in PLANES])
    ok = shots["kept"] & np.isfinite(shots["energy"]) & np.isfinite(shots["charge"]) & np.all(np.isfinite(V), axis=1)
    return shots["energy"][ok], shots["charge"][ok], V[ok], np.flatnonzero(ok)


def energy_order(energy):
    """Rank of each pulse in energy, scaled to [0, 1]."""
    e = np.asarray(energy, float)
    return np.argsort(np.argsort(e, kind="stable"), kind="stable") / max(len(e) - 1, 1)


def kernel_curve(r, v, x, width, w=None):
    K = np.exp(-0.5 * ((np.asarray(x)[:, None] - r[None, :]) / width) ** 2)
    if w is not None:
        K = K * w[None, :]
    return (K * v[None, :]).sum(1) / K.sum(1)


def find_dip(r, q, width=0.04, lo=0.05, hi=0.7, right_max=0.9, rel=0.5, min_depth=0.05, shallow=0.02,
             shallow_drop=0.4, shallow_reach=0.15):
    """(r, depth) of the witness / drive dip of the smoothed charge (his rule 'first'): the first local minimum in
    [lo, hi] from the low-energy end that is clear (depth >= max(min_depth, rel x the deepest)) or the shallow end of
    the witness fall; a minimum below r = 0.1 after a peak in the first pulses, with a taller peak after it and depth
    below 0.15, is a wiggle before the witness and skipped. (nan, 0) if there is none."""
    s = kernel_curve(r, q, GRID, width)
    cand = []
    for i in range(1, len(GRID) - 1):
        if not (lo <= GRID[i] <= hi and s[i] <= s[i - 1] and s[i] <= s[i + 1]):
            continue
        right = s[i + 1:][GRID[i + 1:] <= right_max]
        if not len(right):
            continue
        L, R = s[:i].max(), right.max()
        d = 1 - s[i] / min(L, R)
        if GRID[i] < 0.1 and GRID[np.argmax(s[:i])] < 0.03 and R > L and d < 0.15:
            continue
        cand.append((GRID[i], d, 1 - s[i] / L))
    if not cand:
        return np.nan, 0.0
    dmax = max(d for _, d, _ in cand)
    w = GRID <= hi
    steep = GRID[w][np.argmin(np.gradient(s[w]))]
    for g, d, drop in cand:
        if d >= max(min_depth, rel * dmax) or (steep < g <= steep + shallow_reach and d >= shallow
                                               and drop >= shallow_drop):
            return float(g), float(d)
    return np.nan, 0.0


def find_edge(r, q, width=0.04):
    """Half-height point of the falling edge after the charge maximum of the lower half."""
    s = kernel_curve(r, q, GRID, width)
    i0 = np.argmax(np.where(GRID < 0.5, s, -np.inf))
    half = 0.5 * (s[i0] + np.median(s[GRID > 0.5]))
    j = np.where((GRID > GRID[i0]) & (s < half))[0]
    return GRID[j[0]] if len(j) else np.nan


def find_foot(r, q, width=0.04, frac=0.2, hi=1.0):
    """Foot of the witness falling edge, the split when there is no dip: after the steepest fall of the smoothed
    charge within 0.1 of the half-height edge, the first point where the slope is back to frac of the steepest;
    at most hi."""
    s = kernel_curve(r, q, GRID, width)
    e = find_edge(r, q, width)
    if not np.isfinite(e):
        return np.nan
    ds = np.gradient(s, GRID)
    w = (GRID >= e - 0.1) & (GRID <= min(e + 0.1, hi))
    if not w.any():
        return min(e, hi)
    i1 = np.flatnonzero(w)[np.argmin(ds[w])]
    j = np.where((GRID > GRID[i1]) & (ds > frac * ds[i1]))[0]
    return float(min(GRID[j[0]] if len(j) else e, hi))


def local_linear(r, v, x, width):
    """Local-linear Gaussian-kernel regression of v(r) at x."""
    K = np.exp(-0.5 * ((x[:, None] - r[None, :]) / width) ** 2)
    S0, S1, S2 = K.sum(1), (K * r).sum(1), (K * r * r).sum(1)
    T0, T1 = (K * v).sum(1), (K * v * r).sum(1)
    return ((S2 * T0 - S1 * T1) + (S0 * T1 - S1 * T0) * x) / (S0 * S2 - S1 ** 2)


def hard_filter(r, V, clip=CLIP, width=WIDTH, window=0.1, n_pass=4):
    """The pulses kept by the iterative cut: a residual from the local-linear curve above clip x the local rms
    (Gaussian window, 1.2533 x mean |residual|) in any plane drops the pulse."""
    keep = np.ones(len(r), bool)
    for _ in range(n_pass):
        bad = np.zeros(len(r), bool)
        K = np.exp(-0.5 * ((r[:, None] - r[None, keep]) / window) ** 2)
        for j in range(V.shape[1]):
            res = V[:, j] - local_linear(r[keep], V[keep, j], r, width)
            s = 1.2533 * (K * np.abs(res[keep])[None, :]).sum(1) / K.sum(1)
            bad |= np.abs(res) > clip * s
        keep = ~bad
    return keep


def split_bunches(r, q):
    """(witness mask, drive mask, boundary r, dip depth): the witness is below the dip; without a dip, below the foot
    of its falling edge; without that, the lowest WITNESS_FRAC of the pulses."""
    dip, depth = find_dip(r, q, lo=DIP_WINDOW[0], hi=DIP_WINDOW[1], min_depth=DIP_MIN_DEPTH)
    if not np.isfinite(dip):
        b = find_foot(r, q, hi=DIP_WINDOW[1])
        b = b if np.isfinite(b) else np.quantile(r, WITNESS_FRAC)
    else:
        b = dip
    return r < b, r >= b, float(b), float(depth)


def half_curves(r, v, width):
    """Kernel curves of the even / odd pulses (energy order) on the grid inside [min r, max r]."""
    idx = np.argsort(r)
    A_, B_ = idx[0::2], idx[1::2]
    g = GRID[(GRID >= r.min()) & (GRID <= r.max())]
    return g, kernel_curve(r[A_], v[A_], g, width), kernel_curve(r[B_], v[B_], g, width)


def knee_basis(t, k):
    return np.clip(1 - t / k, 0, None)


def bend_fit(t, v, k):
    """(H, its error, residual sum of squares, (a, b, H)) of v = a + b t + H max(0, 1 - t/k), least squares."""
    A = np.column_stack([np.ones(len(t)), t, knee_basis(t, k)])
    cov = np.linalg.pinv(A.T @ A)
    c = cov @ A.T @ v
    rss = float(((v - A @ c) ** 2).sum())
    return float(c[2]), float(np.sqrt(max(rss, 0.0) / max(len(t) - 3, 1) * cov[2, 2])), rss, c


def end_bend(r, v, knees=KNEES):
    """End bend of the witness curve v(r), t = 0 at its low-energy end and 1 at the boundary: H_A and H_B, the bends
    of the even and odd pulses at the knee with the smallest residual for all pulses (0 if no knee fits)."""
    o = np.argsort(r)
    r, v = r[o], v[o]
    t = (r - r[0]) / max(r[-1] - r[0], 1e-12)
    A_, B_ = np.arange(0, len(t), 2), np.arange(1, len(t), 2)
    best = None
    for k in knees:
        nb = [(knee_basis(t[s], k) > 0).sum() for s in (A_, B_)]
        n0 = [(knee_basis(t[s], k) == 0).sum() for s in (A_, B_)]
        if min(nb) < 2 or min(n0) < 3:
            continue
        H, e, rss, cf = bend_fit(t, v, k)
        if best is None or rss < best[3]:
            best = (k, H, e, rss, cf)
    if best is None:
        return 0.0, 0.0
    k = best[0]
    return bend_fit(t[A_], v[A_], k)[0], bend_fit(t[B_], v[B_], k)[0]


def _wmean(v, w):
    return float(np.average(v, weights=w))


def action_weights() -> np.ndarray:
    """(4, 4) W with J's part = sum_ij W_ij <du_i du_j>: 1/2 (gamma, 2 alpha, beta) per plane, alpha 0."""
    W = np.zeros((4, 4))
    for i in (0, 2):
        W[i, i], W[i + 1, i + 1] = 0.5 / BETA, 0.5 * BETA
    return W


def objective(shots: dict) -> dict:
    """J of one sweep (his evaluate_objective at the default ObjectiveConfig), in um urad: the mean Courant-Snyder
    action of the slice errors, J = F_witness + offset + 0.5 F_drive + 0.25 hook, every term split-half (the even and
    odd pulses in energy order measured apart and multiplied, so pulse noise cancels).

    Returns J, log10 J (floored at FLOOR), parts (4 x 4: witness, drive, offset, hook by plane x, x', y, y'),
    offset (drive - witness charge-weighted mean, um / urad), n_pulses, boundary and dip depth, and for the figure
    the pulses it used, after the hard filter ("used": their index among all shots), and the witness and drive masks
    over those.
    """
    E, q, V, index = _pulses(shots)
    r = energy_order(E)
    keep = hard_filter(r, V)
    q, V, r, E = q[keep], V[keep], r[keep], E[keep]
    wit, dri, b, depth = split_bunches(r, q)
    W = action_weights()
    parts = np.zeros((4, 4))
    offset = np.zeros(4)
    order = np.argsort(r)
    half = np.zeros(len(r), int)
    half[order[1::2]] = 1                                               # 0 = A (even), 1 = B (odd)
    for row, sel, weight in ((0, wit, WITNESS_WEIGHT), (1, dri, DRIVE_WEIGHT)):
        rs = r[sel]
        hc = [half_curves(rs, V[sel, j], WIDTH) for j in range(4)]
        gw = np.ones_like(hc[0][0])
        gw = gw / gw.sum()
        dA = np.array([h[1] - (gw * h[1]).sum() for h in hc])            # (4, n_grid) deviations of the A curves
        dB = np.array([h[2] - (gw * h[2]).sum() for h in hc])
        C = 0.5 * ((gw * dA) @ dB.T + (gw * dB) @ dA.T)                   # split-half covariance (4, 4)
        parts[row] = weight * (W * C).sum(1)
    for j in range(4):
        offset[j] = _wmean(V[dri, j], q[dri]) - _wmean(V[wit, j], q[wit])
    D = np.array([[_wmean(V[dri & (half == h), j], q[dri & (half == h)]) -
                   _wmean(V[wit & (half == h), j], q[wit & (half == h)]) for j in range(4)] for h in (0, 1)])
    Co = 0.5 * (np.outer(D[0], D[1]) + np.outer(D[1], D[0]))
    parts[2] = OFFSET_WEIGHT * (W * Co).sum(1)
    for j, u in enumerate(PLANES):
        if u in HOOK_PLANES:
            HA, HB = end_bend(r[wit], V[wit, j])
            parts[3, j] = 0.5 * HOOK_BETA * HOOK_WEIGHT * HA * HB
    J = float(parts.sum())
    return {"J": J, "log10": float(np.log10(max(J, FLOOR))), "parts": parts, "offset": offset, "n_pulses": len(r),
            "boundary": b, "dip_depth": depth, "used": index[keep], "witness": wit, "drive": dri}


def _poly(d, v):
    A = np.column_stack([np.ones_like(d), d, d * d])
    c, *_ = np.linalg.lstsq(A, v, rcond=None)
    return c[1] / 1e3, c[2] / 1e6           # um per unit delta -> mm; um per delta^2 -> m (urad -> mrad, rad)


def _group(d, V, tag, out):
    dc = d - d.mean()
    o = np.argsort(d)
    halves = (o[0::2], o[1::2])
    out[f"{tag}_sdelta"] = float(dc.std())
    for j, u in enumerate(PLANES):
        out[f"{tag}_a1_{u}"], out[f"{tag}_a2_{u}"] = _poly(dc, V[:, j])
        for h, s in zip("AB", halves):
            out[f"{tag}_a1_{u}_{h}"], out[f"{tag}_a2_{u}_{h}"] = _poly(dc[s] - dc[s].mean(), V[s, j])


def features(shots: dict) -> dict:
    """Features of one sweep (his sweep_features), on the pulses and split of objective(): per bunch (wit, dri) and
    plane u, u = c0 + a1 d + a2 d^2 with d = delta - <delta> of the bunch and delta = E / <E> - 1: a1 (mm, or mrad
    for angles, per unit delta) the first-order slice dispersion, a2 (m, or rad) the second order; off_u, drive -
    witness charge-weighted mean (um, urad). Each also on the even (A) and odd (B) pulses in energy order, so a sweep
    carries its own noise: sigma ~ |A - B| / 2. Raises ValueError if a bunch has fewer than MIN_PULSES pulses."""
    E, q, V, _ = _pulses(shots)
    r = energy_order(E)
    keep = hard_filter(r, V)
    E, q, V, r = E[keep], q[keep], V[keep], r[keep]
    delta = E / E.mean() - 1.0
    out = {"n_pulses": float(len(r)), "E_mean": float(E.mean())}
    wit, dri, b, depth = split_bunches(r, q)
    out.update(boundary=float(b), dip_depth=float(depth), n_wit=float(wit.sum()), n_dri=float(dri.sum()))
    if min(wit.sum(), dri.sum()) < MIN_PULSES:
        raise ValueError(f"too few pulses in a bunch (witness {wit.sum()}, drive {dri.sum()})")
    _group(delta[wit], V[wit], "wit", out)
    _group(delta[dri], V[dri], "dri", out)
    o = np.argsort(r)
    half = np.zeros(len(r), int)
    half[o[1::2]] = 1
    for j, u in enumerate(PLANES):
        def mw(s):
            return float(np.average(V[s, j], weights=q[s]))
        out[f"off_{u}"] = mw(dri) - mw(wit)
        out[f"off_{u}_A"] = mw(dri & (half == 0)) - mw(wit & (half == 0))
        out[f"off_{u}_B"] = mw(dri & (half == 1)) - mw(wit & (half == 1))
    return out


def checks(shots: dict, jaw_log: list, sweep: tuple, gap: float, end_readbacks: tuple) -> dict:
    """The checks a sweep must pass, {name: (passed, what was found)}:
    - shots: at least MIN_SHOTS kept (fewer can't give both bunches' slopes);
    - rejected: at most MAX_REJECTED of the shots dropped by the filter (more means charge outside the window: a jaw
      off its programme, or beam loss);
    - energy hole: no gap above MAX_HOLE_GEV between kept shots' energies (the slopes would bridge it);
    - jaws: each jaw's first logged readback, and its readback after the sweep (end_readbacks: left, right), within
      JAW_TOL_MM of the programme (sweep: from, to of the left jaw; the right jaw at the left plus `gap`). On 12-04
      scans 26, 27, 32, 48, 52, 54, 59, 64 and 66 the left jaw never left the start.
    And "gap", a note that is never a refusal: the median measured gap (right - left readback) against its setting.
    It wandered 0.15-0.27 mm at one 0.3 mm setting on 12-04.
    """
    kept = int(shots["kept"].sum())
    n = shots["n_total"]
    rejected = 1 - kept / n if n else 1.0
    energy = np.sort(shots["energy"][shots["kept"]])
    hole = float(np.max(np.diff(energy))) if kept > 1 else np.inf
    log = np.asarray(jaw_log, float).reshape(-1, 3)
    start, end = sweep
    programme = {"left": (start, end), "right": (start + gap, end + gap)}
    first = dict(zip(("left", "right"), log[0, 1:] if len(log) else (np.nan, np.nan)))
    last = dict(zip(("left", "right"), end_readbacks))
    off = [f"{side} {first[side]:.2f} -> {last[side]:.2f} (programme {a:.2f} -> {b:.2f})"
           for side, (a, b) in programme.items()
           if not (abs(first[side] - a) <= JAW_TOL_MM and abs(last[side] - b) <= JAW_TOL_MM)]
    gaps = log[:, 2] - log[:, 1]
    return {"shots": (kept >= MIN_SHOTS, f"{kept} kept"),
            "rejected": (rejected <= MAX_REJECTED, f"{rejected:.0%} of {n} rejected"),
            "energy hole": (hole <= MAX_HOLE_GEV, f"largest gap {1e3 * hole:.0f} MeV"),
            "jaws": (not off, "; ".join(off) or "followed the programme"),
            "gap": (True, f"measured {np.median(gaps) if len(gaps) else np.nan:.3f} mm, set {gap:.3f} (note only)")}
