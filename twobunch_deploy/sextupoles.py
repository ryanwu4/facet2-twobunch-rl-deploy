"""Sextupole-mover calibration and correction against the slice-BPM features (12-17; docs/sextupole_workflow_design.md
sections 6, 7 and 10). The design, the response fit with a drift term, the action scaling, the damped bounded least
squares and the Broyden update follow Yiheng Ye's response.py (slicebpm2027, 12-04 server copy), with his OK.

Moves only through actuate.move_movers(); measures only through the `measure` function it is given (on the machine,
one automatic slice scan), which returns {"features": {...}, "sdelta": {"wit": ..., "dri": ...}, "J": ..., "path":
...}, the features in Yiheng's names (wit_a1_x, ..., off_yp) with their even / odd halves (_A, _B).

The movers are driven in seven axes: the four S1 movers' x and y, S2EL_y, S2ER_y, and S2_opp_x, which moves S2EL_x
+h and S2ER_x -h together, so the sum of the two S2 x movers (BC20's R56) never changes (Ryan 12-14). An axis's
coordinate is its net move from the arm point, in mm.

  calibrate(measure, ...)   a two-level design of all seven axes about the present point, base scans every few runs,
                            the response fitted with a drift linear in time; back to the start
  correct(measure, R, ...)  measure, solve, move, measure, update R (Broyden), until every feature is within its
                            tolerance of the target, confirmed by one more scan
  return_test(measure, ...) blocks of return trials: the reference where the beam is, then per block one detune of
                            two axes, and each method in shuffled order corrects back to the reference, then back to
                            the arm point
  reach(...)                each magnet's cam lift to spare, now and at the calibration's farthest corner (read only)

The calibration's points and each correction's and detune's room keep the session's reach (pvs.SEXT_WRITE, 0.05 mm of
cam lift) inside the movers' cams' reach (actuate.cam_margin); actuate refuses any write whose setpoints, on the way
included, pass the exact edge.
"""
from __future__ import annotations

import contextlib
import datetime
import json
import time

import numpy as np

from . import actuate, pvs, session

AXES = {    # axis: {mover: mm of the mover per mm of the axis}
    "S1EL_x": {"S1EL_x": 1.0}, "S1EL_y": {"S1EL_y": 1.0}, "S1ER_x": {"S1ER_x": 1.0}, "S1ER_y": {"S1ER_y": 1.0},
    "S2EL_y": {"S2EL_y": 1.0}, "S2ER_y": {"S2ER_y": 1.0}, "S2_opp_x": {"S2EL_x": 1.0, "S2ER_x": -1.0},
}
STEPS = {"S1EL_x": 0.5, "S1EL_y": 0.5, "S1ER_x": 0.5, "S1ER_y": 0.5,       # calibration +-h, mm (Ryan 12-14)
         "S2EL_y": 0.2, "S2ER_y": 0.2, "S2_opp_x": 0.2}
PLANES = ("x", "xp", "y", "yp")
FEATURES = [f"{b}_a1_{u}" for b in ("wit", "dri") for u in PLANES] + [f"off_{u}" for u in PLANES]
CURVATURE = [f"{b}_a2_{u}" for b in ("wit", "dri") for u in PLANES]     # m or rad per unit deviation squared
STRENGTH_STEP = 150.0   # kG BDES, the strength test's +-h on every magnet (Ryan 12-14)
# Tolerances: the slopes are dispersion (mm, mrad per unit energy deviation), the offsets drive - witness (um, urad);
# Sergei's 20 um / 20 urad at the IP is 2 mm / 2 mrad of dispersion at the bunches' 1 % energy gap.
TOLERANCE = {"a1_x": 2.0, "a1_xp": 2.0, "a1_y": 2.0, "a1_yp": 2.0, "off_x": 20.0, "off_xp": 20.0, "off_y": 20.0,
             "off_yp": 20.0}
NOISE_FACTOR = 2.5      # one scan's scatter / its split-half estimate, 12-04 repeat pairs (objective check 12-14)
BETA = 0.7              # m: J's Twiss beta at IPWS1 (alpha 0), both planes
DRIVE_WEIGHT = 0.7071   # the drive's slopes in amplitude: J weights the drive's action by 0.5 (objective check 12-14)
LAMBDA = 0.05           # damping of the least squares, a fraction of each axis's own weight (Marquardt): x4 after a
                        # revert, /3 after an accepted move (a damping in axis steps was ~1e-5 of the data: no effect)
MAX_SCANS = 10          # a correction's scans before it stops, the confirmation included
DETUNE_AXES = 2         # axes detuned per return trial, drawn at random (Ryan 12-14)
DETUNE_MM = (0.2, 0.4)  # each detuned axis's size, uniform, either sign


def design(n_runs: int, n_axes: int = len(AXES)) -> np.ndarray:
    """(n_runs, n_axes) of +-1: Sylvester Hadamard for 8 or 16 runs (16 = the 8-run design folded over, so two-axis
    interactions don't alias onto the responses; 8 runs for at most 4 axes take columns 1, 2, 4 and 7, which are free
    of that too), Plackett-Burman for 12."""
    if n_runs in (8, 16):
        H = np.array([[1]])
        while len(H) < 8:
            H = np.block([[H, H], [H, -H]])
        D = H[:, [1, 2, 4, 7][:n_axes]] if (n_runs == 8 and n_axes <= 4) else H[:, 1:n_axes + 1]
        return D if n_runs == 8 else np.vstack([D, -D])
    if n_runs == 12:
        row = np.array([1, 1, -1, 1, 1, 1, -1, -1, -1, 1, -1])
        return np.vstack([np.roll(row, k) for k in range(11)] + [-np.ones(11, int)])[:, :n_axes]
    raise ValueError("n_runs: 8, 12 or 16")


def movers(x: dict) -> dict:
    """The mover moves (mm, from the arm point) of axis coordinates `x`."""
    out = {}
    for axis, value in x.items():
        for mover, k in AXES[axis].items():
            out[mover] = out.get(mover, 0.0) + k * value
    return out


def where() -> dict:
    """The axis coordinates of the movers' net move this session (S2_opp_x from the S2 x movers' difference)."""
    net = actuate.state()["net"].get("mover", {})
    x = {a: net.get(a, 0.0) for a in AXES if a != "S2_opp_x"}
    x["S2_opp_x"] = (net.get("S2EL_x", 0.0) - net.get("S2ER_x", 0.0)) / 2
    return x


def go_to(x: dict) -> list[dict]:
    """Move the movers to axis coordinates `x` (axes not given stay), in equal writes of at most the session's step on
    every mover. Returns the ledger entries."""
    target = movers({**where(), **x})
    net = actuate.state()["net"].get("mover", {})
    delta = {m: target[m] - net.get(m, 0.0) for m in target if abs(target[m] - net.get(m, 0.0)) > 1e-9}
    if not delta:
        return []
    step = actuate.state()["write"]["mover"]["step"]
    n = int(np.ceil(max(abs(d) for d in delta.values()) / step - 1e-9))
    return [actuate.move_movers({m: d / n for m, d in delta.items()}) for _ in range(n)]


def scale(sdelta: dict) -> np.ndarray:
    """Per feature, the factor that turns it into sqrt(beam action) (um urad)^0.5, as J prices it: a slope times the
    bunch's rms energy deviation is its spread across the bunch (um or urad), an offset is one already; times
    sqrt(1 / 2 beta) for positions and sqrt(beta / 2) for angles; the drive's slopes times DRIVE_WEIGHT."""
    w = {"x": 1 / (2 * BETA), "y": 1 / (2 * BETA), "xp": BETA / 2, "yp": BETA / 2}
    out = []
    for f in FEATURES:
        bunch, u = f.split("_")[0], f.split("_")[-1]
        amplitude = 1e3 * sdelta[bunch] if "_a1_" in f else 1.0
        out.append((DRIVE_WEIGHT if bunch == "dri" else 1.0) * amplitude * np.sqrt(w[u]))
    return np.array(out)


def tolerance(noise: np.ndarray, n: int = 1, target_scans: int | None = None) -> np.ndarray:
    """Per feature, the larger of its TOLERANCE and 3 sigma of the comparison: the mean of `n` scans against a target
    that is itself the mean of `target_scans` scans (None: exact). Closer than that can't be told; at 2 sigma, twelve
    features at the target would leave one outside about half the time (the RL gate's simulation, 12-14)."""
    sigma = np.asarray(noise) * np.sqrt(1 / n + (0 if target_scans is None else 1 / target_scans))
    return np.maximum([TOLERANCE["_".join(f.split("_")[-2:])] for f in FEATURES], 3 * sigma)


def verdict(scans: list, target: np.ndarray, noise: np.ndarray, weight: np.ndarray,
            target_scans: int | None = None) -> str:
    """Judge the scans taken at the present point (feature arrays): "within" if their mean is within tolerance() of the
    target for every feature; "floor" if its weighted miss is no more than twice what noise alone gives there (another
    move would chase noise); else "move"."""
    n = len(scans)
    mean = np.mean(scans, axis=0)
    if np.all(np.abs(mean - target) <= tolerance(noise, n, target_scans)):
        return "within"
    sigma = np.asarray(noise) * np.sqrt(1 / n + (0 if target_scans is None else 1 / target_scans))
    if np.sum((weight * (mean - target)) ** 2) <= 2 * np.sum((weight * sigma) ** 2):
        return "floor"
    return "move"


_stopped: list = []      # the procedure that stopped early, for back(): (name, how to return to its start, its
                         # session's ledger, the kinds of its writes)


@contextlib.contextmanager
def _returning(name: str, restore, kinds: tuple, at_end: bool = True, resumed: bool = False):
    """Run a procedure's moves. At its normal end, restore() (back to where it started; not with `at_end` False: a
    correction stays at its result). If it stops early (a scan held, a write refused, Ctrl-C), nothing more is written:
    the movers and strengths stay where they are, and back() returns to the start when you call it (Ryan 12-14: as
    undo_all(), your call). Until then no procedure starts (its start would be the stopped point, and a later back()
    would return past it; 12-15 review): back() first, or stay(). A calibration going on from its file (`resumed`)
    takes over its own stop. `kinds`: the kinds of write the procedure makes, for back()'s message."""
    if _stopped and not (resumed and _stopped[-1][0] == name):
        raise RuntimeError(f"{_stopped[-1][0]} stopped early and the movers and strengths are still where it stopped: "
                           "sextupoles.back() returns to its start, sextupoles.stay() goes on from here")
    _stopped.clear()
    ledger = actuate.state().get("ledger")          # read now: a stop that disarms leaves no session to ask
    try:
        yield
    except BaseException:
        _stopped[:] = [(name, restore, ledger, kinds)]
        print(f"{name} stopped: nothing more written, the movers and strengths stay where they are. "
              "sextupoles.back() returns to where it started")
        raise
    if at_end:
        restore()


def back() -> None:
    """Return to where the procedure that last stopped early started. Needs the session it ran in still armed: the
    return is counted from that session's arm point, so after a disarm it is refused, with what to run in its place."""
    if not _stopped:
        raise RuntimeError("no procedure stopped early since the last back()")
    name, restore, ledger, kinds = _stopped[-1]
    if actuate.state().get("ledger") != ledger:
        raise RuntimeError(
            f"{name} ran in the session of {ledger}, which is no longer armed, and its return is counted from that "
            f"session's arm point. Arm, then actuate.undo_all({ledger!r}, kinds={kinds!r}) reverses that session's "
            "writes of those kinds, back to its arm point: for the movers that undoes its corrections too, and needs "
            "the limits section 9 arms with. Then actuate.disarm() and arm again: the session that made the undo "
            "counts it as its own move, and the end of the block would trim the strengths away again. Then, or to "
            "leave everything where it is: sextupoles.stay()")
    restore()
    _stopped.clear()                # only once it is back: a return that fails part way can be called again
    print(f"back where {name} started")


def stay() -> None:
    """Go on from where the procedure that stopped early left the movers and strengths: back() no longer returns to
    its start, and the next procedure starts from here. After a stop that disarmed it prints the undo_all() back()
    would have named (12-16 sim test: after stay() nothing else names it)."""
    if not _stopped:
        raise RuntimeError("no procedure stopped early since the last back()")
    name, _, ledger, kinds = _stopped[-1]
    print(f"staying where {name} stopped")
    if actuate.state().get("ledger") != ledger:
        print(f"its session ({ledger}) is no longer armed. If its writes aren't undone yet, back to its arm point: arm "
              f"(for the movers, with section 9's limits), actuate.undo_all({ledger!r}, kinds={kinds!r}) (it skips "
              "writes already undone), actuate.disarm()")
    _stopped.clear()


def calibrate(measure, steps: dict | None = None, runs: int = 16, base_every: int = 4,
              limit_mm: float | None = None, resume: str | None = None, axes: list[str] | None = None) -> dict:
    """Measure the response of the features to the seven axes about the present point. Two base scans, then the design
    rows (+-steps on every axis at once) with a base scan after every `base_every` rows, then two base scans; then back
    to the start. An axis whose levels would pass the movers' absolute limit has its centre shifted by just enough (the
    full step kept), and so does a magnet with a corner of the design within the session's reach (0.05 mm of cam lift)
    of its cams' edge: the shortest shift along the axes that move it alone (an S1 magnet's x and y, an S2 magnet's y;
    S2_opp_x moves both S2 magnets). The shifts are undone with the rest; a design that doesn't fit is refused. Fits
    each feature as intercept + R x + drift t over all scans. Needs a session armed with movers. Returns and saves the
    calibration.

    The scans are saved as they come (slice/calibration_progress_<time>.json). If it stops early (a scan held, a write
    refused, Ctrl-C), nothing more is written: the movers stay at the point it stopped at (back() returns to its
    start), and it says how to go on: calibrate(measure, resume=<that file>) continues with the next scan, the earlier
    ones kept."""
    if resume is not None:
        progress = json.loads(session.local(resume).read_text())
        if progress.get("ledger") != actuate.state().get("ledger"):
            raise RuntimeError(f"{resume} is a calibration of the session of {progress.get('ledger')}: its points are "
                               "counted from that session's arm point, so it can't go on in this one. A new "
                               "calibration (its scans stay in that file)")
        return _calibrate(measure, progress, session.local(resume), resumed=True)
    axes = axes or list(AXES)                       # an axis left out (its write test failed) isn't moved or fitted
    steps = {a: h for a, h in {**STEPS, **(steps or {})}.items() if a in axes}
    limit = limit_mm if limit_mm is not None else actuate.state()["write"]["mover"]["absolute"]
    start = where()
    absolute = actuate.mover_setpoints()
    centre = dict(start)
    for axis, h in steps.items():
        for mover, k in AXES[axis].items():
            for level in (-h, h):
                over = abs(absolute[mover] + k * level) - (limit - 0.02)
                if over > 0:
                    centre[axis] -= np.sign(absolute[mover] + k * level) * k * over
    reach, rolls = actuate.state()["write"]["mover"]["reach"], actuate.mover_rolls()
    half = {m: abs(d) for m, d in movers(steps).items()}           # each moved mover's half-width in the design
    solo = {m: (axis, k) for axis in steps if len(AXES[axis]) == 1 for m, k in AXES[axis].items()}
    magnets = sorted({m.split("_")[0] for m in half})
    for _ in range(20):         # each magnet's worst corner inside the cams' reach less `reach`, a worst edge at a time
        again = False
        for g in magnets:
            moves = movers({a: centre[a] - start[a] for a in centre})
            x, y = (absolute[f"{g}_{u}"] + moves.get(f"{g}_{u}", 0.0) for u in "xy")
            a, b, c = _cam_edges(rolls[g])
            over = (a * x + b * y + c + np.abs(a) * half.get(g + "_x", 0.0) + np.abs(b) * half.get(g + "_y", 0.0)
                    - (1 - reach / pvs.CAM["L"]))
            j = int(np.argmax(over))
            free = {g + "_x": a[j] if g + "_x" in solo else 0.0, g + "_y": b[j] if g + "_y" in solo else 0.0}
            norm = sum(v ** 2 for v in free.values())
            if over[j] > 1e-12 and norm > 0:
                for m, v in free.items():
                    if v:
                        centre[solo[m][0]] -= over[j] * v / norm / solo[m][1]
                again = True
        if not again:
            break
    net = actuate.state()["net"].get("mover", {})
    budget = actuate.state()["write"]["mover"]["budget"]
    for axis, h in steps.items():
        for mover, k in AXES[axis].items():
            for level in (-h, h):
                position = absolute[mover] + k * (centre[axis] - start[axis] + level)
                moved = net.get(mover, 0.0) + k * (centre[axis] - start[axis] + level)
                if abs(position) > limit + 1e-9 or abs(moved) > budget + 1e-9:
                    raise ValueError(f"{axis} +-{h} mm doesn't fit: {mover} would reach {position:+.3f} mm "
                                     f"(limit +-{limit}) or move {moved:+.3f} mm from the arm point (budget "
                                     f"+-{budget}); a smaller step for it")
    moves = movers({a: centre[a] - start[a] for a in centre})
    for g in magnets:
        x, y = (absolute[f"{g}_{u}"] + moves.get(f"{g}_{u}", 0.0) for u in "xy")
        hx, hy = half.get(g + "_x", 0.0), half.get(g + "_y", 0.0)
        spare = -max(actuate.cam_margin(x + i * hx, y + j * hy, rolls[g]) for i in (-1, 1) for j in (-1, 1))
        if spare < reach - 1e-9:
            raise ValueError(f"{g} +-{hx}, +-{hy} mm about ({x:+.3f}, {y:+.3f}) doesn't fit in its cams' reach at roll "
                             f"{rolls[g]:+.2f} mrad: a corner has {spare:+.3f} mm of cam lift to spare (keep {reach}); "
                             "a smaller step for its axes")
    shifted = {a: centre[a] - start[a] for a in axes if abs(centre[a] - start[a]) > 1e-9}
    if shifted:
        print("centre shifted from the limits: " + ", ".join(f"{a} {d:+.3f} mm" for a, d in shifted.items()))
    D = design(runs, len(axes))
    points = [("base", None)] * 2
    for i, row in enumerate(D):
        points.append(("design", row))
        if (i + 1) % base_every == 0 and i + 1 < len(D):
            points.append(("base", None))
    points += [("base", None)] * 2
    print(f"calibration: {len(points)} scans ({len(D)} design rows), steps "
          + ", ".join(f"{a} {h}" for a, h in steps.items()))
    points = [(kind, {a: centre[a] + (0.0 if row is None else float(row[j] * steps[a])) for j, a in enumerate(axes)})
              for kind, row in points]
    progress = {"start": start, "centre": centre, "steps": steps, "runs": runs, "points": points, "rows": [],
                "t0": time.time(), "axes": axes, "ledger": actuate.state()["ledger"]}
    return _calibrate(measure, progress, session.new_path("slice", "calibration_progress", ".json"))


def _calibrate(measure, progress: dict, path, resumed: bool = False) -> dict:
    """calibrate()'s scans from the first not yet taken, the progress saved after each; then the fit."""
    rows, points = progress["rows"], progress["points"]
    with _returning("the calibration", lambda: go_to(progress["start"]), ("mover",), resumed=resumed):
        try:
            for n, (kind, x) in enumerate(points[len(rows):], len(rows) + 1):
                go_to(x)
                m = measure()
                rows.append({"kind": kind, "t": time.time() - progress["t0"], "x": x, **m})
                path.write_text(json.dumps(progress, default=float))
                print(f"  {n}/{len(points)} {kind}: J {m['J']:.0f}")
        except BaseException:
            print(f"calibration stopped after {len(rows)} of {len(points)} scans; to go on: calibrate(measure, "
                  f"resume={session.relative(path)!r})")
            raise
    cal = fit(rows, progress.get("axes", list(AXES)), progress["centre"])
    cal.update(start=progress["start"], centre=progress["centre"], steps=progress["steps"], runs=progress["runs"])
    cal["path"] = str(session.save_record("slice", "calibration", cal))
    print(report(cal))
    return cal


def fit(rows: list[dict], axes: list[str], centre: dict, features: list[str] = FEATURES) -> dict:
    """Per feature, least squares f = c + R (x - centre) + drift t over the scans `rows`. The noise is the base scans'
    scatter about the fit when there are at least four, else NOISE_FACTOR times the pooled split-half estimate."""
    X = np.array([[r["x"][a] - centre[a] for a in axes] for r in rows])
    t = np.array([r["t"] for r in rows]) / 3600
    A = np.column_stack([np.ones(len(rows)), X, t])
    Y = np.array([[r["features"][f] for f in features] for r in rows])
    if len(rows) <= A.shape[1]:
        raise ValueError(f"{len(rows)} scans for {A.shape[1]} unknowns per feature")
    B, *_ = np.linalg.lstsq(A, Y, rcond=None)
    resid = Y - A @ B
    split = np.array([np.sqrt(np.mean([(r["features"][f + "_A"] - r["features"][f + "_B"]) ** 2 for r in rows])) / 2
                      for f in features])
    base = [i for i, r in enumerate(rows) if r["kind"] == "base"]
    noise = (np.sqrt((resid[base] ** 2).sum(0) / max(len(base) - 1, 1)) if len(base) >= 4 else NOISE_FACTOR * split)
    se = np.sqrt(np.outer(np.diag(np.linalg.pinv(A.T @ A)), (resid ** 2).sum(0) / (len(rows) - A.shape[1])))
    sdelta = {b: float(np.mean([r["sdelta"][b] for r in rows])) for b in ("wit", "dri")}
    return {"time": datetime.datetime.now().isoformat(timespec="seconds"), "axes": axes, "features": features,
            "R": B[1:1 + len(axes)].T.tolist(), "se": se[1:1 + len(axes)].T.tolist(), "c0": B[0].tolist(),
            "drift_per_h": B[-1].tolist(), "noise": noise.tolist(), "split_half": split.tolist(), "sdelta": sdelta,
            "scans": [{"kind": r["kind"], "t": r["t"], "x": r["x"], "path": r.get("path"), "J": r["J"]} for r in rows]}


def report(cal: dict) -> str:
    """The calibration's conditioning in noise units per step: singular values, near-parallel axes, weak axes, and the
    features the fit explains poorly."""
    R, noise = np.array(cal["R"]), np.array(cal["noise"])
    steps = np.array([cal["steps"][a] for a in cal["axes"]])
    A = R / np.maximum(noise, 1e-30)[:, None] * steps[None, :]
    sv = np.linalg.svd(A, compute_uv=False)
    unit = A / np.maximum(np.linalg.norm(A, axis=0), 1e-30)
    cos = unit.T @ unit
    pairs = [f"{cal['axes'][i]}/{cal['axes'][j]} {cos[i, j]:+.2f}" for i in range(len(steps))
             for j in range(i + 1, len(steps)) if abs(cos[i, j]) > 0.95]
    weak = [f"{a} {v:.1f}" for a, v in zip(cal["axes"], np.abs(A).max(0)) if v < 5]
    return "\n".join([
        "singular values (noise units per step): " + " ".join(f"{v:.1f}" for v in sv),
        "near-parallel axes: " + (", ".join(pairs) or "none"),
        "weak axes (largest effect per step < 5 noise): " + (", ".join(weak) or "none"),
        "noise per scan: " + ", ".join(f"{f} {n:.3g}" for f, n in zip(cal["features"], noise))])


def solve(R: np.ndarray, f: np.ndarray, target: np.ndarray, weight: np.ndarray, x: np.ndarray, lo: np.ndarray,
          hi: np.ndarray, trust: float, lam: float = LAMBDA) -> np.ndarray:
    """dx minimising ||weight (f - target + R dx)||^2 + lam sum_j H_jj dx_j^2, H = (weight R)^T (weight R), with
    |dx| <= trust and lo <= x + dx <= hi (Yiheng's correction_step, damped as Levenberg-Marquardt)."""
    from scipy.optimize import lsq_linear

    WR = weight[:, None] * R
    A = np.vstack([WR, np.diag(np.sqrt(lam * (WR ** 2).sum(0)))])
    b = np.concatenate([-weight * (f - target), np.zeros(len(x))])
    low = np.minimum(np.maximum(lo - x, -trust), 0.0)
    high = np.maximum(np.minimum(hi - x, trust), 0.0)
    return lsq_linear(A, b, bounds=(low, high + 1e-15)).x


def broyden(R: np.ndarray, dx: np.ndarray, df: np.ndarray) -> np.ndarray:
    """Rank-one update so that R dx = df (Broyden's good update); unchanged for a move under 1 um."""
    n = float(dx @ dx)
    return R if n < 1e-6 else R + np.outer(df - R @ dx, dx) / n


def correct(measure, R, noise, target: dict | None = None, approve: bool = True, gain: float = 1.0,
            max_scans: int = MAX_SCANS, axes: list[str] | None = None, target_scans: int | None = None,
            proposer: str | None = None, to_best: bool = True) -> dict:
    """Drive the features to `target` ({feature: value}; default 0 for all, exact; `target_scans`: the number of scans
    it is the mean of, so its own noise counts) with the response R (features x axes, per mm) and per-feature scan
    noise. After each scan, verdict() on the scans at the present point: "within" ends it once the mean of two scans is
    within tolerance (a single inside scan is confirmed by a second); "floor" takes a second scan at the same point
    (no move), and ends it if the two still sit at the noise floor; "move" solves from the mean within the session's
    limits and one write per axis, moves (each move asked y/N first if `approve`), and updates R by Broyden. A move
    that made the weighted miss worse than its noise allows goes back to the best point (no scan: its value is known)
    and damps the next. It also stops at `max_scans`. Unless two scans judged the point it ended at (within, or at the
    noise floor), it ends at its best point (`to_best`, Ryan 12-15: one more move, asked y/N if `approve`, no scan).
    Returns the history, the best point and where it ended, also saved. If it stops early (a scan held, a write
    refused, Ctrl-C) the movers stay where they are, and back() returns to where it started.

    `proposer` (12-17): a policy in policies/ (sx_rl.Proposer) makes each move in place of the least squares and Broyden
    update, starting from R (None: its own prior); everything else is as above. It moves its own axes, those not in
    `axes` held where they are. A policy that is a network alone ("base": "none") isn't stopped by "the next move
    would change no feature by more than its noise": its R is a fixed prior, not an estimate (in the sim gate 22 % of
    those stops were within tolerance); the two-scan verdicts and the scan limit end it."""
    noise = np.asarray(noise, float)
    p = None
    if proposer is not None:
        from . import sx_rl
        p = sx_rl.Proposer(proposer, R, noise)
        used, axes = axes or list(AXES), p.axes
    else:
        R, axes = np.array(R, float), axes or list(AXES)
        used = axes
        if R.shape != (len(FEATURES), len(axes)):
            raise ValueError(f"the response is {R.shape[0]} x {R.shape[1]} for {len(axes)} axes: pass the axes it was "
                             "measured on (axes=cal['axes'])")
    tgt = np.array([(target or {}).get(f, 0.0) for f in FEATURES])
    limits = actuate.state()["write"]["mover"]
    lo, hi = _bounds(axes, limits)
    held = np.array([a not in used for a in axes])
    lam, history = LAMBDA, []

    def scan(note):
        m = measure()
        f = np.array([m["features"][k] for k in FEATURES])
        w = scale(m["sdelta"])
        miss = float(np.sum((w * (f - tgt)) ** 2))
        history.append({"note": note, "x": where(), "miss": miss, "J": m["J"], "path": m.get("path"),
                        "features": dict(zip(FEATURES, f.tolist()))})
        inside = np.abs(f - tgt) <= tolerance(noise, 1, target_scans)
        print(f"{note}: miss {miss:.0f}, J {m['J']:.0f}, inside {int(inside.sum())}/{len(FEATURES)}")
        return f, w, miss

    start = where()
    with _returning("the correction", lambda: go_to(start), ("mover",), at_end=False):
        f, w, miss = scan("start")
        if p is not None:
            p.start(f, tgt)
        here = [f]                                      # the scans at the present point, since the last move
        best, done, judged, stop = (miss, where(), f), False, False, "the scan limit"
        while len(history) < max_scans:
            v = verdict(here, tgt, noise, w, target_scans)
            if v != "move" and len(here) < 2:           # one scan isn't enough to stop on: another at the same point
                f2, w, _ = scan("again")
                here.append(f2)
                if p is not None:
                    p.again(f2)
                continue
            if v == "within":
                done, judged, stop = True, True, f"within tolerance (mean of {len(here)} scans)"
                break
            if v == "floor":
                judged, stop = True, f"the noise floor (mean of {len(here)} scans): another move would chase noise"
                break
            f = np.mean(here, axis=0)
            x = np.array([where()[a] for a in axes])
            if p is None:
                dx = gain * solve(R, f, tgt, w, x, lo, hi, limits["step"], lam)
            else:
                lo, hi = _bounds(axes, limits)
                lo[held], hi[held] = x[held], x[held]
                dx, R = gain * p.propose(f, x, lo, hi, w), p.R
            if getattr(p, "base", None) != "none" and np.all(np.abs(R @ dx) < noise):   # not a network alone: its R
                stop = "the noise floor: the next move would change no feature by more than its noise"    # is a prior
                break
            if np.max(np.abs(dx)) < 1e-3:
                stop = "the solver moves nothing (limits or damping)"
                break
            print("move: " + ", ".join(f"{a} {d:+.3f}" for a, d in zip(axes, dx) if abs(d) >= 1e-4) + " mm")
            if approve and input("apply? y/N ").strip().lower() != "y":
                stop = "declined"
                break
            go_to({a: x[i] + dx[i] for i, a in enumerate(axes)})
            f_new, w, miss_new = scan(f"move {len(history)}")
            noise_miss = float(np.sqrt(4 * np.sum((w * (f - tgt) * w * noise) ** 2) + 2 * np.sum((w * noise) ** 4)))
            worse = miss_new > best[0] + 2 * noise_miss
            if p is None:
                R = broyden(R, dx, f_new - f)
            else:
                p.observe(dx, f_new - f, worse)
                R = p.R
            if worse:
                print(f"worse ({miss_new:.0f} after {best[0]:.0f}): back to the best point")
                go_to(best[1])
                here, lam = [best[2]], 4 * lam
            else:
                here, lam = [f_new], max(lam / 3, 1e-4)
                if miss_new < best[0]:
                    best = (miss_new, where(), f_new)
        print(f"stopped: {stop}")
        end = where()
        if to_best and not judged and any(abs(end[a] - best[1][a]) > 1e-6 for a in end):
            print(f"the best point's scan had miss {best[0]:.0f}, the last scan {history[-1]['miss']:.0f}")
            if not approve or input("back to the best point? y/N ").strip().lower() == "y":
                go_to(best[1])
    if p is not None:
        R = p.R
    tol = tolerance(noise, 2, target_scans)
    out = {"target": dict(zip(FEATURES, tgt.tolist())), "tolerance": dict(zip(FEATURES, tol.tolist())),
           "within": done, "stop": stop, "best": {"miss": best[0], "x": best[1]}, "end": where(),
           "R_after": R.tolist(), "history": history}
    out["path"] = str(session.save_record("slice", "correction", out))
    return out


def _bounds(axes: list[str], limits: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per axis, the range of its coordinate that keeps each mover it moves within the session's budget (net from the
    arm point) and the absolute limit, the other axes staying where they are; and inside a box in the cams' reach about
    the present point, the session's reach (cam lift, mm) kept in hand (_cam_room): any combination of moves within the
    ranges is reachable, and so is every setpoint on the way."""
    absolute, net, here = actuate.mover_setpoints(), actuate.state()["net"].get("mover", {}), where()
    rolls, moving = actuate.mover_rolls(), {m for a in axes for m in AXES[a]}
    lo, hi = [], []
    for a in axes:
        low, high = -np.inf, np.inf
        for m, k in AXES[a].items():
            for b_lo, b_hi in ((-limits["budget"] - net.get(m, 0.0), limits["budget"] - net.get(m, 0.0)),
                               (-limits["absolute"] - absolute[m], limits["absolute"] - absolute[m]),
                               _cam_room(m, absolute, rolls[m.split("_")[0]], moving, limits["reach"])):
                d1, d2 = sorted((b_lo / k, b_hi / k))         # k * d within [b_lo, b_hi]
                low, high = max(low, d1), min(high, d2)
        lo.append(here[a] + low + 1e-6)
        hi.append(here[a] + high - 1e-6)
    return np.array(lo), np.array(hi)


def _cam_edges(roll: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The cams' reach at a roll (mrad) as six edges a x + b y + c <= 1, (a, b, c) one entry per edge: each of the three
    arguments (actuate.cam_arguments) is affine in x and y at a fixed roll, and within +-1."""
    c = np.array(actuate.cam_arguments(0.0, 0.0, roll))
    a, b = np.array(actuate.cam_arguments(1.0, 0.0, roll)) - c, np.array(actuate.cam_arguments(0.0, 1.0, roll)) - c
    return np.concatenate([a, -a]), np.concatenate([b, -b]), np.concatenate([c, -c])


def _cam_room(mover: str, absolute: dict, roll: float, moving: set, reach: float) -> tuple[float, float]:
    """(lowest, highest) change of `mover`'s setpoint, mm, inside the box _bounds() keeps in its magnet's cams' reach
    less `reach` mm of lift, from the setpoints `absolute`. Each edge's slack is shared equally with the magnet's other
    mover if that moves too (in `moving`), so any combination of the two within their rooms stays inside. An edge
    already within `reach` leaves no room toward it (the present point stays in the box)."""
    magnet, u = mover.split("_")
    a, b, c = _cam_edges(roll)
    slack = np.maximum(1 - reach / pvs.CAM["L"] - (a * absolute[magnet + "_x"] + b * absolute[magnet + "_y"] + c), 0.0)
    own, other = (a, b) if u == "x" else (b, a)
    width = np.abs(own) + np.abs(other) * (magnet + ("_y" if u == "x" else "_x") in moving)
    up = [slack[j] / width[j] for j in np.flatnonzero(own > 0)]
    down = [slack[j] / width[j] for j in np.flatnonzero(own < 0)]
    return -min(down, default=np.inf), min(up, default=np.inf)


def return_test(measure, methods: dict, noise, blocks: int = 2, seed: int | None = None,
                approve_first: bool = True, axes: list[str] | None = None) -> list[dict]:
    """Blocks of return trials (Ryan 12-14). Needs a session armed with movers. Each block
    draws one detune (DETUNE_AXES axes, each DETUNE_MM in size, either sign, from where it starts, within the room the
    limits and the cams leave: _bounds) and runs every method of `methods`
    ({name: response R, features x axes, per mm; or the name of a policy in policies/, run by correct()'s proposer
    from its own prior; or (policy, R) for a policy given a response, as sx_movers_sign_v1 needs the calibration's})
    in shuffled order: a scan at the arm point, whose mean with the scan
    before it there is the trial's reference (the beam drifts ~1 um/min in the offsets, so the reference is renewed
    every trial); detune; correct() back to the reference with that method's R (its moves approved y/N in the method's
    first trial if `approve_first`); back to where it started. A trial's score is its scans to within tolerance (or its
    stop), its last scan's miss and J, and its best point's miss. Returns the trials, each also saved. If it stops
    early, nothing more is written: the movers stay where they are, and back() returns to where it started."""
    rng = np.random.default_rng(seed)
    home = where()                                      # every trial starts and ends here
    approved, trials = set(), []
    for policy, R in map(_method, methods.values()):    # a policy that can't start says so here, before any move
        if policy is not None:
            from . import sx_rl
            sx_rl.Proposer(policy, R, noise)
    with _returning("the return test", lambda: go_to(home), ("mover",)):
        bases = [measure()]
        _blocks(measure, methods, noise, blocks, rng, home, bases, approved, trials, approve_first,
                axes or list(AXES))
    return trials


def _method(given) -> tuple:
    """A return-test method as (policy, response): a response alone, a policy's name alone, or the two."""
    return given if isinstance(given, tuple) else (given, None) if isinstance(given, str) else (None, given)


def _room(axes: list[str], here: dict) -> dict:
    """{axis: (room down, room up)}, mm from `here`, within the session's limits and the cams (_bounds)."""
    lo, hi = _bounds(axes, actuate.state()["write"]["mover"])
    return {a: (here[a] - lo[i], hi[i] - here[a]) for i, a in enumerate(axes)}


def _draw(room: dict, rng) -> dict:
    """A return trial's detune, {axis: mm}: the first DETUNE_AXES axes of `room`, in random order, with room for a size
    drawn from DETUNE_MM with either sign (the other sign if that way has no room)."""
    detune = {}
    for a in (str(a) for a in rng.permutation(list(room))):
        size, sign = float(rng.uniform(*DETUNE_MM)), float(rng.choice([-1, 1]))
        for s in (sign, -sign):
            if size <= room[a][1 if s > 0 else 0] and a not in detune:
                detune[a] = s * size
        if len(detune) == DETUNE_AXES:
            return detune
    raise RuntimeError(f"no room for a detune of {DETUNE_MM} mm on {DETUNE_AXES} of {list(room)} within the "
                       "session's mover limits from here")


def detune(axes: list[str] | None = None, seed: int | None = None) -> dict:
    """Detune the movers as a return trial does, from where they are (Ryan 12-16: the chained demo's first step):
    DETUNE_AXES of `axes` at random, each by DETUNE_MM with either sign, within the room the limits and the cams leave.
    Returns the detune, {axis: mm}."""
    here = where()
    move = _draw(_room(axes or list(AXES), here), np.random.default_rng(seed))
    print("detune " + ", ".join(f"{a} {d:+.3f}" for a, d in move.items()) + " mm")
    go_to({a: here[a] + d for a, d in move.items()})
    return move


def _blocks(measure, methods, noise, blocks, rng, home, bases, approved, trials, approve_first, axes) -> None:
    room = _room(axes, home)                                        # at home: each axis's room (limits, cams)
    for block in range(blocks):
        detune = _draw(room, rng)
        order = [str(m) for m in rng.permutation(list(methods))]
        print(f"block {block + 1}/{blocks}: detune " + ", ".join(f"{a} {d:+.3f}" for a, d in detune.items())
              + f" mm; order {order}")
        for method in order:
            bases.append(measure())
            reference = {f: float(np.mean([b["features"][f] for b in bases[-2:]])) for f in FEATURES}
            go_to({a: home[a] + d for a, d in detune.items()})
            policy, R = _method(methods[method])
            out = correct(measure, R, noise, target=reference, target_scans=2,
                          approve=approve_first and method not in approved, axes=axes, proposer=policy,
                          to_best=False)                                                         # home is next
            approved.add(method)
            last = out["history"][-1]
            trial = {"block": block, "method": method, "policy": policy,         # the policy that ran, or None
                     "detune": detune, "order": order, "reference": reference,
                     "base_scans": [b.get("path") for b in bases[-2:]], "stop": out["stop"],
                     "within": out["within"], "scans": len(out["history"]), "final_miss": last["miss"],
                     "final_J": last["J"], "best_miss": out["best"]["miss"], "correction": out["path"]}
            trial["path"] = str(session.save_record("slice", "return_trial", trial))
            trials.append(trial)
            print(f"  {method}: {trial['scans']} scans, {out['stop']}")
            go_to(home)


def reach(steps: dict | None = None, axes: list[str] | None = None) -> None:
    """Print each magnet's setpoints and roll, the cam lift it has to spare now, and at the farthest corner of a
    calibration about here with `steps` (default STEPS) on `axes` (default all seven). Read only. calibrate() shifts a
    magnet's centre while a corner has less than the session's reach (0.05 mm) to spare, and back at the end."""
    axes = axes or list(AXES)
    half = {m: abs(d) for m, d in movers({a: h for a, h in {**STEPS, **(steps or {})}.items() if a in axes}).items()}
    now, rolls = actuate.mover_setpoints(), actuate.mover_rolls()
    for g, roll in rolls.items():
        x, y = now[g + "_x"], now[g + "_y"]
        hx, hy = half.get(g + "_x", 0.0), half.get(g + "_y", 0.0)
        corner = max(actuate.cam_margin(x + i * hx, y + j * hy, roll) for i in (-1, 1) for j in (-1, 1))
        print(f"{g}: x {x:+.3f}, y {y:+.3f} mm, roll {roll:+.2f} mrad: {-actuate.cam_margin(x, y, roll):.3f} mm of cam "
              f"lift to spare; at the calibration's farthest corner (+-{hx:g}, +-{hy:g} mm) "
              + (f"OUT by {corner:.3f} mm" if corner > 0 else f"{-corner:.3f} mm to spare"))


def strengths_to(target: dict) -> list[dict]:
    """Change the strengths to `target` ({magnet: kG from the arm point}; magnets not given stay), in equal writes of at
    most the session's step on every magnet. Returns the ledger entries."""
    net = actuate.state()["net"].get("strength", {})
    delta = {m: v - net.get(m, 0.0) for m, v in target.items() if abs(v - net.get(m, 0.0)) > 1e-9}
    if not delta:
        return []
    step = actuate.state()["write"]["strength"]["step"]
    n = int(np.ceil(max(abs(d) for d in delta.values()) / step - 1e-9))
    return [actuate.move_strengths({m: d / n for m, d in delta.items()}) for _ in range(n)]


def strength_test(measure, read_lps=None, step: float = STRENGTH_STEP, base_every: int = 4) -> dict:
    """The four strengths' response (Ryan 12-14): a two-level design of +-`step` on all four at once (8 runs: four
    magnets fit an 8-run design without aliasing two-magnet interactions onto them), base scans as calibrate(), at each
    setting a slice scan and, if `read_lps` is given, one LPS reading (read_lps() -> {"spacing_um": ...,
    "drive_sigma_z_um": ...}, which switches the TCAV for it); then back to the arm point's strengths. Fits the linear
    features and the curvature against the strengths, and the LPS readings if taken. Needs a session armed with
    strengths at the arm point. Returns and saves the test."""
    net = actuate.state()["net"].get("strength", {})
    if any(abs(v) > 1e-6 for v in net.values()):
        raise RuntimeError("strength_test() starts at the arm point's strengths (net 0): strengths_to(zeros) first")
    magnets = list(pvs.STRENGTHS)
    D = design(8, len(magnets))
    points = [("base", None)] * 2
    for i, row in enumerate(D):
        points.append(("design", row))
        if (i + 1) % base_every == 0 and i + 1 < len(D):
            points.append(("base", None))
    points += [("base", None)] * 2
    print(f"strength test: {len(points)} settings, +-{step} kG on {', '.join(magnets)}")
    if input("the session's first strength writes. Apply? y/N ").strip().lower() != "y":
        raise RuntimeError("strength test declined")
    rows, t0 = [], time.time()
    progress = session.new_path("slice", "strength_test_progress", ".json")     # the rows so far, if it stops early
    with _returning("the strength test", lambda: strengths_to({m: 0.0 for m in magnets}), ("strength",)):
        for n, (kind, row) in enumerate(points, 1):
            x = {m: 0.0 if row is None else float(row[j] * step) for j, m in enumerate(magnets)}
            strengths_to(x)
            m = measure()
            lps = read_lps() if read_lps is not None else None
            rows.append({"kind": kind, "t": time.time() - t0, "x": x, "lps": lps, **m})
            progress.write_text(json.dumps({"step": step, "rows": rows}, default=float))
            print(f"  {n}/{len(points)} {kind}: J {m['J']:.0f}" + (f", spacing {lps['spacing_um']:.1f} um, drive "
                                                                    f"sigma_z {lps['drive_sigma_z_um']:.1f} um"
                                                                    if lps else ""))
    test = fit(rows, magnets, {m: 0.0 for m in magnets}, FEATURES + CURVATURE)
    if read_lps is not None and all(r["lps"] for r in rows):
        X = np.column_stack([np.ones(len(rows)), [[r["x"][m] for m in magnets] for r in rows]])
        for key in ("spacing_um", "drive_sigma_z_um"):
            y = np.array([r["lps"][key] for r in rows])
            b, *_ = np.linalg.lstsq(X, y, rcond=None)
            test[f"lps_{key}_per_kG"] = dict(zip(magnets, b[1:].tolist()))
    test["step"], test["lps"] = step, [r["lps"] for r in rows]
    test["path"] = str(session.save_record("slice", "strength_test", test))
    return test


def write_test(axis: str = "S2EL_y", size: float = 0.15) -> list[dict]:
    """The first writes of a session, asked y/N: `axis` by +`size` mm, then back. Each write waits for the pots, so a
    sextupole GUI that isn't in SERVER mode shows here (NotArrived), before any scan depends on it: `size` must be more
    than actuate.MOVER_TOL (0.1 mm), or a mover that doesn't move would still read as arrived."""
    if size <= actuate.MOVER_TOL:
        raise ValueError(f"a write test of {size} mm can't tell a mover that doesn't move (tolerance "
                         f"{actuate.MOVER_TOL} mm)")
    if input(f"write test: {axis} {size:+.3f} mm and back. Apply? y/N ").strip().lower() != "y":
        raise RuntimeError("write test declined")
    here, mover = where()[axis], next(iter(AXES[axis]))
    pot0 = actuate._pots([mover])[mover]
    try:
        out = go_to({axis: here + size})
        end = time.time() + 10                      # the pot may still be closing the last 0.1 mm
        while True:
            moved = actuate._pots([mover])[mover] - pot0
            if abs(moved - size * AXES[axis][mover]) <= 0.02 or time.time() > end:
                break
            time.sleep(0.2)
    finally:                                        # the setpoint back where it was, also when the pot didn't follow
        if actuate.state()["armed"] and abs(where()[axis] - here) > 1e-9:
            try:
                back = go_to({axis: here})
            except actuate.NotArrived:              # a pot that never left reads as not arrived at the way back too
                back = []
    out += back
    if abs(moved - size * AXES[axis][mover]) > actuate.MOVER_TOL / 2:
        raise actuate.NotArrived(f"write test: {mover}'s pot moved {moved:+.3f} mm for a {size:+.3f} mm setpoint "
                                 "change: is the sextupole GUI in SERVER mode, is the mover stuck?")
    print(f"write test passed: {axis} moved {size:+.3f} mm and back, the pot followed ({moved:+.3f} mm)")
    return out


def write_tests(axes: list[str] | None = None, size: float = 0.15) -> list[str]:
    """write_test() on each of `axes` (all seven by default), each asked y/N; the axes that passed. One whose pot
    doesn't follow is left out with its message (its setpoint restored), and the rest go on: calibrate(),
    correct() and return_test() take the list as `axes`."""
    passed = []
    for axis in axes or list(AXES):
        try:
            write_test(axis, size)
            passed.append(axis)
        except actuate.NotArrived as e:
            print(f"{axis} LEFT OUT: {e}")
    print(f"axes to use: {passed}")
    return passed


def coupling_pairs(measure, read_lps, h_mm: float = 0.2, l1_deg: float = 1.0,
                   axes: list[str] | None = None) -> dict:
    """The two coupling measurements (Ryan 12-14), each 0, +h, 0, -h with a slice scan and an LPS reading at every
    point: both S2 x movers together by `h_mm` (BC20's R56; the only writes that move them the same way), and L1 by
    `l1_deg` (needs the session armed with L1 too). Back to the start after each. Returns and saves the readings.
    With `axes` (write_tests()'s), the mover pair is left out if S2_opp_x isn't among them: an S2 x mover didn't
    follow its write test."""
    out = {}
    movers = axes is None or "S2_opp_x" in axes
    if not movers:
        print("S2_opp_x failed its write test: the S2 x pair is left out, L1 only")
    pairs = ([("S2_common_x", h_mm)] if movers else []) + [("L1", l1_deg)]
    net = actuate.state()["net"]                        # the levels are about where the movers and L1 are now
    base = {**{m: net.get("mover", {}).get(m, 0.0) for m in pvs.S2_COMMON}, "L1": net.get("L1", 0.0)}
    def restore():
        if movers:
            _common_to(0.0, base)
        if "L1" in actuate.state()["write"]:
            _l1_to(0.0, base)

    with _returning("the coupling pairs", restore, ("mover", "L1")):
        _pairs(measure, read_lps, pairs, out, base)
    out["path"] = str(session.save_record("slice", "coupling_pairs", out))
    return out


def _common_to(level: float, base: dict) -> None:
    """Both S2 x movers to `level` mm from where coupling_pairs() found them (`base`, their net moves then), together
    (their sum: BC20's R56), in writes of one step."""
    net = actuate.state()["net"].get("mover", {})
    delta = {m: base[m] + level - net.get(m, 0.0) for m in pvs.S2_COMMON}
    if any(abs(d) > 1e-9 for d in delta.values()):
        n = int(np.ceil(max(abs(d) for d in delta.values()) / actuate.state()["write"]["mover"]["step"] - 1e-9))
        for _ in range(n):
            actuate.move_movers({m: d / n for m, d in delta.items()}, common=True)


def _l1_to(level: float, base: dict) -> None:
    """L1 to `level` deg from where coupling_pairs() found it, in writes of one step."""
    delta = base["L1"] + level - actuate.state()["net"].get("L1", 0.0)
    n = int(np.ceil(abs(delta) / actuate.state()["write"]["L1"]["step"] - 1e-9))
    for _ in range(n):
        actuate.move_l1(delta / n)


def _pairs(measure, read_lps, pairs, out, base) -> None:
    keys = ("spacing_um", "drive_sigma_z_um")
    for name, h in pairs:
        to = _common_to if name == "S2_common_x" else _l1_to
        rows = []
        for level in (0.0, h, 0.0, -h):
            to(level, base)
            m = measure()
            lps = read_lps()                            # None if no step read valid: recorded, the pair goes on
            rows.append({"level": level, "features": m["features"], "J": m["J"], "path": m.get("path"), "lps": lps})
            print(f"  {name} {level:+g}: J {m['J']:.0f}, " + (f"spacing {lps['spacing_um']:.1f} um, drive sigma_z "
                                                               f"{lps['drive_sigma_z_um']:.1f} um" if lps
                                                               else "no valid LPS reading"))
        to(0.0, base)
        plus, minus = rows[1], rows[3]
        out[name] = {"h": h, "rows": rows,
                     "lps_per_unit": ({k: (plus["lps"][k] - minus["lps"][k]) / (2 * h) for k in keys}
                                      if plus["lps"] and minus["lps"] else None),
                     "features_per_unit": {f: (plus["features"][f] - minus["features"][f]) / (2 * h)
                                           for f in FEATURES + CURVATURE if f in plus["features"]}}
        per = out[name]["lps_per_unit"]
        print(f"{name}: " + (f"spacing {per['spacing_um']:+.1f} um and drive sigma_z {per['drive_sigma_z_um']:+.1f} um "
                             f"per {'mm' if name != 'L1' else 'deg'}" if per else "no LPS slope (a reading missing)"))


LOSS = 0.8              # a scan's transmission (BPM 3218 / 2445 charge, median) below this share of the kernel's first
_transmission: list = []    # scan's holds: beam lost after the jaws (toroid 2452, the design's signal, is dead 12-14)


def slice_measure(settings: dict | None = None) -> dict:
    """One automatic slice scan (slicescan.scan), as calibrate(), correct(), return_test() and the others take it: its
    features, J and record; its figure saved next to the record (for the monitor), not drawn here."""
    import matplotlib.pyplot as plt

    from . import slicescan, viz

    scan = slicescan.scan(settings)
    through = scan.record["transmission"]
    if _transmission and through < LOSS * _transmission[0]:     # beam lost after the jaws: hold (Ryan 12-14)
        raise slicescan.ScanHold(f"transmission {through:.2f}, below {LOSS:.0%} of this kernel's first scan "
                                 f"({_transmission[0]:.2f}): beam loss; sextupoles._transmission.clear() to start anew")
    _transmission[:] = _transmission or [through]
    fig = viz.slice_scan(scan.record, scan.shots, scan.objective)
    fig.savefig(session.local(scan.path).with_suffix(".png"))
    plt.close(fig)
    f = scan.record["features"]
    return {"features": f, "sdelta": {"wit": f["wit_sdelta"], "dri": f["dri_sdelta"]},
            "J": scan.record["objective"]["J"], "path": scan.path}


def lps_reader(background, streak_um_per_deg: float, seconds: float = 30, cut_polarity: str = "+",
               tries: int = 3, toggle: bool = False):
    """A read_lps() for strength_test() and coupling_pairs(): you are asked to turn the TCAV on (toggler) and its
    amplitude is read back; advise.step() (which parks the jaws) until a reading is valid (`tries` at most; None if none
    is); then you are asked to turn the TCAV off, read back too, since the next slice scan needs it off. 30 s steps:
    the beam runs at 5 Hz. `toggle` (Ryan 12-15): instead of asking, this kernel's toggler runs for the reading
    (actuate.toggling: the session armed with tcav=True, the TCAV at rest before and after)."""
    from . import advise, machine, pvs, slicescan

    def tcav(on: bool) -> None:
        while True:
            input(f"turn the TCAV {'ON (toggler)' if on else 'OFF'}, then press Enter ")
            amplitude = machine.get(pvs.TCAV_AMPLITUDE)
            if (amplitude > slicescan.TCAV_OFF_MV) == on:
                return
            print(f"the XTCAV reads {amplitude:.2f} MV: not {'on' if on else 'off'} yet")

    @contextlib.contextmanager
    def by_hand():
        tcav(True)
        try:
            yield
        finally:
            tcav(False)

    def read() -> dict | None:
        with actuate.toggling() if toggle else by_hand():
            for _ in range(tries):
                try:
                    r = advise.step(background, streak_um_per_deg, seconds, cut_polarity=cut_polarity)
                except advise.ACQUISITION_ERRORS as err:        # no frames, a readback that didn't answer: as in
                    print(f"LPS step failed ({err}): another step")     # advise.run(), no reading, another step
                    continue
                if advise.values(r) is not None:
                    return {**r.record["reading"], "path": r.path}
                print("LPS reading not valid: another step")
            return None

    return read
