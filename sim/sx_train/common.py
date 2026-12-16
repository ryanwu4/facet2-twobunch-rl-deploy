"""Shared constants and the nominal model for the 12-17 sextupole RL arms.

Feature order, tolerances and J weights are those of the deploy module (sx_tune worktree, twobunch_deploy/sextupoles.py,
pinned copy in logs/). The nominal model (the "model start" response the classical baseline is handed) comes from the
response library when its grid file exists, else from the stand-in: the 12-04 measured S2 columns plus fixed random S1
columns (seed 1217) at the size the warm-control surrogate gives S1 relative to S2 at the BPMs.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OBJ = HERE / "inputs" / "objective_check"         # the 12-04 scans' noise table and feature columns
LIB = HERE / "inputs" / "response_library"        # the response grid (model responses over machine states)
DEPLOY = HERE.parents[1]                          # this checkout: the deploy package the simulated corrections run

PLANES = ("x", "xp", "y", "yp")
FEATURES = [f"{b}_a1_{u}" for b in ("wit", "dri") for u in PLANES] + [f"off_{u}" for u in PLANES]
CURVATURE = [f"{b}_a2_{u}" for b in ("wit", "dri") for u in PLANES]
MOVERS = ["S1EL_x", "S1EL_y", "S2EL_x", "S2EL_y", "S2ER_x", "S2ER_y", "S1ER_x", "S1ER_y"]   # pvs.MOVER_AXES order
AXES = {"S1EL_x": {"S1EL_x": 1.0}, "S1EL_y": {"S1EL_y": 1.0}, "S1ER_x": {"S1ER_x": 1.0}, "S1ER_y": {"S1ER_y": 1.0},
        "S2EL_y": {"S2EL_y": 1.0}, "S2ER_y": {"S2ER_y": 1.0}, "S2_opp_x": {"S2EL_x": 1.0, "S2ER_x": -1.0}}
AXIS_NAMES = list(AXES)
MAGNETS = ["S1EL", "S2EL", "S2ER", "S1ER"]                 # pvs.STRENGTHS order
MAGNET_MOVERS = {"S1EL": ("S1EL_x", "S1EL_y"), "S2EL": ("S2EL_x", "S2EL_y"), "S2ER": ("S2ER_x", "S2ER_y"),
                 "S1ER": ("S1ER_x", "S1ER_y")}
STEPS = {"S1EL_x": 0.5, "S1EL_y": 0.5, "S1ER_x": 0.5, "S1ER_y": 0.5, "S2EL_y": 0.2, "S2ER_y": 0.2, "S2_opp_x": 0.2}
TOLERANCE = np.array([2.0] * 8 + [20.0] * 4)
BETA, DRIVE_WEIGHT = 0.7, 0.7071
MOVER_LIMITS = {"step": 0.3, "budget": 1.0, "absolute": 2.0}
STRENGTH_LIMITS = {"step": 150.0, "budget": 300.0}
MAX_SCANS = 10
DETUNE_MM = (0.2, 0.4)
SDELTA = {"wit": 0.0033, "dri": 0.0072}       # 12-04 reference scans 33 / 34 (scan_table.csv)
# 12-04 arm-point setpoints (GUI mm; scan 72's, where the block ended; design doc section 6), for the absolute limit
ARM_ABS = {"S1EL_x": 0.6, "S1EL_y": -1.0, "S2EL_x": 0.803, "S2EL_y": 0.257, "S2ER_x": 0.965, "S2ER_y": -0.446,
           "S1ER_x": -0.5, "S1ER_y": -0.5}

# axis -> mover map (8 x 7): column j = mover moves per mm of axis j
A_AXES = np.zeros((len(MOVERS), len(AXES)))
for j, a in enumerate(AXES):
    for m, k in AXES[a].items():
        A_AXES[MOVERS.index(m), j] = k


def weights(sdelta: dict | None = None) -> np.ndarray:
    """sextupoles.scale(): per linear feature, the factor to sqrt(action) (um urad)^0.5."""
    sdelta = sdelta or SDELTA
    w = {"x": 1 / (2 * BETA), "y": 1 / (2 * BETA), "xp": BETA / 2, "yp": BETA / 2}
    out = []
    for f in FEATURES:
        bunch, u = f.split("_")[0], f.split("_")[-1]
        amp = 1e3 * sdelta[bunch] if "_a1_" in f else 1.0
        out.append((DRIVE_WEIGHT if bunch == "dri" else 1.0) * amp * np.sqrt(w[u]))
    return np.array(out)


def curvature_weights(sdelta: dict | None = None) -> np.ndarray:
    """Per curvature feature (a2, m or rad per unit delta^2), J's price as for the slopes: a2 (delta^2 - <delta^2>) has
    rms a2 sigma^2 sqrt(2) for a Gaussian bunch (assumption), in um / urad (x 1e6), times sqrt(action weight), the drive
    at DRIVE_WEIGHT."""
    sdelta = sdelta or SDELTA
    w = {"x": 1 / (2 * BETA), "y": 1 / (2 * BETA), "xp": BETA / 2, "yp": BETA / 2}
    out = []
    for f in CURVATURE:
        bunch, u = f.split("_")[0], f.split("_")[-1]
        out.append((DRIVE_WEIGHT if bunch == "dri" else 1.0) * 1e6 * sdelta[bunch] ** 2 * np.sqrt(2) * np.sqrt(w[u]))
    return np.array(out)


def noise_table() -> dict:
    """One scan's scatter (scan-to-scan sigma from the six 12-04 repeat pairs, pair_sd) for the 12 linear and the 8
    curvature features."""
    import csv
    rows = {r["name"]: r for r in csv.DictReader(open(OBJ / "noise_table.csv"))}
    return {"linear": np.array([float(rows[f]["pair_sd"]) for f in FEATURES]),
            "curvature": np.array([float(rows[f]["pair_sd"]) for f in CURVATURE]),
            "reference": np.array([float(rows[f]["ref"]) for f in FEATURES]),
            "reference_curv": np.array([float(rows[f]["ref"]) for f in CURVATURE])}


NOISE = noise_table()
TOL = np.maximum(TOLERANCE, 2 * NOISE["linear"])          # sextupoles.tolerance(noise)
W = weights()
FLOOR = float(np.sum((W * NOISE["linear"]) ** 2))         # correct()'s noise floor of the weighted miss


def standin_model(seed: int = 1217) -> dict:
    """The stand-in nominal model: mover-level linear response (12 x 8, per mm) from the 12-04 pair columns for the
    four S2 movers (columns.json 'use', a1 and raw-offset rows), and fixed random S1 columns: within-plane entries drawn
    N(0, rho * |S2 entry|) with rho 0.25 (x movers) / 0.5 (y movers), the warm-control surrogate's S1 / S2 ratio at the
    BPMs (response_xplane_SHpk_ctl2_warm_fit_v1.json), out-of-plane entries at 0.1 of that. Strength and curvature
    columns: thin-sextupole stand-ins (see plant.py), until the library's Bmad columns exist."""
    cols = json.loads((OBJ / "columns.json").read_text())["use"]
    R = np.zeros((len(FEATURES), len(MOVERS)))
    for m in ("S2EL_x", "S2ER_x", "S2EL_y", "S2ER_y"):
        R[:, MOVERS.index(m)] = [cols[m][f][0] for f in FEATURES]
    rng = np.random.default_rng(seed)
    xplane = np.array([u in ("x", "xp") for f in FEATURES for u in [f.split("_")[-1]]])
    s2x = np.abs(R[:, [MOVERS.index("S2EL_x"), MOVERS.index("S2ER_x")]]).mean(1)
    s2y = np.abs(R[:, [MOVERS.index("S2EL_y"), MOVERS.index("S2ER_y")]]).mean(1)
    for m in ("S1EL_x", "S1ER_x"):
        size = np.where(xplane, 0.25 * s2x, 0.1 * 0.25 * s2x)
        R[:, MOVERS.index(m)] = rng.normal(0, 1, len(FEATURES)) * size
    for m in ("S1EL_y", "S1ER_y"):
        size = np.where(~xplane, 0.5 * s2y, 0.1 * 0.5 * s2y)
        R[:, MOVERS.index(m)] = rng.normal(0, 1, len(FEATURES)) * size
    # fitted beam - magnet offsets (mm) and strengths (kG) of the warm control (SHpk_ctl2_warm, 12-04 T00 step 1)
    X0 = {"S1EL_x": -1.400, "S1EL_y": 0.963, "S2EL_x": -0.606, "S2EL_y": 0.639, "S2ER_x": -0.204, "S2ER_y": -0.956,
          "S1ER_x": 0.867, "S1ER_y": -1.055}
    k0 = {"S1EL": 697.4, "S2EL": -3641.0, "S2ER": -3482.8, "S1ER": 997.4}
    # strength linear columns by the thin-sextupole bilinear model: S_s = (R_sx X0_sx + R_sy X0_sy) / k0_s per kG
    S = np.zeros((len(FEATURES), len(MAGNETS)))
    for j, s in enumerate(MAGNETS):
        for m in MAGNET_MOVERS[s]:
            S[:, j] += R[:, MOVERS.index(m)] * X0[m] / k0[s]
    # the strengths' chromatic part (stand-in until the library's Bmad columns): a strength step changes the two
    # bunches' slopes in opposite directions (the across-beam curvature T), drive +gap T, witness -gap T per plane:
    # random, sized so 150 kG moves T by ~1.5 of one scan's T noise in x / x' and ~0.5 in y / y'
    sT = np.sqrt(NOISE["linear"][4:8] ** 2 + NOISE["linear"][:4] ** 2) / (2 * 0.01703)
    for j, s in enumerate(MAGNETS):
        dT = rng.normal(0, 1, 4) * sT * np.array([1.5, 1.5, 0.5, 0.5]) / 150.0
        for k, u in enumerate(PLANES):
            S[FEATURES.index(f"dri_a1_{u}"), j] += 0.01703 * dT[k]
            S[FEATURES.index(f"wit_a1_{u}"), j] -= 0.01703 * dT[k]
    C = np.zeros((len(CURVATURE), len(MAGNETS)))
    return {"name": "standin_1204", "R": R, "S": S, "C": C, "X0": np.array([X0[m] for m in MOVERS]),
            "k0": np.array([k0[s] for s in MAGNETS]), "f_ref": NOISE["reference"].copy(),
            "c_ref": NOISE["reference_curv"].copy(), "sdelta": dict(SDELTA)}


def axes_R(R_movers: np.ndarray) -> np.ndarray:
    """Mover-level response (n_feat x 8) to the seven axes (n_feat x 7)."""
    return R_movers @ A_AXES


def load_models(source: str = "auto") -> list[dict]:
    """The nominal models: 'standin', 'library:grid', 'library:random', 'library:grid_sur' (the interim surrogate grid),
    or 'auto' (the library's grid if its file exists, else the stand-in). A suffix '@text' keeps only the models whose
    name contains text (e.g. 'library:grid_sur@start1204')."""
    if "@" in source:
        source, keep = source.split("@", 1)
        return [m for m in load_models(source) if keep in m["name"]]
    if source == "standin":
        return [standin_model()]
    import library
    if source == "library:grid_sur":
        return library.load_grid_surrogate()
    if source == "library:grid_sur_bmadtest":
        return library.load_grid_bmadtest()
    if source == "library:grid_bmad":                # the assembled grid, only states with all four Bmad strength columns
        return library.load("grid", require_strengths=True)
    which = source.split(":", 1)[1] if source.startswith("library:") else "grid"
    try:
        return library.load(which)
    except FileNotFoundError as e:
        if source.startswith("library"):
            raise
        return [standin_model()]


def threads(n: int = 8) -> None:
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = str(n)


# ------------------------------------------------------------------------------------------------ joint arm
# Curvature across the beam (coordinator 12-14): per plane T = (drive slope - witness slope) / (2 x energy gap), from
# the scan's own slopes, so its noise is the slopes' (sqrt(s_dri^2 + s_wit^2) / 2 gap: 51 / 60 / 72 / 36 against the
# measured 55 / 61 / 76 / 33). GAP: the 12-04 reference's (scans 33 + 34, scan_table 'gap').
GAP = 0.01703
T_NAMES = [f"T_{u}" for u in PLANES]
D_T = np.zeros((4, len(FEATURES)))
for _j, _u in enumerate(PLANES):
    D_T[_j, FEATURES.index(f"dri_a1_{_u}")] = 1 / (2 * GAP)
    D_T[_j, FEATURES.index(f"wit_a1_{_u}")] = -1 / (2 * GAP)
# The joint arm's objective is J's linear part alone (coordinator 12-14, correction): T is a combination of the two
# bunches' slopes, which J already prices, so it is reported as a diagnostic only, not scored. Q_JOINT keeps the
# general form e' Q e so a strength-change penalty or another weighting can be set in one place (pending Ryan).
W_T = 2 * GAP * 0.5 * (W[:4] + W[4:8])                          # T's slope-difference price (diagnostic only)
Q_JOINT = np.diag(W ** 2)
JOINT_AXES = AXIS_NAMES + MAGNETS
SPAN_JOINT = np.array([STEPS[a] for a in AXIS_NAMES] + [STRENGTH_LIMITS["step"]] * 4)


def sigma_T(noise: np.ndarray) -> np.ndarray:
    """One scan's T noise from the slopes' noise (12,)."""
    return np.sqrt(noise[4:8] ** 2 + noise[:4] ** 2) / (2 * GAP)


def joint_tolerance(noise: np.ndarray, n: int, target_scans: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """(12 linear, 4 T) tolerances for the mean of n scans against a target of target_scans: the deploy's for the
    linear features (max(TOLERANCE, 3 sigma)), 3 sigma for T (T: diagnostic only)."""
    k = np.sqrt(1 / n + 1 / target_scans)
    return np.maximum(TOLERANCE, 3 * noise * k), 3 * sigma_T(noise) * k
