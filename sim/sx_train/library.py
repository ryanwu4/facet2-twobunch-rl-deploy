"""The response library (2026-12-14_response_library) as nominal models for the plants.

Each library state becomes a model dict as common.standin_model() returns: R (12 linear features x 8 movers, per mm
of model offset, surrogate), S (12 x 4 per kG, Bmad; NaN-free only where the Bmad rows exist), X0 (the state's
beam - magnet offsets, mm), k0 (its four strengths, kG: right magnets = left + the right's d input), f_ref (its base
features, surrogate), T_ref (its across-beam curvature, see below).

  load("grid")    the 2 x 25 grid states: what "model start" is handed on Thursday (gate models)
  load("random")  the random states (training models)
"""
from __future__ import annotations

import json

import numpy as np

import common as C

LIBDIR = C.LIB / "library"
FILES = {"grid": ("slicebpm_response_grid_v1", C.LIB / "results" / "states_grid.json"),
         "random": ("slicebpm_response_random_v1", C.LIB / "results" / "states_random.json")}
MOVER_OF = {a: a for a in C.MOVERS}
MOVER_OF.update({f"{a}Offset": a for a in C.MOVERS})


def _k0(phys: dict) -> np.ndarray:
    k = {"S1EL": phys["S1ELkG"], "S2EL": phys["S2ELkG"], "S1ER": phys["S1ELkG"] + phys["S1ER_dkG"],
         "S2ER": phys["S2ELkG"] + phys["S2ER_dkG"]}
    return np.array([k[s] for s in C.MAGNETS])


def load(which: str = "grid", require_strengths: bool = False) -> list[dict]:
    stem, states_file = FILES[which]
    npz = LIBDIR / f"{stem}.npz"
    if not npz.exists():                                # the surrogate-only v0 until v1 (with Bmad) exists
        npz = LIBDIR / f"{stem.replace('_v1', '_v0')}.npz"
    if not npz.exists():
        raise FileNotFoundError(npz)
    Z = np.load(npz, allow_pickle=True)
    names = [str(f) for f in Z["feature_names"]]
    axes = [MOVER_OF[str(a)] for a in Z["axes"]]
    mags = [str(s) for s in Z["strengths"]]
    labels = [str(s) for s in Z["state_labels"]]
    states = json.loads(states_file.read_text())["states"]
    phys = {s["label"]: s["phys"] for s in states}
    for s_ in states:                                   # grid states also by "<mover state>|g<i><j>"
        if "mover_state" in s_:
            phys[f"{s_['mover_state']}|g{s_['i']}{s_['j']}"] = s_["phys"]
    meta_path = npz.with_suffix(".json")
    input_names = ([str(k) for k in Z["input_names"]] if "input_names" in Z.files else
                   (json.loads(meta_path.read_text()).get("input_names") if meta_path.exists() else None))
    fi = [names.index(f) for f in C.FEATURES]
    out = []
    for s, lab in enumerate(labels):
        R = np.zeros((len(C.FEATURES), len(C.MOVERS)))
        for k, m in enumerate(axes):
            R[:, C.MOVERS.index(m)] = Z["mover_cols"][s][k][fi]
        S = np.full((len(C.FEATURES), len(C.MAGNETS)), np.nan)
        if "strength_cols" in Z.files:
            for k, g in enumerate(mags):
                S[:, C.MAGNETS.index(g)] = Z["strength_cols"][s][k][fi]
        if require_strengths and not np.all(np.isfinite(S)):
            continue
        if "state_inputs" in Z.files and input_names:
            p = dict(zip(input_names, Z["state_inputs"][s]))
        else:
            p = phys.get(lab) or phys.get(lab.split("|")[-1])
        if p is None:
            raise KeyError(f"no state inputs for {lab}")
        X0 = np.array([p[f"{m}Offset"] * 1e3 for m in C.MOVERS])
        k0 = _k0(p)
        if not np.all(np.isfinite(S)):            # no Bmad rows: the bilinear (thin-sextupole) columns
            S = np.stack([sum(R[:, C.MOVERS.index(m)] * X0[C.MOVERS.index(m)] for m in C.MAGNET_MOVERS[g]) / k0[j]
                          for j, g in enumerate(C.MAGNETS)], 1)
        f_ref = Z["base_sur"][s][fi]
        out.append({"name": f"{which}:{lab}", "R": R, "S": S, "C": np.zeros((len(C.CURVATURE), len(C.MAGNETS))),
                    "X0": X0, "k0": k0, "f_ref": f_ref, "c_ref": np.zeros(len(C.CURVATURE)),
                    "sdelta": dict(C.SDELTA), "source": "library"})
    return out


def load_grid_surrogate(require_central: bool = True) -> list[dict]:
    """The interim grid (results/grid_surrogate.npz, surrogate only: mover columns, no Bmad strength columns yet), as
    model dicts; strength columns from the bilinear (thin-sextupole) model."""
    npz = C.LIB / "results" / "grid_surrogate.npz"
    if not npz.exists():
        raise FileNotFoundError(npz)
    Z = np.load(npz)
    meta = json.loads((C.LIB / "results" / "grid_surrogate.json").read_text())
    names, axes, keys = meta["features"], [MOVER_OF[a] for a in meta["axes"]], meta["input_names"]
    fi = [names.index(f) for f in C.FEATURES]
    out = []
    for s, lab in enumerate(meta["labels"]):
        R = np.zeros((len(C.FEATURES), len(C.MOVERS)))
        for k, m in enumerate(axes):
            R[:, C.MOVERS.index(m)] = Z["mover_cols"][s][k][fi]
        if not np.all(np.isfinite(R)):
            continue
        p = dict(zip(keys, Z["state_inputs"][s]))
        X0 = np.array([p[f"{m}Offset"] * 1e3 for m in C.MOVERS])
        k0 = _k0(p)
        S = np.stack([sum(R[:, C.MOVERS.index(m)] * X0[C.MOVERS.index(m)] for m in C.MAGNET_MOVERS[g]) / k0[j]
                      for j, g in enumerate(C.MAGNETS)], 1)
        out.append({"name": f"grid_sur:{lab}", "R": R, "S": S, "C": np.zeros((len(C.CURVATURE), len(C.MAGNETS))),
                    "X0": X0, "k0": k0, "f_ref": Z["base"][s][fi], "c_ref": np.zeros(len(C.CURVATURE)),
                    "sdelta": dict(C.SDELTA), "source": "library", "label": lab,
                    "linearity": Z["mover_linearity"][s].tolist()})
    return out


def bmad_test_residual() -> np.ndarray:
    """The strengths' part beyond feed-down, per kG (12 x 4), from the library's Bmad test rows at the grid centre
    (bmad/rl_test_D1204: base, S2ER +-150, S1ER +150): S2ER central, S1ER one-sided, each minus the feed-down columns
    of the surrogate grid centre (start1204|g22). The left magnets have no Bmad rows yet: S2EL takes S2ER's residual and
    S1EL 0.70 x S1ER's (the chromatic term is ~ k eta_x^2; k ratio 697 / 997; the same eta assumed). Interim, until the
    Bmad grid's strength columns exist."""
    d = C.LIB / "bmad" / "rl_test_D1204"
    S = np.load(d / "scored.npz", allow_pickle=True)
    meta = json.loads((d / "scored.json").read_text())
    fi = [meta["features"].index(f) for f in C.FEATURES]
    lab = list(meta["labels"])
    f = {k: S["features"][lab.index(k)][fi] for k in lab}
    col = {"S2ER": (f["g22|S2ER+150"] - f["g22|S2ER-150"]) / 300.0, "S1ER": (f["g22|S1ER+150"] - f["g22|base"]) / 150.0}
    g = [m for m in load_grid_surrogate() if m["name"] == "grid_sur:start1204|g22"][0]
    res = {k: col[k] - g["S"][:, C.MAGNETS.index(k)] for k in col}
    res["S2EL"], res["S1EL"] = res["S2ER"].copy(), 0.70 * res["S1ER"]
    return np.stack([res[k] for k in C.MAGNETS], 1)


def load_grid_bmadtest() -> list[dict]:
    """The surrogate grid with each state's feed-down strength columns plus the Bmad test residual (interim)."""
    res = bmad_test_residual()
    out = []
    for m in load_grid_surrogate():
        m = dict(m)
        m["S"] = m["S"] + res
        m["name"] = m["name"].replace("grid_sur:", "grid_sur_bmadtest:")
        out.append(m)
    return out


def load_focus(path=None, out=None) -> np.ndarray:
    """The library's focusing matrix (Bmad slice Twiss at IPWS1 per bunch and plane, per kG of each strength), rows
    divided by their harm scale (one unit: the row's change that alone raises that bunch-plane's BMAG by 0.01):
    F (16, 4) in the MAGNETS order. Magnets without Bmad rows yet are mirrored as the interim plant does (S2EL = S2ER,
    S1EL = 0.70 x S1ER). `out`: also write it as an npz with key F for train.py / gate_joint.py --focus."""
    cands = [path] if path else sorted((C.LIB / "results").glob("focusing_*.npz"), key=lambda p: p.stat().st_mtime)
    Z = np.load(cands[-1], allow_pickle=True)
    mags = [str(s) for s in Z["strengths"]]
    F = Z["focus_cols_per_kG"][0] / Z["foc_harm_scale"][:, None]
    F = np.stack([F[:, mags.index(g)] for g in C.MAGNETS], 1)
    j = {g: C.MAGNETS.index(g) for g in C.MAGNETS}
    if np.isnan(F[:, j["S2EL"]]).any():
        F[:, j["S2EL"]] = F[:, j["S2ER"]]
    if np.isnan(F[:, j["S1EL"]]).any():
        F[:, j["S1EL"]] = 0.70 * F[:, j["S1ER"]]
    if out:
        np.savez(out, F=F, source=str(cands[-1]), rows=Z["foc_names"])
    return F
