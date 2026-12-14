"""The slice-BPM analysis (slicebpm.py) against Yiheng Ye's code on the 12-04 scans, and the checks on those scans. They
need the scans and his code next to this repo (conftest.py) and run his code with a Python that has pandas
(yiheng_slicebpm.py).

The comparison is with his code run again on each file's raw shots, not with the file's analyzed/ group: the 12-04
files were written by his GUI, whose filter differs (e.g. scan 16 kept 94 shots, charges down to 0.044 nC, where
run_scan_multi's 0.05-0.30 nC window keeps 59).
"""
import json
import subprocess

import h5py
import numpy as np
import pytest

from conftest import PANDAS_PYTHON, REPO, SLICE_CODE, SLICE_SCANS, needs_scans, needs_slice_code
from twobunch_deploy import slicebpm

FILES = sorted(SLICE_SCANS.glob("pySliceBPM_*_cont_*.h5"))
STUCK = {26, 27, 32, 48, 52, 54, 59, 64, 66}        # 12-04: the left jaw never left the start


def number(path) -> int:
    return int(path.name.split("_")[1])


def his(paths) -> dict:
    """Yiheng's code on each file (yiheng_slicebpm.py): {path: what it gives}."""
    out = subprocess.run([PANDAS_PYTHON, REPO / "tests/yiheng_slicebpm.py", SLICE_CODE, *paths], capture_output=True,
                         text=True, check=True).stdout
    return {row["path"]: row for row in map(json.loads, out.splitlines())}


def ours(path):
    """Our analysis of a scan file's raw shots, as scan() analyses a sweep, and the file's jaw log, sweep direction,
    gap setting and jaw readbacks after the sweep (None for files from before the gap was recorded)."""
    with h5py.File(path) as f:
        columns = {name: f["raw/bpm"][name][()] for name in f["raw/bpm"]}
        jaw_log = f["raw/jaw_log"][()].tolist()
        state, config = dict(f["machine_state"].attrs), dict(f["config"].attrs)
        sweep = tuple(f["raw/sweep_direction"][()])
    z = config.get("z_target_m", config["z_target"])
    shots = slicebpm.analyze(columns, jaw_log, float(state["Q0D_BACT_kG"]), float(z))
    gap = config.get("jaw_offset")
    return shots, jaw_log, sweep, gap, (state["left_jaw_rbv"], state["right_jaw_rbv"])


@pytest.fixture(scope="module")
def yiheng():
    return his(FILES)


def relative_error(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape and np.array_equal(np.isfinite(a), np.isfinite(b))
    ok = np.isfinite(b)
    return float(np.max(np.abs(a[ok] - b[ok]) / np.maximum(np.abs(b[ok]), 1e-300), initial=0.0))


@needs_scans
@needs_slice_code
def test_analysis_matches_his(yiheng):
    """Every file: the same shots kept, and each of their columns equal to his analyze_continuous's."""
    assert len(FILES) == 72 and len(yiheng) == 72
    worst = 0.0
    for path in FILES:
        shots, *_ = ours(path)
        y = yiheng[str(path)]
        assert shots["n_total"] == y["n_total"]
        assert shots["kept"].sum() == len(y["df"]["energy"])
        for name, values in y["df"].items():
            worst = max(worst, relative_error(shots[name][shots["kept"]], values))
    print(f"analysis: largest relative difference {worst:.1e}")
    assert worst < 1e-12


@needs_scans
@needs_slice_code
def test_objective_and_features_match_his(yiheng):
    """Every file: J, its parts, the offsets and the split equal his evaluate_objective's, and the features his
    sweep_features's; where his raise (a jaw that never moved leaves a bunch empty), ours raise the same."""
    worst = {"objective": 0.0, "features": 0.0}
    for path in FILES:
        shots, *_ = ours(path)
        y = yiheng[str(path)]
        if isinstance(y["objective"], str):
            with pytest.raises(ZeroDivisionError):
                slicebpm.objective(shots)
        else:
            o = slicebpm.objective(shots)
            assert o["n_pulses"] == y["objective"]["n_pulses"]
            for name in ("J", "log10", "parts", "offset", "boundary", "dip_depth"):
                worst["objective"] = max(worst["objective"], relative_error(o[name], y["objective"][name]))
        if isinstance(y["features"], str):
            with pytest.raises(ValueError, match=y["features"].replace("(", r"\(").replace(")", r"\)")):
                slicebpm.features(shots)
        else:
            f = slicebpm.features(shots)
            assert set(f) == set(y["features"])
            worst["features"] = max(worst["features"], *(relative_error(f[k], y["features"][k]) for k in f))
    print(f"largest relative differences: {worst}")
    assert worst["objective"] < 1e-12 and worst["features"] < 1e-9


@needs_scans
@needs_slice_code
def test_checks_agree_with_his_validation(yiheng):
    """Our checks pass a scan exactly when his validate_scan (with run_scan_multi's settings) passes it: every file
    that records its jaw gap (13-72)."""
    checked = 0
    for path in FILES:
        shots, jaw_log, sweep, gap, end = ours(path)
        if gap is None:
            continue
        found = slicebpm.checks(shots, jaw_log, sweep, float(gap), end)
        assert all(ok for ok, _ in found.values()) == yiheng[str(path)]["valid"][0], (path.name, found)
        checked += 1
    assert checked == 60


@needs_scans
def test_jaw_check_flags_the_stuck_scans():
    """The jaw check fails exactly the scans of 12-04 whose left jaw never left the start, and passes the others,
    whose jaws stopped up to 0.24 mm short of their setpoints."""
    flagged = set()
    for path in FILES:
        shots, jaw_log, sweep, gap, end = ours(path)
        if gap is not None and not slicebpm.checks(shots, jaw_log, sweep, float(gap), end)["jaws"][0]:
            flagged.add(number(path))
    assert flagged == STUCK


@needs_scans
def test_checks_on_12_04():
    """What the checks make of the 12-04 evening (16-72): which scans pass, and that a gap of 0.30 mm failed the shot
    checks in most of its scans, 0.35 mm in few (the 0.05 nC floor of the charge window)."""
    passed = {}
    for path in FILES:
        if number(path) >= 16:
            shots, jaw_log, sweep, gap, end = ours(path)
            found = slicebpm.checks(shots, jaw_log, sweep, float(gap), end)
            passed[number(path)] = (float(gap), all(ok for ok, _ in found.values()))
    fine = {k for k, (_, ok) in passed.items() if ok}
    narrow = {k for k, (gap, _) in passed.items() if gap == 0.3 and k not in STUCK}
    wide = {k for k, (gap, _) in passed.items() if gap == 0.35 and k not in STUCK}
    print(f"gap 0.30: {len(narrow & fine)} of {len(narrow)} pass; gap 0.35: {len(wide & fine)} of {len(wide)}")
    assert fine == set(range(16, 73)) - STUCK - {16, 18, 21, 22, 28, 29, 30, 50, 56, 69}
