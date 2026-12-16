"""Yiheng Ye's slice-BPM analysis (slicebpm2027_1204) on scan files, for tests/test_slicebpm.py. Run with a Python that
has pandas (the deploy environment has none):

    python tests/yiheng_slicebpm.py <his code folder> <scan.h5> ...

His code is imported from its folder, read-only (no bytecode written), with his offline epics stand-in first on the
path, so nothing here can reach Channel Access. For each file, one JSON line: what his load_scan returns, the shots his
analyze_continuous keeps with run_scan_multi's filter (charge 0.05-0.30 nC), validate_scan's verdict, sweep_features
and evaluate_objective at the default ObjectiveConfig (or the error each raises).
"""
import contextlib
import json
import sys

sys.dont_write_bytecode = True
code = sys.argv[1]
sys.path[:0] = [f"{code}/tests/stubs", code]

from objective import ObjectiveConfig, evaluate_objective      # noqa: E402
from response import sweep_features                            # noqa: E402
from slice_bpm import analyze_continuous, load_scan            # noqa: E402
from slice_opt import validate_scan                            # noqa: E402

FILTERS = [("charge_range", {"min_nC": 0.05, "max_nC": 0.30})]


def run(path):
    loaded = load_scan(path)
    raw = loaded["raw"]
    z = loaded["config"].get("z_target_m", loaded["config"]["z_target"])
    df = analyze_continuous(raw, z_target=float(z), filters=FILTERS)
    out = {"path": path, "metadata": {k: str(v) for k, v in loaded["metadata"].items()},
           "config": {k: str(v) for k, v in loaded["config"].items()},
           "machine_state": {k: str(v) for k, v in loaded["machine_state"].items()},
           "raw_bpm": sorted(raw["bpm_data"]), "jaw_log": len(raw["jaw_log"]),
           "sweep_direction": [float(v) for v in raw["sweep_direction"]],
           "saved_analyzed": {c: loaded["df"][c].tolist() for c in loaded["df"].columns},
           "n_total": int(df.attrs["n_total"]), "df": {c: df[c].tolist() for c in df.columns},
           "valid": list(validate_scan(raw, df, max_charge_nC=0.3, min_shots=75, min_energy_range_pct=0.0,
                                                max_rejected_fraction=0.25))}          # run_scan_multi's settings
    try:
        out["features"] = sweep_features(df, ObjectiveConfig())
    except ValueError as e:
        out["features"] = str(e)
    try:
        j = evaluate_objective(df, ObjectiveConfig())
        out["objective"] = {"J": j.value, "log10": j.log10, "parts": j.parts.tolist(), "offset": j.offset.tolist(),
                            "n_pulses": j.n_pulses, "boundary": j.boundary, "dip_depth": j.dip_depth}
    except ZeroDivisionError as e:          # a bunch with no pulses (a sweep whose jaw didn't move)
        out["objective"] = repr(e)
    return out


for path in sys.argv[2:]:
    with contextlib.redirect_stdout(sys.stderr):           # his functions print as they go
        result = run(path)
    print(json.dumps(result))
