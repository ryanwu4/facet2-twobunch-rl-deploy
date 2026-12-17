"""sextupoles.py, calibration and correction, with the writes on the soft IOC (pots follow setpoints) and a simulated
beam: the features are linear in the mover setpoints (a response near the 12-04 measured columns' size), plus noise
and drift. They run only where the soft IOC's DAQ data are (conftest.py)."""
import itertools
import json
import time

import numpy as np
import pytest

from conftest import needs_daq
from test_actuate_sextupoles import AT_1203, at_1203, lines, sext  # noqa: F401 (fixtures)
from twobunch_deploy import actuate, machine, pvs, session, sextupoles

RNG = np.random.default_rng(12)
# The true response, features x movers per mm: slopes ~5-40 mm or mrad and offsets ~50-400 um or urad per mm, as
# measured on 12-04; the S2 x movers' common direction is left out of what the axes can reach.
TRUE = RNG.normal(0, 1, (len(sextupoles.FEATURES), len(pvs.MOVER_AXES))) * \
    np.array([20.0] * 8 + [200.0] * 4)[:, None]
NOISE = np.array([1.0] * 8 + [8.0] * 4)        # per scan: ~1 mm of slope, ~8 um / urad of offset


@pytest.fixture(autouse=True)
def no_return_pending():
    """sextupoles._stopped is the kernel's: a test that leaves a stop would hold the next test's procedure."""
    sextupoles._stopped.clear()
    yield
    sextupoles._stopped.clear()


class Beam:
    """Features = f0 + TRUE (setpoints - start) + drift t + noise, with even / odd halves of half the noise each."""

    def __init__(self, f0, start, drift=0.0):
        self.f0, self.start, self.drift, self.t = np.asarray(f0, float), start, drift, 0

    def __call__(self):
        self.t += 1
        now = actuate.mover_setpoints()
        x = np.array([now[a] - self.start[a] for a in pvs.MOVER_AXES])
        f = self.f0 + TRUE @ x + self.drift * self.t + RNG.normal(0, NOISE)
        half = NOISE / sextupoles.NOISE_FACTOR      # the split-half estimate underestimates the scatter
        features = {}
        for name, v, h in zip(sextupoles.FEATURES, f, half):
            features[name] = v
            features[name + "_A"], features[name + "_B"] = v + RNG.normal(0, h), v + RNG.normal(0, h)
        return {"features": features, "sdelta": {"wit": 0.002, "dri": 0.004}, "J": float(np.sum(f ** 2)),
                "path": None}


def true_axes():
    """TRUE in the seven axes (per mm of each axis)."""
    cols = list(pvs.MOVER_AXES)
    return np.column_stack([sum(k * TRUE[:, cols.index(m)] for m, k in sextupoles.AXES[a].items())
                            for a in sextupoles.AXES])


def test_design_is_balanced_and_orthogonal():
    for runs in (8, 12, 16):
        D = sextupoles.design(runs)
        assert D.shape == (runs, 7) and np.all(D.sum(0) == 0) and np.all(D.T @ D == runs * np.eye(7))
    D = sextupoles.design(16)
    inter = np.array([D[:, i] * D[:, j] for i in range(7) for j in range(i + 1, 7)]).T
    assert np.all(np.abs(D.T @ inter) == 0)       # folded over: no two-axis interaction aliases onto an axis


@needs_daq
def test_calibrate_recovers_the_response(sext):
    actuate.arm("test", movers=True, lps=False)
    start = actuate.mover_setpoints()
    beam = Beam(RNG.normal(0, 50, len(sextupoles.FEATURES)), start, drift=0.5)
    cal = sextupoles.calibrate(beam, steps={a: 0.2 for a in sextupoles.AXES}, runs=16)
    R = np.array(cal["R"])
    assert np.abs(R - true_axes()).max() < 4 * np.array(cal["se"]).max()
    assert len(cal["scans"]) == 2 + 16 + 3 + 2
    for name in [s for s, _ in pvs.MOVER_AXES.values()]:       # back where it started
        assert machine.get(name) == pytest.approx(start[next(a for a, (s, _) in pvs.MOVER_AXES.items() if s == name)],
                                                  abs=1e-6)
    assert all(abs(v) < 1e-6 for v in actuate.state()["net"]["mover"].values())
    s2 = actuate.state()["net"]["mover"]
    assert abs(s2.get("S2EL_x", 0) + s2.get("S2ER_x", 0)) < 1e-9
    saved = json.loads(session.local(cal["path"]).read_text())     # as the console reloads it after a dead kernel
    assert np.allclose(saved["R"], cal["R"]) and np.allclose(saved["noise"], cal["noise"])
    assert saved["axes"] == cal["axes"]


@needs_daq
def test_calibration_shifts_a_centre_near_the_limit(sext, capsys):
    actuate.arm("test", movers={"absolute": 1.2}, lps=False)      # S2ER_y's setpoint is 1.0 on the soft IOC
    beam = Beam(np.zeros(len(sextupoles.FEATURES)), actuate.mover_setpoints())
    cal = sextupoles.calibrate(beam, steps={"S2ER_y": 0.5}, runs=8, axes=["S2ER_y"])   # alone: with S2_opp_x's +-0.2
    assert cal["centre"]["S2ER_y"] == pytest.approx(cal["start"]["S2ER_y"] - 0.32, abs=1e-6)   # S2ER's cams add 0.006
    assert "centre shifted" in capsys.readouterr().out


@needs_daq
def test_bounds_keep_the_cams_reach(at_1203):
    """At the 12-03/04 setpoints every corner of _bounds()'s box is inside the cams' reach with the session's reach in
    hand, the binding one on it (S1EL, 0.29 mm out on x and y); a step past that corner is not."""
    actuate.arm("test", movers=True, lps=False)
    reach, axes = actuate.state()["write"]["mover"]["reach"], list(sextupoles.AXES)
    lo, hi = sextupoles._bounds(axes, actuate.state()["write"]["mover"])

    def margins(x):
        d = sextupoles.movers(x)
        return [actuate.cam_margin(AT_1203[g + "_x"] + d.get(g + "_x", 0.0), AT_1203[g + "_y"] + d.get(g + "_y", 0.0))
                for g in pvs.MOVER_ROLL]

    assert hi[axes.index("S1EL_x")] == pytest.approx(0.287, abs=1e-3)
    assert lo[axes.index("S1EL_y")] == pytest.approx(-0.287, abs=1e-3)
    worst = max(max(margins(dict(zip(axes, corner)))) for corner in itertools.product(*zip(lo, hi)))
    assert worst == pytest.approx(-reach, abs=1e-5)
    assert margins({"S1EL_x": hi[axes.index("S1EL_x")] + 0.01, "S1EL_y": lo[axes.index("S1EL_y")] - 0.01})[0] > -reach


@needs_daq
def test_calibration_shifts_a_centre_in_from_the_cams(at_1203, capsys):
    """At the 12-03/04 setpoints the design's S1EL corner (1.1, -1.5) is 0.25 mm of lift out of reach: reach() says so,
    the calibration moves S1EL's centre in along x and y (0.21 mm each) and the others not, every setpoint it writes
    keeps the session's reach (no write refused, every pot arrived), and it ends where it started."""
    actuate.arm("test", movers=True, lps=False)
    start = actuate.mover_setpoints()
    sextupoles.reach()
    cal = sextupoles.calibrate(Beam(np.zeros(len(sextupoles.FEATURES)), start), runs=8)
    out = capsys.readouterr().out
    assert "S1EL: x +0.600, y -1.000 mm, roll +0.00 mrad: 0.456 mm of cam lift to spare" in out
    assert "(+-0.5, +-0.5 mm) OUT by 0.251 mm" in out and "centre shifted" in out
    shift = {a: cal["centre"][a] - cal["start"][a] for a in sextupoles.AXES}
    assert shift.pop("S1EL_x") == pytest.approx(-0.213, abs=1e-3)
    assert shift.pop("S1EL_y") == pytest.approx(0.213, abs=1e-3)
    assert all(abs(d) < 1e-9 for d in shift.values())
    reach, now = actuate.state()["write"]["mover"]["reach"], dict(start)
    writes = [e for e in lines(session.local(actuate.state()["ledger"]))[1:] if e["state"] == "done"]
    for e in writes:
        now.update(e["after"])
        assert e["arrived"] and all(actuate.cam_margin(now[g + "_x"], now[g + "_y"]) <= -reach + 1e-6
                                    for g in pvs.MOVER_ROLL)
    assert actuate.mover_setpoints() == pytest.approx(start, abs=1e-6)


@needs_daq
def test_return_test_from_the_1203_setpoints(at_1203, monkeypatch):
    """A return test at the 12-03/04 setpoints: each detune within the room _bounds() leaves there, every trial
    corrects, and the movers come back."""
    actuate.arm("test", movers=True, lps=False)
    axes = list(sextupoles.AXES)
    lo, hi = sextupoles._bounds(axes, actuate.state()["write"]["mover"])
    beam = Beam(RNG.normal(0, 30, len(sextupoles.FEATURES)), actuate.mover_setpoints())
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    trials = sextupoles.return_test(beam, {"measured": true_axes()}, NOISE, blocks=2, seed=3)
    assert len(trials) == 2 and all(t["within"] or t["stop"].startswith("the noise floor") for t in trials)
    assert all(lo[axes.index(a)] <= d <= hi[axes.index(a)] for t in trials for a, d in t["detune"].items())
    assert all(abs(v) < 1e-6 for v in actuate.state()["net"]["mover"].values())


@needs_daq
def test_correct_reaches_the_target(sext, monkeypatch):
    actuate.arm("test", movers=True, lps=False)
    start = actuate.mover_setpoints()
    R = true_axes()
    x_off = {"S1EL_y": 0.3, "S2_opp_x": -0.15, "S2ER_y": 0.2}      # the beam's features as if detuned by these
    f0 = -R @ np.array([x_off.get(a, 0.0) for a in sextupoles.AXES])
    beam = Beam(f0, start)
    model = R * (1 + RNG.normal(0, 0.25, R.shape))                  # a +-25 % model of the response
    answers = iter(["y"] * 20)
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    out = sextupoles.correct(beam, model, NOISE)
    assert out["within"] or out["stop"].startswith("the noise floor"), out["stop"]
    assert len(out["history"]) <= 7
    x = sextupoles.where()
    for a, v in x_off.items():
        assert x[a] == pytest.approx(v, abs=0.08)


@needs_daq
def test_correct_reverts_a_wrong_sign_column(sext, monkeypatch):
    """With one column's sign wrong the first move makes things worse: back to the best point, Broyden learns the
    sign, and the correction still finishes."""
    actuate.arm("test", movers=True, lps=False)
    R = true_axes()
    f0 = -R[:, 4] * 0.3                                             # S2EL_y detuned by 0.3
    beam = Beam(f0, actuate.mover_setpoints())
    model = R.copy()
    model[:, 4] *= -1
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    out = sextupoles.correct(beam, model, NOISE, max_scans=10)
    notes = [h["note"] for h in out["history"]]
    assert (out["within"] or out["stop"].startswith("the noise floor")) and len(notes) <= 10


@needs_daq
def test_declined_move_stops_without_writing(sext, monkeypatch):
    actuate.arm("test", movers=True, lps=False)
    R = true_axes()
    beam = Beam(-R[:, 0] * 0.3, actuate.mover_setpoints())
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    out = sextupoles.correct(beam, R, NOISE)
    assert out["stop"] == "declined" and actuate.state()["net"].get("mover", {}) == {}


@needs_daq
def test_return_test(sext, monkeypatch):
    """Two blocks, two methods (the true response and a 25 % wrong one): every trial detunes, corrects back and
    returns to the arm point; the first trial of each method is approved, the rest unattended."""
    actuate.arm("test", movers=True, lps=False)
    beam = Beam(RNG.normal(0, 30, len(sextupoles.FEATURES)), actuate.mover_setpoints())
    R = true_axes()
    asked = []
    monkeypatch.setattr("builtins.input", lambda prompt: asked.append(prompt) or "y")
    trials = sextupoles.return_test(beam, {"measured": R, "model": R * (1 + RNG.normal(0, 0.25, R.shape))}, NOISE,
                                    blocks=2, seed=4)
    assert len(trials) == 4 and {t["method"] for t in trials} == {"measured", "model"}
    assert all(t["within"] or t["stop"].startswith("the noise floor") for t in trials), [t["stop"] for t in trials]
    assert trials[0]["detune"] == trials[1]["detune"] and trials[2]["detune"] == trials[3]["detune"]
    assert all(t["best_miss"] > 0 for t in trials)          # the best point's miss beside the last scan's
    assert all(abs(v) < 1e-6 for v in actuate.state()["net"]["mover"].values())
    first_trials = [t for t in trials if t["block"] == 0]
    assert len(asked) >= 2 and len(asked) <= sum(t["scans"] for t in first_trials)
    more = sextupoles.return_test(beam, {"sign": ("sx_movers_sign_v1", R), "scratch": "sx_movers_scratch_v2"}, NOISE,
                                  blocks=1, seed=5)         # a policy given the response (its S1 signs), one by name
    assert {t["method"] for t in more} == {"sign", "scratch"} and all(t["scans"] >= 2 for t in more)
    assert {(t["method"], t["policy"]) for t in more} == {("sign", "sx_movers_sign_v1"),
                                                          ("scratch", "sx_movers_scratch_v2")}
    assert all(t["policy"] is None for t in trials)                 # a response alone: no policy
    assert all(abs(v) < 1e-6 for v in actuate.state()["net"]["mover"].values())


@needs_daq
def test_detune(sext):
    """detune() (the chained demo's first step): two of the given axes moved from where the movers are, each by 0.2-0.4
    mm within its room; nothing else moves."""
    actuate.arm("test", movers=True, lps=False)
    sextupoles.go_to({"S2EL_y": 0.1})
    axes = ["S1EL_y", "S2EL_y", "S2ER_y"]
    before = sextupoles.where()
    room = sextupoles._room(axes, before)
    move = sextupoles.detune(axes, seed=2)
    after = sextupoles.where()
    assert len(move) == sextupoles.DETUNE_AXES and set(move) <= set(axes)
    assert all(sextupoles.DETUNE_MM[0] <= abs(d) <= sextupoles.DETUNE_MM[1] for d in move.values())
    assert all(-room[a][0] <= d <= room[a][1] for a, d in move.items())
    assert all(after[a] == pytest.approx(before[a] + move.get(a, 0.0), abs=1e-6) for a in sextupoles.AXES)


@needs_daq
def test_strength_test_restores_and_fits(sext, monkeypatch):
    """The strength test on the soft IOC's supplies (the stand-in magnet service): 8 design settings + base scans, the
    fitted strength response equals the simulated one, LPS readings fitted, and the strengths restored at the end."""
    actuate.arm("test", strengths=True, lps=False)
    magnets = list(pvs.STRENGTHS)
    S = RNG.normal(0, 0.05, (len(sextupoles.FEATURES) + len(sextupoles.CURVATURE), len(magnets)))

    def beam():
        net = actuate.state()["net"].get("strength", {})
        k = np.array([net.get(m, 0.0) for m in magnets])
        f = S @ k + RNG.normal(0, 0.2, len(S))
        names = sextupoles.FEATURES + sextupoles.CURVATURE
        features = {n: v for n, v in zip(names, f)}
        features.update({n + h: v for n, v in zip(names, f) for h in ("_A", "_B")})
        return {"features": features, "sdelta": {"wit": 0.002, "dri": 0.004}, "J": float(np.sum(f ** 2))}

    def lps():
        net = actuate.state()["net"].get("strength", {})
        return {"spacing_um": 150 + 0.02 * net.get("S2EL", 0.0), "drive_sigma_z_um": 40.0}

    start = {m: machine.get(pvs.STRENGTHS[m][0]) for m in magnets}
    monkeypatch.setattr("builtins.input", lambda prompt: "N")
    with pytest.raises(RuntimeError, match="declined"):         # the first strength writes are asked
        sextupoles.strength_test(beam, lps, step=150.0)
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    test = sextupoles.strength_test(beam, lps, step=150.0)
    assert np.abs(np.array(test["R"]) - S).max() < 0.02
    assert test["lps_spacing_um_per_kG"]["S2EL"] == pytest.approx(0.02, abs=1e-6)
    for m in magnets:
        assert machine.get(pvs.STRENGTHS[m][0]) == pytest.approx(start[m], abs=1e-3)
    # the console's end cell (12-15): straight back to the arm point, whatever the history; no write when already there
    back = lambda: sextupoles.strengths_to(dict.fromkeys(actuate.state()["net"].get("strength", {}), 0.0))   # noqa: E731
    assert back() == []
    sextupoles.strengths_to({"S1EL": 300.0, "S2ER": -150.0})
    assert len(back()) == 2                             # 300 kG at 150 a write, not the 2 writes replayed one by one
    for m in magnets:
        assert machine.get(pvs.STRENGTHS[m][0]) == pytest.approx(start[m], abs=1e-3)


@needs_daq
def test_write_test(sext, monkeypatch):
    actuate.arm("test", movers=True, lps=False)
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    out = sextupoles.write_test()
    assert len(out) == 2 and all(e["arrived"] for e in out)
    assert abs(actuate.state()["net"]["mover"]["S2EL_y"]) < 1e-9
    import epics
    epics.caput("SIM:MOVERS:FROZEN", 1, wait=True)              # the GUI not in SERVER mode
    with pytest.raises(actuate.NotArrived):
        sextupoles.write_test()
    assert abs(actuate.state()["net"]["mover"]["S2EL_y"]) < 1e-9        # the setpoint put back all the same
    assert sextupoles.write_tests(["S2EL_y", "S1ER_y"]) == []           # each left out, the next still tried
    epics.caput("SIM:MOVERS:FROZEN", 0, wait=True)
    time.sleep(1)                                               # the stand-in's pots take a tick to follow again
    assert sextupoles.write_tests(["S2EL_y", "S1ER_y"]) == ["S2EL_y", "S1ER_y"]


@needs_daq
def test_coupling_pairs(sext, monkeypatch):
    """Both S2 x movers together (the only way they move the same way) and L1, each 0, +h, 0, -h with a scan and an
    LPS reading; the slopes come out of the simulated readings; everything back at the start."""
    monkeypatch.setattr(actuate, "QUIET_S", 1.0)
    time.sleep(4)                                               # the replay has ended: the stand-in PREQs are still
    preq = {n: machine.get(n) for n in pvs.L1_SETPOINTS}
    try:
        actuate.arm("test", movers=True)
        beam = Beam(np.zeros(len(sextupoles.FEATURES)), actuate.mover_setpoints())

        def lps():
            net = actuate.state()["net"]
            common = net.get("mover", {}).get("S2EL_x", 0.0) + net.get("mover", {}).get("S2ER_x", 0.0)
            return {"spacing_um": 150 - 33 * common + 45 * net.get("L1", 0.0), "drive_sigma_z_um": 40 + 7 * common}

        out = sextupoles.coupling_pairs(beam, lps, h_mm=0.2, l1_deg=0.5)
        assert out["S2_common_x"]["lps_per_unit"]["spacing_um"] == pytest.approx(-66, abs=1e-6)  # per mm of each
        assert out["L1"]["lps_per_unit"]["spacing_um"] == pytest.approx(45, abs=1e-6)
        net = actuate.state()["net"]
        assert abs(net["L1"]) < 1e-9 and all(abs(v) < 1e-9 for v in net["mover"].values())
        sextupoles.go_to({"S2_opp_x": sextupoles.where()["S2_opp_x"] + 0.1})    # as after a correction: the pairs
        readings = iter([lps, lambda: None, lps, lps] * 2)                      # are about there, and end there;
        out = sextupoles.coupling_pairs(beam, lambda: next(readings)(), h_mm=0.2, l1_deg=0.5)   # one reading invalid
        assert out["S2_common_x"]["lps_per_unit"] is None and out["S2_common_x"]["rows"][1]["lps"] is None
        net = actuate.state()["net"]["mover"]
        assert net["S2EL_x"] == pytest.approx(0.1, abs=1e-9) and net["S2ER_x"] == pytest.approx(-0.1, abs=1e-9)
        writes = len(session.local(actuate.state()["ledger"]).read_text().splitlines())
        used = [a for a in sextupoles.AXES if a != "S2_opp_x"]                  # an S2 x mover failed its write test:
        out = sextupoles.coupling_pairs(beam, lps, h_mm=0.2, l1_deg=0.5, axes=used)     # no S2 x pair, L1 only
        assert "S2_common_x" not in out and out["L1"]["lps_per_unit"]["spacing_um"] == pytest.approx(45, abs=1e-6)
        ledger = [json.loads(x) for x in session.local(actuate.state()["ledger"]).read_text().splitlines()[writes:]]
        assert ledger and not any(e.get("kind") == "mover" for e in ledger)
    finally:
        actuate.disarm()
        for n, v in preq.items():
            import epics
            epics.caput(n, v, wait=True)


@needs_daq
def test_calibration_resumes_after_a_hold(sext):
    """A scan that raises mid-calibration: nothing more is written (the movers stay at that design point), back()
    returns to the start when called, and calibrate(resume=...) continues with the next scan, keeping the earlier
    ones; the result is the same response."""
    actuate.arm("test", movers=True, lps=False)
    start = actuate.mover_setpoints()
    beam = Beam(np.zeros(len(sextupoles.FEATURES)), start)
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] == 6:                                   # at a design point
            raise RuntimeError("scan held")
        return beam()

    with pytest.raises(RuntimeError, match="scan held"):
        sextupoles.calibrate(flaky, steps={a: 0.2 for a in sextupoles.AXES}, runs=8)
    assert any(abs(v) > 0.1 for v in actuate.state()["net"]["mover"].values())      # where it stopped
    go_to = sextupoles.go_to
    sextupoles.go_to = lambda x: (_ for _ in ()).throw(actuate.NotArrived("a pot didn't follow"))
    try:
        with pytest.raises(actuate.NotArrived):         # a return that fails keeps its entry: back() can be called again
            sextupoles.back()
    finally:
        sextupoles.go_to = go_to
    sextupoles.back()
    assert all(abs(v) < 1e-6 for v in actuate.state()["net"]["mover"].values())
    with pytest.raises(RuntimeError, match="no procedure"):
        sextupoles.back()
    progress = sorted((session.DATA / session.SHIFT / "slice").glob("calibration_progress_*.json"))[-1]
    cal = sextupoles.calibrate(flaky, resume=str(progress))
    assert len(cal["scans"]) == 2 + 8 + 1 + 2
    assert np.abs(np.array(cal["R"]) - true_axes()).max() < 4 * np.array(cal["se"]).max() + 1e-9
    actuate.disarm()                                    # another session: its arm point is another origin
    time.sleep(1.1)
    actuate.arm("test", movers=True, lps=False)
    with pytest.raises(RuntimeError, match="can't go on in this one"):
        sextupoles.calibrate(flaky, resume=str(progress))
    assert actuate.state()["net"].get("mover", {}) == {}


@needs_daq
def test_a_stop_holds_the_next_procedure(sext):
    """12-15 review: a stopped procedure holds every other until back() or stay(), except a calibration going on from
    its file; a finished correction stays at its result, and a stopped one returns to its own start, not to the
    calibration's."""
    actuate.arm("test", movers=True, lps=False)
    R = true_axes()
    beam = Beam(-R[:, 4] * 0.3, actuate.mover_setpoints())          # S2EL_y detuned by 0.3
    calls, fail = {"n": 0}, {6}

    def flaky():
        calls["n"] += 1
        if calls["n"] in fail:
            raise RuntimeError("scan held")
        return beam()

    def movers():
        return np.array(list(actuate.mover_setpoints().values()))

    with pytest.raises(RuntimeError, match="scan held"):
        sextupoles.calibrate(flaky, steps={a: 0.2 for a in sextupoles.AXES}, runs=8)
    stopped = movers()
    with pytest.raises(RuntimeError, match="the calibration stopped early"):
        sextupoles.correct(flaky, R, NOISE, approve=False)
    assert np.allclose(movers(), stopped)                           # refused before any scan or write
    progress = sorted((session.DATA / session.SHIFT / "slice").glob("calibration_progress_*.json"))[-1]
    sextupoles.calibrate(flaky, resume=str(progress))               # takes over its own stop: no back() needed
    assert not sextupoles._stopped
    out = sextupoles.correct(flaky, R, NOISE, approve=False)
    corrected = movers()
    assert out["within"] or out["stop"].startswith("the noise floor"), out["stop"]
    assert sextupoles.where()["S2EL_y"] == pytest.approx(0.3, abs=0.08)
    for end in (sextupoles.back, sextupoles.stay):
        fail.add(calls["n"] + 2)                                    # the scan after the first move
        with pytest.raises(RuntimeError, match="scan held"):
            sextupoles.correct(flaky, R, NOISE, target={sextupoles.FEATURES[0]: 40.0}, approve=False)
        moved = movers()
        assert np.abs(moved - corrected).max() > 0.01
        end()
        assert np.allclose(movers(), corrected if end is sextupoles.back else moved, atol=1e-6)
        with pytest.raises(RuntimeError, match="no procedure stopped early"):
            sextupoles.back()


@needs_daq
def test_back_in_another_session_is_refused(sext, monkeypatch, capsys):
    """12-15 review: a stop that disarms (a refused trim, a setpoint changed by someone else). back() is counted from
    the stopped session's arm point: disarmed, or armed again, it is refused with the undo_all() that reverses that
    session's writes, and keeps its entry until stay()."""
    actuate.arm("test", strengths=True, lps=False)
    ledger = actuate.state()["ledger"]
    magnets = list(pvs.STRENGTHS)
    start = {m: machine.get(pvs.STRENGTHS[m][0]) for m in magnets}
    calls = {"n": 0}

    def beam():
        calls["n"] += 1
        if calls["n"] == 3:                                         # at the first design setting
            actuate.disarm()
            raise RuntimeError("disarmed")
        return {"features": {}, "sdelta": {"wit": 0.002, "dri": 0.004}, "J": 0.0}

    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    with pytest.raises(RuntimeError, match="disarmed"):
        sextupoles.strength_test(beam, step=150.0)
    with pytest.raises(RuntimeError, match="undo_all"):             # disarmed
        sextupoles.back()
    time.sleep(1.1)
    actuate.arm("test", strengths=True, lps=False)
    with pytest.raises(RuntimeError, match=r"kinds=\('strength',\)"):  # armed again: still that session's return
        sextupoles.back()
    with pytest.raises(RuntimeError, match="the strength test stopped early"):
        sextupoles.strength_test(beam, step=150.0)
    assert all(abs(machine.get(pvs.STRENGTHS[m][0]) - start[m]) == pytest.approx(150.0, abs=1e-3) for m in magnets)
    assert len(actuate.undo_all(ledger, kinds=("strength",))) == 1
    for m in magnets:
        assert machine.get(pvs.STRENGTHS[m][0]) == pytest.approx(start[m], abs=1e-3)
    assert actuate.undo_all(ledger, kinds=("strength",)) == []      # run again (stay()'s line after the undo): nothing
    for m in magnets:
        assert machine.get(pvs.STRENGTHS[m][0]) == pytest.approx(start[m], abs=1e-3)
    capsys.readouterr()
    sextupoles.stay()                                               # the undo line, which back() no longer prints
    assert f"actuate.undo_all({ledger!r}, kinds=('strength',))" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="no procedure stopped early"):
        sextupoles.back()


@needs_daq
def test_correct_ends_at_its_best_point(sext, monkeypatch):
    """Ryan 12-15: a correction that stops on a point no two scans judged ends at its best point. Here the second
    move's scan is higher than the first's by less than the noise allows to call worse, and the scan limit ends it:
    closed loop it goes back to the first move's point; asked and declined, it stays."""
    actuate.arm("test", movers=True, lps=False)
    R = true_axes()

    def scripted(levels):
        levels = iter(levels)

        def scan():
            f = np.full(len(sextupoles.FEATURES), next(levels))
            return {"features": dict(zip(sextupoles.FEATURES, f)), "sdelta": {"wit": 0.002, "dri": 0.004},
                    "J": float(np.sum(f ** 2)), "path": None}
        return scan

    out = sextupoles.correct(scripted([30.0, 10.0, 10.3]), R, np.ones(len(sextupoles.FEATURES)), approve=False,
                             max_scans=3)
    assert out["stop"] == "the scan limit" and out["best"]["miss"] < out["history"][-1]["miss"]
    assert out["history"][-1]["x"] != out["history"][1]["x"]        # the second move went somewhere else
    assert sextupoles.where() == pytest.approx(out["history"][1]["x"], abs=1e-6)
    assert out["end"] == pytest.approx(out["best"]["x"], abs=1e-6)
    answers = iter(["y", "y", "n"])                                 # the two moves, then not back to the best point
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    out = sextupoles.correct(scripted([30.0, 10.0, 10.3]), R, np.ones(len(sextupoles.FEATURES)), max_scans=3)
    assert out["end"] == pytest.approx(out["history"][-1]["x"], abs=1e-6)


def test_strength_design_is_free_of_two_magnet_aliasing():
    D = sextupoles.design(8, 4)
    inter = np.array([D[:, i] * D[:, j] for i in range(4) for j in range(i + 1, 4)]).T
    assert np.all(D.T @ D == 8 * np.eye(4)) and np.all(D.T @ inter == 0)


def test_verdict_at_the_target_is_rarely_a_miss():
    """At the target, with the target itself the mean of two scans: the mean of two scans is "within" in nearly every
    case (12 features at 3 sigma of the comparison), and almost never asks for a move."""
    rng = np.random.default_rng(0)
    noise, w = NOISE, np.ones(len(NOISE))
    counts = {"within": 0, "floor": 0, "move": 0}
    for _ in range(2000):
        target = rng.normal(0, NOISE / np.sqrt(2))                  # the reference's own noise
        scans = [rng.normal(0, NOISE) for _ in range(2)]
        counts[sextupoles.verdict(scans, target, noise, w, target_scans=2)] += 1
    assert counts["within"] / 2000 > 0.9 and counts["move"] / 2000 < 0.02
    far = [np.full(len(NOISE), 10.0) * NOISE]
    assert sextupoles.verdict(far, np.zeros(len(NOISE)), noise, w) == "move"


def test_lps_step_parks_the_jaws_after_a_scan(monkeypatch):
    """advise.step() parks the jaws first once this kernel has scanned and they are in the beam; not before any scan,
    and it refuses the step if they don't reach park."""
    from twobunch_deploy import advise, slicescan
    parks, steps = [], []
    monkeypatch.setattr(slicescan, "park", lambda: parks.append(1) or reached)
    monkeypatch.setattr(slicescan, "out_of_beam", lambda: False)
    monkeypatch.setattr(advise.session, "step", lambda *a, **k: steps.append(1) or (_ for _ in ()).throw(StopIteration))
    monkeypatch.setattr(slicescan, "SCANNED", False)
    reached = True
    with pytest.raises(StopIteration):
        advise.step(None, 1.0)
    assert parks == [] and steps == [1]
    monkeypatch.setattr(slicescan, "SCANNED", True)
    with pytest.raises(StopIteration):
        advise.step(None, 1.0)
    assert parks == [1] and steps == [1, 1]
    reached = False
    with pytest.raises(RuntimeError, match="park"):
        advise.step(None, 1.0)
    assert steps == [1, 1]


def test_lps_reader(monkeypatch):
    """The LPS reading for the strength test: TCAV on (asked again while the amplitude reads off), steps until one is
    valid, TCAV off; None after `tries` invalid steps, the TCAV still turned off."""
    from twobunch_deploy import advise
    tcav, asked, steps = [0.0], [], []
    answers = iter([0.0, 20.0, 0.0, 20.0, 0.0])          # first "on" not yet on; then on, off; on, off
    monkeypatch.setattr("builtins.input", lambda text: asked.append(text) or tcav.__setitem__(0, next(answers)))
    monkeypatch.setattr(machine, "get", lambda name: tcav[0])
    good = type("R", (), {"record": {"reading": {"spacing_um": 150.0, "drive_sigma_z_um": 30.0}}, "path": "p"})
    bad = type("R", (), {"record": {"reading": None}, "path": "q"})
    queue = iter([bad, good, bad, bad, session.NoFrames("no frames"), good])

    def step(*a, **k):
        steps.append(1)
        r = next(queue)
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(advise, "step", step)
    monkeypatch.setattr(advise, "values", lambda r: r.record["reading"])
    read = sextupoles.lps_reader(None, 1.0, tries=2)
    assert read() == {"spacing_um": 150.0, "drive_sigma_z_um": 30.0, "path": "p"}
    assert len(asked) == 3 and len(steps) == 2 and tcav[0] == 0.0
    assert read() is None and len(steps) == 4 and tcav[0] == 0.0
    answers = iter([20.0, 0.0])
    assert read()["path"] == "p" and len(steps) == 6 and tcav[0] == 0.0      # a step with no frames: another, not a stop


@needs_daq
@pytest.mark.parametrize("policy", ["sx_movers_scratch_v2", "sx_movers_sign_v1"])
def test_correct_with_a_policy(sext, monkeypatch, policy):
    """correct() with an MBRL policy's proposer (sx_rl), from a +-25 % model of the response and from the policy's own
    prior (R None): it moves, keeps a held axis where it is, and stops within tolerance, at the noise floor or at the
    scan limit."""
    actuate.arm("test", movers=True, lps=False)
    start = actuate.mover_setpoints()
    R = true_axes()
    x_off = {"S1EL_y": 0.3, "S2_opp_x": -0.15, "S2ER_y": 0.2}
    beam = Beam(-R @ np.array([x_off.get(a, 0.0) for a in sextupoles.AXES]), start)
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    held = sextupoles.where()["S1ER_x"]
    used = [a for a in sextupoles.AXES if a != "S1ER_x"]
    out = sextupoles.correct(beam, R * (1 + RNG.normal(0, 0.25, R.shape)), NOISE, axes=used, proposer=policy)
    assert len(out["history"]) >= 2 and sextupoles.where()["S1ER_x"] == pytest.approx(held, abs=1e-6)
    assert out["within"] or out["stop"].startswith(("the noise floor", "the scan limit")), out["stop"]
    if policy == "sx_movers_sign_v1":                               # it reads the S1 signs off the response
        with pytest.raises(ValueError, match="calibration"):
            sextupoles.correct(beam, None, NOISE, proposer=policy, max_scans=4)
        return
    out = sextupoles.correct(beam, None, NOISE, proposer=policy, max_scans=4)
    assert np.array(out["R_after"]).shape == R.shape


@needs_daq
@pytest.mark.parametrize("base,moves", [("kalman", False), ("none", True)])
def test_a_network_alone_is_not_stopped_by_its_prior(sext, monkeypatch, base, moves):
    """A move its R calls below the noise ends correct() for a policy with an estimated R, not for a network alone
    (its R is a fixed prior): that one moves on to the scan limit."""
    from twobunch_deploy import sx_rl
    actuate.arm("test", movers=True, lps=False)
    R = true_axes()
    beam = Beam(-R @ np.array([0.3 if a == "S2ER_y" else 0.0 for a in sextupoles.AXES]), actuate.mover_setpoints())
    prior, last = np.zeros_like(R), [0.0] * (len(sextupoles.AXES) - 1) + [0.01]     # the last axis, 10 um a move

    class Small:
        axes, R = list(sextupoles.AXES), prior
        def __init__(self, name, R_model, noise): self.base = base
        def start(self, f, target): pass
        def again(self, f2=None): pass
        def observe(self, dx, df, worse): pass
        def propose(self, f, x, lo, hi, w=None): return np.array(last)

    monkeypatch.setattr(sx_rl, "Proposer", Small)
    out = sextupoles.correct(beam, None, NOISE, proposer="any", approve=False, max_scans=4)
    assert out["stop"].startswith("the scan limit" if moves else "the noise floor: the next move"), out["stop"]
    assert (len(out["history"]) == 4) == moves


@needs_daq
def test_an_axis_left_out(sext, monkeypatch):
    """With an axis left out (its write test failed): the calibration doesn't move or fit it, correct() refuses a
    response that doesn't match its axes, and the return test detunes and corrects only the rest, within the limits
    even next to the budget."""
    actuate.arm("test", movers=True, lps=False)
    start = actuate.mover_setpoints()
    used = [a for a in sextupoles.AXES if a != "S1EL_y"]
    beam = Beam(np.zeros(len(sextupoles.FEATURES)), start)
    cal = sextupoles.calibrate(beam, runs=8, axes=used)
    assert cal["axes"] == used and np.array(cal["R"]).shape == (len(sextupoles.FEATURES), len(used))
    assert all(s["x"].keys() == set(used) for s in cal["scans"])
    with pytest.raises(ValueError, match="axes"):
        sextupoles.correct(beam, cal["R"], cal["noise"])
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    sextupoles.go_to({"S2ER_y": sextupoles.where()["S2ER_y"] - 0.9})        # 0.1 mm from the budget on one side
    with pytest.raises(ValueError, match="an axis left out"):       # the sign policy reads all seven columns: refused
        sextupoles.return_test(beam, {"mbrl": ("sx_movers_sign_v1", cal["R"])}, cal["noise"], axes=used)   # before
    assert sextupoles.where()["S2ER_y"] == pytest.approx(-0.9, abs=1e-6) and not sextupoles._stopped       # any move
    trials = sextupoles.return_test(beam, {"measured": cal["R"]}, cal["noise"], blocks=3, seed=1, axes=used)
    assert len(trials) == 3 and all("S1EL_y" not in t["detune"] for t in trials)
    assert all(t["detune"].get("S2ER_y", 1) > 0 for t in trials)            # only away from the budget
    net = actuate.state()["net"]["mover"]
    assert abs(net.get("S1EL_y", 0.0)) < 1e-9 and net["S2ER_y"] == pytest.approx(-0.9, abs=1e-6)
