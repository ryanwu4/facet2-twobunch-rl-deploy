"""The flight sim: its frames read back through the package's own analysis, and a session against its machine."""
import json
import time
from pathlib import Path

import numpy as np
import pytest

from sim import camera, flight, model, tcav
from twobunch_deploy import acquire, screen


def synthetic_step(reading, seconds=15.0, seed=0):
    """A 15 s step of the sim's frames for a model reading, as the server makes them, without Channel Access."""
    from sim import server

    rng = np.random.default_rng(seed)
    cam, tog = camera.Camera(seed=seed), tcav.Toggler(server.TCAV_MV, seed=seed)
    machine = server.Machine.__new__(server.Machine)            # only _look's state: no channels, no server
    machine.rng, machine.toggler, machine.camera, machine.faults, machine.time = rng, tog, cam, {}, 0.0
    frames, amplitude, phase, pulse_ids = [], [], [], []
    for k in range(int(10 * seconds)):
        machine.time = 100.0 + 0.1 * k
        a, p = tog.readback(machine.time)
        frames.append(cam.frame(machine._look(reading, 1.0)))
        amplitude.append(a), phase.append(p), pulse_ids.append(36 * k)
    tags = acquire.tag(np.array(amplitude), np.array(phase))
    crops = np.stack([screen.trained_frame(f, cam.settings) for f in frames])
    background = np.zeros(crops.shape[1:])
    background[:screen.PIXEL_ROWS] = camera.DARK
    return screen.read_step(crops, tags, acquire.dropped(pulse_ids, tags, 1.0), background,
                            screen.x_positions(cam.settings["RESOLUTION"]), server.CALIBRATION, "+")


@pytest.mark.parametrize("state", ["E331", "E300", "golden"])
def test_frames_read_the_model(state):
    """At each state's start, the package reads what the machine model reads, within a few um."""
    beam = model.Beam(state, drift="none", seed=1)
    reading = beam.reading()
    r = synthetic_step(reading)
    assert all(r.checks.values()), r.checks
    assert abs(r.reading["spacing"] - reading["bunch_spacing"]) < 6e-6
    assert abs(r.reading["drive_sigma_z"] - reading["drive_sigma_z"]) < max(0.08 * reading["drive_sigma_z"], 4e-6)


def test_drift_presets_move_the_beam():
    beam = model.Beam("E331", drift="nominal", seed=2)
    start = beam.phases().copy()
    for _ in range(6000):
        beam.advance(0.1)
    assert 0.01 < np.abs(beam.phases() - start).max() < 5


def test_every_pv_served_once():
    """Every PV the package reads is served, each by one channel: the beam's, the camera's and BC20's (bc20.py)."""
    from sim import server
    from twobunch_deploy import pvs

    m = server.Machine("E331", drift="none", seed=1)          # builds the channels; raises if a name is served twice
    assert [n for n in pvs.READ if n not in m.pvdb] == []
    assert set(m.bc20.db) <= set(m.pvdb) and all(m.pvdb[n] is m.bc20.db[n] for n in m.bc20.db)


@pytest.fixture(scope="module")
def machine():
    if flight.running():
        pytest.skip("a flight sim is running on this host: its ports are taken")
    flight.start(state="E331", speed="fast", drift="none", seed=3)
    yield
    flight.stop()


def test_session(machine):
    """check_pvs, a background, a valid step near the model, arming, moves, faults and undo, on the sim's machine."""
    from twobunch_deploy import actuate, session

    c = session.check_pvs()
    assert c["missing"] == []
    flight.ops("beam", "off")
    background = session.take_background(seconds=2)
    flight.ops("beam", "on")
    model_spacing = flight.truth()["reading_model"]["spacing_um"]
    r = session.step(background, flight.calibration(), seconds=flight.capture_s())
    assert r.record["valid"], r.record["checks"]
    assert abs(r.record["reading"]["spacing_um"] - model_spacing) < 8

    flight.ops("preq_feedback", "on")
    with pytest.raises(RuntimeError, match="feedback is on"):
        actuate.arm("test")
    flight.ops("preq_feedback", "off")
    time.sleep(0.5)
    actuate.arm("test")
    assert actuate.move_l1(0.25)["state"] == "done"
    assert actuate.move_l2(-0.3)["state"] == "done"
    assert np.allclose(flight.truth()["written_deg"], [0.25, -0.3], atol=0.05)
    flight.fault("mkb_error")
    with pytest.raises(RuntimeError, match="not applied"):
        actuate.move_l2(0.3)
    flight.clear()
    actuate.arm("test")
    ledgers = sorted(flight.DATA.glob("*/logs/ledger_*.jsonl"), key=lambda p: p.name)    # shift folders (12-06)
    assert [e["state"] for e in actuate.undo_all(ledgers[-2])] == ["done", "done"]
    actuate.disarm()

    flight.fault("pv_dead", pv="TORO:LI20:3163:TMITBR")     # recorded only: the step goes on and lists it (12-02)
    assert "TORO:LI20:3163:TMITBR" in session.step(background, flight.calibration(), seconds=1).record["missing_pvs"]
    flight.clear()
    assert session.step(background, flight.calibration(), seconds=flight.capture_s()).record["valid"]


def test_sextupole_block(machine):
    """BC20 on the sim's machine (bc20.py): the slice scans' prechecks follow ops; mover writes whose pots follow, a stuck
    mover that doesn't; a strength trim through the magnet service, S2ER's BACT offset kept; a slice scan accepted
    from the recorded 12-04 shots, its event definition released and the jaws parked; both S2 x movers together move the
    LPS spacing; and undo_all() back to the start."""
    from twobunch_deploy import actuate, machine as m, pvs, slicescan

    assert not all(ok for ok, _ in slicescan.precheck().values())       # handed over at 10 Hz, TCAV and feedback on
    for what, value in (("rate", 5), ("tcav", "off"), ("bc20_feedback", "off")):
        flight.ops(what, value)
    time.sleep(0.5)
    assert all(ok for ok, _ in slicescan.precheck().values()), slicescan.precheck()
    start = actuate.mover_setpoints()
    bdes = {k: m.get(pvs.STRENGTHS[k][0]) for k in pvs.STRENGTHS}
    actuate.arm("test", movers=True, strengths=True, lps=False)
    assert actuate.move_movers({"S2EL_y": 0.15})["arrived"]
    common = actuate.move_movers({"S2EL_x": 0.2, "S2ER_x": 0.2}, common=True)
    assert common["arrived"]
    assert flight.truth()["bc20"]["spacing_offset_um"] == pytest.approx(13.4, abs=0.1)
    flight.fault("mover_stuck", axis="S1ER_y")
    with pytest.raises(actuate.NotArrived):
        actuate.move_movers({"S1ER_y": 0.15})
    flight.clear()
    e = actuate.move_strengths({"S2ER": 100.0})
    assert e["arrived"] and m.get(pvs.STRENGTHS["S2ER"][1]) - e["after"]["S2ER"] == pytest.approx(4.5 - 0.3, abs=1e-6)
    if flight.slice_scan() is not None:
        scan = slicescan.scan()
        assert scan.record["hold"] is None and scan.record["features"]["n_pulses"] > 50
        assert slicescan.park() and slicescan.EDEF_NAME not in [m.get(pvs.EDEF[n]["NAME"], as_string=True)
                                                                 for n in pvs.EDEF_SLOTS]
    assert [e["state"] for e in actuate.undo_all()] == ["done"] * 4
    actuate.disarm()
    assert actuate.mover_setpoints() == pytest.approx(start, abs=1e-6)
    assert {k: m.get(pvs.STRENGTHS[k][0]) for k in pvs.STRENGTHS} == pytest.approx(bdes, abs=1e-3)
    flight.ready()


def _clock(monkeypatch):
    """The toggler's cycle and the switch tags' guards on the sim's clock (speed x the wall clock), as the rehearsal
    sets them: the toggler waits and the timestamps are wall time."""
    from twobunch_deploy import acquire, pvs

    speed = flight.status()["speed"]
    for module, name in ((pvs, "TCAV_ON_S"), (pvs, "TCAV_OFF_S"), (acquire, "ON_GUARD"), (acquire, "OFF_GUARD")):
        monkeypatch.setattr(module, name, getattr(module, name) / speed)
    return speed


def _tcav_log(since: int = 0) -> list:
    path = Path(flight.status()["tcav_log"])
    lines = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    return lines[since:]


def test_tcav_script_switches(machine, monkeypatch):
    """The script toggling (tcav.py "toggling"): its writes published at each switch, so a capture has both taggings,
    which agree on most + and - frames."""
    from twobunch_deploy import acquire

    speed = _clock(monkeypatch)
    flight.ops("tcav", "toggling")
    capture = acquire.capture(24 / speed)                           # two cycles of machine time
    assert capture.switch_tags is not None
    for tag in ("+", "-"):
        read = (capture.readback_tags == tag) & ~capture.readback_drop
        switched = capture.switch_tags == tag
        assert read.sum() > 10 and switched.sum() > 10
        assert (read & switched).sum() >= 0.8 * switched.sum(), (tag, read.sum(), switched.sum())
    assert (capture.switch_tags == "off").sum() > 10


def test_tcav_kernel_toggler(machine, monkeypatch):
    """The script stopped (tcav.py "off"): at rest; the kernel's toggler (actuate) switches the TCAV, each write in the
    sim's TCAV log in the script's order, and a capture meanwhile has + and - frames by both taggings; its stop brings it
    to rest. With the script toggling the toggler refuses, nothing written. A refused klystron call stops it badly;
    rest_tcav() brings it to rest once the klystron answers again."""
    from twobunch_deploy import acquire, actuate, pvs, session

    speed = _clock(monkeypatch)
    flight.ops("tcav", "off")
    time.sleep(0.5)
    assert actuate.tcav_rest()["at rest"]
    n = len(_tcav_log())
    actuate.arm("test", lps=False, tcav=True)
    try:
        with actuate.toggling():
            time.sleep(0.3)
            assert not actuate.tcav_rest()["at rest"]
            capture = acquire.capture(12 / speed)
        assert actuate.tcav_rest()["at rest"] and flight.truth()["tcav"]["state"] == "rest"
        for tag in ("+", "-"):
            assert ((capture.readback_tags == tag) & ~capture.readback_drop).sum() > 5
            assert (capture.switch_tags == tag).sum() > 5
        writes = [(e["what"], e["value"]) for e in _tcav_log(n) if e["by"] == "client"]
        assert writes[:5] == [("klystron", 1), (pvs.TCAV_ENABLE, 1), (pvs.TCAV_PAD_DELAYS[0], -1161),
                              (pvs.TCAV_PAD_DELAYS[1], -682), (pvs.TCAV_PHASE_SETPOINT, 90)]
        assert writes[5:10] == [("klystron", 0), (pvs.TCAV_ENABLE, 0), (pvs.TCAV_PAD_DELAYS[0], 30690),
                                (pvs.TCAV_PAD_DELAYS[1], 31300), (pvs.TCAV_PHASE_SETPOINT, -90)]
        assert writes[-5:] == [(pvs.TCAV_ENABLE, 0), (pvs.TCAV_PAD_DELAYS[0], -1161), (pvs.TCAV_PAD_DELAYS[1], -682),
                               (pvs.TCAV_PHASE_SETPOINT, 90), ("klystron", 0)]      # the script's exit writes
        tcav_lines = [e["state"] for e in map(json.loads, session.local(actuate.state()["ledger"]).read_text().splitlines())
                      if e.get("kind") == "tcav"]
        assert tcav_lines == ["started", "stopped"]

        flight.ops("tcav", "toggling")
        time.sleep(0.3)
        n = len(_tcav_log())
        with pytest.raises(RuntimeError, match="not at rest"):
            actuate.start_toggler()
        assert [e for e in _tcav_log(n) if e["by"] == "client"] == []
        flight.ops("tcav", "off")
        time.sleep(0.3)

        flight.fault("klystron_refused", after=3)
        with pytest.raises(RuntimeError, match="stopped badly"):
            with actuate.toggling():
                time.sleep(3.0)
        with pytest.raises(RuntimeError, match="not at rest: errors"):
            actuate.rest_tcav()
        flight.clear("klystron_refused")
        assert actuate.rest_tcav()["at rest"] and flight.truth()["tcav"]["on_beam"] == 0
    finally:
        actuate.disarm()
        flight.ready()


def test_mover_cams(machine):
    """The movers' cams (bc20.py): at the 12-03/04 setpoints every flag reads 1; a setpoint the cams can't reach, written
    in the GUI, isn't followed (that magnet's pots stay, its flag 0) until a reachable one comes."""
    from twobunch_deploy import actuate, machine as m, pvs
    from sim import bc20

    flight.ops("movers", "2026-12-03")
    time.sleep(0.5)
    try:
        assert actuate.mover_setpoints() == pytest.approx(bc20.AT_1203, abs=1e-9)
        assert [m.get(n) for n in pvs.MOVER_OK.values()] == [1, 1, 1, 1]
        assert [m.get(n) for n in pvs.MOVER_ROLL.values()] == [0, 0, 0, 0]
        pots = {a: m.get(pot) for a, (_, pot) in pvs.MOVER_AXES.items()}
        flight.ops("mover_nudge", {"axis": "S1EL_y", "mm": -0.6})          # (0.6, -1.6): |y| past 1.588 mm
        time.sleep(1.0)
        assert actuate.cam_margin(0.6, -1.6) > 0 and m.get(pvs.MOVER_OK["S1EL"]) == 0
        assert {a: m.get(pot) for a, (_, pot) in pvs.MOVER_AXES.items()} == pots
        flight.ops("mover_nudge", {"axis": "S1EL_y", "mm": 0.3})           # (0.6, -1.3): in reach
        time.sleep(1.0)
        assert m.get(pvs.MOVER_OK["S1EL"]) == 1
        assert m.get(pvs.MOVER_AXES["S1EL_y"][1]) == pytest.approx(pots["S1EL_y"] - 0.3, abs=1e-6)
    finally:
        flight.ops("movers", "inside")
