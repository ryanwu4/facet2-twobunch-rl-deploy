"""The sextupole writes (actuate.move_movers, move_strengths and their undo), on the soft IOC and the stand-in magnet
service (mkb_server.py). They run only where the soft IOC's DAQ data are (conftest.py).

The soft IOC's mover pots follow their setpoints' changes at 1 mm/s, 0.1 mm above them (SIM:MOVERS:FROZEN stops
them, as a GUI not in SERVER mode; so does a setpoint the cams can't reach, as the GUI does); the stand-in magnet
service sets a supply's BDES and its BACT. Each test puts every setpoint back.
"""
import json
import time

import epics
import pytest

from conftest import needs_daq
from twobunch_deploy import actuate, machine, pvs, session

SETPOINTS = [setpoint for setpoint, _ in pvs.MOVER_AXES.values()]
STRENGTH_PVS = [name for bdes, bact, _ in pvs.STRENGTHS.values() for name in (bdes, bact)]
# The movers' setpoints on 12-03/04 (mm), near where Thursday's machine will be
AT_1203 = {"S1EL_x": 0.6, "S1EL_y": -1.0, "S2EL_x": 0.98, "S2EL_y": 0.2, "S2ER_x": 0.64, "S2ER_y": -0.77,
           "S1ER_x": -0.5, "S1ER_y": -0.5}


@pytest.fixture
def sext(replay, knob, tmp_path, monkeypatch):
    """Records under tmp_path, fast waits; the pots caught up with their setpoints. Puts every setpoint back."""
    monkeypatch.setattr(session, "DATA", tmp_path)
    monkeypatch.setattr(actuate, "MOVER_SETTLE_S", 0.0)
    monkeypatch.setattr(actuate, "MOVER_TIMEOUT_S", 3.0)
    monkeypatch.setattr(actuate, "STRENGTH_SETTLE_S", 0.0)
    monkeypatch.setattr(actuate, "UNDO_PAUSE_S", 0.0)
    monkeypatch.setattr(actuate, "POT_OFFSET_MM", {a: 0.1 for a in pvs.MOVER_AXES})     # the soft IOC's pots
    replay("roi")
    epics.caput("SIM:MOVERS:FROZEN", 0, wait=True)
    start = {n: machine.get(n) for n in [*SETPOINTS, *STRENGTH_PVS]}
    time.sleep(1)                                   # pots follow at 1 mm/s, after an earlier test's restore
    yield start
    actuate.disarm()
    epics.caput("SIM:MOVERS:FROZEN", 0, wait=True)
    for name, value in start.items():
        epics.caput(name, value, wait=True)


def put_by_hand(setpoints):
    """Mover setpoints {axis: mm} written as from the GUI, not armed; returns once every pot has followed (1 mm/s)."""
    for a, v in setpoints.items():
        epics.caput(pvs.MOVER_AXES[a][0], v, wait=True)
    end = time.time() + 10
    while time.time() < end and any(abs(machine.get(pot) - machine.get(setpoint) - 0.1) > 1e-6
                                    for setpoint, pot in pvs.MOVER_AXES.values()):
        time.sleep(0.2)


@pytest.fixture
def at_1203(sext):
    """The movers at their 12-03/04 setpoints before the test arms; back at the soft IOC's after it, the pots too (the
    next test arms with the pots' offsets as it finds them)."""
    put_by_hand(AT_1203)
    yield sext
    put_by_hand({a: sext[s] for a, (s, _) in pvs.MOVER_AXES.items()})


def lines(ledger):
    return [json.loads(line) for line in ledger.read_text().splitlines()]


def ledger():
    return session.local(actuate.state()["ledger"])


@needs_daq
def test_arm_sextupoles_only(sext):
    first = actuate.arm("test", movers=True, strengths=True, lps=False)
    assert first["write"] == pvs.SEXT_WRITE and first["start"] == {}
    assert first["start_movers"] == {a: sext[s] for a, (s, _) in pvs.MOVER_AXES.items()}
    assert set(first["start_strengths"]) == set(pvs.STRENGTHS)
    with pytest.raises(RuntimeError, match="not armed for L1"):
        actuate.move_l1(0.1)
    actuate.disarm()
    with pytest.raises(ValueError, match="nothing to arm"):
        actuate.arm("test", lps=False)
    with pytest.raises(ValueError, match="limits take"):
        actuate.arm("test", movers={"step": 0.2, "speed": 1}, lps=False)


@needs_daq
def test_move_and_undo_movers(sext):
    actuate.arm("test", movers={"step": 0.3, "budget": 1.0, "absolute": 2.0}, lps=False)
    s1el_y = pvs.MOVER_AXES["S1EL_y"][0]
    entry = actuate.move_movers({"S1EL_y": 0.2, "S1ER_x": -0.1})
    assert entry["state"] == "done" and entry["arrived"]
    assert abs(machine.get(s1el_y) - (sext[s1el_y] + 0.2)) < 1e-6
    assert abs(machine.get(pvs.MOVER_AXES["S1EL_y"][1]) - (sext[s1el_y] + 0.2 + 0.1)) <= actuate.MOVER_TOL
    assert actuate.state()["net"]["mover"] == {"S1EL_y": 0.2, "S1ER_x": -0.1}
    undone = actuate.undo_all()
    assert len(undone) == 1 and undone[0]["undo"]["write"] == entry["write"]
    for name in SETPOINTS:
        assert abs(machine.get(name) - sext[name]) < 1e-6
    assert actuate.state()["net"]["mover"] == {"S1EL_y": 0.0, "S1ER_x": 0.0}


@needs_daq
def test_mover_limits(sext):
    actuate.arm("test", movers={"absolute": 1.2}, lps=False)        # no y setpoint reaches 2.0: the cams stop at 1.588
    with pytest.raises(ValueError, match="more than one step"):
        actuate.move_movers({"S1EL_x": 0.31})
    with pytest.raises(ValueError, match="R56"):
        actuate.move_movers({"S2EL_x": 0.1, "S2ER_x": 0.1})
    actuate.move_movers({"S2EL_x": 0.1, "S2ER_x": -0.1})             # opposite: allowed
    actuate.move_movers({"S2EL_x": 0.05, "S2ER_x": 0.05}, common=True)  # the coupling pair asks for it
    start = sext[pvs.MOVER_AXES["S2EL_y"][0]]                        # 0.6 mm on the soft IOC
    actuate.move_movers({"S2EL_y": 0.3})
    actuate.move_movers({"S2EL_y": 0.3})                             # to 1.2: at the limit, allowed
    with pytest.raises(ValueError, match="absolute limit"):
        actuate.move_movers({"S2EL_y": 0.3})                         # 1.5 is past it
    assert abs(machine.get(pvs.MOVER_AXES["S2EL_y"][0]) - (start + 0.6)) < 1e-6
    for _ in range(3):
        actuate.move_movers({"S1EL_x": -0.3})
    with pytest.raises(ValueError, match="budget"):
        actuate.move_movers({"S1EL_x": -0.2})                        # net -1.1 past the 1.0 budget
    with pytest.raises(ValueError, match="give some of"):
        actuate.move_movers({"S9_x": 0.1})


def test_cam_margin():
    """The cams' reach at roll 0 (|y| <= L, |x| + |y| <= sqrt(2) L = 2.245 mm), Sergei's 11-20 case, the 12-03/04 S1EL
    setpoint and its calibration corner, and two rolls against his tune_common.cam_reach_margin (evaluated 12-15)."""
    L = pvs.CAM["L"]
    assert actuate.cam_margin(0.0, L) == pytest.approx(0.0, abs=1e-9)                     # cam 1's edge
    assert actuate.cam_margin(2 ** 0.5 * L, 0.0) == pytest.approx(0.0, abs=1e-9)          # cams 2 and 3's
    assert actuate.cam_margin(-1.0, -1.245) == pytest.approx(0.0, abs=1e-4)
    assert actuate.cam_margin(1.16, 1.10) == pytest.approx(0.011, abs=1e-3)               # refused 11-20, past cam 2
    assert actuate.cam_margin(0.6, -1.0) == pytest.approx(-0.4561, abs=1e-4)              # 0.456 mm to spare
    assert actuate.cam_margin(1.1, -1.5) == pytest.approx(0.2510, abs=1e-4)               # its corner at +-0.5 mm
    assert actuate.cam_margin(0.6, -1.0, 2.0) == pytest.approx(-0.283986, abs=1e-6)       # at 2 mrad cam 1 is nearer
    assert actuate.cam_margin(0.9, -1.3) < 0 < actuate.cam_margin(0.9, -1.3, 1.0) == pytest.approx(0.044022, abs=1e-6)


@needs_daq
def test_cam_reach(at_1203):
    """From the 12-03/04 setpoints: S1EL's joint move to near its cams' edge passes, and so does its undo (the same
    points on the way); a target past the edge is refused before anything is written, and so is a target in reach whose
    way isn't (x is written first: (x1, y0))."""
    actuate.arm("test", movers=True, lps=False)
    s1el = [pvs.MOVER_AXES["S1EL_x"][0], pvs.MOVER_AXES["S1EL_y"][0]]
    entry = actuate.move_movers({"S1EL_x": 0.3, "S1EL_y": -0.3})       # to (0.9, -1.3): 0.032 mm of lift to spare
    assert entry["arrived"]
    before = (ledger().read_text(), [machine.get(n) for n in SETPOINTS])
    with pytest.raises(ValueError, match=r"S1EL to \(\+1\.000, -1\.300\) mm at roll \+0\.00 mrad: 0\.039 mm"):
        actuate.move_movers({"S1EL_x": 0.1})
    with pytest.raises(ValueError, match=r"S1EL to \(\+1\.100, -1\.100\) mm by way of \(\+1\.100, -1\.300\)"):
        actuate.move_movers({"S1EL_x": 0.2, "S1EL_y": 0.2})
    assert (ledger().read_text(), [machine.get(n) for n in SETPOINTS]) == before         # nothing written
    assert len(actuate.undo_all()) == 1
    assert [machine.get(n) for n in s1el] == pytest.approx([0.6, -1.0], abs=1e-6)


@needs_daq
def test_gui_refuses_a_setpoint_out_of_reach(sext, monkeypatch):
    """The soft IOC as the GUI, for a setpoint our check let through (switched off here, as if the two disagreed): the
    mover stays, its flag reads 0, and the write ends NotArrived naming the flag; the undo, in reach, moves again."""
    actuate.arm("test", movers=True, lps=False)
    actuate.move_movers({"S2ER_y": 0.3})                             # to (0.8, 1.3)
    monkeypatch.setattr(actuate, "cam_margin", lambda x, y, roll=0.0: -1.0)
    with pytest.raises(actuate.NotArrived, match=pvs.MOVER_OK["S2ER"]):
        actuate.move_movers({"S2ER_y": 0.3})                         # (0.8, 1.6): past cam 1's 1.588
    assert machine.get(pvs.MOVER_OK["S2ER"]) == 0
    assert all(e["arrived"] for e in actuate.undo_all())
    assert machine.get(pvs.MOVER_OK["S2ER"]) == 1


@needs_daq
def test_mover_not_arrived_then_undo(sext):
    actuate.arm("test", movers=True, lps=False)
    epics.caput("SIM:MOVERS:FROZEN", 1, wait=True)                   # the GUI not in SERVER mode
    with pytest.raises(actuate.NotArrived, match="SERVER mode"):
        actuate.move_movers({"S2EL_y": 0.2})
    entry = lines(ledger())[-1]
    assert entry["state"] == "done" and entry["arrived"] is False and actuate.state()["armed"]
    epics.caput("SIM:MOVERS:FROZEN", 0, wait=True)
    actuate.undo_all()
    s2el_y = pvs.MOVER_AXES["S2EL_y"][0]
    assert abs(machine.get(s2el_y) - sext[s2el_y]) < 1e-6


@needs_daq
def test_hand_move_disarms(sext):
    actuate.arm("test", movers=True, lps=False)
    actuate.move_movers({"S1EL_y": 0.1})
    s2er_y = pvs.MOVER_AXES["S2ER_y"][0]
    epics.caput(s2er_y, sext[s2er_y] + 0.05, wait=True)            # someone types in the GUI
    with pytest.raises(RuntimeError, match="moved since our last write.*disarmed"):
        actuate.move_movers({"S1EL_y": 0.1})
    assert not actuate.state()["armed"]


@needs_daq
def test_strengths(sext):
    actuate.arm("test", strengths={"step": 150.0, "budget": 300.0}, lps=False)
    bdes, bact, _ = pvs.STRENGTHS["S2EL"]
    entry = actuate.move_strengths({"S2EL": 100.0})
    assert entry["state"] == "done" and entry["arrived"]
    assert abs(machine.get(bdes) - (sext[bdes] + 100.0)) < 1e-3
    assert machine.get(bact) - sext[bact] == pytest.approx(100.0 - 0.3, abs=1e-3)    # BACT follows the change
    with pytest.raises(ValueError, match="more than one step"):
        actuate.move_strengths({"S1EL": 151.0})
    actuate.move_strengths({"S2EL": 150.0})
    with pytest.raises(ValueError, match="budget"):
        actuate.move_strengths({"S2EL": 100.0})                     # net 350 past the 300 budget
    actuate.undo_all()
    assert abs(machine.get(bdes) - sext[bdes]) < 1e-3


@needs_daq
def test_strength_not_applied_disarms(sext, monkeypatch):
    actuate.arm("test", strengths=True, lps=False)

    def timeout(target):
        raise TimeoutError("no reply")

    monkeypatch.setattr(actuate, "trim_strengths", timeout)
    with pytest.raises(RuntimeError, match="not applied.*disarmed"):
        actuate.move_strengths({"S1ER": -50.0})
    assert not actuate.state()["armed"]
    last = lines(next((session.DATA / session.SHIFT / "logs").glob("ledger_*.jsonl")))[-1]
    assert last["state"] == "not applied" and "no reply" in last["reply"]


@needs_daq
def test_undo_every_kind_newest_first(sext, monkeypatch):
    monkeypatch.setattr(actuate, "QUIET_S", 1.0)
    time.sleep(4)                                   # the replay has ended: the stand-in PREQs are still
    lps_start = {n: machine.get(n) for n in [*pvs.L1_SETPOINTS, *pvs.MULTIKNOB_MOVES]}
    try:
        first = actuate.arm("test", movers=True, strengths=True)
        assert set(first["write"]) == {"L1", "L2", "mover", "strength"}
        actuate.move_l2(0.3)
        actuate.move_movers({"S2ER_y": -0.2})
        actuate.move_strengths({"S1EL": 50.0})
        undone = actuate.undo_all()
        assert [e["kind"] for e in undone] == ["strength", "mover", "L2"]
        for name, value in {**lps_start, **sext}.items():
            if name in (*pvs.L1_SETPOINTS, *pvs.MULTIKNOB_MOVES, *SETPOINTS) or name.endswith("BDES"):
                assert abs(machine.get(name) - value) < 1e-3, name
    finally:
        actuate.disarm()
        for name, value in lps_start.items():
            epics.caput(name, value, wait=True)
