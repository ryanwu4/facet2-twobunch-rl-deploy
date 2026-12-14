"""The sextupole writes (actuate.move_movers, move_strengths and their undo), on the soft IOC and the stand-in magnet
service (mkb_server.py). They run only where the soft IOC's DAQ data are (conftest.py).

The soft IOC's mover pots follow their setpoints' changes at 1 mm/s, 0.1 mm above them (SIM:MOVERS:FROZEN stops
them, as a GUI not in SERVER mode); the stand-in magnet service sets a supply's BDES and its BACT. Each test puts every setpoint back.
"""
import json
import time

import epics
import pytest

from conftest import needs_daq
from twobunch_deploy import actuate, machine, pvs, session

SETPOINTS = [setpoint for setpoint, _ in pvs.MOVER_AXES.values()]
STRENGTH_PVS = [name for bdes, bact, _ in pvs.STRENGTHS.values() for name in (bdes, bact)]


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
    actuate.arm("test", movers=True, lps=False)
    with pytest.raises(ValueError, match="more than one step"):
        actuate.move_movers({"S1EL_x": 0.31})
    with pytest.raises(ValueError, match="R56"):
        actuate.move_movers({"S2EL_x": 0.1, "S2ER_x": 0.1})
    actuate.move_movers({"S2EL_x": 0.1, "S2ER_x": -0.1})             # opposite: allowed
    actuate.move_movers({"S2EL_x": 0.05, "S2ER_x": 0.05}, common=True)  # the coupling pair asks for it
    start = sext[pvs.MOVER_AXES["S1ER_y"][0]]                        # 1.4 mm on the soft IOC
    actuate.move_movers({"S1ER_y": 0.3})
    actuate.move_movers({"S1ER_y": 0.3})                             # to 2.0: at the limit, allowed
    with pytest.raises(ValueError, match="absolute limit"):
        actuate.move_movers({"S1ER_y": 0.3})                         # 2.3 is past it
    assert abs(machine.get(pvs.MOVER_AXES["S1ER_y"][0]) - (start + 0.6)) < 1e-6
    for _ in range(3):
        actuate.move_movers({"S1EL_x": -0.3})
    with pytest.raises(ValueError, match="budget"):
        actuate.move_movers({"S1EL_x": -0.2})                        # net -1.1 past the 1.0 budget
    with pytest.raises(ValueError, match="give some of"):
        actuate.move_movers({"S9_x": 0.1})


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
