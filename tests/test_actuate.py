"""The write path (actuate.py), on the soft IOC and the stand-in multiknob service (mkb_server.py). They run only
where the soft IOC's DAQ data are (conftest.py).

The soft IOC serves the PREQs as stand-ins that change with every frame it publishes, like the feedback that writes the
real ones, and the subbooster setpoints as constants that the stand-in multiknob moves. Each test restores them.
"""
import datetime
import json
import os
import subprocess
import sys
import time

import epics
import pytest

from conftest import REPO, needs_daq
from twobunch_deploy import actuate, machine, pvs, session

SETPOINTS = [*pvs.L1_SETPOINTS, *pvs.MULTIKNOB_MOVES]


@pytest.fixture
def fresh(replay, knob, tmp_path, monkeypatch):
    """The soft IOC once its replay has ended, so the PREQs are still; records under tmp_path; a 1 s quiet check. Puts
    every setpoint back afterwards."""
    monkeypatch.setattr(session, "DATA", tmp_path)
    monkeypatch.setattr(actuate, "QUIET_S", 1.0)
    replay("roi")
    time.sleep(6)                               # 2 s wait, then 30 frames at 10 Hz, a PREQ update with each
    start = {n: machine.get(n) for n in SETPOINTS}
    yield start
    actuate.disarm()
    for name, value in start.items():
        epics.caput(name, value, wait=True)


BUDGET = {"L1": 1.0, "L2": 1.5}        # the first sessions' budget (11-06), which these tests' counts assume


@pytest.fixture
def armed(fresh):
    first = actuate.arm("test", budget=BUDGET)
    yield fresh, session.local(actuate.state()["ledger"]), first


def lines(ledger):
    return [json.loads(line) for line in ledger.read_text().splitlines()]


def subprocess_python(code, data):
    """Run `code` in a fresh process on the same soft IOC and multiknob stand-in, with records under `data`."""
    setup = (f"from pathlib import Path; from twobunch_deploy import actuate, session; "
             f"session.DATA = Path({str(data)!r}); actuate.QUIET_S = 1.0; ")
    return subprocess.run([sys.executable, "-c", setup + code], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(REPO)})


@needs_daq
def test_arm_refused_while_preq_moves(replay, knob, tmp_path, monkeypatch):
    monkeypatch.setattr(session, "DATA", tmp_path)
    monkeypatch.setattr(actuate, "QUIET_S", 1.0)
    replay("roi")                               # publishing: the stand-in PREQs change at 10 Hz
    time.sleep(2.5)
    with pytest.raises(RuntimeError, match="feedback is on"):
        actuate.arm("test")
    assert not actuate.lock_path().exists() and actuate.state() == {"armed": False, "lock": None}


@needs_daq
def test_moves(armed):
    start, ledger, first = armed
    assert first["start"] == start and first["armed"] == "test" and first["write"] == {k: {"step": pvs.WRITE[k]["step"], "budget": BUDGET[k]} for k in pvs.WRITE}
    assert json.loads(actuate.lock_path().read_text())["ledger"] == session.relative(ledger)    # relative to DATA
    assert ledger.parent == session.DATA / session.SHIFT / "logs"
    l1 = actuate.move_l1(0.1)
    l2 = actuate.move_l2(0.3)
    now = {n: machine.get(n) for n in SETPOINTS}
    for name in pvs.L1_SETPOINTS:
        assert abs(now[name] - (start[name] + 0.1)) < 1e-6
    for name in pvs.MULTIKNOB_MOVES:
        assert abs(now[name] - (start[name] + 0.3)) < 1e-6
    written = lines(ledger)[1:]
    assert [(e["write"], e["kind"], e["state"]) for e in written] == [
        (1, "L1", "pending"), (1, "L1", "done"), (2, "L2", "pending"), (2, "L2", "done")]
    assert l1 == written[1] and l2 == written[3] and l2["reply"].endswith("0.3")
    assert l1["before"] == {n: start[n] for n in pvs.L1_SETPOINTS} and l1["undo"] is None
    assert actuate.state()["net"] == {"L1": 0.1, "L2": 0.3} and actuate.state()["pending"] == []


@needs_daq
def test_a_read_that_times_out_is_tried_again(armed, monkeypatch):
    """A setpoint read behind a write that doesn't answer once or twice (12-15 rehearsal: the write stayed pending and
    every undo refused): tried again, the write done, its undo too. Three times: the timeout, the write pending."""
    start, ledger, _ = armed
    real, silent = machine.get, []

    def get(name, as_string=False):
        if silent and name == pvs.MULTIKNOB_MOVES[0]:
            silent.pop()
            raise TimeoutError(f"no answer from {name}")
        return real(name, as_string=as_string)

    monkeypatch.setattr(machine, "get", get)
    real_turn = actuate.turn_knob
    monkeypatch.setattr(actuate, "turn_knob", lambda delta: (real_turn(delta), silent.extend([1, 1]))[0])
    assert actuate.move_l2(0.3)["state"] == "done" and not silent
    assert [e["state"] for e in actuate.undo_all()] == ["done"] and actuate.state()["pending"] == []
    monkeypatch.setattr(actuate, "turn_knob", lambda delta: (real_turn(delta), silent.extend([1, 1, 1]))[0])
    with pytest.raises(TimeoutError, match="no answer"):
        actuate.move_l2(0.3)
    assert lines(ledger)[-1]["state"] == "pending"


@needs_daq
def test_session_settings(fresh):
    """arm() takes the session's budget and step setting: the largest write is the 1x step times the setting, the net
    move stays within the budget, and both are in the ledger's first line. A setting outside pvs.STEP_SCALE, or an
    unknown kind, is refused. A session armed smaller can't undo a larger one's writes, and says how large to arm."""
    with pytest.raises(ValueError, match="outside"):
        actuate.arm("test", step_scale={"L2": 1.6})
    with pytest.raises(ValueError, match="kinds"):
        actuate.arm("test", budget={"l1": 1.0})
    first = actuate.arm("test", budget={"L1": 0.5}, step_scale={"L2": 1.5})
    assert first["write"] == {"L1": {"step": 0.25, "budget": 0.5},
                              "L2": {"step": pytest.approx(0.45), "budget": pvs.WRITE["L2"]["budget"]}}
    assert first["step_scale"] == {"L1": 1.0, "L2": 1.5} and actuate.state()["write"] == first["write"]
    actuate.move_l2(0.45)
    with pytest.raises(ValueError, match="one step"):
        actuate.move_l2(0.46)
    actuate.move_l1(0.25)
    actuate.move_l1(0.25)
    with pytest.raises(ValueError, match="budget"):
        actuate.move_l1(0.01)
    ledger = session.local(actuate.state()["ledger"])
    actuate._session = None                     # the session dies; a new one at the default limits takes over
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    actuate.lock_path().write_text(json.dumps({**json.loads(actuate.lock_path().read_text()), "pid": dead.pid}))
    actuate.arm("undo")
    with pytest.raises(ValueError, match="arm with at least its limits"):
        actuate.undo_all(ledger)                # the two L1 writes reversed, then L2's 0.45 is over 0.3
    actuate.disarm()
    actuate.arm("undo", step_scale={"L2": 1.5})
    assert len(actuate.undo_all(ledger)) == 1


@needs_daq
def test_refusals(armed, monkeypatch):
    start, ledger, _ = armed
    with pytest.raises(ValueError, match="one step"):
        actuate.move_l1(0.26)
    with pytest.raises(ValueError, match="one step"):
        actuate.move_l2(-0.31)
    for _ in range(4):
        actuate.move_l1(-0.25)                  # the budget: 1.0 deg
    with pytest.raises(ValueError, match="budget"):
        actuate.move_l1(-0.01)
    actuate.move_l1(0.25)                       # back towards the start is within it
    assert actuate.state()["net"]["L1"] == -0.75
    actuate.disarm()
    with pytest.raises(RuntimeError, match="not armed"):
        actuate.move_l1(0.1)
    assert sum(e["state"] == "done" for e in lines(ledger)[1:]) == 5           # nothing written by the refusals


@needs_daq
def test_moved_elsewhere(armed):
    """A setpoint changed since this session's last write (a feedback back on, or ops): the next move refuses and
    disarms, and undo_all() won't undo that write."""
    start, ledger, _ = armed
    actuate.move_l1(0.1)
    epics.caput(pvs.L1_SETPOINTS[0], start[pvs.L1_SETPOINTS[0]] + 0.15, wait=True)
    with pytest.raises(RuntimeError, match="something else moved"):
        actuate.move_l1(0.1)
    assert actuate.state()["armed"] is False
    actuate.arm("test")
    with pytest.raises(RuntimeError, match="can't be undone"):
        actuate.undo_all(ledger)


@needs_daq
@pytest.mark.parametrize("fault", ["unknown knob", "no service"])
def test_knob_fails(armed, monkeypatch, fault):
    """The multiknob call fails (a refusal, or a timeout): the setpoints didn't move, so the write is "not applied", and
    it disarms."""
    start, ledger, _ = armed
    if fault == "unknown knob":
        monkeypatch.setattr(pvs, "MULTIKNOB", "nothing")
    else:
        monkeypatch.setattr(pvs, "MULTIKNOB_SERVICE", "NO:SERVICE")
        monkeypatch.setattr(actuate, "KNOB_TIMEOUT_S", 0.5)
    monkeypatch.setattr(actuate, "KNOB_SETTLE_S", 0.5)
    with pytest.raises(RuntimeError, match="not applied"):
        actuate.move_l2(0.3)
    assert lines(ledger)[-1]["state"] == "not applied" and actuate.state()["armed"] is False
    assert {n: machine.get(n) for n in pvs.MULTIKNOB_MOVES} == {n: start[n] for n in pvs.MULTIKNOB_MOVES}


@needs_daq
def test_lock(armed, tmp_path):
    """While this process is armed, another can't arm; once it is gone, its lock can be taken over."""
    result = subprocess_python("actuate.arm('other')", tmp_path)
    assert result.returncode != 0 and "armed by test" in result.stderr


@needs_daq
def test_undo_all_from_a_fresh_process(armed, tmp_path):
    """The session dies after three writes: a fresh process takes over its lock and undoes them, newest first; a second
    undo_all() finds nothing left to do."""
    start, ledger, _ = armed
    actuate.move_l1(0.25)
    actuate.move_l1(0.25)
    actuate.move_l2(-0.3)
    actuate._session = None                     # this process forgets it was armed, as if it had died
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    held = json.loads(actuate.lock_path().read_text())
    actuate.lock_path().write_text(json.dumps({**held, "pid": dead.pid}))
    result = subprocess_python(f"actuate.arm('undo'); print(len(actuate.undo_all({str(ledger)!r}))); "
                               f"print(len(actuate.undo_all({str(ledger)!r}))); actuate.disarm()", tmp_path)
    assert result.returncode == 0, result.stderr
    assert "taking over the lock test left" in result.stdout and result.stdout.split()[-2:] == ["3", "0"]
    now = {n: machine.get(n) for n in SETPOINTS}
    assert all(abs(now[n] - start[n]) < 1e-6 for n in SETPOINTS)
    [undo_ledger] = [p for p in ledger.parent.glob("ledger_*.jsonl") if p != ledger]
    undone = [e for e in lines(undo_ledger)[1:] if e["state"] == "done"]
    assert [(e["kind"], e["delta"], e["undo"]["write"]) for e in undone] == [("L2", 0.3, 3), ("L1", -0.25, 2),
                                                                            ("L1", -0.25, 1)]
    sent = [datetime.datetime.fromisoformat(e["time"]) for e in lines(undo_ledger)[1:] if e["state"] == "pending"]
    assert all((b - a).total_seconds() >= actuate.UNDO_PAUSE_S for a, b in zip(sent, sent[1:]))      # paced


@needs_daq
def test_one_multiknob_connection_per_session(armed, monkeypatch):
    """The session's multiknob turns share one PVAccess connection, opened on the first and closed by disarm()."""
    assert actuate._session["knob"] is None
    actuate.move_l2(0.3)
    knob = actuate._session["knob"]
    actuate.move_l2(-0.3)
    assert actuate._session["knob"] is knob
    closed, close = [], knob.close
    monkeypatch.setattr(knob, "close", lambda: (closed.append(True), close()))
    actuate.disarm()
    assert closed == [True]


@needs_daq
def test_staircase(armed, monkeypatch):
    """The write session's staircase on L1 with a 0.5 deg budget: two steps up, the third refused, two back down."""
    start, ledger, _ = armed
    actuate.disarm()
    actuate.arm("test", budget={"L1": 0.5})
    summary = session.staircase("L1", 0.25, 2, hold_s=0.5)
    assert "budget" in summary["refused"]
    assert [m["delta"] for m in summary["moves"]] == [0.25, 0.25, -0.25, -0.25]
    for m in summary["moves"]:
        name = pvs.L1_SETPOINTS[0]
        assert abs(m["hold_after"][name] - m["hold_before"][name] - m["delta"]) < 1e-6
    now = {n: machine.get(n) for n in pvs.L1_SETPOINTS}
    assert all(abs(now[n] - start[n]) < 1e-6 for n in now)
    [record] = session.DATA.glob("*/tests/staircase_L1_*.json")
    assert json.loads(record.read_text()) == json.loads(json.dumps(summary))
    assert record.with_suffix(".npz").exists()


@needs_daq
def test_external_l1_arms_while_preq_moves(replay, knob, tmp_path, monkeypatch):
    """arm(external=["L1"]) (12-01): the PREQ feedback check is skipped, so it arms while the PREQs update."""
    monkeypatch.setattr(session, "DATA", tmp_path)
    replay("roi")                               # publishing: the stand-in PREQs change at 10 Hz
    time.sleep(2.5)
    first = actuate.arm("test", external=["L1"])
    assert first["external"] == ["L1"] and actuate.state()["external"] == ["L1"]
    actuate.disarm()
    with pytest.raises(ValueError, match="external take the kinds"):
        actuate.arm("test", external=["L3"])


@needs_daq
def test_external_l1_moves_logged_and_kept(fresh):
    """With L1 external, ops' PREQ change between our writes is logged as an external line (no write number) and the
    next move goes on from it; the budget counts only our moves; undo_all reverses only ours, so ops' change stays."""
    start = fresh
    actuate.arm("test", external=["L1"])
    actuate.move_l1(0.1)
    for name in pvs.L1_SETPOINTS:                # ops detune L1 by 0.2 deg
        epics.caput(name, machine.get(name) + 0.2, wait=True)
    assert actuate.external_moves()["L1"] == pytest.approx(0.2, abs=1e-6)
    actuate.move_l1(0.1)
    ledger = session.local(actuate.state()["ledger"])
    external = [e for e in lines(ledger)[1:] if e["state"] == "external"]
    assert len(external) == 1 and external[0]["write"] is None and external[0]["kind"] == "L1"
    for name in pvs.L1_SETPOINTS:
        assert machine.get(name) == pytest.approx(start[name] + 0.4, abs=1e-6)
    assert actuate.state()["net"]["L1"] == pytest.approx(0.2) and actuate.external_moves()["L1"] == pytest.approx(0)
    assert [e["state"] for e in actuate.undo_all()] == ["done", "done"]
    for name in pvs.L1_SETPOINTS:
        assert machine.get(name) == pytest.approx(start[name] + 0.2, abs=1e-6)
    assert actuate.state()["net"]["L1"] == pytest.approx(0.0, abs=1e-9)


def test_reversed_across_layouts(tmp_path, monkeypatch):
    """A write counts as reversed whether the undo line names its ledger relative to DATA (12-06 on, from a shift's
    logs/) or by the absolute path a day folder's ledger recorded before 12-06; and with DATA reached through a
    symlink."""
    monkeypatch.setattr(session, "DATA", tmp_path)
    undone = tmp_path / "2026-12-03_V2" / "ledger_100000.jsonl"
    old = tmp_path / "2026-12-03_V2" / "ledger_110000.jsonl"
    new = tmp_path / "2027-01-10_mbrl" / "logs" / "ledger_20270110_090000.jsonl"
    new.parent.mkdir(parents=True)
    undone.parent.mkdir()
    undone.write_text("{}\n")
    old.write_text("{}\n" + json.dumps({"state": "done", "undo": {"ledger": str(undone), "write": 1}}) + "\n")
    new.write_text("{}\n" + json.dumps({"state": "done", "undo": {"ledger": "2026-12-03_V2/ledger_100000.jsonl",
                                                                   "write": 2}}) + "\n"
                   + json.dumps({"state": "done", "undo": None}) + "\n")
    assert actuate._reversed(undone.resolve()) == {1, 2}
    shifted = new.parent / "ledger_20270110_080000.jsonl"                    # a shift's ledger, undone from the same shift
    shifted.write_text("{}\n")
    with open(new, "a") as f:
        print(json.dumps({"state": "done", "undo": {"ledger": session.relative(shifted), "write": 3}}), file=f)
    link = tmp_path.parent / f"{tmp_path.name}_link"
    link.symlink_to(tmp_path)
    monkeypatch.setattr(session, "DATA", link)
    assert actuate._reversed(shifted.resolve()) == {3} and actuate._reversed(undone.resolve()) == {1, 2}


def test_sure_interrupt():
    """A Ctrl-C dropped inside the block (as pyepics's PV.__del__ drops it) is raised at the block's end; one that
    surfaced is raised as it was; nothing pressed, nothing raised; the handler is put back."""
    import signal

    handler = signal.getsignal(signal.SIGINT)
    after = []
    with pytest.raises(KeyboardInterrupt, match="dropped"):
        with actuate.sure_interrupt():
            try:
                os.kill(os.getpid(), signal.SIGINT)
                time.sleep(1)
            except KeyboardInterrupt:
                pass
            after.append("the block went on")
    assert after and signal.getsignal(signal.SIGINT) is handler
    with pytest.raises(KeyboardInterrupt) as raised:
        with actuate.sure_interrupt():
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(1)
    assert "dropped" not in str(raised.value) and signal.getsignal(signal.SIGINT) is handler
    with actuate.sure_interrupt(), actuate.held_interrupt():
        pass


def test_a_read_never_drops_a_ctrl_c(monkeypatch):
    """machine.get(): a Ctrl-C that lands while the PV object is deleted, where pyepics drops it, is raised by the
    read; inside a held write it is held to the write's end, and the read returns."""
    import signal

    class PV:           # pyepics's, with a Ctrl-C landing in its __del__
        def __init__(self, name, auto_monitor):
            pass

        def get(self, timeout, as_string):
            return 1.0

        def disconnect(self):
            pass

        def __del__(self):
            try:
                os.kill(os.getpid(), signal.SIGINT)
                time.sleep(1)
            except:     # noqa: E722 (as pyepics)
                pass

    monkeypatch.setattr(machine.epics, "PV", PV)
    handler = signal.getsignal(signal.SIGINT)
    with pytest.raises(KeyboardInterrupt, match="dropped"):
        machine.get(pvs.TCAV_AMPLITUDE)
    assert signal.getsignal(signal.SIGINT) is handler
    read = []
    with pytest.raises(KeyboardInterrupt, match="held"):
        with actuate.held_interrupt():
            read.append(machine.get(pvs.TCAV_AMPLITUDE))
    assert read == [1.0] and signal.getsignal(signal.SIGINT) is handler
