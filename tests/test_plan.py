"""plan.py, the crew's trials (12-01): a block of return trials, a stop that undoes and disarms, and holds and watches;
with stand-in readings (session.step replaced) and the writes on the soft IOC and the stand-in multiknob service."""
import itertools
import json

import numpy as np
import pytest

from conftest import needs_daq
from test_actuate import armed, fresh, lines  # noqa: F401 (fixtures)
from test_advise import clean, fake, feed  # noqa: F401 (clean: autouse)
from twobunch_deploy import actuate, advise, es, machine, plan, pvs

SETPOINTS = [*pvs.L1_SETPOINTS, *pvs.MULTIKNOB_MOVES]


@pytest.fixture(autouse=True)
def short(monkeypatch):
    monkeypatch.setattr(plan, "PROPOSALS", 3)
    monkeypatch.setattr(plan, "_log_path", None)


@needs_daq
def test_block(armed, monkeypatch):     # noqa: F811
    """A goal from three fresh steps; one detune (inside DETUNE, the same for every controller), the controllers in
    shuffled order, each run for its proposals and undone; the setpoints end where they began; one plan-log line a
    trial."""
    start, ledger, _ = armed
    n = len(plan.CONTROLLERS)
    feed(monkeypatch, *[fake(150.0 + i % 3) for i in range(3 + n * (1 + plan.PROPOSALS))])
    trials = plan.block(None, 1100.0, seed=7)
    assert [t["stop"] for t in trials] == ["the end of the schedule"] * n
    assert sorted(t["controller"] for t in trials) == sorted(plan.CONTROLLERS)
    detune = trials[0]["detune"]
    assert all(t["detune"] == detune for t in trials)
    for kind, (lo, hi) in plan.DETUNE.items():
        assert lo <= abs(detune[kind]) <= hi
    assert (abs(detune["L1"]) - 0.25) / 0.25 == pytest.approx((abs(detune["L2"]) - 0.375) / 0.375)
    manual = [w for w in lines(ledger)[1:] if w["state"] == "done" and "proposal" not in w and w["undo"] is None]
    for kind in ("L1", "L2"):
        moves = [w["delta"] for w in manual if w["kind"] == kind]
        assert len(moves) == n * int(np.ceil(abs(detune[kind]) / pvs.WRITE[kind]["step"]))
        assert sum(moves) == pytest.approx(n * detune[kind])
    for name in SETPOINTS:
        assert machine.get(name) == pytest.approx(start[name], abs=1e-6)
    assert all(abs(n) < 1e-6 for n in actuate.state()["net"].values())
    logged = [json.loads(line) for line in plan._log_path.read_text().splitlines()]
    assert logged == trials and all(t["order"] == trials[0]["order"] for t in trials)


@needs_daq
def test_block_stop_undoes_and_disarms(armed, monkeypatch):     # noqa: F811
    """Three unreadable steps in a trial (the R3 alert): the plan undoes the session's writes, disarms and raises."""
    start, _, _ = armed
    feed(monkeypatch, *[fake(150.0) for _ in range(4)], *[fake(valid=False) for _ in range(3)])
    with pytest.raises(RuntimeError, match="plan stopped: the R3 alert.*undone, back to the arm point; disarmed"):
        plan.block(None, 1100.0, seed=1)
    assert not actuate.state()["armed"] and advise.state() == {"episode": None}
    for name in SETPOINTS:
        assert machine.get(name) == pytest.approx(start[name], abs=1e-6)


@needs_daq
def test_block_needs_the_arm_point(armed, monkeypatch):     # noqa: F811
    actuate.move_l1(0.1)
    with pytest.raises(RuntimeError, match="at its arm point"):
        plan.block(None, 1100.0)


def test_watch_and_hold(monkeypatch):
    """Unarmed, hold() is the watch: it runs for its minutes and logs a "watch" line. An ES hold's episode records the
    dither not decaying (decay_rate 1); es.SETTINGS is left as it was."""
    feed(monkeypatch, *[fake(150.0 + i % 3) for i in range(10)])
    for _ in range(3):
        advise.step(None, 1100.0)
    advise.record_goal("A")
    line = plan.hold(None, 1100.0, "A", "es", minutes=0)
    assert line["trial"] == "watch" and line["stop"] == "the time limit" and line["controller"] == "es"
    first = json.loads(open(line["episode_log"]).readline())
    assert first["es"]["settings"]["decay_rate"] == 1.0 and es.SETTINGS["decay_rate"] == 0.98
    clock = itertools.count(0.0, 10.0)                   # 10 s a call: a few steps fit in the minute
    monkeypatch.setattr(advise.time, "time", lambda: next(clock))
    n = len(advise._readings)
    assert plan.hold(None, 1100.0, "A", "mbrl", minutes=1)["stop"] == "the time limit"
    assert 2 <= len(advise._readings) - n <= 5
