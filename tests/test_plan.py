"""plan.py, the crew's trials (12-01): a block of return trials, a stop that undoes and disarms, and holds and watches;
with stand-in readings (session.step replaced) and the writes on the soft IOC and the stand-in multiknob service."""
import itertools
import json
import types

import numpy as np
import pytest

from conftest import needs_daq
from test_actuate import armed, fresh, lines  # noqa: F401 (fixtures)
from test_advise import clean, fake, feed  # noqa: F401 (clean: autouse)
from twobunch_deploy import actuate, advise, es, machine, plan, pvs, session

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
    """Three unreadable steps in a trial (the beam alert): the plan undoes the session's writes, disarms and raises."""
    start, _, _ = armed
    feed(monkeypatch, *[fake(150.0) for _ in range(4)], *[fake(valid=False) for _ in range(3)])
    with pytest.raises(RuntimeError, match="plan stopped: the beam alert.*undone, back to the arm point; disarmed"):
        plan.block(None, 1100.0, seed=1)
    assert not actuate.state()["armed"] and advise.state() == {"episode": None}
    for name in SETPOINTS:
        assert machine.get(name) == pytest.approx(start[name], abs=1e-6)


@needs_daq
def test_block_needs_the_arm_point(armed, monkeypatch):     # noqa: F811
    actuate.move_l1(0.1)
    with pytest.raises(RuntimeError, match="at its arm point"):
        plan.block(None, 1100.0)
    with pytest.raises(RuntimeError, match="runs disarmed"):            # watch() never writes
        plan.watch(None, 1100.0)


@needs_daq
def test_budget_used_up_is_a_result(armed, monkeypatch):     # noqa: F811
    """A trial that ends with the budget used up on both controls is a result: the block goes on to the next
    controller, each undone back to the arm point (12-02)."""
    start, _, _ = armed
    feed(monkeypatch, *[fake(150.0 + i % 3) for i in range(3 + len(plan.CONTROLLERS))])
    monkeypatch.setattr(advise, "run", lambda *args, **kw: plan.BUDGET_USED)
    trials = plan.block(None, 1100.0, seed=3)
    assert [t["stop"] for t in trials] == [plan.BUDGET_USED] * len(plan.CONTROLLERS)
    for name in SETPOINTS:
        assert machine.get(name) == pytest.approx(start[name], abs=1e-6)


def test_a_hold_waits_for_its_beam(monkeypatch):
    """A hold or a watch waits for a valid reading to start for as long as it would run (12-02): more unreadable
    steps than RETRIES + 1 within its minutes are waited out; a block's start gives up after RETRIES + 1."""
    monkeypatch.setattr(plan, "RETRIES", 1)
    clock = itertools.count(0.0, 5.0)                    # plan's clock, 5 s a call: four steps fit in the minute
    monkeypatch.setattr(plan, "time", types.SimpleNamespace(time=lambda: next(clock)))
    feed(monkeypatch, *[fake(valid=False) for _ in range(4)], fake(150.0))
    plan._valid_step(None, 1100.0, 15, "+", minutes=1)
    assert advise._readings[-1]["values"] is not None and len(advise._readings) == 5
    feed(monkeypatch, *[fake(valid=False) for _ in range(3)])
    with pytest.raises(RuntimeError, match="2 invalid readings in a row before the trial"):
        plan._valid_step(None, 1100.0, 15, "+")


def test_watch_and_hold(monkeypatch):
    """watch() runs disarmed for its minutes and logs a "watch" line; hold() refuses unarmed (12-02: a hold after a
    plan's stop, not re-armed, would otherwise run as watches). A step with no frames before it is retried. An ES
    watch's or hold's episode records the dither not decaying (decay_rate 1); es.SETTINGS is left as it was."""
    feed(monkeypatch, *[fake(150.0 + i % 3) for i in range(3)], session.NoFrames("no frame in 15 s"),
         *[fake(150.0 + i % 3) for i in range(10)])
    for _ in range(3):
        advise.step(None, 1100.0)
    advise.record_goal("A")
    with pytest.raises(RuntimeError, match="needs an armed session"):
        plan.hold(None, 1100.0, "A", "es", minutes=0)
    line = plan.watch(None, 1100.0, "A", "es", minutes=0)
    assert line["trial"] == "watch" and line["stop"] == "the time limit" and line["controller"] == "es"
    first = json.loads(open(line["episode_log"]).readline())
    assert first["es"]["settings"]["decay_rate"] == 1.0 and es.SETTINGS["decay_rate"] == 0.98
    clock = itertools.count(0.0, 10.0)                   # 10 s a call: a few steps fit in the minute
    monkeypatch.setattr(advise.time, "time", lambda: next(clock))
    n = len(advise._readings)
    assert plan.watch(None, 1100.0, "A", "mbrl", minutes=1)["stop"] == "the time limit"
    assert 2 <= len(advise._readings) - n <= 5
