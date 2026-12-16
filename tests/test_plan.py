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
def test_slew(armed, monkeypatch):     # noqa: F811
    """Goal A where the beam is, goal B at the opposite-sign detune (recorded, then undone); each controller from A
    through A, B, A, B in shuffled order, undone after; the episode's goal changes at the schedule's switches."""
    start, ledger, _ = armed
    monkeypatch.setattr(plan, "SLEW_PROPOSALS", 2)
    n = len(plan.CONTROLLERS)
    feed(monkeypatch, *[fake(150.0 + i % 3) for i in range(6 + n * (1 + 4 * plan.SLEW_PROPOSALS))])
    trials = plan.slew(None, 1100.0, seed=3)
    assert [t["stop"] for t in trials] == ["the end of the schedule"] * n
    assert sorted(t["controller"] for t in trials) == sorted(plan.CONTROLLERS)
    detune = trials[0]["detune"]
    assert detune == plan.SLEW_DETUNE and detune["L1"] > 0 > detune["L2"]      # L1 up, L2 down: the spacing grows
    assert [tuple(g) for g in trials[0]["schedule"]] == [("A", 2), ("B", 2), ("A", 2), ("B", 2)]
    assert set(advise._goals()) >= {"A", "B"}
    assert es.SETTINGS["decay_rate"] == 0.98                    # ES ran without decay, the setting put back
    feed(monkeypatch, *[fake(150.0 + i % 3) for i in range(n * (1 + 4 * plan.SLEW_PROPOSALS))])
    goals = dict(advise._goals())
    again = plan.slew(None, 1100.0, seed=4, record=False)       # a second block: the goals as recorded, not again
    assert advise._goals() == goals and len(again) == n and again[0]["detune"] is None
    feed(monkeypatch, *[fake(150.0 + i % 3) for i in range(6)])
    with pytest.raises(RuntimeError, match="no length slew"):   # goals of one length (the fake readings): refused
        plan.slew(None, 1100.0, goals=("C", "D"), detune={"L1": 0.5, "L2": 0.6}, min_length_um=6.0)
    assert all(abs(v) < 1e-6 for v in actuate.state()["net"].values())      # the detune undone before the refusal
    feed(monkeypatch, *[fake(150.0 + i % 3) for i in range(6)])
    written = len(lines(ledger))
    with pytest.raises(RuntimeError, match="no length slew"):   # goal C at 40 um, under 50: goal D the other way
        plan.slew(None, 1100.0, goals=("C", "D"), detune={"L1": 0.5, "L2": 0.6}, min_length_um=6.0,
                  reverse_below_um=50.0)
    moved = [w for w in lines(ledger)[written:] if w["state"] == "done" and w["undo"] is None]
    assert {w["kind"] for w in moved} == {"L1", "L2"} and all(w["delta"] < 0 for w in moved)
    advise._save_goals({**advise._goals(), "E": {**advise._goals()["B"], "bunch_spacing": 72e-6}})
    with pytest.raises(RuntimeError, match="outside the policy's trained"):     # a goal where the bunches cross
        plan.slew(None, 1100.0, goals=("A", "E"), record=False)
    for t in trials:
        log = [json.loads(line) for line in session.local(t["episode_log"]).read_text().splitlines()]
        assert log[0]["goal"] == "A" and [e["goal_change"] for e in log if "goal_change" in e] == ["B", "A", "B"]
    feed(monkeypatch, *[fake(150.0 + i % 3) for i in range(2 * (1 + 4 * plan.SLEW_PROPOSALS))])
    both = plan.slew(None, 1100.0, seed=5, record=False, controllers=("mbrl", "mbrl:lpsc_plain_s0"))    # Ryan 12-15
    used = {t["controller"]: json.loads(session.local(t["episode_log"]).read_text().splitlines()[0]) for t in both}
    assert {c: h["policy"] for c, h in used.items()} == {"mbrl": "nf_screen_full_s0",
                                                         "mbrl:lpsc_plain_s0": "lpsc_plain_s0"}
    assert all(h["controller"] == "mbrl" for h in used.values()) and advise.POLICY == "nf_screen_full_s0"
    with pytest.raises(ValueError, match="not in one block"):   # a witness-length policy in a drive-length block
        plan.slew(None, 1100.0, record=False, controllers=("mbrl", "mbrl:lpsw_witness_s1"))
    assert advise.POLICY == "nf_screen_full_s0"
    run = advise.run
    monkeypatch.setattr(advise, "run", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    for controllers, policy in ((("mbrl:lpsc_plain_s0",), "lpsc_plain_s0"), (("mbrl",), "nf_screen_full_s0")):
        feed(monkeypatch, fake(150.0))
        with pytest.raises(KeyboardInterrupt):                  # Ctrl-C inside a trial: itself, the episode left open
            plan.slew(None, 1100.0, record=False, controllers=controllers)      # with the policy it runs on
        assert advise.POLICY == policy and advise.state()["episode"] is not None
        advise.end_episode()
        advise.use_policy("nf_screen_full_s0")
    monkeypatch.setattr(advise, "run", run)
    with advise.policy_for("lpsw_witness_s1"):                  # one block with another policy (the console's
        assert advise.POLICY == "lpsw_witness_s1"               # witness-length slew)
    assert advise.POLICY == "nf_screen_full_s0"
    for name in SETPOINTS:
        assert machine.get(name) == pytest.approx(start[name], abs=1e-6)
    assert all(abs(n) < 1e-6 for n in actuate.state()["net"].values())


@needs_daq
def test_slew_with_the_sextupoles_armed_too(fresh, monkeypatch):     # noqa: F811
    """One kernel, one arm for everything (Ryan 12-14): a mover moved before the slews stays where it is (the trials
    undo L1 and L2 only), and the monitor's status line reads the mixed ledger."""
    from test_actuate import BUDGET
    from twobunch_deploy import monitor
    monkeypatch.setattr(actuate, "MOVER_SETTLE_S", 0.0)
    monkeypatch.setattr(plan, "SLEW_PROPOSALS", 1)
    actuate.arm("test", budget=BUDGET, movers=True, strengths=True)
    actuate.move_movers({"S2EL_y": 0.1})
    n = len(plan.CONTROLLERS)
    feed(monkeypatch, *[fake(150.0 + i % 3) for i in range(6 + n * (1 + 4 * plan.SLEW_PROPOSALS))])
    plan.slew(None, 1100.0, seed=5)
    net = actuate.state()["net"]
    assert abs(net["L1"]) < 1e-6 and abs(net["L2"]) < 1e-6 and net["mover"] == {"S2EL_y": pytest.approx(0.1)}
    assert "mover +0.10/1" in monitor.status()
    actuate.undo_all()
    assert abs(actuate.state()["net"]["mover"]["S2EL_y"]) < 1e-9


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


@needs_daq
def test_block_waits_out_drops(armed, monkeypatch):     # noqa: F811
    """Readings held for a drop in the drive fraction (12-03) are retried in a trial like acquisition holds: more than
    ALERT_HOLDS of them in a row don't stop the block."""
    n = len(plan.CONTROLLERS)
    feed(monkeypatch, *[fake(150.0 + i % 3, fraction=0.8) for i in range(5)],
         *[fake(150.0, fraction=0.5) for _ in range(advise.ALERT_HOLDS + 1)],
         *[fake(150.0 + i % 3, fraction=0.8) for i in range(2 + (n - 1) * (1 + plan.PROPOSALS))])
    trials = plan.block(None, 1100.0, seed=7)
    assert [t["stop"] for t in trials] == ["the end of the schedule"] * n
    log = [json.loads(line) for line in session.local(trials[0]["episode_log"]).read_text().splitlines()]
    assert [e["beam_state"] for e in log if "held" in e] == [False] * (advise.ALERT_HOLDS + 1)


def test_a_drop_is_not_a_valid_step(monkeypatch):
    """A reading held for a drop in the drive fraction counts neither for a trial's goal nor as its first step: plan
    takes another, as for any invalid reading."""
    feed(monkeypatch, *[fake(fraction=0.8) for _ in range(5)], fake(160.0, fraction=0.5),
         *[fake(fraction=0.8) for _ in range(3)], fake(160.0, fraction=0.5), fake(fraction=0.8))
    for _ in range(5):
        advise.step(None, 1100.0)
    plan._record_goal(None, 1100.0, "A", 15, "+")             # the drop, then three that pass
    assert len(advise._readings) == 9 and advise._goals()["A"]["bunch_spacing"] == pytest.approx(150e-6)
    plan._valid_step(None, 1100.0, 15, "+")                   # the drop, then one that passes
    assert len(advise._readings) == 11 and advise._readings[-1]["values"] is not None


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
    assert line["episode_log"].startswith(f"{session.SHIFT}/logs/episode_")          # relative to DATA
    first = json.loads(session.local(line["episode_log"]).read_text().splitlines()[0])
    assert first["es"]["settings"]["decay_rate"] == 1.0 and es.SETTINGS["decay_rate"] == 0.98
    clock = itertools.count(0.0, 10.0)                   # 10 s a call: a few steps fit in the minute
    monkeypatch.setattr(advise.time, "time", lambda: next(clock))
    n = len(advise._readings)
    assert plan.watch(None, 1100.0, "A", "mbrl", minutes=1)["stop"] == "the time limit"
    assert 2 <= len(advise._readings) - n <= 5
