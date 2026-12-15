"""Advise.py. Goals, episodes and proposals with stand-in readings (session.step replaced), checked against
controller.py's bookkeeping; apply() and cycle() through actuate on the soft IOC and the stand-in multiknob service;
and a proposal from a real step() on the soft IOC replaying a two-bunch DAQ step."""
import itertools
import json
import os
import signal
import time

import numpy as np
import pytest

from conftest import daq, needs_daq, pil_crop
from test_actuate import armed, fresh, lines  # noqa: F401 (fixtures)
from twobunch_deploy import actuate, advise, controller, machine, pvs, screen, session

COUNT = itertools.count()
ZERO = np.zeros(2)


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setattr(session, "DATA", tmp_path)
    for name, value in (("_readings", []), ("_fractions", []), ("_dropped", []), ("_episode", None),
                        ("_proposal", None)):
        monkeypatch.setattr(advise, name, value)
    monkeypatch.setattr(actuate, "episode", None)
    monkeypatch.setattr(actuate, "writes", 0)
    yield
    advise.end_episode()


def fake(spacing_um=150.0, sigma_z_um=40.0, valid=True, failed="|spacing| > 60 um", frames=30, fraction=0.7):
    """A stand-in step() reading; if not valid, the check `failed` fails (a beam-state one by default; a tuple: each
    of them). `frames`: the tagged frames kept of each polarity (0: no beam). `fraction`: the drive charge
    fraction."""
    checks = {"|spacing| > 60 um": True, "+ frames >= 15": True}
    for check in (failed,) if isinstance(failed, str) else failed:
        checks[check] = valid
    record = {"valid": valid, "checks": checks, "polarity": {sign: {"frames": frames} for sign in "+-"},
              "reading": {"spacing_um": spacing_um, "drive_sigma_z_um": sigma_z_um, "drive_charge_fraction": fraction}}
    return session.Reading(record, f"step_{next(COUNT)}.json", {}, [])


def feed(monkeypatch, *readings):
    """session.step returns these, in order, raising any that is an exception."""
    queue = list(readings)

    def step(*args, **kw):
        r = queue.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    monkeypatch.setattr(session, "step", step)


def start(monkeypatch, *later):
    """Three valid readings, goal A from them, an episode on the third; then `later` for the following step()s."""
    feed(monkeypatch, fake(150.0), fake(152.0), fake(154.0), *later)
    for _ in range(3):
        advise.step(None, 1100.0)
    goal = advise.record_goal("A")
    advise.use_goal("A")
    return goal


def test_goal_is_the_mean_of_three_valid_readings(monkeypatch):
    feed(monkeypatch, fake(150.0, 40.0), fake(10.0, valid=False), fake(152.0, 42.0), fake(154.0, 44.0))
    for _ in range(3):
        advise.step(None, 1100.0)
    with pytest.raises(RuntimeError, match="needs 3"):
        advise.record_goal("A")
    advise.step(None, 1100.0)
    goal = advise.record_goal("A")
    assert goal["bunch_spacing"] == pytest.approx(152e-6) and goal["drive_sigma_z"] == pytest.approx(42e-6)
    assert goal["readings"] == [r["reading"].path for r in advise._readings if r["values"]]
    assert json.loads((session.DATA / "goals.json").read_text()) == {"A": goal}


def test_only_the_latest_reading_keeps_its_frames(monkeypatch):
    """A step drops the median frames and PV updates of the reading before it (12-02: about 3 MB a step); the latest
    keeps them for show(), and every reading keeps its record and values."""
    feed(monkeypatch, *[fake()._replace(medians={"+": 1}, updates=[2]) for _ in range(3)])
    for _ in range(3):
        advise.step(None, 1100.0)
    assert [(r["reading"].medians, r["reading"].updates) for r in advise._readings] == [({}, [])] * 2 + [({"+": 1}, [2])]
    assert all(r["values"] is not None and r["reading"].record["valid"] for r in advise._readings)


def test_goals_kept_until_removed_or_replaced(monkeypatch, tmp_path):
    """The goal store outlives the shift: a goal recorded in one shift is used in the next (its episode log in the next
    shift's folder);
    recording under its name replaces it; once removed, use_goal() refuses with the goals left."""
    goal = start(monkeypatch, fake(160.0))
    monkeypatch.setattr(session, "SHIFT", "next")                           # the next shift's folder
    advise.step(None, 1100.0)
    advise.use_goal("A")
    assert advise._episode["goal"] == goal and advise._episode["log"].parent == session.DATA / "next" / "logs"
    replaced = advise.record_goal("A")                                       # the last three: 152, 154, 160 um
    assert replaced["bunch_spacing"] == pytest.approx(155.333e-6, abs=1e-9) and list(advise._goals()) == ["A"]
    advise.remove_goal("A")
    assert advise._episode["goal"] == goal                                   # the running episode keeps its copy
    with pytest.raises(RuntimeError, match="no goal 'A' \\(goals: \\[\\]\\)"):
        advise.use_goal("A")


def test_goal_refused_with_a_write_between(monkeypatch):
    feed(monkeypatch, fake(), fake(), fake(), fake(), fake(), fake())
    advise.step(None, 1100.0)
    monkeypatch.setattr(actuate, "writes", 1)            # a write between the first and the second
    advise.step(None, 1100.0)
    advise.step(None, 1100.0)
    with pytest.raises(RuntimeError, match="write was sent"):
        advise.record_goal("A")
    advise.step(None, 1100.0)                            # three valid readings after it
    advise.record_goal("A")


def test_shadow_episode_follows_training_bookkeeping(monkeypatch):
    """Unarmed: proposals are made and logged, never decided, so each next step is "asked for nothing, got nothing"; an
    invalid reading holds; one proposal per reading."""
    goal = start(monkeypatch, fake(10.0, valid=False), fake(149.0, 41.0), fake(147.0, 43.0))
    policy = advise.policy()
    reference = controller.Episode(policy, goal, advise._readings[2]["values"])
    first = advise.propose()
    np.testing.assert_array_equal(first["inputs"], reference.inputs())
    np.testing.assert_array_equal(first["action"], policy.act(reference.inputs()))
    assert not first["armed"] and first["net"] == [0.0, 0.0]
    with pytest.raises(RuntimeError, match="already proposed"):
        advise.propose()
    advise.step(None, 1100.0)
    assert advise.propose() is None and advise.state()["step"] == 0              # held
    for _ in range(2):
        advise.step(None, 1100.0)
        p = advise.propose()
        reference.advance(ZERO, ZERO, advise._readings[-1]["values"])
        np.testing.assert_array_equal(p["inputs"], reference.inputs())
    assert p["episode_step"] == 2 and p["proposal"] == 3
    log = [json.loads(line) for line in advise._episode["log"].read_text().splitlines()]
    assert log[0]["goal"] == "A" and log[0]["policy"] == advise.POLICY and len(log) == 5        # 3 proposals, 1 hold
    assert log[2]["failed"] == ["|spacing| > 60 um"] and log[2]["beam_state"]


def test_reversed_bunches_are_held(monkeypatch, capsys):
    """A valid reading with negative spacing (the witness ahead, or a wrong streak sign) is held as a beam-state fault
    and doesn't count for a goal."""
    start(monkeypatch, fake(-150.0))
    advise.step(None, 1100.0)
    assert advise.checks(advise._readings[-1]["reading"])["witness trailing"] is False
    assert advise.values(advise._readings[-1]["reading"]) is None
    assert advise.propose() is None and "beam state (witness trailing)" in capsys.readouterr().out
    assert advise.record_goal("B")["bunch_spacing"] == pytest.approx(152e-6)            # the three before it


def test_a_drop_in_the_drive_fraction_is_held(monkeypatch, capsys):
    """A valid reading whose drive charge fraction is more than FRACTION_DROP below the median of the last
    FRACTION_READINGS that passed (12-03: the energy cut in the drive's tail) is held as an acquisition fault: no
    proposal, logged with the check, neither counted towards the alert nor resetting it, not in a goal, and no episode
    starts on it. A reading that fails another check isn't in the median."""
    start(monkeypatch, fake(fraction=0.71), fake(fraction=0.69), fake(valid=False, fraction=0.2), fake(fraction=0.55),
          fake(fraction=0.62))
    advise.propose()
    made, counts = [], []
    for _ in range(5):
        advise.step(None, 1100.0)
        if advise._readings[-1]["drop"]:
            with pytest.raises(RuntimeError, match="latest reading is invalid"):
                advise.use_goal("A")
        made.append(advise.propose() is not None)
        counts.append(advise.state()["beam_holds"])
    assert made == [True, True, False, False, True] and counts == [0, 0, 1, 1, 0]
    check = "drive fraction >= the median of the last 5 - 0.1 (0.550, median 0.700)"
    assert f"hold, acquisition ({check})" in capsys.readouterr().out
    held = [json.loads(line) for line in advise._episode["log"].read_text().splitlines() if '"held"' in line]
    assert held[1]["failed"] == [check] and not held[1]["beam_state"] and held[0]["beam_state"]
    assert advise._readings[6]["values"] is None and advise._readings[5]["drop"] is None
    goal = advise.record_goal("B")
    assert goal["readings"] == [advise._readings[i]["reading"].path for i in (3, 4, 7)]


def test_slow_drift_in_the_drive_fraction_passes(monkeypatch):
    """A drive charge fraction falling by 0.02 a step, 0.3 in all, is never held: the median follows it."""
    feed(monkeypatch, *[fake(fraction=0.85 - 0.02 * i) for i in range(16)])
    for _ in range(16):
        advise.step(None, 1100.0)
    assert all(r["values"] is not None for r in advise._readings)


def test_no_drop_check_with_too_few_readings(monkeypatch):
    """Until FRACTION_READINGS readings have passed (a new kernel) there is no check: a low fraction among them
    passes and is in the median; an invalid reading doesn't count towards them."""
    feed(monkeypatch, fake(fraction=0.8), fake(valid=False), fake(fraction=0.8), fake(fraction=0.5), fake(fraction=0.8),
         fake(fraction=0.8), fake(fraction=0.65))
    for _ in range(7):
        advise.step(None, 1100.0)
    assert [r["values"] is not None for r in advise._readings] == [True, False, True, True, True, True, False]
    assert advise._readings[-1]["drop"].endswith("(0.650, median 0.800)")


def test_the_median_follows_a_changed_split(monkeypatch, capsys):
    """A drop that lasts (the laser's split changed, as by ops' waveplate) is held FRACTION_FOLLOW times in a row,
    then the median follows it: the readings at the new fraction pass, and a drop below it is held again. A hold of
    another kind in between neither counts nor breaks the run. A rise is never held. The follow is printed and logged."""
    low = [fake(fraction=0.5) for _ in range(advise.FRACTION_FOLLOW)]
    start(monkeypatch, fake(fraction=0.7), fake(fraction=0.7), *low[:5], fake(valid=False, failed="+ frames >= 15"),
          *low[5:], fake(fraction=0.5), fake(fraction=0.52), fake(fraction=0.8), fake(fraction=0.35))
    advise.propose()
    made = []
    for _ in range(2 + advise.FRACTION_FOLLOW + 1 + 4):
        advise.step(None, 1100.0)
        made.append(advise.propose() is not None)
    assert made == [True] * 2 + [False] * (advise.FRACTION_FOLLOW + 1) + [True] * 3 + [False]
    assert "10 readings in a row held for a drop; the median follows them" in capsys.readouterr().out
    log = [json.loads(line) for line in advise._episode["log"].read_text().splitlines()]
    assert [e["fraction_follows"] for e in log if "fraction_follows" in e] == [[0.5] * advise.FRACTION_FOLLOW]
    assert advise._readings[-1]["drop"].endswith("(0.350, median 0.500)")


def test_alert_after_beam_state_holds(monkeypatch, capsys):
    """Holds with a beam-state fault count towards the alert; acquisition faults neither count nor reset it; a valid
    reading resets it. The alert prints once, at ALERT_HOLDS, and is logged with the net move."""
    start(monkeypatch, fake(valid=False), fake(valid=False, failed="+ frames >= 15"), fake(valid=False),
          fake(valid=False), fake(valid=False), fake(), fake(valid=False))
    advise.propose()
    counts = []
    for _ in range(5):
        advise.step(None, 1100.0)
        assert advise.propose() is None
        counts.append(advise.state()["beam_holds"])
    assert counts == [1, 1, 2, 3, 4] and capsys.readouterr().out.count("ALERT") == 1
    advise.step(None, 1100.0)
    assert advise.propose() is not None and advise.state()["beam_holds"] == 0
    advise.step(None, 1100.0)
    advise.propose()
    assert advise.state()["beam_holds"] == 1
    log = [json.loads(line) for line in advise._episode["log"].read_text().splitlines()]
    assert sum("alert" in e for e in log) == 1 and sum("held" in e for e in log) == 6


def test_no_beam_is_an_acquisition_hold(monkeypatch, capsys):
    """With no beam (too few tagged frames, or no intensity) the cut and spacing fail too: an acquisition hold, not
    counted towards the alert (12-02). Merged bands, with the frames there, fail the frames checks too (no band
    statistics) and still count."""
    no_beam = ("+ frames >= 15", "|spacing| > 60 um")
    start(monkeypatch, *[fake(valid=False, failed=no_beam, frames=3) for _ in range(2)],
          fake(valid=False, failed=("beam: median intensity >= 1e+05", "|spacing| > 60 um")),
          *[fake(valid=False, failed=no_beam) for _ in range(3)])
    for _ in range(3):
        advise.step(None, 1100.0)
        assert advise.propose() is None
    assert advise.state()["beam_holds"] == 0 and "ALERT" not in capsys.readouterr().out
    for _ in range(3):
        advise.step(None, 1100.0)
        advise.propose()
    assert advise.state()["beam_holds"] == 3 and "ALERT" in capsys.readouterr().out


def test_goal_outside_training_is_recorded_with_a_warning(monkeypatch, capsys):
    feed(monkeypatch, fake(80.0, 100.0), fake(80.0, 100.0), fake(80.0, 100.0))
    for _ in range(3):
        advise.step(None, 1100.0)
    goal = advise.record_goal("A")
    assert goal["outside_training"] == ["bunch_spacing 80.0 um is outside the trained 100.0-400.0 um, by 20.0 um"]
    assert "warning: goal A" in capsys.readouterr().out and advise._goals()["A"] == goal


def test_period_is_logged_and_flagged(monkeypatch, capsys):
    """Each proposal logs the time since the reading the episode last advanced on, flagged over the trained 45 s
   ."""
    start(monkeypatch, fake())
    first = advise.propose()
    advise.step(None, 1100.0)
    advise._readings[-1]["began"] = advise._readings[2]["began"] + 50.0
    p = advise.propose()
    assert first["period_s"] is None and p["period_s"] == pytest.approx(50.0)
    assert "period 50 s (over the trained 45 s)" in capsys.readouterr().out


def test_episode_restarts_after_its_length(monkeypatch):
    start(monkeypatch, fake(149.0), fake(148.0))
    monkeypatch.setitem(advise.policy().manifest, "episode_length", 1)
    advise.propose()
    advise.step(None, 1100.0)
    restarted = advise.propose()                          # advanced to step 1 = the length: a new episode
    reference = controller.Episode(advise.policy(), advise._episode["goal"], advise._readings[-1]["values"])
    np.testing.assert_array_equal(restarted["inputs"], reference.inputs())
    assert restarted["episode_step"] == 0
    assert any(json.loads(line).get("restarted") for line in advise._episode["log"].read_text().splitlines())


def test_manual_moves_refused_during_an_episode(monkeypatch):
    start(monkeypatch)
    for move in (actuate.move_l1, actuate.move_l2):
        with pytest.raises(RuntimeError, match="episode on goal A"):
            move(0.1)
    advise.end_episode()
    with pytest.raises(RuntimeError, match="not armed"):
        actuate.move_l1(0.1)


def test_reading_must_follow_the_last_write(monkeypatch):
    start(monkeypatch, fake())
    advise.propose()
    monkeypatch.setattr(actuate, "writes", 1)
    with pytest.raises(RuntimeError, match="step\\(\\) again"):
        advise.propose()
    advise.step(None, 1100.0)
    assert advise.propose()["proposal"] == 2


def test_cycle_unarmed_asks_nothing(monkeypatch):
    start(monkeypatch, fake())
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("asked while unarmed"))
    p = advise.cycle(None, 1100.0)
    assert p["proposal"] == 1 and p["decision"] is None
    with pytest.raises(RuntimeError, match="not armed"):
        advise.apply()
    assert advise.state()["episode"] == "A" and p["decision"] is None
    with pytest.raises(RuntimeError, match="no goal 'B'"):
        advise.use_goal("B")
    first = advise._episode["log"]
    advise.use_goal("A")                                  # a new episode ends the running one
    assert json.loads(first.read_text().splitlines()[-1])["ended"]


@needs_daq
def test_apply_writes_through_actuate(armed, monkeypatch):     # noqa: F811
    initial, ledger, _ = armed
    start(monkeypatch, fake(149.0), fake(148.0))
    monkeypatch.setattr(advise.policy(), "act", lambda inputs: np.array([0.4, -0.5]))
    p = advise.propose()
    assert p["armed"] and p["change"] == pytest.approx([0.1, -0.15])
    applied = advise.apply()
    assert applied["decision"] == "applied" and applied["applied"] == pytest.approx([0.1, -0.15])
    done = [e for e in lines(ledger)[1:] if e["state"] == "done"]
    assert [(e["kind"], e["delta"], e["proposal"]) for e in done] == [("L1", 0.1, 1), ("L2", pytest.approx(-0.15), 1)]
    assert machine.get(pvs.L1_SETPOINTS[0]) == pytest.approx(initial[pvs.L1_SETPOINTS[0]] + 0.1)
    with pytest.raises(RuntimeError, match="no proposal to decide"):
        advise.apply()
    advise.step(None, 1100.0)
    second = advise.propose()                             # the episode's next step: the applied action and change
    reference = controller.Episode(advise.policy(), advise._episode["goal"], advise._readings[2]["values"])
    reference.advance(np.array([0.4, -0.5]), np.array([0.1, -0.15]), advise._readings[-1]["values"])
    np.testing.assert_allclose(second["inputs"], reference.inputs(), atol=1e-12)
    with pytest.raises(RuntimeError, match="episode on goal A"):
        actuate.move_l1(0.1)
    actuate.undo_all()                                    # ends the episode
    with pytest.raises(RuntimeError, match="no episode running"):
        advise.propose()


@needs_daq
def test_proposals_use_the_session_settings(fresh, monkeypatch):     # noqa: F811
    """Armed with a step setting and a budget: the episode's inputs end with the setting, the change is the action times
    the session's step, clipped to its budget. Armed again at another setting, the episode refuses to propose."""
    actuate.arm("test", budget={"L1": 0.2}, step_scale={"L1": 0.5, "L2": 0.5})
    start(monkeypatch, fake(), fake(), fake())
    monkeypatch.setattr(advise.policy(), "act", lambda inputs: np.array([1.0, -1.0]))
    p = advise.propose()
    assert p["step"] == pytest.approx([0.125, 0.15]) and p["change"] == pytest.approx([0.125, -0.15])
    assert p["budget"] == [0.2, pvs.WRITE["L2"]["budget"]] and p["inputs"][-2:] == [0.5, 0.5]
    advise.apply()
    advise.step(None, 1100.0)
    assert advise.propose()["change"] == pytest.approx([0.075, -0.15])         # 0.2 - 0.125 left on L1
    actuate.disarm()
    actuate.arm("test")
    advise.step(None, 1100.0)
    with pytest.raises(RuntimeError, match="use_goal"):
        advise.propose()


@needs_daq
def test_small_l2_changes_and_the_budget(armed, monkeypatch):     # noqa: F811
    """L1 at full scale reaches the budget after 4 writes, then is clipped to 0 and not written; an L2 change of
    0.015 deg is never written. Both count as what the beam got."""
    _, ledger, _ = armed
    start(monkeypatch, *[fake() for _ in range(4)])
    monkeypatch.setattr(advise.policy(), "act", lambda inputs: np.array([1.0, 0.05]))
    applied = []
    for i in range(5):
        if i:
            advise.step(None, 1100.0)
        advise.propose()
        applied.append(advise.apply()["applied"])
    assert applied == [[0.25, 0.0]] * 4 + [[0.0, 0.0]]
    assert [e["kind"] for e in lines(ledger)[1:] if e["state"] == "done"] == ["L1"] * 4
    assert advise._episode["outcome"][0].tolist() == [1.0, 0.05]          # the action as asked


@needs_daq
def test_cycle_asks_and_decides(armed, monkeypatch):     # noqa: F811
    _, ledger, _ = armed
    start(monkeypatch, fake(), fake(), fake())
    monkeypatch.setattr(advise.policy(), "act", lambda inputs: np.array([0.4, 0.0]))
    answers = iter(["y", "", "y"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    assert advise.cycle(None, 1100.0)["decision"] == "applied"
    assert advise.cycle(None, 1100.0)["decision"] == "declined"
    monkeypatch.setattr(advise, "EXPIRE_S", 0.0)
    assert advise.cycle(None, 1100.0)["decision"] == "expired"
    reference = controller.Episode(advise.policy(), advise._episode["goal"], advise._readings[2]["values"])
    for action, change, r in ((ZERO, ZERO, 3), (np.array([0.4, 0.0]), np.array([0.1, 0.0]), 4), (ZERO, ZERO, 5)):
        reference.advance(action, change, advise._readings[r]["values"])     # applied, then declined: 0 and 0
    np.testing.assert_allclose(advise._proposal["inputs"], reference.inputs(), atol=1e-12)
    assert [e["kind"] for e in lines(ledger)[1:] if e["state"] == "done"] == ["L1"]
    decisions = [json.loads(line) for line in advise._episode["log"].read_text().splitlines() if "decision" in line]
    assert [d["decision"] for d in decisions if d["decision"]] == ["applied", "declined", "expired"]


@needs_daq
def test_failed_write_ends_the_episode(armed, monkeypatch):     # noqa: F811
    start(monkeypatch)
    monkeypatch.setattr(advise.policy(), "act", lambda inputs: np.array([0.0, 1.0]))
    monkeypatch.setattr(pvs, "MULTIKNOB", "nothing")
    monkeypatch.setattr(actuate, "KNOB_SETTLE_S", 0.5)
    advise.propose()
    path = advise._episode["log"]
    with pytest.raises(RuntimeError, match="not applied"):
        advise.apply()
    assert actuate.episode is None and not actuate.state()["armed"]
    log = [json.loads(line) for line in path.read_text().splitlines()]
    assert log[-2]["decision"] == "failed" and log[-1]["ended"]


@needs_daq
def test_propose_from_a_real_step(replay, monkeypatch):
    """advise.step() on the soft IOC serving a whole two-bunch DAQ step: a valid reading, and a proposal the policy
    makes from it. The DAQ step has fewer + frames than a live step's MIN_FRAMES, so that check is lowered."""
    monkeypatch.setattr(screen, "MIN_FRAMES", 5)
    data, _ = daq(0, None)
    background = session.Background(screen.pedestal(np.stack([pil_crop(frame) for frame in data])), "pedestal", {})
    replay("step")
    reading = advise.step(background, 1100.0, seconds=19)
    assert reading.record["valid"], reading.record["checks"]
    values = advise._readings[-1]["values"]
    assert values["bunch_spacing"] == pytest.approx(1e-6 * reading.record["reading"]["spacing_um"])
    goal = {"bunch_spacing": values["bunch_spacing"] + 10e-6, "drive_sigma_z": values["drive_sigma_z"]}
    (session.DATA / "goals.json").write_text(json.dumps({"A": {"time": "now", **goal}}))
    advise.use_goal("A")
    p = advise.propose()
    expected = advise.policy().act(controller.Episode(advise.policy(), goal, values).inputs())
    np.testing.assert_array_equal(p["action"], expected)


def test_set_goal_keeps_the_history():
    """controller.Episode.set_goal(): a goal change mid-episode as training's, history and cumulative change kept, the
    goal error against the new goal with trend 0."""
    p = advise.policy()
    r = {"bunch_spacing": 150e-6, "drive_sigma_z": 90e-6}
    e = controller.Episode(p, {"bunch_spacing": 160e-6, "drive_sigma_z": 90e-6}, r)
    e.advance(np.array([0.5, -0.5]), np.array([0.1, -0.15]), {"bunch_spacing": 155e-6, "drive_sigma_z": 95e-6})
    history, change = e.history.copy(), e.change.copy()
    e.set_goal({"bunch_spacing": 200e-6, "drive_sigma_z": 100e-6}, {"bunch_spacing": 155e-6, "drive_sigma_z": 95e-6})
    assert np.array_equal(e.history, history) and np.array_equal(e.change, change)
    assert e.error[0] == pytest.approx((155e-6 - 200e-6) / 1e-5) and np.array_equal(e.error, e.error_before)


def test_run_unarmed_is_a_watch(monkeypatch, capsys):
    """Unarmed, run() is a watch (12-01, the feedback-on stretches): proposals made and logged as shadow, nothing
    decided or written, the episode advancing as "asked for nothing, got nothing"; it stops at the end of its schedule,
    or at the time limit before a step that would begin after it."""
    start(monkeypatch, fake(160.0), fake(158.0), *[fake(156.0) for _ in range(6)])
    monkeypatch.setattr(advise.policy(), "act", lambda inputs: np.array([0.5, 0.5]))
    assert advise.run(None, 1100.0, schedule=[("A", 2)]) == "the end of the schedule"
    assert "a watch" in capsys.readouterr().out
    log = [json.loads(line) for line in advise._episode["log"].read_text().splitlines()]
    proposals = [e for e in log if "made" in e]
    assert [p["armed"] for p in proposals] == [False, False] and not any("applied" in e for e in log)
    assert proposals[1]["inputs"][:2] == [0.0, 0.0] and log[-2]["armed"] is False       # cumulative change 0
    clock = itertools.count(0.0, 10.0)                                                   # 10 s a call
    monkeypatch.setattr(advise.time, "time", lambda: next(clock))
    assert advise.run(None, 1100.0, minutes=1) == "the time limit"
    assert 3 <= advise._episode["n"] <= 6                                                # a few more steps


def test_run_retries_holds(monkeypatch, capsys):
    """retries: holds are retried, up to `retries` in a row, then it stops; a valid reading in between resets the
    count. Unarmed (a watch) the beam alert is printed and logged but doesn't stop it (12-02); armed it does
    (test_plan's block stop)."""
    acq = dict(valid=False, failed="+ frames >= 15")
    start(monkeypatch, fake(**acq), fake(**acq), fake(), fake(**acq), fake(**acq), fake(**acq),
          *[fake(valid=False) for _ in range(4)])
    assert advise.run(None, 1100.0, retries=2) == "3 holds in a row"
    assert advise._episode["n"] == 1
    assert advise.run(None, 1100.0, retries=3) == "4 holds in a row"
    assert advise.state()["beam_holds"] == 4 and "a watch goes on" in capsys.readouterr().out


def test_run_retries_a_drop(monkeypatch):
    """In run() a reading held for a drop in the drive fraction is retried like an acquisition hold: the schedule
    goes on past it, it counts towards `retries` and never towards the alert."""
    start(monkeypatch, fake(fraction=0.7), fake(fraction=0.7), fake(fraction=0.5), fake(fraction=0.7),
          *[fake(fraction=0.5) for _ in range(3)])
    assert advise.run(None, 1100.0, schedule=[("A", 3)]) == "the end of the schedule"
    assert advise.run(None, 1100.0, retries=2) == "3 holds in a row"
    assert advise._episode["n"] == 3 and advise.state()["beam_holds"] == 0
    log = [json.loads(line) for line in advise._episode["log"].read_text().splitlines()]
    assert [e["failed"][0][:14] for e in log if "held" in e] == ["drive fraction"] * 4


def test_run_holds_on_a_step_that_raises(monkeypatch, capsys):
    """A step with no frames, or a TCAV or camera readback that didn't answer, is an acquisition hold in run(): logged,
    retried, counted towards `retries` (None: no limit), never towards the alert (12-02)."""
    start(monkeypatch, session.NoFrames("no frame in 15 s"), TimeoutError("no answer from TCAV"), fake(), fake(),
          TimeoutError("no answer from TCAV"), TimeoutError("no answer from TCAV"))
    assert advise.run(None, 1100.0, schedule=[("A", 2)], retries=None) == "the end of the schedule"
    assert advise.run(None, 1100.0, retries=1) == "2 holds in a row"
    log = [json.loads(line) for line in advise._episode["log"].read_text().splitlines()]
    held = [e for e in log if "held" in e]
    assert len(held) == 4 and not any(e["beam_state"] for e in held) and "NoFrames" in held[0]["failed"][0]
    assert "hold, acquisition (no frame in 15 s)" in capsys.readouterr().out


@needs_daq
def test_run_until_the_budget_is_used_up(armed, monkeypatch):     # noqa: F811
    """Unattended at full scale: L1 reaches its budget after 4 writes and L2 after 5; the next proposal is clipped to 0
    on both and the run stops there, leaving it undecided."""
    _, ledger, _ = armed
    start(monkeypatch, *[fake() for _ in range(6)])
    monkeypatch.setattr(advise.policy(), "act", lambda inputs: np.array([1.0, 1.0]))
    assert advise.run(None, 1100.0) == "the budget used up on both controls"
    done = [e for e in lines(ledger)[1:] if e["state"] == "done"]
    assert [e["kind"] for e in done] == ["L1", "L2"] * 4 + ["L2"]
    log = [json.loads(line) for line in advise._episode["log"].read_text().splitlines()]
    assert [d["decision"] for d in log if "applied" in d] == ["applied (unattended)"] * 5          # decision lines
    assert advise._proposal["decision"] is None and log[-1]["reason"] == "the budget used up on both controls"


@needs_daq
def test_run_with_a_goal_schedule(armed, monkeypatch):     # noqa: F811
    """A schedule [(A, 2), (B, 2)]: two applied proposals on A, then B takes over mid-episode (after that step's
    advance, as training's goal changes), two more, and the run stops at the end of the schedule."""
    start(monkeypatch, fake(180.0), fake(182.0), fake(184.0), *[fake(170.0) for _ in range(4)])
    for _ in range(3):
        advise.step(None, 1100.0)
    advise.record_goal("B")
    monkeypatch.setattr(advise.policy(), "act", lambda inputs: np.array([0.2, 0.2]))
    reference = controller.Episode(advise.policy(), advise._goals()["A"], advise._readings[2]["values"])
    assert advise.run(None, 1100.0, schedule=[("A", 2), ("B", 2)]) == "the end of the schedule"
    action, change = np.array([0.2, 0.2]), np.array([0.05, 0.06])
    reference.advance(ZERO, ZERO, advise._readings[6]["values"])
    reference.advance(action, change, advise._readings[7]["values"])
    reference.advance(action, change, advise._readings[8]["values"])
    reference.set_goal(advise._goals()["B"], advise._readings[8]["values"])
    log = advise._episode["log"].read_text().splitlines()
    third = [json.loads(line) for line in log if '"proposal": 3,' in line][0]
    np.testing.assert_allclose(third["inputs"], reference.inputs(), atol=1e-12)
    assert advise.state()["episode"] == "B" == actuate.episode and advise._episode["n"] == 4


@needs_daq
def test_run_stops_on_a_hold_and_reports_the_schedule_left(armed, monkeypatch, capsys):     # noqa: F811
    """With retries=0 a hold stops the run and the schedule; what is left of it is printed. A goal switch asked for but not yet made
    (the hold came first) is dropped, so later approved cycles keep the episode's goal."""
    start(monkeypatch, fake(), fake(valid=False, failed="+ frames >= 15"), fake(valid=False, failed="+ frames >= 15"))
    assert advise.run(None, 1100.0, schedule=[("A", 3)], retries=0) == "a hold"
    assert "schedule left: [('A', 2)]" in capsys.readouterr().out
    advise._save_goals({**advise._goals(), "B": {**advise._goals()["A"], "bunch_spacing": 170e-6}})
    assert advise.run(None, 1100.0, schedule=[("B", 2)], retries=0) == "a hold"
    assert "schedule left: [('B', 2)]" in capsys.readouterr().out
    assert "next_goal" not in advise._episode and advise.state()["episode"] == "A"


@needs_daq
def test_ctrl_c_during_a_write_waits_for_it(armed, monkeypatch):     # noqa: F811
    """Ctrl-C (SIGINT) while a PREQ write is in flight: the write finishes, is checked and logged, the proposal is
    decided as applied, and then the run stops; no write is left pending."""
    _, ledger, _ = armed
    start(monkeypatch, fake(), fake())
    monkeypatch.setattr(advise.policy(), "act", lambda inputs: np.array([0.4, 0.4]))
    put = actuate.put_preq

    def interrupted(target):
        os.kill(os.getpid(), signal.SIGINT)
        put(target)
    monkeypatch.setattr(actuate, "put_preq", interrupted)
    assert advise.run(None, 1100.0) == "Ctrl-C"
    entries = lines(ledger)[1:]
    assert [(e["kind"], e["state"]) for e in entries] == [("L1", "pending"), ("L1", "done"), ("L2", "pending"),
                                                          ("L2", "done")]
    assert advise._proposal["decision"] == "applied (unattended)" and actuate.state()["pending"] == []


@needs_daq
def test_pre_shift_record(replay, capsys):
    """pre_shift() on the soft IOC: the magnets read as TEST_15668's (x 1, inside), the movers' pot
    readbacks against the trained offset, the beam rate from the frames, entered values checked against the envelope
    where it has a range and recorded as given."""
    replay("roi")
    time.sleep(1.5)                                 # the replay's frames are streaming
    entered = {"charge_nC": 2.5, "delay_ps": 8.5, "budget": {"L1": 1.0, "L2": 1.5},
               "step_scale": {"L1": 1.0, "L2": 2.0}, "tcav_calibration_um_per_deg": 1100.0, "cut_polarity": "+"}
    record = advise.pre_shift(entered)
    rows = {r["item"]: r for r in record["table"]}
    assert rows["charge_nC (entered)"]["inside"] is False and rows["delay_ps (entered)"]["inside"] is True
    assert rows["budget L1 (entered)"]["inside"] is True and rows["step_scale L2 (entered)"]["inside"] is False
    assert rows["Q5FF, x TEST_15668"]["value"] == pytest.approx(1.0) and rows["Q5FF, x TEST_15668"]["inside"]
    assert rows["sextupole S1EL, x TEST_15668"]["trained"] == pytest.approx([0.65, 1.35], abs=1e-4)
    assert rows["beam rate, Hz (capture 15 s at 10 Hz, 30 s at 5 Hz)"]["value"] == 10
    movers = [r for r in record["table"] if "mover" in r["item"]]   # the four movers' x and y pot readbacks
    assert len(movers) == 8 and all(r["trained"] == [-0.75, 0.75] for r in movers)
    assert rows["S1EL (2145) mover x pot readback, mm"]["value"] == pytest.approx(0.1)
    assert rows["S1EL (2145) mover x pot readback, mm"]["inside"] is True
    assert rows["S2ER (2335) mover x pot readback, mm"]["value"] == pytest.approx(0.9)
    assert rows["S2ER (2335) mover x pot readback, mm"]["inside"] is False
    [saved] = session.folder("logs").glob("session_*.json")
    assert json.loads(saved.read_text())["entered"] == entered and "OUTSIDE" in capsys.readouterr().out


def test_use_policy_switches_by_name_and_not_inside_an_episode(monkeypatch):
    monkeypatch.setattr(advise, "POLICY", advise.POLICY)
    monkeypatch.setattr(advise, "_policy", None)
    first = advise.use_policy(advise.POLICY)
    assert advise.use_policy(advise.POLICY) is first                     # the same name: nothing changes
    with pytest.raises(FileNotFoundError):
        advise.use_policy("no_such_policy")
    assert advise.policy() is first                                      # a failed switch keeps the old policy
    advise._episode = {"goal": "A"}
    try:
        with pytest.raises(RuntimeError):
            advise.use_policy("another_policy")
    finally:
        advise._episode = None


def test_goals_record_the_witness_length_and_a_policy_needing_it_refuses_old_goals(monkeypatch):
    readings = [fake(150.0 + i) for i in range(3)]
    for i, r in enumerate(readings):
        r.record["reading"]["witness_sigma_z_um"] = 20.0 + i
    feed(monkeypatch, *readings, fake(150.0), fake(151.0), fake(152.0))
    for _ in range(3):
        advise.step(None, 1100.0)
    goal = advise.record_goal("A")
    assert goal["witness_sigma_z"] == pytest.approx(21e-6)               # recorded whatever the policy's goals
    for _ in range(3):                                                    # readings without a witness length
        advise.step(None, 1100.0)
    old = advise.record_goal("B")
    assert "witness_sigma_z" not in old
    manifest = dict(advise.policy().manifest)
    manifest["goals"] = [dict(g, key="witness_sigma_z") if g["key"] == "drive_sigma_z" else g for g in manifest["goals"]]
    monkeypatch.setattr(advise.policy(), "manifest", manifest)
    with pytest.raises(RuntimeError, match="record it again"):
        advise.use_goal("B")
