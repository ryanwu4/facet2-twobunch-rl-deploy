"""The beamtime's trials as one call each, so a shift crew can run them without Ryan (12-01; docs/shift_crew.md). Only
strings advise's and actuate's calls together: the same steps, goals, episodes, run(), ledger and undo underneath.

  block(...)   return trials: a goal where the beam is, then for each controller in shuffled order: the same detune,
               32 closed-loop proposals, undo_all() back to the goal's setpoints (armed at the default budget)
  slew(...)    slew trials (12-17): goal A where the beam is and goal B at a detune, then for each controller in
               shuffled order: from A, the schedule A, B, A, B (16 proposals each; the goal changes mid-episode, as
               training's did), undo_all() back to A
  hold(...)    one controller holding a goal for 30 min
  watch(...)   the same, disarmed, for the stretches with ops' bunch-length feedbacks on (shadow proposals, nothing
               written)

Each trial is a line in the shift's plan log (logs/plan_<time>.jsonl, one per kernel; session.py): what was run, its
episode log, why it stopped. Holds (no reading, or an unreadable one) are retried: RETRIES in a row in a block, and in a
hold or a watch until its time limit (12-02: beam trips outlast a few steps). A trial that ends with the budget used up
on both controls is a result, not a stop. Any other stop (the beam alert, too many holds, an error) stops the plan:
armed, it undoes the session's writes and disarms, then raises with what to do next; after a failed write actuate has
disarmed already and nothing more is written. Ctrl-C stops it where it is (a write in flight finishes first):
undo_all() or keep is the crew's call.
"""
from __future__ import annotations

import datetime
import json
import time

import numpy as np

from . import actuate, advise, es, session

CONTROLLERS = ("mbrl", "es", "none")                # a block's controllers; simplex is the backup to ES, run by
                                                    # controllers=("mbrl", "simplex", "none") if ES misbehaves (Ryan
                                                    # 12-01: in the deploy simulation it did about as well as no action)
DETUNE = {"L1": (0.25, 0.5), "L2": (0.375, 0.75)}   # deg: each block's size, drawn uniformly between these (the two
                                                    # controls scaled together; up to half the default budget, as
                                                    # training assumed), each control's sign at random (Ryan 12-01)
PROPOSALS = 32                                      # per return trial, as in the deploy simulation (11-28)
SLEW_DETUNE = {"L1": 0.65, "L2": -0.975}            # deg: goal B's detune from the arm point, the two controls of
                                                    # opposite signs (Ryan 12-14; ~75-80 um of spacing), L1 up and L2
                                                    # down: the other way shortens the spacing into the unreadable
                                                    # region (12-03; the 12-14 rehearsal's goal B at 72 um)
LENGTH_DETUNE = {"L1": 1.8, "L2": 2.4}              # deg: a detune along the direction that keeps the spacing (both
                                                    # controls the same way, 3 deg along (0.6, 0.8)): on 12-03/04 the
                                                    # drive read ~3.6 um shorter and the witness ~3.5 um longer per deg
SLEW_PROPOSALS = 16                                 # per goal of a slew trial's schedule A, B, A, B (Ryan 12-14)
HOLD_MINUTES = 30
RETRIES = 20                                        # holds in a row before a block stops (about 10 min at 10 Hz)
BUDGET_USED = "the budget used up on both controls"  # run()'s stop when every proposal is clipped to 0: a trial result
LPS = ("L1", "L2")      # the kinds a trial's undo reverses: a session armed with the sextupoles too keeps their moves

_log_path = None


def block(background, streak_um_per_deg: float, goal: str = "return", seconds: float = 15, cut_polarity: str = "+",
          controllers=CONTROLLERS, seed: int | None = None) -> list[dict]:
    """One block of return trials. Needs an armed session with nothing written since arm() or its last undo (net 0),
    so every trial starts and ends at the same setpoints. Takes steps until goal `goal` can be recorded where the beam
    is, draws the block's detune (DETUNE), then for each of `controllers` in shuffled order: detunes (each write within
    the session's step), takes a step, use_goal(goal, controller), run() for PROPOSALS proposals, end_episode(),
    undo_all(). Returns the trials' plan-log lines."""
    state = actuate.state()
    if not state["armed"] or any(abs(state["net"].get(k, 0.0)) > 1e-6 for k in LPS):
        raise RuntimeError("block() needs an armed session at its arm point (net 0): arm(), or undo_all() first")
    advise.end_episode()                                # the detunes are manual moves
    rng = np.random.default_rng(seed)
    size = rng.uniform()
    detune = {k: float(rng.choice([-1, 1]) * (lo + size * (hi - lo))) for k, (lo, hi) in DETUNE.items()}
    order = [str(c) for c in rng.permutation(list(controllers))]
    block_id = datetime.datetime.now().isoformat(timespec="seconds")   # the block's trials share it (monitor.py)
    _record_goal(background, streak_um_per_deg, goal, seconds, cut_polarity)
    print(f"block on goal {goal}: detune L1 {detune['L1']:+.3f}, L2 {detune['L2']:+.3f} deg; order {order}")
    done = []
    for controller in order:
        with _safe():
            _detune(detune)
            _valid_step(background, streak_um_per_deg, seconds, cut_polarity)
            advise.use_goal(goal, controller)
            log = str(advise._episode["log"])
            stop = advise.run(background, streak_um_per_deg, schedule=[(goal, PROPOSALS)], seconds=seconds,
                              cut_polarity=cut_polarity, retries=RETRIES)
            done.append(_trial("return", goal, controller, log, stop, detune=detune, order=order, block=block_id))
            advise.end_episode()
            _check(stop, ("the end of the schedule", BUDGET_USED))
            actuate.undo_all(kinds=LPS)
    return done


def slew(background, streak_um_per_deg: float, goals: tuple = ("A", "B"), seconds: float = 15,
         cut_polarity: str = "+", controllers=CONTROLLERS, seed: int | None = None, record: bool = True,
         detune: dict | None = None, min_length_um: float | None = None,
         reverse_below_um: float | None = None) -> list[dict]:
    """One block of slew trials (Ryan 12-14). Needs an armed session at its arm point (net 0). Records goal A where
    the beam is; detunes by SLEW_DETUNE (L1 up, L2 down: the spacing grows), records goal B there and undoes;
    then for each of `controllers` in shuffled order: a valid step at A, use_goal(A, controller), run() through the
    schedule A, B, A, B (SLEW_PROPOSALS each), end_episode(), undo_all(). Returns the trials' plan-log lines.

    The goals are recorded once (Ryan 12-14): a later block takes `record=False` and runs on the goals in the store.
    ES runs without its dither decay, as es.SETTINGS says for a schedule with goal changes (as in a hold).

    `detune` (deg, signed, as given) in place of SLEW_DETUNE, e.g. LENGTH_DETUNE for goals of one spacing and two
    lengths; with `min_length_um`, the block is refused after recording if the goals' lengths (the policy's second
    goal: the drive's sigma_z, the witness's for a witness policy) differ by less (Ryan 12-14: only if the difference
    is reliable against the noise). With `reverse_below_um`, the detune is reversed if goal A's length reads under
    it (Ryan 12-16: LENGTH_DETUNE shortens the drive ~11 um, and from under ~50 um goal B would fall below the
    compressed-drive retrain's trained lengths). The block is also refused if goal B's spacing is outside the policy's trained
    range (the 12-14 rehearsal: a goal B at 72 um ran the MBRL slew into the beam alert).

    A controller "mbrl:<policy>" (Ryan 12-15) is MBRL with another policy of policies/, on the same goals and in the
    same shuffled order, e.g. the retrain beside the deployed policy; its second goal must be the block's policy's.
    The block's policy is set again after its trial (after a Ctrl-C inside it: see advise.policy_for)."""
    state = actuate.state()
    if not state["armed"] or any(abs(state["net"].get(k, 0.0)) > 1e-6 for k in LPS):
        raise RuntimeError("slew() needs an armed session at its arm point (net 0): arm(), or undo_all() first")
    advise.end_episode()                                # the detune for goal B is a manual move
    home = advise.POLICY
    for other in sorted({c.partition(":")[2] for c in controllers} - {""}):     # before any write: each loads, and
        theirs = advise.use_policy(other).manifest["goals"][1]["key"]           # aims at the same length
        if theirs != advise.use_policy(home).manifest["goals"][1]["key"]:
            raise ValueError(f"{other}'s second goal is {theirs}, not {home}'s: not in one block")
    rng = np.random.default_rng(seed)
    detune = dict(detune or SLEW_DETUNE)
    order = [str(c) for c in rng.permutation(list(controllers))]
    block_id = datetime.datetime.now().isoformat(timespec="seconds")
    a, b = goals
    schedule = [(a, SLEW_PROPOSALS), (b, SLEW_PROPOSALS), (a, SLEW_PROPOSALS), (b, SLEW_PROPOSALS)]
    if record:
        _record_goal(background, streak_um_per_deg, a, seconds, cut_polarity)
        length_a = 1e6 * advise._goals()[a].get(advise.policy().manifest["goals"][1]["key"], np.inf)
        if reverse_below_um is not None and length_a < reverse_below_um:
            detune = {k: -v for k, v in detune.items()}
            print(f"goal {a}'s length {length_a:.1f} um is under {reverse_below_um} um: goal {b} the other way")
        with _safe():
            _detune(detune)
            _record_goal(background, streak_um_per_deg, b, seconds, cut_polarity)
            actuate.undo_all(kinds=LPS)
        print(f"goal {b} recorded at L1 {detune['L1']:+.3f}, L2 {detune['L2']:+.3f} deg from goal {a}")
    else:
        missing = [g for g in goals if g not in advise._goals()]
        if missing:
            raise RuntimeError(f"no goal {missing} in the store: record=True for the first block")
        detune = None                                   # in the first block's lines
    ga, gb = advise._goals()[a], advise._goals()[b]
    key = advise.policy().manifest["goals"][1]["key"]   # the policy's length goal: drive_sigma_z, or witness_sigma_z
    if key not in ga or key not in gb:
        raise RuntimeError(f"goals {a} and {b} have no {key}: record them with this policy (record=True, new names)")
    lo, hi = advise.policy().manifest.get("envelope", {}).get("spacing_goal_m", (-np.inf, np.inf))
    if not lo <= gb["bunch_spacing"] <= hi:             # below it the bunches cross and the beam reads unreadable
        raise RuntimeError(f"goal {b}'s spacing, {1e6 * gb['bunch_spacing']:.1f} um, is outside the policy's trained "
                           f"{1e6 * lo:.0f}-{1e6 * hi:.0f} um: no slew to it (record it the other way, detune=, with a "
                           "new goal name)")
    length = 1e6 * (gb[key] - ga[key])
    print(f"slews between goals {a} and {b} with policy {advise.POLICY}: spacing "
          f"{1e6 * (gb['bunch_spacing'] - ga['bunch_spacing']):+.1f} um, {key} {length:+.1f} um from {a} to {b}; "
          f"order {order}")
    if min_length_um is not None and abs(length) < min_length_um:
        raise RuntimeError(f"the goals' {key} differ by {length:+.1f} um, less than {min_length_um} um: no "
                           "length slew between them (a larger detune, or the other way)")
    done = []
    for entry in order:
        controller, _, other = entry.partition(":")
        with advise.policy_for(other or home), _safe():
            _valid_step(background, streak_um_per_deg, seconds, cut_polarity)
            settings = dict(es.SETTINGS)
            es.SETTINGS["decay_rate"] = 1.0
            try:
                advise.use_goal(a, controller, label=entry if other else None)
            finally:
                es.SETTINGS.update(settings)
            log = str(advise._episode["log"])
            stop = advise.run(background, streak_um_per_deg, schedule=schedule, seconds=seconds,
                              cut_polarity=cut_polarity, retries=RETRIES)
            done.append(_trial("slew", a, entry, log, stop, goals=[a, b], detune=detune, schedule=schedule,
                               order=order, block=block_id))
            advise.end_episode()
            _check(stop, ("the end of the schedule", BUDGET_USED))
            actuate.undo_all(kinds=LPS)
    return done


def hold(background, streak_um_per_deg: float, goal: str = "A", controller: str = "mbrl",
         minutes: float = HOLD_MINUTES, seconds: float = 15, cut_polarity: str = "+") -> dict:
    """`controller` holding goal `goal` for `minutes`: a step, use_goal(goal, controller), run() for that long, then
    end_episode(). Needs an armed session (the default budget is the trained maximum, 3 / 4 deg). ES's dither doesn't
    decay in a hold (decay_rate 1). Nothing is undone at its end: holds follow one another from where the last left
    the beam, and undo_all() or keep is the crew's call at the end. Returns its plan-log line."""
    if not actuate.state()["armed"]:
        raise RuntimeError("hold() needs an armed session: actuate.arm(name); watch() is the one that runs disarmed")
    return _hold("hold", background, streak_um_per_deg, goal, controller, minutes, seconds, cut_polarity)


def watch(background, streak_um_per_deg: float, goal: str = "A", controller: str = "mbrl",
          minutes: float = HOLD_MINUTES, seconds: float = 15, cut_polarity: str = "+") -> dict:
    """hold()'s loop disarmed, for a stretch with ops' bunch-length feedbacks on: `controller`'s proposals on goal
    `goal` logged for `minutes`, nothing written. Refuses while armed (it would write against the feedbacks). Returns
    its plan-log line."""
    if actuate.state()["armed"]:
        raise RuntimeError("watch() runs disarmed: actuate.undo_all() (or keep), then actuate.disarm(), before ops "
                           "turn their feedbacks on")
    return _hold("watch", background, streak_um_per_deg, goal, controller, minutes, seconds, cut_polarity)


def _hold(kind, background, streak_um_per_deg, goal, controller, minutes, seconds, cut_polarity) -> dict:
    with _safe():
        _valid_step(background, streak_um_per_deg, seconds, cut_polarity, minutes=minutes)
        settings = dict(es.SETTINGS)
        es.SETTINGS["decay_rate"] = 1.0
        try:
            advise.use_goal(goal, controller)
        finally:
            es.SETTINGS.update(settings)
        log = str(advise._episode["log"])
        stop = advise.run(background, streak_um_per_deg, seconds=seconds, cut_polarity=cut_polarity,
                          minutes=minutes, retries=None)
        line = _trial(kind, goal, controller, log, stop, minutes=minutes)
        advise.end_episode()
        _check(stop, ("the time limit", BUDGET_USED))
    return line


def _check(stop: str, planned: tuple) -> None:
    """A trial's run() stopped as one of `planned`, or the plan stops: Ctrl-C where it is, anything else through
    _safe."""
    if stop == "Ctrl-C":
        raise KeyboardInterrupt("plan stopped by Ctrl-C: undo_all() or keep is the crew's call")
    if stop not in planned:
        raise RuntimeError(stop)


class _safe:
    """Around each trial: on any stop or error but Ctrl-C, end the episode and, if still armed, undo the session's
    writes and disarm; then raise with the next steps."""

    def __enter__(self):
        return self

    def __exit__(self, kind, err, tb):
        if err is None or isinstance(err, KeyboardInterrupt):
            return False
        advise.end_episode()
        undone = "nothing (not armed: a failed write disarmed it, or a watch)"
        if actuate.state()["armed"]:
            undone = f"{len(actuate.undo_all(kinds=LPS))} L1 / L2 writes undone, back to the arm point; disarmed"
            actuate.disarm()
        raise RuntimeError(f"plan stopped: {err}. {undone}. Check the beam and the last step's figure before going "
                           "on; after a failed write, the ledger's last lines show what moved (docs/shift_crew.md)") \
            from err


def _detune(detune: dict) -> None:
    """Move L1 and L2 by `detune` (deg), each in equal writes of at most the session's step."""
    for kind, move in (("L1", actuate.move_l1), ("L2", actuate.move_l2)):
        n = int(np.ceil(abs(detune[kind]) / actuate.state()["write"][kind]["step"] - 1e-9))
        for _ in range(n):
            move(detune[kind] / n)


def _record_goal(background, streak_um_per_deg, goal, seconds, cut_polarity) -> None:
    """Steps until GOAL_READINGS of them are valid (at most RETRIES more steps), then record_goal(goal) from those."""
    first = len(advise._readings)
    for _ in range(advise.GOAL_READINGS + RETRIES):
        _step(background, streak_um_per_deg, seconds, cut_polarity)
        if sum(r["values"] is not None for r in advise._readings[first:]) == advise.GOAL_READINGS:
            advise.record_goal(goal)
            return
    raise RuntimeError(f"no goal {goal}: fewer than {advise.GOAL_READINGS} valid readings in "
                       f"{advise.GOAL_READINGS + RETRIES} steps")


def _valid_step(background, streak_um_per_deg, seconds, cut_polarity, minutes: float | None = None) -> None:
    """Steps until one is valid (an episode starts on a valid reading taken after the last write): RETRIES + 1 at
    most, or for `minutes` if that is longer (a hold or a watch waits as long as it would run, 12-02)."""
    began, n = time.time(), 0
    while n <= RETRIES or (minutes is not None and time.time() - began < 60 * minutes):
        n += 1
        if _step(background, streak_um_per_deg, seconds, cut_polarity) and advise._readings[-1]["values"] is not None:
            return
    raise RuntimeError(f"{n} invalid readings in a row before the trial")


def _step(background, streak_um_per_deg, seconds, cut_polarity) -> bool:
    """advise.step(); False, printed, if it raised one of advise.ACQUISITION_ERRORS (no frames, a TCAV or camera
    readback that didn't answer): no reading, as in run()."""
    try:
        advise.step(background, streak_um_per_deg, seconds, cut_polarity)
        return True
    except advise.ACQUISITION_ERRORS as err:
        print(f"no reading ({err}): take another step")
        return False


def _trial(kind: str, goal: str, controller: str, log: str, stop: str, **extra) -> dict:
    """Append a trial's line to this kernel's plan log; returns it."""
    global _log_path
    if _log_path is None or _log_path.parent != session.folder("logs"):        # first trial, or after set_shift()
        _log_path = session.new_path("logs", "plan", ".jsonl")
    line = {"trial": kind, "goal": goal, "controller": controller, "episode_log": session.relative(log), "stop": stop,
            "time": datetime.datetime.now().isoformat(timespec="seconds"), **extra}
    with open(_log_path, "a") as f:
        print(json.dumps(line), file=f)
    print(f"{kind} {controller} on goal {goal}: {stop}")
    return line
