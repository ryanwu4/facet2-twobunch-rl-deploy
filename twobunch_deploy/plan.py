"""The beamtime's trials as one call each, so a shift crew can run them without Ryan (12-01; docs/shift_crew.md). Only
strings advise's and actuate's calls together: the same steps, goals, episodes, run(), ledger and undo underneath.

  block(...)   return trials: a goal where the beam is, then for each controller in shuffled order: the same detune,
               32 closed-loop proposals, undo_all() back to the goal's setpoints (armed at the default budget)
  hold(...)    one controller holding a goal for 30 min (armed at the trained maximum budget, 3 / 4 deg); unarmed, the
               watch of the stretches with ops' bunch-length feedbacks on (shadow proposals, nothing written)

Each trial is a line in the day's plan log (data/<date>_V2/plan_<HHMMSS>.jsonl, one per kernel): what was run, its
episode log, why it stopped. Acquisition holds are retried (RETRIES in a row). Any other stop (the R3 alert, too many
holds, the budget, an error) stops the plan: armed, it undoes the session's writes and disarms, then raises with what to
do next; after a failed write actuate has disarmed already and nothing more is written. Ctrl-C stops it where it is
(a write in flight finishes first): undo_all() or keep is the crew's call.
"""
from __future__ import annotations

import datetime
import json

import numpy as np

from . import actuate, advise, es

CONTROLLERS = ("mbrl", "es", "none")                # a block's controllers; simplex is the backup to ES, run by
                                                    # controllers=("mbrl", "simplex", "none") if ES misbehaves (Ryan
                                                    # 12-01: in the deploy simulation it did about as well as no action)
DETUNE = {"L1": (0.25, 0.5), "L2": (0.375, 0.75)}   # deg: each block's size, drawn uniformly between these (the two
                                                    # controls scaled together; up to half the default budget, as
                                                    # training assumed), each control's sign at random (Ryan 12-01)
PROPOSALS = 32                                      # per return trial, as in the deploy simulation (11-28)
HOLD_MINUTES = 30
RETRIES = 5                                         # acquisition holds in a row before the plan stops

_log_path = None


def block(background, streak_um_per_deg: float, goal: str = "return", seconds: float = 15, cut_polarity: str = "+",
          controllers=CONTROLLERS, seed: int | None = None) -> list[dict]:
    """One block of return trials. Needs an armed session with nothing written since arm() or its last undo (net 0),
    so every trial starts and ends at the same setpoints. Takes steps until goal `goal` can be recorded where the beam
    is, draws the block's detune (DETUNE), then for each of `controllers` in shuffled order: detunes (each write within
    the session's step), takes a step, use_goal(goal, controller), run() for PROPOSALS proposals, end_episode(),
    undo_all(). Returns the trials' plan-log lines."""
    state = actuate.state()
    if not state["armed"] or any(abs(n) > 1e-6 for n in state["net"].values()):
        raise RuntimeError("block() needs an armed session at its arm point (net 0): arm(), or undo_all() first")
    advise.end_episode()                                # the detunes are manual moves
    rng = np.random.default_rng(seed)
    size = rng.uniform()
    detune = {k: float(rng.choice([-1, 1]) * (lo + size * (hi - lo))) for k, (lo, hi) in DETUNE.items()}
    order = [str(c) for c in rng.permutation(list(controllers))]
    _record_goal(background, streak_um_per_deg, goal, seconds, cut_polarity)
    print(f"block on goal {goal}: detune L1 {detune['L1']:+.3f}, L2 {detune['L2']:+.3f} deg; order {order}")
    done = []
    for controller in order:
        with _safe():
            for kind, move in (("L1", actuate.move_l1), ("L2", actuate.move_l2)):
                n = int(np.ceil(abs(detune[kind]) / actuate.state()["write"][kind]["step"] - 1e-9))
                for _ in range(n):
                    move(detune[kind] / n)
            _valid_step(background, streak_um_per_deg, seconds, cut_polarity)
            advise.use_goal(goal, controller)
            log = str(advise._episode["log"])
            stop = advise.run(background, streak_um_per_deg, schedule=[(goal, PROPOSALS)], seconds=seconds,
                              cut_polarity=cut_polarity, retries=RETRIES)
            done.append(_trial("return", goal, controller, log, stop, detune=detune, order=order))
            advise.end_episode()
            _check(stop, "the end of the schedule")
            actuate.undo_all()
    return done


def hold(background, streak_um_per_deg: float, goal: str = "A", controller: str = "mbrl",
         minutes: float = HOLD_MINUTES, seconds: float = 15, cut_polarity: str = "+") -> dict:
    """`controller` holding goal `goal` for `minutes`: a step, use_goal(goal, controller), run() for that long, then
    end_episode(). ES's dither doesn't decay in a hold (decay_rate 1). Armed, arm at the trained maximum budget
    ({"L1": 3.0, "L2": 4.0}); nothing is undone at its end: holds follow one another from where the last left the beam,
    and undo_all() or keep is the crew's call at the end. Unarmed, it is the watch (feedbacks on). Returns its plan-log
    line."""
    with _safe():
        _valid_step(background, streak_um_per_deg, seconds, cut_polarity)
        settings = dict(es.SETTINGS)
        es.SETTINGS["decay_rate"] = 1.0
        try:
            advise.use_goal(goal, controller)
        finally:
            es.SETTINGS.update(settings)
        log, kind = str(advise._episode["log"]), "hold" if actuate.state()["armed"] else "watch"
        stop = advise.run(background, streak_um_per_deg, seconds=seconds, cut_polarity=cut_polarity,
                          minutes=minutes, retries=RETRIES)
        line = _trial(kind, goal, controller, log, stop, minutes=minutes)
        advise.end_episode()
        _check(stop, "the time limit")
    return line


def _check(stop: str, planned: str) -> None:
    """A trial's run() stopped as `planned`, or the plan stops: Ctrl-C where it is, anything else through _safe."""
    if stop == "Ctrl-C":
        raise KeyboardInterrupt("plan stopped by Ctrl-C: undo_all() or keep is the crew's call")
    if stop != planned:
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
            undone = f"{len(actuate.undo_all())} writes undone, back to the arm point; disarmed"
            actuate.disarm()
        raise RuntimeError(f"plan stopped: {err}. {undone}. Check the beam and the last step's figure before going "
                           "on; after a failed write, the ledger's last lines show what moved (docs/shift_crew.md)") \
            from err


def _record_goal(background, streak_um_per_deg, goal, seconds, cut_polarity) -> None:
    """Steps until GOAL_READINGS of them are valid (at most RETRIES more steps), then record_goal(goal) from those."""
    first = len(advise._readings)
    for _ in range(advise.GOAL_READINGS + RETRIES):
        advise.step(background, streak_um_per_deg, seconds, cut_polarity)
        if sum(r["values"] is not None for r in advise._readings[first:]) == advise.GOAL_READINGS:
            advise.record_goal(goal)
            return
    raise RuntimeError(f"no goal {goal}: fewer than {advise.GOAL_READINGS} valid readings in "
                       f"{advise.GOAL_READINGS + RETRIES} steps")


def _valid_step(background, streak_um_per_deg, seconds, cut_polarity) -> None:
    """Steps until one is valid (an episode starts on a valid reading taken after the last write), RETRIES at most."""
    for _ in range(RETRIES + 1):
        advise.step(background, streak_um_per_deg, seconds, cut_polarity)
        if advise._readings[-1]["values"] is not None:
            return
    raise RuntimeError(f"{RETRIES + 1} invalid readings in a row before the trial")


def _trial(kind: str, goal: str, controller: str, log: str, stop: str, **extra) -> dict:
    """Append a trial's line to this kernel's plan log; returns it."""
    global _log_path
    if _log_path is None:
        _log_path = advise._day() / f"plan_{datetime.datetime.now():%H%M%S}.jsonl"
    line = {"trial": kind, "goal": goal, "controller": controller, "episode_log": log, "stop": stop,
            "time": datetime.datetime.now().isoformat(timespec="seconds"), **extra}
    with open(_log_path, "a") as f:
        print(json.dumps(line), file=f)
    print(f"{kind} {controller} on goal {goal}: {stop}")
    return line
