"""Simplex (Nelder-Mead), the backup baseline to extremum seeking (ops, 12-01: it needs no tuning). It has es.py's
interface, so advise runs it through the same goals, proposals, holds, decisions, logs and run()
(use_goal(name, controller="simplex")). It is an optimizer, not a tracker: it walks to the goal from where the episode
starts and then parks on the best point it read (Ryan 12-01), for the return-to-setpoint trials, not for holds.

The search is Xopt 2.7's NelderMeadGenerator, which is scipy's Nelder-Mead (adaptive coefficients, for two controls
the standard reflection 1, expansion 2, contraction 0.5 and shrink 0.5) with each point clipped to the bounds; written
here as a coroutine, one point per proposal:
- the point: each control's net move divided by the session's budget, as for ES, so the bounds [-1, 1] are the box
  the runner clips to;
- the first simplex: the episode's start and that start moved by one policy step (the session's step) in each control
  in turn, towards +1 unless that leaves the box (Ryan 12-01); the start's reading is its first point's cost;
- the cost: ES's, the goal part of the MBRL policy's training reward from the same reading.

A move to the next point may be longer than one write allows: advise.apply() makes it in several writes, each within
the session's step, under the one proposal's number (Ryan 12-01). The simplex reads a cost only at a point the beam has
reached: after a declined, expired, clipped or failed proposal it asks for the same point again. Once every point of the
simplex is within CONVERGED of the best one (in steps, per control), it moves back to the best and proposes no move
after that. A goal change (a run() schedule) starts a new simplex from where the beam is.
"""
from __future__ import annotations

import numpy as np

from . import es

SETTINGS = {"first_simplex_steps": 1.0,     # the first simplex's edges, in the session's steps (Ryan 12-01)
            "converged_steps": 0.25}        # every point within this of the best, in steps per control: park there
REACHED_DEG = 0.02 + 1e-9                   # a point counts as reached when each control is this close, and a closer
                                            # control isn't moved (advise's L2 dead zone, MIN_L2_MOVE: a smaller L2
                                            # change isn't written)


def nelder_mead(simplex: np.ndarray, state: dict, low: float = -1.0, high: float = 1.0):
    """Xopt 2.7's NelderMeadGenerator from `simplex` ((n + 1) x n), as a coroutine: yields the next point (clipped to
    [low, high]) and is sent its cost. `state` holds the simplex and its costs, sorted best first after each step."""
    sim = np.clip(np.array(simplex, float), low, high)
    n = sim.shape[1]
    rho, chi, psi, sigma = 1.0, 1 + 2 / n, 0.75 - 1 / (2 * n), 1 - 1 / n      # scipy's adaptive coefficients
    fsim = np.full(n + 1, np.nan)
    state.update(sim=sim, fsim=fsim)
    for k in range(n + 1):
        fsim[k] = yield sim[k].copy()
    while True:
        order = np.argsort(fsim)
        sim[:], fsim[:] = sim[order], fsim[order]
        xbar = sim[:-1].mean(0)
        xr = np.clip((1 + rho) * xbar - rho * sim[-1], low, high)
        fxr = yield xr
        if fxr < fsim[0]:                                   # expand
            xe = np.clip((1 + rho * chi) * xbar - rho * chi * sim[-1], low, high)
            fxe = yield xe
            sim[-1], fsim[-1] = (xe, fxe) if fxe < fxr else (xr, fxr)
        elif fxr < fsim[-2]:                                # reflect
            sim[-1], fsim[-1] = xr, fxr
        else:
            if fxr < fsim[-1]:                              # contract outside
                xc = np.clip((1 + psi * rho) * xbar - psi * rho * sim[-1], low, high)
                fxc = yield xc
                shrink = fxc > fxr
                if not shrink:
                    sim[-1], fsim[-1] = xc, fxc
            else:                                           # contract inside
                xcc = np.clip((1 - psi) * xbar + psi * sim[-1], low, high)
                fxcc = yield xcc
                shrink = fxcc >= fsim[-1]
                if not shrink:
                    sim[-1], fsim[-1] = xcc, fxcc
            if shrink:
                for j in range(1, n + 1):
                    sim[j] = np.clip(sim[0] + sigma * (sim[j] - sim[0]), low, high)
                    fsim[j] = yield sim[j].copy()


class Policy:
    """The simplex's rule: act(inputs) gives each control's action, the change to the point the simplex asks for over
    the session's step (it may exceed 1: several writes). `manifest`: the MBRL policy's, for its controls, action steps
    and goals; `budget`: the session's budget per control (deg), the box the simplex moves in."""

    def __init__(self, manifest: dict, budget, settings: dict | None = None):
        self.name = "simplex"
        self.settings = {**SETTINGS, **(settings or {})}
        self.budget = np.asarray(budget, float)
        self.manifest = {"name": self.name, "controls": manifest["controls"], "action_step": manifest["action_step"],
                         "goals": manifest["goals"], "blocks": [{"name": "simplex_state"}], "settings": self.settings,
                         "weights": es.WEIGHTS, "budget": self.budget.tolist()}

    def act(self, inputs: np.ndarray) -> np.ndarray:
        """inputs (Episode.inputs()): the normalised position (2), the point asked for (2), the session's step (2)."""
        p, target, step = inputs[:2], inputs[2:4], inputs[4:6]
        return (target - p) * self.budget / step


class Episode(es.Episode):
    """The simplex's state for one episode, with es.Episode's interface and cost: the net move from where the session
    was armed (`net` at the start), the point asked for, the readings advanced on, the latest reading's cost."""

    def __init__(self, policy: Policy, goal: dict, reading: dict, step_scale=None, net=None):
        super().__init__(policy, goal, reading, step_scale, net)
        self._start()

    def _start(self) -> None:
        """A new simplex from the current position, its first point read at once (the latest reading's cost)."""
        p = self.net / self.policy.budget
        edge = self.policy.settings["first_simplex_steps"] * self.step / self.policy.budget
        simplex = [p]
        for k in range(len(p)):
            q = p.copy()
            q[k] += edge[k] if p[k] + edge[k] <= 1 else -edge[k]
            simplex.append(q)
        self.state, self.parked = {}, False
        self._search = nelder_mead(np.array(simplex), self.state)
        next(self._search)
        self.target = self._search.send(self.cost)

    def inputs(self) -> np.ndarray:
        """The position, the point asked for (a control already within REACHED_DEG of it asks for no move, so a parked
        simplex never writes rounding errors), the session's step."""
        p = self.net / self.policy.budget
        there = np.abs(self.net - self.target * self.policy.budget) <= REACHED_DEG
        return np.concatenate([p, np.where(there, p, self.target), self.step])

    def advance(self, action: np.ndarray, change: np.ndarray, reading: dict) -> None:
        """The step's action (or 0 if declined), the change it made (deg, as written) and the reading after it. Only a
        reading at the point asked for is the simplex's next cost; then it parks if it has converged."""
        self.net = self.net + np.asarray(change, float)
        self.cost = self._cost(reading)
        self.steps += 1
        reached = np.all(np.abs(self.net - self.target * self.policy.budget) <= REACHED_DEG)
        if reached and not self.parked:
            self.target = self._search.send(self.cost)
            spread = np.abs(self.state["sim"] - self.state["sim"][0]) * self.policy.budget / self.step
            if np.all(np.isfinite(self.state["fsim"])) and spread.max() <= self.policy.settings["converged_steps"]:
                self.parked, self.target = True, self.state["sim"][0].copy()

    def set_goal(self, goal: dict, reading: dict) -> None:
        """A new goal mid-episode (a run() schedule): a new simplex from where the beam is, against the new goal."""
        self.goal = dict(goal)
        self.cost = self._cost(reading)
        self._start()
