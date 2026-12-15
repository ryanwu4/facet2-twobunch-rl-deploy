"""Extremum seeking (ES), the online optimizer the MBRL policy is compared with on the machine (Ryan 11-27). It has
controller.Policy's and controller.Episode's interface, so advise runs it through the same goals, proposals, clips,
holds, decisions, logs and run() (use_goal(name, controller="es")), and twobunch-s2e-rl's deploy simulation runs it
through the same loop as the MBRL policy.

The update is Xopt 2.7's ExtremumSeekingGenerator (A. Scheinker, E.-C. Huang and C. Taylor,
doi:10.1109/TCST.2021.3136133) for two controls, one cosine / sine pair at one dither frequency:
    p(i+1) = clip(p(i) + decay**i * DT * oscillation_size * (cos, sin)(DT * i + k * C(i)), -1, 1)
- p: each control's net move normalised to SCALE, the default budget ES was tuned at (net / SCALE), clipped to the
  session's budget box (+-budget / SCALE: [-1, 1] at the default budget). So its dither and steps in degrees are the
  tuned ones whatever the session's budget; a larger budget only widens its box (Ryan 12-02);
- i: the readings the episode has advanced on;
- C: the cost of the latest reading.
Unlike Xopt's generator, each step starts from the net move the runner actually wrote, so a clipped, declined or
dead-zone move doesn't stop it (Xopt's refuses data at a point it didn't propose).

The cost is the goal part of the MBRL policy's training reward, from the same reading (Ryan 11-27):
    C = sum over the goals of weight * |t(reading) - t(goal)| / scale
with the policy manifest's goals (spacing: identity, 10 um; drive sigma_z: log10, 0.0414) and the training weights 1
and 0.5 (twobunch-s2e-rl configs/rl/newframe_2026-11-25/nf_screen_full.yaml, objectives).

ES continues through goal changes and has no episode length; the session step setting only sets the per-write limit,
ES's step size being its oscillation size (Ryan 11-27).
"""
from __future__ import annotations

import numpy as np

from .controller import transform

# Tuned in twobunch-s2e-rl's deploy simulation (es_runner_sim on es-baseline-sim, 11-28). Xopt's defaults (k 2,
# oscillation 0.1) did worse than no action there: the per-step phase wander turns k x the cost into phase noise. k 0.25
# and oscillation 0.35: the dither swings the phases by up to about +-0.34 deg L1 and +-0.52 deg L2. Decay 0.98, for the
# December trials (one goal, 32-64 steps, a fresh use_goal each, so the dither restarts each trial): over 64 steps on
# the gate it ties no decay (+0.4 um, 90 % interval -0.3 to +1.1) with fewer episodes ending unreadable (0.12 against
# 0.15); with no drift or wander it settles on the goal (about 4 um) where no decay stays near 19 um. For a long run()
# schedule with goal changes set decay_rate to 1 before use_goal: by step 100 the dither is down to 13 %.
SETTINGS = {"k": 0.25, "oscillation_size": 0.35, "decay_rate": 0.98}
SCALE = np.array([1.0, 1.5])            # deg, L1 and L2: the box the settings were tuned in (the default budget, 11-28)
WEIGHTS = {"bunch_spacing": 1.0, "drive_sigma_z": 0.5,                # the training reward's goal weights;
           "witness_sigma_z": 0.5}                                     # the witness policy's second goal (12-14)
DT = 2 * np.pi / 10                     # Xopt: 2 pi / (10 x the highest dither frequency), which is 1 for two controls


class Policy:
    """ES's rule: act(inputs) gives each control's action in [-1, 1], the change over the session's step, as
    controller.Policy.act does. `manifest`: the MBRL policy's, for its controls, action steps (the proposals' units)
    and goals (the cost's terms); `budget`: the session's budget per control (deg), the box ES moves in, in units
    of SCALE."""

    def __init__(self, manifest: dict, budget, settings: dict | None = None):
        self.name = "extremum_seeking"
        self.settings = {**SETTINGS, **(settings or {})}
        self.budget = np.asarray(budget, float)
        self.scale = SCALE
        self.manifest = {"name": self.name, "controls": manifest["controls"], "action_step": manifest["action_step"],
                         "goals": manifest["goals"], "blocks": [{"name": "es_state"}], "settings": self.settings,
                         "weights": WEIGHTS, "budget": self.budget.tolist(), "scale": self.scale.tolist()}

    def act(self, inputs: np.ndarray) -> np.ndarray:
        """inputs (Episode.inputs()): the position in units of SCALE (2), the readings advanced on, the cost, the
        session's step per control (2, deg)."""
        p, i, cost, step = inputs[:2], inputs[2], inputs[3], inputs[4:6]
        s = self.settings
        phase = DT * i + s["k"] * cost
        move = s["decay_rate"] ** i * DT * s["oscillation_size"] * np.array([np.cos(phase), np.sin(phase)])
        box = self.budget / self.scale
        return (np.clip(p + move, -box, box) - p) * self.scale / step


class Episode:
    """ES's state for one episode, with controller.Episode's interface: the net move from the budget's centre (where
    the session was armed; `net` at the start), the readings advanced on, the latest reading's cost. `step_scale`:
    the session's step setting, which only sets the per-write limit."""

    scaled = False                          # no step-setting input
    over = False                            # no episode length: ES isn't restarted

    def __init__(self, policy: Policy, goal: dict, reading: dict, step_scale=None, net=None):
        n = len(policy.manifest["controls"])
        self.policy, self.goal, self.steps = policy, dict(goal), 0
        self.step_scale = np.ones(n) if step_scale is None else np.asarray(step_scale, float)
        self.step = np.asarray(policy.manifest["action_step"], float) * self.step_scale     # the session's step (deg)
        self.net = np.zeros(n) if net is None else np.asarray(net, float)
        self.cost = self._cost(reading)

    def _cost(self, reading: dict) -> float:
        return float(sum(WEIGHTS[g["key"]] * abs(transform(reading[g["key"]], g["transform"])
                                                 - transform(self.goal[g["key"]], g["transform"])) / g["scale"]
                         for g in self.policy.manifest["goals"]))

    def inputs(self) -> np.ndarray:
        return np.concatenate([self.net / self.policy.scale, [self.steps, self.cost], self.step])

    def advance(self, action: np.ndarray, change: np.ndarray, reading: dict) -> None:
        """The step's action (ES's, or 0 if declined), the change it made (deg, as written) and the reading after it."""
        self.net = self.net + np.asarray(change, float)
        self.cost = self._cost(reading)
        self.steps += 1

    def set_goal(self, goal: dict, reading: dict) -> None:
        """A new goal mid-episode (a run() schedule): ES carries on, its cost now against the new goal."""
        self.goal = dict(goal)
        self.cost = self._cost(reading)
