"""Es.py, extremum seeking in the MBRL policy's place: its update against Xopt 2.7's ExtremumSeekingGenerator, its
bookkeeping, a toy beam it settles on, and a closed-loop run through advise on the soft IOC."""
import json

import numpy as np
import pytest

from conftest import needs_daq
from test_actuate import armed, fresh, lines  # noqa: F401 (fixtures)
from test_advise import clean, fake, start  # noqa: F401 (clean: autouse)
from twobunch_deploy import actuate, advise, controller, es

MANIFEST = controller.Policy(advise.POLICY).manifest
GOAL = {"bunch_spacing": 150e-6, "drive_sigma_z": 40e-6}
# Xopt 2.7.0's ExtremumSeekingGenerator in the box L1 +-1, L2 +-1.5 from (0.2, -0.3), the cost |L1 - 0.5| +
# 0.5 |L2 + 0.4|, k 2.5, oscillation size 0.3, decay 0.97: its first 12 points (generated in the slac-rl env, 11-27)
XOPT = [[0.320825061234802, -0.082982187485824], [0.338763580437084, 0.189955696960151],
        [0.208321990993576, 0.370205243186427], [0.052331587020249, 0.261385759881411],
        [0.010527296064571, 0.019056806188669], [0.038981711228604, -0.2199636171788],
        [0.105164147641851, -0.433535931438705], [0.204998233453138, -0.606060739525701],
        [0.347705799967448, -0.663362633761259], [0.490528920059096, -0.645837809821617],
        [0.621985938597044, -0.578081987566787], [0.676337448150555, -0.392995424973408]]


def reading(spacing=150e-6, sigma_z=40e-6):
    return {"bunch_spacing": spacing, "drive_sigma_z": sigma_z, "drive_charge_fraction": 0.7,
            "screen_valid_deployed": 1.0}


def test_update_is_xopts():
    """Moving by the action times the step from each point Xopt proposed reproduces Xopt's next point."""
    p = es.Policy(MANIFEST, [1.0, 1.5], {"k": 2.5, "oscillation_size": 0.3, "decay_rate": 0.97})
    step = np.asarray(MANIFEST["action_step"])
    net, points = np.array([0.2, -0.3]), []
    for i in range(12):
        cost = abs(net[0] - 0.5) + 0.5 * abs(net[1] + 0.4)
        net = net + p.act(np.concatenate([net / p.budget, [i, cost], step])) * step
        points.append(net)
    np.testing.assert_allclose(points, XOPT, rtol=0, atol=1e-12)


def test_scale_is_the_tuned_budget():
    """ES's dither and steps in degrees don't depend on the session's budget (Ryan 12-02): at the hold budget (3 / 4
    deg) it proposes what it does at the default one, from the same net move; only its box is wider."""
    step = np.asarray(MANIFEST["action_step"])
    default, hold = es.Policy(MANIFEST, [1.0, 1.5]), es.Policy(MANIFEST, [3.0, 4.0])
    rng = np.random.default_rng(0)
    for _ in range(50):                 # inside the default box: no clip either way
        net = rng.uniform(-0.5, 0.5, 2) * es.SCALE
        e_d, e_h = (es.Episode(p, GOAL, reading(170e-6), net=net) for p in (default, hold))
        e_d.steps = e_h.steps = int(rng.integers(0, 64))
        np.testing.assert_allclose(hold.act(e_h.inputs()), default.act(e_d.inputs()), atol=1e-12)
    at_edge = np.array([0.95, 0.0, 0, 0.0, *step])     # L1 at 0.95 deg, the dither's first move +0.22 deg along L1
    assert default.act(at_edge)[0] * step[0] == pytest.approx(0.05)
    assert hold.act(at_edge)[0] * step[0] == pytest.approx(es.DT * es.SETTINGS["oscillation_size"])
    assert hold.manifest["scale"] == [1.0, 1.5] and hold.manifest["budget"] == [3.0, 4.0]


def test_episode_bookkeeping():
    """The cost is the training reward's goal term; the position follows the change written (not the action); the
    step setting sets only the step; a goal change keeps the position and step count; no episode length."""
    p = es.Policy(MANIFEST, [1.0, 1.5])
    e = es.Episode(p, GOAL, reading(170e-6, 44e-6), step_scale=[0.5, 0.5], net=[0.4, -0.3])
    assert e.cost == pytest.approx(20 / 10 + 0.5 * np.log10(1.1) / 0.0414)
    np.testing.assert_allclose(e.step, 0.5 * np.asarray(MANIFEST["action_step"]))
    np.testing.assert_allclose(e.inputs(), [0.4, -0.2, 0, e.cost, *e.step])
    e.advance(np.array([1.0, 1.0]), np.array([0.1, 0.0]), reading(160e-6))      # L2 not written (dead zone)
    np.testing.assert_allclose(e.net, [0.5, -0.3])
    assert e.steps == 1 and e.cost == pytest.approx(1.0)
    e.set_goal({**GOAL, "bunch_spacing": 160e-6}, reading(160e-6))
    assert e.cost == pytest.approx(0.0) and e.steps == 1 and not e.over and not e.scaled


def test_cost_takes_a_witness_policys_goals():
    """A policy whose second goal is the witness sigma_z: ES's cost uses it, at weight 0.5 as the drive's."""
    manifest = dict(MANIFEST, goals=[dict(g, key="witness_sigma_z", goal_key="witness_sigma_z_goal")
                                     if g["key"] == "drive_sigma_z" else g for g in MANIFEST["goals"]])
    goal = {"bunch_spacing": 150e-6, "witness_sigma_z": 20e-6}
    e = es.Episode(es.Policy(manifest, [1.0, 1.5]), goal, {"bunch_spacing": 170e-6, "witness_sigma_z": 22e-6})
    assert e.cost == pytest.approx(20 / 10 + 0.5 * np.log10(1.1) / 0.0414)


def test_settles_on_a_linear_beam():
    """A noiseless beam whose spacing is linear in the phases, sigma_z at its goal: from 120 um off, ES (k 2,
    oscillation 0.05) brings the cost (10 um a unit) under 0.3, each move under one step."""
    p = es.Policy(MANIFEST, [1.0, 1.5], {"k": 2.0, "oscillation_size": 0.05})
    gain, best = np.array([30e-6, 40e-6]), np.array([0.4, -0.6])         # m per deg; the phases on the goal

    def beam(net):
        return reading(150e-6 + float(gain @ (net - best)))
    net = np.zeros(2)
    e = es.Episode(p, GOAL, beam(net))
    costs, moves = [e.cost], []
    for _ in range(128):
        action = p.act(e.inputs())
        change = controller.clip(action, e.step, net, p.budget)
        net = net + change
        e.advance(action, change, beam(net))
        costs.append(e.cost)
        moves.append(np.abs(change) / e.step)
    assert costs[0] == pytest.approx(1.2) and np.mean(costs[-16:]) < 0.3 and np.max(moves) <= 1.0


@needs_daq
def test_closed_loop_through_advise(armed, monkeypatch):     # noqa: F811
    """use_goal(controller="es") and run(): proposals made, clipped, applied and logged as the policy's; ES's position
    is the session's net move at every proposal; its settings in the log; refused once the box changes (re-armed)."""
    start(monkeypatch, *[fake(170.0) for _ in range(3)], fake(170.0))
    first = advise.use_goal("A", controller="es")
    assert first["controller"] == "es" and first["es"]["settings"] == es.SETTINGS and first["es"]["budget"] == [1, 1.5]
    assert advise.run(None, 1100.0, schedule=[("A", 3)]) == "the end of the schedule"
    log = [json.loads(line) for line in advise._episode["log"].read_text().splitlines()]
    proposals = [e for e in log if "made" in e]
    assert [p["inputs"][2] for p in proposals] == [1, 2, 3]     # readings advanced on: run() steps before each
    for p in proposals:
        np.testing.assert_allclose(np.asarray(p["inputs"][:2]) * [1.0, 1.5], p["net"], atol=1e-6)
        assert all(abs(c) <= s + 1e-9 for c, s in zip(p["change"], p["step"]))
    assert [d["decision"] for d in log if "applied" in d] == ["applied (unattended)"] * 3
    assert advise.state()["controller"] == "es"
    actuate.disarm()
    actuate.arm("smaller", budget={"L1": 0.5})
    advise.step(None, 1100.0)
    with pytest.raises(RuntimeError, match="ES moves in the box"):
        advise.propose()


@needs_daq
def test_no_action_through_advise(armed, monkeypatch):     # noqa: F811
    """use_goal(controller="none") and run(): every proposal is no move, applied without a write; logged as the
    others, so the December no-action trial runs and records like the two controllers' trials."""
    _, ledger, _ = armed
    start(monkeypatch, *[fake(170.0) for _ in range(3)])
    first = advise.use_goal("A", controller="none")
    assert first["controller"] == "none" and "policy" not in first and "es" not in first
    assert advise.run(None, 1100.0, schedule=[("A", 3)]) == "the end of the schedule"
    log = [json.loads(line) for line in advise._episode["log"].read_text().splitlines()]
    assert [p["change"] for p in log if "made" in p] == [[0.0, 0.0]] * 3
    assert [(d["decision"], d["applied"]) for d in log if "applied" in d] == [("applied (unattended)", [0.0, 0.0])] * 3
    assert lines(ledger)[1:] == []                              # nothing written
    with pytest.raises(ValueError, match="'mbrl', 'es', 'simplex' or 'none'"):
        advise.use_goal("A", controller="pid")
