"""simplex.py, Nelder-Mead in the MBRL policy's place (ops, 12-01): its search against Xopt 2.7's NelderMeadGenerator,
its bookkeeping, a toy beam it settles on, and a closed-loop run through advise on the soft IOC, with moves longer than
one write."""
import json

import numpy as np
import pytest

from conftest import needs_daq
from test_actuate import armed, fresh, lines  # noqa: F401 (fixtures)
from test_advise import clean, fake, start  # noqa: F401 (clean: autouse)
from twobunch_deploy import actuate, advise, controller, simplex

MANIFEST = controller.Policy(advise.POLICY).manifest
GOAL = {"bunch_spacing": 150e-6, "drive_sigma_z": 40e-6}
FIRST = [[0.5, 0.5], [0.75, 0.5], [0.5, 0.7]]
# Xopt 2.7.0's NelderMeadGenerator in the box [-1, 1]^2 from the simplex FIRST: its points for three costs (generated
# in the slac-rl env, 12-01). "edge" has its minimum outside the box, so its points are clipped.
COSTS = {"quad": lambda p: (p[0] - 0.3) ** 2 + 2 * (p[1] + 0.2) ** 2,
         "abs": lambda p: abs(p[0] + 0.45) + 0.5 * abs(p[1] - 0.6),
         "edge": lambda p: (p[0] - 1.4) ** 2 + (p[1] - 0.1) ** 2}
XOPT = {
    "quad": [[0.5, 0.5], [0.75, 0.5], [0.5, 0.7], [0.75, 0.3], [0.875, 0.1], [0.625, 0.1], [0.5625, -0.1],
             [0.9375, -0.5], [0.828125, -0.25], [0.515625, -0.45], [0.25, -0.3], [-0.0390625, -0.325], [0.296875, 0.05],
             [0.3515625, -0.075], [0.0390625, -0.275], [0.169921875, -0.23125], [0.068359375, -0.45625],
             [0.28076171875, -0.1703125], [0.20068359375, -0.1015625], [0.2376708984375, -0.250390625],
             [0.3485107421875, -0.189453125], [0.3916015625, -0.109375], [0.276153564453125, -0.21513671875],
             [0.208404541015625, -0.19599609375], [0.313484191894531, -0.1910888671875]],
    "abs": [[0.5, 0.5], [0.75, 0.5], [0.5, 0.7], [0.25, 0.7], [0.0, 0.8], [0.0, 0.6], [-0.25, 0.55], [-0.75, 0.85],
            [-1.0, 0.6], [-0.25, 0.75], [0.25, 0.45], [-0.5, 0.75], [-0.5, 0.55], [-0.625, 0.45], [-0.75, 0.75],
            [-0.375, 0.6], [-0.375, 0.4], [-0.46875, 0.6625], [-0.59375, 0.6125], [-0.4296875, 0.603125],
            [-0.3984375, 0.715625], [-0.474609375, 0.59140625], [-0.435546875, 0.53203125],
            [-0.44384765625, 0.5646484375], [-0.39892578125, 0.5763671875], [-0.4556884765625, 0.587646484375],
            [-0.4415283203125, 0.626123046875], [-0.467529296875, 0.61064453125],
            [-0.43914794921875, 0.6050048828125], [-0.45330810546875, 0.5665283203125]],
    "edge": [[0.5, 0.5], [0.75, 0.5], [0.5, 0.7], [0.75, 0.3], [0.875, 0.1], [1.0, 0.1], [1.0, -0.1], [1.0, -0.3],
             [1.0, -0.1], [1.0, -0.1], [1.0, -0.05], [1.0, 0.15], [1.0, 0.3], [1.0, 0.0375], [1.0, 0.2125],
             [1.0, 0.08125], [1.0, 0.03125], [1.0, 0.1203125], [1.0, 0.0609375], [1.0, 0.10546875]]}


def reading(spacing=150e-6, sigma_z=40e-6):
    return {"bunch_spacing": spacing, "drive_sigma_z": sigma_z, "drive_charge_fraction": 0.7,
            "screen_valid_deployed": 1.0}


@pytest.mark.parametrize("name", list(XOPT))
def test_search_is_xopts(name):
    search = simplex.nelder_mead(np.array(FIRST), {})
    points, point = [], next(search)
    for _ in XOPT[name]:
        points.append(point)
        point = search.send(COSTS[name](point))
    np.testing.assert_allclose(points, XOPT[name], rtol=0, atol=1e-12)


def test_episode_bookkeeping():
    """The first simplex: the start and one step along each control (towards +1 unless that leaves the box); the start's
    reading is its first cost. A move not made (declined) asks for the same point again; the cost is ES's; a goal change
    starts a new simplex where the beam is."""
    p = simplex.Policy(MANIFEST, [1.0, 1.5])
    e = simplex.Episode(p, GOAL, reading(170e-6), step_scale=[0.5, 0.5], net=[0.9, -0.3])
    step = 0.5 * np.asarray(MANIFEST["action_step"])
    np.testing.assert_allclose(e.state["sim"], [[0.9, -0.2], [0.9 - step[0], -0.2], [0.9, -0.2 + step[1] / 1.5]])
    assert e.state["fsim"][0] == pytest.approx(2.0) and np.isnan(e.state["fsim"][1:]).all()
    np.testing.assert_allclose(e.target, [0.9 - step[0], -0.2])
    action = p.act(e.inputs())
    np.testing.assert_allclose(action * step, [-step[0], 0.0], atol=1e-12)
    e.advance(np.zeros(2), np.zeros(2), reading(160e-6))                # declined: still asks for the same point
    np.testing.assert_allclose(e.target, [0.9 - step[0], -0.2])
    assert e.steps == 1 and e.cost == pytest.approx(1.0)
    e.advance(action, action * step, reading(160e-6))                   # reached: its cost read, the next point asked
    assert e.state["fsim"][1] == pytest.approx(1.0)
    np.testing.assert_allclose(e.target, e.state["sim"][2])
    e.set_goal({**GOAL, "bunch_spacing": 160e-6}, reading(160e-6))
    assert e.cost == pytest.approx(0.0) and not e.parked and not e.over and not e.scaled
    np.testing.assert_allclose(e.state["sim"][0], e.net / p.budget)


def test_settles_on_a_linear_beam():
    """A noiseless beam whose spacing is linear in the phases, sigma_z at its goal: from 120 um off, the simplex brings
    the cost (10 um a unit) under 0.3, moving more than one step at a time when it asks, then parks: no move after."""
    p = simplex.Policy(MANIFEST, [1.0, 1.5])
    gain, best = np.array([30e-6, 40e-6]), np.array([0.4, -0.6])         # m per deg; the phases on the goal

    def beam(net):
        return reading(150e-6 + float(gain @ (net - best)))
    net = np.zeros(2)
    e = simplex.Episode(p, GOAL, beam(net))
    costs, moves, parked_at = [e.cost], [], None
    for i in range(64):
        action = p.act(e.inputs())
        change = np.clip(action * e.step, -p.budget - net, p.budget - net)
        net = net + change
        e.advance(action, change, beam(net))
        costs.append(e.cost)
        moves.append(np.abs(change) / e.step)
        if e.parked and parked_at is None:
            parked_at = i
    assert costs[0] == pytest.approx(1.2) and min(costs) < 0.3 and np.max(moves) > 1.0
    assert parked_at is not None and np.max(moves[parked_at + 2:]) == 0.0


@needs_daq
def test_closed_loop_through_advise(armed, monkeypatch):     # noqa: F811
    """use_goal(controller="simplex") and run(): a move longer than one write is made in equal writes within the step,
    all under its proposal's number; the simplex's position is the session's net move; its settings in the log."""
    _, ledger, _ = armed
    # run() reads the start again, then the L1 point (160 um) and the L2 point (170 um, the worst: a 2-step reflection)
    start(monkeypatch, fake(154.0), fake(160.0), fake(170.0), fake(150.0))
    with pytest.raises(ValueError, match="'mbrl', 'es', 'simplex' or 'none'"):
        advise.use_goal("A", controller="pid")
    first = advise.use_goal("A", controller="simplex")
    assert first["controller"] == "simplex" and first["simplex"]["settings"] == simplex.SETTINGS
    assert advise.run(None, 1100.0, schedule=[("A", 4)]) == "the end of the schedule"
    log = [json.loads(line) for line in advise._episode["log"].read_text().splitlines()]
    proposals = [e for e in log if "made" in e]
    writes = [w for w in lines(ledger)[1:] if w["state"] == "done"]
    for p in proposals:
        np.testing.assert_allclose(np.asarray(p["inputs"][:2]) * [1.0, 1.5], p["net"], atol=1e-6)
        for kind, change, step in zip(("L1", "L2"), p["change"], p["step"]):
            mine = [w["delta"] for w in writes if w["proposal"] == p["proposal"] and w["kind"] == kind]
            assert len(mine) == int(np.ceil(abs(change) / step - 1e-9)) and sum(mine) == pytest.approx(change)
            assert all(abs(d) <= step + 1e-9 for d in mine)
    assert any(abs(c) > s for p in proposals for c, s in zip(p["change"], p["step"]))      # a multi-write move
    assert [d["decision"] for d in log if "applied" in d] == ["applied (unattended)"] * 4
    actuate.disarm()
