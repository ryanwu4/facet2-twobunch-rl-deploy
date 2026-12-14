"""sx_rl.py against the reference corrections its policy was exported with (the sim's runner, 2026-12-14_sextupole_rl):
every proposal replays to 1e-9, next_move() equals the running proposer, and a move stays within the bounds."""
import json

import numpy as np
import pytest

from twobunch_deploy import sextupoles, sx_rl

POLICY = "sx_movers_kalman_v2"


def episodes():
    return json.loads((sx_rl.POLICIES / POLICY / "reference.json").read_text())["episodes"]


def test_manifest_matches_the_deploy_module():
    m = json.loads((sx_rl.POLICIES / POLICY / "policy.json").read_text())
    assert m["axes"] == list(sextupoles.AXES) and m["features"] == sextupoles.FEATURES
    assert np.allclose(m["weights"], sextupoles.scale({"wit": 0.0033, "dri": 0.0072}))


@pytest.mark.parametrize("k", range(6))
def test_replays_the_reference(k):
    ep = episodes()[k]
    p = sx_rl.Proposer(POLICY, ep["R_model"], ep["noise"])
    steps, proposals = [], 0
    for c in ep["calls"]:
        a = {key: np.array(v) for key, v in c["args"].items()}
        if c["call"] == "start":
            p.start(a["f"], a["target"])
            steps.append(("start", a["f"]))
            target = a["target"]
        elif c["call"] == "again":
            p.again()
            steps.append(("again",))
        elif c["call"] == "propose":
            dx = p.propose(a["f"], a["x"], a["lo"], a["hi"])
            assert np.allclose(dx, c["out"], atol=1e-9)
            nm = sx_rl.next_move(POLICY, ep["R_model"], ep["noise"], target, steps, a["f"], a["x"], a["lo"], a["hi"])
            assert np.allclose([nm[ax] for ax in sextupoles.AXES], c["out"], atol=1e-9)
            assert np.all(a["x"] + dx >= a["lo"] - 1e-9) and np.all(a["x"] + dx <= a["hi"] + 1e-9)
            assert np.all(np.abs(dx) <= 0.3 + 1e-9)
            proposals += 1
        else:
            p.observe(a["dx"], a["df"], bool(a["worse"]))
            steps.append(("move", a["dx"], a["df"], bool(a["worse"])))
    assert proposals > 0
