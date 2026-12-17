"""sx_rl.py against the reference corrections its policy was exported with (the sim's runner, 2026-12-14_sextupole_rl):
every proposal replays to 1e-9, next_move() equals the running proposer, and a move stays within the bounds."""
import json

import numpy as np
import pytest

from twobunch_deploy import sextupoles, sx_rl

POLICIES = ["sx_movers_kalman_v2", "sx_movers_net_m7", "sx_movers_scratch_v1", "sx_movers_scratch_v2",
            "sx_movers_sign_v1"]     # Kalman alone; + network; network alone (x2); network alone + the S1 signs of its R
CASES = [(p, prior) for p in POLICIES for prior in ("", "_gridprior")       # prior "": the picked state's model;
         if (sx_rl.POLICIES / p / f"reference{prior}.json").exists()]      # "_gridprior": R_model None


def episodes(policy, prior=""):
    return json.loads((sx_rl.POLICIES / policy / f"reference{prior}.json").read_text())["episodes"]


@pytest.mark.parametrize("policy", POLICIES)
def test_manifest_matches_the_deploy_module(policy):
    m = json.loads((sx_rl.POLICIES / policy / "policy.json").read_text())
    assert m["axes"] == list(sextupoles.AXES) and m["features"] == sextupoles.FEATURES
    assert np.allclose(m["weights"], sextupoles.scale({"wit": 0.0033, "dri": 0.0072}))


@pytest.mark.parametrize("policy,prior", CASES)
@pytest.mark.parametrize("k", range(6))
def test_replays_the_reference(policy, k, prior):
    ep = episodes(policy, prior)[k]
    p = sx_rl.Proposer(policy, ep["R_model"], ep["noise"])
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
            nm = sx_rl.next_move(policy, ep["R_model"], ep["noise"], target, steps, a["f"], a["x"], a["lo"], a["hi"])
            assert np.allclose([nm[ax] for ax in sextupoles.AXES], c["out"], atol=1e-9)
            assert np.all(a["x"] + dx >= a["lo"] - 1e-9) and np.all(a["x"] + dx <= a["hi"] + 1e-9)
            assert np.all(np.abs(dx) <= 0.3 + 1e-9)
            proposals += 1
        else:
            p.observe(a["dx"], a["df"], bool(a["worse"]))
            steps.append(("move", a["dx"], a["df"], bool(a["worse"])))
    assert proposals > 0


def test_sign_policy_needs_a_response():
    with pytest.raises(ValueError, match="calibration"):
        sx_rl.Proposer("sx_movers_sign_v1", None, np.ones(len(sextupoles.FEATURES)))


def test_trained_on_a_calibration(monkeypatch, capsys):
    """A policy that carries a response (grid_prior.npz) counts as trained on a calibration with that response only,
    and only while its reference corrections replay."""
    name = "sx_movers_scratch_v2"
    with np.load(sx_rl.POLICIES / name / "grid_prior.npz") as g:
        R = g["R"]
    assert sx_rl.trained_on(name, {"R": R.tolist()}) == name and "replay here" in capsys.readouterr().out
    for other in (R * 1.01, R[:, :6]):                          # another night's; an axis left out
        with pytest.raises(ValueError, match="not trained on this calibration"):
            sx_rl.trained_on(name, {"R": other.tolist()})
    propose = sx_rl.Proposer.propose
    monkeypatch.setattr(sx_rl.Proposer, "propose", lambda self, *a: propose(self, *a) + 1e-6)
    with pytest.raises(ValueError, match="replay here 1.0e-06 mm off"):
        sx_rl.trained_on(name, {"R": R.tolist()})
