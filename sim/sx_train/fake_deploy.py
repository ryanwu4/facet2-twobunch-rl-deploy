"""The deploy module's correct() / calibrate() / where() / go_to(), unchanged, on the simulated beam.

twobunch_deploy.sextupoles is loaded from this checkout as is (or from another: SX_DEPLOY_SRC), inside a stand-in
package whose `actuate` and `session` are the fakes below (pvs is the real one): writes go to the Plant with the deploy
module's own checks (one step per write, the net budget per mover, the absolute limit, the S2 x movers never the same
way), records go nowhere, and prompts are refused (approve=False is always passed). The simulated movers have no cams.
gate.replica_check() compares the training's loop (trials.loop) with this correct() trial for trial, so a changed
correct() can't slip into a training or gate run unnoticed.
"""
from __future__ import annotations

import ast
import contextlib
import hashlib
import importlib.util
import io
import sys
import types
from pathlib import Path

import numpy as np

import common as C

import os
SRC = Path(os.environ["SX_DEPLOY_SRC"]) if os.environ.get("SX_DEPLOY_SRC") else C.DEPLOY / "twobunch_deploy"
LIVE_HASHES: dict = {}    # the loaded sextupoles.py's functions and constants, hashed (kept in a gate's summary)


def source_hashes(path) -> dict:
    src = open(path).read()
    out = {}
    for n in ast.parse(src).body:
        if isinstance(n, ast.FunctionDef):
            out[n.name] = hashlib.sha256(ast.get_source_segment(src, n).encode()).hexdigest()[:12]
        elif isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id.isupper():
            out[n.targets[0].id] = hashlib.sha256(ast.get_source_segment(src, n).encode()).hexdigest()[:12]
    return out


class FakeActuate(types.ModuleType):
    MOVER_TOL = 0.1

    def __init__(self):
        super().__init__("twobunch_deploy.actuate")
        self.plant = None

    def attach(self, plant, net_movers: np.ndarray, absolute: dict | None = None, limits: dict | None = None):
        self.plant = plant
        self.net = {m: float(v) for m, v in zip(C.MOVERS, net_movers)}
        self.abs0 = {m: (absolute or C.ARM_ABS)[m] - self.net[m] for m in C.MOVERS}    # setpoints at arm
        self.limits = {"reach": 0.0, **(limits or C.MOVER_LIMITS)}

    def state(self):
        return {"armed": True, "net_kinds": None, "write": {"mover": dict(self.limits)}, "net": {"mover": dict(self.net)},
                "ledger": "sim"}

    # the simulated movers have no cams: every setpoint is in reach (the plants the policies train on don't model them;
    # on the machine correct() clips a policy's move to the cams' room like any other proposer's)
    @staticmethod
    def mover_rolls():
        return {m: 0.0 for m in sorted({m.split("_")[0] for m in C.MOVERS})}

    @staticmethod
    def cam_arguments(x, y, roll_mrad=0.0):
        return [0.0, 0.0, 0.0]

    @staticmethod
    def cam_margin(x, y, roll_mrad=0.0):
        return -np.inf

    def mover_setpoints(self):
        return {m: self.abs0[m] + self.net[m] for m in C.MOVERS}

    def move_movers(self, delta: dict, proposal=None, common: bool = False):
        delta = {a: float(d) for a, d in delta.items() if d != 0}
        for k, d in delta.items():
            if abs(d) > self.limits["step"] + 1e-9:
                raise ValueError(f"{k} {d} past one step")
            if abs(self.net[k] + d) > self.limits["budget"] + 1e-9:
                raise ValueError(f"{k} past the budget")
            if abs(self.abs0[k] + self.net[k] + d) > self.limits["absolute"] + 1e-9:
                raise ValueError(f"{k} past the absolute limit")
        if not common and delta.get("S2EL_x", 0) * delta.get("S2ER_x", 0) > 0:
            raise ValueError("S2 x movers the same way")
        for k, d in delta.items():
            self.net[k] += d
        self.plant.write_movers(np.array([delta.get(m, 0.0) for m in C.MOVERS]))
        return {"delta": delta}


class FakeSession(types.ModuleType):
    def __init__(self):
        super().__init__("twobunch_deploy.session")

    @staticmethod
    def save_record(*_a, **_k):
        return "sim"

    @staticmethod
    def relative(p):
        return str(p)

    @staticmethod
    def new_path(*_a, **_k):
        class _Null:
            def write_text(self, *_a, **_k):
                return 0
        return _Null()


def _load():
    global LIVE_HASHES
    LIVE_HASHES = source_hashes(SRC / "sextupoles.py")
    pkg = types.ModuleType("twobunch_deploy_sim")
    pkg.__path__ = [str(SRC)]
    sys.modules["twobunch_deploy_sim"] = pkg
    spec = importlib.util.spec_from_file_location("twobunch_deploy_sim.pvs", SRC / "pvs.py")
    pvs = importlib.util.module_from_spec(spec)
    sys.modules["twobunch_deploy_sim.pvs"] = pvs
    spec.loader.exec_module(pvs)
    act, ses = FakeActuate(), FakeSession()
    sys.modules["twobunch_deploy_sim.actuate"], sys.modules["twobunch_deploy_sim.session"] = act, ses
    pkg.actuate, pkg.session, pkg.pvs = act, ses, pvs
    spec = importlib.util.spec_from_file_location("twobunch_deploy_sim.sextupoles", SRC / "sextupoles.py")
    sx = importlib.util.module_from_spec(spec)
    sys.modules["twobunch_deploy_sim.sextupoles"] = sx
    spec.loader.exec_module(sx)
    assert sx.FEATURES == C.FEATURES and list(sx.AXES) == C.AXIS_NAMES and sx.MAX_SCANS == C.MAX_SCANS
    assert np.allclose(sx.scale(C.SDELTA), C.W)
    return sx, act


SX, ACT = _load()


class FakeClock:
    """time.time() for calibrate()'s drift fit: the plant's minutes, in seconds."""

    def __init__(self, plant):
        self.plant = plant

    def time(self):
        return self.plant.t * 60.0


@contextlib.contextmanager
def quiet():
    with contextlib.redirect_stdout(io.StringIO()):
        yield
