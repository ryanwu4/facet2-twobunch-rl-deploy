"""actuate's XTCAV toggler against a stand-in TCAV (tcav_ioc.py): the writes and klystron calls of Ryan Loney's script,
in his order and timing; rest before and after, whatever ends it. Each test runs the toggler in a child process on the
stand-in, with its cycle ten times faster."""
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from twobunch_deploy import pvs

REPO = Path(__file__).resolve().parents[1]
ON, OFF = list(pvs.TCAV_DELAYS_ON), list(pvs.TCAV_DELAYS_OFF)
ENABLE, (PAD, DPAD), PHASE = pvs.TCAV_ENABLE, pvs.TCAV_PAD_DELAYS, pvs.TCAV_PHASE_SETPOINT

CHILD = """
import json, sys, time
from pathlib import Path
from twobunch_deploy import actuate, pvs
pvs.TCAV_OFF_S, pvs.TCAV_ON_S = 0.2, 0.4
out = {}
try:
    actuate.arm("test", lps=False, tcav=ARMED)
    try:
        actuate.start_toggler()
        print("started", flush=True)
        try:
            time.sleep(SECONDS)
        finally:
            out["rest"] = actuate.stop_toggler()
    except KeyboardInterrupt:
        out["interrupted"] = True
    out["undone"] = actuate.undo_all()
    out["net"] = actuate.state()["net"]
except Exception as err:
    out["error"] = f"{type(err).__name__}: {err}"
if RECOVER:
    sys.stdin.readline()
    try:
        out["recovered"] = actuate.rest_tcav()
    except Exception as err:
        out["recover error"] = str(err)
out["now"] = actuate.tcav_rest()
if actuate.state()["armed"]:
    out["ledger"] = [json.loads(line) for line in Path(actuate._session["ledger"]).read_text().splitlines()]
print(json.dumps(out))
"""


READER = """
import json, time
from twobunch_deploy import actuate, advise, pvs, sextupoles
pvs.TCAV_OFF_S, pvs.TCAV_ON_S = 0.2, 0.4
seen = []
class Reading:
    record, path = {"reading": {"spacing_um": 150.0}}, "step"
def step(*args, **kw):
    time.sleep(0.6)
    seen.append(actuate.tcav_rest())
    if FAILS:
        raise RuntimeError("the step failed")
    return Reading()
advise.step, advise.values = step, lambda reading: [150.0]
out = {}
actuate.arm("test", lps=False, tcav=True)
read = sextupoles.lps_reader(None, 40.0, toggle=True)
try:
    out["reading"] = read()
except RuntimeError as err:
    out["error"] = str(err)
out["seen"], out["now"] = seen, actuate.tcav_rest()
out["states"] = [e["state"] for e in actuate._entries(actuate._session["ledger"])]
actuate.disarm()
print(json.dumps(out))
"""


class TCAV:
    """The stand-in's process, its log and the Channel Access / PVAccess settings that reach it."""
    def __init__(self, process, env, log):
        self.process, self.env, self.log = process, env, log

    def mode(self, name):
        self.process.stdin.write(name + "\n")
        self.process.stdin.flush()
        assert self.process.stdout.readline().strip() == "ready"
        self.log.write_text("")

    def child(self, data, seconds=2.0, armed=True, recover=False, code=CHILD):
        code = code.replace("SECONDS", str(seconds)).replace("ARMED", str(armed)).replace("RECOVER", str(recover))
        return subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True,
                                env={**os.environ, **self.env, "PYTHONPATH": str(REPO), "TWOBUNCH_DATA": str(data),
                                     "TWOBUNCH_SHIFT": "test"})

    def events(self) -> list:
        """The log: (time, "klystron" or the PV written, the value), in the order they arrived."""
        lines = [json.loads(line) for line in self.log.read_text().splitlines()]
        return [(e["time"], e["what"], e["value"]) for e in lines]


def started(child) -> None:
    while (line := child.stdout.readline()).strip() != "started":
        assert line, child.stderr.read()


def result(child) -> dict:
    """The child's last line (its json), then its exit. Its output is read by lines, not to its end: where no CA
    repeater runs yet (GitHub's runner), the first child starts one, which inherits the pipe and never closes it."""
    lines = []
    while not (lines and lines[-1].startswith("{")) and (line := child.stdout.readline()):
        lines.append(line)
    assert lines and lines[-1].startswith("{"), lines
    child.wait(timeout=120)
    return json.loads(lines[-1])


@pytest.fixture(scope="module")
def tcav(tmp_path_factory):
    ports = []
    for kind in (socket.SOCK_DGRAM, socket.SOCK_STREAM, socket.SOCK_DGRAM):
        with socket.socket(socket.AF_INET, kind) as s:
            s.bind(("127.0.0.1", 0))
            ports.append(str(s.getsockname()[1]))
    env = {"EPICS_CA_ADDR_LIST": "127.0.0.1", "EPICS_CA_AUTO_ADDR_LIST": "NO", "EPICS_CA_SERVER_PORT": ports[0],
           "EPICS_CAS_INTF_ADDR_LIST": "127.0.0.1", "EPICS_CAS_SERVER_PORT": ports[0],
           "EPICS_CAS_BEACON_ADDR_LIST": "127.0.0.1", "EPICS_CAS_AUTO_BEACON_ADDR_LIST": "NO",
           "EPICS_PVA_ADDR_LIST": "127.0.0.1", "EPICS_PVA_AUTO_ADDR_LIST": "NO", "EPICS_PVA_SERVER_PORT": ports[1],
           "EPICS_PVA_BROADCAST_PORT": ports[2], "EPICS_PVAS_INTF_ADDR_LIST": "127.0.0.1",
           "EPICS_PVAS_SERVER_PORT": ports[1], "EPICS_PVAS_BROADCAST_PORT": ports[2]}
    log = tmp_path_factory.mktemp("tcav") / "log.jsonl"
    process = subprocess.Popen([sys.executable, REPO / "tests/tcav_ioc.py", log], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, text=True, env={**os.environ, **env, "PYTHONPATH": str(REPO)})
    try:
        stand_in = TCAV(process, env, log)
        stand_in.mode("ok")
        yield stand_in
    finally:
        process.kill()
        process.wait()


def switches(events) -> list:
    """The log's entries grouped in fives, each a switch: (time of its last write, {what: value})."""
    assert len(events) % 5 == 0, events
    return [(events[i + 4][0], {what: value for _, what, value in events[i:i + 5]}) for i in range(0, len(events), 5)]


def test_cycle_is_the_scripts(tcav, tmp_path):
    """Two seconds of toggling from rest: the script's start (on at +90), then off / -90 / off / +90 with the phase
    setpoint already at the next polarity in each off window, each switch the klystron call first and then the enable,
    the PAD delays and the setpoint in that order; the windows last as long as the script's waits; the exit writes
    then the klystron off; the TCAV at rest, the start and the stop in the ledger and nothing for undo_all()."""
    tcav.mode("ok")
    got = result(tcav.child(tmp_path))
    assert "error" not in got and got["rest"]["at rest"] and got["now"]["at rest"], got
    events = tcav.events()
    order = [what for _, what, _ in events]
    assert order[:-5] == ["klystron", ENABLE, PAD, DPAD, PHASE] * (len(order) // 5 - 1)
    # the exit: the four writes, sent without waiting, and the klystron call after them (it can arrive among them)
    assert sorted(order[-5:]) == sorted([ENABLE, PAD, DPAD, PHASE, "klystron"])
    assert [what for what in order[-5:] if what != "klystron"] == [ENABLE, PAD, DPAD, PHASE]
    states = switches(events)
    on = lambda phase: {"klystron": 1, ENABLE: 1, PAD: ON[0], DPAD: ON[1], PHASE: phase}
    off = lambda phase: {"klystron": 0, ENABLE: 0, PAD: OFF[0], DPAD: OFF[1], PHASE: phase}
    cycle = [off(-90.0), on(-90.0), off(90.0), on(90.0)]
    expected = [on(90.0)] + [cycle[i % 4] for i in range(len(states) - 2)]
    assert [s for _, s in states[:-1]] == expected and len(states) >= 6
    assert states[-1][1] == {"klystron": 0, ENABLE: 0, PAD: ON[0], DPAD: ON[1], PHASE: 90.0}
    lasted = [b[0] - a[0] for a, b in zip(states[:-2], states[1:-1])]
    for seconds, state in zip(lasted, expected):
        assert -0.05 < seconds - (0.4 if state[ENABLE] else 0.2) < 0.3          # never shorter; longer on a busy host
    assert [e["state"] for e in got["ledger"][1:]] == ["started", "stopped"] and got["ledger"][0]["tcav"] is True
    assert got["ledger"][1]["tcav"]["at rest"] and got["ledger"][2]["errors"] == []
    assert got["undone"] == [] and got["net"] == {}


def test_refused_unless_armed_for_it_and_at_rest(tcav, tmp_path):
    """Not armed with tcav=True, or the TCAV not at rest (another toggler in its off window): refused, nothing
    written."""
    tcav.mode("ok")
    got = result(tcav.child(tmp_path / "a", armed=False))
    assert "nothing to arm" in got["error"] and tcav.events() == []
    tcav.mode("busy")
    got = result(tcav.child(tmp_path / "b"))
    assert "not at rest" in got["error"] and tcav.events() == [] and not got["now"]["at rest"]


def test_ctrl_c_ends_at_rest(tcav, tmp_path):
    """Ctrl-C while it toggles (as in an LPS reading): the stop still runs to its end, and the TCAV is at rest."""
    tcav.mode("ok")
    child = tcav.child(tmp_path, seconds=30)
    started(child)
    time.sleep(0.7)
    child.send_signal(signal.SIGINT)
    got = result(child)
    assert got.get("interrupted") and got["now"]["at rest"], got
    assert [e["state"] for e in got["ledger"][1:]] == ["started", "stopped"]
    assert ("klystron", 0) in [e[1:] for e in tcav.events()[-5:]]


def test_failed_klystron_call(tcav, tmp_path):
    """The klystron call refused: the thread stops at the first call and makes the exit writes; stop_toggler() raises
    with the errors; rest_tcav() then brings the TCAV to rest once the call works again."""
    tcav.mode("ok")
    child = tcav.child(tmp_path, seconds=1.0, recover=True)
    started(child)
    tcav.process.stdin.write("fail\n")
    tcav.process.stdin.flush()
    assert tcav.process.stdout.readline().strip() == "ready"
    time.sleep(1.5)                                         # the child's stop has raised by now
    tcav.process.stdin.write("ok\n")
    tcav.process.stdin.flush()
    assert tcav.process.stdout.readline().strip() == "ready"
    child.stdin.write("\n")
    child.stdin.flush()
    got = result(child)
    assert "stopped badly" in got["error"] and "refused" in got["error"], got
    assert got["recovered"]["at rest"] and got["now"]["at rest"]
    assert [e["state"] for e in got["ledger"][1:]] == ["started", "stopped", "rest"] and got["ledger"][2]["errors"]


@pytest.mark.parametrize("fails", [False, True])
def test_lps_reader_toggles(tcav, tmp_path, fails):
    """sextupoles.lps_reader(toggle=True): the toggler runs during the LPS step (the TCAV not at rest) and the TCAV is
    at rest when the reading returns, or when the step raised."""
    tcav.mode("ok")
    got = result(tcav.child(tmp_path, code=READER.replace("FAILS", str(fails))))
    assert not got["seen"][0]["at rest"] and got["now"]["at rest"] and got["states"] == ["started", "stopped"], got
    assert got.get("error") == "the step failed" if fails else got["reading"] == {"spacing_um": 150.0, "path": "step"}
    assert ("klystron", 0) in [e[1:] for e in tcav.events()[-5:]]


def test_disarm_stops_it(tcav, tmp_path):
    """disarm() while the toggler runs: stopped first, the TCAV at rest, the stop in the ledger."""
    tcav.mode("ok")
    code = CHILD.replace("time.sleep(SECONDS)", "actuate.disarm()").replace(
        'out["rest"] = actuate.stop_toggler()', 'out["rest"] = actuate.tcav_rest()').replace(
        'out["undone"] = actuate.undo_all()', "pass").replace('out["net"] = actuate.state()["net"]', "pass")
    got = result(tcav.child(tmp_path, code=code))
    assert "error" not in got and got["rest"]["at rest"] and ("klystron", 0) in [e[1:] for e in tcav.events()[-5:]]
    [ledger] = tmp_path.glob("test/logs/ledger_*.jsonl")
    assert [json.loads(line)["state"] for line in ledger.read_text().splitlines()[1:]] == ["started", "stopped"]


def test_on_beam_pv_silent(tcav, tmp_path):
    """The klystron's on-beam PV doesn't answer at all (12-16: it is read for the record only): the toggler starts,
    toggles and stops as usual, the TCAV at rest, the PV recorded as None."""
    tcav.mode("ok")
    code = CHILD.replace('pvs.TCAV_OFF_S, pvs.TCAV_ON_S = 0.2, 0.4', """pvs.TCAV_OFF_S, pvs.TCAV_ON_S = 0.2, 0.4
from twobunch_deploy import machine
real_get = machine.get
def get(name, as_string=False):
    if name == pvs.TCAV_ON_BEAM:
        raise TimeoutError("no answer from " + name)
    return real_get(name, as_string=as_string)
machine.get = get""")
    got = result(tcav.child(tmp_path, code=code))
    assert "error" not in got and got["rest"]["at rest"] and got["now"]["at rest"], got
    assert got["rest"]["on beam"] is None and got["ledger"][1]["tcav"]["on beam"] is None
    assert [e["state"] for e in got["ledger"][1:]] == ["started", "stopped"] and got["ledger"][2]["errors"] == []


def test_stop_when_a_read_does_not_answer(tcav, tmp_path):
    """The TCAV's amplitude doesn't answer at the stop: the exit writes are made, the stop is in the ledger with the
    read's error, and stop_toggler() raises."""
    tcav.mode("ok")
    code = CHILD.replace('pvs.TCAV_OFF_S, pvs.TCAV_ON_S = 0.2, 0.4', """pvs.TCAV_OFF_S, pvs.TCAV_ON_S = 0.2, 0.4
from twobunch_deploy import machine
real_get, actuate.TOGGLER_STOP_S, silent = machine.get, 1.0, []
def get(name, as_string=False):
    if silent and name == pvs.TCAV_AMPLITUDE:
        raise TimeoutError("no answer from " + name)
    return real_get(name, as_string=as_string)
machine.get = get""").replace("time.sleep(SECONDS)", "time.sleep(SECONDS); silent.append(1)").replace(
        'out["now"] = actuate.tcav_rest()', 'silent.clear(); out["now"] = actuate.tcav_rest()')
    got = result(tcav.child(tmp_path, seconds=1.0, code=code))
    assert "stopped badly" in got["error"] and "no answer from" in got["error"] and got["now"]["at rest"], got
    assert [e["state"] for e in got["ledger"][1:]] == ["started", "stopped"] and "error" in got["ledger"][2]["tcav"]
    assert ("klystron", 0) in [e[1:] for e in tcav.events()[-5:]]
