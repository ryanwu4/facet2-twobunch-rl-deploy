"""Writes to the machine (v2). The only module that writes: tests/test_read_only.py forbids write calls everywhere
else, and here allows them only in put_preq(), turn_knob(), put_movers(), trim_strengths(), put_tcav() and
switch_klystron().

- arm(), disarm(), move_l1(), move_l2(), undo_all(), state(); pvaccess_version() for the session's record
- start_toggler(), stop_toggler(), toggling(), tcav_rest(), rest_tcav(): the XTCAV toggler (12-17)
- episode, for advise.py: manual moves are refused while an episode runs (its moves come from advise.apply(), with
  the proposal's number in the ledger)
- held_interrupt(): Ctrl-C during a write is held until the write and its readback check finish
- arm(..., external=["L1"]) (12-01): for the hold under a slow detune, ops may move L1's PREQs while we write; their
  changes are logged and accepted, not refused, and undo_all() reverses only our own moves

What can be written is in pvs: the two L1 phase setpoints (PREQ, absolute) and the L2 phase multiknob (a delta), each
write at most one policy action, and the net move per armed session within a budget. For the sextupole block (12-17):
the BC20 sextupole movers' setpoints (pvs.MOVER_AXES; each write waits for the pots to follow) and four sextupole
strengths (pvs.STRENGTHS, trimmed through the magnet service; each write checks BACT), each within pvs.SEXT_WRITE's
limits per axis or magnet, never both S2 x movers in the same direction unless asked (it changes BC20's R56), and every
mover setpoint, on the way too, inside its cams' reach (cam_margin).
arm(..., movers=..., strengths=...) arms them beside L1 and L2 (or alone, lps=False), in the same ledger, so one
undo_all() reverses every kind, newest first. The XTCAV toggler (12-17): arm(..., tcav=True), then start_toggler() /
stop_toggler() make Ryan Loney's toggler's writes from a background thread, for the LPS readings of the sextupole block
(sextupoles.lps_reader); the TCAV must be at rest before and is brought back to rest after. Nothing is written before
arm(),
which takes a lock (one armed session at a time, across processes) and checks that PREQ's feedback is off. Every write
goes in the session's ledger (logs/ledger_<time>.jsonl in the shift's folder, session.py), once before it is sent and
once after its readback check. undo_all() reverses a ledger's writes from any process, so a session that died can be
undone.
"""
from __future__ import annotations

import contextlib
import datetime
import functools
import importlib.metadata
import json
import math
import os
import signal
import socket
import threading
import time
from pathlib import Path

from . import machine, pvs, session

QUIET_S = 10.0          # arm() refuses if PREQ updated in this long: its feedback is still on
L1_TOL = 1e-3           # deg: a PREQ must read back the value written to it within this
L2_TOL = 0.01           # deg: each subbooster setpoint must move by the multiknob's delta within this. The L2 checks
                        # read the setpoints the knob sets (on 11-06 its 0.3 deg staircase and the undo landed within
                        # 0.0002 deg), never a phase readback: ops trust those to a few tenths of a degree (12-01),
                        # which couldn't tell a 0.3 deg move from none
READ_TRIES = 3          # a setpoint or readback read around a write, 2 s each (machine.get), before it gives up
KNOB_TIMEOUT_S = 10.0   # the multiknob call
KNOB_SETTLE_S = 5.0     # the subbooster setpoints reach the gateway about once a second: wait at most this long
UNDO_PAUSE_S = 1.0      # between undo_all()'s writes, so the setpoints step back at a pace the feedbacks can follow
SETPOINT_TOL = 1e-4     # mm: a mover setpoint must read back the value written to it within this
MOVER_TOL = 0.1         # mm: a mover has arrived when its pot reads the setpoint within this (Sergei's tolerance)
MOVER_TIMEOUT_S = 30.0  # a mover whose pot doesn't arrive in this long: the GUI isn't in SERVER mode, or it's stuck
MOVER_SETTLE_S = 2.0    # after the last pot arrives (Sergei's settle)
POT_OFFSET_MM = {}      # axis: known pot - setpoint offset, mm (e.g. S1EL_x -0.105 when its pot slipped, 11-19)
STRENGTH_TOL = 1.0      # kG, or STRENGTH_TOL_FRAC of the change if larger: BACT must change as BDES did (its own
STRENGTH_TOL_FRAC = 0.02    # offset from BDES stays: on 12-14 S2ER's BACT read -2995.5 at BDES -3000)
STRENGTH_SETPOINT_TOL = 1e-3    # kG: a BDES must read back the value asked within this
STRENGTH_READBACK_S = 10.0  # SLC values reach the gateway about once a second: wait this long for BDES, then BACT
STRENGTH_TIMEOUT_S = 30.0   # the magnet service call, which returns when the trim is done
STRENGTH_SETTLE_S = 20.0    # after the trim, for the field (Yiheng's SETTLE_TIME_K)
TCAV_REST_MV = 1.0          # the XTCAV is off below this amplitude (as slicescan.TCAV_OFF_MV; about 0.02 MV at rest)
KLYSTRON_TIMEOUT_S = 5.0    # the klystron call (p4p's default, which the script's call takes)
TOGGLER_STOP_S = 20.0       # stop_toggler() waits this long for the toggler's thread, then as long for the rest state

_session: dict | None = None    # this process's armed session: name, ledger, multiknob connection, limits
writes = 0                      # writes this process has sent, in any session (advise.py checks readings against it)
episode: str | None = None      # the goal of the episode advise.py is running: manual moves are refused meanwhile
_holding = False                # held_interrupt() is holding Ctrl-C
_toggler: dict | None = None    # the running XTCAV toggler: its thread, its stop event and the errors it met


def lock_path() -> Path:
    return session.DATA / "armed.lock"


class NotArrived(RuntimeError):
    """A mover's pot or a strength's BACT didn't reach its new setpoint in time: the write is done and in the ledger
    (undo_all reverses it), the session stays armed, and the operator decides."""


def arm(name: str, budget: dict | None = None, step_scale: dict | None = None, external: list | None = None,
        movers: dict | bool | None = None, strengths: dict | bool | None = None, lps: bool = True,
        tcav: bool = False) -> dict:
    """Arm this process to write, as `name`, with the session's `budget` (net move per kind, deg; default pvs.WRITE's)
    and `step_scale` (per kind, within pvs.STEP_SCALE; default 1): the largest write is pvs.WRITE's step times it. Take
    the lock, check that PREQ's feedback is off (no PREQ update in QUIET_S), read the starting setpoints and open a
    ledger with them and the session's limits as its first line, which is returned.

    `external`: the kinds someone else may move while we write (12-01: ops detuning L1 slowly by its PREQs, for the
    hold under a changing machine). For them the PREQ check is skipped, and a move or undo that finds the setpoints
    changed since our last write logs the change as an "external" ledger line and goes on from there, instead of
    disarming. The budget counts only our writes. Nothing tells such a change from a feedback left on (Ryan: no cap).

    `movers`, `strengths` (12-17): also arm the sextupole movers / strengths, with pvs.SEXT_WRITE's limits (True) or
    those given (a dict of step, budget and, for movers, absolute and reach). `lps=False` arms only them: no L1 / L2
    writes and no PREQ check (the sextupole block may run with the bunch-length feedbacks on). `tcav` (12-17): this
    session may also run the XTCAV toggler (start_toggler).

    Refuses if this process is armed already, if a running process holds the lock, or if PREQ updated. A lock left by
    a process that no longer runs on this host is taken over, saying so: then undo_all() can reverse its ledger.
    """
    global _session
    if _session is not None:
        raise RuntimeError(f"already armed, as {_session['name']}")
    external = list(external or [])
    if set(budget or {}) - set(pvs.WRITE) or set(step_scale or {}) - set(pvs.WRITE) or set(external) - set(pvs.WRITE):
        raise ValueError(f"budget, step_scale and external take the kinds {list(pvs.WRITE)}")
    scale = {k: float((step_scale or {}).get(k, 1.0)) for k in pvs.WRITE}
    if not all(pvs.STEP_SCALE[0] <= v <= pvs.STEP_SCALE[1] for v in scale.values()):
        raise ValueError(f"step setting {scale} outside {pvs.STEP_SCALE}")
    budget = {k: float((budget or {}).get(k, pvs.WRITE[k]["budget"])) for k in pvs.WRITE}
    write = {k: {"step": pvs.WRITE[k]["step"] * scale[k], "budget": budget[k]} for k in pvs.WRITE} if lps else {}
    for kind, limits in (("mover", movers), ("strength", strengths)):
        if limits:
            extra = set(limits if isinstance(limits, dict) else {}) - set(pvs.SEXT_WRITE[kind])
            if extra:
                raise ValueError(f"{kind} limits take {list(pvs.SEXT_WRITE[kind])}, not {sorted(extra)}")
            write[kind] = {**pvs.SEXT_WRITE[kind], **(limits if isinstance(limits, dict) else {})}
    if not write and not tcav:
        raise ValueError("nothing to arm: lps=False and no movers, strengths or tcav")
    if lock_path().exists():
        held = json.loads(lock_path().read_text())
        if held["host"] != socket.gethostname() or _running(held["pid"]):
            raise RuntimeError(f"armed by {held['name']} (pid {held['pid']} on {held['host']}) since {held['time']}")
        print(f"taking over the lock {held['name']} left (pid {held['pid']} no longer runs); "
              f"its ledger: {held['ledger']}")
    if not lps:
        print("L1 and L2 not armed: the PREQ feedback check is skipped")
    elif "L1" in external:
        print("L1 external: the PREQ feedback check is skipped; PREQ changes by others are logged and accepted")
    else:
        with machine.updates(pvs.L1_SETPOINTS) as updates:
            time.sleep(QUIET_S)
        moved = len(updates) - len(pvs.L1_SETPOINTS)        # a monitor's first update is the current value
        if moved:
            raise RuntimeError(f"PREQ updated {moved} times in {QUIET_S:.0f} s: its feedback is on")
    now = datetime.datetime.now()
    ledger = session.new_path("logs", "ledger", ".jsonl").resolve()
    first = {"armed": name, "time": now.isoformat(timespec="seconds"), "pid": os.getpid(),
             "host": socket.gethostname(), "write": write, "step_scale": scale, "external": external,
             "multiknob": pvs.MULTIKNOB, "tcav": tcav,
             "p4p": pvaccess_version(),
             "start": {n: machine.get(n) for n in [*pvs.L1_SETPOINTS, *pvs.MULTIKNOB_MOVES]} if lps else {}}
    if "mover" in write:
        first["start_movers"] = _read_kind("mover", list(pvs.MOVER_AXES))
        first["start_pots"] = {a: machine.get(pvs.MOVER_AXES[a][1]) for a in pvs.MOVER_AXES}
        first["pot_offsets"] = {a: first["start_pots"][a] - first["start_movers"][a] for a in pvs.MOVER_AXES}
        far = {a: round(d, 3) for a, d in first["pot_offsets"].items() if abs(d) > MOVER_TOL}
        if far:
            print(f"pots more than {MOVER_TOL} mm from their setpoints at arm: {far} (taken as their offsets)")
    if "strength" in write:
        first["start_strengths"] = _read_kind("strength", list(pvs.STRENGTHS))
        first["start_bact"] = {m: machine.get(pvs.STRENGTHS[m][1]) for m in pvs.STRENGTHS}
    with open(ledger, "x") as f:                            # never over an existing ledger
        print(json.dumps(first), file=f)
    lock_path().write_text(json.dumps({"name": name, "pid": os.getpid(), "host": socket.gethostname(),
                                       "time": first["time"], "ledger": session.relative(ledger)}))
    _session = {"name": name, "ledger": ledger, "knob": None, "magnets": None, "write": write, "step_scale": scale,
                "external": external, "pot_offsets": first.get("pot_offsets"), "tcav": tcav}
    return first


def disarm() -> None:
    """Stop writing from this process: stop the XTCAV toggler if it runs, close the session's multiknob connection and
    release the lock."""
    global _session
    try:
        if _toggler is not None:
            stop_toggler()
    finally:
        for connection in ("knob", "magnets"):
            if _session is not None and _session[connection] is not None:
                _session[connection].close()
        if _session is not None and lock_path().exists() and json.loads(lock_path().read_text())["pid"] == os.getpid():
            lock_path().unlink()
        _session = None


def move_l1(delta: float, proposal: int | None = None) -> dict:
    """Move L1 by `delta` deg: both PREQs to their current values plus `delta`. Refuses unless armed, within one action
    and the budget, and unless both PREQs still read what this session last wrote (or found at arm()): otherwise a
    feedback or someone else moved them, and it disarms (unless armed with L1 external: then logged, and the move goes
    on from there). While an episode runs only advise.apply() moves, giving the `proposal` it applies. Returns the
    ledger entry."""
    _manual(proposal)
    _check("L1", delta)
    before = _read(pvs.L1_SETPOINTS)
    _others("L1", before)
    return _write_l1(delta, before, {n: v + delta for n, v in before.items()}, proposal=proposal)


def move_l2(delta: float, proposal: int | None = None) -> dict:
    """Move L2 by `delta` deg through the multiknob. Refuses unless armed, within one action and the budget, and unless
    the LI12-14 subbooster setpoints still read what this session last left (or found at arm()); otherwise it
    disarms (unless armed with L2 external, as for move_l1()). While an episode runs only advise.apply() moves, as for
    move_l1(). Returns the ledger entry."""
    _manual(proposal)
    _check("L2", delta)
    before = _read(pvs.MULTIKNOB_MOVES)
    _others("L2", before)
    return _write_l2(delta, before, proposal=proposal)


def move_movers(delta: dict, proposal: int | None = None, common: bool = False) -> dict:
    """Move sextupole movers by `delta` ({axis: mm}, axes of pvs.MOVER_AXES), all in one write: each setpoint to its
    current value plus its delta, then wait for the pots. Refuses unless armed with movers, each change within one step,
    each axis's net change within the budget and its setpoint within the absolute limit, both S2 x movers not moved
    the same way (BC20's R56) unless `common` (the coupling pair), and each magnet's new setpoint and the two it passes
    on the way (x and y are written one after the other) inside its cams' reach at its roll; and unless every setpoint
    still reads what this session last left (or found at arm()), else someone moved one in the GUI and it disarms. A
    move larger than a step is the caller's to split. Raises NotArrived, the write done and logged, if a pot doesn't
    follow. While an episode runs, refused unless its `proposal` is given. Returns the ledger entry."""
    _manual(proposal)
    delta = {a: float(d) for a, d in delta.items() if d != 0}
    _check_sext("mover", delta, common)
    before = _read_kind("mover", list(pvs.MOVER_AXES))
    _others_sext("mover", before)
    return _write_movers(delta, {a: before[a] for a in delta}, {a: before[a] + d for a, d in delta.items()},
                         proposal=proposal)


def move_strengths(delta: dict, proposal: int | None = None) -> dict:
    """Change sextupole strengths by `delta` ({magnet: kG}, magnets of pvs.STRENGTHS), all in one trim: each BDES to
    its current value plus its delta, then check BACT. Refuses as move_movers() does (armed with strengths, one step per
    magnet, net within the budget, setpoints where this session left them). Raises NotArrived, the write done and logged,
    if a BACT doesn't follow; disarms if the BDES didn't change as asked. Returns the ledger entry."""
    _manual(proposal)
    delta = {m: float(d) for m, d in delta.items() if d != 0}
    _check_sext("strength", delta)
    before = _read_kind("strength", list(pvs.STRENGTHS))
    _others_sext("strength", before)
    return _write_strengths(delta, {m: before[m] for m in delta}, {m: before[m] + d for m, d in delta.items()},
                            proposal=proposal)


def undo_all(ledger: str | Path | None = None, kinds: tuple | None = None) -> list[dict]:
    """Reverse the writes in `ledger` (this session's if None; a path as a lock or a record names it, relative to the
    records directory, or absolute), newest first, through the same checks as a move; the
    reversals go in this session's ledger, each naming the write it reverses. Each L1 write is undone only if both
    PREQs still read its after values (they are set back to its before values), each L2 write only if the subbooster
    setpoints still read its after values (the knob turns by minus its delta). For a kind this session was armed with
    as external, each write is reversed by minus its delta from wherever the setpoints are, so others' changes stay
    (logged first, as in a move). Writes that a ledger already records as
    reversed are skipped, so undo_all() can be run again after stopping part way. Only completed writes are reversed:
    one that ended as "mismatch" or "not applied" disarmed the session, and its ledger lines show what moved, for ops
    to restore by hand. The reversals are UNDO_PAUSE_S apart. Needs this process armed; ends a running episode.
    `kinds` (12-17): reverse only writes of these kinds, e.g. ("L1", "L2") for an LPS trial while the sextupoles stay
    where the sextupole block left them. Returns the reversals' ledger entries."""
    global episode
    if _session is None:
        raise RuntimeError("not armed")
    if episode is not None:
        print(f"undo_all() ends the episode on goal {episode}")
        episode = None
    path = (session.local(ledger) if ledger is not None else _session["ledger"]).resolve()
    reversed_already = _reversed(path)
    done = [e for e in _entries(path) if e["state"] == "done" and e["undo"] is None
            and (kinds is None or e["kind"] in kinds)]
    undone = []
    for e in reversed(done):
        if e["write"] in reversed_already:
            continue
        if e["kind"] in pvs.SEXT_WRITE:
            if undone:
                time.sleep(UNDO_PAUSE_S)
            undone.append(_undo_sext(e, path))
            continue
        names = pvs.L1_SETPOINTS if e["kind"] == "L1" else pvs.MULTIKNOB_MOVES
        tol = L1_TOL if e["kind"] == "L1" else L2_TOL
        now = _read(names)
        relative = e["kind"] in _session["external"]
        if relative:
            _others(e["kind"], now)
        elif not all(abs(now[n] - e["after"][n]) <= tol for n in names):
            disarm()
            raise RuntimeError(f"write {e['write']} of {path} can't be undone: its setpoints are {now}, not "
                               f"{e['after']}; disarmed")
        try:
            _check(e["kind"], -e["delta"])
        except ValueError as err:           # this session's limits are smaller than the undone one's
            limits = json.loads(path.read_text().splitlines()[0])["write"]
            raise ValueError(f"{err}. To undo {path.name}, arm with at least its limits: {limits}") from None
        if undone:
            time.sleep(UNDO_PAUSE_S)
        undo = {"ledger": session.relative(path), "write": e["write"]}
        if e["kind"] == "L1":
            target = {n: now[n] - e["delta"] for n in names} if relative else e["before"]
            undone.append(_write_l1(-e["delta"], now, target, undo))
        else:
            undone.append(_write_l2(-e["delta"], now, undo))
    return undone


def state() -> dict:
    """This process's session: armed or not, as whom, its ledger, the net move per kind, and any write logged as pending
    with no result (the process died while sending it, or the call is still running)."""
    if _session is None:
        return {"armed": False, "lock": json.loads(lock_path().read_text()) if lock_path().exists() else None}
    entries = _entries(_session["ledger"])
    ended = {e["write"] for e in entries if e["state"] != "pending"}
    return {"armed": True, "name": _session["name"], "ledger": session.relative(_session["ledger"]),
            "write": _session["write"], "step_scale": _session["step_scale"], "external": _session["external"],
            "net": {kind: _net(kind) for kind in _session["write"]},
            "pending": [e for e in entries if e["state"] == "pending" and e["write"] not in ended]}


def mover_setpoints() -> dict:
    """Every mover axis's setpoint now, mm (read, armed or not)."""
    return _read_kind("mover", list(pvs.MOVER_AXES))


def mover_rolls() -> dict:
    """Every mover's roll setpoint now, mrad (read, armed or not)."""
    return {m: machine.get(name) for m, name in pvs.MOVER_ROLL.items()}


def cam_arguments(x: float, y: float, roll_mrad: float = 0.0) -> list[float]:
    """The three arcsine arguments of sext_real2cams.m for one mover's setpoint (x, y in mm, roll in mrad), as Sergei
    Kladov ported them (pvs.CAM): the cams reach the point when every one is within +-1. At a fixed roll they are affine
    in x and y."""
    c, t = pvs.CAM, roll_mrad * 1e-3
    ct, st = math.cos(t), math.sin(t)
    x1 = x + c["A"] * ct + c["B"] * st - c["A"]
    y1 = y - c["B"] * ct + c["A"] * st + c["C"]
    bp, bm = (ct + st) / math.sqrt(2), (ct - st) / math.sqrt(2)
    return [((x1 + c["S2"]) * st - y1 * ct + c["C"] - c["B"]) / c["L"],
            ((x1 + c["S1"]) * bm + y1 * bp - c["R"]) / c["L"],
            ((x1 - c["S1"]) * bp - y1 * bm + c["R"]) / c["L"]]


def cam_margin(x: float, y: float, roll_mrad: float = 0.0) -> float:
    """The cam lift (mm) by which one mover's setpoint is out of its cams' reach: <= 0 reachable, minus it the lift to
    spare (Sergei's cam_reach_margin)."""
    return pvs.CAM["L"] * (max(abs(a) for a in cam_arguments(x, y, roll_mrad)) - 1)


def last_write() -> dict | None:
    """This session's last completed write (its ledger entry), or None."""
    if _session is None:
        return None
    done = [e for e in _entries(_session["ledger"]) if e["state"] == "done"]
    return done[-1] if done else None


def tcav_rest() -> dict:
    """The XTCAV's state now, and whether it is at rest (pvs): enable 0, both PAD delays at accelerate and the
    amplitude under TCAV_REST_MV. Never so while a toggler runs: its off windows have the delays at standby. The
    klystron's on-beam PV is read for the record only (how soon it follows a switch isn't known: on 12-15 its last
    update was 37 s old), so None if it doesn't answer: it neither stops a start nor spoils a stop (12-16). Reads
    only."""
    try:
        on_beam = machine.get(pvs.TCAV_ON_BEAM)
    except TimeoutError:
        on_beam = None
    state = {"enable": machine.get(pvs.TCAV_ENABLE), "delays": [machine.get(n) for n in pvs.TCAV_PAD_DELAYS],
             "amplitude": machine.get(pvs.TCAV_AMPLITUDE), "on beam": on_beam}
    return {**state, "at rest": bool(state["enable"] == 0 and state["delays"] == list(pvs.TCAV_DELAYS_ON)
                                     and state["amplitude"] < TCAV_REST_MV)}


def start_toggler() -> None:
    """Start toggling the XTCAV as Ryan Loney's script does (pvs: on at +90 deg for TCAV_ON_S, then off for TCAV_OFF_S,
    -90, off, +90, ...), from a background thread, until stop_toggler(). Needs a session armed with tcav=True and the
    TCAV at rest (tcav_rest): otherwise another toggler runs or someone is using the TCAV, and nothing is written.
    The start and the stop go in the ledger with the TCAV's state (lines of kind "tcav": nothing for undo_all to
    reverse, the stop is the undo). Ctrl-C is held until the thread runs, so a toggler that started can be stopped."""
    import epics

    global _toggler
    if _session is None or not _session["tcav"]:
        raise RuntimeError("not armed for the TCAV: arm(..., tcav=True)")
    if _toggler is not None:
        raise RuntimeError("the toggler is already running")
    rest = tcav_rest()
    if not rest["at rest"]:
        raise RuntimeError(f"the XTCAV is not at rest ({rest}): is another toggler running? Nothing written")
    with held_interrupt():
        _log({"write": None, "kind": "tcav", "state": "started", "tcav": rest})
        stop, errors = threading.Event(), []
        epics.ca.use_initial_context()      # made here, in the main thread; CAThread attaches the toggler's thread to it
        thread = epics.ca.CAThread(target=_toggle, args=(stop, errors), daemon=True)
        thread.start()
        _toggler = {"thread": thread, "stop": stop, "errors": errors}


def stop_toggler() -> dict:
    """Stop the toggler and see the XTCAV at rest: its thread leaves the cycle wherever it is and makes the script's
    exit writes; then the rest state is read for up to TOGGLER_STOP_S. Ctrl-C is held meanwhile. Raises if the thread
    met an error or didn't end, or the TCAV isn't at rest, with what reads wrong: rest_tcav() makes the exit writes
    again. Returns the TCAV's state."""
    global _toggler
    if _toggler is None:
        raise RuntimeError("the toggler is not running")
    with held_interrupt():
        toggler, _toggler = _toggler, None
        toggler["stop"].set()
        toggler["thread"].join(TOGGLER_STOP_S)
        rest = _seen_at_rest()
        running = toggler["thread"].is_alive()
        _log({"write": None, "kind": "tcav", "state": "stopped", "tcav": rest, "errors": toggler["errors"],
              "thread running": running})
        if running or toggler["errors"] or not rest["at rest"]:
            raise RuntimeError(f"the toggler stopped badly: errors {toggler['errors']}"
                               f"{', its thread still runs' if running else ''}; the XTCAV reads {rest}. "
                               "actuate.rest_tcav() makes the exit writes again")
    return rest


def _seen_at_rest() -> dict:
    """tcav_rest() until it reads at rest, for at most TOGGLER_STOP_S; a read that doesn't answer is not at rest, so
    the stop still reaches its ledger line."""
    def read() -> dict:
        try:
            return tcav_rest()
        except TimeoutError as err:
            return {"at rest": False, "error": str(err)}
    return _poll(read, lambda state: state["at rest"], TOGGLER_STOP_S)


@contextlib.contextmanager
def toggling():
    """The XTCAV toggler for the length of the block: started, and stopped however the block ends (sextupoles'
    LPS readings)."""
    try:
        start_toggler()
        yield
    finally:
        if _toggler is not None:
            stop_toggler()


def rest_tcav() -> dict:
    """The script's exit writes, from this thread: the XTCAV's enable 0, its PAD delays at accelerate, its phase
    setpoint +90, then its klystron off the beam. For a TCAV left mid-cycle (a kernel that died while its toggler ran:
    console section 9; or stop_toggler() raised). Needs a session armed with tcav=True and no toggler running. Raises
    if a write failed or the TCAV isn't at rest TOGGLER_STOP_S later. Returns the TCAV's state."""
    from p4p.client.thread import Context

    if _session is None or not _session["tcav"]:
        raise RuntimeError("not armed for the TCAV: arm(..., tcav=True)")
    if _toggler is not None:
        raise RuntimeError("the toggler is running: stop_toggler()")
    with held_interrupt():
        context = Context("pva", nt=False)
        errors = _to_rest(context)
        context.close()
        rest = _seen_at_rest()
        _log({"write": None, "kind": "tcav", "state": "rest", "tcav": rest, "errors": errors})
        if errors or not rest["at rest"]:
            raise RuntimeError(f"the XTCAV is not at rest: errors {errors}; it reads {rest}")
    return rest


@contextlib.contextmanager
def held_interrupt():
    """Ctrl-C inside the block is held until the block ends, then raised: a write and its readback check always finish
    and are logged (Ryan 11-26). Nested blocks hold to the outermost; an exception raised in the block wins."""
    global _holding
    if _holding or threading.current_thread() is not threading.main_thread():     # signals reach the main thread only
        yield
        return
    caught = []
    previous = signal.signal(signal.SIGINT, lambda signum, frame: caught.append(signum))
    _holding = True
    try:
        yield
    finally:
        _holding = False
        signal.signal(signal.SIGINT, previous)
    if caught:
        raise KeyboardInterrupt("held until the write and its check had finished")


@contextlib.contextmanager
def sure_interrupt():
    """A Ctrl-C inside the block that never surfaced is raised when the block ends. pyepics drops any exception raised
    while it disconnects a PV object being deleted (PV.__del__), a Ctrl-C included: about 1 in 10 during a slice scan
    (12-15), and the scan ran to its end and the procedure on to its next write. Every machine.get() is such a block
    (1 Ctrl-C in 60 was lost in a wait for the jaws). Inside held_interrupt() nothing is dropped (its handler only
    notes the Ctrl-C), so there the block does nothing."""
    previous = signal.getsignal(signal.SIGINT)
    if _holding or previous is None or threading.current_thread() is not threading.main_thread():
        yield                   # held: raised when the write ends; signals reach the main thread only
        return
    pressed = []

    def note(signum, frame):
        pressed.append(signum)
        if callable(previous):
            previous(signum, frame)

    signal.signal(signal.SIGINT, note)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
    if pressed:
        raise KeyboardInterrupt("pressed inside the block and dropped there: raised at its end")


def _held(write):
    """A write function whose call holds Ctrl-C until it returns (held_interrupt)."""
    @functools.wraps(write)
    def held(*args, **kw):
        with held_interrupt():
            return write(*args, **kw)
    return held


def pvaccess_version() -> str:
    """The version of p4p, the PVAccess client the multiknob call uses, or why it can't be imported."""
    try:
        importlib.import_module("p4p")
        return importlib.metadata.version("p4p")
    except Exception as e:
        return repr(e)


def put_preq(target: dict) -> None:
    """Write each PREQ in `target` its value over Channel Access, waiting for each write to complete."""
    import epics

    for name, value in target.items():
        if name not in pvs.L1_SETPOINTS:
            raise ValueError(f"{name} is not an L1 setpoint")
        pv = epics.PV(name, auto_monitor=False)
        pv.put(value, wait=True, timeout=5)
        pv.disconnect()


def put_movers(target: dict) -> None:
    """Write each mover setpoint in `target` ({setpoint PV: mm}) over Channel Access, waiting for each write to
    complete. The GUI in SERVER mode then moves the movers."""
    import epics

    setpoints = [setpoint for setpoint, _ in pvs.MOVER_AXES.values()]
    for name, value in target.items():
        if name not in setpoints:
            raise ValueError(f"{name} is not a mover setpoint")
        pv = epics.PV(name, auto_monitor=False)
        pv.put(value, wait=True, timeout=5)
        pv.disconnect()


def trim_strengths(target: dict) -> str:
    """Trim each sextupole supply in `target` ({the magnet service's name: kG}) to that BDES: one AIDA-PVA call to the
    magnet service, as ops' slc_mags.set_magnets makes it (TRIM), but with LIMITCHECK ALL so the whole call fails if any
    magnet's limit does. It returns when the trim is done. Uses the armed session's PVAccess connection, as
    turn_knob(). Returns the reply as text; raises on an error or a timeout."""
    from p4p.client.thread import Context
    from p4p.nt import NTURI

    names = [service for _, _, service in pvs.STRENGTHS.values()]
    if set(target) - set(names):
        raise ValueError(f"{sorted(set(target) - set(names))} are not sextupole supplies")
    if _session["magnets"] is None:
        _session["magnets"] = Context("pva")
    request = NTURI([("MAGFUNC", "s"), ("LIMITCHECK", "s"),
                     ("VALUE", ("S", "query", [("names", "as"), ("values", "ad")]))]).wrap(
        scheme="pva", path=pvs.MAGNET_SERVICE,
        kws={"MAGFUNC": "TRIM", "LIMITCHECK": "ALL", "VALUE": {"names": list(target), "values": list(target.values())}})
    return str(_session["magnets"].rpc(pvs.MAGNET_SERVICE, request, timeout=STRENGTH_TIMEOUT_S))


def turn_knob(delta: float) -> str:
    """Turn the L2 phase multiknob by `delta` deg: the same AIDA-PVA call as ops' multiknob wrapper in F2_pytools (an
    NTURI to the service with the knob's name and the delta), with a timeout. Uses the armed session's PVAccess
    connection, opened on its first turn and closed by disarm(), as the wrapper keeps one per kernel: the service offers
    no login method p4p knows, so p4p warns "no supported auth" and connects as anonymous once per connection (11-06).
    Returns the reply as text; raises on an error or a timeout."""
    from p4p.client.thread import Context
    from p4p.nt import NTURI

    if _session["knob"] is None:
        _session["knob"] = Context("pva")
    request = NTURI([("VALUE", "s"), ("MKB", "s")]).wrap(
        scheme="pva", path=pvs.MULTIKNOB_SERVICE, kws={"VALUE": delta, "MKB": pvs.MULTIKNOB})
    return str(_session["knob"].rpc(pvs.MULTIKNOB_SERVICE, request, timeout=KNOB_TIMEOUT_S))


def put_tcav(enable: int, delays: tuple, phase: float) -> None:
    """Write the XTCAV's enable, its two PAD trigger delays and its phase setpoint over Channel Access, in that order
    and without waiting for each to complete, as the script writes the four at each switch (pyepics' call for many
    PVs does exactly this). Raises if a PV didn't take its write, after trying all four."""
    import epics

    names = (pvs.TCAV_ENABLE, *pvs.TCAV_PAD_DELAYS, pvs.TCAV_PHASE_SETPOINT)
    failed = [name for name, value in zip(names, (enable, *delays, phase))
              if epics.get_pv(name, auto_monitor=False, timeout=5.0).put(value, wait=False) != 1]
    if failed:
        raise RuntimeError(f"not written: {failed}")


def switch_klystron(context, on: bool) -> str:
    """Take the XTCAV's klystron onto beam code 10 (`on`: its modulator triggers at beam time) or off it: one AIDA-PVA
    call, as ops' slc_klys.react() / deact() make it, over the caller's PVAccess `context`."""
    from p4p.nt import NTURI

    request = NTURI([("VALUE", "s"), ("BEAM", "s")]).wrap(
        scheme="pva", path=pvs.TCAV_KLYSTRON_SERVICE, kws={"VALUE": 1 if on else 0, "BEAM": "10"})
    return str(context.rpc(pvs.TCAV_KLYSTRON_SERVICE, request, timeout=KLYSTRON_TIMEOUT_S))


def _toggle(stop: threading.Event, errors: list) -> None:
    """The toggler's thread: Ryan Loney's loop, call for call (the klystron call, the four writes, the wait), from
    rest: on at +90 first (his start when the klystron is off the beam), then off, -90, off, +90, ... In each off
    window the phase setpoint already holds the next polarity. A wait ends at once when `stop` is set. However the loop
    ends (stopped, or a call failed: noted in `errors`), his exit writes follow (_to_rest)."""
    from p4p.client.thread import Context

    context = Context("pva", nt=False)      # its own, with raw replies, as srv01's slc_klys makes it (12-15: p4p up to
    try:                                    # 4.2.2 stops unwrapping scalar replies on a Context after a table reply)
        switch_klystron(context, True)
        put_tcav(1, pvs.TCAV_DELAYS_ON, 90.0)
        phase = -90.0
        while not stop.wait(pvs.TCAV_ON_S):
            switch_klystron(context, False)
            put_tcav(0, pvs.TCAV_DELAYS_OFF, phase)
            if stop.wait(pvs.TCAV_OFF_S):
                break
            switch_klystron(context, True)
            put_tcav(1, pvs.TCAV_DELAYS_ON, phase)
            phase = -phase
    except Exception as err:
        errors.append(repr(err))
    finally:
        errors.extend(_to_rest(context))
        context.close()


def _to_rest(context) -> list:
    """The script's exit writes, in its order: enable 0 with the PAD delays at accelerate and the phase setpoint +90,
    then the klystron off the beam. Each is tried whatever the other did; returns the errors."""
    errors = []
    for write in (lambda: put_tcav(0, pvs.TCAV_DELAYS_ON, 90.0), lambda: switch_klystron(context, False)):
        try:
            write()
        except Exception as err:
            errors.append(repr(err))
    return errors


def _manual(proposal: int | None) -> None:
    if episode is not None and proposal is None:
        raise RuntimeError(f"an episode on goal {episode} is running: its moves go through advise.apply(); "
                           "advise.end_episode() first")


def external_moves() -> dict:
    """For each kind this session was armed with as external: how far others have moved its setpoints since our last
    write (deg, mean over the setpoints), read now and not logged. advise prints it on each proposal."""
    if _session is None:
        return {}
    moved = {}
    for kind in _session["external"]:
        names, expected = (pvs.L1_SETPOINTS if kind == "L1" else pvs.MULTIKNOB_MOVES), _last(kind)
        now = _read(names)
        moved[kind] = sum(now[n] - expected[n] for n in names) / len(names)
    return moved


def _others(kind: str, now: dict) -> None:
    """The setpoints of `kind` read `now`, against what this session last left: if someone else moved them, log it as
    an "external" ledger line and go on when the session was armed with `kind` external; otherwise disarm and raise."""
    expected = _last(kind)
    if all(abs(now[n] - expected[n]) <= (L1_TOL if kind == "L1" else L2_TOL) for n in now):
        return
    if kind in _session["external"]:
        _log({"write": None, "kind": kind, "before": expected, "after": now, "state": "external"})
        print(f"{kind} setpoints moved by others since our last write, by "
              f"{', '.join(f'{now[n] - expected[n]:+.3f}' for n in now)} deg: logged (external), going on")
        return
    disarm()
    if kind == "L1":
        raise RuntimeError(f"PREQ is {now}, not {expected} as last written: something else moved it; disarmed")
    raise RuntimeError(f"the subbooster setpoints are {now}, not {expected}: something else moved them; disarmed")


def _check(kind: str, delta: float) -> None:
    """Refuse a write unless armed, `delta` is at most one of the session's steps, and the session's net move stays
    within its budget. (No idle limit: an armed session doesn't write by itself, and each write checks the setpoints
    are where we left them; Ryan 12-02.)"""
    if _session is None:
        raise RuntimeError("not armed")
    if kind not in _session["write"]:
        raise RuntimeError(f"not armed for {kind}")
    limit = _session["write"][kind]
    if abs(delta) > limit["step"] + 1e-9:
        raise ValueError(f"{kind} {delta:+.3f} deg is more than one step ({limit['step']} deg)")
    if abs(_net(kind) + delta) > limit["budget"] + 1e-9:
        raise ValueError(f"{kind} {delta:+.3f} deg would take the net move past the budget (+-{limit['budget']} deg)")


@_held
def _write_l1(delta: float, before: dict, target: dict, undo: dict | None = None, proposal: int | None = None) -> dict:
    entry = _log({"kind": "L1", "delta": delta, "before": before, "target": target, "undo": undo, "state": "pending",
                  **({"proposal": proposal} if proposal is not None else {})})
    put_preq(target)
    after = _read(pvs.L1_SETPOINTS)
    ok = all(abs(after[n] - target[n]) <= L1_TOL for n in target)
    entry = _log({**entry, "after": after, "state": "done" if ok else "mismatch"})
    if not ok:
        disarm()
        raise RuntimeError(f"PREQ reads {after} after writing {target}; disarmed")
    return entry


@_held
def _write_l2(delta: float, before: dict, undo: dict | None = None, proposal: int | None = None) -> dict:
    entry = _log({"kind": "L2", "delta": delta, "before": before, "undo": undo, "state": "pending",
                  **({"proposal": proposal} if proposal is not None else {})})
    try:
        reply = turn_knob(delta)
    except Exception as e:              # a timeout or a refusal: the setpoints say whether the knob turned
        reply = repr(e)
    end = time.time() + KNOB_SETTLE_S
    while True:
        after = _read(pvs.MULTIKNOB_MOVES)
        moved = {n: after[n] - before[n] for n in before}
        if all(abs(m - delta) <= L2_TOL for m in moved.values()) or time.time() > end:
            break
        time.sleep(0.5)
    if all(abs(m - delta) <= L2_TOL for m in moved.values()):
        state = "done"
    else:
        state = "not applied" if all(abs(m) <= L2_TOL for m in moved.values()) else "mismatch"
    entry = _log({**entry, "reply": reply, "after": after, "state": state})
    if state != "done":
        disarm()
        raise RuntimeError(f"multiknob {delta:+.3f} deg: {state} (reply {reply}; setpoints moved {moved}); disarmed")
    return entry


def _check_sext(kind: str, delta: dict, common: bool = False) -> None:
    """Refuse a sextupole write unless armed for `kind`, every axis or magnet known, each change at most one step, each
    net change within the budget, each mover setpoint within the absolute limit, (movers, unless `common`) both S2 x
    movers not moved the same way, and (movers) each moved magnet's new setpoint (x1, y1) inside its cams' reach at its
    roll, and (x1, y0) and (x0, y1) too: put_movers() writes x and y one after the other, and the GUI acts on each. Both
    ways round, so the write's undo passes the same two points."""
    if _session is None:
        raise RuntimeError("not armed")
    if kind not in _session["write"]:
        raise RuntimeError(f"not armed for {kind}s")
    known = pvs.MOVER_AXES if kind == "mover" else pvs.STRENGTHS
    if not delta or set(delta) - set(known):
        raise ValueError(f"{kind} changes {delta}: give some of {list(known)}")
    limit, net = _session["write"][kind], _net(kind)
    for k, d in delta.items():
        if abs(d) > limit["step"] + 1e-9:
            raise ValueError(f"{k} {d:+.4g} is more than one step ({limit['step']})")
        if abs(net.get(k, 0.0) + d) > limit["budget"] + 1e-9:
            raise ValueError(f"{k} {d:+.4g} would take its net change past the budget (+-{limit['budget']})")
    if kind == "mover":
        magnets = sorted({a.split("_")[0] for a in delta})
        now = _read_kind("mover", [f"{m}_{u}" for m in magnets for u in "xy"])
        for a, d in delta.items():
            if abs(now[a] + d) > limit["absolute"] + 1e-9:
                raise ValueError(f"{a} to {now[a] + d:+.3f} mm is past the absolute limit (+-{limit['absolute']} mm)")
        a, b = pvs.S2_COMMON
        if not common and abs(delta.get(a, 0.0) + delta.get(b, 0.0)) > 1e-9:
            raise ValueError(f"{a} and {b} would move together by {delta.get(a, 0.0) + delta.get(b, 0.0):+.3f} mm "
                             "(BC20's R56); only opposite moves, unless common=True for the coupling pair")
        for m in magnets:
            roll, x0, y0 = machine.get(pvs.MOVER_ROLL[m]), now[m + "_x"], now[m + "_y"]
            x1, y1 = x0 + delta.get(m + "_x", 0.0), y0 + delta.get(m + "_y", 0.0)
            for x, y in ((x1, y1), (x1, y0), (x0, y1)):
                out = cam_margin(x, y, roll)
                if out > 1e-9:
                    way = "" if (x, y) == (x1, y1) else f" by way of ({x:+.3f}, {y:+.3f})"
                    raise ValueError(f"{m} to ({x1:+.3f}, {y1:+.3f}) mm{way} at roll {roll:+.2f} mrad: {out:.3f} mm of "
                                     "cam lift past the cams' reach (at roll 0 they reach |y| <= 1.588 mm, "
                                     "|x| + |y| <= 2.245 mm); the GUI wouldn't move it")


def _others_sext(kind: str, now: dict) -> None:
    """The `kind` setpoints read `now`, against what this session last left: if someone moved one (by hand in the
    GUI, or another tool), disarm and raise."""
    expected = _last_sext(kind)
    tol = SETPOINT_TOL if kind == "mover" else STRENGTH_SETPOINT_TOL
    moved = {k: now[k] - expected[k] for k in expected if abs(now[k] - expected[k]) > tol}
    if moved:
        disarm()
        raise RuntimeError(f"{kind} setpoints moved since our last write: "
                           f"{', '.join(f'{k} {d:+.4g}' for k, d in moved.items())}; disarmed")


@_held
def _write_movers(delta: dict, before: dict, target: dict, undo: dict | None = None,
                  proposal: int | None = None) -> dict:
    entry = _log({"kind": "mover", "delta": delta, "before": before, "target": target, "undo": undo,
                  "state": "pending", **({"proposal": proposal} if proposal is not None else {})})
    put_movers({pvs.MOVER_AXES[a][0]: v for a, v in target.items()})
    after = _read_kind("mover", list(target))
    if not all(abs(after[a] - target[a]) <= SETPOINT_TOL for a in target):
        _log({**entry, "after": after, "state": "mismatch"})
        disarm()
        raise RuntimeError(f"mover setpoints read {after} after writing {target}; disarmed")
    pots = _wait_pots(target)
    arrived = all(abs(pots[a] - target[a]) <= MOVER_TOL for a in target)
    entry = _log({**entry, "after": after, "pots": pots, "arrived": arrived, "state": "done"})
    if not arrived:
        flags = sorted({pvs.MOVER_OK[a.split("_")[0]] for a in target})
        raise NotArrived(f"mover pots {pots} not within {MOVER_TOL} mm of {target} after {MOVER_TIMEOUT_S:.0f} s: "
                         "is the sextupole GUI in SERVER mode? Or it refused a setpoint its cams can't reach (its "
                         f"setpoint OK flag reads 0: {', '.join(flags)}). The setpoints are written (undo_all() "
                         "reverses them)")
    time.sleep(MOVER_SETTLE_S)
    return entry


@_held
def _write_strengths(delta: dict, before: dict, target: dict, undo: dict | None = None,
                     proposal: int | None = None) -> dict:
    entry = _log({"kind": "strength", "delta": delta, "before": before, "target": target, "undo": undo,
                  "state": "pending", **({"proposal": proposal} if proposal is not None else {})})
    bact0 = {m: _get(pvs.STRENGTHS[m][1]) for m in target}
    try:
        reply = trim_strengths({pvs.STRENGTHS[m][2]: v for m, v in target.items()})
    except Exception as e:              # a timeout or a refusal: the BDES say whether it trimmed
        reply = repr(e)
    after = _poll(lambda: _read_kind("strength", list(target)),
                  lambda now: all(abs(now[m] - target[m]) <= STRENGTH_SETPOINT_TOL for m in target))
    if not all(abs(after[m] - target[m]) <= STRENGTH_SETPOINT_TOL for m in target):
        unchanged = all(abs(after[m] - before[m]) <= STRENGTH_SETPOINT_TOL for m in target)
        _log({**entry, "reply": reply, "after": after, "state": "not applied" if unchanged else "mismatch"})
        disarm()
        raise RuntimeError(f"strengths {'not applied' if unchanged else 'mismatch'}: BDES {after} after asking "
                           f"{target} (reply {reply}); disarmed")
    tol = {m: max(STRENGTH_TOL, STRENGTH_TOL_FRAC * abs(target[m] - before[m])) for m in target}
    bact = _poll(lambda: {m: _get(pvs.STRENGTHS[m][1]) for m in target},
                 lambda now: all(abs(now[m] - bact0[m] - (target[m] - before[m])) <= tol[m] for m in target))
    arrived = all(abs(bact[m] - bact0[m] - (target[m] - before[m])) <= tol[m] for m in target)
    entry = _log({**entry, "reply": reply, "after": after, "bact": bact, "arrived": arrived, "state": "done"})
    if not arrived:
        raise NotArrived(f"strength BACT {bact} didn't change as the BDES did ({bact0} before, asked {target}); the "
                         "BDES are written (undo_all() reverses them)")
    time.sleep(STRENGTH_SETTLE_S)
    return entry


def _undo_sext(e: dict, path: Path) -> dict:
    """Reverse sextupole write `e` of the ledger at `path`: only if its setpoints still read its after values (else
    disarm), back to its before values, through the same limits (a reversal may restore the S2 common move)."""
    kind = e["kind"]
    tol = SETPOINT_TOL if kind == "mover" else STRENGTH_SETPOINT_TOL
    now = _read_kind(kind, list(e["after"]))
    if not all(abs(now[k] - e["after"][k]) <= tol for k in now):
        disarm()
        raise RuntimeError(f"write {e['write']} of {path} can't be undone: its setpoints are {now}, not "
                           f"{e['after']}; disarmed")
    back = {k: -d for k, d in e["delta"].items()}
    try:
        _check_sext(kind, back, common=True)
    except ValueError as err:
        limits = json.loads(path.read_text().splitlines()[0])["write"]
        raise ValueError(f"{err}. To undo {path.name}, arm with at least its limits: {limits}") from None
    undo = {"ledger": session.relative(path), "write": e["write"]}
    write = _write_movers if kind == "mover" else _write_strengths
    return write(back, now, e["before"], undo)


def _poll(read, ok, seconds: float | None = None) -> dict:
    """read() every 0.5 s until ok(value) or `seconds` (STRENGTH_READBACK_S) have passed; the last value."""
    end = time.time() + (STRENGTH_READBACK_S if seconds is None else seconds)
    while True:
        value = read()
        if ok(value) or time.time() > end:
            return value
        time.sleep(0.5)


def _read_kind(kind: str, keys: list) -> dict:
    """The current setpoints of some mover axes (mm) or strengths (BDES, kG), by axis or magnet."""
    if kind == "mover":
        return {a: _get(pvs.MOVER_AXES[a][0]) for a in keys}
    return {m: _get(pvs.STRENGTHS[m][0]) for m in keys}


def _pots(axes: list) -> dict:
    """Each axis's pot reading less its offset, mm: where the mover is, in setpoint terms. The offset is the pot minus
    the setpoint when the session armed (a slipped pot, 11-19, is then taken as it was), or POT_OFFSET_MM unarmed."""
    offsets = (_session or {}).get("pot_offsets") or POT_OFFSET_MM
    return {a: _get(pvs.MOVER_AXES[a][1]) - offsets.get(a, 0.0) for a in axes}


def _wait_pots(target: dict) -> dict:
    """Wait up to MOVER_TIMEOUT_S for every moved axis's pot to read its target within MOVER_TOL; the last readings."""
    end = time.time() + MOVER_TIMEOUT_S
    while True:
        pots = _pots(list(target))
        if all(abs(pots[a] - target[a]) <= MOVER_TOL for a in target) or time.time() > end:
            return pots
        time.sleep(0.2)


def _last_sext(kind: str) -> dict:
    """Every setpoint of `kind` as this session's writes left it: arm()'s reading, updated by each done write."""
    first = json.loads(Path(_session["ledger"]).read_text().splitlines()[0])
    last = dict(first["start_movers" if kind == "mover" else "start_strengths"])
    for e in _entries(_session["ledger"]):
        if e["kind"] == kind and e["state"] == "done":
            last.update(e["after"])
    return last


def _log(entry: dict) -> dict:
    """Append `entry` to this session's ledger, numbered and timed; returns it as written. A new write gets the next
    number; its result line repeats it with the same number. An external line has write None (no number)."""
    global writes
    if "write" not in entry:
        entry = {"write": sum(1 for e in _entries(_session["ledger"]) if e["state"] == "pending") + 1, **entry}
        writes += 1
    entry = {**entry, "time": datetime.datetime.now().isoformat(timespec="milliseconds")}
    with open(_session["ledger"], "a") as f:
        print(json.dumps(entry), file=f)
    return entry


def _reversed(path: Path) -> set[int]:
    """The writes of the ledger at `path` that a ledger under data/ records as reversed (undo_all): the shifts' ledgers
    and those of the day folders before 12-06, whose undo lines name the ledger by its absolute path."""
    ledgers = [*session.DATA.glob("*/logs/ledger_*.jsonl"), *session.DATA.glob("*_V2/ledger_*.jsonl")]
    return {e["undo"]["write"] for other in ledgers for e in _entries(other) if e["state"] == "done"
            and e["undo"] is not None and session.local(e["undo"]["ledger"]).resolve() == path}


def _entries(path: Path) -> list[dict]:
    """A ledger's write lines (all but the first, which holds the session and its starting setpoints)."""
    return [json.loads(line) for line in Path(path).read_text().splitlines()[1:]]


def _last(kind: str) -> dict:
    """The setpoints of `kind` as this session's last write (or the last external change it logged) left them, or as
    arm() found them."""
    done = [e for e in _entries(_session["ledger"]) if e["kind"] == kind and e["state"] in ("done", "external")]
    if done:
        return done[-1]["after"]
    start = json.loads(Path(_session["ledger"]).read_text().splitlines()[0])["start"]
    return {n: start[n] for n in (pvs.L1_SETPOINTS if kind == "L1" else pvs.MULTIKNOB_MOVES)}


def _net(kind: str) -> float | dict:
    """The net change this session's done writes made: deg for L1 / L2; {axis or magnet: change} for the sextupoles."""
    done = [e for e in _entries(_session["ledger"]) if e["kind"] == kind and e["state"] == "done"]
    if kind not in pvs.SEXT_WRITE:
        return sum(e["delta"] for e in done)
    net = {}
    for e in done:
        for k, d in e["delta"].items():
            net[k] = net.get(k, 0.0) + d
    return net


def _read(names: list[str]) -> dict:
    return {n: _get(n) for n in names}


def _get(name: str):
    """machine.get(), tried READ_TRIES times if it times out. The reads around a write: one that didn't answer behind
    a write left the write pending in the ledger, and every undo of that ledger then refused (12-15 rehearsal)."""
    for attempt in range(READ_TRIES):
        try:
            return machine.get(name)
        except TimeoutError:
            if attempt == READ_TRIES - 1:
                raise


def _running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
