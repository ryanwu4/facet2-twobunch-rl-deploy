"""Slice-BPM scans (12-17): the BC20 collimator jaws swept across the beam at a fixed gap while a BSA event definition
records BPMs 2445, 3156 and 3218 shot by shot; then the shots analysed (slicebpm.py), checked, retried and saved.

Ported, with his OK, from Yiheng Ye's control-room code (slicebpm2027_1204, 12-04): slice_bpm.py's jaw helpers
(move_jaws, set_jaw_speeds, wait_for_motors, wait_for_jaw_positions, recover_jaw_positions, park_jaws,
_pick_direction), scan_continuous and save_scan (his HDF5 layout, which his notebooks read); bsa.py's event definition
calls; slice_opt.py's run_scan_multi. His timings, double checks and repeated commands are kept as he had them.

Besides actuate.py, the only module that writes (tests/test_read_only.py checks): the jaws' setpoints and speeds in
put_jaws() and the event definitions' control PVs in put_edef(), each limited to pvs.SLICE_WRITE. All else reads.

- scan(): one scan with its checks and retries, saved; ScanHold if it can't be taken
- park(), parked(): the jaws out of the beam (before an LPS step), and whether they are
"""
from __future__ import annotations

import datetime
import json
import time
from typing import NamedTuple

import numpy as np

from . import actuate, machine, pvs, session, slicebpm

# The 12-04 evening's scan (Ryan 12-14): the left jaw from start to end at speed, the right jaw gap above it; the
# analysis at z_target
SETTINGS = {"start_mm": -2.0, "end_mm": 0.7, "speed_mm_s": 0.1, "gap_mm": 0.35, "z_target": "IPWS1"}
RATE_HZ = 5.0               # the beam rate the scans are taken at: the shots per sweep and the buffer size assume it
TCAV_OFF_MV = 1.0           # the XTCAV is off if its amplitude stays below this for TCAV_LOOK_S: streaked, the slices
TCAV_LOOK_S = 1.0           # would move at the IP BPMs. 12-04 PV log: 0.00-0.03 MV through the slice block, about 20 MV
                            # on, with the toggler's off windows dipping below 1 MV in 0.9 % of updates (30 Hz)
RETRIES = 2                 # a sweep that fails its checks is taken again this often, the jaws parked between (Ryan)
EDEF_NAME = "SliceBPM_sx"   # our event definition's name: not his GUI's "SliceBPM", so only ours is ever released
MAX_SHOTS = 2800            # his cap on the measurements asked of the event definition
REPOSITION_SPEED = 1.0      # mm/s, to the sweep's start (his: the jaws' fastest)
REPOSITION_TIMEOUT_S = 15.0  # per command, to reach the start; up to 2 more commands (his, since 12-04)
SETTLE_S = 1.0              # at the start, before sweeping (his)
PARK = {"left": -10.0, "right": 10.0}   # mm, out of the beam (his)
PARK_SPEED = 0.5            # mm/s (his: the jaws' default 0.25 is too slow)
PARK_TIMEOUT_S = 60.0
PARKED_TOL_MM = 0.1
CLEAR_MM = 2.5              # the jaws are out of the beam when the left one is below -CLEAR_MM and the right one above
                            # +CLEAR_MM: ops leave them at -3 / +3 (12-14 PV check); the beam spans about -1.7 .. +0.7
SCANNED = False             # set by this kernel's first scan(): from then on advise.step() checks the jaws
_JAW_WRITES = [pvs.JAWS[side][field] for side in pvs.JAWS for field in ("VAL", "VELO")]


class ScanHold(RuntimeError):
    """A scan refused or given up, the reason in the message. The event definition is released and the jaws sent to
    park."""


class SweepFailed(RuntimeError):
    """One sweep that gave no data to check (the jaws didn't reach its start, or a BPM buffer didn't answer): it is
    retried like a sweep that failed its checks."""


class Scan(NamedTuple):
    """scan()'s result: its record (saved as JSON at `path`, relative to the records directory; the HDF5 next to it),
    the accepted sweep's shots (slicebpm.analyze) and objective (slicebpm.objective), for show()."""
    record: dict
    path: str
    shots: dict
    objective: dict

    def show(self) -> None:
        """Draw the scan (viz.slice_scan) and save the figure next to its record (.png)."""
        from . import viz

        viz.slice_scan(self.record, self.shots, self.objective).savefig(session.local(self.path).with_suffix(".png"))


def put_jaws(values: dict) -> None:
    """Write each jaw PV in `values`, {name: value}, a setpoint or a speed. Doesn't wait: a waiting write to a jaw's
    setpoint returns only when its move ends, and both jaws must move together. Raises if a PV refuses."""
    import epics

    for name, value in values.items():
        if name not in _JAW_WRITES:
            raise ValueError(f"{name} is not a jaw setpoint or speed")
        pv = epics.PV(name, auto_monitor=False)
        sent = pv.put(value, wait=False)
        pv.disconnect()
        if sent != 1:
            raise TimeoutError(f"{name} refused {value}")


def put_edef(name: str, value) -> None:
    """Write an event definition's control PV (pvs.SLICE_WRITE) `value` and wait for the write to complete."""
    import epics

    if name not in pvs.SLICE_WRITE or name in _JAW_WRITES:
        raise ValueError(f"{name} is not an event definition's control PV")
    pv = epics.PV(name, auto_monitor=False)
    done = pv.put(value, wait=True, timeout=5)
    pv.disconnect()
    if done != 1:
        raise TimeoutError(f"{name} didn't take {value!r}")


def move_jaws(left: float, right: float) -> None:
    """Command both jaws, even to where they are (his: a fresh command makes them engage)."""
    put_jaws({pvs.JAWS["left"]["VAL"]: left, pvs.JAWS["right"]["VAL"]: right})


def set_jaw_speeds(speed: float) -> None:
    put_jaws({pvs.JAWS[side]["VELO"]: speed for side in pvs.JAWS})


def jaw_readbacks() -> tuple[float, float]:
    return machine.get(pvs.JAWS["left"]["RBV"]), machine.get(pvs.JAWS["right"]["RBV"])


def jaw_speeds() -> tuple[float, float]:
    return machine.get(pvs.JAWS["left"]["VELO"]), machine.get(pvs.JAWS["right"]["VELO"])


def restore_jaws(at: tuple, speeds: tuple) -> None:
    """The jaws back to `at` (left, right; mm) at `speeds` (mm/s), as jaw_readbacks() and jaw_speeds() read them before
    the first scan: park() leaves the speeds at PARK_SPEED (12-14 rehearsal). Doesn't wait."""
    put_jaws({pvs.JAWS["left"]["VELO"]: speeds[0], pvs.JAWS["right"]["VELO"]: speeds[1]})
    move_jaws(*at)


def _moving() -> bool:
    return any(machine.get(pvs.JAWS[side]["MOVN"]) != 0 for side in pvs.JAWS)


def wait_for_motors(timeout: float = 30) -> bool:
    """Wait until neither jaw moves; its flag is read twice, 0.2 s apart, as it can read 0 for a moment mid-move."""
    end = time.time() + timeout
    while time.time() < end:
        if not _moving():
            time.sleep(0.2)
            if not _moving():
                return True
        time.sleep(0.1)
    return False


def wait_for_jaws(left: float, right: float, tolerance: float = 0.1, timeout: float = 60) -> bool:
    """Wait until both jaws have stopped within `tolerance` of (left, right)."""
    end = time.time() + timeout
    while time.time() < end:
        now = jaw_readbacks()
        if abs(now[0] - left) < tolerance and abs(now[1] - right) < tolerance and not _moving():
            return True
        time.sleep(0.2)
    return False


def recover_jaws(left: float, right: float, speed: float, timeout: float, retries: int = 2) -> bool:
    """Wait for the jaws to reach (left, right), already commanded; if they don't, command them again at `speed`, up
    to `retries` times (his recover_jaw_positions)."""
    if wait_for_jaws(left, right, timeout=timeout):
        return True
    for attempt in range(1, retries + 1):
        print(f"  jaws not at {left:.3f} / {right:.3f} mm (read {jaw_readbacks()}): command {attempt} of {retries}")
        set_jaw_speeds(speed)
        time.sleep(0.3)
        move_jaws(left, right)
        time.sleep(0.5)
        if wait_for_jaws(left, right, timeout=timeout):
            return True
    return False


def park(wait: bool = True) -> bool:
    """Send the jaws out of the beam, to PARK at PARK_SPEED: before an LPS step, and at every end of scan(). With
    `wait`, wait until they are there (up to PARK_TIMEOUT_S). Returns parked()."""
    set_jaw_speeds(PARK_SPEED)
    move_jaws(PARK["left"], PARK["right"])
    if wait:
        wait_for_jaws(PARK["left"], PARK["right"], PARKED_TOL_MM, PARK_TIMEOUT_S)
    return parked()


def out_of_beam() -> bool:
    """Whether both jaws have stopped clear of the beam (CLEAR_MM): parked, or at ops' open setting."""
    left, right = jaw_readbacks()
    return left <= -CLEAR_MM and right >= CLEAR_MM and not _moving()


def parked() -> bool:
    """Whether both jaws have stopped within PARKED_TOL_MM of PARK."""
    left, right = jaw_readbacks()
    return abs(left - PARK["left"]) < PARKED_TOL_MM and abs(right - PARK["right"]) < PARKED_TOL_MM and not _moving()


def _name(n: int) -> str:
    return machine.get(pvs.EDEF[n]["NAME"], as_string=True).strip()


def reserve_edef() -> int:
    """Claim the first free event definition (its name empty) as EDEF_NAME; its number. The name is read back, as
    another user could claim the same one at the same moment: then ScanHold."""
    for n in pvs.EDEF_SLOTS:
        if _name(n) == "":
            put_edef(pvs.EDEF[n]["NAME"], EDEF_NAME)
            time.sleep(0.3)
            if _name(n) != EDEF_NAME:
                raise ScanHold(f"event definition {n} reads {_name(n)!r} after we claimed it")
            return n
    raise ScanHold(f"no free BSA event definition in {pvs.EDEF_SLOTS}")


def start_edef(n: int, shots: int) -> None:
    """Event definition n: one pulse per measurement (per-shot data), `shots` measurements, its count reset by writing
    that again while off, then on (his configure_edef and start_edef)."""
    put_edef(pvs.EDEF[n]["AVGCNT"], 1)
    put_edef(pvs.EDEF[n]["MEASCNT"], shots)
    time.sleep(0.2)
    put_edef(pvs.EDEF[n]["CTRL"], 0)
    time.sleep(0.3)
    put_edef(pvs.EDEF[n]["MEASCNT"], shots)
    time.sleep(0.3)
    put_edef(pvs.EDEF[n]["CTRL"], 1)
    time.sleep(0.2)


def release_edefs() -> list[int]:
    """Turn off and free every event definition named EDEF_NAME (also one a dead kernel left, or one claimed just
    before an interrupt); returns their numbers. Others' are left alone."""
    ours = [n for n in pvs.EDEF_SLOTS if _name(n) == EDEF_NAME]
    for n in ours:
        put_edef(pvs.EDEF[n]["CTRL"], 0)
        put_edef(pvs.EDEF[n]["NAME"], "")
    time.sleep(0.2)
    return ours


def column(name: str) -> str:
    """A BPM PV's name in his HDF5 files (raw/bpm) and in slicebpm.COLUMNS: e.g. X_3156."""
    parts = name.split(":")
    return f"{parts[-1]}_{parts[2]}"


def precheck() -> dict:
    """The read-only checks before a sweep, {name: (passed, what was read)}: the beam at RATE_HZ, the BC20 energy
    feedback off (it would fight the jaws' energy selection, his preflight_check), the XTCAV off (every amplitude
    update for TCAV_LOOK_S below TCAV_OFF_MV) and every jaw PV answering."""
    rate = machine.get(pvs.BEAM_RATE)
    feedback = machine.get(pvs.BC20_FEEDBACK)
    with machine.updates([pvs.TCAV_AMPLITUDE]) as updates:
        time.sleep(TCAV_LOOK_S)
    tcav = max(u.value for u in updates)
    jaws = machine.describe([pvs.JAWS[side][field] for side in pvs.JAWS for field in pvs.JAWS[side]])
    silent = [name for name, got in jaws.items() if got is None]
    return {"beam rate": (abs(rate - RATE_HZ) < 0.01, f"{rate} Hz"),
            "BC20 energy feedback off": (feedback == 0, f"{feedback}"),
            "TCAV off": (tcav < TCAV_OFF_MV, f"{tcav:.2f} MV"),
            "jaws answer": (not silent, f"no answer from {silent}" if silent else "all")}


def read_slow() -> dict:
    """The slow PVs, read once before a scan and never during it: movers, magnets (Q0D among them), the sextupoles'
    and Q0D's setpoints, L1 and L2 setpoints, the loss signal; and one value of each PV a step records, the movers'
    rolls and their "setpoint OK" flags (Ryan 12-16: the calibration and return trials take no LPS reading, so this is
    the machine's state then; the SLC ones among them are read here, outside the sweep). {name: value, or None if it
    didn't answer}."""
    names = [*pvs.MOVERS, *pvs.MAGNETS, *pvs.SLICE_SLOW, *pvs.SLICE_SETPOINTS, *pvs.SLICE_SLOW_LATER,
             *pvs.SLOW, *pvs.L1, *pvs.L2, *pvs.BLEN, *pvs.DRIFT, *pvs.BEAM, *pvs.MOVER_ROLL.values(),
             *pvs.MOVER_OK.values()]
    got = machine.describe(list(dict.fromkeys(names)))
    return {name: None if read is None else read["value"] for name, read in got.items()}


def sweep(n: int, settings: dict) -> dict:
    """One sweep with event definition n (his scan_continuous): the jaws to the end of the range nearer the left jaw,
    then across it at the scan's speed while n records; the BPM buffers and the other shot signals read after.
    Raises SweepFailed if the jaws don't reach the start or a BPM buffer doesn't answer."""
    start, end, gap, speed = (settings[k] for k in ("start_mm", "end_mm", "gap_mm", "speed_mm_s"))
    seconds = abs(end - start) / speed
    shots = min(int(seconds * RATE_HZ * 1.2), MAX_SHOTS)                 # 20 % more than expected
    left = machine.get(pvs.JAWS["left"]["RBV"])
    frm, to = (start, end) if abs(left - start) <= abs(left - end) else (end, start)
    set_jaw_speeds(REPOSITION_SPEED)
    move_jaws(frm, frm + gap)
    if not recover_jaws(frm, frm + gap, REPOSITION_SPEED, REPOSITION_TIMEOUT_S):
        raise SweepFailed(f"the jaws didn't reach the start {frm:.2f} / {frm + gap:.2f} mm: read {jaw_readbacks()}")
    wait_for_motors(timeout=10)
    time.sleep(SETTLE_S)
    set_jaw_speeds(speed)
    time.sleep(0.3)
    t_start = time.time()
    start_edef(n, shots)
    jaw_log = [(time.time() - t_start, *jaw_readbacks())]   # where the sweep starts from (his log begins 0.5 s later)
    move_jaws(to, to + gap)
    time.sleep(0.5)
    end_by = time.time() + seconds + 5                                   # in case a moving flag sticks
    while time.time() < end_by:
        jaw_log.append((time.time() - t_start, *jaw_readbacks()))
        if not _moving():
            time.sleep(0.2)
            if not _moving():
                break
        time.sleep(0.1)
    put_edef(pvs.EDEF[n]["CTRL"], 0)                                      # no more shots at the end position
    wait_for_jaws(to, to + gap, tolerance=0.2, timeout=10)
    buffers = machine.arrays([pvs.HISTORY[n][name] for name in [*pvs.SLICE_BPMS, *pvs.SLICE_SHOTS]])
    silent = [name for name in pvs.SLICE_BPMS if buffers[pvs.HISTORY[n][name]] is None]
    if silent:
        raise SweepFailed(f"no answer from the BPM buffers of {silent}")
    counted = machine.describe([pvs.EDEF[n]["CNT"]])[pvs.EDEF[n]["CNT"]]
    return {"t_start": t_start, "sweep": (frm, to), "jaw_log": jaw_log, "shots_asked": shots,
            "bpms": {column(name): buffers[pvs.HISTORY[n][name]] for name in pvs.SLICE_BPMS},
            "other": {name: buffers[pvs.HISTORY[n][name]] for name in pvs.SLICE_SHOTS},
            "counted": None if counted is None else int(counted["value"]),
            "rate_after": machine.get(pvs.BEAM_RATE), "feedback_after": machine.get(pvs.BC20_FEEDBACK),
            "end_readbacks": jaw_readbacks(),
            "end_setpoints": (machine.get(pvs.JAWS["left"]["VAL"]), machine.get(pvs.JAWS["right"]["VAL"]))}


def checks(raw: dict, shots: dict, settings: dict) -> dict:
    """slicebpm.checks, and "beam": the beam still at RATE_HZ after the sweep (his post-scan check: with the beam lost,
    the buffers can keep the last scan's shots). The event definition's count against the shots read is a note only,
    until what CNT counts is confirmed on srv01."""
    found = slicebpm.checks(shots, raw["jaw_log"], raw["sweep"], settings["gap_mm"], raw["end_readbacks"])
    found["beam"] = (abs(raw["rate_after"] - RATE_HZ) < 0.01, f"{raw['rate_after']} Hz after the sweep")
    found["count"] = (True, f"counted {raw['counted']}, read {shots['n_total']} (note only)")
    return found


def scan(settings: dict | None = None, note: str = "") -> Scan:
    """One slice-BPM scan, `settings` changing SETTINGS. In order:
    1. precheck(): any failure refuses the scan (ScanHold): no retry can fix the beam's mode;
    2. the slow PVs, read once (read_slow()); Q0D's readback is needed, for the analysis's transport;
    3. an event definition reserved; the sweep (sweep()), its analysis, its checks (checks()), J and the features;
    4. a sweep that fails is taken again, after parking the jaws and the prechecks, up to RETRIES times; then
       ScanHold, the record holding every sweep's checks;
    5. the record saved, after a ScanHold too: slice/scan_<time>.json, with the HDF5 next to it (his layout, the last
       sweep's data); one status line printed.
    A PV that doesn't answer holds the scan too. Every exit, Ctrl-C included, releases our event definitions and sends
    the jaws to park, Ctrl-C held until both are sent. A hold waits for the jaws to reach park (PARK_TIMEOUT_S); an
    accepted scan returns without waiting (about 20 s from the sweep's end at PARK_SPEED), and park() waits. A Ctrl-C
    that pyepics dropped (actuate.sure_interrupt) is raised when the scan ends, before its caller writes anything.
    """
    with actuate.sure_interrupt():
        return _scan(settings, note)


def _scan(settings: dict | None, note: str) -> Scan:
    global SCANNED
    SCANNED = True
    s = {**SETTINGS, **(settings or {})}
    record = {"start": datetime.datetime.now().isoformat(timespec="milliseconds"), "settings": s, "note": note,
              "code_sha256": session.code_sha256(), "attempts": []}
    n, raw, shots, objective, held = None, None, None, None, None
    try:
        try:
            record["precheck"] = precheck()
            _refuse_unless(record["precheck"])
            record["slow"] = read_slow()
            q0d = record["slow"][pvs.Q0D]
            if q0d is None:
                raise ScanHold("Q0D's readback didn't answer: the analysis needs it")
            n = record["edef"] = reserve_edef()          # released by name below, even if interrupted in here
            for attempt in range(RETRIES + 1):
                if attempt:
                    print(f"  sweep {attempt} failed ({record['attempts'][-1]['why']}): jaws parked, again")
                    park()
                    _refuse_unless(precheck())
                try:
                    raw = sweep(n, s)
                except SweepFailed as e:
                    record["attempts"].append({"why": str(e)})
                    continue
                shots = slicebpm.analyze(raw["bpms"], raw["jaw_log"], q0d, s["z_target"])
                found = checks(raw, shots, s)
                if all(ok for ok, _ in found.values()):
                    try:
                        objective, features = slicebpm.objective(shots), slicebpm.features(shots)
                    except (ValueError, ZeroDivisionError) as e:        # a bunch with too few pulses
                        found["analysis"] = (False, str(e))
                failed = [f"{name}: {text}" for name, (ok, text) in found.items() if not ok]
                record["attempts"].append({"checks": found, "why": "; ".join(failed)})
                if not failed:
                    break
            else:
                raise ScanHold(f"{RETRIES + 1} sweeps failed; the last: {record['attempts'][-1]['why']}")
        except (ScanHold, TimeoutError) as e:
            held = e if isinstance(e, ScanHold) else ScanHold(f"a PV didn't answer: {e}")
    finally:
        with actuate.held_interrupt():
            try:
                release_edefs()
            finally:
                park(wait=False)
    if held is not None:
        record["parked"] = wait_for_jaws(PARK["left"], PARK["right"], PARKED_TOL_MM, PARK_TIMEOUT_S)
    record["end"] = datetime.datetime.now().isoformat(timespec="milliseconds")
    record["retries"] = max(len(record["attempts"]) - 1, 0)
    record["hold"] = None if held is None else str(held)
    if held is None:                    # the transmission from BPM 2445 to 3218: losses after the jaws
        n_total, kept = shots["n_total"], shots["kept"]
        through = raw["bpms"]["TMIT_3218"][:n_total][kept] / raw["bpms"]["TMIT_2445"][:n_total][kept]
        record.update(features=features, transmission=float(np.median(through)),
                      objective={k: objective[k] for k in ("J", "log10", "parts", "offset", "n_pulses", "boundary",
                                                           "dip_depth")})
    record["status"] = status(record, shots)
    path = session.new_path("slice", "scan", ".json")
    if raw is not None:
        record.update(h5=session.relative(path.with_suffix(".h5")), **_per_shot(raw, shots))
    path.write_text(json.dumps(record, indent=1, default=_plain))
    if raw is not None:
        save_h5(path.with_suffix(".h5"), record, raw, shots)
    print(record["status"])
    if held is not None:
        raise held
    return Scan(record, session.relative(path), shots, objective)


def status(record: dict, shots: dict | None) -> str:
    """The scan's line: time, shots kept, each bunch's slopes a1, the drive - witness offsets, J, the transmission from
    BPM 2445 to 3218 (median over the kept shots) and the retries; or why it was held."""
    when = record["end"][11:19]
    if record["hold"] is not None:
        return f"{when} slice scan HOLD after {record['retries']} retries: {record['hold']}"
    f = record["features"]
    a1 = {bunch: " ".join(f"{f[f'{bunch}_a1_{u}']:+.2f}" for u in slicebpm.PLANES) for bunch in ("wit", "dri")}
    offsets = " ".join(f"{f[f'off_{u}']:+.0f}" for u in slicebpm.PLANES)
    return (f"{when} slice scan: {int(shots['kept'].sum())}/{shots['n_total']} shots | a1 (x x' y y'; mm mrad) "
            f"witness {a1['wit']}, drive {a1['dri']} | offsets (um urad) {offsets} | "
            f"J {record['objective']['J']:.0f} um urad | transmission {record['transmission']:.2f} | "
            f"retries {record['retries']}")


# his save_scan's analyzed/ columns, and the four sextupoles whose settings his files record (machine_state)
H5_COLUMNS = ["jaw_left", "jaw_right", "energy", "x", "y", "xp", "yp", "charge", "x1", "y1", "x2", "y2"]
H5_SEXTUPOLES = ["S1EL", "S2EL", "S2ER", "S1ER"]


def save_h5(path, record: dict, raw: dict, shots: dict) -> None:
    """A sweep in his save_scan layout (a continuous scan, schema 2), which his load_scan and notebooks read:
    metadata, config, machine_state (Q0D, the jaws after the sweep, beam rate, BC20 feedback, the eight mover setpoints
    and his four sextupoles' BDES and BACT), the transport matrix, raw/ (every shot of the BPM buffers, the jaw log,
    the sweep direction, the start time) and analyzed/ (the kept shots, his pass_index 1). Never over a file."""
    import h5py

    s, slow = record["settings"], record["slow"]
    q0d = slow[pvs.Q0D]
    config = {"scan_type": "continuous", "scan_start": s["start_mm"], "scan_end": s["end_mm"],
              "scan_speed": s["speed_mm_s"], "jaw_offset": s["gap_mm"], "z_target": s["z_target"],
              "z_target_m": slicebpm.resolve_z(s["z_target"]), "n_passes": 1, "min_passes": 1, "n_passes_done": 1}
    state = {"Q0D_BACT_kG": q0d, "Q0D_BDES_kG": slow[pvs.Q0D_BDES],
             "left_jaw_set": raw["end_setpoints"][0], "left_jaw_rbv": raw["end_readbacks"][0],
             "right_jaw_set": raw["end_setpoints"][1], "right_jaw_rbv": raw["end_readbacks"][1],
             "beam_rate_Hz": raw["rate_after"], "bc20_efb": raw["feedback_after"],
             **{f"sext_mover:{name}": slow[name] for name, what in pvs.MOVERS.items() if "setpoint" in what},
             **{f"sext_bdes:{pvs.SEXTUPOLES[m]}": slow[pvs.SEXTUPOLE_BDES[m]] for m in H5_SEXTUPOLES},
             **{f"sext_bact:{pvs.SEXTUPOLES[m]}": slow[pvs.SEXTUPOLE_BACT[m]] for m in H5_SEXTUPOLES},
             "captured_at": record["start"]}
    with h5py.File(path, "x") as f:
        f.attrs.update({"schema_version": 2, "timestamp": datetime.datetime.now().isoformat(),
                        "scan_type": "continuous", "comment": record["note"], "bpm_pvs": list(pvs.SLICE_BPMS),
                        "E0_GeV": slicebpm.E0, "E_SLOPE_GeV_mm": slicebpm.E_SLOPE, "Q0D_source": "captured",
                        "Q0D_B": q0d})
        f.create_group("config").attrs.update(config)
        f.create_group("machine_state").attrs.update(
            {k: "None" if v is None else float(v) if isinstance(v, (int, float)) else v for k, v in state.items()})
        f.create_dataset("transport_matrix", data=slicebpm.transport(q0d))
        group = f.create_group("raw")
        for name in pvs.SLICE_BPMS:
            group.create_dataset(f"bpm/{column(name)}", data=raw["bpms"][column(name)])
            group[f"bpm/{column(name)}"].attrs["pv"] = name
        if raw["jaw_log"]:
            group.create_dataset("jaw_log", data=np.array(raw["jaw_log"]))
        group.create_dataset("sweep_direction", data=np.array(raw["sweep"]))
        group.attrs["t_start"] = raw["t_start"]
        kept = shots["kept"]
        for name in H5_COLUMNS:
            f.create_dataset(f"analyzed/{name}", data=shots[name][kept])
        f.create_dataset("analyzed/pass_index", data=np.ones(int(kept.sum()), int))


def _per_shot(raw: dict, shots: dict) -> dict:
    """The sweep for the JSON record: its direction, the jaw log (seconds from the start, left, right) and the jaws
    after it, and per shot every buffer as read (pulse IDs and time stamps among them; None if one didn't answer),
    each shot's jaw positions (interpolated from the log, as the analysis does) and whether it was kept."""
    return {"sweep": raw["sweep"], "jaw_log": raw["jaw_log"], "end_readbacks": raw["end_readbacks"],
            "end_setpoints": raw["end_setpoints"], "t_start": raw["t_start"], "shots_asked": raw["shots_asked"],
            "counted": raw["counted"],
            "per_shot": {**raw["bpms"], **raw["other"], "jaw_left": shots["jaw_left"],
                         "jaw_right": shots["jaw_right"], "kept": shots["kept"]}}


def _plain(value):
    """numpy values as JSON takes them."""
    return value.tolist() if hasattr(value, "tolist") else str(value)


def _refuse_unless(found: dict) -> None:
    """ScanHold, saying which failed, unless all the prechecks `found` passed."""
    failed = [f"{name}: {text}" for name, (ok, text) in found.items() if not ok]
    if failed:
        raise ScanHold("not scanned: " + "; ".join(failed))
