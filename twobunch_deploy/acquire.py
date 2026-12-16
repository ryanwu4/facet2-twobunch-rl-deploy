"""Frames for one measurement step: every DTOTR2 frame of a capture with the TCAV amplitude and phase readbacks of
its pulse, each frame tagged off / + / -, and the + and - frames right after each polarity window began marked to
drop. Every update of the L1, L2, bunch-length, drift and beam PVs during the same capture, and a summary of
each.

The tags are Yiheng Ye's classify_tcav_shots (xtcav.py, after D. Storey's plot_TCAV.m), which the deployed analysis
used. The readbacks don't show the TCAV's off windows as off. Ryan Loney's XTCAV toggler, whose pattern the DAQ runs
match, turns the TCAV off for the beam by putting its klystron on standby and triggering the amplitude and phase
detector on the standby pulse. So in an off window the readbacks stay near the on amplitude, with the phase slewing to
the next polarity, while the beam is unstreaked: in the DAQ runs, about 75% of the frames tagged neither, and 90-99%
of those tagged off, are unstreaked. The off tag catches the amplitude dip at the trigger switch, a few frames per
off window.

Each frame is also tagged from the toggler's switches (switch_tags, 12-15): from its writes of the TCAV enable and phase
setpoint, monitored during the capture, whoever runs it. These tag the whole off window off, its guards aside. TAGS
chooses which tags a step reads; both are recorded.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from . import machine, pvs
from .session import PULSE_ID_PERIOD, PULSES_PER_SECOND

ON_AMPLITUDE = 10.0     # MV: the frames above it give a first mean on amplitude
AMPLITUDE_TOL = 0.25    # MV: + and - frames are within this of that first mean
PHASE_TOL = 1.0         # deg: + frames are within this of +90, - frames of -90
OFF_DIP = 0.5           # MV: off frames are more than this below the mean amplitude of the + and - frames
NEITHER_RUN = 5         # frames: a run of at least this many frames tagged neither ends a polarity window (dropped)
SENTINEL = -10000.0     # an SCP readback's "no reading" (the LI12-14 subbooster and LI14 klystron PHAS, 11-05)
# The guards of the tags from the toggler's switches (switch_tags), from the 12-03/04 steps (292 at 10 Hz, each switch
# located by the 30 Hz phase readback leaving +-90 at the toggler's trigger change): the frames are streaked up to
# 0.1 s before an off switch and 95% unstreaked from 0.1 s after it; unstreaked up to an on switch, then wildly
# streaked for about 0.6 s and normally from 0.8 s on. An off window lasted 2.67 s (median), 26 frames, 4 of them
# tagged off from the readbacks.
ON_GUARD = 1.0          # s: a + or - frame counts from this long after its on switch
OFF_GUARD = 0.15        # s: and until this long before the next switch; an off frame from this long after its off switch
                        # until this long before the next
# monitored with the TCAV readbacks during every capture: the L1 and L2 phase PVs, the bunch-length and
# drift PVs, the beam PVs and the toggler's (switch_tags)
MONITORED = [*pvs.L1, *pvs.L2, *pvs.BLEN, *pvs.DRIFT, *pvs.BEAM, pvs.TCAV_ENABLE, pvs.TCAV_PHASE_SETPOINT]
# The tags a step reads (12-15): "readback" (tag, with dropped), or "switches" (switch_tags) when the capture has them.
# Set in the console's settings cell.
TAGS = "readback"


class Capture(NamedTuple):
    camera: dict            # the camera readbacks, read just before the frames (machine.camera_settings)
    frames: list            # every frame published during the capture (machine.Frame)
    updates: list           # every update of the TCAV readbacks and MONITORED during the capture (machine.Update)
    amplitude: np.ndarray   # each frame's TCAV amplitude (MV); nan if no update has its pulse (readback)
    phase: np.ndarray       # each frame's TCAV phase (deg); likewise
    tags: np.ndarray        # each frame's tag as read: readback_tags or switch_tags (tagged_by)
    drop: np.ndarray        # the frames dropped as read: readback_drop with the readback tags, none with the switch tags
    readback_tags: np.ndarray       # each frame's tag from its readbacks (tag)
    readback_drop: np.ndarray       # True for the + and - frames less than drop_s after their polarity window began
                                    # (dropped)
    switch_tags: np.ndarray | None  # each frame's tag from the toggler's switches (switch_tags); None without them
    tagged_by: str                  # "readback" or "switches": which are in tags
    missing: tuple = ()      # the MONITORED PVs that didn't connect (left out: only the TCAV readbacks must answer)


def capture(seconds: float, drop_s: float = 1.0) -> Capture:
    """The camera readbacks, then every frame published during the next `seconds` with the TCAV readbacks of its
    pulse; each frame tagged from them, the frames to drop after each flip marked, and tagged from the toggler's
    switches. The PVs in MONITORED are monitored alongside (summarise, switch_tags); one that doesn't connect is left
    out and named in `missing` (12-02), as only the TCAV readbacks are needed to read the step. TAGS chooses the tags
    in `tags` and `drop`: the switch tags drop nothing (their guards leave the settling out, so drop_s doesn't apply),
    and a capture without them reads the readback tags, and says so."""
    camera = machine.camera_settings()
    tcav = [pvs.TCAV_AMPLITUDE, pvs.TCAV_PHASE]
    with machine.updates([*tcav, *MONITORED], required=tcav) as updates:
        frames = machine.frames(seconds)
    missing, updates = updates.missing, list(updates)
    amplitude, phase = (readback(frames, updates, name) for name in (pvs.TCAV_AMPLITUDE, pvs.TCAV_PHASE))
    tags = tag(amplitude, phase)
    drop = dropped([f.pulse_id for f in frames], tags, drop_s)
    switches = switch_tags([f.timestamp for f in frames], updates, ON_GUARD, OFF_GUARD)
    if TAGS == "switches" and switches is not None:
        return Capture(camera, frames, updates, amplitude, phase, switches, np.zeros(len(frames), bool), tags, drop,
                       switches, "switches", missing)
    if TAGS == "switches":
        print("no switch tags (the TCAV enable or phase setpoint didn't answer): the readback tags are read")
    return Capture(camera, frames, updates, amplitude, phase, tags, drop, tags, drop, switches, "readback", missing)


def readback(frames: list, updates: list, name: str) -> np.ndarray:
    """Each frame's value of the PV `name`: the update with the frame's pulse ID, if its timestamp is within 1 s of
    the frame's (pulse IDs repeat every 6 min, and a monitor's first update can be old); nan if there is none. Of
    two updates with the same pulse ID, the later counts."""
    by_pulse = {u.pulse_id: u for u in updates if u.name == name}
    values = []
    for f in frames:
        u = by_pulse.get(f.pulse_id)
        values.append(u.value if u is not None and abs(u.timestamp - f.timestamp) < 1 else np.nan)
    return np.array(values, float)


def summarise(updates: list, name: str) -> dict:
    """The updates of the PV `name` during a capture: how many, the median of the finite ones other than
    the SENTINEL (None if none is), the first (the PV's value when the capture began: a monitor's first update is the
    current value) and the last (None if NaN), and how many read exactly 0, how many NaN and how many the SENTINEL. A
    BSA PV reads 0 for a missed shot (TEST_15668's FAST_PACT on 0.6-0.8% of them, which barely move a median), and the
    DAQ records NaN for a shot without a value (its BLEN:IN10:596 on 57% of them)."""
    values = [u.value for u in updates if u.name == name]
    if not values:
        return {"updates": 0}
    finite = [v for v in values if np.isfinite(v) and v != SENTINEL]
    return {"updates": len(values), "median": float(np.median(finite)) if finite else None,
            "first": number(values[0]), "last": number(values[-1]), "zeros": values.count(0),
            "nans": int(np.sum(~np.isfinite(values))), "sentinels": values.count(SENTINEL)}


def number(value: float) -> float | None:
    """`value` for a JSON record: a float, or None for NaN."""
    return None if np.isnan(value) else float(value)


def tag(amplitude: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """Each frame's TCAV tag, by classify_tcav_shots' rule:
    - "+" and "-": the amplitude within AMPLITUDE_TOL of the mean of the amplitudes above ON_AMPLITUDE, and the
      phase within PHASE_TOL of +90 and -90;
    - "off": the amplitude more than OFF_DIP below the mean amplitude of the + and - frames (without any, of the
      amplitudes above ON_AMPLITUDE; without those either, the TCAV is off throughout and the mean is ON_AMPLITUDE);
    - "neither": any other readback, e.g. in an off window, or while the phase converges after one;
    - "unmatched": the frame has no readback.
    Without an amplitude above ON_AMPLITUDE no frame is + or - (classify_tcav_shots then takes the mean of all the
    amplitudes, and so can tag frames of a TCAV that is off as + or -).
    """
    on = amplitude > ON_AMPLITUDE
    first = amplitude[on].mean() if on.any() else np.nan
    near = np.abs(amplitude - first) < AMPLITUDE_TOL
    plus, minus = near & (np.abs(phase - 90) < PHASE_TOL), near & (np.abs(phase + 90) < PHASE_TOL)
    mean_on = amplitude[plus | minus].mean() if (plus | minus).any() else first if on.any() else ON_AMPLITUDE
    tags = np.full(len(amplitude), "neither", dtype=object)
    tags[plus], tags[minus] = "+", "-"
    tags[amplitude < mean_on - OFF_DIP] = "off"
    tags[np.isnan(amplitude) | np.isnan(phase)] = "unmatched"
    return tags


def dropped(pulse_ids: list[int], tags: np.ndarray, drop_s: float) -> np.ndarray:
    """True for each + and - frame less than `drop_s` after its polarity window began, counted in pulse IDs (360 a
    second, across the wrap): the screen keeps settling for about 1 s after the phase readback locks (10-19 analysis
    of 177 DAQ flips).

    A window begins at a + or - frame
    - whose most recent earlier frame tagged +, - or off has another tag;
    - or that follows a run of at least NEITHER_RUN frames tagged neither (unmatched frames skipped): an off window,
      or the phase converging after one, in which a stray frame can read within 1 deg of +-90;
    - or that is the capture's first tagged frame, as the window may have begun just before the capture.
    A shorter run of neither (a phase excursion) doesn't begin one. Off frames are never dropped.
    """
    drop = np.zeros(len(tags), bool)
    last = start = None
    neither = 0                                     # frames tagged neither since the last +, - or off
    for i, (pulse_id, t) in enumerate(zip(pulse_ids, tags)):
        if t == "neither":
            neither += 1
        if t not in ("+", "-", "off"):
            continue
        if t != last or neither >= NEITHER_RUN:
            last, start = t, pulse_id
        neither = 0
        drop[i] = t != "off" and (pulse_id - start) % PULSE_ID_PERIOD < drop_s * PULSES_PER_SECOND
    return drop


def switch_tags(timestamps: list[float], updates: list, on_guard_s: float, off_guard_s: float) -> np.ndarray | None:
    """Each frame's TCAV tag from the toggler's switches (12-15), at the frames' EPICS `timestamps`, from the updates of
    the TCAV enable and phase setpoint monitored during the capture (setpoints carry no pulse ID of a shot):
    - the switches are the enable's updates that change its value (1 on, 0 off); the first update is the value since
      its timestamp, the time it last changed, which can be long before the capture;
    - "+" and "-": enabled, from `on_guard_s` after the on switch until `off_guard_s` before the next switch, by the
      sign of the phase setpoint in force at the frame (its last update at or before the frame);
    - "off": disabled, from `off_guard_s` after the off switch until `off_guard_s` before the next switch;
    - "neither": in a guard, enabled with the setpoint at 0, or before the enable's first update.
    The capture's last window is guarded at its end only if its switch came before the monitoring stopped, just after
    the last frame.
    None if either PV has no update (not connected): the readback tags (tag) are then the only ones.

    The togglers on srv01 write in different orders (12-15): the setpoint to the next polarity at the off switch and
    again at the on switch (Ryan Loney's), 2 deg short at the off switch and in full at the on switch (jinseop's), or
    0 at the off switch and the polarity just before the enable (nmmTools'). So the timing comes from the enable alone
    and the polarity from the setpoint's sign at the frame. Nothing needs dropping: the on guard leaves the settling out.
    """
    enable = [(u.timestamp, u.value == 1) for u in updates if u.name == pvs.TCAV_ENABLE]
    setpoint = [(u.timestamp, u.value) for u in updates if u.name == pvs.TCAV_PHASE_SETPOINT]
    if not enable or not setpoint:
        return None
    switches = [s for i, s in enumerate(enable) if i == 0 or s[1] != enable[i - 1][1]]
    tags = np.full(len(timestamps), "neither", dtype=object)
    for i, t in enumerate(timestamps):
        k = sum(start <= t for start, _ in switches) - 1            # the switch in force
        if k < 0:
            continue
        start, on = switches[k]
        end = switches[k + 1][0] if k + 1 < len(switches) else np.inf
        if start + (on_guard_s if on else off_guard_s) <= t < end - off_guard_s:
            phase = ([v for s, v in setpoint if s <= t] or [0.0])[-1]
            tags[i] = "off" if not on else "+" if phase > 0 else "-" if phase < 0 else "neither"
    return tags
