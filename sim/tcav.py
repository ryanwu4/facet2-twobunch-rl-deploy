"""The flight sim's XTCAV: Ryan Loney's toggler (XTCAV_analysis/ryan_loney_xtcav_toggler.py), the amplitude and phase
readbacks the package tags frames by (acquire.tag), and the PVs the toggler writes (pvs: the enable, the two PAD trigger
delays, the phase setpoint, and the klystron's beam code 10, read back by its on-beam PV).

Modes (ops "tcav"):
- "toggling": the script runs. It cycles off 2 s, -90 deg for 4 s, off 2 s, +90 deg for 4 s, and at each switch the
  sim publishes its writes, stamped at the switch: off = klystron off beam code 10, enable 0, the delays at standby,
  the setpoint at the next polarity; on = klystron on, enable 1, the delays at accelerate, the setpoint again. Off, the
  klystron is on standby and the detector triggers on the standby pulse: the readbacks dip once at the switch (about
  0 MV, then two pulses recovering) and then read near the on amplitude while the phase slews to the next polarity
  (tau 0.25 s), as in TEST_15668; the beam is unstreaked throughout. On, the beam is streaked and the readbacks read
  the amplitude (+-0.1 MV) and +-90 deg plus a small offset per window (+-0.3 deg) and noise (0.25 deg). A client's
  write lands in its PV but the script's next switch overwrites it, and the readbacks and streak follow the script.
- "off": no script runs. Entering it from another mode makes the script's exit writes (the rest state: enable 0, the
  delays at accelerate, the setpoint +90, the klystron off the beam); from then on the TCAV follows whatever is
  written (the kernel's toggler, actuate.rest_tcav). The state is read from the PVs each shot: streaked ("on") with
  enable 1 and the klystron on the beam, at the setpoint's sign; in an off window ("standby") with the delays at
  standby, the readbacks as the script's off window; else at rest, 0.02 MV and a phase readback of no meaning. From
  rest to on (a cold start) the amplitude comes up over three readbacks (0.02 MV, 88 %, 95 %): an assumption, the real
  cold start isn't recorded.
- "plus" / "minus": parked at one polarity (enable 1, the delays at accelerate, the setpoint +-90, the klystron on).
Readbacks update at 30 Hz (every 12 pulse IDs).
"""
from __future__ import annotations

import numpy as np

from twobunch_deploy import pvs

OFF_S, ON_S = 2.0, 4.0
CYCLE = [(0, OFF_S), (-1, ON_S), (0, OFF_S), (+1, ON_S)]    # (polarity for the beam, seconds); 0 = off (unstreaked)
SLEW_TAU = 0.25                                             # s: the phase readback's approach in an off window
MODES = ("toggling", "off", "plus", "minus")
REST = {"enable": 0, "delays": tuple(float(d) for d in pvs.TCAV_DELAYS_ON), "setpoint": 90.0, "on_beam": 0}
STANDBY = tuple(float(d) for d in pvs.TCAV_DELAYS_OFF)


class Toggler:
    def __init__(self, amplitude: float = 20.0, seed: int | None = None):
        self.rng = np.random.default_rng(seed)
        self.amplitude = amplitude
        self.mode = "toggling"
        self.phase_offset = 0.0         # deg added to every on-window phase readback (a fault)
        self._window = None             # (index into CYCLE, start time, target phase offset)
        self._t0 = None
        self._published = None          # the script's window whose writes were last published: (cycle, index)
        self.on_beam = 0                # the klystron on beam code 10 (its call: the script's, or a client's)
        # "off" mode: the state read from the PVs, when it began and its phase offset, and the one before
        self._now = ("rest", 0, -np.inf, 0.0)
        self._before = self._now

    def set_mode(self, mode: str) -> dict | None:
        """Change mode; returns the PV values to publish (the script's exit writes, or the parked state), or None."""
        if mode not in MODES:
            raise ValueError(f"TCAV mode {mode!r}: one of {MODES}")
        was, self.mode = self.mode, mode
        self._t0, self._published = None, None
        if mode == "off":
            if was == "off":
                return None                             # no script to stop: nothing written
            self._now = self._before = ("rest", 0, -np.inf, 0.0)
            self.on_beam = 0
            return dict(REST)
        if mode in ("plus", "minus"):
            self.on_beam = 1
            return {"enable": 1, "delays": REST["delays"], "setpoint": 90.0 if mode == "plus" else -90.0, "on_beam": 1}
        return None

    # ----- the script's switches ("toggling") ---------------------------------------------------------------------
    def switch(self, t: float) -> tuple[float, dict] | None:
        """In "toggling", the script's writes at the window in force at machine time `t` if not yet published: (the
        window's start, {enable, delays, setpoint, on_beam}); else None. Called after the shot's readbacks, so their
        windows' phase offsets are drawn as before."""
        if self.mode != "toggling":
            return None
        index, start, _ = self._at(t)
        key = self._window[:2]
        if key == self._published:
            return None
        self._published = key
        polarity = CYCLE[index][0]
        if polarity:                                    # on: enable 1, accelerate, the setpoint again
            self.on_beam = 1
            return start, {"enable": 1, "delays": REST["delays"], "setpoint": 90.0 * polarity, "on_beam": 1}
        self.on_beam = 0                                # off: enable 0, standby, the setpoint at the next polarity
        return start, {"enable": 0, "delays": STANDBY, "setpoint": 90.0 * CYCLE[(index + 1) % len(CYCLE)][0],
                       "on_beam": 0}

    # ----- following the writes ("off") ---------------------------------------------------------------------------
    def follow(self, t: float, enable: int, delays: tuple, setpoint: float) -> str:
        """In "off", the TCAV's state from its PVs at machine time `t` (and the klystron, self.on_beam); a change starts
        a new window with its own phase offset. Returns the state."""
        if enable == 1 and self.on_beam:
            state = ("on", int(np.sign(setpoint)))
        elif tuple(delays) == STANDBY:
            state = ("standby", int(np.sign(setpoint)))
        else:
            state = ("rest", 0)
        if state != self._now[:2]:
            self._before = self._now
            self._now = (*state, t, 0.3 * float(self.rng.standard_normal()))
        return state[0]

    def _followed(self, t: float):
        """The followed state in force at `t` (the one before the last change for a `t` before it)."""
        return self._now if t >= self._now[2] else self._before

    # ----- the beam and the readbacks -----------------------------------------------------------------------------
    def polarity(self, t: float) -> int:
        """The beam's streak at machine time `t`: +1, -1, or 0 (unstreaked)."""
        if self.mode == "off":
            state, sign, _, _ = self._followed(t)
            return sign if state == "on" else 0
        if self.mode in ("plus", "minus"):
            return +1 if self.mode == "plus" else -1
        index, _, _ = self._at(t)
        return CYCLE[index][0]

    def readback(self, t: float) -> tuple[float, float]:
        """(amplitude MV, phase deg) at machine time `t`."""
        a = self.amplitude + 0.1 * self.rng.standard_normal()
        if self.mode == "off":
            return self._followed_readback(t, a)
        if self.mode in ("plus", "minus"):
            sign = +1 if self.mode == "plus" else -1
            return a, sign * 90 + self.phase_offset + 0.25 * self.rng.standard_normal()
        index, start, offset = self._at(t)
        polarity, _ = CYCLE[index]
        if polarity:
            return a, polarity * 90 + offset + self.phase_offset + 0.25 * self.rng.standard_normal()
        return self._off_window(t - start, a, CYCLE[(index + 1) % len(CYCLE)][0], offset)

    def _off_window(self, since: float, a: float, next_polarity: int, offset: float) -> tuple[float, float]:
        """An off window's readbacks `since` seconds after its switch: the dip, then the phase slewing to the next
        polarity."""
        if since < 1 / 30:                                  # the trigger switch
            return 0.02 + 0.01 * self.rng.standard_normal(), float(self.rng.uniform(100, 160))
        if since < 3 / 30:
            a = self.amplitude * (0.88 if since < 2 / 30 else 0.95)
        target = next_polarity * 90 + offset + self.phase_offset
        start_phase = 10.0 * next_polarity
        return a, target + (start_phase - target) * np.exp(-since / SLEW_TAU) + 0.25 * self.rng.standard_normal()

    def _followed_readback(self, t: float, a: float) -> tuple[float, float]:
        state, sign, since, offset = self._followed(t)
        before = self._before[0] if t >= self._now[2] else None
        if state == "on":
            if before == "rest" and t - since < 3 / 30:     # a cold start (assumed): the amplitude comes up
                a = 0.02 if t - since < 1 / 30 else self.amplitude * (0.88 if t - since < 2 / 30 else 0.95)
            return a, sign * 90 + offset + self.phase_offset + 0.25 * self.rng.standard_normal()
        if state == "standby":
            return self._off_window(t - since, a, sign, offset)
        return 0.02 + 0.01 * self.rng.standard_normal(), float(self.rng.uniform(-180, 180))

    def _at(self, t: float):
        """The cycle's window at `t`: its index, start and phase offset (drawn per window)."""
        if self._t0 is None:
            self._t0 = t
        period = sum(s for _, s in CYCLE)
        n = int((t - self._t0) // period)
        start = self._t0 + n * period
        for index, (_, seconds) in enumerate(CYCLE):
            if t < start + seconds or index == len(CYCLE) - 1:
                if self._window is None or self._window[:2] != (n, index):
                    self._window = (n, index, 0.3 * float(self.rng.standard_normal()))
                return index, start, self._window[2]
            start += seconds
        raise AssertionError("unreachable")

    def state(self, t: float) -> str:
        """What the TCAV is doing at `t`, for the truth log."""
        if self.mode == "off":
            state, sign, _, _ = self._followed(t)
            return state + ({1: " +90", -1: " -90"}.get(sign, "") if state != "rest" else "")
        if self.mode in ("plus", "minus"):
            return f"parked {self.mode}"
        index, _, _ = self._at(t)
        return "script: " + {0: "off window", -1: "-90", 1: "+90"}[CYCLE[index][0]]
